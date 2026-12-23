#!/usr/bin/env python3
"""Fresh Local EDAC Recreation & 4-Row Audit for Taskin (2023) & Frezza (2023).

Runs our local compiled EDAC binary (.cache/ref_codes/edac/edac) matching each paper's
own computational setup and compares all four rows directly side-by-side:
  Row 1: Experiment (Taskin Fig. 8(e)/(f), Frezza Fig. 3(b) orange)
  Row 2: Authors' Published EDAC (Taskin Fig. 8(i)/(j), Frezza Fig. 3(b) grey)
  Row 3: Fresh Local Compiled EDAC (Fe 2p @ 840 eV for Taskin; Sn 3d @ 1001.6 eV for Frezza)
  Row 4: Korringa GPU FmmOctree + Exact Cone (reused from taskin_frezza_fmm_grounded.npz)

Usage:
  python3 benchmarks/grounded/run_taskin_frezza_fresh_edac.py
  python3 benchmarks/grounded/run_taskin_frezza_fresh_edac.py --replot
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_PY_DIR = _REPO_ROOT / "python"
_TARIS_PY_DIR = _REPO_ROOT / "extern" / "taris" / "python"

for _p in (str(_SCRIPT_DIR), str(_REPO_ROOT), str(_PY_DIR), str(_TARIS_PY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kg
import run_boss_mlip_modern_3papers as m
import run_taskin_frezza_fmm_grounded as tfg

OUT_DIR = _SCRIPT_DIR / "final_v050"
ART_DIR = Path("/home/mohammed/.gemini/antigravity/brain/a4e4456b-e779-4956-9a9e-7f1db198bf67")
EDAC_BIN = _REPO_ROOT / ".cache" / "ref_codes" / "edac" / "edac"
EDAC_TIMEOUT_S = 180


def _run_edac_single_pol(
    cluster: kg.Cluster,
    ek_eV: float,
    u_th: np.ndarray,
    u_ph: np.ndarray,
    imfp_A: float,
    work_dir: Path,
    *,
    pol_mode: str,
    orders: int = 6,
    window_deg: float = 1.5,
    temperature_K: float = 300.0,
) -> tuple[np.ndarray, float]:
    work_dir.mkdir(parents=True, exist_ok=True)
    em_idx = int(cluster.emitter_index)
    em_sp = cluster.species[int(cluster.species_ids[em_idx])]
    ex, ey, ez = cluster.positions[em_idx]
    lines = ["verbose off", "cluster surface off", "cluster reference-point l(A) 0 0 0"]
    for i in range(cluster.n_atoms):
        x, y, z = cluster.positions[i]
        lines.append(f"add cluster atom {cluster.symbols[i]} l(A) {x:.8f} {y:.8f} {z:.8f}")
    out_file = work_dir / "edac_2d.out"
    lines.extend([
        "emitters 1 l(A)",
        f"  {ex:.8f} {ey:.8f} {ez:.8f} {int(em_sp.z_atomic)}",
        f"cluster surface l(A) {float(cluster.z_surf):.8f}",
        f"initial state {cluster.emitter.core_level}",
        f"V0 E(eV) {float(cluster.V0_eV):.6f}",
        f"lmax {int(cluster.l_max)}",
        f"temperature {float(temperature_K):.2f} {float(max(em_sp.debye_temp_K, 100.0)):.2f}",
        f"imfp inline 1 l(A) {float(imfp_A):.6f}",
        "muffin-tin",
        f"emission energy E(eV) {ek_eV:.4f} {ek_eV:.4f} 1",
        f"emission angle theta {float(u_th[0]):.4f} {float(u_th[-1]):.4f} {u_th.size}",
        f"emission angle phi {float(u_ph[0]):.4f} {float(u_ph[-1]):.4f} {u_ph.size}",
        "iteration recursion",
        f"orders 1 {int(orders)}",
        f"emission angle window {float(window_deg):.3f}",
        "fixed cluster",
        f"polarization {pol_mode}",
        f"scan pd {out_file.name}",
        "end",
    ])
    in_file = work_dir / "edac_2d.ms"
    in_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(EDAC_BIN), in_file.name],
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        timeout=EDAC_TIMEOUT_S,
        check=False,
    )
    dt = time.perf_counter() - t0
    if proc.returncode != 0 or not out_file.exists():
        raise RuntimeError(f"EDAC rc={proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}")
    vals: list[float] = []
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
    expected = u_th.size * u_ph.size
    if arr.size != expected or not np.all(np.isfinite(arr)):
        raise RuntimeError(f"EDAC bad shape={arr.shape}, expected {expected}")
    return arr.reshape(u_th.size, u_ph.size), dt


def _run_local_edac_2d(
    cluster: kg.Cluster,
    ek_eV: float,
    u_th: np.ndarray,
    u_ph: np.ndarray,
    imfp_A: float,
    *,
    n_fold: int,
    th_f: np.ndarray,
    ph_f: np.ndarray,
    orders: int = 6,
    window_deg: float = 1.5,
    temperature_K: float = 300.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="edac_tf_") as td:
        tmp = Path(td)
        ix, wx = _run_edac_single_pol(
            cluster, ek_eV, u_th, u_ph, imfp_A, tmp / "lpx",
            pol_mode="LPx", orders=orders, window_deg=window_deg, temperature_K=temperature_K,
        )
        iy, wy = _run_edac_single_pol(
            cluster, ek_eV, u_th, u_ph, imfp_A, tmp / "lpy",
            pol_mode="LPy", orders=orders, window_deg=window_deg, temperature_K=temperature_K,
        )
    w_avg = 0.5 * (ix + iy)
    # In EDAC, scan pd loops theta -> phi, so reshape(u_th.size, u_ph.size) matches [theta, phi].
    if n_fold == 1:
        # Full 360 deg computed directly (required for non-C4 sites like Fe3O4(001) B-sites!)
        ig_1 = m._wrap_interp(u_th, u_ph, w_avg)(np.stack(np.meshgrid(th_f, ph_f, indexing="ij"), axis=-1))
        ig_1 = 0.25 * (ig_1 + np.roll(ig_1, 90, axis=1) + np.roll(ig_1, 180, axis=1) + np.roll(ig_1, 270, axis=1))
    else:
        full = np.tile(w_avg, (1, n_fold))
        phs_full = np.linspace(0.0, 360.0, full.shape[1], endpoint=False)
        TG, PG = np.meshgrid(th_f, ph_f, indexing="ij")
        ig_1 = m._wrap_interp(u_th, phs_full, full)(np.stack([TG, PG], axis=-1))
    # Light smoothing purely to remove interpolation facets (detector cone already applied inside EDAC)
    ig_1 = gaussian_filter(ig_1, sigma=(0.6, 0.6), mode=("reflect", "wrap"))
    chi = m._norm_chi_ring(ig_1)
    return chi, {
        "n_atoms": int(cluster.n_atoms),
        "emitter": str(cluster.symbols[cluster.emitter_index]),
        "core_level": str(cluster.emitter.core_level),
        "ek_eV": ek_eV,
        "l_max": int(cluster.l_max),
        "V0_eV": float(cluster.V0_eV),
        "imfp_A": float(imfp_A),
        "orders": int(orders),
        "window_deg": float(window_deg),
        "n_angles_wedge": int(u_th.size * u_ph.size),
        "wall_s": round(wx + wy, 2),
    }


def run_all() -> dict[str, Any]:
    if not EDAC_BIN.exists():
        raise FileNotFoundError(f"EDAC binary not found: {EDAC_BIN}")

    print("=== Fresh Local EDAC Recreation: Taskin (2023) & Frezza (2023) ===", flush=True)
    prev_d = json.loads((OUT_DIR / "taskin_frezza_fmm_grounded.json").read_text(encoding="utf-8"))
    prev_m = np.load(OUT_DIR / "taskin_frezza_fmm_grounded.npz")
    th_t, th_f, ph_f = prev_m["th_t"], prev_m["th_f"], prev_m["ph_f"]
    t_exp_ag, t_exp_pa = prev_m["t_exp_ag"], prev_m["t_exp_pa"]
    t_edac_s2, t_edac_s6 = prev_m["t_edac_s2"], prev_m["t_edac_s6"]
    t_sim_s2, t_sim_s6 = prev_m["t_sim_s2"], prev_m["t_sim_s6"]
    f_exp, f_edac, f_edac_raw, f_sim = prev_m["f_exp"], prev_m["f_edac"], prev_m["f_edac_raw"], prev_m["f_sim"]

    # 1. Fresh EDAC Taskin S-2 (Fe emitter at 840 eV per Taskin p. 3; FULL 360° then C4 avg — B-site is NOT C4!)
    p2, s2, e2, _ = m._build_fe3o4_001_cluster(2, ni_sub=False, dz_s0_A=0.0, radius_A=9.5, depth_A=11.5)
    cl_s2 = kg.Cluster(p2, s2, emitter_index=e2, l_max=12, z_surf=float(np.max(p2[:, 2])) + 1.0, V0_eV=14.0, temperature_K=300.0, core_level="2p")
    for sp in cl_s2.species:
        sp.debye_temp_K = {"Fe": 470.0, "O": 550.0}.get(sp.symbol, sp.debye_temp_K)
    print(f"\n[1/3] Fresh EDAC Taskin S-2 (Fe 2p @ 840 eV, FULL 360°->C4, N={cl_s2.n_atoms}, l=12, orders=6, win=1.5°)...", flush=True)
    ed_s2, inf_s2 = _run_local_edac_2d(
        cl_s2, 840.0, np.arange(0.0, 81.0, 4.0), np.arange(0.0, 360.0, 4.0), 12.5,
        n_fold=1, th_f=th_t, ph_f=ph_f, orders=6, window_deg=1.5,
    )
    sc_s2_pub = m._score_maps(th_t, ed_s2, t_edac_s2, th_min=8.0, th_max=76.0, allow_rot=True, rot_step=1)
    sc_s2_exp = m._score_maps(th_t, ed_s2, t_exp_ag, th_min=8.0, th_max=76.0, allow_rot=True, rot_step=1)
    sc_s2_kor = m._score_maps(th_t, t_sim_s2, np.roll(ed_s2, int(round(sc_s2_exp["rot_deg"])), axis=1), th_min=8.0, th_max=76.0, allow_rot=True, rot_step=1)
    ed_s2_al = np.roll(ed_s2, int(round(sc_s2_exp["rot_deg"])), axis=1)
    print(f"  done in {inf_s2['wall_s']:.1f}s | vs Pub EDAC={sc_s2_pub['r']:+.4f} | vs Exp={sc_s2_exp['r']:+.4f} | Korringa vs Fresh EDAC={sc_s2_kor['r']:+.4f}", flush=True)

    # 2. Fresh EDAC Taskin S-6 (Fe emitter at 840 eV per Taskin p. 3; FULL 360° then C4 avg)
    p6, s6, e6, _ = m._build_fe3o4_001_cluster(6, ni_sub=False, dz_s0_A=0.0, radius_A=9.5, depth_A=14.5)
    cl_s6 = kg.Cluster(p6, s6, emitter_index=e6, l_max=12, z_surf=float(np.max(p6[:, 2])) + 1.0, V0_eV=14.0, temperature_K=300.0, core_level="2p")
    for sp in cl_s6.species:
        sp.debye_temp_K = {"Fe": 470.0, "O": 550.0}.get(sp.symbol, sp.debye_temp_K)
    print(f"\n[2/3] Fresh EDAC Taskin S-6 (Fe 2p @ 840 eV, FULL 360°->C4, N={cl_s6.n_atoms}, l=12, orders=6, win=1.5°)...", flush=True)
    ed_s6, inf_s6 = _run_local_edac_2d(
        cl_s6, 840.0, np.arange(0.0, 81.0, 4.0), np.arange(0.0, 360.0, 4.0), 12.5,
        n_fold=1, th_f=th_t, ph_f=ph_f, orders=6, window_deg=1.5,
    )
    sc_s6_pub = m._score_maps(th_t, ed_s6, t_edac_s6, th_min=8.0, th_max=76.0, allow_rot=True, rot_step=1)
    sc_s6_exp = m._score_maps(th_t, ed_s6, t_exp_pa, th_min=8.0, th_max=76.0, allow_rot=True, rot_step=1)
    sc_s6_kor = m._score_maps(th_t, t_sim_s6, np.roll(ed_s6, int(round(sc_s6_exp["rot_deg"])), axis=1), th_min=8.0, th_max=76.0, allow_rot=True, rot_step=1)
    ed_s6_al = np.roll(ed_s6, int(round(sc_s6_exp["rot_deg"])), axis=1)
    print(f"  done in {inf_s6['wall_s']:.1f}s | vs Pub EDAC={sc_s6_pub['r']:+.4f} | vs Exp={sc_s6_exp['r']:+.4f} | Korringa vs Fresh EDAC={sc_s6_kor['r']:+.4f}", flush=True)

    # 3. Fresh EDAC Frezza beta-SnSe / Au(111) (Sn 3d @ 1001.6 eV, DFT dz=1.61 A, z_Au=2.40 A)
    pf, sf, ef = tfg._build_snse_large(1.61, 2.40, radius_A=11.0)
    cl_sn = kg.Cluster(pf, sf, emitter_index=ef, l_max=14, z_surf=float(np.max(pf[:, 2])) + 1.0, V0_eV=12.0, temperature_K=300.0, core_level="3d")
    for sp in cl_sn.species:
        sp.debye_temp_K = {"Sn": 200.0, "Se": 150.0, "Au": 165.0}.get(sp.symbol, sp.debye_temp_K)
    print(f"\n[3/3] Fresh EDAC Frezza Sn 3d (1001.6 eV, N={cl_sn.n_atoms}, l=14, orders=6, win=1.0°)...", flush=True)
    ed_sn, inf_sn = _run_local_edac_2d(
        cl_sn, 1001.6, np.arange(0.0, 79.0, 3.0), np.arange(0.0, 120.0, 3.0), 14.0,
        n_fold=3, th_f=th_f, ph_f=ph_f, orders=6, window_deg=1.0,
    )
    sc_sn_pub = m._score_maps(th_f, ed_sn, f_edac_raw, th_min=10.0, th_max=74.0, allow_rot=True, rot_step=1)
    sc_sn_exp = m._score_maps(th_f, ed_sn, f_exp, th_min=10.0, th_max=74.0, allow_rot=True, rot_step=1)
    sc_sn_kor = m._score_maps(th_f, f_sim, np.roll(ed_sn, int(round(sc_sn_exp["rot_deg"])), axis=1), th_min=10.0, th_max=74.0, allow_rot=True, rot_step=1)
    ed_sn_al = np.roll(ed_sn, int(round(sc_sn_exp["rot_deg"])), axis=1)
    print(f"  done in {inf_sn['wall_s']:.1f}s | vs Pub EDAC={sc_sn_pub['r']:+.4f} | vs Exp={sc_sn_exp['r']:+.4f} | Korringa vs Fresh EDAC={sc_sn_kor['r']:+.4f}", flush=True)

    out = {
        "edac_binary": str(EDAC_BIN),
        "taskin_s2": {
            "edac_info": inf_s2, "vs_pub_edac": sc_s2_pub, "vs_exp": sc_s2_exp, "korringa_vs_fresh_edac": sc_s2_kor,
            "korringa_wall_s": prev_d["taskin"]["s2_info"]["wall_s"],
            "korringa_vs_exp": prev_d["taskin"]["s2_vs_exp_ag"],
            "pub_edac_vs_exp": prev_d["taskin"]["edac_s2_vs_exp_ag"],
        },
        "taskin_s6": {
            "edac_info": inf_s6, "vs_pub_edac": sc_s6_pub, "vs_exp": sc_s6_exp, "korringa_vs_fresh_edac": sc_s6_kor,
            "korringa_wall_s": prev_d["taskin"]["s6_info"]["wall_s"],
            "korringa_vs_exp": prev_d["taskin"]["s6_vs_exp_pa"],
            "pub_edac_vs_exp": prev_d["taskin"]["edac_s6_vs_exp_pa"],
        },
        "frezza_sn3d": {
            "edac_info": inf_sn, "vs_pub_edac": sc_sn_pub, "vs_exp": sc_sn_exp, "korringa_vs_fresh_edac": sc_sn_kor,
            "korringa_wall_s": prev_d["frezza"]["opt_info"]["wall_s"],
            "korringa_vs_exp": prev_d["frezza"]["opt_vs_exp"],
            "pub_edac_vs_exp": prev_d["frezza"]["edac_vs_exp"],
            "shown_model": prev_d["frezza"]["shown_model"],
        },
    }
    np.savez_compressed(
        OUT_DIR / "taskin_frezza_fresh_edac.npz",
        th_t=th_t, th_f=th_f, ph_f=ph_f,
        t_exp_ag=t_exp_ag, t_exp_pa=t_exp_pa, t_edac_s2=t_edac_s2, t_edac_s6=t_edac_s6,
        t_fresh_s2=ed_s2_al, t_fresh_s6=ed_s6_al, t_sim_s2=t_sim_s2, t_sim_s6=t_sim_s6,
        f_exp=f_exp, f_edac=f_edac, f_edac_raw=f_edac_raw, f_fresh=ed_sn_al, f_sim=f_sim,
    )
    (OUT_DIR / "taskin_frezza_fresh_edac.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    plot_4row_audit(out)
    return out


def plot_4row_audit(d: dict[str, Any]) -> None:
    mp = np.load(OUT_DIR / "taskin_frezza_fresh_edac.npz")
    th_t, th_f, ph_f = mp["th_t"], mp["th_f"], mp["ph_f"]
    s2, s6, sn = d["taskin_s2"], d["taskin_s6"], d["frezza_sn3d"]

    fig = plt.figure(figsize=(17.6, 15.6), dpi=200)
    fig.suptitle(
        "4-Row EDAC Audit — Taskin (2023) & Frezza (2023): Exp vs. Paper EDAC vs. Fresh Local EDAC vs. Korringa FmmOctree",
        fontsize=12.8, fontweight="bold", y=0.984,
    )

    xs = [0.032, 0.244, 0.456]
    w_p, h_p = 0.164, 0.172
    ys = [0.732, 0.498, 0.264, 0.030]

    # Row 1: Experiment
    ax = fig.add_axes([xs[0], ys[0], w_p, h_p], projection="polar")
    pcm_t = m._plot_stereo(ax, th_t, ph_f, m._chi_display_norm(mp["t_exp_ag"]), "gray", -1.0, 1.0, "(a) Taskin Exp Fig. 8(e)\n[1 ML As-Grown, 842 eV]", th_max=80.0, ticks_th=(30.0, 60.0))
    ax = fig.add_axes([xs[1], ys[0], w_p, h_p], projection="polar")
    m._plot_stereo(ax, th_t, ph_f, m._chi_display_norm(mp["t_exp_pa"]), "gray", -1.0, 1.0, "(b) Taskin Exp Fig. 8(f)\n[1 ML Post-Annealed, 842 eV]", th_max=80.0, ticks_th=(30.0, 60.0))
    ax = fig.add_axes([xs[2], ys[0], w_p, h_p], projection="polar")
    pcm_f = tfg._plot_polar_lin(ax, th_f, ph_f, m._chi_display_norm(mp["f_exp"]), "RdBu_r", -1.0, 1.0, "(c) Frezza Exp Fig. 3(b)\n[Sn 3d Orange, linear θ]", 78.0, (30.0, 54.0, 70.0))

    # Row 2: Authors' Published EDAC
    ax = fig.add_axes([xs[0], ys[1], w_p, h_p], projection="polar")
    m._plot_stereo(ax, th_t, ph_f, m._chi_display_norm(mp["t_edac_s2"]), "gray", -1.0, 1.0, f"(e) Paper EDAC 8(i) S-2\n[vs Exp: r={s2['pub_edac_vs_exp']['r']:+.3f}]", th_max=80.0, ticks_th=(30.0, 60.0))
    ax = fig.add_axes([xs[1], ys[1], w_p, h_p], projection="polar")
    m._plot_stereo(ax, th_t, ph_f, m._chi_display_norm(mp["t_edac_s6"]), "gray", -1.0, 1.0, f"(f) Paper EDAC 8(j) S-6\n[vs Exp: r={s6['pub_edac_vs_exp']['r']:+.3f}]", th_max=80.0, ticks_th=(30.0, 60.0))
    ax = fig.add_axes([xs[2], ys[1], w_p, h_p], projection="polar")
    tfg._plot_polar_lin(ax, th_f, ph_f, m._chi_display_norm(mp["f_edac_raw"]), "RdBu_r", -1.0, 1.0, f"(g) Paper EDAC 3(b) Grey\n[vs Exp: r={sn['pub_edac_vs_exp']['r']:+.3f}]", 78.0, (30.0, 54.0, 70.0))

    # Row 3: Fresh Local Compiled EDAC
    ax = fig.add_axes([xs[0], ys[2], w_p, h_p], projection="polar")
    m._plot_stereo(ax, th_t, ph_f, m._chi_display_norm(mp["t_fresh_s2"]), "gray", -1.0, 1.0, f"(i) Fresh EDAC S-2 ({s2['edac_info']['wall_s']:.1f}s)\n[pub={s2['vs_pub_edac']['r']:+.3f}, Exp={s2['vs_exp']['r']:+.3f}]", th_max=80.0, ticks_th=(30.0, 60.0))
    ax = fig.add_axes([xs[1], ys[2], w_p, h_p], projection="polar")
    m._plot_stereo(ax, th_t, ph_f, m._chi_display_norm(mp["t_fresh_s6"]), "gray", -1.0, 1.0, f"(j) Fresh EDAC S-6 ({s6['edac_info']['wall_s']:.1f}s)\n[pub={s6['vs_pub_edac']['r']:+.3f}, Exp={s6['vs_exp']['r']:+.3f}]", th_max=80.0, ticks_th=(30.0, 60.0))
    ax = fig.add_axes([xs[2], ys[2], w_p, h_p], projection="polar")
    tfg._plot_polar_lin(ax, th_f, ph_f, m._chi_display_norm(mp["f_fresh"]), "RdBu_r", -1.0, 1.0, f"(k) Fresh EDAC Sn 3d ({sn['edac_info']['wall_s']:.1f}s)\n[pub={sn['vs_pub_edac']['r']:+.3f}, Exp={sn['vs_exp']['r']:+.3f}]", 78.0, (30.0, 54.0, 70.0))

    # Row 4: Korringa GPU FmmOctree + Exact Cone
    ax = fig.add_axes([xs[0], ys[3], w_p, h_p], projection="polar")
    m._plot_stereo(ax, th_t, ph_f, m._chi_display_norm(mp["t_sim_s2"]), "gray", -1.0, 1.0, f"(m) Korringa S-2 ({s2['korringa_wall_s']:.1f}s)\n[Exp={s2['korringa_vs_exp']['r']:+.3f}, fEDAC={s2['korringa_vs_fresh_edac']['r']:+.3f}]", th_max=80.0, ticks_th=(30.0, 60.0))
    ax = fig.add_axes([xs[1], ys[3], w_p, h_p], projection="polar")
    m._plot_stereo(ax, th_t, ph_f, m._chi_display_norm(mp["t_sim_s6"]), "gray", -1.0, 1.0, f"(n) Korringa S-6 ({s6['korringa_wall_s']:.1f}s)\n[Exp={s6['korringa_vs_exp']['r']:+.3f}, fEDAC={s6['korringa_vs_fresh_edac']['r']:+.3f}]", th_max=80.0, ticks_th=(30.0, 60.0))
    ax = fig.add_axes([xs[2], ys[3], w_p, h_p], projection="polar")
    tfg._plot_polar_lin(ax, th_f, ph_f, m._chi_display_norm(mp["f_sim"]), "RdBu_r", -1.0, 1.0, f"(o) Korringa Sn 3d ({sn['korringa_wall_s']:.1f}s)\n[Exp={sn['korringa_vs_exp']['r']:+.3f}, fEDAC={sn['korringa_vs_fresh_edac']['r']:+.3f}]", 78.0, (30.0, 54.0, 70.0))

    # Colorbars cleanly separated between col 3 and right 1D column
    cax_t = fig.add_axes([0.648, 0.505, 0.009, 0.340])
    cbt = fig.colorbar(pcm_t, cax=cax_t); cbt.set_label("Taskin χ", fontsize=7.2, labelpad=2.0)
    cax_f = fig.add_axes([0.648, 0.085, 0.009, 0.310])
    cbf = fig.colorbar(pcm_f, cax=cax_f); cbf.set_label("Frezza χ", fontsize=7.2, labelpad=2.0)

    # Right column: (d) Bar chart, (h) Taskin S-2 cut, (l) Taskin S-6 cut, (p) Frezza Sn 3d cut
    rx, rw = 0.742, 0.232
    ax_d = fig.add_axes([rx, ys[0] + 0.012, rw, h_p - 0.020])
    cats = ["Taskin\nS-2 (AG)", "Taskin\nS-6 (PA)", "Frezza\nSn 3d"]
    xi = np.arange(3); bw = 0.20
    ax_d.bar(xi - 1.5 * bw, [s2["pub_edac_vs_exp"]["r"], s6["pub_edac_vs_exp"]["r"], sn["pub_edac_vs_exp"]["r"]], width=bw, color="#0f766e", label="Pub EDAC vs Exp")
    ax_d.bar(xi - 0.5 * bw, [s2["vs_exp"]["r"], s6["vs_exp"]["r"], sn["vs_exp"]["r"]], width=bw, color="#f59e0b", label="Fresh EDAC vs Exp")
    ax_d.bar(xi + 0.5 * bw, [s2["korringa_vs_exp"]["r"], s6["korringa_vs_exp"]["r"], sn["korringa_vs_exp"]["r"]], width=bw, color="#2563eb", label="Korringa vs Exp")
    ax_d.bar(xi + 1.5 * bw, [s2["korringa_vs_fresh_edac"]["r"], s6["korringa_vs_fresh_edac"]["r"], sn["korringa_vs_fresh_edac"]["r"]], width=bw, color="#dc2626", label="Korringa vs fEDAC")
    ax_d.set_xticks(xi); ax_d.set_xticklabels(cats, fontsize=7.2)
    ax_d.set_ylim(0.0, 1.05)
    ax_d.set_ylabel("Pearson r", fontsize=8.0)
    ax_d.set_title("(d) Parity & Exp. Agreement Summary", fontweight="bold", fontsize=8.6, pad=5)
    ax_d.legend(fontsize=5.2, loc="upper right", frameon=True, framealpha=0.94, ncol=2)
    ax_d.grid(axis="y", alpha=0.22)

    sl = slice(8, 77)
    for ax_y, exp_k, pub_k, fr_k, kor_k, ttl in (
        (ys[1], "t_exp_ag", "t_edac_s2", "t_fresh_s2", "t_sim_s2", "(h) Taskin S-2 [110] Polar Cut"),
        (ys[2], "t_exp_pa", "t_edac_s6", "t_fresh_s6", "t_sim_s6", "(l) Taskin S-6 [110] Polar Cut"),
    ):
        ax_c = fig.add_axes([rx, ax_y + 0.012, rw, h_p - 0.020])
        ax_c.plot(th_t[sl], m._chi_display_norm(mp[exp_k])[sl, 0], "-", color="#0f172a", lw=1.45, label="Exp")
        ax_c.plot(th_t[sl], m._chi_display_norm(mp[pub_k])[sl, 0], "--", color="#0f766e", lw=1.25, label="Pub EDAC")
        ax_c.plot(th_t[sl], m._chi_display_norm(mp[fr_k])[sl, 0], "-.", color="#d97706", lw=1.25, label="Fresh EDAC")
        ax_c.plot(th_t[sl], m._chi_display_norm(mp[kor_k])[sl, 0], "-", color="#2563eb", lw=1.35, label="Korringa")
        ax_c.axhline(0.0, color="#94a3b8", ls=":", lw=0.6)
        ax_c.set_xlim(8, 76); ax_c.set_xlabel("Polar angle θ (°)", fontsize=7.6); ax_c.set_ylabel("Norm. χ(θ)", fontsize=7.6)
        ax_c.set_title(ttl, fontweight="bold", fontsize=8.4, pad=5)
        ax_c.legend(fontsize=5.4, loc="upper left", frameon=True, framealpha=0.92, ncol=2)
        ax_c.tick_params(labelsize=7.0); ax_c.grid(alpha=0.22)

    ax_p = fig.add_axes([rx, ys[3] + 0.012, rw, h_p - 0.020])
    exp_d = m._chi_display_norm(mp["f_exp"])
    cand_ph = [p for p in range(360) if (p >= 275 or p <= 20) and np.isfinite(exp_d[52:57, p]).any()]
    best_p = max(cand_ph, key=lambda p: float(np.nanmean(exp_d[51:58, p])))
    slf = slice(10, 75)
    ax_p.plot(th_f[slf], exp_d[slf, best_p], "-", color="#0f172a", lw=1.45, label=f"Exp (φ={best_p}°)")
    ax_p.plot(th_f[slf], m._chi_display_norm(mp["f_edac"])[slf, best_p], "--", color="#0f766e", lw=1.25, label="Pub EDAC")
    ax_p.plot(th_f[slf], m._chi_display_norm(mp["f_fresh"])[slf, best_p], "-.", color="#d97706", lw=1.25, label="Fresh EDAC")
    ax_p.plot(th_f[slf], m._chi_display_norm(mp["f_sim"])[slf, best_p], "-", color="#2563eb", lw=1.35, label="Korringa")
    ax_p.axvline(54.0, color="#7c3aed", ls=":", lw=0.9, alpha=0.8)
    ax_p.axvline(70.0, color="#16a34a", ls=":", lw=0.9, alpha=0.8)
    ax_p.axhline(0.0, color="#94a3b8", ls=":", lw=0.6)
    ax_p.set_xlim(10, 74); ax_p.set_xlabel("Polar angle θ (°)", fontsize=7.6); ax_p.set_ylabel("Norm. χ(θ)", fontsize=7.6)
    ax_p.set_title("(p) Frezza Sn 3d Cut (54° & 70° FF)", fontweight="bold", fontsize=8.4, pad=5)
    ax_p.legend(fontsize=5.4, loc="upper left", frameon=True, framealpha=0.92, ncol=2)
    ax_p.tick_params(labelsize=7.0); ax_p.grid(alpha=0.22)

    for p in (OUT_DIR / "fig_taskin_frezza_4row_edac_audit.png", ART_DIR / "fig_taskin_frezza_4row_edac_audit.png"):
        fig.savefig(p, dpi=200)
    plt.close(fig)
    print(f"Saved: {OUT_DIR / 'fig_taskin_frezza_4row_edac_audit.png'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replot", action="store_true")
    args = ap.parse_args()
    if args.replot:
        d = json.loads((OUT_DIR / "taskin_frezza_fresh_edac.json").read_text(encoding="utf-8"))
        plot_4row_audit(d)
    else:
        run_all()


if __name__ == "__main__":
    main()
