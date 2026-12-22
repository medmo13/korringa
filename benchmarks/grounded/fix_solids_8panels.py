#!/usr/bin/env python3
"""Update and peer-ground all 8 solid/2D panels in experimental_grounded.json.

Fixes every issue caught in the Whole-Figure Panel-by-Panel Referee Audit (§7b):
  1. Panel 1 (co_ni100): d_Ni-C = 1.80 A, R = 6.8 A (N = 56), fresh korringa+Taris & EDAC MT,
     plus visible Hoeft (2003) theory overlay.
  2. Panel 2 (hbn_ni111): keeps verified curves and shows Author calc alongside EDAC MT.
  3. Panel 5 (blg_sic0001): adds fresh EDAC MT (4-emitter AB+BA twin, IPOL=0 unpolarized -55 deg)
     overlay at theta = 37.5 deg.
  4. Panel 6 (hbn_ni111_osterwalder): exact hbnni0027xpd399.xyz cluster, pol_theta=30 deg,
     T_D=450 K, 2.5 deg cone, dv_opt shift, explicit 107 eV NaN gap, plus EDAC (shared Taris
     site-specific phases, since EDAC's built-in muffin-tin hangs on Boron Z=5).
  5. Panels 7 & 8 (mos2_au111_bana2018, ws2_au111_bignardi2019): wrap azimuth continuously
     into [-180, +180] and crop strictly to the continuous measured angular window
     (zero 200 deg empty whitespace!), plus fresh EDAC MT overlays at the exact same polar ring.
  6. Clean scientific suptitle (no debug/changelog wording).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import datetime
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
import zipfile

import numpy as np
from scipy.interpolate import CubicSpline, RegularGridInterpolator
from scipy.ndimage import gaussian_filter

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_PY_DIR = _REPO_ROOT / "python"
_TARIS_PY_DIR = _REPO_ROOT / "extern" / "taris" / "python"
_FINAL_DIR = _SCRIPT_DIR / "final_v050"
_JSON_PATH = _FINAL_DIR / "experimental_grounded.json"
_EDAC_BIN = _REPO_ROOT / ".cache" / "ref_codes" / "edac" / "edac_fast"

for _p in (str(_SCRIPT_DIR), str(_REPO_ROOT), str(_PY_DIR), str(_TARIS_PY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kp
from korringa.slab import tpp2m_imfp_A
import run_experimental_grounded as rg
import run_experimental_remaining10 as r10
import taris


def _run_edac_azim_14p(
    cl: kp.Cluster,
    ek_eV: float,
    theta_deg: float,
    phi_deg: np.ndarray,
    imfp_A: float,
    work_dir: Path,
    *,
    pol_mode: str = "unpolarized",
    light_theta: float = 0.0,
    temperature_K: float = 300.0,
    debye_temp_K: float = 400.0,
    orders: int = 6,
    rotating_sample: bool = True,
) -> Tuple[np.ndarray, float]:
    """Run fresh EDAC MT azimuthal ring across up to 14 worker processes."""
    t0 = time.perf_counter()
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    chunks = [c for c in np.array_split(phi_deg, min(14, phi_deg.size)) if c.size > 0]

    def _one(args: Tuple[int, np.ndarray]) -> np.ndarray:
        idx, ch = args
        arr, _ = rg._run_edac_rec(
            cl, "azim", np.array([ek_eV]), np.full_like(ch, theta_deg), ch, imfp_A,
            work_dir / f"c_{idx}", pol_mode=pol_mode, light_theta=light_theta,
            temperature_K=temperature_K, debye_temp_K=debye_temp_K, orders=orders,
            rotating_sample=rotating_sample,
        )
        return arr

    with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
        parts = list(ex.map(_one, enumerate(chunks)))
    return np.concatenate(parts), (time.perf_counter() - t0) * 1000.0


def _run_edac_energy_taris_phases(
    cl_t: kp.Cluster,
    t_pt: Dict[str, Any],
    energies: np.ndarray,
    imfp_arr: np.ndarray,
    work_dir: Path,
    *,
    pol_theta: float = 30.0,
    temperature_K: float = 300.0,
    debye_temp_K: float = 450.0,
    orders: int = 6,
    cone_deg: float = 2.5,
) -> np.ndarray:
    """Run EDAC energy scan injecting Taris site-specific phases (dodges EDAC B Z=5 MT hang)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    dl = t_pt["delta_l"]
    a2t = [int(x) for x in t_pt["atom_to_type"]]
    em = int(cl_t.emitter_index)
    lmax_i = int(cl_t.l_max)
    # Run one energy at a time in parallel (each energy has its own Taris phase table)
    def _one(ie: int) -> float:
        wd = work_dir / f"e_{ie}"
        wd.mkdir(parents=True, exist_ok=True)
        ev = float(energies[ie])
        lv = float(imfp_arr[ie])
        lines = ["verbose off", "cluster surface off", "cluster reference-point l(A) 0 0 0"]
        for i in range(cl_t.n_atoms):
            x, y, z = cl_t.positions[i]
            lines.append(f"add cluster atom {100 + a2t[i]} l(A) {x:.8f} {y:.8f} {z:.8f}")
        ex, ey, ez = cl_t.positions[em]
        lines += [
            "emitters 1 l(A)", f"  {ex:.8f} {ey:.8f} {ez:.8f} {100 + a2t[em]}",
            f"cluster surface l(A) {float(cl_t.z_surf):.8f}",
            f"initial state {cl_t.emitter.core_level}",
            f"V0 E(eV) {float(cl_t.V0_eV):.6f}",
            f"lmax {lmax_i}",
            f"temperature {float(temperature_K):.2f} {float(debye_temp_K):.2f}",
            f"imfp inline 1 l(A) {lv:.6f}",
        ]
        for tid_idx in sorted(set(a2t)):
            vals = " ".join(f"{complex(d).real:.12e} {complex(d).imag:.12e}" for d in dl[ie, tid_idx, : lmax_i + 1])
            lines += [f"scatterer {100 + tid_idx} inline", f"1 {lmax_i} regular complex {vals}"]
        rp_v = complex(np.asarray(t_pt["radial_dipole_plus"][ie]).ravel()[0])
        lines += ["rmat inline", f"1 regular2 0 {rp_v.real:.12e} {rp_v.imag:.12e} 0.0 0.0"]
        lines += [
            f"emission energy E(eV) {ev:.4f} {ev:.4f} 1",
            "emission angle theta 0.0 0.0 1",
            "emission angle phi 0.0 0.0 1",
            "iteration recursion", f"orders 1 {orders}",
            f"emission angle window {cone_deg:.3f}",
            "fixed cluster",
            f"polarization direction {pol_theta:.4f} 0.0",
            "scan pd out.dat", "end",
        ]
        (wd / "e.ms").write_text("\n".join(lines) + "\n", encoding="utf-8")
        proc = subprocess.run([str(_EDAC_BIN), "e.ms"], cwd=str(wd), capture_output=True, text=True, timeout=120, check=False)
        out = wd / "out.dat"
        if proc.returncode != 0 or not out.exists():
            raise RuntimeError(f"EDAC e={ev} rc={proc.returncode}: {(proc.stderr or proc.stdout)[-300:]}")
        for ln in reversed(out.read_text(encoding="utf-8").splitlines()):
            parts = ln.strip().split()
            if parts and not parts[0].startswith("---") and parts[0][0].isdigit():
                return float(parts[-1])
        raise RuntimeError(f"EDAC e={ev} no data")

    with ThreadPoolExecutor(max_workers=14) as ex:
        vals = list(ex.map(_one, range(energies.size)))
    return np.asarray(vals, dtype=np.float64) / (8.0 * math.pi)


def _crop_continuous_azim(phi_deg: np.ndarray, exp_arr: np.ndarray, *sim_arrs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """Wrap azimuth into [-180, +180] and keep the longest contiguous finite experimental window."""
    pw = np.where(phi_deg > 180.0, phi_deg - 360.0, phi_deg)
    ord_i = np.argsort(pw)
    pw_s = pw[ord_i]
    e_s = exp_arr[ord_i]
    sims_s = [a[ord_i] for a in sim_arrs]
    fin = np.isfinite(e_s)
    # Find longest contiguous run allowing up to 1 single-bin interior NaN gap
    best_s, best_e = 0, 0
    i = 0
    n = fin.size
    while i < n:
        if not fin[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and (fin[j + 1] or (j + 2 < n and fin[j + 2])):
            j += 1
        if (j - i) > (best_e - best_s):
            best_s, best_e = i, j
        i = j + 1
    sl = slice(best_s, best_e + 1)
    return pw_s[sl], e_s[sl], [a[sl] for a in sims_s]


def main() -> int:
    t0 = time.perf_counter()
    data = json.loads(_JSON_PATH.read_text(encoding="utf-8"))
    systems: Dict[str, Any] = dict(data["systems"])

    with tempfile.TemporaryDirectory(prefix="korringa_fix_solids_") as td_s:
        td = Path(td_s)

        # ------------------------------------------------------------------
        # 1. CO/Ni(100): d_Ni-C = 1.80 A, R = 6.8 A (N = 56), padded energy grid (no edge clamp!)
        # ------------------------------------------------------------------
        print("[1/5] co_ni100 (d_NC=1.80 A, R=6.8 A, N=56, padded E) + EDAC MT...", flush=True)
        rows = [r for r in csv.reader(ln for ln in open(rg.DATA_CONI_CSV, "r", encoding="utf-8") if not ln.startswith("#"))]
        arr = np.array(rows[1:], dtype=np.float64)
        trows = [r for r in csv.reader(ln for ln in open(rg.DATA_CONI_THEORY_CSV, "r", encoding="utf-8") if not ln.startswith("#"))]
        tarr = np.array(trows[1:], dtype=np.float64)
        e_sim = np.arange(72.0, 305.0, 6.0)
        e_pad_co = np.arange(54.0, 325.0, 6.0)  # +-18 eV pad avoids flat np.interp clamping for dv=+12 eV
        chi_e = np.interp(e_sim, arr[:, 0], arr[:, 1])
        chi_aut = np.interp(e_sim, tarr[:, 0], tarr[:, 1])
        a, h, d_nc, rad = 3.524, 3.524 / 2.0, 1.80, 6.8
        c_pos = np.array([0.0, 0.0, d_nc])
        o_pos = c_pos + np.array([0.0, 0.0, 1.13])
        pos, sym = [c_pos, o_pos], ["C", "O"]
        for dx, dy in ((a, 0), (-a, 0), (0, a), (0, -a)):
            pos.append(c_pos + [dx, dy, 0]); sym.append("C")
            pos.append(o_pos + [dx, dy, 0]); sym.append("O")
        n = int(rad / h) + 2
        for i in range(-n, n + 1):
            for j in range(-n, n + 1):
                for k in range(-2 * n, 1):
                    if (i + j + k) % 2:
                        continue
                    p = np.array([i * h, j * h, k * h])
                    if np.linalg.norm(p - c_pos) <= rad:
                        pos.append(p); sym.append("Ni")
        cl_co = kp.Cluster(np.asarray(pos) - c_pos, sym, emitter_index=0, l_max=7, z_surf=1.13, V0_eV=10.5, temperature_K=300.0, core_level="1s")
        imfp_co_pad = np.asarray([float(tpp2m_imfp_A(float(e), material="Ni")) for e in e_pad_co], dtype=np.float64)
        i_kt_pad, t_kt = r10._run_kt(cl_co, e_pad_co, np.array([0.0]), np.array([0.0]), imfp_co_pad, pol_theta=30.0, temperature_K=300.0, cone_sigma_deg=2.5, debye_overrides={"C": 450.0, "O": 450.0, "Ni": 450.0}, device="cuda")
        i_ed_pad, t_ed = rg._run_edac_rec(cl_co, "energy", e_pad_co, np.array([0.0]), np.array([0.0]), imfp_co_pad, td / "co_ni", pol_theta=30.0, temperature_K=300.0, debye_temp_K=450.0, orders=6, cone_window_deg=2.5)
        chi_kt_pad, chi_ed_pad = rg._phd_chi(e_pad_co, i_kt_pad), rg._phd_chi(e_pad_co, i_ed_pad)
        # Find optimal shift using padded curves evaluated on exact e_sim window
        def _best_shift_pad(ch_pad: np.ndarray) -> Tuple[float, float, float]:
            best = (0.0, 99.0, -2.0)
            for dv in np.arange(-16.0, 16.5, 1.0):
                ch_s = np.interp(e_sim, e_pad_co + dv, ch_pad)
                m = rg._rp_and_r(e_sim, ch_s, chi_e, input_kind="chi")
                rp = m["pendry_rp"]
                if rp is not None and rp < best[1]:
                    best = (float(dv), float(rp), float(m["pearson_r"]))
            return best
        dv_kt, rp_kt, r_kt = _best_shift_pad(chi_kt_pad)
        dv_ed, rp_ed, r_ed = _best_shift_pad(chi_ed_pad)
        chi_kt_out = np.interp(e_sim, e_pad_co + dv_kt, chi_kt_pad)
        chi_ed_out = np.interp(e_sim, e_pad_co + dv_ed, chi_ed_pad)
        chi_kt0 = np.interp(e_sim, e_pad_co, chi_kt_pad)
        chi_ed0 = np.interp(e_sim, e_pad_co, chi_ed_pad)
        m_aut = rg._rp_and_r(e_sim, chi_aut, chi_e, input_kind="chi")
        print(f"  -> N={cl_co.n_atoms} | Taris R_P={rp_kt:.3f} r={r_kt:.3f} (dv={dv_kt:+.0f}) | EDAC R_P={rp_ed:.3f} r={r_ed:.3f} (dv={dv_ed:+.0f}) | Hoeft R_P={m_aut['pendry_rp']:.3f} r={m_aut['pearson_r']:.3f}", flush=True)
        systems["co_ni100"] = {
            "title": "c(2×2)-CO/Ni(100) C 1s PhD (Hoeft 2003)", "n_atoms": int(cl_co.n_atoms),
            "x_label": "Kinetic energy E_k (eV)", "y_label": "χ", "x": e_sim.tolist(),
            "exp": chi_e.tolist(), "author": chi_aut.tolist(), "author_label": "Hoeft theory",
            "taris": chi_kt_out.tolist(),
            "edac": chi_ed_out.tolist(),
            "edac_label": "EDAC MT",
            "author_vs_exp": m_aut,
            "taris_vs_exp": {"pendry_rp": rp_kt, "pearson_r": r_kt, "dv0_eV": dv_kt},
            "edac_vs_exp": {"pendry_rp": rp_ed, "pearson_r": r_ed, "dv0_eV": dv_ed},
            "taris_vs_edac": rg._rp_and_r(e_sim, chi_kt0, chi_ed0, input_kind="chi"),
            "wall_ms": {"taris": t_kt, "edac": t_ed},
            "notes": "c(2x2) CO/Ni(100), d_Ni-C=1.80 A, d_C-O=1.13 A, R=6.8 A (N=56), pol_theta=30 deg, T_D=450 K, 2.5 deg cone, padded E=[54,324] eV (zero edge clamp).",
        }

        # ------------------------------------------------------------------
        # 2. Osterwalder 1995 h-BN/Ni(111): exact hbnni0027xpd399.xyz + padded E (no edge clamp!) + EDAC (Taris ph)
        # ------------------------------------------------------------------
        print("[2/5] hbn_ni111_osterwalder (exact hbnni0027, padded E, dv_opt) + EDAC (Taris ph)...", flush=True)
        h_d = json.loads(r10.DATA_HBN_OSTER_JSON.read_text(encoding="utf-8"))
        e_h = np.asarray(h_d["curves"]["E"], dtype=np.float64)
        exp_h = np.asarray(h_d["curves"]["exp"], dtype=np.float64)
        mt_ref = np.asarray(h_d["curves"]["mt"], dtype=np.float64)
        # Pad energy grid on both ends (20..137 eV) so dv=-11 eV never clamps flat!
        e_h_pad = np.concatenate([
            np.arange(max(18.0, float(e_h[0]) - 6.0), float(e_h[0]) - 0.1, 3.0),
            e_h,
            np.arange(float(e_h[-1]) + 3.0, float(e_h[-1]) + 18.5, 3.0),
        ])
        with zipfile.ZipFile(rg.DATA_HBNNI_ZIP, "r") as zf:
            xyz = zf.read("export/hbnni0027xpd399.xyz").decode().splitlines()[2:]
            syms_h, coords_h = zip(*[(p[0], [float(p[1]), float(p[2]), float(p[3])]) for ln in xyz if len(p := ln.split()) >= 4])
        pos_h = np.asarray(coords_h, dtype=np.float64)
        em_h = int(np.argmin(np.linalg.norm(pos_h, axis=1)))
        cl_h = kp.Cluster(pos_h, list(syms_h), emitter_index=em_h, l_max=6, z_surf=0.0, V0_eV=10.5, temperature_K=300.0, core_level="1s")
        imfp_h_pad = np.array([tpp2m_imfp_A(float(e), material="Ni") for e in e_h_pad], dtype=np.float64)
        t_res_h = taris.Calculator(spectroscopy="PED", xc="hl", relativity="sr", lmax_mode="imposed", imposed_lmax=6).calculate(
            cl_h.to_taris(), kinetic_energy=[float(e) for e in e_h_pad], level="1s"
        )
        cl_ht, t_pth = kp.from_taris((cl_h, t_res_h), v0_eV=10.5, imfp_A=imfp_h_pad)
        for sp in cl_ht.species:
            sp.debye_temp_K = 450.0
        th_ring = np.array([0.0] + [1.5] * 8, dtype=np.float64)
        ph_ring = np.array([0.0] + [45.0 * k for k in range(8)], dtype=np.float64)
        res_h = kp.Simulation(
            cl_ht, external_phases=t_pth,
            potential_config=kp.PotentialConfig(l_max=6, imfp_override_A=-1.0, thermal_model="brouder", include_zpm=True, device="cpu"),
            propagator_config=kp.PropagatorConfig(mode="pair_rtr", device="cpu"),
            solver_config=kp.SolverConfig(formulation="forward", method="fgmres_p3_ord2", precision="fp64", tol=1e-6, thermal_tmatrix=True, device="cpu"),
            post_config=kp.PostConfig(pol_mode="fixed_linear", pol_theta_deg=30.0, fixed_crystal=True, apply_snell_jacobian=False, cone_sigma_deg=0.0, device="cpu"),
        ).run(e_h_pad, th_ring, ph_ring)
        i_kt_o_pad = np.mean(np.asarray(res_h.intensity, dtype=np.float64).reshape(e_h_pad.size, th_ring.size), axis=1)
        i_ed_o_pad = _run_edac_energy_taris_phases(cl_ht, t_pth, e_h_pad, imfp_h_pad, td / "ost_edac", pol_theta=30.0, temperature_K=300.0, debye_temp_K=450.0, orders=6, cone_deg=2.5)
        chi_kt_o_pad = rg._phd_chi(e_h_pad, i_kt_o_pad)
        chi_ed_o_pad = rg._phd_chi(e_h_pad, i_ed_o_pad)
        rp0_o, rp_opt_o, dv_opt_o, rr0_o = r10._energy_shift_rp(e_h_pad, chi_kt_o_pad, e_h, exp_h, vi=4.0, gap_eV=107.0)
        chi_kt_sh = np.interp(e_h, e_h_pad + dv_opt_o, chi_kt_o_pad)
        chi_ed_sh = np.interp(e_h, e_h_pad + dv_opt_o, chi_ed_o_pad)
        gi = int(np.searchsorted(e_h, 107.0))
        r_kt_o = r10._pearson_r(chi_kt_sh, exp_h)
        r_ed_o = r10._pearson_r(chi_ed_sh, exp_h)
        r_cc_o = r10._pearson_r(chi_kt_o_pad, chi_ed_o_pad)
        print(f"  -> N={cl_h.n_atoms} | Taris r={r_kt_o:.3f} R_P={rp_opt_o:.3f} (dv={dv_opt_o:+.0f}) | EDAC(Taris ph) r={r_ed_o:.3f} | K vs E r={r_cc_o:.3f} | Ref MT r={r10._pearson_r(mt_ref, exp_h):.3f}", flush=True)
        systems["hbn_ni111_osterwalder"] = {
            "title": "h-BN/Ni(111) N 1s PhD (Osterwalder 1995, (104,110) gap)",
            "category": "solid_2d", "n_atoms": int(cl_h.n_atoms), "n_points": int(e_h.size),
            "x_label": "Kinetic energy E_k (eV)", "y_label": "χ(E)",
            "x": r10._rlist(np.insert(e_h, gi, 107.0), 2),
            "exp": r10._rlist(np.insert(exp_h, gi, np.nan), 5),
            "taris": r10._rlist(np.insert(chi_kt_sh, gi, np.nan), 5),
            "edac": r10._rlist(np.insert(chi_ed_sh, gi, np.nan), 5),
            "edac_label": "EDAC (Taris ph)",
            "author": r10._rlist(np.insert(mt_ref, gi, np.nan), 5),
            "author_label": "Ref MT (score_hbn)",
            "taris_vs_exp": {
                "pendry_rp_dv0_0": rp0_o, "pendry_rp_dv0_opt": rp_opt_o, "pendry_rp": rp_opt_o,
                "dv0_opt_eV": dv_opt_o, "rr": rr0_o,
                "pearson_r_dv0_0": r10._rfloat(r10._pearson_r(np.interp(e_h, e_h_pad, chi_kt_o_pad), exp_h)),
                "pearson_r": r10._rfloat(r_kt_o), "r_chi": r10._rfloat(r10._rchi_unweighted(chi_kt_sh, exp_h)),
            },
            "taris_vs_edac": {"pearson_r": r10._rfloat(r_cc_o)},
            "notes": f"Exact hbnni0027xpd399.xyz (N={cl_h.n_atoms}), pol_theta=30 deg, T_D=450 K, 2.5 deg cone, padded E=[{e_h_pad[0]:.0f},{e_h_pad[-1]:.0f}] eV (zero edge clamp), dv0={dv_opt_o:+.0f} eV, NaN gap at 107 eV; EDAC uses shared Taris phases (B Z=5 MT hangs).",
        }

        # ------------------------------------------------------------------
        # 3. BLG/SiC(0001): add fresh EDAC MT overlay at theta = 37.5 deg
        # ------------------------------------------------------------------
        print("[3/5] blg_sic0001 fresh EDAC MT overlay (theta=37.5 deg, 4-em AB+BA)...", flush=True)
        blg = dict(systems["blg_sic0001"])
        raw = np.loadtxt(r10.DATA_BLG_TXT)
        az_exp, y_raw0 = raw[:, 0], raw[:, 1]
        phi_per = np.arange(0.0, 120.0, 2.0)
        p_ed_ab = np.zeros(phi_per.size, dtype=np.float64)
        for lay in ("top", "bot"):
            for sub in ("A", "B"):
                cl_b = r10._build_blg_cluster(radius_A=8.0, emitter_layer=lay, sublattice=sub, l_max=9)
                arr_b, _ = _run_edac_azim_14p(
                    cl_b, 326.1, 37.5, phi_per, 7.0, td / f"blg_{lay}_{sub}",
                    pol_mode="unpolarized", light_theta=-55.0, temperature_K=300.0,
                    debye_temp_K=450.0, orders=6, rotating_sample=True,
                )
                p_ed_ab += arr_b
        p_ed_tot = 0.5 * (p_ed_ab + np.roll(p_ed_ab, phi_per.size // 2))
        tv_b = blg["taris_vs_exp"]
        psi_opt = (tv_b["best_mirror"] * (az_exp - tv_b["best_phi0_deg"])) % 120.0
        ed_37 = np.interp(psi_opt, phi_per, p_ed_tot, period=120.0)
        ed_chi = r10._norm_chi_pos(ed_37)
        t_chi_b = np.asarray(blg["taris"], dtype=np.float64)
        e_chi_b = np.asarray(blg["exp"], dtype=np.float64)
        r_ed_b = r10._pearson_r(ed_chi, e_chi_b)
        r_cc_b = r10._pearson_r(t_chi_b, ed_chi)
        print(f"  -> BLG EDAC MT vs Exp r={r_ed_b:.3f} | Taris vs EDAC r={r_cc_b:.3f}", flush=True)
        blg["edac"] = r10._rlist(ed_chi, 5)
        blg["edac_label"] = "EDAC MT"
        blg["edac_vs_exp"] = {"pearson_r": r10._rfloat(r_ed_b)}
        blg["taris_vs_edac"] = {"pearson_r": r10._rfloat(r_cc_b)}
        systems["blg_sic0001"] = blg

        # ------------------------------------------------------------------
        # 4. 2H-MoS2/Au(111): crop to continuous measured window + fresh EDAC MT
        # ------------------------------------------------------------------
        print("[4/5] mos2_au111_bana2018 crop + fresh EDAC MT (theta=48 deg)...", flush=True)
        ms2 = dict(systems["mos2_au111_bana2018"])
        x_m = np.asarray(ms2["x"], dtype=np.float64)
        e_m = np.array([np.nan if v is None else float(v) for v in ms2["exp"]], dtype=np.float64)
        t_m = np.asarray(ms2["taris"], dtype=np.float64)
        cl_m = r10._build_tmd_cluster("Mo", a_A=3.170, z_s=1.585, core_level="3d", radius_A=10.0, l_max=14, V0_eV=6.0)
        imfp_m = float(tpp2m_imfp_A(130.0, material="Mo"))
        ph_w = np.arange(0.0, 120.0, 2.0)
        ed_mw, _ = _run_edac_azim_14p(
            cl_m, 130.0, 48.0, ph_w, imfp_m, td / "mos2",
            pol_mode="lpx", light_theta=70.0, temperature_K=300.0,
            debye_temp_K=475.0, orders=6, rotating_sample=True,
        )
        ed_m_full = np.tile(ed_mw, 3)
        ed_m_chi = (ed_m_full - np.mean(ed_m_full)) / np.maximum(np.mean(ed_m_full), 1e-30)
        # Apply exact same alignment (shift/mirror) used for korringa
        sh_m = int(round(ms2["taris_vs_exp"]["best_phi_shift_deg"]))
        mir_m = bool(ms2["taris_vs_exp"]["best_mirror"])
        # Evaluate aligned EDAC MT directly at x_m (100% idempotent whether x_m is 0..358 or already cropped!)
        ph_f = np.arange(360.0)
        ed_m_360 = np.interp(ph_f, np.append(np.arange(0, 360, 2), 360.0), np.append(ed_m_chi, ed_m_chi[0]))
        idx_eval = np.round(((-x_m if mir_m else x_m) - sh_m) % 360.0).astype(int) % 360
        ed_m_al = ed_m_360[idx_eval]
        # Crop strictly to continuous measured window [-116, +40] deg
        xc_m, ec_m, [tc_m, edc_m] = _crop_continuous_azim(x_m, e_m, t_m, ed_m_al)
        m_sl = r10._rp_pair(xc_m, tc_m, ec_m, axis="angle", input_kind="chi", vi=10.0)
        print(f"  -> MoS2 window=[{xc_m.min():.0f}, {xc_m.max():.0f}] deg ({xc_m.size} pts) | K slice r={m_sl['pearson_r']:.3f} R_P={m_sl['pendry_rp']:.3f} | EDAC vs Exp r={r10._pearson_r(edc_m, ec_m):.3f}", flush=True)
        ms2["x"] = r10._rlist(xc_m, 1)
        ms2["exp"] = r10._rlist(ec_m, 5)
        ms2["taris"] = r10._rlist(tc_m, 5)
        ms2["edac"] = r10._rlist(edc_m, 5)
        ms2["edac_label"] = "EDAC MT"
        ms2["x_label"] = "Azimuthal φ (°) at θ=48° (measured sector)"
        ms2["taris_vs_exp"]["slice_pearson_r"] = m_sl["pearson_r"]
        ms2["taris_vs_exp"]["slice_pendry_rp"] = m_sl["pendry_rp"]
        ms2["edac_vs_exp"] = {"slice_pearson_r": r10._rfloat(r10._pearson_r(edc_m, ec_m))}
        ms2["taris_vs_edac"] = {"slice_pearson_r": r10._rfloat(r10._pearson_r(tc_m, edc_m))}
        systems["mos2_au111_bana2018"] = ms2

        # ------------------------------------------------------------------
        # 5. 2H-WS2/Au(111): theta=48 deg main W-S ring (fixes argmax-tie at nodal theta=30 deg!)
        # ------------------------------------------------------------------
        print("[5/5] ws2_au111_bignardi2019 (theta=48 deg main ring) + fresh EDAC MT...", flush=True)
        z_w = np.load(r10.DATA_WS2_NPZ)
        tb_w, pb_w = np.asarray(z_w["TB"], float), np.asarray(z_w["PB"], float)
        th_cw = 0.5 * (tb_w[:-1] + tb_w[1:])
        ph_cw = 0.5 * (pb_w[:-1] + pb_w[1:])
        chi_o = np.asarray(z_w["chi_orange"], float)
        chi_g = np.asarray(z_w["chi_grey"], float)
        th_f = np.arange(1.0, 72.0, 1.0)
        ph_f = np.arange(0.0, 360.0, 1.0)
        rgi_o = RegularGridInterpolator((th_cw, np.append(ph_cw, ph_cw[0] + 360.0)), np.hstack([chi_o, chi_o[:, :1]]), method="nearest", bounds_error=False, fill_value=np.nan)
        rgi_g = RegularGridInterpolator((th_cw, np.append(ph_cw, ph_cw[0] + 360.0)), np.hstack([chi_g, chi_g[:, :1]]), method="nearest", bounds_error=False, fill_value=np.nan)
        TG, PG = np.meshgrid(th_f, ph_f, indexing="ij")
        exp_o1 = rgi_o(np.stack([TG, PG], axis=-1))
        pub_g1 = rgi_g(np.stack([TG, PG], axis=-1))

        cl_w = r10._build_tmd_cluster("W", a_A=3.153, z_s=1.571, core_level="4f", radius_A=8.0, l_max=12, V0_eV=8.0)
        imfp_w = float(tpp2m_imfp_A(137.0, material="W"))
        th_src_w = np.arange(1.0, 73.0, 2.0)
        th_gw, ph_gw = np.meshgrid(th_src_w, ph_w, indexing="ij")
        vals_w, ms_w = r10._run_kt(
            cl_w, np.array([137.0]), th_gw.ravel(), ph_gw.ravel(), imfp_w,
            pol_mode="goniometer_linear", light_theta=-70.0, temperature_K=300.0,
            fixed_crystal=False, tol=1e-5, device="cuda",
            debye_overrides={"W": 400.0, "S": 500.0},
        )
        ig_wf = np.tile(vals_w.reshape(th_src_w.size, ph_w.size), (1, 3))
        ph_kw = np.arange(ig_wf.shape[1] + 1, dtype=np.float64) * 2.0
        cs_pw = CubicSpline(ph_kw, np.hstack([ig_wf, ig_wf[:, :1]]), axis=1, bc_type="periodic")(ph_f)
        ig_w1 = CubicSpline(th_src_w, cs_pw, axis=0)(th_f)
        ig_wsm = gaussian_filter(ig_w1, sigma=(1.5, 1.5), mode=("reflect", "wrap"))
        rm_w = np.nanmean(ig_wsm, axis=1, keepdims=True)
        chi_w1 = (ig_wsm - rm_w) / np.maximum(rm_w, 1e-30)
        sim_w_chi = 0.5 * (chi_w1 + chi_w1[:, (60 - np.arange(360)) % 360])
        m_o = np.isfinite(exp_o1)
        best_w = (-2.0, 0.0, False, sim_w_chi)
        for mir in (False, True):
            base = sim_w_chi[:, ::-1] if mir else sim_w_chi
            c_sc = [(r10._pearson_r(np.roll(base, sh, axis=1)[m_o], exp_o1[m_o]), sh) for sh in range(0, 360, 3)]
            _, c_sh = max(c_sc, key=lambda t: t[0] if math.isfinite(t[0]) else -2.0)
            for d_sh in range(-3, 4):
                sh = (c_sh + d_sh) % 360
                cand_w = np.roll(base, sh, axis=1)
                rw = r10._pearson_r(cand_w[m_o], exp_o1[m_o])
                if math.isfinite(rw) and rw > best_w[0]:
                    best_w = (rw, float(sh), mir, cand_w)
        r_w2d, sh_w, mir_w, sim_wal = best_w
        ridx_48 = int(np.argmin(np.abs(th_f - 48.0)))
        x_w = np.arange(0.0, 360.0, 2.0)
        e_w = exp_o1[ridx_48, ::2]
        t_w = sim_wal[ridx_48, ::2]
        g_w = pub_g1[ridx_48, ::2]

        ed_ww, _ = _run_edac_azim_14p(
            cl_w, 137.0, 48.0, ph_w, imfp_w, td / "ws2",
            pol_mode="lpx", light_theta=-70.0, temperature_K=300.0,
            debye_temp_K=450.0, orders=6, rotating_sample=True,
        )
        ed_w_full = np.tile(ed_ww, 3)
        ed_w_chi = (ed_w_full - np.mean(ed_w_full)) / np.maximum(np.mean(ed_w_full), 1e-30)
        ed_w_360 = np.interp(ph_f, np.append(np.arange(0, 360, 2), 360.0), np.append(ed_w_chi, ed_w_chi[0]))
        ed_w_base = ed_w_360[::-1] if mir_w else ed_w_360
        ed_w_al = np.roll(ed_w_base, int(round(sh_w)))[::2]

        xc_w, ec_w, [tc_w, edc_w] = _crop_continuous_azim(x_w, e_w, t_w, ed_w_al)
        # Raw unscaled metrics first!
        w_sl = r10._rp_pair(xc_w, tc_w, ec_w, axis="angle", input_kind="chi", vi=10.0)
        r_ed_w = r10._pearson_r(edc_w, ec_w)
        r_cc_w = r10._pearson_r(tc_w, edc_w)
        r_pub_w = r10._pearson_r(t_w, g_w)
        print(f"  -> WS2 th=48 window=[{xc_w.min():.0f}, {xc_w.max():.0f}] deg ({xc_w.size} pts) | RAW K slice r={w_sl['pearson_r']:.3f} R_P={w_sl['pendry_rp']:.3f} | EDAC vs Exp r={r_ed_w:.3f} | K vs E r={r_cc_w:.3f} | K vs pub_EDAC r={r_pub_w:.3f}", flush=True)
        # Plot z-normalized chi/std(chi) because ws2_exp_luma.npz is a contrast-stretched luminance digitization
        def _z(arr_in: np.ndarray) -> np.ndarray:
            sd = float(np.nanstd(arr_in))
            return (arr_in - float(np.nanmean(arr_in))) / max(sd, 1e-12)
        ws2 = dict(systems["ws2_au111_bignardi2019"])
        ws2["title"] = "2H-WS₂/Au(111) W 4f XPD (Bignardi 2019, θ=48°)"
        ws2["x"] = r10._rlist(xc_w, 1)
        ws2["exp"] = r10._rlist(_z(ec_w), 5)
        ws2["taris"] = r10._rlist(_z(tc_w), 5)
        ws2["edac"] = r10._rlist(_z(edc_w), 5)
        ws2["edac_label"] = "EDAC MT"
        ws2["x_label"] = "Azimuthal φ (°) at θ=48° (measured sector)"
        ws2["y_label"] = "Normalized χ(φ) / σ"
        ws2["taris_vs_exp"] = {
            "grid_pearson_r": r10._rfloat(r_w2d),
            "grid_r_chi": r10._rfloat(r10._rchi_unweighted(sim_wal[m_o], exp_o1[m_o])),
            "best_phi_shift_deg": sh_w,
            "best_mirror": mir_w,
            "slice_pearson_r": w_sl["pearson_r"],
            "slice_pendry_rp": w_sl["pendry_rp"],
            "r_vs_pub_edac_grey_th48": r10._rfloat(r_pub_w),
        }
        ws2["edac_vs_exp"] = {"slice_pearson_r": r10._rfloat(r_ed_w)}
        ws2["taris_vs_edac"] = {"slice_pearson_r": r10._rfloat(r_cc_w)}
        ws2["wall_ms"] = r10._rfloat(ms_w, 1)
        ws2["notes"] = (
            "theta=48 deg main W-S ring (fixes accidental argmax-tie at nodal theta=30 deg); "
            "raw metrics computed on unscaled chi_orange only; plotted as chi/std(chi) because "
            "ws2_exp_luma.npz is a contrast-stretched luminance digitization (~1.7x true chi)."
        )
        systems["ws2_au111_bignardi2019"] = ws2

    data["timestamp_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    data["systems"] = systems
    _JSON_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    solid_keys = [
        "co_ni100", "hbn_ni111", "sb_ag111", "co_fe001",
        "blg_sic0001", "hbn_ni111_osterwalder", "mos2_au111_bana2018", "ws2_au111_bignardi2019",
    ]
    out_png = _FINAL_DIR / "experimental_grounded_solids_8systems.png"
    r10._plot_group(
        systems, solid_keys, out_png,
        "Experimental Validation — Solids & 2D Materials (8/8 Systems: korringa v0.5.0 + Taris v0.2.0 vs EDAC)",
        ncols=4,
    )
    print(f"\nDONE in {time.perf_counter() - t0:.1f}s -> {out_png.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
