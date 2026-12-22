#!/usr/bin/env python3
"""Modern 2023-2025 Literature-Grounded XPD Benchmarks (Phase 4A).

Implements two reproducible, non-relativistic / non-spin-polarized modern benchmarks
audited verbatim in biblio/LITERATURE_BENCHMARK_AUDIT.md §5:

  M1 — beta12 Borophene / Ag(111), B 1s (E_k = 135 eV, hnu = 325 eV)
       Bignardi, Pozzo, Alfe, Baraldi et al., Surf. Interfaces 51, 104791 (2024)
       [doi:10.1016/j.surfin.2024.104791]
       - Exact (1 x sqrt(3)) beta12 cell (a = 2.948 A, b = 5.106 A, B-B = 1.702 A)
         floating d = 2.35 A above 2-layer Ag(111) (d_Ag111 = 2.407 A).
       - All 3 inequivalent emitters: B1 (CN=6), B2 (CN=5), B3 (CN=4),
         summed over 3 equivalent rotated domains (0, 120, 240 deg).
       - Fresh EDAC (1/(8*pi) normalized) vs Korringa v0.5.0 + Taris v0.2.0
         dense 2x2 deg stereograms (gray_r + magma |Delta chi| diff per §9).
       - Buckling sweep Delta_z = 0.00..0.18 A (0.02 A step, matching Fig. 5)
         and 3x3 CN site-discrimination Pearson-r matrix.

  M2 — Si(100) 2p High-KE l_max Convergence (E_final = 5880 eV, hnu = 6000 eV, theta = 5 deg)
       Vo, Sebilleau, Winkelmann, Schonhense, Minar et al., npj Comput. Mater. 11, 159 (2025)
       [doi:10.1038/s41524-025-01653-y, Fig. 4]
       - Bulk-terminated diamond-cubic Si(100) (a = 5.431 A), unpolarized light.
       - Azimuthal scan (theta = 5 deg, phi = 0..90 deg, 2 deg step) across
         l_max = 4, 8, 12, 16, 20, 24 on Korringa GPU + Taris HL (plus EDAC check at l_max=4,8).
       - Note: Full 6 keV CDAD maps require relativistic Bloch-wave SPRKKR;
         here we benchmark the exact non-rel cluster l_max convergence study of Fig. 4.

Outputs:
  - benchmarks/grounded/final_v050/modern_xpd_2023_2025.json
  - benchmarks/grounded/final_v050/fig_modern_M1_borophene2024.png
  - benchmarks/grounded/final_v050/fig_modern_M1M2_curves.png
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import datetime
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_PY_DIR = _REPO_ROOT / "python"
_TARIS_PY_DIR = _REPO_ROOT / "extern" / "taris" / "python"
_OUT_DIR = _SCRIPT_DIR / "final_v050"
_JSON_PATH = _OUT_DIR / "modern_xpd_2023_2025.json"
_EDAC_BIN = _REPO_ROOT / ".cache" / "ref_codes" / "edac" / "edac_fast"

for _p in (str(_REPO_ROOT), str(_PY_DIR), str(_TARIS_PY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kp
from korringa.slab import tpp2m_imfp_A
import taris


# ---------------------------------------------------------------------------
# Metrics & Helpers
# ---------------------------------------------------------------------------

def _r_mscd_eq14(calc: np.ndarray, ref: np.ndarray) -> float:
    c = np.asarray(calc, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    m = np.isfinite(c) & np.isfinite(r)
    if np.sum(m) < 3:
        return float("nan")
    den = float(np.sum(c[m] ** 2 + r[m] ** 2))
    return float(np.sum((c[m] - r[m]) ** 2) / den) if den > 1e-30 else 0.0


def _pearson(calc: np.ndarray, ref: np.ndarray) -> float:
    c = np.asarray(calc, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    m = np.isfinite(c) & np.isfinite(r)
    if np.sum(m) < 3:
        return float("nan")
    cm = c[m] - float(np.mean(c[m]))
    rm = r[m] - float(np.mean(r[m]))
    den = float(np.linalg.norm(cm) * np.linalg.norm(rm))
    return float(np.dot(cm, rm) / den) if den > 1e-24 else 0.0


def _ring_chi(ig: np.ndarray) -> np.ndarray:
    """EDAC-style per-polar-ring anisotropy chi(theta, phi) = (I - I0(theta)) / I0(theta)."""
    a = np.asarray(ig, dtype=np.float64)
    m = np.mean(a, axis=-1, keepdims=True)
    return (a - m) / np.maximum(m, 1e-30)


def _rfloat(v: Optional[float], n: int = 5) -> Optional[float]:
    if v is None or not math.isfinite(float(v)):
        return None
    return round(float(v), n)


# ---------------------------------------------------------------------------
# Fresh EDAC Runner (1/(8*pi) normalized, matches run_literature_benchmark_suite)
# ---------------------------------------------------------------------------

def _run_edac_grid_single(
    cl: kp.Cluster,
    ek_eV: float,
    th_1d: np.ndarray,
    ph_1d: np.ndarray,
    imfp_A: float,
    work_dir: Path,
    *,
    phase_table: Optional[Dict[str, Any]] = None,
    pol_mode: str = "linear",
    order_max: int = 5,
    iter_method: str = "recursion",
    timeout_s: float = 180.0,
) -> np.ndarray:
    work_dir.mkdir(parents=True, exist_ok=True)
    em_idx = int(cl.emitter_index)
    em_sp = cl.species[int(cl.species_ids[em_idx])]
    ex, ey, ez = cl.positions[em_idx]
    use_a2t = phase_table is not None and "atom_to_type" in phase_table
    a2t = [int(x) for x in phase_table["atom_to_type"]] if use_a2t else []
    em_id_str = str(100 + a2t[em_idx]) if use_a2t else str(int(em_sp.z_atomic))
    lines = ["verbose off", "cluster surface off", "cluster reference-point l(A) 0 0 0"]
    for i in range(cl.n_atoms):
        x, y, z = cl.positions[i]
        atom_tok = str(100 + a2t[i]) if use_a2t else cl.symbols[i]
        lines.append(f"add cluster atom {atom_tok} l(A) {x:.8f} {y:.8f} {z:.8f}")
    out_file = work_dir / "edac_grid.out"
    lines.extend([
        "emitters 1 l(A)",
        f"  {ex:.8f} {ey:.8f} {ez:.8f} {em_id_str}",
        f"cluster surface l(A) {float(cl.z_surf):.8f}",
        f"initial state {cl.emitter.core_level}",
        f"V0 E(eV) {float(cl.V0_eV):.6f}",
        f"lmax {int(cl.l_max)}",
        "temperature 0.00 300.00",
        f"imfp inline 1 l(A) {float(imfp_A):.6f}",
    ])
    if phase_table is not None:
        dl = phase_table["delta_l"]
        lmax_i = int(cl.l_max)
        if use_a2t:
            for tid_idx in sorted(set(a2t)):
                tid = 100 + tid_idx
                vals = " ".join(f"{complex(d).real:.12e} {complex(d).imag:.12e}" for d in dl[0, tid_idx, : lmax_i + 1])
                lines.extend([f"scatterer {tid} inline", f"1 {lmax_i} regular complex {vals}"])
        else:
            for sid, sp in enumerate(cl.species):
                vals = " ".join(f"{complex(d).real:.12e} {complex(d).imag:.12e}" for d in dl[0, sid, : lmax_i + 1])
                lines.extend([f"scatterer {int(sp.z_atomic)} inline", f"1 {lmax_i} regular complex {vals}"])
        l0_map = {"1s": 0, "2s": 0, "2p": 1, "3p": 1, "3d": 2, "4f": 3}
        l0 = l0_map.get(str(cl.emitter.core_level).lower(), 0)
        rp_v = complex(np.asarray(phase_table["radial_dipole_plus"][0]).ravel()[0])
        rm_arr = np.asarray(phase_table.get("radial_dipole_minus", [0.0])[0]).ravel()
        # In EDAC's regular2 layout: for l0==0, slot 0 holds (l0+1) and slot 1 is unused;
        # for l0>0, slot 0 holds (l0-1) and slot 1 holds (l0+1).
        if l0 == 0:
            r0, r1 = rp_v, 0.0j
        else:
            r0 = complex(rm_arr[0]) if rm_arr.size > 0 else 0.0j
            r1 = rp_v
        lines.extend(["rmat inline", f"1 regular2 {l0} {r0.real:.12e} {r0.imag:.12e} {r1.real:.12e} {r1.imag:.12e}"])
    else:
        lines.append("muffin-tin")
    lines.extend([
        f"emission energy E(eV) {float(ek_eV):.4f} {float(ek_eV):.4f} 1",
        f"emission angle theta {float(th_1d[0]):.4f} {float(th_1d[-1]):.4f} {th_1d.size}",
        f"emission angle phi {float(ph_1d[0]):.4f} {float(ph_1d[-1]):.4f} {ph_1d.size}",
    ])
    if iter_method == "exact":
        lines.extend(["iteration exact", "orders 1 1"])
    else:
        lines.extend([f"iteration {iter_method}", f"orders 1 {int(order_max)}"])
    lines.extend(["emission angle window 0", "fixed cluster"])
    if pol_mode == "linear":
        lines.append("polarization direction 0.0 0.0")
    lines.extend([f"scan pd {out_file.name}", "end"])
    in_file = work_dir / "edac_grid.ms"
    in_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    proc = subprocess.run(
        [str(_EDAC_BIN), in_file.name],
        cwd=str(work_dir), capture_output=True, text=True, timeout=timeout_s, check=False,
    )
    if proc.returncode != 0 or not out_file.exists():
        raise RuntimeError(f"EDAC rc={proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}")
    vals: List[float] = []
    for ln in out_file.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("---") or s.startswith("theta") or s.startswith("phi") or s.startswith("end"):
            continue
        parts = s.split()
        # 2D scan prints (theta, phi, I); 1D scan prints (phi, I)
        min_cols = 3 if (th_1d.size >= 2 and ph_1d.size >= 2) else 2
        if len(parts) >= min_cols:
            try:
                float(parts[0])
                vals.append(float(parts[-1]))
            except ValueError:
                continue
    expected = th_1d.size * ph_1d.size
    if len(vals) != expected:
        raise RuntimeError(f"EDAC returned {len(vals)} vals, expected {expected}")
    return np.asarray(vals, dtype=np.float64).reshape(th_1d.size, ph_1d.size) / (8.0 * math.pi)


def _run_edac_grid(
    cl: kp.Cluster,
    ek_eV: float,
    th_1d: np.ndarray,
    ph_1d: np.ndarray,
    imfp_A: float,
    work_dir: Path,
    *,
    phase_table: Optional[Dict[str, Any]] = None,
    pol_mode: str = "linear",
    order_max: int = 5,
    iter_method: str = "recursion",
    timeout_s: float = 180.0,
    n_workers: int = 14,
) -> Tuple[np.ndarray, float]:
    """Run fresh EDAC_14P by splitting contiguous polar rings (or phi if single theta)."""
    t0 = time.perf_counter()
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    if th_1d.size >= 2:
        nw = min(n_workers, th_1d.size)
        chunks = [c for c in np.array_split(th_1d, nw) if c.size > 0]
        with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
            futs = [
                ex.submit(
                    _run_edac_grid_single, cl, ek_eV, ch, ph_1d, imfp_A,
                    work_dir / f"chunk_{idx}", phase_table=phase_table,
                    pol_mode=pol_mode, order_max=order_max,
                    iter_method=iter_method, timeout_s=timeout_s,
                )
                for idx, ch in enumerate(chunks)
            ]
            parts = [f.result() for f in futs]
        arr = np.vstack(parts)
    else:
        nw = min(n_workers, ph_1d.size)
        chunks = [c for c in np.array_split(ph_1d, nw) if c.size > 0]
        with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
            futs = [
                ex.submit(
                    _run_edac_grid_single, cl, ek_eV, th_1d, ch, imfp_A,
                    work_dir / f"chunk_{idx}", phase_table=phase_table,
                    pol_mode=pol_mode, order_max=order_max,
                    iter_method=iter_method, timeout_s=timeout_s,
                )
                for idx, ch in enumerate(chunks)
            ]
            parts = [f.result() for f in futs]
        arr = np.hstack(parts)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return arr, wall_ms


def _run_korringa_taris(
    cl: kp.Cluster,
    ek_eV: float,
    th_1d: np.ndarray,
    ph_1d: np.ndarray,
    imfp_A: float,
    *,
    pol_mode: str = "fixed_linear",
    device: str = "cuda",
    temperature_K: float = 0.0,
    tol: float = 1e-5,
) -> Tuple[np.ndarray, float, kp.Cluster, Dict[str, Any]]:
    t0 = time.perf_counter()
    t_res = taris.Calculator(
        spectroscopy="PED", xc="hl", relativity="sr",
        lmax_mode="imposed", imposed_lmax=int(cl.l_max),
    ).calculate(cl.to_taris(), kinetic_energy=[float(ek_eV)], level=cl.emitter.core_level)
    cl_t, t_pt = kp.from_taris((cl, t_res), v0_eV=float(cl.V0_eV), imfp_A=float(imfp_A))
    pot = kp.PotentialConfig(
        l_max=int(cl.l_max), imfp_override_A=float(imfp_A),
        thermal_model=("brouder" if temperature_K > 0 else "static"),
        include_zpm=(temperature_K > 0), device=device,
    )
    prop = kp.PropagatorConfig(mode="pair_rtr", device=device)
    solv = kp.SolverConfig(
        formulation="forward", method="fgmres_p3_ord2", precision="fp64",
        tol=tol, thermal_tmatrix=(temperature_K > 0), device=device,
    )
    post = kp.PostConfig(
        pol_mode=pol_mode, pol_theta_deg=0.0, pol_phi_deg=0.0,
        fixed_crystal=True, apply_snell_jacobian=False, cone_sigma_deg=0.0, device=device,
    )
    tg, pg = np.meshgrid(th_1d, ph_1d, indexing="ij")
    res = kp.Simulation(
        cl_t, external_phases=t_pt, potential_config=pot,
        propagator_config=prop, solver_config=solv, post_config=post,
    ).run(np.array([float(ek_eV)]), tg.ravel(), pg.ravel())
    arr = np.asarray(res.intensity, dtype=np.float64).reshape(th_1d.size, ph_1d.size)
    return arr, (time.perf_counter() - t0) * 1000.0, cl_t, t_pt


# ---------------------------------------------------------------------------
# M1: beta12 Borophene / Ag(111) Builder (Exact 5-atom cell, d = 2.35 A)
# ---------------------------------------------------------------------------

def _build_beta12_borophene_ag111(
    site_cn: int,
    *,
    radius_A: float = 6.2,
    buckling_A: float = 0.0,
    d_b_ag_A: float = 2.35,
    l_max: int = 8,
    V0_eV: float = 10.0,
) -> kp.Cluster:
    """Build beta12 borophene/Ag(111) cluster centered on CN=6 (B1), CN=5 (B2), or CN=4 (B3).

    Exact lattice from Bignardi et al., Surf. Interfaces 51, 104791 (2024):
      Ag(111) PBE a_Ag = 2.948 A, d_Ag111 = a_Ag * sqrt(2/3) = 2.4070 A.
      beta12 rectangular cell: (a, sqrt(3)*a) = (2.948, 5.106) A, B-B = 1.702 A.
      5 B atoms per cell: CN=6 at (0.5, 0.5), CN=5 at (0, 1/3) & (0, 2/3), CN=4 at (0.5, 1/6) & (0.5, 5/6).
      Buckling amplitude Delta_z = z_max - z_min applied linearly by CN:
        CN=6 at -Delta_z/2 (closest to Ag), CN=5 at 0, CN=4 at +Delta_z/2 (highest).
    """
    a = 2.948
    b = math.sqrt(3.0) * a
    d_ag = a * math.sqrt(2.0 / 3.0)
    b_sites = [
        (0.5, 1.0 / 6.0, 4),
        (0.0, 1.0 / 3.0, 5),
        (0.5, 0.5,       6),
        (0.0, 2.0 / 3.0, 5),
        (0.5, 5.0 / 6.0, 4),
    ]
    z_offset_map = {6: -0.5 * buckling_A, 5: 0.0, 4: +0.5 * buckling_A}
    # Pick emitter fractional coords in unit cell (0, 0)
    em_u, em_v, _ = next(s for s in b_sites if s[2] == site_cn)
    em_xy = np.array([em_u * a, em_v * b])
    em_z = d_b_ag_A + z_offset_map[site_cn]

    pos: List[List[float]] = []
    sym: List[str] = []
    # Borophene layer
    for ix in range(-3, 4):
        for iy in range(-2, 3):
            for u, v, cn in b_sites:
                p = np.array([(ix + u) * a - em_xy[0], (iy + v) * b - em_xy[1], d_b_ag_A + z_offset_map[cn] - em_z])
                if float(np.linalg.norm(p)) <= radius_A + 1e-6:
                    pos.append(p.tolist())
                    sym.append("B")
    # 2 layers of Ag(111) below (centered relative to emitter)
    a1 = np.array([a, 0.0])
    a2 = np.array([0.5 * a, 0.5 * math.sqrt(3.0) * a])
    for il in range(2):
        z = -il * d_ag - em_z
        sh = (il % 3) * (a1 + a2) / 3.0
        for i in range(-4, 5):
            for j in range(-4, 5):
                xy = i * a1 + j * a2 + sh - em_xy
                p = np.array([xy[0], xy[1], z])
                if float(np.linalg.norm(p)) <= radius_A + 1e-6:
                    pos.append(p.tolist())
                    sym.append("Ag")
    pos_arr = np.asarray(pos, dtype=np.float64)
    em_idx = int(np.argmin(np.linalg.norm(pos_arr, axis=1)))
    assert sym[em_idx] == "B"
    # z_surf at top of borophene layer (relative to emitter)
    z_surf = float(np.max(pos_arr[:, 2])) + 0.3
    return kp.Cluster(
        pos_arr, sym, emitter_index=em_idx, l_max=l_max,
        z_surf=max(z_surf, 0.3), V0_eV=V0_eV, temperature_K=0.0, core_level="1s",
    )


def _three_domain_average(ig_360: np.ndarray) -> np.ndarray:
    """Average 3 equivalent rotational domains (0, 120, 240 deg) of beta12 on Ag(111)."""
    n_ph = ig_360.shape[1]
    assert n_ph % 3 == 0
    s1 = n_ph // 3
    return (ig_360 + np.roll(ig_360, s1, axis=1) + np.roll(ig_360, 2 * s1, axis=1)) / 3.0


def run_m1_borophene2024() -> Dict[str, Any]:
    ek = 135.0
    imfp = float(tpp2m_imfp_A(ek, material="Ag"))
    th_1d = np.arange(2.0, 72.0, 2.0)   # 35 polar rings (2 deg native)
    ph_1d = np.arange(0.0, 360.0, 2.0)  # 180 azimuthal angles (2 deg native)
    # Only need 0..118 deg if we apply 3-domain average? Wait: a single domain is only C2v,
    # so 3-domain average of 0..358 deg at 0/120/240 is EXACTLY 3-fold periodic over 0..118 deg!
    # Therefore computing ph_w = 0..118 deg and summing 0/120/240 over full domain is identical to
    # computing full 360 deg on 1 domain and rolling by 120/240 deg!
    # Here we compute full 360 deg on Korringa GPU (fast!) and 3-domain avg for both codes.
    edac_work = _REPO_ROOT / ".cache" / "modern_xpd_edac" / "m1"

    sites = [(6, "B1 (CN=6)"), (5, "B2 (CN=5)"), (4, "B3 (CN=4)")]
    out_sites: Dict[str, Any] = {}
    chi_k_map: Dict[int, np.ndarray] = {}
    chi_e_map: Dict[int, np.ndarray] = {}

    for cn, label in sites:
        cl = _build_beta12_borophene_ag111(cn, radius_A=6.2, buckling_A=0.0, l_max=8, V0_eV=10.0)
        # Note: inject shared Taris phase shifts into EDAC_14P (EDAC's built-in muffin-tin
        # solver hangs on Boron Z=5). Both codes use identical normal-incidence linear z pol.
        ik, ms_k, cl_t, t_pt = _run_korringa_taris(cl, ek, th_1d, ph_1d, imfp, pol_mode="fixed_linear", device="cuda")
        ie, ms_e = _run_edac_grid(
            cl_t, ek, th_1d, ph_1d, imfp, edac_work / f"cn{cn}",
            phase_table=t_pt, pol_mode="linear", order_max=8,
        )
        ik3 = _three_domain_average(ik)
        ie3 = _three_domain_average(ie)
        ck = _ring_chi(ik3)
        ce = _ring_chi(ie3)
        chi_k_map[cn] = ck
        chi_e_map[cn] = ce
        r_p = _pearson(ck, ce)
        r_i = _r_mscd_eq14(ck, ce)
        rms_d = float(np.sqrt(np.mean((ck - ce) ** 2)))
        out_sites[f"CN{cn}"] = {
            "label": label,
            "n_atoms": int(cl.n_atoms),
            "l_max": 8,
            "korringa_ms": _rfloat(ms_k, 1),
            "edac_14p_ms": _rfloat(ms_e, 1),
            "speedup_vs_edac_14p": _rfloat(ms_e / max(ms_k, 1e-3), 2),
            "pearson_r_vs_edac": _rfloat(r_p),
            "r_mscd_eq14_vs_edac": _rfloat(r_i),
            "rms_delta_chi": _rfloat(rms_d),
            "chi_korringa": ck.tolist(),
            "chi_edac": ce.tolist(),
        }
        print(f"  [M1 {label}] N={cl.n_atoms} | Korringa {ms_k:.0f} ms vs EDAC_14P {ms_e:.0f} ms ({ms_e/ms_k:.2f}x) | r={r_p:.4f} R_I={r_i:.4f}", flush=True)

    # 3x3 Site-discrimination Pearson-r matrix (Korringa vs Korringa & Korringa vs EDAC)
    cns = [6, 5, 4]
    disc_k_vs_e = [[_rfloat(_pearson(chi_k_map[c1], chi_e_map[c2]), 4) for c2 in cns] for c1 in cns]
    disc_k_vs_k = [[_rfloat(_pearson(chi_k_map[c1], chi_k_map[c2]), 4) for c2 in cns] for c1 in cns]

    # Buckling sensitivity sweep Delta_z = 0.00..0.18 A (0.02 A steps, matching Fig. 5 of Surfin 2024)
    # Score Korringa(Delta_z) against flat EDAC(0.00 A) reference for B1 (CN=6) and B3 (CN=4)
    buck_dz = np.arange(0.0, 0.181, 0.02)
    buckling_curves: Dict[str, List[float]] = {"CN6_RI": [], "CN4_RI": [], "CN6_r": [], "CN4_r": []}
    for cn in (6, 4):
        ref_edac_chi = chi_e_map[cn]
        ref_k0_chi = chi_k_map[cn]
        buckling_curves[f"CN{cn}_RI_vs_self"] = []
        for dz in buck_dz:
            cl_b = _build_beta12_borophene_ag111(cn, radius_A=6.2, buckling_A=float(dz), l_max=8, V0_eV=10.0)
            ik_b, _, _, _ = _run_korringa_taris(cl_b, ek, th_1d, ph_1d, imfp, pol_mode="fixed_linear", device="cuda")
            ck_b = _ring_chi(_three_domain_average(ik_b))
            buckling_curves[f"CN{cn}_RI"].append(round(_r_mscd_eq14(ck_b, ref_edac_chi), 5))
            buckling_curves[f"CN{cn}_r"].append(round(_pearson(ck_b, ref_edac_chi), 5))
            buckling_curves[f"CN{cn}_RI_vs_self"].append(round(_r_mscd_eq14(ck_b, ref_k0_chi), 5))
    print(f"  [M1 buckling sweep] CN6 R_I(0..0.18): {buckling_curves['CN6_RI']}", flush=True)
    print(f"  [M1 buckling sweep] CN4 R_I(0..0.18): {buckling_curves['CN4_RI']}", flush=True)

    return {
        "title": "β₁₂ Borophene / Ag(111) B 1s (135 eV, Surf. Interfaces 2024)",
        "doi": "10.1016/j.surfin.2024.104791",
        "ek_eV": ek,
        "imfp_A": _rfloat(imfp, 3),
        "theta_deg": th_1d.tolist(),
        "phi_deg": ph_1d.tolist(),
        "sites": out_sites,
        "cns": cns,
        "disc_matrix_korringa_vs_edac": disc_k_vs_e,
        "disc_matrix_korringa_vs_korringa": disc_k_vs_k,
        "buckling_dz_A": [round(float(x), 3) for x in buck_dz],
        "buckling_curves": buckling_curves,
    }


# ---------------------------------------------------------------------------
# M2: Si(100) 2p High-KE l_max Convergence (npj Comput. Mater. 2025 Fig. 4)
# ---------------------------------------------------------------------------

def _build_si100_cluster(radius_A: float = 6.0, l_max: int = 16) -> kp.Cluster:
    a = 5.431
    basis = np.array([
        [0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0],
        [0.25, 0.25, 0.25], [0.25, 0.75, 0.75], [0.75, 0.25, 0.75], [0.75, 0.75, 0.25],
    ], dtype=np.float64)
    pts = []
    for ix in range(-2, 3):
        for iy in range(-2, 3):
            for iz in range(-3, 1):
                for b in basis:
                    p = (np.array([ix, iy, iz], dtype=np.float64) + b) * a
                    if p[2] <= 1e-6:
                        pts.append(p)
    arr = np.asarray(pts, dtype=np.float64)
    # Pick emitter at second plane down (~ -a/2) closest to origin in xy
    z_em = -0.5 * a
    cand = np.where(np.abs(arr[:, 2] - z_em) < 0.05)[0]
    em_idx = int(cand[int(np.argmin(arr[cand, 0] ** 2 + arr[cand, 1] ** 2))])
    rel = arr - arr[em_idx]
    keep = np.linalg.norm(rel, axis=1) <= radius_A + 1e-6
    sub = rel[keep]
    new_em = int(np.argmin(np.linalg.norm(sub, axis=1)))
    z_surf = float(np.max(sub[:, 2])) + 0.5
    return kp.Cluster(
        sub, ["Si"] * len(sub), emitter_index=new_em, l_max=l_max,
        z_surf=z_surf, V0_eV=12.0, temperature_K=0.0, core_level="2p",
    )


def run_m2_si100_npj2025() -> Dict[str, Any]:
    ek = 5880.0
    imfp = float(tpp2m_imfp_A(ek, material="Si"))
    th_1d = np.array([5.0], dtype=np.float64)
    ph_1d = np.arange(0.0, 92.0, 2.0, dtype=np.float64)  # C4 azimuthal wedge (matches Fig. 4 style)
    lmax_list = [4, 8, 12, 16, 20, 24]
    curves_k: Dict[int, np.ndarray] = {}
    times_k: Dict[int, float] = {}
    n_at = 0
    pts_cache: Dict[int, Tuple[kp.Cluster, Dict[str, Any]]] = {}
    for lm in lmax_list:
        cl = _build_si100_cluster(radius_A=5.8, l_max=lm)
        n_at = int(cl.n_atoms)
        ik, ms_k, cl_t, t_pt = _run_korringa_taris(cl, ek, th_1d, ph_1d, imfp, pol_mode="fixed_linear", device="cuda")
        pts_cache[lm] = (cl_t, t_pt)
        curves_k[lm] = _ring_chi(ik)[0]
        times_k[lm] = ms_k
        print(f"  [M2 Si(100) 2p 5880 eV] N={n_at} l_max={lm:2d} | Korringa GPU {ms_k:.0f} ms", flush=True)

    # Cross-check fresh EDAC_14P at l_max = 4 and 8 using matched Taris phase shifts
    edac_work = _REPO_ROOT / ".cache" / "modern_xpd_edac" / "m2"
    curves_e: Dict[int, np.ndarray] = {}
    times_e: Dict[int, float] = {}
    for lm in (4, 8):
        cl_t, t_pt = pts_cache[lm]
        try:
            ie, ms_e = _run_edac_grid(
                cl_t, ek, th_1d, ph_1d, imfp, edac_work / f"l{lm}",
                phase_table=t_pt, pol_mode="linear", order_max=4, timeout_s=120.0,
            )
            curves_e[lm] = _ring_chi(ie)[0]
            times_e[lm] = ms_e
            print(f"  [M2 EDAC_14P] l_max={lm:2d} | {ms_e:.0f} ms | r vs Korringa = {_pearson(curves_k[lm], curves_e[lm]):.4f}", flush=True)
        except Exception as exc:
            print(f"  [M2 EDAC_14P] l_max={lm:2d} skipped: {exc}", flush=True)

    ref24 = curves_k[24]
    conv = []
    for lm in lmax_list:
        conv.append({
            "l_max": lm,
            "korringa_ms": _rfloat(times_k[lm], 1),
            "r_vs_l24": _rfloat(_pearson(curves_k[lm], ref24)),
            "r_mscd_vs_l24": _rfloat(_r_mscd_eq14(curves_k[lm], ref24)),
            "edac_14p_ms": _rfloat(times_e[lm], 1) if lm in times_e else None,
            "r_vs_edac": _rfloat(_pearson(curves_k[lm], curves_e[lm])) if lm in curves_e else None,
            "chi_korringa": [_rfloat(v, 5) for v in curves_k[lm]],
            "chi_edac": [_rfloat(v, 5) for v in curves_e[lm]] if lm in curves_e else None,
        })
    return {
        "title": "Si(100) 2p High-KE l_max Convergence (5880 eV, θ=5°, npj Comput. Mater. 2025 Fig. 4)",
        "doi": "10.1038/s41524-025-01653-y",
        "n_atoms": n_at,
        "ek_eV": ek,
        "theta_deg": 5.0,
        "imfp_A": _rfloat(imfp, 3),
        "phi_deg": ph_1d.tolist(),
        "ladder": conv,
    }


# ---------------------------------------------------------------------------
# Publication-Grade Plotting (§9: Dense 2 deg gray_r + magma |Delta chi| Diff)
# ---------------------------------------------------------------------------

def _plot_m1_stereograms(m1: Dict[str, Any], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    th = np.asarray(m1["theta_deg"], dtype=np.float64)
    ph = np.append(np.asarray(m1["phi_deg"], dtype=np.float64), 360.0)
    rad = np.tan(0.5 * np.radians(th))
    rmax = math.tan(0.5 * math.radians(float(th[-1])))
    P, R = np.meshgrid(np.radians(ph), rad)

    fig, axes = plt.subplots(3, 3, figsize=(12.0, 11.4), dpi=200, subplot_kw={"projection": "polar"})
    cns = [6, 5, 4]
    for col, cn in enumerate(cns):
        s = m1["sites"][f"CN{cn}"]
        ck = np.asarray(s["chi_korringa"], dtype=np.float64)
        ce = np.asarray(s["chi_edac"], dtype=np.float64)
        cw_k = np.hstack([ck, ck[:, :1]])
        cw_e = np.hstack([ce, ce[:, :1]])
        denom = max(float(np.max(np.abs(cw_e))), 1e-12)
        cw_d = np.abs(cw_k - cw_e) / denom

        # Shared vmin/vmax for Korringa & EDAC per site (strict §9)
        vmax = max(float(np.percentile(np.abs(np.concatenate([cw_k.ravel(), cw_e.ravel()])), 99)), 0.1)
        vmin = -vmax
        dmax = max(float(np.percentile(cw_d.ravel(), 99.5)), 0.05)

        for row, (arr, cmap, lo, hi, ttl) in enumerate((
            (cw_e, "gray_r", vmin, vmax, f"{s['label']}\nEDAC_14P (3-dom, {s['edac_14p_ms']:.0f} ms)"),
            (cw_k, "gray_r", vmin, vmax, f"Korringa+Taris ({s['korringa_ms']:.0f} ms, {s['speedup_vs_edac_14p']:.1f}×)\nr={s['pearson_r_vs_edac']:.3f}, R_I={s['r_mscd_eq14_vs_edac']:.3f}"),
            (cw_d, "magma",  0.0,  dmax, f"|Δχ| / max|χ_EDAC| (rms={s['rms_delta_chi']:.3f})"),
        )):
            ax = axes[row, col]
            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)
            pcm = ax.pcolormesh(P, R, arr, cmap=cmap, vmin=lo, vmax=hi, shading="nearest")
            ax.set_rlim(0.0, rmax)
            ax.set_rticks([math.tan(0.5 * math.radians(t)) for t in (30, 60)])
            ax.set_yticklabels(["30°", "60°"], fontsize=7.0, color="#1F2937" if row < 2 else "#F8FAFC")
            ax.set_rlabel_position(20.0)
            # Clean crystallographic axes only — NO 45°/135° spiderweb!
            ax.set_thetagrids([0, 90, 180, 270], labels=["[100]", "[010]", "[1̄00]", "[01̄0]"], fontsize=7.2)
            ax.tick_params(axis="x", pad=2.5)
            ax.grid(color="#475569" if row < 2 else "#CBD5E1", lw=0.45, ls="--", alpha=0.5)
            ax.set_title(ttl, fontsize=8.8, fontweight="bold", pad=19)
            cb = fig.colorbar(pcm, ax=ax, shrink=0.70, pad=0.14)
            cb.ax.tick_params(labelsize=6.8)

    fig.suptitle(
        "Modern Benchmark M1 — β₁₂ Borophene / Ag(111) B 1s (E_k = 135 eV, 2°×2° native, 3 domains)\n"
        "Surf. Interfaces 51, 104791 (2024) | EDAC_14P vs Korringa v0.5.0 (shared Taris v0.2.0 phases, lin-z pol)",
        fontsize=11.5, fontweight="bold", y=0.985,
    )
    fig.subplots_adjust(left=0.04, right=0.97, bottom=0.04, top=0.89, wspace=0.34, hspace=0.46)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def _plot_m1m2_curves(m1: Dict[str, Any], m2: Dict[str, Any], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.2), dpi=200)

    # (a) M1 Buckling sensitivity R_I(Delta_z) (mirrors Surf. Interfaces 2024 Fig. 5)
    ax = axes[0, 0]
    dz = np.asarray(m1["buckling_dz_A"], dtype=np.float64)
    bc = m1["buckling_curves"]
    ax.plot(dz, bc["CN6_RI_vs_self"], "o-", color="#0072B2", lw=1.7, ms=4.5, label="B1 (CN=6) vs flat Korringa")
    ax.plot(dz, bc["CN4_RI_vs_self"], "s-", color="#D55E00", lw=1.7, ms=4.5, label="B3 (CN=4) vs flat Korringa")
    ax.plot(dz, bc["CN6_RI"], "o--", color="#56B4E9", lw=1.3, ms=3.8, label="B1 (CN=6) vs flat EDAC")
    ax.plot(dz, bc["CN4_RI"], "s--", color="#E69F00", lw=1.3, ms=3.8, label="B3 (CN=4) vs flat EDAC")
    ax.set_title("(a) M1: Buckling Sensitivity R_I(Δz) — β₁₂ Borophene/Ag(111)", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("Maximum buckling amplitude Δz (Å)", fontsize=8.8)
    ax.set_ylabel("MSCD R_I (Eq. 14) vs flat layer", fontsize=8.8)
    ax.grid(alpha=0.28, lw=0.6)
    ax.legend(fontsize=7.6, framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (b) M1 3x3 Site-Discrimination Matrix (Korringa vs EDAC)
    ax = axes[0, 1]
    mat = np.asarray(m1["disc_matrix_korringa_vs_edac"], dtype=np.float64)
    im = ax.imshow(mat, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    labels = ["B1 (CN=6)", "B2 (CN=5)", "B3 (CN=4)"]
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_yticks([0, 1, 2]); ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Fresh EDAC emitter site", fontsize=8.8)
    ax.set_ylabel("Korringa+Taris emitter site", fontsize=8.8)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center",
                    fontsize=9.5, fontweight="bold", color="white" if mat[i, j] < 0.55 else "#111827")
    cb = fig.colorbar(im, ax=ax, shrink=0.88)
    cb.set_label("Pearson r", fontsize=8.5)
    ax.set_title("(b) M1: CN Site-Discrimination Matrix (Korringa vs EDAC)", fontsize=9.8, fontweight="bold")

    # (c) M2 Si(100) 2p 5880 eV azimuthal curves across l_max = 4, 8, 16, 24 (mirrors npj 2025 Fig. 4)
    ax = axes[1, 0]
    phi = np.asarray(m2["phi_deg"], dtype=np.float64)
    cmap_l = {4: "#9CA3AF", 8: "#E69F00", 16: "#009E73", 24: "#0072B2"}
    for row in m2["ladder"]:
        lm = row["l_max"]
        if lm in cmap_l:
            ax.plot(phi, row["chi_korringa"], "-", color=cmap_l[lm], lw=1.6 if lm == 24 else 1.3,
                    label=f"Korringa l_max={lm} ({row['korringa_ms']:.0f} ms)")
        if lm == 8 and row.get("chi_edac") is not None:
            ax.plot(phi, row["chi_edac"], "--", color="#D55E00", lw=1.2,
                    label=f"EDAC_14P l_max=8 ({row['edac_14p_ms']:.0f} ms, r={row['r_vs_edac']:.3f})")
    ax.set_title(f"(c) M2: Si(100) 2p (5,880 eV, θ=5°, N={m2['n_atoms']}) — l_max Curves", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("Azimuthal angle φ (°)", fontsize=8.8)
    ax.set_ylabel("Modulation χ(φ)", fontsize=8.8)
    ax.grid(alpha=0.28, lw=0.6)
    ax.set_ylim(ax.get_ylim()[0] - 0.035, ax.get_ylim()[1] + 0.015)
    ax.legend(fontsize=6.8, framealpha=0.92, loc="lower center", ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (d) M2 Convergence R_I(l_max vs l_max=24) & GPU Wall Time
    ax = axes[1, 1]
    lms = [r["l_max"] for r in m2["ladder"]]
    ris = [r["r_mscd_vs_l24"] for r in m2["ladder"]]
    tms = [r["korringa_ms"] / 1000.0 for r in m2["ladder"]]
    l1 = ax.plot(lms, ris, "o-", color="#0072B2", lw=1.8, ms=5.0, label="R_I(l_max vs l_max=24)")
    ax.set_xlabel("Angular momentum cutoff l_max", fontsize=8.8)
    ax.set_ylabel("MSCD R_I vs l_max=24", fontsize=8.8, color="#0072B2")
    ax.tick_params(axis="y", labelcolor="#0072B2")
    ax.set_xticks(lms)
    ax.grid(alpha=0.28, lw=0.6)
    ax2 = ax.twinx()
    l2 = ax2.plot(lms, tms, "s--", color="#D55E00", lw=1.6, ms=4.5, label="Korringa GPU wall time (s)")
    ax2.set_ylabel("Wall time (s)", fontsize=8.8, color="#D55E00")
    ax2.tick_params(axis="y", labelcolor="#D55E00")
    l3 = []
    for r in m2["ladder"]:
        if r.get("edac_14p_ms") is not None:
            l3_cur = ax2.plot([r["l_max"]], [r["edac_14p_ms"] / 1000.0], "^", color="#111827", ms=6.8,
                              label="EDAC_14P CPU wall time (s)" if not l3 else "")
            if not l3:
                l3 = l3_cur
    lines_all = l1 + l2 + l3
    ax.legend(lines_all, [l.get_label() for l in lines_all], fontsize=7.4, loc="upper center", framealpha=0.92)
    ax.set_title("(d) M2: High-KE Convergence & GPU Timing (npj 2025 Fig. 4)", fontsize=9.8, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    fig.suptitle(
        "Modern 2024–2025 Literature-Grounded XPD Benchmarks (Phase 4A)\n"
        "M1: β₁₂ Borophene/Ag(111) (Surf. Interfaces 2024) | M2: Si(100) 2p 5.88 keV (npj Comput. Mater. 2025)",
        fontsize=11.0, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def main() -> int:
    t0 = time.perf_counter()
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== M1: beta12 Borophene / Ag(111) B 1s (135 eV, Surf. Interfaces 2024) ===", flush=True)
    m1 = run_m1_borophene2024()
    print("=== M2: Si(100) 2p High-KE l_max Convergence (5880 eV, npj 2025 Fig. 4) ===", flush=True)
    m2 = run_m2_si100_npj2025()

    png_m1 = _OUT_DIR / "fig_modern_M1_borophene2024.png"
    png_curves = _OUT_DIR / "fig_modern_M1M2_curves.png"
    _plot_m1_stereograms(m1, png_m1)
    _plot_m1m2_curves(m1, m2, png_curves)

    # Strip huge 2D arrays from JSON to keep repo light (store summary metrics + M2 curves)
    m1_slim = dict(m1)
    m1_slim["sites"] = {
        k: {kk: vv for kk, vv in v.items() if kk not in ("chi_korringa", "chi_edac")}
        for k, v in m1["sites"].items()
    }
    payload = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "korringa_version": kp.__version__,
        "taris_version": taris.__version__,
        "M1_borophene_surfin2024": m1_slim,
        "M2_si100_npj2025": m2,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    _JSON_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE in {time.perf_counter() - t0:.1f}s -> {_JSON_PATH.name}, {png_m1.name}, {png_curves.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
