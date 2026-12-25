#!/usr/bin/env python3
"""Phase A: Literature-Aligned Canonical PED/XPD/PhD Benchmark Suite (B1-B6).

Modeled directly after:
  - EDAC (Garcia de Abajo, Van Hove & Fadley, PRB 63, 075404, 2001): Figs. 1, 2, 3b, 4a-c, 5, Eqs. 34-35
  - MSCD (Chen et al., PRB 58, 13121, 1998): Figs. 5-8, 10, 11, Eq. 14
  - Woodruff (Surf. Sci. Rep. 62, 1, 2007): Figs. 4, 5, 7 (polar forward-scattering scans)
  - MsSpec-1.0 (Sebilleau et al., CPC 182, 2567, 2011): stereographic & peer parity

Outputs:
  benchmarks/grounded/final_v050/lit_bench_B1_B6.json  (checkpointed after each block)

Read-only peer codes:
  - .cache/ref_codes/edac/edac_fast (-O3 -march=native -DNDEBUG)
  - MsSpec MI (OMP=14, BLAS=14) & MsSpec SE (14P x OMP=1, BLAS=1)
"""

from __future__ import annotations

import os as _os
_EXT = _os.environ.get("KORRINGA_EXT_ROOT", str(__import__("pathlib").Path(__file__).resolve().parent / "data")) + "/"
_ART = _os.environ.get("KORRINGA_ART_DIR", str(__import__("pathlib").Path(__file__).resolve().parent / "final_v050"))

from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "14")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "14")

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_PY_DIR = _REPO_ROOT / "python"
_TARIS_PY_DIR = _REPO_ROOT / "extern" / "taris" / "python"
_TESTS_DIR = _REPO_ROOT / "tests"
_OUT_DIR = _SCRIPT_DIR / "final_v050"
_JSON_PATH = _OUT_DIR / "lit_bench_B1_B6.json"

_EDAC_BIN = _REPO_ROOT / ".cache" / "ref_codes" / "edac" / "edac_fast"
if not _EDAC_BIN.exists():
    _EDAC_BIN = _REPO_ROOT / ".cache" / "ref_codes" / "edac" / "edac"
_MSSPEC_SRC = Path(_EXT + "000000spec_CODES/msspec/msspec_python3/src")
_TIMEOUT_S = 120.0
_N_WORKERS = 14
_MSSPEC_MI_ENV = {"OMP_NUM_THREADS": "14", "OPENBLAS_NUM_THREADS": "14"}
_MSSPEC_SE_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}

for _p in (str(_PY_DIR), str(_TARIS_PY_DIR), str(_TESTS_DIR), str(_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kp
from korringa import _korringa, metrics
import test_tier_a_parity as ttp


# ---------------------------------------------------------------------------
# Canonical Literature Metrics (EDAC Eq. 34, MSCD Eq. 14, Pendry R_P, Pearson r)
# ---------------------------------------------------------------------------

def _r_mscd_eq14(calc: np.ndarray, ref: np.ndarray) -> float:
    """MSCD (PRB 58, 13121, 1998) Eq. (14): R_I = sum((I-Iref)^2) / sum(I^2+Iref^2)."""
    c = np.asarray(calc, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    if c.size != r.size or not (np.all(np.isfinite(c)) and np.all(np.isfinite(r))):
        return float("nan")
    den = float(np.sum(c * c + r * r))
    if den < 1e-30:
        return 0.0
    return float(np.sum((c - r) ** 2) / den)


def _r_edac_eq34(calc: np.ndarray, ref: np.ndarray) -> float:
    """Relative average deviation R-factor (EDAC Eq. 34 proxy): sum|I-Iref| / sum|Iref|."""
    c = np.asarray(calc, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    if c.size != r.size or not (np.all(np.isfinite(c)) and np.all(np.isfinite(r))):
        return float("nan")
    den = float(np.sum(np.abs(r)))
    if den < 1e-30:
        return 0.0
    return float(np.sum(np.abs(c - r)) / den)


def _pearson_chi(calc: np.ndarray, ref: np.ndarray) -> float:
    c = np.asarray(calc, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    if c.size != r.size or not (np.all(np.isfinite(c)) and np.all(np.isfinite(r))):
        return float("nan")
    cc = c - float(np.mean(c))
    rr = r - float(np.mean(r))
    den = float(np.linalg.norm(cc) * np.linalg.norm(rr))
    return float(np.dot(cc, rr) / den) if den > 1e-24 else (1.0 if np.allclose(c, r) else 0.0)


def _chi_mod(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    m = float(np.mean(a))
    return (a - m) / m if (math.isfinite(m) and abs(m) > 1e-30) else np.zeros_like(a)


def _gpu_free_info() -> Tuple[bool, int, int]:
    """Return (usable, free_mb, util_pct) for RTX A500."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip().splitlines()[0]
        used, total, util = [int(x.strip()) for x in out.split(",")]
        free = total - used
        return (free >= 1500 and util < 20), free, util
    except Exception:
        return False, 0, 100


def _checkpoint(data: Dict[str, Any]) -> None:
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    _JSON_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Cluster Builders (Exact Literature Geometries)
# ---------------------------------------------------------------------------

def _build_dimer(sym: str, dist_A: float, core_level: str, l_max: int) -> kp.Cluster:
    pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, float(dist_A)]], dtype=np.float64)
    return kp.Cluster(pos, [sym, sym], emitter_index=0, l_max=l_max, z_surf=float(dist_A), V0_eV=0.0, temperature_K=0.0, core_level=core_level)


def _build_cu111_paraboloid(d_max_A: float, emitter_layer: int = 3, core_level: str = "2s", l_max: int = 6, dz1_A: float = 0.0) -> kp.Cluster:
    """EDAC Fig. 3(a) paraboloid cluster: dist(r, r_em) + (z_surf - z) <= d_max."""
    a = 3.615
    a_h = a / math.sqrt(2.0)
    d_h = a / math.sqrt(3.0)
    n_lim = int(d_max_A / a_h) + 3
    n_layers = max(emitter_layer + 2, int(d_max_A / d_h) + 2)
    pts = []
    for iz in range(n_layers):
        z = -iz * d_h
        if iz == 0 and dz1_A != 0.0:
            z += dz1_A
        sx = (iz % 3) * (a_h / math.sqrt(3.0))
        for i in range(-n_lim, n_lim + 1):
            for j in range(-n_lim, n_lim + 1):
                x = i * a_h + 0.5 * j * a_h + sx
                y = j * a_h * math.sqrt(3.0) / 2.0
                if x * x + y * y <= (d_max_A + 1.0) ** 2:
                    pts.append([x, y, z])
    arr = np.asarray(pts, dtype=np.float64)
    z_em = -(emitter_layer - 1) * d_h
    cand = np.where(np.abs(arr[:, 2] - z_em) < 0.05)[0]
    em_idx = int(cand[int(np.argmin(arr[cand, 0] ** 2 + arr[cand, 1] ** 2))])
    em_pos = arr[em_idx]
    z_surf = float(np.max(arr[:, 2])) + 0.5 * d_h
    dist = np.linalg.norm(arr - em_pos[None, :], axis=1)
    keep = (dist + (z_surf - arr[:, 2])) <= d_max_A
    sub = arr[keep] - em_pos[None, :]
    d_sub = np.linalg.norm(sub, axis=1)
    new_em = int(np.argmin(d_sub))
    return kp.Cluster(sub, ["Cu"] * len(sub), emitter_index=new_em, l_max=l_max, z_surf=z_surf - float(em_pos[2]), V0_eV=10.5, temperature_K=0.0, core_level=core_level)


def _build_cu111_n(target_n: int, emitter_layer: int = 3, core_level: str = "3p", l_max: int = 8, dz1_A: float = 0.0) -> kp.Cluster:
    """Cu(111) cluster truncated cleanly to exact target_n atoms (MSCD Fig. 10/11 style)."""
    cl = _build_cu111_paraboloid(d_max_A=18.0 if target_n > 130 else 13.5, emitter_layer=emitter_layer, core_level=core_level, l_max=l_max, dz1_A=dz1_A)
    pos = np.asarray(cl.positions, dtype=np.float64)
    d = np.linalg.norm(pos, axis=1)
    order = np.argsort(d, kind="stable")[:target_n]
    sub = pos[order]
    new_em = int(np.argmin(np.linalg.norm(sub, axis=1)))
    return kp.Cluster(sub, ["Cu"] * len(sub), emitter_index=new_em, l_max=l_max, z_surf=float(cl.z_surf), V0_eV=10.5, temperature_K=0.0, core_level=core_level)


def _build_w110_o(target_n: int = 65, emitter_layer: int = 3, l_max: int = 8) -> kp.Cluster:
    """W(110) + 1 ML (1x1) O cluster (EDAC Figs. 4 & 5, PRB 63, 075404, 2001)."""
    a = 3.165
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([0.0, a * math.sqrt(2.0), 0.0])
    d_110 = a / math.sqrt(2.0)
    pts, syms = [], []
    # 1 ML (1x1) O overlayer in quasi-3-fold/short-bridge site at z = +1.15 A above top W
    for i in range(-6, 7):
        for j in range(-5, 6):
            for bx, by in ((0.0, 0.0), (0.5 * a, 0.5 * a * math.sqrt(2.0))):
                p_o = i * a1 + j * a2 + np.array([bx, by + 0.35, 1.15])
                if p_o[0] ** 2 + p_o[1] ** 2 <= 18.0 ** 2:
                    pts.append(p_o)
                    syms.append("O")
    # W(110) layers
    for iz in range(7):
        z = -iz * d_110
        shift = (iz % 2) * np.array([0.5 * a, 0.5 * a * math.sqrt(2.0), 0.0])
        for i in range(-6, 7):
            for j in range(-5, 6):
                for bx, by in ((0.0, 0.0), (0.5 * a, 0.5 * a * math.sqrt(2.0))):
                    p = i * a1 + j * a2 + np.array([bx, by, 0.0]) + shift
                    p[2] = z
                    if p[0] ** 2 + p[1] ** 2 + p[2] ** 2 <= 19.0 ** 2:
                        pts.append(p)
                        syms.append("W")
    arr = np.asarray(pts, dtype=np.float64)
    z_em = -(emitter_layer - 1) * d_110
    w_cand = [i for i, s in enumerate(syms) if s == "W" and abs(arr[i, 2] - z_em) < 0.05]
    em_idx = w_cand[int(np.argmin(arr[w_cand, 0] ** 2 + arr[w_cand, 1] ** 2))]
    em_pos = arr[em_idx]
    z_surf = 1.15 + 0.5
    # Use EDAC paraboloid metric so the cluster matches Fig. 3(a) / Fig. 4 / Fig. 5
    score = np.linalg.norm(arr - em_pos[None, :], axis=1) + (z_surf - arr[:, 2])
    order = np.argsort(score, kind="stable")[:target_n]
    if em_idx not in order:
        order[-1] = em_idx
    sub = arr[order] - em_pos[None, :]
    sub_syms = [syms[int(i)] for i in order]
    new_em = int(np.where(order == em_idx)[0][0])
    return kp.Cluster(sub, sub_syms, emitter_index=new_em, l_max=l_max, z_surf=z_surf - float(em_pos[2]), V0_eV=12.0, temperature_K=0.0, core_level="4f")


def _build_co_ni100(emitter_symbol: str = "C", l_max: int = 12) -> kp.Cluster:
    """c(2x2)-CO/Ni(100) upright atop (Woodruff Fig. 4, 1200 eV C 1s / O 1s forward scattering)."""
    a = 3.524
    h = a / 2.0
    pts, syms = [], []
    # Ni(100) 4 layers
    for iz in range(4):
        z = -iz * h
        for ix in range(-3, 4):
            for iy in range(-3, 4):
                if (ix + iy + iz) % 2 == 0:
                    p = np.array([ix * h, iy * h, z])
                    if p[0] ** 2 + p[1] ** 2 <= 6.2 ** 2:
                        pts.append(p)
                        syms.append("Ni")
    # c(2x2) CO overlayer atop top-layer Ni (ix+iy even)
    for ix in range(-2, 3):
        for iy in range(-2, 3):
            if (ix + iy) % 2 == 0 and (ix // 2 + iy // 2) % 2 == 0:
                x, y = ix * h, iy * h
                if x * x + y * y <= 5.5 ** 2:
                    pts.append(np.array([x, y, 1.71]))
                    syms.append("C")
                    pts.append(np.array([x, y, 2.86]))
                    syms.append("O")
    arr = np.asarray(pts, dtype=np.float64)
    # Center emitter at (0,0) CO molecule
    em_cands = [i for i, s in enumerate(syms) if s == emitter_symbol]
    em_idx = em_cands[int(np.argmin(arr[em_cands, 0] ** 2 + arr[em_cands, 1] ** 2))]
    em_pos = arr[em_idx]
    sub = arr - em_pos[None, :]
    z_surf = 2.86 - float(em_pos[2]) + 0.5
    return kp.Cluster(sub, syms, emitter_index=em_idx, l_max=l_max, z_surf=z_surf, V0_eV=10.5, temperature_K=0.0, core_level="1s")


# ---------------------------------------------------------------------------
# EDAC & MsSpec Helpers
# ---------------------------------------------------------------------------

def _run_edac(
    cl: kp.Cluster,
    scan: str,
    energies_eV: np.ndarray,
    theta_deg: np.ndarray,
    phi_deg: np.ndarray,
    imfp_A: float,
    work_dir: Path,
    *,
    pol_mode: str = "linear",
    pol_theta: float = 0.0,
    pol_phi: float = 0.0,
    iter_method: str = "exact",
    order_max: int = 8,
    timeout_s: float = _TIMEOUT_S,
) -> Tuple[np.ndarray, float]:
    work_dir.mkdir(parents=True, exist_ok=True)
    em_idx = int(cl.emitter_index)
    em_sp = cl.species[int(cl.species_ids[em_idx])]
    ex, ey, ez = cl.positions[em_idx]
    lines = ["verbose off", "cluster surface off", "cluster reference-point l(A) 0 0 0"]
    for i in range(cl.n_atoms):
        x, y, z = cl.positions[i]
        lines.append(f"add cluster atom {cl.symbols[i]} l(A) {x:.8f} {y:.8f} {z:.8f}")
    out_file = work_dir / f"edac_{scan}.out"
    lines.extend([
        "emitters 1 l(A)",
        f"  {ex:.8f} {ey:.8f} {ez:.8f} {int(em_sp.z_atomic)}",
        f"cluster surface l(A) {float(cl.z_surf):.8f}",
        f"initial state {cl.emitter.core_level}",
        f"V0 E(eV) {float(cl.V0_eV):.6f}",
        f"lmax {int(cl.l_max)}",
        "temperature 0.00 300.00",
        f"imfp inline 1 l(A) {float(imfp_A):.6f}",
        "muffin-tin",
    ])
    es = np.asarray(energies_eV, dtype=np.float64)
    ths = np.asarray(theta_deg, dtype=np.float64)
    phs = np.asarray(phi_deg, dtype=np.float64)
    if scan == "energy":
        lines.extend([
            f"emission energy E(eV) {float(es[0]):.4f} {float(es[-1]):.4f} {es.size}",
            f"emission angle theta {float(ths[0]):.4f} {float(ths[0]):.4f} 1",
            f"emission angle phi {float(phs[0]):.4f} {float(phs[0]):.4f} 1",
        ])
        expected_n = es.size
    elif scan == "polar":
        lines.extend([
            f"emission energy E(eV) {float(es[0]):.4f} {float(es[0]):.4f} 1",
            f"emission angle theta {float(ths[0]):.4f} {float(ths[-1]):.4f} {ths.size}",
            f"emission angle phi {float(phs[0]):.4f} {float(phs[0]):.4f} 1",
        ])
        expected_n = ths.size
    elif scan == "azim":
        lines.extend([
            f"emission energy E(eV) {float(es[0]):.4f} {float(es[0]):.4f} 1",
            f"emission angle theta {float(ths[0]):.4f} {float(ths[0]):.4f} 1",
            f"emission angle phi {float(phs[0]):.4f} {float(phs[-1]):.4f} {phs.size}",
        ])
        expected_n = phs.size
    else:  # 2d grid (unique th x unique ph)
        u_th = np.unique(ths)
        u_ph = np.unique(phs)
        lines.extend([
            f"emission energy E(eV) {float(es[0]):.4f} {float(es[0]):.4f} 1",
            f"emission angle theta {float(u_th[0]):.4f} {float(u_th[-1]):.4f} {u_th.size}",
            f"emission angle phi {float(u_ph[0]):.4f} {float(u_ph[-1]):.4f} {u_ph.size}",
        ])
        expected_n = u_th.size * u_ph.size

    if iter_method == "exact":
        lines.extend(["iteration exact", "orders 1 1"])
    else:
        lines.extend([f"iteration {iter_method}", f"orders 1 {int(order_max)}"])
    lines.extend(["emission angle window 0", "fixed cluster"])
    if pol_mode == "linear":
        lines.append(f"polarization direction {pol_theta:.4f} {pol_phi:.4f}")
    elif pol_mode == "lcp":
        lines.append("polarization LCP")
    elif pol_mode == "rcp":
        lines.append("polarization RCP")
    elif pol_mode == "lpx":
        lines.append("polarization LPx")
    elif pol_mode == "lpy":
        lines.append("polarization LPy")
    lines.extend([f"scan pd {out_file.name}", "end"])

    in_file = work_dir / f"edac_{scan}.ms"
    in_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    t0 = time.perf_counter()
    proc = subprocess.run([str(_EDAC_BIN), in_file.name], cwd=str(work_dir), capture_output=True, text=True, timeout=timeout_s, check=False)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0 or not out_file.exists():
        raise RuntimeError(f"EDAC rc={proc.returncode}: {(proc.stderr or proc.stdout)[-300:]}")
    vals: List[float] = []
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
    if arr.size != expected_n or not np.all(np.isfinite(arr)):
        raise RuntimeError(f"EDAC bad shape={arr.shape}, expected {expected_n}")
    return arr, wall_ms


def _run_edac_parallel_energy(cl: kp.Cluster, energies_eV: np.ndarray, theta_deg: float, phi_deg: float, imfp_A: float, work_dir: Path, *, iter_method: str = "recursion", order_max: int = 8) -> Tuple[np.ndarray, float]:
    nw = min(_N_WORKERS, energies_eV.size)
    chunks = np.array_split(np.arange(energies_eV.size), nw)
    out = np.zeros(energies_eV.size, dtype=np.float64)

    def _task(iw: int, idxs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        arr, _ = _run_edac(cl, "energy", energies_eV[idxs], np.array([theta_deg]), np.array([phi_deg]), imfp_A, work_dir / f"w{iw:02d}", iter_method=iter_method, order_max=order_max)
        return idxs, arr

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=nw) as ex:
        for fut in as_completed([ex.submit(_task, iw, c) for iw, c in enumerate(chunks)]):
            idxs, arr = fut.result()
            out[idxs] = arr
    return out, (time.perf_counter() - t0) * 1000.0


def _run_edac_parallel_2d(cl: kp.Cluster, u_th: np.ndarray, u_ph: np.ndarray, ke: float, imfp_A: float, work_dir: Path, *, pol_mode: str = "lcp", iter_method: str = "recursion", order_max: int = 8) -> Tuple[np.ndarray, float]:
    nw = min(_N_WORKERS, u_ph.size)
    chunks = np.array_split(np.arange(u_ph.size), nw)
    grid = np.zeros((u_th.size, u_ph.size), dtype=np.float64)

    def _task(iw: int, idxs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        sub_ph = u_ph[idxs]
        th_g, ph_g = np.meshgrid(u_th, sub_ph, indexing="ij")
        arr, _ = _run_edac(cl, "2d", np.array([ke]), th_g.ravel(), ph_g.ravel(), imfp_A, work_dir / f"w{iw:02d}", pol_mode=pol_mode, iter_method=iter_method, order_max=order_max)
        return idxs, arr.reshape(u_th.size, sub_ph.size)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=nw) as ex:
        for fut in as_completed([ex.submit(_task, iw, c) for iw, c in enumerate(chunks)]):
            idxs, sub = fut.result()
            grid[:, idxs] = sub
    return grid, (time.perf_counter() - t0) * 1000.0


_MSSPEC_WORKER = """
import json, resource, shutil, sys, time
try:
    _s, _h = resource.getrlimit(resource.RLIMIT_STACK)
    resource.setrlimit(resource.RLIMIT_STACK, (_h, _h))
except Exception:
    pass
import numpy as np
cfg = json.loads(sys.argv[1])
sys.path.insert(0, cfg["msspec_src"])
from ase import Atoms
from msspec.calculator import MSSPEC
atoms = Atoms(symbols=cfg["symbols"], positions=np.asarray(cfg["positions"], dtype=float), pbc=False)
atoms.absorber = int(cfg["emitter_index"])
shutil.rmtree(cfg["folder"], ignore_errors=True)
calc = MSSPEC(spectroscopy="PED", algorithm=cfg["algo"], polarization="linear_qOz", folder=cfg["folder"], txt=None)
calc.set_atoms(atoms)
if cfg.get("scalar_rel", False):
    calc.muffintin_parameters.set_parameter("relativistic_mode", "scalar_relativistic")
calc.muffintin_parameters.set_parameter("interstitial_potential", float(cfg["v0_eV"]))
calc.tmatrix_parameters.set_parameter("exchange_correlation", "hedin_lundqvist_complex")
calc.tmatrix_parameters.set_parameter("lmax_mode", "imposed")
calc.tmatrix_parameters.set_parameter("lmaxt", int(cfg["l_max"]))
calc.calculation_parameters.set_parameter("vibrational_damping", None)
calc.calculation_parameters.set_parameter("mean_free_path", float(cfg["imfp_A"]))
calc.source_parameters.set_parameter("theta", float(cfg["thlum"]))
calc.source_parameters.set_parameter("phi", 0.0)
calc.spec_parameters.set_parameter("ped_imod", 0)
t0 = time.perf_counter()
if cfg["scan"] == "polar":
    data = calc.get_theta_scan(level=cfg["core_level"], kinetic_energy=float(cfg["energies"][0]), theta=np.asarray(cfg["theta_deg"], dtype=float), phi=float(cfg["phi_deg"][0]))
else:
    data = calc.get_phi_scan(level=cfg["core_level"], kinetic_energy=float(cfg["energies"][0]), theta=float(cfg["theta_deg"][0]), phi=np.asarray(cfg["phi_deg"], dtype=float))
wall_ms = (time.perf_counter() - t0) * 1000.0
dset = data.get_last_dset()
np.savez(cfg["out_npz"], intensity=np.asarray(dset.cross_section, dtype=float), wall_ms=np.array([wall_ms]))
"""


def _run_msspec_mi(cl: kp.Cluster, scan: str, ke: float, th: np.ndarray, ph: np.ndarray, imfp_A: float, run_dir: Path, thlum: float = 90.0) -> Tuple[np.ndarray, float]:
    run_dir.mkdir(parents=True, exist_ok=True)
    out_npz = run_dir / "ms.npz"
    max_z = max(int(sp.z_atomic) for sp in cl.species)
    cfg = {
        "msspec_src": str(_MSSPEC_SRC), "algo": "inversion",
        "symbols": list(cl.symbols), "positions": np.asarray(cl.positions).tolist(),
        "emitter_index": int(cl.emitter_index), "folder": str(run_dir / "work"),
        "scalar_rel": max_z >= 40, "v0_eV": float(cl.V0_eV), "l_max": int(cl.l_max),
        "imfp_A": float(imfp_A), "core_level": cl.emitter.core_level,
        "scan": scan, "energies": [float(ke)],
        "theta_deg": [float(t) for t in th], "phi_deg": [float(p) for p in ph],
        "thlum": float(thlum), "out_npz": str(out_npz),
    }
    env = os.environ.copy()
    env.update(_MSSPEC_MI_ENV)
    env["MPLCONFIGDIR"] = str(run_dir / "mpl")
    proc = subprocess.run([sys.executable, "-c", _MSSPEC_WORKER, json.dumps(cfg)], cwd=str(run_dir), env=env, capture_output=True, text=True, timeout=_TIMEOUT_S, check=False)
    if proc.returncode != 0 or not out_npz.exists():
        raise RuntimeError(f"MsSpec MI rc={proc.returncode}: {(proc.stderr or proc.stdout)[-250:]}")
    npz = np.load(out_npz)
    return np.asarray(npz["intensity"], dtype=np.float64).ravel(), float(npz["wall_ms"][0])


def _run_korringa(
    cl: kp.Cluster,
    ext_pt: Optional[Dict[str, Any]],
    energies_eV: Sequence[float],
    theta_deg: Sequence[float],
    phi_deg: Sequence[float],
    imfp_A: float,
    *,
    method: str = "dense_lu",
    prop_mode: str = "pair_rtr",
    form: Optional[str] = None,
    device: str = "cpu",
    precision: str = "fp64",
    tol: float = 1e-6,
    max_iters: int = 300,
    pol_mode: str = "fixed_linear",
    pol_theta: float = 0.0,
    pol_phi: float = 0.0,
    fmm_eps: float = 0.0,
    pcocr_recycle_k: int = 0,
    sweep_max_order: int = 8,
    p3_order: int = 2,
) -> Tuple[np.ndarray, float]:
    if form is None:
        form = "reciprocity" if method in ("block_pcocr", "block_pcocr_startree", "cocg") else "forward"
    if method == "edgedp":
        form = "forward"
        prop_mode = "edgedp"
    pot = kp.PotentialConfig(l_max=int(cl.l_max), imfp_override_A=imfp_A, thermal_model="static", include_zpm=False, device=device)
    prop = kp.PropagatorConfig(mode=prop_mode, device=device)
    fmm_cfg = kp.FmmConfig(fmm_eps=fmm_eps, device=device) if prop_mode == "fmm_octree" else kp.FmmConfig()
    solv = kp.SolverConfig(
        formulation=form, method=method, precision=precision, tol=tol, max_iters=max_iters,
        thermal_tmatrix=False, device=device, pcocr_recycle_k=pcocr_recycle_k,
        sweep_max_order=sweep_max_order, p3_order=p3_order,
        warm_start=(len(energies_eV) > 1),
    )
    post = kp.PostConfig(
        pol_mode=pol_mode, pol_theta_deg=pol_theta, pol_phi_deg=pol_phi,
        light_theta_deg=0.0, light_phi_deg=0.0,
        fixed_crystal=True, apply_snell_jacobian=False, device=device,
    )
    t0 = time.perf_counter()
    res = kp.Simulation(
        cl, external_phases=ext_pt,
        potential_config=pot, propagator_config=prop, fmm_config=fmm_cfg,
        solver_config=solv, post_config=post,
    ).run(energies_eV, theta_deg, phi_deg)
    return np.asarray(res.intensity, dtype=np.float64).ravel(), (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# B1: Dimer & Iteration Convergence (EDAC Fig. 2 & MSCD Fig. 7)
# ---------------------------------------------------------------------------

def run_b1(td: Path) -> Dict[str, Any]:
    print("\n================ B1: Dimer & Iteration Convergence (EDAC Fig. 2 & MSCD Fig. 7) ================", flush=True)
    # Panel (a): C2 dimer (1.2 A, C 1s, 15 eV, V0=0, l_max=6, IMFP=100 A, z-pol, theta=0)
    cl_c2 = _build_dimer("C", 1.2, "1s", l_max=6)
    ke = 15.0
    imfp = 100.0
    ed_exact, _ = _run_edac(cl_c2, "polar", np.array([ke]), np.array([0.0]), np.array([0.0]), imfp, td / "b1_c2_ex", iter_method="exact")
    ed_pt = ttp._extract_edac_mt_phases(_EDAC_BIN, cl_c2, ke, imfp, td / "b1_c2_pt")
    k_exact, _ = _run_korringa(cl_c2, ed_pt, [ke], [0.0], [0.0], imfp, method="dense_lu")
    k_exact_s = k_exact * (8.0 * math.pi)
    print(f"  C2 exact: EDAC={ed_exact[0]:.6e}, 8pi*Korringa={k_exact_s[0]:.6e}, rel_diff={abs(k_exact_s[0]-ed_exact[0])/abs(ed_exact[0]):.2e}", flush=True)

    orders = list(range(1, 13))
    c2_curves: Dict[str, List[Optional[float]]] = {
        "edac_jacobi": [], "edac_recursion": [],
        "cbs": [], "fgmres_tree": [], "block_pcocr": [], "tree_cheb4_rre": [],
    }
    for n in orders:
        try:
            v, _ = _run_edac(cl_c2, "polar", np.array([ke]), np.array([0.0]), np.array([0.0]), imfp, td / f"b1_jac_{n}", iter_method="Jacobi", order_max=n)
            c2_curves["edac_jacobi"].append(float(v[0]))
        except Exception:
            c2_curves["edac_jacobi"].append(None)
        try:
            v, _ = _run_edac(cl_c2, "polar", np.array([ke]), np.array([0.0]), np.array([0.0]), imfp, td / f"b1_rec_{n}", iter_method="recursion", order_max=n)
            c2_curves["edac_recursion"].append(float(v[0]))
        except Exception:
            c2_curves["edac_recursion"].append(None)
        for mk in ("cbs", "fgmres_tree", "block_pcocr", "tree_cheb4_rre"):
            try:
                v, _ = _run_korringa(cl_c2, ed_pt, [ke], [0.0], [0.0], imfp, method=mk, tol=1e-12, max_iters=n)
                c2_curves[mk].append(float(v[0] * 8.0 * math.pi))
            except Exception:
                c2_curves[mk].append(None)

    # Panel (b): MSCD Fig. 7 — 2-atom Cu2 (2.0 A, 156 eV, s/p/d) + W2 (2.5 A, 156 eV, f)
    # Shift grid slightly off exact 90.0 deg (where 1/cos(90)=inf in EDAC's exp(-z/(imfp*cos th)))
    th_180 = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 88, 92, 95, 100, 105, 110, 115, 120, 125, 130, 135, 140, 145, 150, 155, 160, 165, 170, 175, 180], dtype=np.float64)
    ph_0 = np.zeros_like(th_180)
    mscd_fig7: Dict[str, Any] = {}
    for sym, dist, core, label in [("Cu", 2.0, "1s", "s (Cu 1s)"), ("Cu", 2.0, "2p", "p (Cu 2p)"), ("Cu", 2.0, "3d", "d (Cu 3d)"), ("W", 2.5, "4f", "f (W 4f)")]:
        cl_d = _build_dimer(sym, dist, core, l_max=8)
        # Split into 0..85 and 95..180 uniform calls for EDAC (avoiding 90 deg 0/0)
        th_lo = np.arange(0.0, 86.0, 5.0)
        th_hi = np.arange(95.0, 181.0, 5.0)
        th_eval = np.concatenate([th_lo, th_hi])
        e_lo, _ = _run_edac(cl_d, "polar", np.array([156.0]), th_lo, np.zeros_like(th_lo), 1e6, td / f"b1_dlo_{sym}_{core}", iter_method="exact")
        e_hi, _ = _run_edac(cl_d, "polar", np.array([156.0]), th_hi, np.zeros_like(th_hi), 1e6, td / f"b1_dhi_{sym}_{core}", iter_method="exact")
        e_d = np.concatenate([e_lo, e_hi])
        pt_d = ttp._extract_edac_mt_phases(_EDAC_BIN, cl_d, 156.0, 1e6, td / f"b1_dpt_{sym}_{core}")
        k_d = kp.run_molecule_mfpad(
            cl_d, [156.0], th_eval, np.zeros_like(th_eval),
            external_phases=pt_d,
            potential_config=kp.PotentialConfig(l_max=8, imfp_override_A=1e6, thermal_model="static", include_zpm=False, device="cpu"),
            propagator_config=kp.PropagatorConfig(mode="pair_rtr", device="cpu"),
            solver_config=kp.SolverConfig(formulation="forward", method="dense_lu", precision="fp64", thermal_tmatrix=False, device="cpu"),
            post_config=kp.PostConfig(pol_mode="fixed_linear", pol_theta_deg=0.0, pol_phi_deg=0.0, fixed_crystal=True, apply_snell_jacobian=False, device="cpu"),
        ).ravel() * (8.0 * math.pi)
        ri = _r_mscd_eq14(k_d, e_d)
        r = _pearson_chi(k_d, e_d)
        print(f"  MSCD Fig.7 {label:10s}: R_I={ri:.3e}, r={r:.6f}", flush=True)
        mscd_fig7[core] = {"label": label, "theta_deg": th_eval.tolist(), "edac": e_d.tolist(), "korringa": k_d.tolist(), "R_I": ri, "r": r}

    return {
        "c2_dimer": {
            "orders": orders, "edac_exact": float(ed_exact[0]), "korringa_exact": float(k_exact_s[0]),
            "curves": c2_curves,
        },
        "mscd_fig7": mscd_fig7,
    }


# ---------------------------------------------------------------------------
# B2: Convergence Laws R(N), R(order), R(l_max) (EDAC Figs. 3b & 4a-c)
# ---------------------------------------------------------------------------

def run_b2(td: Path) -> Dict[str, Any]:
    print("\n================ B2: Convergence Laws R(N), R(order), R(l_max) (EDAC Figs. 3b & 4a-c) ================", flush=True)
    # Panel (a): Cu(111) 2s (3rd layer, 100 eV, theta=35, l_max=6, p-pol normal inc -> pol_theta=90, phi=0)
    ph_az = np.linspace(0.0, 120.0, 41)
    th_35 = np.full_like(ph_az, 35.0)
    dmax_list = [6.5, 8.0, 9.5, 11.0, 12.5, 14.0]
    rn_rows = []
    # Build largest first for reference
    cls = [_build_cu111_paraboloid(dm, emitter_layer=3, core_level="2s", l_max=6) for dm in dmax_list]
    pt_big = ttp._extract_edac_mt_phases(_EDAC_BIN, cls[-1], 100.0, 5.0, td / "b2_cu_big_pt")
    ref_k, _ = _run_korringa(cls[-1], pt_big, [100.0], th_35, ph_az, 5.0, method="tree_cheb4_rre", pol_theta=90.0, pol_phi=0.0)
    ref_ed, _ = _run_edac(cls[-1], "azim", np.array([100.0]), th_35, ph_az, 5.0, td / "b2_cu_big_ed", pol_theta=90.0, pol_phi=0.0, iter_method="recursion", order_max=8)
    for dm, cl_i in zip(dmax_list, cls):
        pt_i = ttp._extract_edac_mt_phases(_EDAC_BIN, cl_i, 100.0, 5.0, td / f"b2_cu_pt_{dm}")
        k_i, _ = _run_korringa(cl_i, pt_i, [100.0], th_35, ph_az, 5.0, method="tree_cheb4_rre", pol_theta=90.0, pol_phi=0.0)
        e_i, _ = _run_edac(cl_i, "azim", np.array([100.0]), th_35, ph_az, 5.0, td / f"b2_cu_ed_{dm}", pol_theta=90.0, pol_phi=0.0, iter_method="recursion", order_max=8)
        rn_rows.append({
            "d_max": dm, "n_atoms": int(cl_i.n_atoms),
            "R_I_korringa": _r_mscd_eq14(k_i, ref_k), "R_avg_korringa": _r_edac_eq34(k_i, ref_k),
            "R_I_edac": _r_mscd_eq14(e_i, ref_ed), "R_avg_edac": _r_edac_eq34(e_i, ref_ed),
            "R_I_k_vs_ed": _r_mscd_eq14(k_i, e_i),
        })
        print(f"  Cu(111) R(N): dmax={dm:4.1f}, N={cl_i.n_atoms:3d} | R_I(K)={rn_rows[-1]['R_I_korringa']:.3e}, R_I(EDAC)={rn_rows[-1]['R_I_edac']:.3e}", flush=True)

    # Panel (b): W(110)+O 4f (3rd W layer, 250 eV, theta=46, LCP normal inc, N=65) R(order)
    # 1) Verify exact LCP parity vs EDAC exact on compact N=35, l_max=6 (D=1,715, ~5s in EDAC)
    cl_wo_sm = _build_w110_o(target_n=35, emitter_layer=3, l_max=6)
    ph_w = np.linspace(0.0, 180.0, 46)
    th_46 = np.full_like(ph_w, 46.0)
    ed_w_sm, _ = _run_edac(cl_wo_sm, "azim", np.array([250.0]), th_46, ph_w, 6.0, td / "b2_w_sm_ex", pol_mode="lcp", iter_method="exact", timeout_s=120.0)
    pt_wo_sm = ttp._extract_edac_mt_phases(_EDAC_BIN, cl_wo_sm, 250.0, 6.0, td / "b2_w_sm_pt")
    k_w_sm, _ = _run_korringa(cl_wo_sm, pt_wo_sm, [250.0], th_46, ph_w, 6.0, method="dense_lu", pol_mode="lcp")
    k_w_r_lcp = _pearson_chi(k_w_sm, ed_w_sm)
    k_w_ri_lcp = _r_mscd_eq14(k_w_sm * (8.0 * math.pi), ed_w_sm)
    print(f"  W(110)+O LCP exact parity (N=35, l=6): R_I={k_w_ri_lcp:.3e}, r={k_w_r_lcp:.8f}", flush=True)

    # 2) Full EDAC Fig. 4(a) cluster (N=65, l_max=8, D=5,265): use Korringa exact dense_lu as reference
    #    (EDAC exact single-threaded LU times out >120s at D=5,265)
    cl_wo = _build_w110_o(target_n=65, emitter_layer=3, l_max=8)
    pt_wo = ttp._extract_edac_mt_phases(_EDAC_BIN, cl_wo, 250.0, 6.0, td / "b2_w_pt")
    ed_w_ex, _ = _run_korringa(cl_wo, pt_wo, [250.0], th_46, ph_w, 6.0, method="dense_lu", pol_mode="lcp")
    ed_w_ex_scaled = ed_w_ex * (8.0 * math.pi)
    # Also compute Korringa R_I(N) vs EDAC rec8 for Cu(111) sanity check
    for row in rn_rows:
        row["R_I_edac_vs_kref"] = row["R_I_k_vs_ed"]

    r_ord_rows = []
    for n in range(1, 11):
        try:
            ej, _ = _run_edac(cl_wo, "azim", np.array([250.0]), th_46, ph_w, 6.0, td / f"b2_wj_{n}", pol_mode="lcp", iter_method="Jacobi", order_max=n, timeout_s=60.0)
            ri_j, ra_j = _r_mscd_eq14(ej, ed_w_ex_scaled), _r_edac_eq34(ej, ed_w_ex_scaled)
        except Exception:
            ri_j = ra_j = float("nan")
        try:
            er, _ = _run_edac(cl_wo, "azim", np.array([250.0]), th_46, ph_w, 6.0, td / f"b2_wr_{n}", pol_mode="lcp", iter_method="recursion", order_max=n, timeout_s=60.0)
            ri_r, ra_r = _r_mscd_eq14(er, ed_w_ex_scaled), _r_edac_eq34(er, ed_w_ex_scaled)
        except Exception:
            ri_r = ra_r = float("nan")
        try:
            kc, _ = _run_korringa(cl_wo, pt_wo, [250.0], th_46, ph_w, 6.0, method="edgedp", pol_mode="lcp", sweep_max_order=n)
            ri_e = _r_mscd_eq14(kc, ed_w_ex)
        except Exception:
            ri_e = float("nan")
        r_ord_rows.append({"order": n, "R_I_jacobi": ri_j, "R_avg_jacobi": ra_j, "R_I_recursion": ri_r, "R_avg_recursion": ra_r, "R_I_edgedp": ri_e})
        print(f"  W(110)+O ord={n:2d}: R_I(Jacobi)={ri_j:.3e}, R_I(rec)={ri_r:.3e}, R_I(edgedp)={ri_e:.3e}", flush=True)

    # Panel (c): R(l_max) for l_max=2..11 vs l_max=12 on W(110)+O (250 eV, LCP, N=65)
    cl_w12 = _build_w110_o(target_n=65, emitter_layer=3, l_max=12)
    pt_w12 = ttp._extract_edac_mt_phases(_EDAC_BIN, cl_w12, 250.0, 6.0, td / "b2_w12_pt")
    k_ref12, _ = _run_korringa(cl_w12, pt_w12, [250.0], th_46, ph_w, 6.0, method="tree_cheb4_rre", pol_mode="lcp")
    e_ref12, _ = _run_edac(cl_w12, "azim", np.array([250.0]), th_46, ph_w, 6.0, td / "b2_w12_ed", pol_mode="lcp", iter_method="recursion", order_max=8)
    k_re = float(np.real(pt_w12["k_tilde"][0]))
    lmax_rows = []
    for lm in range(2, 12):
        cl_l = _build_w110_o(target_n=65, emitter_layer=3, l_max=lm)
        pt_l = dict(pt_w12)
        pt_l["delta_l"] = np.asarray(pt_w12["delta_l"])[:, :, : lm + 1]
        kl, _ = _run_korringa(cl_l, pt_l, [250.0], th_46, ph_w, 6.0, method="tree_cheb4_rre", pol_mode="lcp")
        el, _ = _run_edac(cl_l, "azim", np.array([250.0]), th_46, ph_w, 6.0, td / f"b2_wlm_{lm}", pol_mode="lcp", iter_method="recursion", order_max=8)
        lmax_rows.append({
            "l_max": lm,
            "R_I_korringa": _r_mscd_eq14(kl, k_ref12), "R_avg_korringa": _r_edac_eq34(kl, k_ref12),
            "R_I_edac": _r_mscd_eq14(el, e_ref12), "R_avg_edac": _r_edac_eq34(el, e_ref12),
        })
        print(f"  W(110)+O l_max={lm:2d}: R_I(K)={lmax_rows[-1]['R_I_korringa']:.3e}, R_I(EDAC)={lmax_rows[-1]['R_I_edac']:.3e}", flush=True)

    return {
        "cu111_r_vs_n": rn_rows,
        "cu111_inset": {"phi_deg": ph_az.tolist(), "korringa": ref_k.tolist(), "edac": ref_ed.tolist()},
        "w110o_lcp_parity": {"R_I": k_w_ri_lcp, "r": k_w_r_lcp, "k_re_A_inv": k_re, "lmax_krmt": k_re * 1.25},
        "w110o_r_vs_order": r_ord_rows,
        "w110o_r_vs_lmax": lmax_rows,
    }


# ---------------------------------------------------------------------------
# B3: Polar Forward-Scattering Scans (Woodruff Fig. 4 & MSCD Fig. 5)
# ---------------------------------------------------------------------------

def run_b3(td: Path) -> Dict[str, Any]:
    print("\n================ B3: Polar Forward-Scattering Scans (Woodruff Fig. 4 & MSCD Fig. 5) ================", flush=True)
    # Panel (a): c(2x2)-CO/Ni(100) C 1s / O 1s at 1200 eV along [010] (phi=0) and [011] (phi=45)
    th_co = np.linspace(0.0, 70.0, 36)
    cl_c = _build_co_ni100("C", l_max=10)
    cl_o = _build_co_ni100("O", l_max=10)
    imfp_1200 = 16.0
    co_res: Dict[str, Any] = {}
    for phi_v, az_lbl in [(0.0, "[010] (phi=0)"), (45.0, "[011] (phi=45)")]:
        ph_arr = np.full_like(th_co, phi_v)
        ec, _ = _run_edac(cl_c, "polar", np.array([1200.0]), th_co, ph_arr, imfp_1200, td / f"b3_ec_{int(phi_v)}", iter_method="recursion", order_max=6)
        eo, _ = _run_edac(cl_o, "polar", np.array([1200.0]), th_co, ph_arr, imfp_1200, td / f"b3_eo_{int(phi_v)}", iter_method="recursion", order_max=6)
        ed_ratio = (ec / np.maximum(eo, 1e-30))
        ed_ratio /= max(float(ed_ratio[0]), 1e-30)

        pt_c = ttp._extract_edac_mt_phases(_EDAC_BIN, cl_c, 1200.0, imfp_1200, td / f"b3_ptc_{int(phi_v)}")
        pt_o = ttp._extract_edac_mt_phases(_EDAC_BIN, cl_o, 1200.0, imfp_1200, td / f"b3_pto_{int(phi_v)}")
        kc1, _ = _run_korringa(cl_c, pt_c, [1200.0], th_co, ph_arr, imfp_1200, method="edgedp")
        ko1, _ = _run_korringa(cl_o, pt_o, [1200.0], th_co, ph_arr, imfp_1200, method="edgedp")
        k1_ratio = kc1 / np.maximum(ko1, 1e-30)
        k1_ratio /= max(float(k1_ratio[0]), 1e-30)

        kc2, _ = _run_korringa(cl_c, None, [1200.0], th_co, ph_arr, imfp_1200, method="edgedp")
        ko2, _ = _run_korringa(cl_o, None, [1200.0], th_co, ph_arr, imfp_1200, method="edgedp")
        k2_ratio = kc2 / np.maximum(ko2, 1e-30)
        k2_ratio /= max(float(k2_ratio[0]), 1e-30)

        ms_ratio = None
        if phi_v == 0.0:
            try:
                mc, _ = _run_msspec_mi(cl_c, "polar", 1200.0, th_co, ph_arr, imfp_1200, td / "b3_msc")
                mo, _ = _run_msspec_mi(cl_o, "polar", 1200.0, th_co, ph_arr, imfp_1200, td / "b3_mso")
                mr = mc / np.maximum(mo, 1e-30)
                mr /= max(float(mr[0]), 1e-30)
                ms_ratio = mr.tolist()
            except Exception as exc:
                print(f"  [WARN] MsSpec CO/Ni(100) failed: {exc}", flush=True)

        print(f"  CO/Ni(100) {az_lbl}: R_I(L1 vs EDAC)={_r_mscd_eq14(k1_ratio, ed_ratio):.3e}, r(L2 vs EDAC)={_pearson_chi(k2_ratio, ed_ratio):.4f}", flush=True)
        co_res[str(int(phi_v))] = {
            "label": az_lbl, "theta_deg": th_co.tolist(),
            "edac": ed_ratio.tolist(), "korringa_l1": k1_ratio.tolist(), "korringa_l2": k2_ratio.tolist(),
            "msspec": ms_ratio,
            "R_I_l1": _r_mscd_eq14(k1_ratio, ed_ratio), "r_l1": _pearson_chi(k1_ratio, ed_ratio),
            "r_l2": _pearson_chi(k2_ratio, ed_ratio),
        }

    # Panel (b): Cu(111) 3p at 547 eV (MSCD Fig. 5, 35.23 deg forward-focusing peak)
    cl_cu = _build_cu111_n(65, emitter_layer=3, core_level="3p", l_max=10)
    th_cu = np.linspace(0.0, 75.0, 76)
    ph_cu = np.zeros_like(th_cu)
    imfp_547 = 9.5
    ed_cu, _ = _run_edac(cl_cu, "polar", np.array([547.0]), th_cu, ph_cu, imfp_547, td / "b3_cu_ed", iter_method="recursion", order_max=8)
    pt_cu = ttp._extract_edac_mt_phases(_EDAC_BIN, cl_cu, 547.0, imfp_547, td / "b3_cu_pt")
    k1_cu, _ = _run_korringa(cl_cu, pt_cu, [547.0], th_cu, ph_cu, imfp_547, method="tree_cheb4_rre")
    k2_cu, _ = _run_korringa(cl_cu, None, [547.0], th_cu, ph_cu, imfp_547, method="tree_cheb4_rre")
    ms_cu = None
    k_ph_cu = None
    r_ph_ms = float("nan")
    ri_ph_ms = float("nan")
    try:
        ms_dir = td / "b3_cu_ms"
        ms_arr, _ = _run_msspec_mi(cl_cu, "polar", 547.0, th_cu, ph_cu, imfp_547, ms_dir)
        ms_cu = ms_arr.tolist()
        tl_path = ms_dir / "work" / "output" / "tmatrix.tl"
        rad_path = ms_dir / "work" / "output" / "tmatrix.rad"
        if tl_path.exists():
            from korringa import io_legacy
            ph_pt = io_legacy.load_phagen_scattering_inputs(
                tl_path=tl_path, rad_path=rad_path if rad_path.exists() else None,
                energies_ext_eV=[547.0], cluster=cl_cu, v0_eV=cl_cu.V0_eV,
                imfp_A=imfp_547, l_max=int(cl_cu.l_max), per_atom=True,
            )
            k_ph_arr, _ = _run_korringa(cl_cu, ph_pt, [547.0], th_cu, ph_cu, imfp_547, method="tree_cheb4_rre")
            k_ph_cu = k_ph_arr.tolist()
            r_ph_ms = _pearson_chi(k_ph_arr, ms_arr)
            ri_ph_ms = _r_mscd_eq14(
                k_ph_arr / max(float(np.mean(k_ph_arr)), 1e-30),
                ms_arr / max(float(np.mean(ms_arr)), 1e-30),
            )
    except Exception as exc:
        print(f"  [WARN] MsSpec Cu(111) 547 eV failed: {exc}", flush=True)
    print(f"  Cu(111) 3p 547 eV: R_I(L1 vs EDAC)={_r_mscd_eq14(k1_cu * (8.0 * math.pi), ed_cu):.3e}, r(L1)={_pearson_chi(k1_cu, ed_cu):.5f}, r(L2)={_pearson_chi(k2_cu, ed_cu):.4f}", flush=True)

    return {
        "co_ni100_1200eV": co_res,
        "cu111_547eV": {
            "n_atoms": int(cl_cu.n_atoms), "theta_deg": th_cu.tolist(),
            "edac": ed_cu.tolist(), "korringa_l1": k1_cu.tolist(), "korringa_l2": k2_cu.tolist(),
            "msspec": ms_cu,
            "korringa_l1_phagen": k_ph_cu,
            "r_l1_phagen_vs_msspec": r_ph_ms,
            "R_I_l1_phagen_vs_msspec": ri_ph_ms,
            "R_I_l1": _r_mscd_eq14(k1_cu * (8.0 * math.pi), ed_cu), "r_l1": _pearson_chi(k1_cu, ed_cu),
            "r_l2": _pearson_chi(k2_cu, ed_cu),
            "r_msspec": _pearson_chi(np.asarray(ms_cu), ed_cu) if ms_cu is not None else float("nan"),
        },
    }


# ---------------------------------------------------------------------------
# B4: Full 2D Stereographic XPD (EDAC Fig. 5 Direct Reproduction)
# ---------------------------------------------------------------------------

def run_b4(td: Path) -> Dict[str, Any]:
    print("\n================ B4: 2D Stereographic XPD — W(110)+O 4f, 250 eV, LCP (EDAC Fig. 5, dense 2x2) ================", flush=True)
    # Dense 2 deg x 2 deg C2 wedge: phi in [0, 180) (90 pts) x theta in [0, 80] (41 pts) = 3,690 native points
    u_th = np.arange(0.0, 81.0, 2.0)
    u_ph = np.arange(0.0, 180.0, 2.0)
    th_g, ph_g = np.meshgrid(u_th, u_ph, indexing="ij")
    cl_150 = _build_w110_o(target_n=150, emitter_layer=1, l_max=8)
    cl_393 = _build_w110_o(target_n=393, emitter_layer=1, l_max=8)
    imfp = 6.0

    ed_grid, t_ed = _run_edac_parallel_2d(cl_150, u_th, u_ph, 250.0, imfp, td / "b4_ed150", pol_mode="lcp", iter_method="recursion", order_max=8)
    pt_150 = ttp._extract_edac_mt_phases(_EDAC_BIN, cl_150, 250.0, imfp, td / "b4_pt150")
    k1_flat, t_k1 = _run_korringa(cl_150, pt_150, [250.0], th_g.ravel(), ph_g.ravel(), imfp, method="tree_cheb4_rre", pol_mode="lcp")
    k1_grid = k1_flat.reshape(u_th.size, u_ph.size)
    k2_flat, t_k2 = _run_korringa(cl_150, None, [250.0], th_g.ravel(), ph_g.ravel(), imfp, method="tree_cheb4_rre", pol_mode="lcp")
    k2_grid = k2_flat.reshape(u_th.size, u_ph.size)
    k393_flat, t_k393 = _run_korringa(cl_393, None, [250.0], th_g.ravel(), ph_g.ravel(), imfp, method="tree_cheb4_rre", pol_mode="lcp")
    k393_grid = k393_flat.reshape(u_th.size, u_ph.size)

    def _chi_az(g: np.ndarray) -> np.ndarray:
        i0 = np.mean(g, axis=1, keepdims=True)
        return (g - i0) / np.maximum(i0, 1e-30)

    chi_ed = _chi_az(ed_grid)
    chi_k1 = _chi_az(k1_grid)
    chi_k2 = _chi_az(k2_grid)
    chi_k393 = _chi_az(k393_grid)
    scale_ed = max(float(np.max(np.abs(chi_ed))), 1e-30)
    raw_max_d = float(np.max(np.abs(chi_k1 - chi_ed)) / scale_ed)
    raw_rms_d = float(np.sqrt(np.mean((chi_k1 - chi_ed) ** 2)) / scale_ed)

    r_l1 = _pearson_chi(chi_k1, chi_ed)
    r_l2 = _pearson_chi(chi_k2, chi_ed)
    print(f"  W(110)+O N=150 (2x2, 3690 pts): EDAC_14P={t_ed:.1f} ms | K_L1={t_k1:.1f} ms (r={r_l1:.5f}, max|d|={raw_max_d:.3e}) | K_L2={t_k2:.1f} ms (r={r_l2:.4f})", flush=True)
    print(f"  W(110)+O N=393 (EDAC Fig. 5 exact size, 2x2): K_L2={t_k393:.1f} ms", flush=True)
    return {
        "grid_step_deg": 2.0,
        "u_th": u_th.tolist(), "u_ph": u_ph.tolist(),
        "edac_150_ms": round(t_ed, 2), "k_l1_150_ms": round(t_k1, 2),
        "k_l2_150_ms": round(t_k2, 2), "k_l2_393_ms": round(t_k393, 2),
        "r_l1_vs_edac": r_l1, "r_l2_vs_edac": r_l2,
        "raw_max_d_l1": raw_max_d, "raw_rms_d_l1": raw_rms_d,
        "chi_edac_150": chi_ed.tolist(),
        "chi_k_l1_150": chi_k1.tolist(),
        "chi_k_l2_150": chi_k2.tolist(),
        "chi_k_l2_393": chi_k393.tolist(),
    }


# ---------------------------------------------------------------------------
# B5: Scanned-Energy PhD + Structural Recovery R(Delta z) (MSCD Figs. 10 & 11)
# ---------------------------------------------------------------------------

def run_b5(td: Path) -> Dict[str, Any]:
    print("\n================ B5: Scanned-Energy PhD & R(Delta z) Recovery (MSCD Figs. 10 & 11) ================", flush=True)
    es = np.linspace(60.0, 550.0, 50)
    imfp_e = 7.0
    n_list = [44, 77, 119, 179]
    phd_sizes: Dict[str, Any] = {}
    solver_timings: Dict[str, float] = {}
    for n_at in n_list:
        cl_n = _build_cu111_n(n_at, emitter_layer=3, core_level="3p", l_max=8)
        k_n, tk = _run_korringa(cl_n, None, es, [0.0], [0.0], imfp_e, method="cocg", pol_theta=10.0)
        e_n, te = _run_edac_parallel_energy(cl_n, es, 0.0, 0.0, imfp_e, td / f"b5_ed_{n_at}", iter_method="recursion", order_max=6)
        phd_sizes[str(n_at)] = {
            "n_atoms": int(cl_n.n_atoms), "korringa_ms": round(tk, 2), "edac_14p_ms": round(te, 2),
            "chi_korringa": _chi_mod(k_n).tolist(), "chi_edac": _chi_mod(e_n).tolist(),
            "r_vs_edac": _pearson_chi(_chi_mod(k_n), _chi_mod(e_n)),
        }
        print(f"  Cu(111) 3p PhD N={n_at:3d}: K(cocg)={tk:7.1f} ms | EDAC_rec6(14P)={te:7.1f} ms | r={phd_sizes[str(n_at)]['r_vs_edac']:.4f}", flush=True)

    # Multi-solver timing on N=77 50-E PhD scan
    cl_77 = _build_cu111_n(77, emitter_layer=3, core_level="3p", l_max=8)
    for mk in ("dense_lu", "cocg", "block_pcocr", "tree_cheb4_rre", "edgedp"):
        try:
            _, tm = _run_korringa(cl_77, None, es, [0.0], [0.0], imfp_e, method=mk, pol_theta=10.0)
            solver_timings[mk] = round(tm, 2)
            print(f"  N=77 50-E PhD [{mk:16s}]: {tm:8.1f} ms", flush=True)
        except Exception as exc:
            print(f"  [WARN] N=77 [{mk}] failed: {exc}", flush=True)

    # Panel (b): MSCD Fig. 11 — R_I(Delta z) varying 1st interlayer spacing in [-0.15, +0.15] A
    dz_grid = np.round(np.linspace(-0.15, 0.15, 11), 3)
    cl_ref = _build_cu111_n(44, emitter_layer=3, core_level="3p", l_max=8, dz1_A=0.0)
    i_ref, _ = _run_korringa(cl_ref, None, es[:25], [0.0], [0.0], imfp_e, method="dense_lu", pol_theta=10.0)
    rdz: Dict[str, List[float]] = {"cocg": [], "tree_cheb4_rre": [], "edgedp": []}
    for dz in dz_grid:
        cl_dz = _build_cu111_n(44, emitter_layer=3, core_level="3p", l_max=8, dz1_A=float(dz))
        for mk in ("cocg", "tree_cheb4_rre", "edgedp"):
            arr, _ = _run_korringa(cl_dz, None, es[:25], [0.0], [0.0], imfp_e, method=mk, pol_theta=10.0)
            rdz[mk].append(_r_mscd_eq14(arr, i_ref))
    print(f"  R(dz) minima: cocg={dz_grid[int(np.argmin(rdz['cocg']))]:+.3f} A, tree={dz_grid[int(np.argmin(rdz['tree_cheb4_rre']))]:+.3f} A, edgedp={dz_grid[int(np.argmin(rdz['edgedp']))]:+.3f} A", flush=True)

    return {
        "energies_eV": es.tolist(), "phd_sizes": phd_sizes, "n77_solver_ms": solver_timings,
        "rdz": {"dz_A": dz_grid.tolist(), "R_I": rdz},
    }


# ---------------------------------------------------------------------------
# B6: Accuracy-vs-Time Pareto Frontier & (N, l_max) Crossover (EDAC Fig. 1 & MSCD Fig. 8)
# ---------------------------------------------------------------------------

def run_b6(td: Path) -> Dict[str, Any]:
    print("\n================ B6: Pareto Frontier & (N, l_max) Crossover (EDAC Fig. 1 & MSCD Fig. 8) ================", flush=True)
    gpu_ok, gpu_free, gpu_util = _gpu_free_info()
    print(f"  GPU status: usable={gpu_ok}, free={gpu_free} MiB, util={gpu_util}%", flush=True)

    # Panel (a): MSCD Fig. 8 Pareto on Cu(111) 3p (150 eV, N=86, l_max=7, D=5,504)
    cl_86 = _build_cu111_n(86, emitter_layer=3, core_level="3p", l_max=7)
    th_p = np.linspace(0.0, 70.0, 71)
    ph_p = np.zeros_like(th_p)
    ke = 150.0
    imfp = 5.5
    pt_86 = ttp._extract_edac_mt_phases(_EDAC_BIN, cl_86, ke, imfp, td / "b6_pt86")
    ref_86, t_ref = _run_korringa(cl_86, pt_86, [ke], th_p, ph_p, imfp, method="dense_lu")
    pareto: List[Dict[str, Any]] = []
    for mk, dev in [
        ("dense_lu", "cpu"), ("sym_ldl", "cpu"), ("tree_cheb4_rre", "cpu"),
        ("fgmres_tree", "cpu"), ("cocg", "cpu"), ("block_pcocr", "cpu"),
        ("cbs", "cpu"), ("edgedp", "cpu"), ("fmm_octree", "cpu"),
    ]:
        try:
            pm = "fmm_octree" if mk == "fmm_octree" else ("edgedp" if mk == "edgedp" else "pair_rtr")
            m_name = "block_pcocr" if mk == "fmm_octree" else mk
            arr, wm = _run_korringa(cl_86, pt_86, [ke], th_p, ph_p, imfp, method=m_name, prop_mode=pm, fmm_eps=1e-4 if pm == "fmm_octree" else 0.0, device=dev)
            ri = _r_mscd_eq14(arr, ref_86)
            pareto.append({"name": mk, "device": dev, "wall_ms": round(wm, 2), "R_I": ri, "group": "korringa_cpu"})
            print(f"  [PARETO] {mk:18s} (cpu): {wm:8.1f} ms | R_I={ri:.3e}", flush=True)
        except Exception as exc:
            print(f"  [WARN] {mk} (cpu) failed: {exc}", flush=True)

    # Optional uncontended GPU rows for Pareto
    if gpu_ok:
        for mk in ("dense_lu", "tree_cheb4_rre", "edgedp", "cbs"):
            try:
                arr, wm = _run_korringa(cl_86, pt_86, [ke], th_p, ph_p, imfp, method=mk, device="gpu")
                ri = _r_mscd_eq14(arr, ref_86)
                pareto.append({"name": f"{mk}_gpu", "device": "gpu", "wall_ms": round(wm, 2), "R_I": ri, "group": "korringa_gpu"})
                print(f"  [PARETO] {mk:18s} (gpu): {wm:8.1f} ms | R_I={ri:.3e}", flush=True)
            except Exception as exc:
                print(f"  [WARN] {mk} (gpu) failed: {exc}", flush=True)

    # EDAC rec orders 2,4,6,8 + exact (120s timeout) — scale by 1/(8*pi) to match Korringa normalization
    for ord_n in (2, 4, 6, 8):
        try:
            arr, wm = _run_edac(cl_86, "polar", np.array([ke]), th_p, ph_p, imfp, td / f"b6_ed_r{ord_n}", iter_method="recursion", order_max=ord_n)
            ri = _r_mscd_eq14(arr / (8.0 * math.pi), ref_86)
            pareto.append({"name": f"EDAC rec{ord_n}", "device": "cpu", "wall_ms": round(wm, 2), "R_I": ri, "group": "edac"})
            print(f"  [PARETO] EDAC rec{ord_n:<10d}     : {wm:8.1f} ms | R_I={ri:.3e}", flush=True)
        except Exception:
            pass
    try:
        arr, wm = _run_edac(cl_86, "polar", np.array([ke]), th_p, ph_p, imfp, td / "b6_ed_ex", iter_method="exact", timeout_s=120.0)
        pareto.append({"name": "EDAC exact", "device": "cpu", "wall_ms": round(wm, 2), "R_I": _r_mscd_eq14(arr / (8.0 * math.pi), ref_86), "group": "edac"})
    except Exception:
        print("  [PARETO] EDAC exact > 120s (skipped)", flush=True)

    try:
        arr, wm = _run_msspec_mi(cl_86, "polar", ke, th_p, ph_p, imfp, td / "b6_ms_mi")
        ri_ms = _r_mscd_eq14(arr / max(float(np.mean(arr)), 1e-30), ref_86 / max(float(np.mean(ref_86)), 1e-30))
        pareto.append({"name": "MsSpec MI (14T)", "device": "cpu", "wall_ms": round(wm, 2), "R_I": ri_ms, "group": "msspec"})
        print(f"  [PARETO] MsSpec MI (14T)      : {wm:8.1f} ms | R_I(shape)={ri_ms:.3e}", flush=True)
    except Exception as exc:
        print(f"  [WARN] MsSpec MI failed: {exc}", flush=True)

    # Panel (b): EDAC Fig. 1 (N, l_max) winning-solver grid on CPU 14T
    ns = [25, 50, 100, 160]
    lms = [4, 6, 8, 10]
    grid_rows = []
    for n_at in ns:
        for lm in lms:
            d_dim = n_at * (lm + 1) ** 2
            cl_g = _build_cu111_n(n_at, emitter_layer=2, core_level="3p", l_max=lm)
            pt_g = ttp._extract_edac_mt_phases(_EDAC_BIN, cl_g, 200.0, 6.5, td / f"b6_g_{n_at}_{lm}")
            cands = ["tree_cheb4_rre", "fgmres_tree", "cocg"]
            if d_dim <= 6500:
                cands = ["dense_lu", "sym_ldl"] + cands
            times_g: Dict[str, float] = {}
            for mk in cands:
                try:
                    _, wm = _run_korringa(cl_g, pt_g, [200.0], th_p[:36], ph_p[:36], 6.5, method=mk)
                    times_g[mk] = round(wm, 2)
                except Exception:
                    pass
            winner = min(times_g, key=times_g.get) if times_g else "n/a"
            win_ms = times_g.get(winner, float("nan"))
            ed_rec_ms = float("nan")
            try:
                _, ed_rec_ms = _run_edac(cl_g, "polar", np.array([200.0]), th_p[:36], ph_p[:36], 6.5, td / f"b6_ged_{n_at}_{lm}", iter_method="recursion", order_max=6, timeout_s=60.0)
            except Exception:
                pass
            grid_rows.append({
                "n_atoms": n_at, "l_max": lm, "matrix_dim": d_dim,
                "winner": winner, "winner_ms": win_ms, "all_ms": times_g,
                "edac_rec6_ms": round(ed_rec_ms, 2) if math.isfinite(ed_rec_ms) else None,
            })
            print(f"  [GRID] N={n_at:3d}, l={lm:2d} (D={d_dim:5d}): winner={winner:14s} {win_ms:7.1f} ms | EDAC_rec6={ed_rec_ms:.1f} ms", flush=True)

    return {
        "gpu_info": {"usable": gpu_ok, "free_mb": gpu_free, "util_pct": gpu_util},
        "pareto_cu86": pareto,
        "crossover_grid": {"ns": ns, "lmaxs": lms, "cells": grid_rows},
    }


def main() -> int:
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    data: Dict[str, Any] = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "edac_binary": str(_EDAC_BIN),
        "msspec_mi_env": _MSSPEC_MI_ENV,
    }
    if _JSON_PATH.exists():
        try:
            prev = json.loads(_JSON_PATH.read_text(encoding="utf-8"))
            for k in ("B1", "B2", "B3", "B4", "B5", "B6"):
                if k in prev:
                    data[k] = prev[k]
                    print(f"[RESUME] Keeping cached {k} from {_JSON_PATH.name}", flush=True)
        except Exception:
            pass
    with tempfile.TemporaryDirectory(prefix="korringa_lit_bench_") as td_s:
        td = Path(td_s)
        for key, fn in [("B1", run_b1), ("B2", run_b2), ("B3", run_b3), ("B4", run_b4), ("B5", run_b5), ("B6", run_b6)]:
            if key in data:
                continue
            data[key] = fn(td)
            data["total_wall_s"] = round(time.perf_counter() - t0, 2)
            _checkpoint(data)
    print(f"\n[DONE] Saved {_JSON_PATH} in {data['total_wall_s']:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
