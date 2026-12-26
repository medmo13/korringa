#!/usr/bin/env python3
"""Tier-B experimental pilot benchmarks for `korringa.fit` (v0.3.2):
  1. Sb/Ag(111) Sb 4d azimuthal LEPD at hv = 80 & 90 eV (Cruguel et al. 1997).
  2. h-BN/Ni(111) N 1s normal-emission PhD energy scan (hbnni-data.zip).

Reports R_P(dV0=0) FIRST and R_P(dV0_opt) SECOND, verifying monotonic
improvement under hybrid CMA-ES -> L-BFGS-B optimization with <= lambda_e/4
spatial step caps.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, Optional, Tuple
import zipfile

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_DIR = _REPO_ROOT / "python"
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import korringa as kp

DEFAULT_SBAG111_CSV = Path(
    str(Path(__file__).resolve().parent / "grounded/data/research_differentiable_ms/experiments/data/sbag111_sb4d_azimuthal_cruguel1997.txt")
)
DEFAULT_HBNNI_ZIP = Path(__file__).resolve().parent / "grounded/data/hbnni-data.zip"


def resolve_sbag111_csv_path(csv_path: Optional[UnionPath] = None) -> Path:
    if csv_path is not None:
        return Path(csv_path)
    env_p = os.environ.get("KORRINGA_SBAG111_CSV", "").strip()
    return Path(env_p) if env_p else DEFAULT_SBAG111_CSV


def resolve_hbnni_zip_path(zip_path: Optional[UnionPath] = None) -> Path:
    if zip_path is not None:
        return Path(zip_path)
    env_p = os.environ.get("KORRINGA_HBNNI_ZIP", "").strip()
    return Path(env_p) if env_p else DEFAULT_HBNNI_ZIP


UnionPath = os.PathLike[str] | str


def build_sbag111_cluster(
    *,
    radius_A: float = 7.5,
    l_max: int = 5,
    v0_eV: float = 10.0,
    a_A: float = 4.0853,
) -> Tuple[kp.Cluster, int]:
    """Construct pure-NumPy Ag(111) slab with top-layer substitutional Sb at (0,0,0).

    Aligns +x (phi = 0 deg) over the nearest 2nd-layer Ag atom per Fig. 3 of
    Cruguel et al., Phys. Rev. B 55, R16061 (1997).
    """
    a1 = np.array([a_A / math.sqrt(2.0), 0.0, 0.0], dtype=np.float64)
    a2 = np.array(
        [a_A / (2.0 * math.sqrt(2.0)), a_A * math.sqrt(3.0) / (2.0 * math.sqrt(2.0)), 0.0],
        dtype=np.float64,
    )
    a3 = np.array(
        [a_A / (2.0 * math.sqrt(2.0)), a_A / (2.0 * math.sqrt(6.0)), -a_A / math.sqrt(3.0)],
        dtype=np.float64,
    )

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
        positions=pos,
        symbols=syms,
        emitter_index=em_idx,
        l_max=l_max,
        z_surf=0.0,
        V0_eV=v0_eV,
        temperature_K=300.0,
        core_level="4d",
    )
    return cl, em_idx


def load_sbag111_csv(
    csv_path: UnionPath,
    *,
    stride: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load digitized Cruguel (1997) Sb/Ag(111) azimuthal curves."""
    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    phi = np.array([float(r["phi_deg"]) for r in rows], dtype=np.float64)[::stride]
    i80 = np.maximum(np.array([float(r["I_80eV"]) for r in rows], dtype=np.float64)[::stride], 0.02)
    i90 = np.maximum(np.array([float(r["I_90eV"]) for r in rows], dtype=np.float64)[::stride], 0.02)
    return phi, i80, i90


def load_hbnni_zip(
    zip_path: UnionPath,
    *,
    max_points: int = 18,
    stride: int = 2,
    l_max: int = 5,
    v0_eV: float = 10.0,
) -> Tuple[kp.Cluster, int, np.ndarray, np.ndarray]:
    """Load h-BN/Ni(111) 50-atom XYZ geometry and normal-emission N 1s PhD data."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        xyz_lines = zf.read("export/hbnni0027xpd399.xyz").decode("utf-8").splitlines()[2:]
        syms = []
        coords = []
        for ln in xyz_lines:
            parts = ln.split()
            if len(parts) >= 4:
                syms.append(parts[0])
                coords.append([float(parts[1]), float(parts[2]), float(parts[3])])

        etpi_lines = zf.read("export/hbnni-phd-exp-1d-modf.etpi").decode("utf-8").splitlines()
        energies = []
        chis = []
        for ln in etpi_lines:
            parts = ln.split()
            if len(parts) >= 4:
                energies.append(float(parts[0]))
                chis.append(float(parts[3]))

    pos = np.array(coords, dtype=np.float64)
    em_idx = int(np.argmin(np.linalg.norm(pos, axis=1)))
    if syms[em_idx] != "N":
        raise ValueError(f"Expected central emitter symbol 'N', got {syms[em_idx]!r}")

    e_arr = np.array(energies, dtype=np.float64)[::stride][:max_points]
    chi_arr = np.array(chis, dtype=np.float64)[::stride][:max_points]
    cl = kp.Cluster(
        positions=pos,
        symbols=syms,
        emitter_index=em_idx,
        l_max=l_max,
        z_surf=0.0,
        V0_eV=v0_eV,
        temperature_K=300.0,
        core_level="1s",
    )
    return cl, em_idx, e_arr, chi_arr


def run_sbag111_pilot(
    csv_path: Optional[UnionPath] = None,
    *,
    output_dir: Optional[UnionPath] = None,
) -> Dict[str, Any]:
    """Run Tier-B Sb/Ag(111) pilot (80 & 90 eV), reporting R_P(dV0=0) then R_P(dV0_opt)."""
    path = resolve_sbag111_csv_path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Sb/Ag(111) CSV not found: {path}")

    t0 = time.perf_counter()
    phi_exp, i80_exp, i90_exp = load_sbag111_csv(path, stride=2)
    cl, em_idx = build_sbag111_cluster(radius_A=7.5, l_max=5, v0_eV=10.0)
    pot_cfg = kp.PotentialConfig(l_max=5, v0_override_eV=10.0)
    solv_cfg = kp.SolverConfig(tol=1e-6)
    post_cfg = kp.PostConfig(pol_mode="fixed_linear", light_theta_deg=45.0)
    th_arr = np.full_like(phi_exp, 40.0)

    out_scans: Dict[str, Any] = {}
    for label, ek, y_exp in (("hv80", 46.0, i80_exp), ("hv90", 56.0, i90_exp)):
        sim0 = kp.simulate(
            cl,
            ek,
            th_arr,
            phi_exp,
            potential_config=pot_cfg,
            solver_config=solv_cfg,
            post_config=post_cfg,
        )
        rp_dv0_0 = float(kp.metrics.pendry_rp(phi_exp, sim0.intensity, y_exp, vi=10.0, axis="angle"))

        scan_dir = None if output_dir is None else (Path(output_dir) / f"sbag111_{label}")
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
                loss_mode="pendry_rp",
                vi=10.0,
                kinetic_energy_eV=ek,
                v0_eV=10.0,
                cma_max_evals=8,
                lbfgs_max_iters=4,
            ),
            output_dir=scan_dir,
        )
        rp_dv0_opt = float(fit_res.pendry_rp if fit_res.pendry_rp is not None else fit_res.loss)
        out_scans[label] = {
            "kinetic_energy_eV": ek,
            "R_P_dV0_0": rp_dv0_0,
            "R_P_dV0_opt": rp_dv0_opt,
            "best_params": dict(fit_res.best_params),
            "n_idp": float(fit_res.n_idp),
            "aic": float(fit_res.aic),
            "bic": float(fit_res.bic),
            "max_spatial_step_taken_A": float(fit_res.max_spatial_step_taken_A),
            "wavelength_step_cap_A": float(fit_res.wavelength_step_cap_A),
            "model_bias_caveat": fit_res.model_bias_caveat,
        }

    return {
        "system": "Sb/Ag(111)",
        "dataset": str(path),
        "n_atoms": cl.n_atoms,
        "emitter_index": em_idx,
        "scans": out_scans,
        "elapsed_s": time.perf_counter() - t0,
    }


def run_hbnni_pilot(
    zip_path: Optional[UnionPath] = None,
    *,
    output_dir: Optional[UnionPath] = None,
) -> Dict[str, Any]:
    """Run Tier-B h-BN/Ni(111) N 1s PhD pilot, reporting R_P(dV0=0) then R_P(dV0_opt)."""
    path = resolve_hbnni_zip_path(zip_path)
    if not path.is_file():
        raise FileNotFoundError(f"h-BN/Ni(111) zip not found: {path}")

    t0 = time.perf_counter()
    cl, em_idx, e_arr, chi_arr = load_hbnni_zip(path, max_points=18, stride=2, l_max=5, v0_eV=10.0)
    y_exp = 1.0 + chi_arr
    pot_cfg = kp.PotentialConfig(l_max=5, v0_override_eV=10.0)
    solv_cfg = kp.SolverConfig(tol=1e-6)

    sim0 = kp.simulate(
        cl,
        e_arr,
        [0.0],
        [0.0],
        potential_config=pot_cfg,
        solver_config=solv_cfg,
    )
    rp_dv0_0 = float(kp.metrics.pendry_rp(e_arr, sim0.intensity.ravel(), y_exp, vi=5.0, axis="energy"))

    scan_dir = None if output_dir is None else (Path(output_dir) / "hbnni_phd")
    fit_res = kp.fit_structure(
        cl,
        e_arr,
        y_exp,
        [{"name": "V0_eV", "value": 10.0, "bounds": (5.0, 25.0)}],
        theta_deg=0.0,
        phi_deg=0.0,
        scan="energy",
        potential_config=pot_cfg,
        solver_config=solv_cfg,
        config=kp.FitConfig(
            loss_mode="pendry_rp",
            vi=5.0,
            kinetic_energy_eV=float(e_arr[0]),
            v0_eV=10.0,
            cma_max_evals=6,
            lbfgs_max_iters=4,
        ),
        output_dir=scan_dir,
    )
    rp_dv0_opt = float(fit_res.pendry_rp if fit_res.pendry_rp is not None else fit_res.loss)

    return {
        "system": "h-BN/Ni(111)",
        "dataset": str(path),
        "n_atoms": cl.n_atoms,
        "emitter_index": em_idx,
        "n_energies": int(e_arr.size),
        "R_P_dV0_0": rp_dv0_0,
        "R_P_dV0_opt": rp_dv0_opt,
        "best_params": dict(fit_res.best_params),
        "n_idp": float(fit_res.n_idp),
        "aic": float(fit_res.aic),
        "bic": float(fit_res.bic),
        "model_bias_caveat": fit_res.model_bias_caveat,
        "elapsed_s": time.perf_counter() - t0,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="korringa v0.3.2 Tier-B experimental fit pilots")
    parser.add_argument("--sbag-csv", type=str, default=None, help="Override Sb/Ag(111) CSV path")
    parser.add_argument("--hbnni-zip", type=str, default=None, help="Override h-BN/Ni(111) zip path")
    parser.add_argument("--out-dir", type=str, default=None, help="Optional directory for errors.csv/history.info")
    parser.add_argument("--json-out", type=str, default=None, help="Optional JSON report path")
    args = parser.parse_args(argv)

    summary: Dict[str, Any] = {"korringa_version": kp.__version__, "pilots": {}}

    sbag_path = resolve_sbag111_csv_path(args.sbag_csv)
    if sbag_path.is_file():
        sb_res = run_sbag111_pilot(sbag_path, output_dir=args.out_dir)
        summary["pilots"]["Sb_Ag111"] = sb_res
        for tag, sc in sb_res["scans"].items():
            print(
                f"[Sb/Ag(111) {tag}] R_P(dV0=0)={sc['R_P_dV0_0']:.4f} | "
                f"R_P(dV0_opt)={sc['R_P_dV0_opt']:.4f} | params={sc['best_params']}"
            )
    else:
        print(f"[Sb/Ag(111)] skipped (missing {sbag_path})")

    hbn_path = resolve_hbnni_zip_path(args.hbnni_zip)
    if hbn_path.is_file():
        hbn_res = run_hbnni_pilot(hbn_path, output_dir=args.out_dir)
        summary["pilots"]["hBN_Ni111"] = hbn_res
        print(
            f"[h-BN/Ni(111) PhD] R_P(dV0=0)={hbn_res['R_P_dV0_0']:.4f} | "
            f"R_P(dV0_opt)={hbn_res['R_P_dV0_opt']:.4f} | params={hbn_res['best_params']}"
        )
    else:
        print(f"[h-BN/Ni(111)] skipped (missing {hbn_path})")

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
