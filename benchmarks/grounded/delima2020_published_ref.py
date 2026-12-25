#!/usr/bin/env python3
"""Standalone metrics and reference constants from de Lima et al., 2D Mater. 7, 035006 (2020)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np


def si_rfactor(
    chi_sim: np.ndarray,
    chi_exp: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[float, float]:
    """Exact de Lima et al. SI Eq. (1) R-factor minimized analytically over alpha > 0."""
    s = np.asarray(chi_sim, dtype=np.float64).ravel()
    e = np.asarray(chi_exp, dtype=np.float64).ravel()
    w = np.ones_like(s) if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    m = np.isfinite(s) & np.isfinite(e) & np.isfinite(w) & (w > 0.0)
    s, e, w = s[m], e[m], w[m]
    S = float(np.sum(w * s * s))
    E = float(np.sum(w * e * e))
    C = float(np.sum(w * s * e))
    if S <= 1e-30 or E <= 1e-30:
        return 1.0, 1.0
    if C <= 0.0:
        alpha = 1e-6
    else:
        alpha = float(np.sqrt(E / S))
    num = float(np.sum(w * (alpha * s - e) ** 2))
    den = float(np.sum(w * ((alpha * s) ** 2 + e ** 2)))
    return num / max(den, 1e-30), alpha


def loess_normalize(
    x: np.ndarray,
    y: np.ndarray,
    frac: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Locally weighted linear regression (LOESS, SI p. 2) background N(x) & chi = (y - N)/N."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    n = len(xv)
    if n < 5:
        mu = max(float(np.mean(yv)), 1e-30)
        return (yv - mu) / mu, np.full_like(yv, mu)
    k = max(5, int(np.ceil(frac * n)))
    xs = float(np.max(xv) - np.min(xv))
    if xs <= 0.0:
        mu = max(float(np.mean(yv)), 1e-30)
        return (yv - mu) / mu, np.full_like(yv, mu)
    xn = (xv - float(np.min(xv))) / xs
    bg = np.empty_like(yv)
    for i in range(n):
        d = np.abs(xn - xn[i])
        h = float(np.partition(d, min(k - 1, n - 1))[min(k - 1, n - 1)])
        h = max(h, 1e-9)
        u = np.clip(d / h, 0.0, 1.0)
        w = (1.0 - u ** 3) ** 3
        dx = xn - xn[i]
        W0 = float(np.sum(w))
        W1 = float(np.sum(w * dx))
        W2 = float(np.sum(w * dx * dx))
        Y0 = float(np.sum(w * yv))
        Y1 = float(np.sum(w * dx * yv))
        det = W0 * W2 - W1 * W1
        if abs(det) > 1e-20:
            bg[i] = (W2 * Y0 - W1 * Y1) / det
        else:
            bg[i] = Y0 / max(W0, 1e-30)
    bg = np.maximum(bg, 1e-30)
    return (yv - bg) / bg, bg


def pendry_uncertainty(
    d_grid: np.ndarray,
    r_grid: np.ndarray,
    mode: str = "xpd",
) -> dict[str, float]:
    """SI Eq. (2): fit R(d) = R_min + A*(d - d0)^2 near minimum and return delta_d."""
    dg = np.asarray(d_grid, dtype=np.float64)
    rg = np.asarray(r_grid, dtype=np.float64)
    idx = int(np.argmin(rg))
    lo = max(0, idx - 2)
    hi = min(len(dg), idx + 3)
    if hi - lo < 3:
        lo = max(0, len(dg) - 3)
        hi = len(dg)
    ds, rs = dg[lo:hi], rg[lo:hi]
    c2, c1, c0 = np.polyfit(ds, rs, 2)
    if c2 <= 1e-6:
        return {"d0": float(dg[idx]), "R_min": float(rg[idx]), "A": 0.0, "delta_d": float("nan")}
    d0 = float(np.clip(-c1 / (2.0 * c2), dg[0], dg[-1]))
    rmin = float(max(c0 - c1 * c1 / (4.0 * c2), 1e-4))
    frac = 0.16 if mode == "xpd" else 0.36
    delta_d = float(np.sqrt(frac * rmin / c2))
    return {"d0": d0, "R_min": rmin, "A": float(c2), "delta_d": delta_d}


PUBLISHED_TABLE2: dict[str, Any] = {
    "d_n_rh_pore_xpd": {"R_min": 0.11, "d0": 2.19, "delta_d": 0.06},
    "d_n_rh_pore_phd": {"R_min": 0.23, "d0": 2.20, "delta_d": 0.03},
    "d_n_rh_pore_combined": {"d0": 2.20, "delta_d": 0.03},
    "d_n_rh_wire_xpd": {"R_min": 0.10, "d0": 2.94, "delta_d": 0.17},
    "d_n_rh_wire_phd": {"R_min": 0.42, "d0": 3.03, "delta_d": 0.05},
    "d_n_rh_wire_combined": {"d0": 2.98, "delta_d": 0.09},
    "corrugation_combined": {"d0": 0.80, "delta_d": 0.10},
    "d_nb_pore_xpd": {"R_min": 0.11, "d0": 0.07, "delta_d": 0.10},
    "d_nb_wire_xpd": {"R_min": 0.10, "d0": 0.01, "delta_d": 0.16},
}

PUBLISHED_SI_TABLE1: dict[str, dict[str, Any]] = {
    "pore_top_fcc_xpd": {
        "d_n_rh": 2.19, "d_nb": 0.07, "a_bn": 2.502, "v0_ev": 24.0,
        "theta_debye_k": 496.0, "max_path_ang": 4.33, "zsurf_ang": 0.95, "twin_frac": 0.30,
    },
    "pore_top_fcc_phd": {
        "d_n_rh": 2.20, "a_bn": 2.504, "v0_ev": 22.0,
        "theta_debye_k": 397.0, "max_path_ang": 4.25, "zsurf_ang": 0.91,
    },
    "wire_hcp_top_xpd": {
        "d_n_rh": 2.94, "d_nb": 0.01, "a_bn": 2.501, "v0_ev": 25.0,
        "theta_debye_k": 248.0, "max_path_ang": 3.81, "zsurf_ang": 0.95,
    },
    "wire_hcp_top_phd": {
        "d_n_rh": 3.03, "a_bn": 2.507, "v0_ev": 21.0,
        "theta_debye_k": 164.0, "max_path_ang": 4.42, "zsurf_ang": 0.93,
    },
    "wire_fcc_hcp_xpd": {
        "d_n_rh": 2.94, "d_nb": 0.01, "a_bn": 2.505, "v0_ev": 18.0,
        "theta_debye_k": 181.0, "max_path_ang": 3.69, "zsurf_ang": 0.94,
    },
    "wire_fcc_hcp_phd": {
        "d_n_rh": 3.03, "a_bn": 2.509, "v0_ev": 21.0,
        "theta_debye_k": 152.0, "max_path_ang": 4.53, "zsurf_ang": 0.93,
    },
}


class Delima2020PublishedRef:
    """Loads vendored numerical dataset from de Lima et al. (2020)."""

    def __init__(self) -> None:
        ext = Path(os.environ.get("KORRINGA_EXT_ROOT", str(Path(__file__).resolve().parent / "data")))
        npz_p = ext / "SOLUTION_Series_Expansion/08_wideband_damped_fmm/work/delima2020_published_exp.npz"
        json_p = ext / "SOLUTION_Series_Expansion/08_wideband_damped_fmm/work/delima2020_published_exp.json"
        self.arrays = dict(np.load(npz_p, allow_pickle=False))
        self.meta = json.loads(json_p.read_text(encoding="utf-8")) if json_p.exists() else {}
