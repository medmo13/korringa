"""Accuracy metrics, Pendry R-factor, anisotropy, and exact analytic references for korringa.

References:
  - J. B. Pendry, J. Phys. C: Solid State Phys. 13, 937 (1980) [Pendry R_P factor]
  - M. A. Van Hove, W. H. Weinberg, and C.-M. Chan, Low-Energy Electron Diffraction (1986) [R1, R2]
  - J. Korringa, Physica 13, 392 (1947); W. Kohn & N. Rostoker, Phys. Rev. 94, 1111 (1954) [G0]
  - J. Cohen and U. Fano, Phys. Rev. 150, 30 (1966) [two-center photoionization interference]
"""

from __future__ import annotations

import cmath
import math
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union
import numpy as np

# CODATA 2018 fundamental physical constants (SSoT matching
# include/korringa/types.hpp and Taris/include/taris/taris.h).
BOHR_A = 0.529177210903
RYDBERG_EV = 13.605693122994
HARTREE_EV = 27.211386245988  # 2 * RYDBERG_EV
HBAR2_2ME = RYDBERG_EV * BOHR_A * BOHR_A  # 3.809982116140719 eV * A^2
ALPHA_FS = 7.2973525693e-3


def normalize_intensity(
    intensity: np.ndarray,
    mode: str = "mean",
) -> np.ndarray:
    """Normalize an intensity curve or 2D map by 'mean', 'max', 'l2', or 'sum'."""
    arr = np.asarray(intensity, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    if mode == "mean":
        denom = float(np.mean(np.abs(arr)))
    elif mode == "max":
        denom = float(np.max(np.abs(arr)))
    elif mode == "l2":
        denom = float(np.linalg.norm(arr.ravel()))
    elif mode == "sum":
        denom = float(np.sum(np.abs(arr)))
    else:
        raise ValueError(f"Unknown normalization mode: {mode!r}")
    return arr / denom if denom > 1e-30 else arr.copy()


def compute_chi(
    intensity: np.ndarray,
    intensity_direct: Optional[np.ndarray] = None,
    smooth_window: int = 0,
) -> np.ndarray:
    """Compute PED modulation anisotropy chi = (I - I0) / I0.

    Uses exact direct wave intensity I0 when provided; otherwise uses a smooth
    low-order polynomial baseline (if smooth_window > 0) or mean normalization.
    """
    arr = np.asarray(intensity, dtype=np.float64)
    if intensity_direct is not None:
        i0 = np.asarray(intensity_direct, dtype=np.float64)
        valid = np.abs(i0) > 1e-30
        safe_i0 = np.where(valid, i0, 1.0)
        return np.where(valid, (arr - i0) / safe_i0, 0.0)
    if smooth_window > 0 and arr.ndim == 1 and arr.size >= 5:
        deg = min(3, max(1, arr.size // max(int(smooth_window), 4) + 1))
        x = np.linspace(-1.0, 1.0, arr.size)
        coef = np.polyfit(x, arr, deg=deg)
        i0 = np.polyval(coef, x)
        floor = max(1e-30, 1e-12 * float(np.max(np.abs(arr))))
        i0 = np.maximum(i0, floor)
        return (arr - i0) / i0
    mean_val = float(np.mean(arr))
    if abs(mean_val) <= 1e-30:
        return np.zeros_like(arr)
    return (arr - mean_val) / mean_val


def pendry_r_factor(
    x: np.ndarray,
    intensity_calc: np.ndarray,
    intensity_ref: np.ndarray,
    vi: float = 4.0,
) -> float:
    """Compute Pendry R-factor R_P = sum((Yc - Yr)^2) / sum(Yc^2 + Yr^2) (Pendry 1980).

    Uses logarithmic derivative L = (dI/dx) / I and Pendry Y-function:
      Y = L / (1 + (V_i * L)^2),
    where `vi` is the optical/broadening HWHM in units of `x` (e.g., 4.0 eV for
    energy scans, ~13.33 deg for polar angle scans).
    """
    x_arr = np.asarray(x, dtype=np.float64)
    a = np.asarray(intensity_calc, dtype=np.float64)
    b = np.asarray(intensity_ref, dtype=np.float64)
    if x_arr.ndim != 1 or a.shape != b.shape or x_arr.size < 3 or a.size != x_arr.size:
        raise ValueError("x, intensity_calc, intensity_ref must be 1D arrays of equal length >= 3")
    floor_a = max(1e-18, 1e-12 * float(np.max(np.abs(a))))
    floor_b = max(1e-18, 1e-12 * float(np.max(np.abs(b))))
    a_safe = np.maximum(a, floor_a)
    b_safe = np.maximum(b, floor_b)
    la = np.gradient(a_safe, x_arr) / a_safe
    lb = np.gradient(b_safe, x_arr) / b_safe
    vi2 = float(vi) * float(vi)
    ya = la / (1.0 + vi2 * la * la)
    yb = lb / (1.0 + vi2 * lb * lb)
    denom = float(np.sum(ya * ya + yb * yb))
    if denom <= 1e-30:
        return 0.0
    return float(np.sum((ya - yb) ** 2) / denom)


def pendry_r_factor_2d(
    theta_1d: np.ndarray,
    phi_1d: np.ndarray,
    intensity_calc_2d: np.ndarray,
    intensity_ref_2d: np.ndarray,
    vi: float = 13.33,
) -> float:
    """Compute Pendry R_P averaged across polar cuts of a 2D (n_theta, n_phi) map."""
    th = np.asarray(theta_1d, dtype=np.float64)
    ph = np.asarray(phi_1d, dtype=np.float64)
    a = np.asarray(intensity_calc_2d, dtype=np.float64)
    b = np.asarray(intensity_ref_2d, dtype=np.float64)
    if a.shape != (th.size, ph.size) or b.shape != a.shape:
        raise ValueError("2D intensity arrays must have shape (len(theta_1d), len(phi_1d))")
    vi2 = float(vi) * float(vi)
    num = 0.0
    den = 0.0
    for ip in range(ph.size):
        fa = np.maximum(a[:, ip], max(1e-18, 1e-12 * float(np.max(np.abs(a)))))
        fb = np.maximum(b[:, ip], max(1e-18, 1e-12 * float(np.max(np.abs(b)))))
        la = np.gradient(fa, th) / fa
        lb = np.gradient(fb, th) / fb
        ya = la / (1.0 + vi2 * la * la)
        yb = lb / (1.0 + vi2 * lb * lb)
        num += float(np.sum((ya - yb) ** 2))
        den += float(np.sum(ya * ya + yb * yb))
    return float(num / den) if den > 1e-30 else 0.0


# =============================================================================
# Uniform Pole-Free Pendry R_P & Secondary Chi Residual (v0.1.3 Contract)
# =============================================================================


def _pole_free_pendry_y(intensity: np.ndarray, d_intensity: np.ndarray, vi: float) -> np.ndarray:
    """Pole-free Pendry Y-function (Pendry 1980, bounded in [-1/(2*V_i), +1/(2*V_i)]):

        Y = (I * I') / (I^2 + V_i^2 * I'^2)

    Algebraically identical to L / (1 + (V_i * L)^2) with L = I'/I, with zero
    singularity at nodal I = 0 and no artificial clamping/flooring.
    """
    vi2 = float(vi) * float(vi)
    denom = intensity * intensity + vi2 * (d_intensity * d_intensity)
    safe = np.where(denom > 1e-300, denom, 1.0)
    return np.where(denom > 1e-300, (intensity * d_intensity) / safe, 0.0)


def _lorentz_smooth_segment(x: np.ndarray, y: np.ndarray, fwhm: float) -> np.ndarray:
    """Truncated, renormalized Lorentzian convolution (HWHM = 0.5 * fwhm) inside one segment."""
    if fwhm <= 0.0 or x.size < 2:
        return y
    gamma = 0.5 * float(fwhm)
    gamma2 = gamma * gamma
    n = x.size
    if n <= 2048:
        dx = x[:, None] - x[None, :]
        k = 1.0 / (dx * dx + gamma2)
        k_sum = np.sum(k, axis=1)
        return (k @ y) / np.where(k_sum > 1e-300, k_sum, 1.0)
    out = np.empty_like(y)
    chunk = 512
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        dx = x[i0:i1, None] - x[None, :]
        k = 1.0 / (dx * dx + gamma2)
        k_sum = np.sum(k, axis=1)
        out[i0:i1] = (k @ y) / np.where(k_sum > 1e-300, k_sum, 1.0)
    return out


def _split_contiguous_segment_indices(
    x_sorted: np.ndarray,
    a_sorted: np.ndarray,
    b_sorted: np.ndarray,
    *,
    split_regular_gaps: bool = True,
) -> List[Tuple[int, int]]:
    """Return half-open (start, end) slice indices of contiguous finite segments."""
    finite = np.isfinite(a_sorted) & np.isfinite(b_sorted)
    run_idx: List[Tuple[int, int]] = []
    n = x_sorted.size
    idx = 0
    while idx < n:
        while idx < n and not finite[idx]:
            idx += 1
        start = idx
        while idx < n and finite[idx]:
            idx += 1
        if idx > start:
            run_idx.append((start, idx))

    if not split_regular_gaps:
        return run_idx

    out: List[Tuple[int, int]] = []
    for s0, s1 in run_idx:
        if s1 - s0 < 4:
            out.append((s0, s1))
            continue
        xs = x_sorted[s0:s1]
        diffs = np.diff(xs)
        med = float(np.median(diffs))
        is_regular = med > 0.0 and float(np.mean(np.abs(diffs - med) <= 0.1 * med)) >= 0.6
        if not is_regular:
            out.append((s0, s1))
            continue
        cuts = np.where(diffs > 1.8 * med)[0]
        if cuts.size == 0:
            out.append((s0, s1))
            continue
        prev = 0
        for c in cuts:
            out.append((s0 + prev, s0 + int(c) + 1))
            prev = int(c) + 1
        out.append((s0 + prev, s1))
    return out


def _split_contiguous_segments(
    x_sorted: np.ndarray,
    a_sorted: np.ndarray,
    b_sorted: np.ndarray,
    *,
    split_regular_gaps: bool = True,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Split sorted 1D arrays into contiguous finite segments.

    Breaks segments at any non-finite entry in (y_calc, y_ref) and, for
    otherwise regular grids containing missing-point holes (e.g. h-BN (104, 110) eV),
    also breaks when a step exceeds 1.8x the median step (provided >= 60% of steps
    are within +-10% of the median so genuinely irregular grids are left intact).
    """
    return [
        (x_sorted[s0:s1], a_sorted[s0:s1], b_sorted[s0:s1])
        for s0, s1 in _split_contiguous_segment_indices(
            x_sorted, a_sorted, b_sorted, split_regular_gaps=split_regular_gaps
        )
    ]


def _pendry_rp_segments_y(
    x: np.ndarray,
    y_calc: np.ndarray,
    y_ref: np.ndarray,
    *,
    axis: str,
    input_kind: str,
    vi: float,
    grid: str,
    dx: Optional[float],
    dx_default: float,
    lorentz_fwhm: float,
    nan_policy: str,
    periodic_phi: bool,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], float]:
    """Validate, segment, optionally resample/smooth, and compute pole-free (Yc, Yr) pairs."""
    x_arr = np.asarray(x, dtype=np.float64)
    a_arr = np.asarray(y_calc, dtype=np.float64)
    b_arr = np.asarray(y_ref, dtype=np.float64)

    if x_arr.ndim != 1 or a_arr.ndim != 1 or b_arr.ndim != 1:
        raise ValueError("x, y_calc, and y_ref must be 1D arrays")
    if a_arr.shape != x_arr.shape or b_arr.shape != x_arr.shape:
        raise ValueError("x, y_calc, and y_ref must have identical shapes")
    if x_arr.size < 3:
        raise ValueError("At least 3 points are required for pendry_rp")

    joint_finite = np.isfinite(x_arr) & np.isfinite(a_arr) & np.isfinite(b_arr)
    if nan_policy == "raise" and not bool(np.all(joint_finite)):
        raise ValueError("Non-finite values detected with nan_policy='raise'")
    if int(np.sum(joint_finite)) < 3:
        raise ValueError("At least 3 joint finite points are required for pendry_rp")

    # Sort rows with finite x by x while retaining NaN y rows to break contiguous runs.
    x_fin_mask = np.isfinite(x_arr)
    x_kept = x_arr[x_fin_mask]
    a_kept = a_arr[x_fin_mask]
    b_kept = b_arr[x_fin_mask]
    order = np.argsort(x_kept, kind="mergesort")
    x_s = x_kept[order]
    a_s = a_kept[order]
    b_s = b_kept[order]

    if np.any(np.diff(x_s) <= 1e-12):
        raise ValueError("Duplicate x coordinates detected (tolerance 1e-12)")

    a_jf = a_s[np.isfinite(a_s) & np.isfinite(b_s)]
    b_jf = b_s[np.isfinite(a_s) & np.isfinite(b_s)]
    x_jf = x_s[np.isfinite(a_s) & np.isfinite(b_s)]
    delta_x = float(x_jf[-1] - x_jf[0])

    if input_kind == "intensity":
        if bool(np.any(a_jf < 0.0)) or bool(np.any(b_jf < 0.0)):
            raise ValueError(
                "Negative values are invalid for input_kind='intensity'; "
                "use input_kind='chi' for signed anisotropy or baseline-shift raw offsets."
            )
        # Scale invariance holds analytically in Y; mean normalization also avoids overflow/underflow.
        mean_a = float(np.mean(a_jf))
        mean_b = float(np.mean(b_jf))
        a_proc = a_s / mean_a if mean_a > 1e-300 else a_s
        b_proc = b_s / mean_b if mean_b > 1e-300 else b_s
    elif input_kind == "chi":
        a_proc = 1.0 + a_s
        b_proc = 1.0 + b_s
        a_chk = 1.0 + a_jf
        b_chk = 1.0 + b_jf
        if float(np.min(a_chk)) <= -0.05 or float(np.min(b_chk)) <= -0.05:
            raise ValueError("input_kind='chi' requires min(1 + chi) > -0.05")
        # Keep signed I in (-0.05, 0.0] without clamping or flooring.
    else:
        raise ValueError(f"Unknown input_kind={input_kind!r}; expected 'intensity' or 'chi'")

    if periodic_phi:
        if axis != "angle":
            raise ValueError("periodic_phi=True requires axis='angle'")
        if not bool(np.all(np.isfinite(a_proc) & np.isfinite(b_proc))):
            raise ValueError("periodic_phi=True requires a gap-free finite 360-degree grid")
        diffs = np.diff(x_s)
        step = float(diffs[0]) if dx is None and grid == "native" else float(dx_default if dx is None else dx)
        if step <= 0.0 or not math.isfinite(step):
            raise ValueError("dx must be a positive finite number")
        if float(np.max(np.abs(diffs - step))) > 1e-6 * step:
            raise ValueError(
                f"periodic_phi=True requires uniform spacing matching dx={step} "
                f"(max |diff(x) - dx|={float(np.max(np.abs(diffs - step))):.3e})"
            )
        span_closed = float(x_s[-1] - x_s[0] + step)
        if abs(span_closed - 360.0) > 1e-3:
            raise ValueError(
                f"periodic_phi=True requires full 360-degree closure "
                f"(got x[-1]-x[0]+dx={span_closed:.6f} deg)"
            )
        aa = _lorentz_smooth_segment(x_s, a_proc, lorentz_fwhm) if lorentz_fwhm > 0.0 else a_proc
        bb = _lorentz_smooth_segment(x_s, b_proc, lorentz_fwhm) if lorentz_fwhm > 0.0 else b_proc
        da = (np.roll(aa, -1) - np.roll(aa, 1)) / (2.0 * step)
        db = (np.roll(bb, -1) - np.roll(bb, 1)) / (2.0 * step)
        return [(_pole_free_pendry_y(aa, da, vi), _pole_free_pendry_y(bb, db, vi))], delta_x

    segments = _split_contiguous_segments(x_s, a_proc, b_proc, split_regular_gaps=True)
    dx_val = float(dx_default if dx is None else dx)
    y_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for xs, aa, bb in segments:
        if xs.size < 3:
            continue
        if grid == "uniform":
            span = float(xs[-1] - xs[0])
            n_u = int(math.floor(span / dx_val + 1e-9)) + 1
            if n_u < 3:
                continue
            xu = np.minimum(xs[0] + np.arange(n_u, dtype=np.float64) * dx_val, xs[-1])
            au = np.interp(xu, xs, aa)
            bu = np.interp(xu, xs, bb)
        elif grid == "native":
            xu, au, bu = xs, aa, bb
        else:
            raise ValueError(f"Unknown grid={grid!r}; expected 'native' or 'uniform'")

        if lorentz_fwhm > 0.0:
            au = _lorentz_smooth_segment(xu, au, lorentz_fwhm)
            bu = _lorentz_smooth_segment(xu, bu, lorentz_fwhm)

        da = np.gradient(au, xu, edge_order=2)
        db = np.gradient(bu, xu, edge_order=2)
        y_pairs.append((_pole_free_pendry_y(au, da, vi), _pole_free_pendry_y(bu, db, vi)))

    if not y_pairs:
        raise ValueError("No contiguous finite segment has at least 3 usable points")
    return y_pairs, delta_x


def pendry_rp(
    x: np.ndarray,
    y_calc: np.ndarray,
    y_ref: np.ndarray,
    *,
    axis: Literal["energy", "angle"] = "energy",
    input_kind: Literal["intensity", "chi"] = "intensity",
    vi: Optional[float] = None,
    grid: Literal["native", "uniform"] = "uniform",
    dx: Optional[float] = None,
    lorentz_fwhm: float = 0.0,
    nan_policy: Literal["mask", "raise"] = "mask",
    periodic_phi: bool = False,
    return_rr: bool = False,
) -> Union[float, Tuple[float, float]]:
    """Uniform pole-free Pendry R-factor (Pendry, J. Phys. C 13, 937, 1980).

    Uses Y = (I * I') / (I^2 + V_i^2 * I'^2) with strict contiguous finite
    segment handling, optional uniform resampling and per-segment Lorentzian
    pre-smoothing (HWHM = 0.5 * lorentz_fwhm), and Pendry RR = sqrt(8*V_i/dE)
    for energy scans only.
    """
    if axis not in ("energy", "angle"):
        raise ValueError(f"Unknown axis={axis!r}; expected 'energy' or 'angle'")
    if nan_policy not in ("mask", "raise"):
        raise ValueError(f"Unknown nan_policy={nan_policy!r}; expected 'mask' or 'raise'")
    if return_rr and axis != "energy":
        raise ValueError("return_rr=True is valid only when axis='energy'")

    vi_val = (4.0 if axis == "energy" else 10.0) if vi is None else float(vi)
    if not math.isfinite(vi_val) or vi_val <= 0.0:
        raise ValueError(f"vi must be positive and finite, got {vi_val!r}")
    dx_default = 0.5 if axis == "energy" else 1.0
    if dx is not None and (not math.isfinite(float(dx)) or float(dx) <= 0.0):
        raise ValueError(f"dx must be positive and finite, got {dx!r}")
    fwhm_val = float(lorentz_fwhm)
    if not math.isfinite(fwhm_val) or fwhm_val < 0.0:
        raise ValueError(f"lorentz_fwhm must be non-negative and finite, got {lorentz_fwhm!r}")

    y_pairs, delta_x = _pendry_rp_segments_y(
        x,
        y_calc,
        y_ref,
        axis=axis,
        input_kind=input_kind,
        vi=vi_val,
        grid=grid,
        dx=dx,
        dx_default=dx_default,
        lorentz_fwhm=fwhm_val,
        nan_policy=nan_policy,
        periodic_phi=periodic_phi,
    )
    yc_all = np.concatenate([p[0] for p in y_pairs])
    yr_all = np.concatenate([p[1] for p in y_pairs])
    denom = float(np.sum(yc_all * yc_all + yr_all * yr_all))
    if denom <= 1e-30:
        rp = 0.0 if bool(np.allclose(yc_all, yr_all)) else float("nan")
    else:
        rp = float(np.sum((yc_all - yr_all) ** 2) / denom)

    if return_rr:
        if delta_x <= 0.0:
            raise ValueError("Energy span must be strictly positive to compute RR")
        return rp, math.sqrt(8.0 * vi_val / delta_x)
    return rp


def pendry_rp_2d(
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    z_calc_2d: np.ndarray,
    z_ref_2d: np.ndarray,
    *,
    axis: Literal["energy", "angle"] = "angle",
    input_kind: Literal["intensity", "chi"] = "intensity",
    vi: Optional[float] = None,
    grid: Literal["native", "uniform"] = "uniform",
    dx: Optional[float] = None,
    lorentz_fwhm: float = 0.0,
    nan_policy: Literal["mask", "raise"] = "mask",
    cut_axis: int = 0,
    return_rr: bool = False,
) -> Union[float, Tuple[float, float]]:
    """Segmented pole-free Pendry R_P pooled across 1D cuts of a 2D map.

    With `cut_axis=0` (default), evaluates cuts along `x_axis` (shape
    `(len(x_axis), len(y_axis))`) with NaN-run masking inside every cut.
    """
    if axis not in ("energy", "angle"):
        raise ValueError(f"Unknown axis={axis!r}; expected 'energy' or 'angle'")
    if nan_policy not in ("mask", "raise"):
        raise ValueError(f"Unknown nan_policy={nan_policy!r}; expected 'mask' or 'raise'")
    if return_rr and axis != "energy":
        raise ValueError("return_rr=True is valid only when axis='energy'")

    xa = np.asarray(x_axis, dtype=np.float64)
    ya = np.asarray(y_axis, dtype=np.float64)
    zc = np.asarray(z_calc_2d, dtype=np.float64)
    zr = np.asarray(z_ref_2d, dtype=np.float64)
    if zc.ndim != 2 or zr.shape != zc.shape or zc.shape != (xa.size, ya.size):
        raise ValueError("2D arrays must have shape (len(x_axis), len(y_axis))")
    if cut_axis not in (0, 1):
        raise ValueError("cut_axis must be 0 or 1")

    vi_val = (4.0 if axis == "energy" else 10.0) if vi is None else float(vi)
    if not math.isfinite(vi_val) or vi_val <= 0.0:
        raise ValueError(f"vi must be positive and finite, got {vi_val!r}")
    dx_default = 0.5 if axis == "energy" else 1.0
    if dx is not None and (not math.isfinite(float(dx)) or float(dx) <= 0.0):
        raise ValueError(f"dx must be positive and finite, got {dx!r}")
    fwhm_val = float(lorentz_fwhm)
    if not math.isfinite(fwhm_val) or fwhm_val < 0.0:
        raise ValueError(f"lorentz_fwhm must be non-negative and finite, got {lorentz_fwhm!r}")

    coord = xa if cut_axis == 0 else ya
    n_cuts = ya.size if cut_axis == 0 else xa.size
    yc_parts: List[np.ndarray] = []
    yr_parts: List[np.ndarray] = []
    x_min_used = math.inf
    x_max_used = -math.inf

    for ic in range(n_cuts):
        c_arr = zc[:, ic] if cut_axis == 0 else zc[ic, :]
        r_arr = zr[:, ic] if cut_axis == 0 else zr[ic, :]
        mask = np.isfinite(coord) & np.isfinite(c_arr) & np.isfinite(r_arr)
        if nan_policy == "mask" and int(np.sum(mask)) < 3:
            continue
        try:
            y_pairs, _ = _pendry_rp_segments_y(
                coord,
                c_arr,
                r_arr,
                axis=axis,
                input_kind=input_kind,
                vi=vi_val,
                grid=grid,
                dx=dx,
                dx_default=dx_default,
                lorentz_fwhm=fwhm_val,
                nan_policy=nan_policy,
                periodic_phi=False,
            )
        except ValueError:
            if nan_policy == "raise":
                raise
            continue
        for yc, yr in y_pairs:
            yc_parts.append(yc)
            yr_parts.append(yr)
        x_fin = coord[mask]
        x_min_used = min(x_min_used, float(np.min(x_fin)))
        x_max_used = max(x_max_used, float(np.max(x_fin)))

    if not yc_parts:
        raise ValueError("No 2D cut has a contiguous finite segment with at least 3 usable points")

    yc_all = np.concatenate(yc_parts)
    yr_all = np.concatenate(yr_parts)
    denom = float(np.sum(yc_all * yc_all + yr_all * yr_all))
    if denom <= 1e-30:
        rp = 0.0 if bool(np.allclose(yc_all, yr_all)) else float("nan")
    else:
        rp = float(np.sum((yc_all - yr_all) ** 2) / denom)

    if return_rr:
        delta_x = x_max_used - x_min_used
        if delta_x <= 0.0:
            raise ValueError("Energy span must be strictly positive to compute RR")
        return rp, math.sqrt(8.0 * vi_val / delta_x)
    return rp


def _lorentz_smooth_adjoint(x: np.ndarray, g_out: np.ndarray, fwhm: float) -> np.ndarray:
    """Exact adjoint (K^T @ g_out) of _lorentz_smooth_segment(x, y, fwhm)."""
    if fwhm <= 0.0 or x.size < 2:
        return g_out
    gamma = 0.5 * float(fwhm)
    gamma2 = gamma * gamma
    n = x.size
    if n <= 2048:
        dx = x[:, None] - x[None, :]
        k = 1.0 / (dx * dx + gamma2)
        k_sum = np.sum(k, axis=1)
        w_out = g_out / np.where(k_sum > 1e-300, k_sum, 1.0)
        return k.T @ w_out
    w_out = np.empty_like(g_out)
    chunk = 512
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        dx = x[i0:i1, None] - x[None, :]
        k = 1.0 / (dx * dx + gamma2)
        k_sum = np.sum(k, axis=1)
        w_out[i0:i1] = g_out[i0:i1] / np.where(k_sum > 1e-300, k_sum, 1.0)
    g_y = np.zeros_like(g_out)
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        dx = x[i0:i1, None] - x[None, :]
        k = 1.0 / (dx * dx + gamma2)
        g_y += k.T @ w_out[i0:i1]
    return g_y


def _gradient_1d_edge2_adjoint(x: np.ndarray, g_out: np.ndarray) -> np.ndarray:
    """Exact adjoint (D^T @ g_out) of 1D np.gradient(f, x, edge_order=2)."""
    n = x.size
    g_f = np.zeros(n, dtype=np.float64)
    d = np.diff(x)
    dx1 = d[:-1]
    dx2 = d[1:]
    a = -dx2 / (dx1 * (dx1 + dx2))
    b = (dx2 - dx1) / (dx1 * dx2)
    c = dx1 / (dx2 * (dx1 + dx2))
    g_int = g_out[1:-1]
    g_f[:-2] += a * g_int
    g_f[1:-1] += b * g_int
    g_f[2:] += c * g_int

    dx1_0, dx2_0 = d[0], d[1]
    g0 = g_out[0]
    g_f[0] += -(2.0 * dx1_0 + dx2_0) / (dx1_0 * (dx1_0 + dx2_0)) * g0
    g_f[1] += (dx1_0 + dx2_0) / (dx1_0 * dx2_0) * g0
    g_f[2] += -dx1_0 / (dx2_0 * (dx1_0 + dx2_0)) * g0

    dx1_n, dx2_n = d[-2], d[-1]
    gn = g_out[-1]
    g_f[-3] += dx2_n / (dx1_n * (dx1_n + dx2_n)) * gn
    g_f[-2] += -(dx2_n + dx1_n) / (dx1_n * dx2_n) * gn
    g_f[-1] += (2.0 * dx2_n + dx1_n) / (dx2_n * (dx1_n + dx2_n)) * gn
    return g_f


def _interp_1d_linear_weights(xu: np.ndarray, xs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (idx, w) matching np.interp(xu, xs, aa) == (1 - w)*aa[idx] + w*aa[idx + 1]."""
    n_s = xs.size
    idx = np.searchsorted(xs, xu, side="right") - 1
    idx = np.clip(idx, 0, n_s - 2)
    w = (xu - xs[idx]) / (xs[idx + 1] - xs[idx])
    w = np.clip(w, 0.0, 1.0)
    return idx, w


def _pole_free_pendry_y_pullback(
    intensity: np.ndarray,
    d_intensity: np.ndarray,
    vi: float,
    g_y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact pullback of _pole_free_pendry_y wrt (intensity, d_intensity)."""
    vi2 = float(vi) * float(vi)
    i2 = intensity * intensity
    di2 = d_intensity * d_intensity
    denom = i2 + vi2 * di2
    mask = denom > 1e-300
    safe_den = np.where(mask, denom, 1.0)
    diff_sq = i2 - vi2 * di2
    inv_den2 = np.where(mask, g_y / (safe_den * safe_den), 0.0)
    g_i = -d_intensity * diff_sq * inv_den2
    g_di = intensity * diff_sq * inv_den2
    return g_i, g_di


def pendry_rp_with_grad(
    x: np.ndarray,
    intensity_calc: np.ndarray,
    intensity_ref: np.ndarray,
    *,
    vi: Optional[float] = 4.0,
    axis: Literal["energy", "angle"] = "energy",
    grid: Literal["native", "uniform"] = "native",
    dx: Optional[float] = None,
    lorentz_fwhm: float = 0.0,
    nan_policy: Literal["mask", "raise"] = "mask",
    periodic_phi: bool = False,
    input_kind: Literal["intensity", "chi"] = "intensity",
) -> Tuple[float, np.ndarray]:
    """Evaluate pole-free Pendry R_P and its exact discrete gradient dR_P/d(intensity_calc).

    Matches the exact discretization, mean-normalization, segmentation, uniform
    resampling, Lorentzian pre-smoothing, and 2nd-order ``np.gradient(..., edge_order=2)``
    stencil of :func:`pendry_rp`.
    """
    if axis not in ("energy", "angle"):
        raise ValueError(f"Unknown axis={axis!r}; expected 'energy' or 'angle'")
    if grid not in ("native", "uniform"):
        raise ValueError(f"Unknown grid={grid!r}; expected 'native' or 'uniform'")
    if nan_policy not in ("mask", "raise"):
        raise ValueError(f"Unknown nan_policy={nan_policy!r}; expected 'mask' or 'raise'")

    vi_val = (4.0 if axis == "energy" else 10.0) if vi is None else float(vi)
    if not math.isfinite(vi_val) or vi_val <= 0.0:
        raise ValueError(f"vi must be positive and finite, got {vi_val!r}")
    dx_default = 0.5 if axis == "energy" else 1.0
    if dx is not None and (not math.isfinite(float(dx)) or float(dx) <= 0.0):
        raise ValueError(f"dx must be positive and finite, got {dx!r}")
    fwhm_val = float(lorentz_fwhm)
    if not math.isfinite(fwhm_val) or fwhm_val < 0.0:
        raise ValueError(f"lorentz_fwhm must be non-negative and finite, got {lorentz_fwhm!r}")

    x_arr = np.asarray(x, dtype=np.float64)
    a_arr = np.asarray(intensity_calc, dtype=np.float64)
    b_arr = np.asarray(intensity_ref, dtype=np.float64)
    if x_arr.ndim != 1 or a_arr.ndim != 1 or b_arr.ndim != 1:
        raise ValueError("x, intensity_calc, and intensity_ref must be 1D arrays")
    if a_arr.shape != x_arr.shape or b_arr.shape != x_arr.shape:
        raise ValueError("x, intensity_calc, and intensity_ref must have identical shapes")
    if x_arr.size < 3:
        raise ValueError("At least 3 points are required for pendry_rp_with_grad")

    joint_finite = np.isfinite(x_arr) & np.isfinite(a_arr) & np.isfinite(b_arr)
    if nan_policy == "raise" and not bool(np.all(joint_finite)):
        raise ValueError("Non-finite values detected with nan_policy='raise'")
    if int(np.sum(joint_finite)) < 3:
        raise ValueError("At least 3 joint finite points are required for pendry_rp_with_grad")

    idx_fin = np.flatnonzero(np.isfinite(x_arr))
    x_kept = x_arr[idx_fin]
    order = np.argsort(x_kept, kind="mergesort")
    perm = idx_fin[order]
    x_s = x_arr[perm]
    a_s = a_arr[perm]
    b_s = b_arr[perm]

    if np.any(np.diff(x_s) <= 1e-12):
        raise ValueError("Duplicate x coordinates detected (tolerance 1e-12)")

    jf_s = np.isfinite(a_s) & np.isfinite(b_s)
    a_jf = a_s[jf_s]
    b_jf = b_s[jf_s]

    mean_a = 1.0
    if input_kind == "intensity":
        if bool(np.any(a_jf < 0.0)) or bool(np.any(b_jf < 0.0)):
            raise ValueError(
                "Negative values are invalid for input_kind='intensity'; "
                "use input_kind='chi' for signed anisotropy or baseline-shift raw offsets."
            )
        mean_a = float(np.mean(a_jf))
        mean_b = float(np.mean(b_jf))
        a_proc = a_s / mean_a if mean_a > 1e-300 else a_s
        b_proc = b_s / mean_b if mean_b > 1e-300 else b_s
    elif input_kind == "chi":
        a_proc = 1.0 + a_s
        b_proc = 1.0 + b_s
        if float(np.min(a_proc[jf_s])) <= -0.05 or float(np.min(b_proc[jf_s])) <= -0.05:
            raise ValueError("input_kind='chi' requires min(1 + chi) > -0.05")
    else:
        raise ValueError(f"Unknown input_kind={input_kind!r}; expected 'intensity' or 'chi'")

    if periodic_phi:
        if axis != "angle":
            raise ValueError("periodic_phi=True requires axis='angle'")
        if not bool(np.all(jf_s)):
            raise ValueError("periodic_phi=True requires a gap-free finite 360-degree grid")
        diffs = np.diff(x_s)
        step = float(diffs[0]) if dx is None and grid == "native" else float(dx_default if dx is None else dx)
        if step <= 0.0 or not math.isfinite(step):
            raise ValueError("dx must be a positive finite number")
        if float(np.max(np.abs(diffs - step))) > 1e-6 * step:
            raise ValueError(
                f"periodic_phi=True requires uniform spacing matching dx={step} "
                f"(max |diff(x) - dx|={float(np.max(np.abs(diffs - step))):.3e})"
            )
        span_closed = float(x_s[-1] - x_s[0] + step)
        if abs(span_closed - 360.0) > 1e-3:
            raise ValueError(
                f"periodic_phi=True requires full 360-degree closure "
                f"(got x[-1]-x[0]+dx={span_closed:.6f} deg)"
            )
        aa = _lorentz_smooth_segment(x_s, a_proc, fwhm_val) if fwhm_val > 0.0 else a_proc
        bb = _lorentz_smooth_segment(x_s, b_proc, fwhm_val) if fwhm_val > 0.0 else b_proc
        da = (np.roll(aa, -1) - np.roll(aa, 1)) / (2.0 * step)
        db = (np.roll(bb, -1) - np.roll(bb, 1)) / (2.0 * step)
        yc = _pole_free_pendry_y(aa, da, vi_val)
        yr = _pole_free_pendry_y(bb, db, vi_val)

        denom = float(np.sum(yc * yc + yr * yr))
        if denom <= 1e-30:
            rp = 0.0 if bool(np.allclose(yc, yr)) else float("nan")
            return rp, np.zeros_like(a_arr)
        rp = float(np.sum((yc - yr) ** 2) / denom)
        g_yc = (2.0 / denom) * ((yc - yr) - rp * yc)
        g_aa, g_da = _pole_free_pendry_y_pullback(aa, da, vi_val, g_yc)
        g_aa = g_aa + (np.roll(g_da, 1) - np.roll(g_da, -1)) / (2.0 * step)
        g_a_proc = _lorentz_smooth_adjoint(x_s, g_aa, fwhm_val) if fwhm_val > 0.0 else g_aa
    else:
        seg_indices = _split_contiguous_segment_indices(x_s, a_proc, b_proc, split_regular_gaps=True)
        dx_val = float(dx_default if dx is None else dx)
        seg_cache = []
        yc_parts: List[np.ndarray] = []
        yr_parts: List[np.ndarray] = []

        for s0, s1 in seg_indices:
            if s1 - s0 < 3:
                continue
            xs = x_s[s0:s1]
            aa = a_proc[s0:s1]
            bb = b_proc[s0:s1]
            if grid == "uniform":
                span = float(xs[-1] - xs[0])
                n_u = int(math.floor(span / dx_val + 1e-9)) + 1
                if n_u < 3:
                    continue
                xu = np.minimum(xs[0] + np.arange(n_u, dtype=np.float64) * dx_val, xs[-1])
                interp_idx, interp_w = _interp_1d_linear_weights(xu, xs)
                au_pre = (1.0 - interp_w) * aa[interp_idx] + interp_w * aa[interp_idx + 1]
                bu_pre = np.interp(xu, xs, bb)
            else:
                xu = xs
                interp_idx = None
                interp_w = None
                au_pre = aa
                bu_pre = bb

            au = _lorentz_smooth_segment(xu, au_pre, fwhm_val) if fwhm_val > 0.0 else au_pre
            bu = _lorentz_smooth_segment(xu, bu_pre, fwhm_val) if fwhm_val > 0.0 else bu_pre

            da = np.gradient(au, xu, edge_order=2)
            db = np.gradient(bu, xu, edge_order=2)
            yc = _pole_free_pendry_y(au, da, vi_val)
            yr = _pole_free_pendry_y(bu, db, vi_val)
            yc_parts.append(yc)
            yr_parts.append(yr)
            seg_cache.append((s0, s1, xu, au, da, yc.size, interp_idx, interp_w))

        if not yc_parts:
            raise ValueError("No contiguous finite segment has at least 3 usable points")

        yc_all = np.concatenate(yc_parts)
        yr_all = np.concatenate(yr_parts)
        denom = float(np.sum(yc_all * yc_all + yr_all * yr_all))
        if denom <= 1e-30:
            rp = 0.0 if bool(np.allclose(yc_all, yr_all)) else float("nan")
            return rp, np.zeros_like(a_arr)

        rp = float(np.sum((yc_all - yr_all) ** 2) / denom)
        g_yc_all = (2.0 / denom) * ((yc_all - yr_all) - rp * yc_all)

        g_a_proc = np.zeros_like(a_proc)
        offset = 0
        for s0, s1, xu, au, da, seg_len, interp_idx, interp_w in seg_cache:
            g_yc_seg = g_yc_all[offset : offset + seg_len]
            offset += seg_len
            g_au, g_da = _pole_free_pendry_y_pullback(au, da, vi_val, g_yc_seg)
            g_au = g_au + _gradient_1d_edge2_adjoint(xu, g_da)
            g_au_pre = _lorentz_smooth_adjoint(xu, g_au, fwhm_val) if fwhm_val > 0.0 else g_au
            if interp_idx is not None:
                g_seg = np.zeros(s1 - s0, dtype=np.float64)
                np.add.at(g_seg, interp_idx, (1.0 - interp_w) * g_au_pre)
                np.add.at(g_seg, interp_idx + 1, interp_w * g_au_pre)
                g_a_proc[s0:s1] += g_seg
            else:
                g_a_proc[s0:s1] += g_au_pre

    if input_kind == "intensity" and mean_a > 1e-300:
        g_a_s = g_a_proc / mean_a
        n_jf = int(np.sum(jf_s))
        g_mean_term = -float(np.sum(g_a_proc[jf_s] * a_proc[jf_s])) / (mean_a * float(n_jf))
        g_a_s[jf_s] += g_mean_term
    else:
        g_a_s = g_a_proc

    g_calc = np.zeros_like(a_arr)
    g_calc[perm] = g_a_s
    return rp, g_calc


def poisson_nll_with_grad(
    intensity_calc: np.ndarray,
    counts_obs: np.ndarray,
    *,
    exposure: float = 1.0,
    eps: float = 1e-12,
    mean: bool = False,
) -> Tuple[float, np.ndarray]:
    """Evaluate Poisson negative log-likelihood and its exact gradient wrt ``intensity_calc``.

    Computes:
      ``NLL = sum_d (mu_d - y_d * ln(mu_d))`` (or mean if ``mean=True``),
    with ``mu_d = max(exposure * I_d, eps)``, omitting the ``I_d``-independent
    ``ln(y_d!)`` constant.
    """
    if isinstance(exposure, bool) or not isinstance(exposure, (int, float, np.integer, np.floating)):
        raise ValueError(f"exposure must be a positive finite real number, got {exposure!r}")
    exp_val = float(exposure)
    if not math.isfinite(exp_val) or exp_val <= 0.0:
        raise ValueError(f"exposure must be positive and finite, got {exposure!r}")

    if isinstance(eps, bool) or not isinstance(eps, (int, float, np.integer, np.floating)):
        raise ValueError(f"eps must be a positive finite real number, got {eps!r}")
    eps_val = float(eps)
    if not math.isfinite(eps_val) or eps_val <= 0.0:
        raise ValueError(f"eps must be positive and finite, got {eps!r}")

    ic = np.asarray(intensity_calc, dtype=np.float64)
    y = np.asarray(counts_obs, dtype=np.float64)
    if ic.shape != y.shape:
        raise ValueError("intensity_calc and counts_obs must have identical shapes")
    if not bool(np.all(np.isfinite(ic))):
        raise ValueError("intensity_calc must contain only finite values")
    if not bool(np.all(np.isfinite(y))) or bool(np.any(y < 0.0)):
        raise ValueError("counts_obs must be finite and non-negative")

    if ic.size == 0:
        if mean:
            raise ValueError("Cannot compute mean Poisson NLL for empty arrays")
        return 0.0, np.zeros_like(ic)

    raw_mu = exp_val * ic
    mu = np.maximum(raw_mu, eps_val)
    nll_terms = mu - y * np.log(mu)
    if mean:
        nll = float(np.mean(nll_terms))
        grad = np.where(raw_mu > eps_val, (exp_val / float(ic.size)) * (1.0 - y / mu), 0.0)
    else:
        nll = float(np.sum(nll_terms))
        grad = np.where(raw_mu > eps_val, exp_val * (1.0 - y / mu), 0.0)
    return nll, grad


def r_chi(
    chi_calc: np.ndarray,
    chi_ref: np.ndarray,
    *,
    nan_policy: Literal["mask", "raise"] = "mask",
) -> float:
    """Normalized chi residual metric (secondary to Pendry R_P):

    R_chi = sqrt(sum((chi_calc - chi_ref)^2) / sum(chi_ref^2)).
    """
    if nan_policy not in ("mask", "raise"):
        raise ValueError(f"Unknown nan_policy={nan_policy!r}; expected 'mask' or 'raise'")
    a = np.asarray(chi_calc, dtype=np.float64)
    b = np.asarray(chi_ref, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("chi_calc and chi_ref must have identical shapes")
    mask = np.isfinite(a) & np.isfinite(b)
    if nan_policy == "raise" and not bool(np.all(mask)):
        raise ValueError("Non-finite values detected with nan_policy='raise'")
    if not bool(np.any(mask)):
        return float("nan")
    am = a[mask]
    bm = b[mask]
    denom = float(np.sum(bm * bm))
    if denom <= 1e-30:
        return 0.0 if bool(np.allclose(am, bm)) else float("nan")
    return float(math.sqrt(float(np.sum((am - bm) ** 2)) / denom))


def r1_factor(intensity_calc: np.ndarray, intensity_ref: np.ndarray) -> float:
    """Compute Van Hove R1 factor: sum|I_c/c - I_r| / sum|I_r|."""
    a = np.asarray(intensity_calc, dtype=np.float64).ravel()
    b = np.asarray(intensity_ref, dtype=np.float64).ravel()
    scale = float(np.sum(np.abs(b)))
    if scale <= 1e-30:
        return 0.0
    c = float(np.sum(np.abs(a)) / scale)
    if c <= 1e-30:
        return 1.0
    return float(np.sum(np.abs(a / c - b)) / scale)


def r2_factor(intensity_calc: np.ndarray, intensity_ref: np.ndarray) -> float:
    """Compute least-squares R2 factor: min_c sum((c*I_c - I_r)^2) / sum(I_r^2)."""
    a = np.asarray(intensity_calc, dtype=np.float64).ravel()
    b = np.asarray(intensity_ref, dtype=np.float64).ravel()
    norm_b2 = float(np.sum(b * b))
    if norm_b2 <= 1e-30:
        return 0.0
    norm_a2 = float(np.sum(a * a))
    if norm_a2 <= 1e-30:
        return 1.0
    c = float(np.dot(a, b) / norm_a2)
    return float(np.sum((c * a - b) ** 2) / norm_b2)


def nrmse(intensity_calc: np.ndarray, intensity_ref: np.ndarray) -> float:
    """Compute L2-normalized RMSE: || I_c/||I_c||_2 - I_r/||I_r||_2 ||_2."""
    a = normalize_intensity(np.asarray(intensity_calc, dtype=np.float64).ravel(), "l2")
    b = normalize_intensity(np.asarray(intensity_ref, dtype=np.float64).ravel(), "l2")
    return float(np.linalg.norm(a - b))


nrmse_metric = nrmse


def pearson_r(intensity_calc: np.ndarray, intensity_ref: np.ndarray) -> float:
    """Compute Pearson linear correlation coefficient between two intensity patterns."""
    a = np.asarray(intensity_calc, dtype=np.float64).ravel()
    b = np.asarray(intensity_ref, dtype=np.float64).ravel()
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa <= 1e-30 or sb <= 1e-30:
        return 1.0 if np.allclose(a, b) else 0.0
    return float(np.corrcoef(a, b)[0, 1])


def compare_patterns(
    intensity_calc: np.ndarray,
    intensity_ref: np.ndarray,
    x: Optional[np.ndarray] = None,
    vi: float = 4.0,
) -> Dict[str, float]:
    """Compute full accuracy metric suite (nrmse, r1, r2, pearson_r, r_pendry, max_rel_diff)."""
    a = np.asarray(intensity_calc, dtype=np.float64).ravel()
    b = np.asarray(intensity_ref, dtype=np.float64).ravel()
    out: Dict[str, float] = {
        "nrmse": nrmse(a, b),
        "r1": r1_factor(a, b),
        "r2": r2_factor(a, b),
        "pearson_r": pearson_r(a, b),
        "max_rel_diff": float(np.max(np.abs(normalize_intensity(a, "mean") - normalize_intensity(b, "mean"))))
        if a.size > 0
        else 0.0,
    }
    if x is not None:
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim == 1 and x_arr.size == a.size and x_arr.size >= 3:
            out["r_pendry"] = pendry_r_factor(x_arr, a, b, vi=vi)
        else:
            out["r_pendry"] = float("nan")
    else:
        out["r_pendry"] = float("nan")
    return out


# =============================================================================
# Independent Pure-Python Special Functions & Analytic PED References
# =============================================================================


def _sph_hankel1_array(l_max: int, z: complex) -> np.ndarray:
    """Compute outgoing spherical Hankel functions h_l^(1)(z) for l = 0..l_max."""
    out = np.zeros(l_max + 1, dtype=np.complex128)
    if abs(z) < 1e-12:
        out[0] = 1.0 + 0.0j
        return out
    inv_z = 1.0 / z
    h0 = -1.0j * cmath.exp(1.0j * z) * inv_z
    out[0] = h0
    if l_max >= 1:
        out[1] = h0 * (inv_z - 1.0j)
    for l in range(1, l_max):
        out[l + 1] = ((2 * l + 1) * inv_z) * out[l] - out[l - 1]
    return out


def _ferrers_plm(l_max: int, x: float) -> np.ndarray:
    """Compute unphased Ferrers associated Legendre polynomials P_l^m(x) >= 0 on x in [0,1]."""
    x_clamped = max(-1.0, min(1.0, float(x)))
    s = math.sqrt(max(0.0, 1.0 - x_clamped * x_clamped))
    p = np.zeros((l_max + 1, l_max + 1), dtype=np.float64)
    p[0, 0] = 1.0
    for m in range(1, l_max + 1):
        p[m, m] = (2 * m - 1) * s * p[m - 1, m - 1]
    for m in range(l_max):
        p[m + 1, m] = (2 * m + 1) * x_clamped * p[m, m]
    for m in range(l_max + 1):
        for l in range(m + 2, l_max + 1):
            p[l, m] = ((2 * l - 1) * x_clamped * p[l - 1, m] - (l + m - 1) * p[l - 2, m]) / (l - m)
    return p


def sph_harm_condon_shortley(l_max: int, theta_rad: float, phi_rad: float) -> np.ndarray:
    """Compute Condon-Shortley spherical harmonics Y_L(theta, phi) with L = l*(l+1) + m."""
    ct = math.cos(theta_rad)
    plm = _ferrers_plm(l_max, ct)
    out = np.zeros((l_max + 1) ** 2, dtype=np.complex128)
    inv_4pi = 1.0 / (4.0 * math.pi)
    for l in range(l_max + 1):
        for m in range(l + 1):
            log_ratio = math.lgamma(l - m + 1) - math.lgamma(l + m + 1)
            norm = math.sqrt((2 * l + 1) * inv_4pi * math.exp(log_ratio))
            phase = -1.0 if (m & 1) else 1.0
            val = phase * norm * plm[l, m] * cmath.exp(1.0j * m * phi_rad)
            out[l * (l + 1) + m] = val
            if m > 0:
                out[l * (l + 1) - m] = phase * val.conjugate()
    return out


def _wigner_3j_exact(j1: int, j2: int, j3: int, m1: int, m2: int, m3: int) -> float:
    """Exact Racah formula for integer Wigner 3j symbol (j1 j2 j3; m1 m2 m3)."""
    if m1 + m2 + m3 != 0:
        return 0.0
    if abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return 0.0
    if j3 < abs(j1 - j2) or j3 > j1 + j2:
        return 0.0
    if m1 == 0 and m2 == 0 and m3 == 0 and ((j1 + j2 + j3) & 1):
        return 0.0

    def lf(n: int) -> float:
        return math.lgamma(n + 1)

    log_delta = 0.5 * (lf(j1 + j2 - j3) + lf(j1 - j2 + j3) + lf(-j1 + j2 + j3) - lf(j1 + j2 + j3 + 1))
    log_pref = log_delta + 0.5 * (
        lf(j1 + m1) + lf(j1 - m1) + lf(j2 + m2) + lf(j2 - m2) + lf(j3 + m3) + lf(j3 - m3)
    )
    t_min = max(0, j2 - j3 - m1, j1 - j3 + m2)
    t_max = min(j1 + j2 - j3, j1 - m1, j2 + m2)
    total = 0.0
    for t in range(t_min, t_max + 1):
        log_den = (
            lf(t)
            + lf(j3 - j2 + t + m1)
            + lf(j3 - j1 + t - m2)
            + lf(j1 + j2 - j3 - t)
            + lf(j1 - t - m1)
            + lf(j2 - t + m2)
        )
        sign = -1.0 if (t & 1) else 1.0
        total += sign * math.exp(log_pref - log_den)
    overall = -1.0 if ((j1 - j2 - m3) & 1) else 1.0
    return overall * total


def gaunt_coeff(l1: int, m1: int, l2: int, m2: int, l3: int, m3: int) -> float:
    """Exact real Gaunt integral C(L1, L2, L3) = integral Y_{L1}^* Y_{L2} Y_{L3} dOmega."""
    if m1 != m2 + m3 or ((l1 + l2 + l3) & 1):
        return 0.0
    if l3 < abs(l1 - l2) or l3 > l1 + l2:
        return 0.0
    w0 = _wigner_3j_exact(l1, l2, l3, 0, 0, 0)
    if w0 == 0.0:
        return 0.0
    wm = _wigner_3j_exact(l1, l2, l3, -m1, m2, m3)
    pref = math.sqrt((2 * l1 + 1) * (2 * l2 + 1) * (2 * l3 + 1) / (4.0 * math.pi))
    sign = -1.0 if (m1 & 1) else 1.0
    return sign * pref * w0 * wm


def _build_gaunt_g0(l_max: int, k_tilde: complex, r_vec: np.ndarray) -> np.ndarray:
    """Build exact KKR free propagator G0(R_ab) [(l_max+1)^2, (l_max+1)^2] via Gaunt sum.

    Follows Korringa (1947) / Kohn & Rostoker (1954):
      On R_{10} = R * z_hat: (G0)_{l0, 00} = (-1)^l * sqrt(2l + 1) * h_l^{(1)}(k_tilde R).
    """
    r = float(np.linalg.norm(r_vec))
    n_ch = (l_max + 1) ** 2
    if r < 1e-12:
        return np.zeros((n_ch, n_ch), dtype=np.complex128)
    theta = math.acos(max(-1.0, min(1.0, float(r_vec[2]) / r)))
    phi = math.atan2(float(r_vec[1]), float(r_vec[0]))
    h_arr = _sph_hankel1_array(2 * l_max, k_tilde * r)
    y_arr = sph_harm_condon_shortley(2 * l_max, theta, phi)
    g0 = np.zeros((n_ch, n_ch), dtype=np.complex128)
    for l in range(l_max + 1):
        for m in range(-l, l + 1):
            L = l * (l + 1) + m
            for lp in range(l_max + 1):
                for mp in range(-lp, lp + 1):
                    Lp = lp * (lp + 1) + mp
                    mpp = m - mp
                    val = 0.0j
                    lpp_min = max(abs(l - lp), abs(mpp))
                    for lpp in range(lpp_min, l + lp + 1):
                        if (l + lp + lpp) & 1:
                            continue
                        c_gaunt = gaunt_coeff(l, m, lp, mp, lpp, mpp)
                        if c_gaunt == 0.0:
                            continue
                        Lpp = lpp * (lpp + 1) + mpp
                        pow_i = (1j) ** ((l - lp + lpp) % 4)
                        val += pow_i * h_arr[lpp] * y_arr[Lpp].conjugate() * c_gaunt
                    g0[L, Lp] = 4.0 * math.pi * val
    return g0


def _angular_dipole_matrix(l_core: int, pol_vec: Sequence[complex]) -> np.ndarray:
    """Angular dipole transition matrix A_dip[(m_i + l_c), nu] matching korringa/post.hpp."""
    q_rhs = 3 if l_core == 0 else (4 * l_core + 2)
    eps = np.asarray(pol_vec, dtype=np.complex128)
    inv_rt2 = 1.0 / math.sqrt(2.0)
    e_sph = [
        complex(eps[0].real - eps[1].imag, eps[0].imag + eps[1].real) * inv_rt2,
        complex(eps[2]),
        complex(-eps[0].real - eps[1].imag, -eps[0].imag + eps[1].real) * inv_rt2,
    ]
    pref = math.sqrt(4.0 * math.pi / 3.0)
    a_dip = np.zeros((2 * l_core + 1, q_rhs), dtype=np.complex128)
    for im, m_i in enumerate(range(-l_core, l_core + 1)):
        for nu in range(q_rhs):
            if l_core == 0:
                lf, mf = 1, nu - 1
            elif nu < 2 * l_core - 1:
                lf, mf = l_core - 1, -(l_core - 1) + nu
            else:
                lf, mf = l_core + 1, -(l_core + 1) + (nu - (2 * l_core - 1))
            s_val = 0.0j
            for idx_p, p in enumerate((-1, 0, 1)):
                g = gaunt_coeff(lf, mf, l_core, m_i, 1, p)
                if g != 0.0:
                    s_val += e_sph[idx_p] * (pref * g)
            a_dip[im, nu] = s_val
    return a_dip


def analytic_dimer_ped(
    bond_vec_A: Sequence[float],
    theta_ext_deg: np.ndarray,
    phi_ext_deg: np.ndarray,
    energy_ext_eV: float,
    delta_l_scatterer: Sequence[complex],
    delta_l_emitter: Optional[Sequence[complex]] = None,
    l_core: int = 0,
    rad_minus: complex = 0.0j,
    rad_plus: complex = 1.0 + 0.0j,
    pol_vec: Sequence[complex] = (0.0, 0.0, 1.0),
    V0_eV: float = 10.0,
    V_MT0_eV: float = 0.0,
    imfp_A: float = 8.0,
    z_surf_A: float = 0.0,
    emitter_pos_A: Sequence[float] = (0.0, 0.0, 0.0),
    mode: str = "ss",
) -> Dict[str, np.ndarray]:
    """Exact 2-atom analytical PED reference (Single Scattering 'ss' or Multiple Scattering 'ms')."""
    r_em = np.asarray(emitter_pos_A, dtype=np.float64)
    r_bond = np.asarray(bond_vec_A, dtype=np.float64)
    r_sc = r_em + r_bond

    dl_sc = np.asarray(delta_l_scatterer, dtype=np.complex128)
    l_max = len(dl_sc) - 1
    dl_em = dl_sc if delta_l_emitter is None else np.asarray(delta_l_emitter, dtype=np.complex128)
    if len(dl_em) != len(dl_sc):
        raise ValueError("delta_l_emitter and delta_l_scatterer must have the same length")

    n_ch = (l_max + 1) ** 2
    t_sc = np.array([0.5 * (cmath.exp(2.0j * complex(d)) - 1.0) for d in dl_sc], dtype=np.complex128)
    t_em = np.array([0.5 * (cmath.exp(2.0j * complex(d)) - 1.0) for d in dl_em], dtype=np.complex128)
    t_sc_ch = np.array([t_sc[int(math.isqrt(L))] for L in range(n_ch)], dtype=np.complex128)
    t_em_ch = np.array([t_em[int(math.isqrt(L))] for L in range(n_ch)], dtype=np.complex128)

    e_int = float(energy_ext_eV) + float(V0_eV)
    e_eff = max(e_int - float(V_MT0_eV), 0.1)
    k_r = math.sqrt(e_eff / HBAR2_2ME)
    k_i = (1.0 / (2.0 * float(imfp_A))) if (0.0 < imfp_A < 1e29) else 0.0
    k_tilde = complex(k_r, k_i)

    q_rhs = 3 if l_core == 0 else (4 * l_core + 2)
    c0 = np.zeros((n_ch, q_rhs), dtype=np.complex128)
    for nu in range(q_rhs):
        if l_core == 0:
            lf, mf = 1, nu - 1
            m_rad = complex(rad_plus)
        else:
            n_minus = 2 * l_core - 1
            if nu < n_minus:
                lf, mf, m_rad = l_core - 1, -(l_core - 1) + nu, complex(rad_minus)
            else:
                lf, mf, m_rad = l_core + 1, -(l_core + 1) + (nu - n_minus), complex(rad_plus)
        if lf <= l_max:
            c0[lf * (lf + 1) + mf, nu] = m_rad

    g10 = _build_gaunt_g0(l_max, k_tilde, r_bond)
    if mode.lower() == "ss":
        c_em = c0
        c_sc = t_sc_ch[:, None] * (g10 @ c0)
    elif mode.lower() == "ms":
        g01 = _build_gaunt_g0(l_max, k_tilde, -r_bond)
        k_round = (t_em_ch[:, None] * g01) @ (t_sc_ch[:, None] * g10)
        c_em = np.linalg.solve(np.eye(n_ch, dtype=np.complex128) - k_round, c0)
        c_sc = t_sc_ch[:, None] * (g10 @ c_em)
    else:
        raise ValueError(f"Unknown dimer mode {mode!r}; expected 'ss' or 'ms'")

    a_dip = _angular_dipole_matrix(l_core, pol_vec)
    th_arr = np.atleast_1d(np.asarray(theta_ext_deg, dtype=np.float64)).ravel()
    ph_arr = np.atleast_1d(np.asarray(phi_ext_deg, dtype=np.float64)).ravel()
    n_ang = th_arr.size
    intens = np.zeros(n_ang, dtype=np.float64)
    intens_dir = np.zeros(n_ang, dtype=np.float64)

    minus_i_pow = np.array(
        [(-1.0j) ** ((int(math.isqrt(L)) + 1) % 4) for L in range(n_ch)], dtype=np.complex128
    )
    ratio = math.sqrt(energy_ext_eV / e_int) if (energy_ext_eV > 0.0 and e_int > 0.0) else 0.0

    for ia in range(n_ang):
        th_rad = math.radians(float(th_arr[ia]))
        ph_rad = math.radians(float(ph_arr[ia]))
        if energy_ext_eV <= 0.0 or e_int <= 0.0 or math.cos(th_rad) <= 0.0:
            continue
        s_int = ratio * math.sin(th_rad)
        if abs(s_int) >= 1.0 - 1e-12:
            continue
        c_int = math.sqrt(1.0 - s_int * s_int)
        th_int = math.asin(max(-1.0, min(1.0, s_int)))
        k_hat = np.array([s_int * math.cos(ph_rad), s_int * math.sin(ph_rad), c_int], dtype=np.float64)
        y_k = sph_harm_condon_shortley(l_max, th_int, ph_rad)
        weights = minus_i_pow * y_k

        att_em = (
            math.exp(-max(0.0, float(z_surf_A) - float(r_em[2])) / (2.0 * imfp_A * c_int))
            if imfp_A < 1e29
            else 1.0
        )
        att_sc = (
            math.exp(-max(0.0, float(z_surf_A) - float(r_sc[2])) / (2.0 * imfp_A * c_int))
            if imfp_A < 1e29
            else 1.0
        )
        phase_em = cmath.exp(-1.0j * k_r * float(np.dot(k_hat, r_em))) * att_em
        phase_sc = cmath.exp(-1.0j * k_r * float(np.dot(k_hat, r_sc))) * att_sc

        psi_dir = phase_em * (weights @ c0)
        psi_tot = phase_em * (weights @ c_em) + phase_sc * (weights @ c_sc)
        intens_dir[ia] = float(np.sum(np.abs(a_dip @ psi_dir) ** 2))
        intens[ia] = float(np.sum(np.abs(a_dip @ psi_tot) ** 2))

    return {
        "intensity": intens,
        "intensity_direct": intens_dir,
        "chi": compute_chi(intens, intens_dir),
    }


def analytic_cohen_fano_dimer(
    bond_vec_A: Sequence[float],
    theta_ext_deg: np.ndarray,
    phi_ext_deg: np.ndarray,
    energy_ext_eV: float,
    coeff_0: complex = 1.0 / math.sqrt(2.0),
    coeff_1: complex = 1.0 / math.sqrt(2.0),
    pol_vec: Sequence[complex] = (0.0, 0.0, 1.0),
    V0_eV: float = 0.0,
    V_MT0_eV: float = 0.0,
    imfp_A: float = 1e30,
    z_surf_A: float = 0.0,
) -> np.ndarray:
    """Exact Cohen-Fano (Phys. Rev. 150, 30, 1966) two-center coherent s-orbital direct formula.

    Evaluates I_CF(k) = |c0 * exp(-i k.R0) + c1 * exp(-i k.R1)|^2 * |sqrt(3/(4*pi)) (eps.k_hat)|^2
    for two 1s centers separated by `bond_vec_A`, capturing bonding (1 + cos(k.d)) vs
    antibonding (1 - cos(k.d)) interference fringes.
    """
    r_bond = np.asarray(bond_vec_A, dtype=np.float64)
    e_int = float(energy_ext_eV) + float(V0_eV)
    k_r = math.sqrt(max(e_int - float(V_MT0_eV), 0.1) / HBAR2_2ME)
    ratio = math.sqrt(energy_ext_eV / e_int) if (energy_ext_eV > 0.0 and e_int > 0.0) else 0.0
    eps = np.asarray(pol_vec, dtype=np.complex128)
    th_arr = np.atleast_1d(np.asarray(theta_ext_deg, dtype=np.float64)).ravel()
    ph_arr = np.atleast_1d(np.asarray(phi_ext_deg, dtype=np.float64)).ravel()
    out = np.zeros(th_arr.size, dtype=np.float64)
    norm_fac = 1.0 / (4.0 * math.pi)
    for ia in range(th_arr.size):
        th_rad = math.radians(float(th_arr[ia]))
        ph_rad = math.radians(float(ph_arr[ia]))
        if energy_ext_eV <= 0.0 or e_int <= 0.0 or math.cos(th_rad) <= 0.0:
            continue
        s_int = ratio * math.sin(th_rad)
        if abs(s_int) >= 1.0 - 1e-12:
            continue
        c_int = math.sqrt(1.0 - s_int * s_int)
        k_hat = np.array([s_int * math.cos(ph_rad), s_int * math.sin(ph_rad), c_int], dtype=np.float64)
        att_0 = math.exp(-max(0.0, float(z_surf_A)) / (2.0 * imfp_A * c_int)) if imfp_A < 1e29 else 1.0
        att_1 = (
            math.exp(-max(0.0, float(z_surf_A) - float(r_bond[2])) / (2.0 * imfp_A * c_int))
            if imfp_A < 1e29
            else 1.0
        )
        interf = complex(coeff_0) * att_0 + complex(coeff_1) * att_1 * cmath.exp(
            -1.0j * k_r * float(np.dot(k_hat, r_bond))
        )
        dip = abs(np.dot(eps, k_hat)) ** 2
        out[ia] = norm_fac * (abs(interf) ** 2) * dip
    return out


__all__ = [
    "HBAR2_2ME",
    "BOHR_A",
    "RYDBERG_EV",
    "HARTREE_EV",
    "ALPHA_FS",
    "normalize_intensity",
    "compute_chi",
    "pendry_r_factor",
    "pendry_r_factor_2d",
    "pendry_rp",
    "pendry_rp_2d",
    "pendry_rp_with_grad",
    "poisson_nll_with_grad",
    "r_chi",
    "r1_factor",
    "r2_factor",
    "nrmse",
    "nrmse_metric",
    "pearson_r",
    "compare_patterns",
    "sph_harm_condon_shortley",
    "gaunt_coeff",
    "analytic_dimer_ped",
    "analytic_cohen_fano_dimer",
]
