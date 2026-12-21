"""Analytical scattering oracles and general non-relativistic radial ODE wrappers."""

from __future__ import annotations

import ctypes
import math
import numpy as np

from ._lib import get_lib

_C_DBL_P = ctypes.POINTER(ctypes.c_double)


def spherical_bessel_jy(x: float, lmax: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (j, y, dj/dx, dy/dx) arrays of length lmax + 1."""
    nl = int(lmax) + 1
    j = np.empty(nl, dtype=np.float64)
    y = np.empty(nl, dtype=np.float64)
    dj = np.empty(nl, dtype=np.float64)
    dy = np.empty(nl, dtype=np.float64)
    rc = get_lib().taris_spherical_bessel_jy(
        float(x),
        int(lmax),
        j.ctypes.data_as(_C_DBL_P),
        y.ctypes.data_as(_C_DBL_P),
        dj.ctypes.data_as(_C_DBL_P),
        dy.ctypes.data_as(_C_DBL_P),
    )
    if rc != 0:
        raise ValueError(f"taris_spherical_bessel_jy failed with code {rc} (x={x}, lmax={lmax})")
    return j, y, dj, dy


def square_well_phase_shifts(
    k_au: float, v_well_ry: float, radius_bohr: float, lmax: int
) -> np.ndarray:
    """Exact analytical phase shifts delta_l(k) for a spherical square well."""
    nl = int(lmax) + 1
    delta = np.empty(nl, dtype=np.float64)
    rc = get_lib().taris_square_well_phase_shifts(
        float(k_au),
        float(v_well_ry),
        float(radius_bohr),
        int(lmax),
        delta.ctypes.data_as(_C_DBL_P),
    )
    if rc != 0:
        raise ValueError(f"taris_square_well_phase_shifts failed with code {rc}")
    return delta


def coulomb_phase_shifts(eta: float, lmax: int) -> np.ndarray:
    """Analytical Coulomb phase shifts sigma_l = arg Gamma(l + 1 + i*eta)."""
    out = np.empty(int(lmax) + 1, dtype=np.float64)
    # Use log-gamma or recurrence: exp(i*sigma_0) from Lanczos/Euler product + exact recurrence:
    # sigma_{l+1} = sigma_l + atan2(eta, l + 1).
    # For sigma_0 = arg Gamma(1 + i*eta), sum asymptotic Stirling tail at n_shift = 32:
    eta_f = float(eta)
    z_re = 1.0 + 32.0
    # Shift down from Gamma(1 + 32 + i*eta)
    arg_shifted = 0.0
    # Stirling series for Im(ln Gamma(z)) at large Re(z)=33:
    r = math.hypot(z_re, eta_f)
    theta = math.atan2(eta_f, z_re)
    inv_z2 = 1.0 / (z_re * z_re + eta_f * eta_f)
    # z = r * exp(i*theta); (z - 0.5)*theta + eta*(ln r - 1) - (sin(theta)/r)/12 + ...
    arg_shifted = (
        (z_re - 0.5) * theta
        + eta_f * (math.log(r) - 1.0)
        - (math.sin(theta) / r) / 12.0
        + (math.sin(3.0 * theta) * (inv_z2 * math.sqrt(inv_z2))) / 360.0
        - (math.sin(5.0 * theta) * (inv_z2 * inv_z2 / r)) / 1260.0
    )
    # Subtract sum_{k=1}^{32} atan2(eta, k)
    sigma0 = arg_shifted - sum(math.atan2(eta_f, float(k)) for k in range(1, 33))
    out[0] = sigma0
    for l in range(int(lmax)):
        out[l + 1] = out[l] + math.atan2(eta_f, float(l + 1))
    return out


def phase_to_tmatrix(delta: np.ndarray | list[float]) -> np.ndarray:
    """Convert real or complex phase shifts delta (radians) to dimensionless t = exp(i*delta)*sin(delta)."""
    d_arr = np.asarray(delta)
    shape = d_arr.shape
    d_flat_re = np.ascontiguousarray(d_arr.real, dtype=np.float64).ravel()
    has_im = np.iscomplexobj(d_arr)
    d_flat_im = np.ascontiguousarray(d_arr.imag, dtype=np.float64).ravel() if has_im else None
    t_re = np.empty_like(d_flat_re)
    t_im = np.empty_like(d_flat_re)
    get_lib().taris_phase_to_tmatrix(
        d_flat_re.size,
        d_flat_re.ctypes.data_as(_C_DBL_P),
        d_flat_im.ctypes.data_as(_C_DBL_P) if d_flat_im is not None else ctypes.cast(None, _C_DBL_P),
        t_re.ctypes.data_as(_C_DBL_P),
        t_im.ctypes.data_as(_C_DBL_P),
    )
    return (t_re + 1j * t_im).reshape(shape)


def unitarity_residual(t_mat: np.ndarray) -> float:
    """Return max |Im(t) - |t|^2| across all entries."""
    arr = np.asarray(t_mat, dtype=np.complex128)
    tr = np.ascontiguousarray(arr.real).ravel()
    ti = np.ascontiguousarray(arr.imag).ravel()
    return float(
        get_lib().taris_unitarity_residual(
            tr.size, tr.ctypes.data_as(_C_DBL_P), ti.ctypes.data_as(_C_DBL_P)
        )
    )


def radial_phase_shifts_nr(
    k_au: float, r_bohr: np.ndarray, v_ry: np.ndarray, lmax: int
) -> np.ndarray:
    """Integrate radial Schrodinger equation in FP64 on grid r_bohr with potential v_ry."""
    r_arr = np.ascontiguousarray(r_bohr, dtype=np.float64)
    v_arr = np.ascontiguousarray(v_ry, dtype=np.float64)
    if r_arr.ndim != 1 or v_arr.shape != r_arr.shape:
        raise ValueError("r_bohr and v_ry must be 1D arrays of identical length")
    delta = np.empty(int(lmax) + 1, dtype=np.float64)
    rc = get_lib().taris_radial_phase_shifts_nr(
        float(k_au),
        r_arr.size,
        r_arr.ctypes.data_as(_C_DBL_P),
        v_arr.ctypes.data_as(_C_DBL_P),
        int(lmax),
        delta.ctypes.data_as(_C_DBL_P),
    )
    if rc != 0:
        raise ValueError(f"taris_radial_phase_shifts_nr failed with code {rc}")
    return delta


def unwrap_phases(delta: np.ndarray, period: float = math.pi, axis: int = 0) -> np.ndarray:
    """Unwrap phase shifts smoothly modulo pi (default) along energy or momentum axis."""
    arr = np.asarray(delta, dtype=np.float64)
    scale = (2.0 * math.pi) / period
    return np.unwrap(arr * scale, axis=axis) / scale


def solve_custom_continuum(
    r_bohr: np.ndarray,
    v_re_ry: np.ndarray,
    *,
    r_mt_bohr: float | None = None,
    v_im_mag_ry: np.ndarray | None = None,
    e_tot_ry: float = 1.0,
    v0_re_ry: float = 0.0,
    v0_im_mag_ry: float = 0.0,
    z_cusp: int = 0,
    relativity: str = "nr",
    lmax: int = 10,
    rad_l_target: int = -1,
    bound_p: np.ndarray | None = None,
    bound_q: np.ndarray | None = None,
) -> dict[str, object]:
    """Solve Taris production NR/SR/SO continuum ODE on a custom log-grid complex potential."""
    from .continuum import parse_relativity

    r_arr = np.ascontiguousarray(r_bohr, dtype=np.float64)
    vre_arr = np.ascontiguousarray(v_re_ry, dtype=np.float64)
    if r_arr.ndim != 1 or vre_arr.shape != r_arr.shape:
        raise ValueError("r_bohr and v_re_ry must have identical 1D shapes")
    vim_arr = (
        np.ascontiguousarray(v_im_mag_ry, dtype=np.float64)
        if v_im_mag_ry is not None
        else None
    )
    if vim_arr is not None and vim_arr.shape != r_arr.shape:
        raise ValueError("v_im_mag_ry must match r_bohr shape")

    bp_arr = np.ascontiguousarray(bound_p, dtype=np.float64) if bound_p is not None else None
    bq_arr = np.ascontiguousarray(bound_q, dtype=np.float64) if bound_q is not None else None
    if bp_arr is not None and bp_arr.shape != r_arr.shape:
        raise ValueError("bound_p must match r_bohr shape")
    if bq_arr is not None and bq_arr.shape != r_arr.shape:
        raise ValueError("bound_q must match r_bohr shape")

    rmt = float(r_arr[-1] if r_mt_bohr is None else r_mt_bohr)
    nl = int(lmax) + 1
    rel_enum = int(parse_relativity(relativity))

    k_re, k_im = ctypes.c_double(), ctypes.c_double()
    e1_re, e1_im = ctypes.c_double(), ctypes.c_double()
    t_re, t_im = np.empty(nl, dtype=np.float64), np.empty(nl, dtype=np.float64)
    tm_re, tm_im = np.empty(nl, dtype=np.float64), np.empty(nl, dtype=np.float64)
    d_re, d_im = np.empty(nl, dtype=np.float64), np.empty(nl, dtype=np.float64)
    dm_re, dm_im = np.empty(nl, dtype=np.float64), np.empty(nl, dtype=np.float64)

    null_p = ctypes.cast(None, _C_DBL_P)
    rc = get_lib().taris_solve_custom_continuum(
        r_arr.size,
        r_arr.ctypes.data_as(_C_DBL_P),
        rmt,
        int(z_cusp),
        vre_arr.ctypes.data_as(_C_DBL_P),
        vim_arr.ctypes.data_as(_C_DBL_P) if vim_arr is not None else null_p,
        float(e_tot_ry),
        float(v0_re_ry),
        float(v0_im_mag_ry),
        rel_enum,
        int(lmax),
        int(rad_l_target),
        bp_arr.ctypes.data_as(_C_DBL_P) if bp_arr is not None else null_p,
        bq_arr.ctypes.data_as(_C_DBL_P) if bq_arr is not None else null_p,
        ctypes.byref(k_re),
        ctypes.byref(k_im),
        t_re.ctypes.data_as(_C_DBL_P),
        t_im.ctypes.data_as(_C_DBL_P),
        tm_re.ctypes.data_as(_C_DBL_P),
        tm_im.ctypes.data_as(_C_DBL_P),
        d_re.ctypes.data_as(_C_DBL_P),
        d_im.ctypes.data_as(_C_DBL_P),
        dm_re.ctypes.data_as(_C_DBL_P),
        dm_im.ctypes.data_as(_C_DBL_P),
        ctypes.byref(e1_re),
        ctypes.byref(e1_im),
    )
    if rc != 0:
        raise RuntimeError(f"taris_solve_custom_continuum failed with code {rc}")
    return {
        "k_eff": complex(k_re.value, k_im.value),
        "t": t_re + 1j * t_im,
        "t_minus": tm_re + 1j * tm_im,
        "delta": d_re + 1j * d_im,
        "delta_minus": dm_re + 1j * dm_im,
        "e1": complex(e1_re.value, e1_im.value),
    }
