"""Thin JAX ``custom_vjp`` adapter for Korringa's C++/CUDA PED engine.

Importing this module never requires JAX to be installed; calling
:func:`predict_ped_jax` raises a clear ``ImportError`` if JAX is unavailable.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np

import korringa as _kp


def _require_jax() -> Any:
    try:
        import jax  # type: ignore[import-not-found]  # Lazy optional dependency
    except ImportError as exc:
        raise ImportError("Install jax to use korringa.ml.jax") from exc
    return jax


def _prepare_fixed_scattering(
    cluster_template: _kp.Cluster,
    energies_arr: np.ndarray,
    options: Dict[str, Any],
) -> tuple[Any, Any]:
    ext_phases = options.get("external_phases")
    tmat = options.get("tmat")
    pot_cfg = options.get("potential_config") or _kp.PotentialConfig(l_max=cluster_template.l_max)
    solv_cfg = options.get("solver_config")
    init_state = options.get("initial_state")
    dft_grid = options.get("dft_grid")
    thermal = True if solv_cfg is None else bool(solv_cfg.thermal_tmatrix)

    if ext_phases is None and tmat is None:
        pot_data = _kp.compute_potential(
            cluster_template,
            initial_state=init_state,
            potential_config=pot_cfg,
            dft_grid=dft_grid,
        )
        ext_phases = _kp.compute_phase_shifts(
            cluster_template,
            pot_data,
            energies_arr,
            initial_state=init_state,
            potential_config=pot_cfg,
        )
        tmat = _kp.compute_tmatrix(
            ext_phases,
            cluster_template,
            temperature_K=float(cluster_template.temperature_K),
            thermal_enabled=thermal,
            potential_config=pot_cfg,
        )
    elif tmat is None and ext_phases is not None:
        tmat = _kp.compute_tmatrix(
            ext_phases,
            cluster_template,
            temperature_K=float(cluster_template.temperature_K),
            thermal_enabled=thermal,
            potential_config=pot_cfg,
        )

    return ext_phases, tmat


def predict_ped_jax(
    positions_A: Any,
    cluster_template: _kp.Cluster,
    energies_eV: Sequence[float],
    theta_deg: Sequence[float],
    phi_deg: Sequence[float],
    **kwargs: Any,
) -> Any:
    """Compute differentiable PED intensity as a JAX array using ``@jax.custom_vjp``."""
    jax = _require_jax()
    jnp = jax.numpy

    e_arr = np.atleast_1d(np.ascontiguousarray(energies_eV, dtype=np.float64)).ravel()
    th_arr = np.ascontiguousarray(theta_deg, dtype=np.float64).ravel()
    ph_arr = np.ascontiguousarray(phi_deg, dtype=np.float64).ravel()
    out_shape = (th_arr.size,) if e_arr.size == 1 else (e_arr.size, th_arr.size)

    opts = dict(kwargs)
    ext_phases, tmat = _prepare_fixed_scattering(cluster_template, e_arr, opts)

    sim_kwargs: Dict[str, Any] = {}
    for key in (
        "initial_state",
        "potential_config",
        "propagator_config",
        "fmm_config",
        "solver_config",
        "post_config",
        "dft_grid",
        "domain_rotations",
        "domain_weights",
        "rotations_deg",
        "mirrors_deg",
    ):
        if key in opts and opts[key] is not None:
            sim_kwargs[key] = opts[key]
    if ext_phases is not None:
        sim_kwargs["external_phases"] = ext_phases

    adj_kwargs: Dict[str, Any] = {}
    for key in (
        "initial_state",
        "potential_config",
        "propagator_config",
        "solver_config",
        "post_config",
        "dft_grid",
        "domain_rotations",
        "domain_average_after",
    ):
        if key in opts and opts[key] is not None:
            adj_kwargs[key] = opts[key]
    if tmat is not None:
        adj_kwargs["tmat"] = tmat
    elif ext_phases is not None:
        adj_kwargs["external_phases"] = ext_phases

    def _host_fwd(pos: np.ndarray) -> np.ndarray:
        cl = cluster_template.copy()
        cl.positions = np.ascontiguousarray(pos, dtype=np.float64)
        res = _kp.simulate(cl, e_arr, th_arr, ph_arr, **sim_kwargs)
        return np.ascontiguousarray(res.intensity, dtype=np.float64)

    def _host_bwd(pos: np.ndarray, cotangent: np.ndarray) -> np.ndarray:
        cl = cluster_template.copy()
        cl.positions = np.ascontiguousarray(pos, dtype=np.float64)
        g_2d = np.asarray(cotangent, dtype=np.float64).reshape(e_arr.size, th_arr.size)
        grad_r = np.zeros_like(cl.positions, dtype=np.float64)
        for ie in range(e_arr.size):
            adj = _kp.compute_adjoint_gradients(
                cl,
                e_arr,
                th_arr,
                ph_arr,
                energy_idx=ie,
                custom_dL_dI=np.ascontiguousarray(g_2d[ie], dtype=np.float64),
                **adj_kwargs,
            )
            grad_r += np.asarray(adj["grad_R"], dtype=np.float64)
        return grad_r

    @jax.custom_vjp
    def _ped_fn(pos: Any) -> Any:
        out_spec = jax.ShapeDtypeStruct(out_shape, jnp.float64)
        return jax.pure_callback(_host_fwd, out_spec, pos)

    def _ped_fwd(pos: Any) -> tuple[Any, Any]:
        return _ped_fn(pos), pos

    def _ped_bwd(res: Any, g: Any) -> tuple[Any]:
        pos = res
        grad_spec = jax.ShapeDtypeStruct((cluster_template.n_atoms, 3), jnp.float64)
        grad_pos = jax.pure_callback(_host_bwd, grad_spec, pos, g)
        return (grad_pos,)

    _ped_fn.defvjp(_ped_fwd, _ped_bwd)
    return _ped_fn(jnp.asarray(positions_A, dtype=jnp.float64))


__all__ = [
    "predict_ped_jax",
]
