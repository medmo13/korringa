"""Thin PyTorch autograd adapter for Korringa's C++/CUDA PED engine.

All forward multiple-scattering and exact implicit adjoint calculations run
inside Korringa's compiled C++/CUDA backend; this module only bridges tensors
and upstream cotangents ``dL/dI`` across ``torch.autograd.Function``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np

try:
    import torch
except ImportError as exc:
    raise ImportError("Install PyTorch to use korringa.ml.torch") from exc

import korringa as _kp


def _sync_cuda_if_needed(tensor: "torch.Tensor") -> None:
    if tensor.is_cuda:
        torch.cuda.current_stream(tensor.device).synchronize()


def _to_host_float64(tensor: "torch.Tensor") -> np.ndarray:
    _sync_cuda_if_needed(tensor)
    return tensor.detach().to(device="cpu", dtype=torch.float64).contiguous().numpy()


def _prepare_fixed_scattering(
    cluster_template: _kp.Cluster,
    energies_arr: np.ndarray,
    options: Dict[str, Any],
) -> tuple[Any, Any]:
    """Compute/reuse fixed muffin-tin phases and T-matrix matching the adjoint contract."""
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


class KorringaPEDFunction(torch.autograd.Function):
    """Differentiable PyTorch wrapper around ``korringa.simulate`` and ``compute_adjoint_gradients``."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        positions_A: "torch.Tensor",
        cluster_template: _kp.Cluster,
        energies_eV: Sequence[float],
        theta_deg: Sequence[float],
        phi_deg: Sequence[float],
        options: Optional[Dict[str, Any]] = None,
    ) -> "torch.Tensor":
        if not isinstance(positions_A, torch.Tensor):
            raise TypeError(f"positions_A must be a torch.Tensor, got {type(positions_A).__name__}")
        if positions_A.ndim != 2 or positions_A.shape != (cluster_template.n_atoms, 3):
            raise ValueError(
                f"positions_A must have shape ({cluster_template.n_atoms}, 3), "
                f"got {tuple(positions_A.shape)}"
            )

        opts = dict(options or {})
        orig_device = positions_A.device
        orig_dtype = positions_A.dtype
        pos_np = _to_host_float64(positions_A)
        if not np.all(np.isfinite(pos_np)):
            raise ValueError("positions_A contains non-finite values")

        e_arr = np.atleast_1d(np.ascontiguousarray(energies_eV, dtype=np.float64)).ravel()
        th_arr = np.ascontiguousarray(theta_deg, dtype=np.float64).ravel()
        ph_arr = np.ascontiguousarray(phi_deg, dtype=np.float64).ravel()

        ext_phases, tmat = _prepare_fixed_scattering(cluster_template, e_arr, opts)

        cl = cluster_template.copy()
        cl.positions = np.ascontiguousarray(pos_np, dtype=np.float64)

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

        result = _kp.simulate(cl, e_arr, th_arr, ph_arr, **sim_kwargs)
        intensity_np = np.ascontiguousarray(result.intensity, dtype=np.float64)

        ctx.orig_device = orig_device
        ctx.orig_dtype = orig_dtype
        ctx.cluster_template = cluster_template
        ctx.pos_np = pos_np
        ctx.e_arr = e_arr
        ctx.th_arr = th_arr
        ctx.ph_arr = ph_arr
        ctx.ext_phases = ext_phases
        ctx.tmat = tmat
        ctx.opts = opts
        ctx.out_shape = intensity_np.shape

        return torch.from_numpy(intensity_np).to(device=orig_device, dtype=orig_dtype)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_output: "torch.Tensor",
    ) -> tuple[Optional["torch.Tensor"], None, None, None, None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None

        grad_np = _to_host_float64(grad_output)
        n_e = ctx.e_arr.size
        n_ang = ctx.th_arr.size
        grad_2d = grad_np.reshape(n_e, n_ang)

        cl = ctx.cluster_template.copy()
        cl.positions = np.ascontiguousarray(ctx.pos_np, dtype=np.float64)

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
            if key in ctx.opts and ctx.opts[key] is not None:
                adj_kwargs[key] = ctx.opts[key]
        if ctx.tmat is not None:
            adj_kwargs["tmat"] = ctx.tmat
        elif ctx.ext_phases is not None:
            adj_kwargs["external_phases"] = ctx.ext_phases

        grad_r_total = np.zeros_like(ctx.pos_np, dtype=np.float64)
        for ie in range(n_e):
            adj = _kp.compute_adjoint_gradients(
                cl,
                ctx.e_arr,
                ctx.th_arr,
                ctx.ph_arr,
                energy_idx=ie,
                custom_dL_dI=np.ascontiguousarray(grad_2d[ie], dtype=np.float64),
                **adj_kwargs,
            )
            grad_r_total += np.asarray(adj["grad_R"], dtype=np.float64)

        grad_pos = torch.from_numpy(grad_r_total).to(
            device=ctx.orig_device,
            dtype=ctx.orig_dtype,
        )
        return grad_pos, None, None, None, None, None


def predict_ped_torch(
    positions_A: "torch.Tensor",
    cluster_template: _kp.Cluster,
    energies_eV: Sequence[float],
    theta_deg: Sequence[float],
    phi_deg: Sequence[float],
    **kwargs: Any,
) -> "torch.Tensor":
    """Compute differentiable PED intensity as a ``torch.Tensor`` via C++/CUDA adjoints.

    The muffin-tin potential/T-matrix is evaluated once from ``cluster_template``
    (or reused from ``external_phases`` / ``tmat`` kwargs) so ``loss.backward()``
    matches exact fixed-potential finite differences across geometry optimization.
    """
    return KorringaPEDFunction.apply(
        positions_A,
        cluster_template,
        energies_eV,
        theta_deg,
        phi_deg,
        kwargs,
    )


__all__ = [
    "KorringaPEDFunction",
    "predict_ped_torch",
]
