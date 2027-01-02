"""K-edge EXAFS optical-theorem multiple-scattering calculator for Korringa.

Evaluates the K-edge fine-structure modulation :math:`\\chi_{\\mathrm{EXAFS}}(k)` from the
absorber :math:`\\ell = 1` (:math:`m = -1, 0, +1`) return-propagator trace using
Korringa's compiled C++20/CUDA propagator and multiple-scattering solvers:

.. math::

    \\chi_{\\mathrm{EXAFS}}(k) = \\frac{S_0^2(k)}{3} \\sum_{m=-1}^{1}
        \\operatorname{Re}\\!\\left[
            e^{2\\mathrm{i}\\delta_1^{(0)}(k)}
            \\Bigl(\\mathbf{G}_0 (\\mathbf{I} - \\mathbf{T}\\mathbf{G}_0)^{-1}
                  \\mathbf{T}\\mathbf{G}_0\\Bigr)_{0,1m;\\,0,1m}
        \\right],

where :math:`t_\\ell = \\mathrm{i} e^{\\mathrm{i}\\delta_\\ell}\\sin\\delta_\\ell = (e^{2\\mathrm{i}\\delta_\\ell}-1)/2`
is Korringa's dimensionless single-site scattering matrix element.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union
import numpy as np


_HBAR2_OVER_2ME_EV_A2 = 3.8099821161548598


@dataclass
class ExafsResult:
    """Result container for K-edge EXAFS optical-theorem calculations."""

    energies_eV: np.ndarray
    k_A_inv: np.ndarray
    k_tilde: np.ndarray
    chi: np.ndarray
    k2_chi: np.ndarray
    s02: np.ndarray
    full_ms: bool
    timings: List[Dict[str, Any]] = field(default_factory=list)
    captured: Dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def intensity(self) -> np.ndarray:
        """Total normalized K-edge absorption ``1 + chi(k)`` (for report/HDF5 compatibility)."""
        return 1.0 + self.chi

    @property
    def intensity_direct(self) -> np.ndarray:
        """Atomic background ``1.0`` (for report/HDF5 compatibility)."""
        return np.ones_like(self.chi)


def _normalize_exafs_phases(
    cluster: Any,
    phases: Optional[Dict[str, Any]],
    energies_eV: Optional[Union[Sequence[float], np.ndarray]],
    k_A_inv: Optional[Union[Sequence[float], np.ndarray]],
    potential_config: Any,
    thermal_tmatrix: bool,
) -> Dict[str, Any]:
    from . import PotentialConfig, _require_extension

    c_mod = _require_extension()
    n_at = int(cluster.n_atoms)
    l_max = int(
        cluster.l_max if potential_config is None else getattr(potential_config, "l_max", cluster.l_max)
    )
    pot = PotentialConfig(l_max=l_max) if potential_config is None else potential_config

    if phases is None:
        if energies_eV is not None:
            e_arr = np.ascontiguousarray(np.atleast_1d(energies_eV), dtype=np.float64).ravel()
        elif k_A_inv is not None:
            k_arr = np.ascontiguousarray(np.atleast_1d(k_A_inv), dtype=np.float64).ravel()
            e_arr = np.maximum(1.0, _HBAR2_OVER_2ME_EV_A2 * (k_arr**2) - float(cluster.V0_eV))
        else:
            raise ValueError("compute_k_edge_exafs requires either `phases`, `energies_eV`, or `k_A_inv`.")
        if e_arr.size == 0:
            raise ValueError("energies_eV / k_A_inv must be non-empty.")
        cl_dict = cluster.to_c_dict()
        init_d = {
            "n_core": 1,
            "l_core": 0,
            "emitter_indices": [int(cluster.emitter_index)],
            "emitter_weights": [1.0],
        }
        pot_data = c_mod.compute_potential(cl_dict, init_d, pot.to_c_dict(), None)
        ph_out = dict(c_mod.compute_phase_shifts(cl_dict, pot_data, init_d, e_arr, pot.to_c_dict()))
        return ph_out

    dl = np.asarray(phases["delta_l"], dtype=np.complex128)
    if dl.ndim == 2:
        dl = dl[:, None, :]
    if dl.ndim != 3:
        raise ValueError(f"phases['delta_l'] must have shape (n_E, n_types, l_max+1), got {dl.shape}")
    n_e, n_types, n_l = dl.shape
    if n_l < 2:
        raise ValueError(f"K-edge EXAFS requires l_max >= 1 (got l_max={n_l - 1}).")

    if "k_tilde" in phases and phases["k_tilde"] is not None:
        kt = np.ascontiguousarray(np.atleast_1d(phases["k_tilde"]), dtype=np.complex128).ravel()
    elif k_A_inv is not None:
        kt = np.ascontiguousarray(np.atleast_1d(k_A_inv), dtype=np.complex128).ravel()
    elif "energies_ext_eV" in phases:
        e_tmp = np.asarray(phases["energies_ext_eV"], dtype=np.float64).ravel()
        kt = np.sqrt(np.maximum(0.0, e_tmp + float(cluster.V0_eV)) / _HBAR2_OVER_2ME_EV_A2).astype(
            np.complex128
        )
    else:
        raise ValueError("`phases` must provide 'k_tilde' or 'energies_ext_eV' (or pass `k_A_inv`).")
    if kt.size != n_e:
        raise ValueError(f"k_tilde length {kt.size} does not match delta_l n_energies {n_e}.")

    if "energies_ext_eV" in phases and phases["energies_ext_eV"] is not None:
        e_ext = np.ascontiguousarray(np.atleast_1d(phases["energies_ext_eV"]), dtype=np.float64).ravel()
    elif energies_eV is not None:
        e_ext = np.ascontiguousarray(np.atleast_1d(energies_eV), dtype=np.float64).ravel()
    else:
        e_ext = np.ascontiguousarray(_HBAR2_OVER_2ME_EV_A2 * (np.real(kt) ** 2), dtype=np.float64)
    if e_ext.size != n_e:
        raise ValueError(f"energies_ext_eV length {e_ext.size} does not match delta_l n_energies {n_e}.")

    if "atom_to_type" in phases and phases["atom_to_type"] is not None:
        a2t = np.ascontiguousarray(phases["atom_to_type"], dtype=np.int32).ravel()
    elif n_types == 1:
        a2t = np.zeros(n_at, dtype=np.int32)
    elif n_types == n_at:
        a2t = np.arange(n_at, dtype=np.int32)
    else:
        raise ValueError(f"phases has n_types={n_types} != n_atoms={n_at} without 'atom_to_type'.")
    if a2t.size != n_at:
        raise ValueError(f"atom_to_type length {a2t.size} != cluster.n_atoms {n_at}.")

    k_im = np.maximum(0.0, np.imag(kt))
    imfp_A = np.where(k_im > 1e-12, 1.0 / (2.0 * np.maximum(k_im, 1e-30)), 1e6)

    return {
        "n_types": int(n_types),
        "l_max": int(n_l - 1),
        "v_mt0_eV": float(phases.get("v_mt0_eV", 0.0)),
        "v0_eV": float(phases.get("v0_eV", cluster.V0_eV)),
        "energies_ext_eV": e_ext,
        "v0_per_energy_eV": np.full(n_e, float(phases.get("v0_eV", cluster.V0_eV)), dtype=np.float64),
        "k_tilde": kt,
        "imfp_A": np.ascontiguousarray(phases.get("imfp_A", imfp_A), dtype=np.float64),
        "atom_to_type": a2t,
        "delta_l": np.ascontiguousarray(dl, dtype=np.complex128),
        "radial_dipole_minus": np.zeros(n_e, dtype=np.complex128),
        "radial_dipole_plus": np.ones(n_e, dtype=np.complex128),
        "has_radial": True,
    }


def compute_k_edge_exafs(
    cluster: Any,
    phases: Optional[Dict[str, Any]] = None,
    *,
    energies_eV: Optional[Union[Sequence[float], np.ndarray]] = None,
    k_A_inv: Optional[Union[Sequence[float], np.ndarray]] = None,
    s02: Union[float, Sequence[float], np.ndarray] = 1.0,
    full_ms: bool = True,
    potential_config: Any = None,
    propagator_config: Any = None,
    fmm_config: Any = None,
    solver_config: Any = None,
) -> ExafsResult:
    """Compute K-edge EXAFS :math:`\\chi(k)` via Korringa's compiled C++/CUDA engine.

    Parameters
    ----------
    cluster : korringa.Cluster
        Atomic cluster with ``cluster.emitter_index`` identifying the K-edge absorber.
    phases : dict, optional
        Precomputed phase-shift table (e.g. from Taris, FEFF, or analytical models) with
        ``delta_l`` ``(n_E, n_types, l_max+1)`` and ``k_tilde`` ``(n_E,)``. If ``None``,
        Korringa's compiled potential & phase-shift engine evaluates them automatically.
    energies_eV, k_A_inv : sequence of float, optional
        Evaluation kinetic energies (eV) or real photoelectron wavevectors (Å⁻¹).
    s02 : float or (n_E,) array, default 1.0
        Many-body amplitude reduction factor :math:`S_0^2(k)`.
    full_ms : bool, default True
        If ``True``, solves the full infinite-order multiple-scattering system
        :math:`(\\mathbf{I} - \\mathbf{T}\\mathbf{G}_0)\\mathbf{C} = \\mathbf{C}^0` via
        ``_korringa.run_solver``; if ``False``, evaluates exact 2-leg curved-wave single
        scattering :math:`\\mathbf{G}_0 \\mathbf{T}_{\\mathrm{sc}} \\mathbf{G}_0`.
    """
    from . import (
        FmmConfig,
        PotentialConfig,
        PropagatorConfig,
        SolverConfig,
        _is_fmm_mode,
        _require_extension,
    )

    c_mod = _require_extension()
    n_at = int(cluster.n_atoms)
    em = int(cluster.emitter_index)
    if em < 0 or em >= n_at:
        raise ValueError(f"emitter_index={em} out of range [0, {n_at}).")

    solv = (
        SolverConfig(method="dense_lu" if n_at <= 64 else "auto", formulation="forward")
        if solver_config is None
        else solver_config
    )
    # EXAFS return-propagator trace solves the 3-RHS absorber p-wave forward system
    solv_dict = dict(solv.to_c_dict())
    solv_dict["formulation"] = "forward"

    ph_norm = _normalize_exafs_phases(
        cluster,
        phases,
        energies_eV,
        k_A_inv,
        potential_config,
        bool(solv.thermal_tmatrix),
    )
    l_max_ph = int(ph_norm["l_max"])
    pot = (
        PotentialConfig(l_max=min(int(cluster.l_max), l_max_ph))
        if potential_config is None
        else potential_config
    )
    prop = PropagatorConfig() if propagator_config is None else propagator_config
    fmm_cfg = FmmConfig() if fmm_config is None else fmm_config

    cl_dict = dict(cluster.to_c_dict())
    cl_dict["l_max"] = min(int(cl_dict.get("l_max", l_max_ph)), l_max_ph)
    if int(cl_dict["l_max"]) < 1:
        raise ValueError("K-edge EXAFS requires cluster.l_max >= 1.")

    # Ensure radial_dipole_plus is strictly unit so build_canonical_rhs spans the 3 p-wave channels
    ph_for_tm = dict(ph_norm)
    n_e = int(np.asarray(ph_norm["k_tilde"]).size)
    ph_for_tm["radial_dipole_minus"] = np.zeros(n_e, dtype=np.complex128)
    ph_for_tm["radial_dipole_plus"] = np.ones(n_e, dtype=np.complex128)
    ph_for_tm["has_radial"] = True

    tmat = c_mod.compute_tmatrix(
        ph_for_tm,
        cl_dict,
        pot.to_c_dict(),
        float(cluster.temperature_K),
        bool(solv.thermal_tmatrix),
    )
    kt_arr = np.asarray(ph_norm["k_tilde"], dtype=np.complex128).ravel()
    e_arr = np.asarray(ph_norm["energies_ext_eV"], dtype=np.float64).ravel()
    k_out = (
        np.ascontiguousarray(np.atleast_1d(k_A_inv), dtype=np.float64).ravel()
        if k_A_inv is not None and np.asarray(k_A_inv).size == n_e
        else np.ascontiguousarray(np.real(kt_arr), dtype=np.float64)
    )
    s02_arr = np.broadcast_to(np.asarray(s02, dtype=np.float64), (n_e,)).copy()

    dl_all = np.asarray(ph_norm["delta_l"], dtype=np.complex128)
    a2t = np.asarray(ph_norm["atom_to_type"], dtype=np.int32)
    em_type = int(a2t[em])

    t_key = "t_thermal" if (bool(solv.thermal_tmatrix) and "t_thermal" in tmat) else "t_bare"
    t_table = np.asarray(tmat[t_key], dtype=np.complex128)  # (n_E, n_types, stride_l)

    init_s = {"n_core": 1, "l_core": 0, "emitter_indices": [em], "emitter_weights": [1.0]}
    use_fmm = _is_fmm_mode(prop)

    chi = np.zeros(n_e, dtype=np.float64)
    timings: List[Dict[str, Any]] = []

    for ie in range(n_e):
        pk = complex(kt_arr[ie])
        d0_1 = complex(dl_all[ie, em_type, 1])
        phase_2d1 = np.exp(2j * d0_1)

        rtr_plan = c_mod.build_rtr_plan(cl_dict, pk, prop.to_c_dict(), tmat, ie)
        fmm_plan = (
            c_mod.build_fmm_plan(cl_dict, pk, fmm_cfg.to_c_dict(), prop.to_c_dict(), tmat, ie)
            if use_fmm
            else None
        )
        plan_apply = fmm_plan if fmm_plan is not None else rtr_plan

        atom_off = np.asarray(rtr_plan["atom_offset"], dtype=np.int64)
        atom_lmax = np.asarray(rtr_plan["atom_lmax"], dtype=np.int64)
        n_dim = int(rtr_plan["n_dim"])
        if int(atom_lmax[em]) < 1:
            raise ValueError(
                f"Absorber atom {em} has effective l_max={int(atom_lmax[em])} < 1 at energy_idx={ie}."
            )
        base_em = int(atom_off[em])
        p_rows = np.array([base_em + 1, base_em + 2, base_em + 3], dtype=np.int64)

        if n_at <= 1:
            chi[ie] = 0.0
            timings.append({"method_used": "EXAFS_SingleAtom", "iterations": 0, "final_rel_residual": 0.0})
            continue

        if not full_ms:
            e0 = np.zeros((n_dim, 3), dtype=np.complex128)
            e0[p_rows, np.arange(3)] = 1.0 + 0.0j
            v1 = np.asarray(c_mod.apply_g0(plan_apply, e0), dtype=np.complex128)
            t_diag_sc = np.zeros(n_dim, dtype=np.complex128)
            for a in range(n_at):
                if a == em:
                    continue
                la = int(atom_lmax[a])
                ta = t_table[ie, int(a2t[a]), : la + 1]
                ba = int(atom_off[a])
                for l_val in range(la + 1):
                    t_diag_sc[ba + l_val * l_val : ba + (l_val + 1) * (l_val + 1)] = ta[l_val]
            v2 = t_diag_sc[:, None] * v1
            v3 = np.asarray(c_mod.apply_g0(plan_apply, v2), dtype=np.complex128)
            tr_ret = complex(np.trace(v3[p_rows, :]))
            timings.append({"method_used": "EXAFS_SS_2Leg", "iterations": 1, "final_rel_residual": 0.0})
        else:
            sol = c_mod.run_solver(cl_dict, init_s, tmat, ie, rtr_plan, solv_dict, fmm_plan)
            c_tot = np.asarray(sol["C_total"], dtype=np.complex128)
            c_dir = np.asarray(sol["C_direct"], dtype=np.complex128)
            d_3x3 = c_dir[p_rows, :]
            g_scat = np.asarray(
                c_mod.apply_g0(plan_apply, np.ascontiguousarray(c_tot - c_dir)), dtype=np.complex128
            )
            r_3x3 = g_scat[p_rows, :]
            # Basis-invariant absorber l=1 return-propagator trace Tr(R_3x3 * D_3x3^{-1})
            m_3x3 = np.linalg.solve(d_3x3.T, r_3x3.T).T
            tr_ret = complex(np.trace(m_3x3))
            if "timings" in sol and isinstance(sol["timings"], dict):
                timings.append(dict(sol["timings"]))

        chi[ie] = float(s02_arr[ie]) * float(np.real(phase_2d1 * tr_ret) / 3.0)

    return ExafsResult(
        energies_eV=e_arr,
        k_A_inv=k_out,
        k_tilde=kt_arr,
        chi=chi,
        k2_chi=(k_out**2) * chi,
        s02=s02_arr,
        full_ms=bool(full_ms),
        timings=timings,
    )
