"""v0.3.1 exact implicit-differentiation (adjoint) gradient & parameter gradient verification."""

from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
import unittest
from typing import Callable, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_DIR = _REPO_ROOT / "python"
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import korringa as kp


def _clone_tmat(tmat: dict) -> dict:
    """Shallow-clone a TMatrixTable dict without PyCapsule handles, copying NumPy arrays."""
    out: dict = {}
    for k, v in tmat.items():
        if k in ("_handle", "_capsule"):
            continue
        if isinstance(v, np.ndarray):
            out[k] = v.copy()
        elif isinstance(v, list):
            out[k] = list(v)
        else:
            out[k] = v
    return out


def _make_asymmetric_cu_cluster(
    *,
    temperature_K: float = 300.0,
    u2_3d_A2: float = -1.0,
    near_surface_atom: bool = False,
) -> kp.Cluster:
    """Build a small non-planar 4-atom Cu cluster with broken symmetry so all dL/dR are non-zero."""
    sp = kp.Species(
        symbol="Cu",
        z_atomic=29,
        mass_amu=63.546,
        debye_temp_K=343.0,
        u2_3d_A2=float(u2_3d_A2),
    )
    z_top = -0.10 if near_surface_atom else -0.45
    positions = np.array(
        [
            [0.0, 0.0, -2.10],  # 0: emitter
            [2.45, 0.25, z_top],  # 1: scatterer near top
            [-1.35, 2.15, -0.85],  # 2: off-axis scatterer
            [-0.80, -1.75, -2.65],  # 3: deeper asymmetric scatterer
        ],
        dtype=np.float64,
    )
    return kp.Cluster(
        positions=positions,
        symbols=["Cu", "Cu", "Cu", "Cu"],
        emitter_index=0,
        species=[sp],
        species_ids=[0, 0, 0, 0],
        emitter=kp.Emitter.from_core_level("2p", atom_index=0, screening="z_plus_one"),
        l_max=3,
        V0_eV=11.5,
        z_surf=0.0,
        temperature_K=temperature_K,
    )


def _make_detector_grid(n_pts: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    theta = np.linspace(8.0, 63.0, n_pts, dtype=np.float64)
    phi = np.linspace(5.0, 140.0, n_pts, dtype=np.float64)
    return theta, phi


def _rel_grad_err(analytic: np.ndarray, numeric: np.ndarray) -> float:
    num = float(np.linalg.norm(analytic - numeric))
    den = max(float(np.linalg.norm(numeric)), float(np.linalg.norm(analytic)), 1e-12)
    return num / den


def _finite_diff_positions(
    eval_loss_fn: Callable[[kp.Cluster], float],
    cluster: kp.Cluster,
    *,
    h: float = 1e-5,
) -> np.ndarray:
    n_at = cluster.n_atoms
    fd = np.zeros((n_at, 3), dtype=np.float64)
    base_pos = cluster.positions.copy()
    for a in range(n_at):
        for axis in range(3):
            pos_p = base_pos.copy()
            pos_m = base_pos.copy()
            pos_p[a, axis] += h
            pos_m[a, axis] -= h
            cl_p = copy.deepcopy(cluster)
            cl_m = copy.deepcopy(cluster)
            cl_p.positions = pos_p
            cl_m.positions = pos_m
            fd[a, axis] = (eval_loss_fn(cl_p) - eval_loss_fn(cl_m)) / (2.0 * h)
    return fd


def _prepare_tmat_for_cluster(
    cluster: kp.Cluster,
    energy_eV: float,
    *,
    thermal_tmatrix: bool = True,
    imfp_A: float | None = None,
) -> Tuple[dict, dict]:
    c_mod = kp._C
    cl_d = cluster.to_c_dict()
    pot_cfg = kp.PotentialConfig(l_max=cluster.l_max)
    init_d = cluster.emitter.to_c_dict()
    init_d["screening"] = pot_cfg.emitter_screening
    pot_d = pot_cfg.to_c_dict()
    pot_data = c_mod.compute_potential(cl_d, init_d, pot_d, None)
    phases = dict(
        c_mod.compute_phase_shifts(cl_d, pot_data, init_d, np.array([energy_eV], dtype=np.float64), pot_d)
    )
    if imfp_A is not None:
        kr = float(np.real(phases["k_tilde"][0]))
        phases["imfp_A"] = np.array([float(imfp_A)], dtype=np.float64)
        phases["k_tilde"] = np.array([complex(kr, 1.0 / (2.0 * float(imfp_A)))], dtype=np.complex128)
    tmat = c_mod.compute_tmatrix(phases, cl_d, pot_d, float(cluster.temperature_K), bool(thermal_tmatrix))
    return phases, tmat


def _forward_loss(
    cluster: kp.Cluster,
    tmat: dict,
    energy_eV: float,
    theta: np.ndarray,
    phi: np.ndarray,
    *,
    solv_cfg: kp.SolverConfig,
    prop_cfg: kp.PropagatorConfig,
    post_cfg: kp.PostConfig,
    target: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    dft_grid: kp.DftGrid | None = None,
    loss_mode: str = "auto",
    vi: float = 4.0,
    domain_rotations: np.ndarray | None = None,
    domain_average_after: bool = False,
) -> float:
    res = kp.compute_adjoint_gradients(
        cluster,
        energy_eV,
        theta,
        phi,
        solver_config=solv_cfg,
        propagator_config=prop_cfg,
        post_config=post_cfg,
        target_intensity=target,
        weights=weights,
        tmat=tmat,
        dft_grid=dft_grid,
        loss_mode=loss_mode,
        vi=vi,
        axis="angle",
        domain_rotations=domain_rotations,
        domain_average_after=domain_average_after,
    )
    return float(res["loss"])


@unittest.skipUnless(kp.is_compiled(), "_korringa C++ extension must be compiled")
class TestAdjointGradientsV031(unittest.TestCase):
    def test_reciprocity_algebraic_identity_and_solver_tol_convergence(self) -> None:
        cl = _make_asymmetric_cu_cluster()
        theta, phi = _make_detector_grid(10)
        energy = 150.0
        _, tmat = _prepare_tmat_for_cluster(cl, energy, thermal_tmatrix=True)

        c_mod = kp._C
        cl_d = cl.to_c_dict()
        kt = complex(tmat["k_tilde"][0])
        prop = kp.PropagatorConfig(mode="pair_rtr", enable_su2_taylor_cluster=False)
        plan = c_mod.build_rtr_plan(cl_d, kt, prop.to_c_dict(), tmat, 0)

        n_dim = int(plan["n_dim"])
        l_max = cl.l_max
        n_ch = (l_max + 1) ** 2
        n_at = cl.n_atoms
        self.assertEqual(n_dim, n_at * n_ch)

        # Build exact channel-diagonal T matrix and G^0 reciprocity sign flip P_tilde_{L,L'} = (-1)^m delta_{l,l'} delta_{m,-m'}
        t_therm = np.asarray(tmat["t_thermal"], dtype=np.complex128)[0]  # (n_types, l_max+1)
        a2t = np.asarray(tmat["atom_to_type"], dtype=np.int32)
        t_diag = np.zeros(n_dim, dtype=np.complex128)
        x_mat = np.zeros((n_dim, n_dim), dtype=np.complex128)
        for a in range(n_at):
            off = a * n_ch
            tp = int(a2t[a])
            for l in range(l_max + 1):
                for m in range(-l, l + 1):
                    idx_lm = l * l + (m + l)
                    idx_lnegm = l * l + (-m + l)
                    t_diag[off + idx_lm] = t_therm[tp, l]
                    x_mat[off + idx_lm, off + idx_lnegm] = -1.0 if (m & 1) else 1.0

        # Assemble exact A = I - T G^0 column by column via apply_g0
        eye_n = np.eye(n_dim, dtype=np.complex128)
        g0_mat = np.asarray(c_mod.apply_g0(plan, eye_n, False, False, "cpu"), dtype=np.complex128)
        a_mat = eye_n - t_diag[:, None] * g0_mat
        t_mat = np.diag(t_diag)
        t_inv = np.diag(1.0 / t_diag)

        # Verify A^{-T} = X T^{-1} A^{-1} T X
        a_inv = np.linalg.inv(a_mat)
        a_inv_t = np.linalg.inv(a_mat.T)
        rhs_rec = x_mat @ t_inv @ a_inv @ t_mat @ x_mat
        max_dual_err = float(np.max(np.abs(a_inv_t - rhs_rec)))
        self.assertLess(max_dual_err, 1e-11)

        # Check adjoint solve residual & solver tolerance convergence (tol=1e-4 vs tol=1e-9 vs dense_lu)
        post_cfg = kp.PostConfig(farfield_dw=True)
        prop_cfg = kp.PropagatorConfig(mode="pair_rtr")
        res_lu = kp.compute_adjoint_gradients(
            cl,
            energy,
            theta,
            phi,
            solver_config=kp.SolverConfig(method="dense_lu", precision="fp64", tol=1e-12),
            propagator_config=prop_cfg,
            post_config=post_cfg,
            tmat=tmat,
        )
        res_loose = kp.compute_adjoint_gradients(
            cl,
            energy,
            theta,
            phi,
            solver_config=kp.SolverConfig(method="fgmres_p3_ord2", precision="fp64", tol=1e-4),
            propagator_config=prop_cfg,
            post_config=post_cfg,
            tmat=tmat,
        )
        res_tight = kp.compute_adjoint_gradients(
            cl,
            energy,
            theta,
            phi,
            solver_config=kp.SolverConfig(method="fgmres_p3_ord2", precision="fp64", tol=1e-9),
            propagator_config=prop_cfg,
            post_config=post_cfg,
            tmat=tmat,
        )
        err_loose = _rel_grad_err(res_loose["grad_R"], res_lu["grad_R"])
        err_tight = _rel_grad_err(res_tight["grad_R"], res_lu["grad_R"])
        self.assertLess(err_tight, 1e-8)
        self.assertLessEqual(err_tight, err_loose)

        fd = _finite_diff_positions(
            lambda c: _forward_loss(
                c,
                tmat,
                energy,
                theta,
                phi,
                solv_cfg=kp.SolverConfig(method="dense_lu", precision="fp64", tol=1e-12),
                prop_cfg=prop_cfg,
                post_cfg=post_cfg,
            ),
            cl,
        )
        self.assertLess(_rel_grad_err(res_lu["grad_R"], fd), 1e-7)
        self.assertLess(_rel_grad_err(res_tight["grad_R"], fd), 1e-7)

    def test_farfield_dw_and_correlated_cdw_scatterer_and_emitter(self) -> None:
        cl = _make_asymmetric_cu_cluster(temperature_K=450.0)
        theta, phi = _make_detector_grid(12)
        energy = 260.0
        _, tmat = _prepare_tmat_for_cluster(cl, energy, thermal_tmatrix=True)

        # Construct realistic synthetic target with O(1) weighted loss
        base = kp.compute_adjoint_gradients(
            cl,
            energy,
            theta,
            phi,
            solver_config=kp.SolverConfig(method="dense_lu", precision="fp64"),
            post_config=kp.PostConfig(farfield_dw=True),
            tmat=tmat,
        )
        i_scale = max(float(np.mean(base["intensity"])), 1e-12)
        target = base["intensity"] * 0.92 + 0.03 * i_scale * np.sin(np.deg2rad(theta))
        weights = np.linspace(0.8, 1.4, theta.size) / (i_scale**2)

        for correlated in (False, True):
            for method_name in ("dense_lu", "fgmres_p3_ord2"):
                solv_cfg = kp.SolverConfig(
                    method=method_name,
                    precision="fp64",
                    tol=1e-10 if method_name != "dense_lu" else 1e-12,
                )
                prop_cfg = kp.PropagatorConfig(mode="pair_rtr")
                post_cfg = kp.PostConfig(farfield_dw=True, farfield_dw_correlated=correlated)

                res = kp.compute_adjoint_gradients(
                    cl,
                    energy,
                    theta,
                    phi,
                    solver_config=solv_cfg,
                    propagator_config=prop_cfg,
                    post_config=post_cfg,
                    target_intensity=target,
                    weights=weights,
                    tmat=tmat,
                )
                fd = _finite_diff_positions(
                    lambda c, _sc=solv_cfg, _pc=prop_cfg, _poc=post_cfg: _forward_loss(
                        c,
                        tmat,
                        energy,
                        theta,
                        phi,
                        solv_cfg=_sc,
                        prop_cfg=_pc,
                        post_cfg=_poc,
                        target=target,
                        weights=weights,
                    ),
                    cl,
                )
                # Ensure emitter coordinate (atom 0) AND scatterers (atoms 1..3) all have non-trivial gradients & parity
                self.assertGreater(float(np.linalg.norm(fd[0])), 1e-4)
                self.assertGreater(float(np.linalg.norm(fd[1:])), 1e-4)
                self.assertLess(
                    _rel_grad_err(res["grad_R"][0], fd[0]),
                    1e-7,
                    msg=f"Emitter DW parity failed (correlated={correlated}, method={method_name})",
                )
                self.assertLess(
                    _rel_grad_err(res["grad_R"], fd),
                    1e-7,
                    msg=f"Cluster DW parity failed (correlated={correlated}, method={method_name})",
                )

    def test_cone_smoothing_c2_taper_cdw_edges_and_softplus_zsurf(self) -> None:
        cl = _make_asymmetric_cu_cluster(temperature_K=250.0, near_surface_atom=True)
        theta, phi = _make_detector_grid(14)
        energy = 125.0
        _, tmat = _prepare_tmat_for_cluster(cl, energy, thermal_tmatrix=True, imfp_A=6.5)

        cases = [
            (
                "cone_smoothing",
                kp.PropagatorConfig(mode="pair_rtr"),
                kp.PostConfig(cone_sigma_deg=3.5),
                1e-5,
                1e-7,
            ),
            (
                "softplus_zsurf",
                kp.PropagatorConfig(mode="pair_rtr"),
                kp.PostConfig(z_surf_softplus_tau_A=0.25),
                1e-5,
                1e-7,
            ),
            # Note: RTRPlan::taper_weights is stored as fp32 (float) in propagator.cpp, which introduces
            # ~1e-7 weight quantization in forward FD when dw_edge/dR != 0; optimal h=5e-4 yields < 2e-5.
            (
                "c2_taper",
                kp.PropagatorConfig(mode="pair_rtr", use_c2_taper=True, taper_rc_A=3.8, taper_width_A=1.2),
                kp.PostConfig(),
                5e-4,
                2e-5,
            ),
            (
                "cdw_edges",
                kp.PropagatorConfig(mode="pair_rtr", enable_cdw_edges=True, cdw_damping_scale=1.0),
                kp.PostConfig(),
                5e-4,
                2e-5,
            ),
            (
                "combined_all_pullbacks",
                kp.PropagatorConfig(
                    mode="pair_rtr",
                    use_c2_taper=True,
                    taper_rc_A=3.8,
                    taper_width_A=1.2,
                    enable_cdw_edges=True,
                    cdw_damping_scale=1.0,
                ),
                kp.PostConfig(
                    cone_sigma_deg=3.5,
                    farfield_dw=True,
                    farfield_dw_correlated=True,
                    z_surf_softplus_tau_A=0.25,
                ),
                5e-4,
                2e-5,
            ),
        ]

        for label, prop_cfg, post_cfg, fd_h, tol_rel in cases:
            for method_name in ("dense_lu", "fgmres_p3_ord2"):
                solv_cfg = kp.SolverConfig(
                    method=method_name,
                    precision="fp64",
                    tol=1e-10 if method_name != "dense_lu" else 1e-12,
                )
                res = kp.compute_adjoint_gradients(
                    cl,
                    energy,
                    theta,
                    phi,
                    solver_config=solv_cfg,
                    propagator_config=prop_cfg,
                    post_config=post_cfg,
                    tmat=tmat,
                )
                fd = _finite_diff_positions(
                    lambda c, _sc=solv_cfg, _pc=prop_cfg, _poc=post_cfg: _forward_loss(
                        c,
                        tmat,
                        energy,
                        theta,
                        phi,
                        solv_cfg=_sc,
                        prop_cfg=_pc,
                        post_cfg=_poc,
                    ),
                    cl,
                    h=fd_h,
                )
                rel = _rel_grad_err(res["grad_R"], fd)
                self.assertLess(rel, tol_rel, msg=f"case={label}, method={method_name}, rel={rel:.3e}")

    def test_smooth_dft_barrier_and_domain_rotations_c3v_c4v(self) -> None:
        cl = _make_asymmetric_cu_cluster(temperature_K=300.0)
        dft_grid = kp.build_synthetic_dft_slab(cl, nx=12, ny=12, nz=24, v0_eV=11.5)
        theta, phi = _make_detector_grid(12)
        energy = 130.0
        _, tmat = _prepare_tmat_for_cluster(cl, energy, thermal_tmatrix=True, imfp_A=7.0)

        solv_lu = kp.SolverConfig(method="dense_lu", precision="fp64", tol=1e-12)
        solv_fg = kp.SolverConfig(method="fgmres_p3_ord2", precision="fp64", tol=1e-10)
        prop_cfg = kp.PropagatorConfig(mode="pair_rtr")

        # 1) SmoothDFT surface barrier adjoint parity
        post_dft = kp.PostConfig(barrier_model="smooth_dft", z_surf_softplus_tau_A=0.25)
        res_dft = kp.compute_adjoint_gradients(
            cl,
            energy,
            theta,
            phi,
            solver_config=solv_fg,
            propagator_config=prop_cfg,
            post_config=post_dft,
            tmat=tmat,
            dft_grid=dft_grid,
        )
        fd_dft = _finite_diff_positions(
            lambda c: _forward_loss(
                c,
                tmat,
                energy,
                theta,
                phi,
                solv_cfg=solv_lu,
                prop_cfg=prop_cfg,
                post_cfg=post_dft,
                dft_grid=dft_grid,
            ),
            cl,
        )
        self.assertLess(_rel_grad_err(res_dft["grad_R"], fd_dft), 1e-7)

        # 2) Domain rotations (C3v and C4v) on 2D detector grid suitable for apply_symmetry_domain_average
        th_1d = np.array([15.0, 35.0, 55.0], dtype=np.float64)
        ph_1d = np.array([0.0, 90.0, 180.0, 270.0], dtype=np.float64)
        th_2d, ph_2d = np.meshgrid(th_1d, ph_1d, indexing="ij")
        th_dom = th_2d.ravel()
        ph_dom = ph_2d.ravel()
        post_dom = kp.PostConfig(cone_sigma_deg=3.5, farfield_dw=True)

        for grp_name, mats in (
            ("c3v", kp.symmetry_rotations_c3v()),
            ("c4v", kp.symmetry_rotations_c4v()),
        ):
            res_dom = kp.compute_adjoint_gradients(
                cl,
                energy,
                th_dom,
                ph_dom,
                solver_config=solv_fg,
                propagator_config=prop_cfg,
                post_config=post_dom,
                tmat=tmat,
                domain_rotations=mats,
                domain_average_after=True,
            )
            fd_dom = _finite_diff_positions(
                lambda c, _mats=mats: _forward_loss(
                    c,
                    tmat,
                    energy,
                    th_dom,
                    ph_dom,
                    solv_cfg=solv_lu,
                    prop_cfg=prop_cfg,
                    post_cfg=post_dom,
                    domain_rotations=_mats,
                    domain_average_after=True,
                ),
                cl,
            )
            rel_dom = _rel_grad_err(res_dom["grad_R"], fd_dom)
            self.assertLess(rel_dom, 1e-7, msg=f"domain={grp_name}, rel={rel_dom:.3e}")

    def test_pendry_rp_and_poisson_nll_with_grad_and_end_to_end_loss_modes(self) -> None:
        # 1) Standalone metric gradient checks (< 1e-9 vs central FD)
        rng = np.random.default_rng(42)
        x_ang = np.linspace(5.0, 70.0, 28, dtype=np.float64)
        i_calc = 1.0 + 0.35 * np.cos(0.22 * x_ang) + 0.08 * np.sin(0.41 * x_ang)
        i_ref = 1.0 + 0.30 * np.cos(0.22 * x_ang + 0.25) + 0.12 * np.sin(0.39 * x_ang)

        x_phi = np.linspace(0.0, 350.0, 36, dtype=np.float64)
        chi_calc = 0.35 * np.cos(np.deg2rad(2.0 * x_phi)) + 0.10 * np.sin(np.deg2rad(3.0 * x_phi))
        chi_ref = 0.30 * np.cos(np.deg2rad(2.0 * x_phi) + 0.3) + 0.12 * np.sin(np.deg2rad(3.0 * x_phi))

        for x_in, a_in, b_in, axis, grid, per_phi, ikind in (
            (x_ang, i_calc, i_ref, "angle", "native", False, "intensity"),
            (x_ang, i_calc, i_ref, "energy", "uniform", False, "intensity"),
            (x_phi, chi_calc, chi_ref, "angle", "native", True, "chi"),
        ):
            val, g = kp.pendry_rp_with_grad(
                x_in, a_in, b_in, vi=4.0, axis=axis, grid=grid, periodic_phi=per_phi, input_kind=ikind
            )
            self.assertTrue(math.isfinite(val))
            fd_g = np.zeros_like(g)
            h_m = 1e-6
            for idx in range(a_in.size):
                ip = a_in.copy()
                im = a_in.copy()
                ip[idx] += h_m
                im[idx] -= h_m
                vp, _ = kp.pendry_rp_with_grad(
                    x_in, ip, b_in, vi=4.0, axis=axis, grid=grid, periodic_phi=per_phi, input_kind=ikind
                )
                vm, _ = kp.pendry_rp_with_grad(
                    x_in, im, b_in, vi=4.0, axis=axis, grid=grid, periodic_phi=per_phi, input_kind=ikind
                )
                fd_g[idx] = (vp - vm) / (2.0 * h_m)
            self.assertLess(_rel_grad_err(g, fd_g), 1e-9)

        counts = np.maximum(1.0, i_ref * 150.0 + rng.uniform(-5.0, 5.0, size=i_ref.size))
        for mean_flag in (False, True):
            nll, g_nll = kp.poisson_nll_with_grad(i_calc, counts, exposure=150.0, mean=mean_flag)
            self.assertTrue(math.isfinite(nll))
            fd_nll = np.zeros_like(g_nll)
            h_m = 1e-3
            for idx in range(i_calc.size):
                ip2, ip1 = i_calc.copy(), i_calc.copy()
                im1, im2 = i_calc.copy(), i_calc.copy()
                ip2[idx] += 2.0 * h_m
                ip1[idx] += h_m
                im1[idx] -= h_m
                im2[idx] -= 2.0 * h_m
                vp2, _ = kp.poisson_nll_with_grad(ip2, counts, exposure=150.0, mean=mean_flag)
                vp1, _ = kp.poisson_nll_with_grad(ip1, counts, exposure=150.0, mean=mean_flag)
                vm1, _ = kp.poisson_nll_with_grad(im1, counts, exposure=150.0, mean=mean_flag)
                vm2, _ = kp.poisson_nll_with_grad(im2, counts, exposure=150.0, mean=mean_flag)
                fd_nll[idx] = (-vp2 + 8.0 * vp1 - 8.0 * vm1 + vm2) / (12.0 * h_m)
            self.assertLess(_rel_grad_err(g_nll, fd_nll), 1e-9)

        # 2) End-to-end compute_adjoint_gradients(..., loss_mode="pendry_rp" & "poisson_nll")
        cl = _make_asymmetric_cu_cluster(temperature_K=300.0)
        theta = np.linspace(10.0, 62.0, 14, dtype=np.float64)
        phi = np.full_like(theta, 25.0)
        energy = 145.0
        _, tmat = _prepare_tmat_for_cluster(cl, energy, thermal_tmatrix=True)

        solv_lu = kp.SolverConfig(method="dense_lu", precision="fp64", tol=1e-12)
        solv_fg = kp.SolverConfig(method="fgmres_p3_ord2", precision="fp64", tol=1e-10)
        prop_cfg = kp.PropagatorConfig(mode="pair_rtr")
        post_cfg = kp.PostConfig(farfield_dw=True)

        # Target generated from perturbed geometry so Pendry R_P and dR_P/dI are genuinely non-zero
        cl_ref = copy.deepcopy(cl)
        pos_ref = cl_ref.positions.copy()
        pos_ref[1, 0] += 0.14
        pos_ref[2, 2] -= 0.09
        cl_ref.positions = pos_ref
        target_I = kp.compute_adjoint_gradients(
            cl_ref,
            energy,
            theta,
            phi,
            solver_config=solv_lu,
            propagator_config=prop_cfg,
            post_config=post_cfg,
            tmat=tmat,
        )["intensity"]

        for lmode in ("pendry_rp", "poisson_nll"):
            res = kp.compute_adjoint_gradients(
                cl,
                energy,
                theta,
                phi,
                solver_config=solv_fg,
                propagator_config=prop_cfg,
                post_config=post_cfg,
                target_intensity=target_I,
                tmat=tmat,
                loss_mode=lmode,
                vi=4.0,
                axis="angle",
            )
            fd = _finite_diff_positions(
                lambda c, _lm=lmode: _forward_loss(
                    c,
                    tmat,
                    energy,
                    theta,
                    phi,
                    solv_cfg=solv_lu,
                    prop_cfg=prop_cfg,
                    post_cfg=post_cfg,
                    target=target_I,
                    loss_mode=_lm,
                    vi=4.0,
                ),
                cl,
            )
            rel = _rel_grad_err(res["grad_R"], fd)
            self.assertLess(rel, 1e-7, msg=f"loss_mode={lmode}, rel={rel:.3e}")

    def test_compute_parameter_gradients_v0_imfp_u2_s02(self) -> None:
        u2_0 = 0.0085
        cl = _make_asymmetric_cu_cluster(temperature_K=300.0, u2_3d_A2=u2_0, near_surface_atom=True)
        theta, phi = _make_detector_grid(12)
        energy = 135.0
        phases, tmat = _prepare_tmat_for_cluster(cl, energy, thermal_tmatrix=True)
        imfp_0 = float(tmat["imfp_A"][0])

        solv_lu = kp.SolverConfig(method="dense_lu", precision="fp64", tol=1e-12)
        solv_fg = kp.SolverConfig(method="fgmres_p3_ord2", precision="fp64", tol=1e-10)
        prop_cfg = kp.PropagatorConfig(mode="pair_rtr", enable_cdw_edges=False)
        post_cfg = kp.PostConfig(
            farfield_dw=True,
            farfield_dw_correlated=False,
            cone_sigma_deg=3.0,
            z_surf_softplus_tau_A=0.25,
        )

        # Target scaled to match intensity magnitude so weighted L2 loss has clean gradients
        base_out = kp.compute_adjoint_gradients(
            cl,
            energy,
            theta,
            phi,
            solver_config=solv_lu,
            propagator_config=prop_cfg,
            post_config=post_cfg,
            tmat=tmat,
        )
        i_scale = max(float(np.mean(base_out["intensity"])), 1e-12)
        target_I = base_out["intensity"] * 0.90 + 0.05 * i_scale

        pgrad_lu = kp.compute_parameter_gradients(
            cl,
            energy,
            theta,
            phi,
            solver_config=solv_lu,
            propagator_config=prop_cfg,
            post_config=post_cfg,
            target_intensity=target_I,
            tmat=tmat,
        )
        pgrad_fg = kp.compute_parameter_gradients(
            cl,
            energy,
            theta,
            phi,
            solver_config=solv_fg,
            propagator_config=prop_cfg,
            post_config=post_cfg,
            target_intensity=target_I,
            tmat=tmat,
        )
        for key in ("loss", "grad_V0", "grad_imfp", "grad_u2", "grad_s02"):
            self.assertAlmostEqual(float(pgrad_fg[key]), float(pgrad_lu[key]), places=10)

        HBAR2_2ME = 3.80998212082942
        kr_0 = float(np.real(tmat["k_tilde"][0]))
        ki_0 = float(np.imag(tmat["k_tilde"][0]))
        v0_0 = float(tmat["v0_per_energy_eV"][0]) if "v0_per_energy_eV" in tmat else float(cl.V0_eV)

        def eval_tmat_loss(
            cl_in: kp.Cluster,
            tm_in: dict,
            loss_mode: str = "auto",
            p_cfg: kp.PropagatorConfig = prop_cfg,
        ) -> float:
            return float(
                kp.compute_parameter_gradients(
                    cl_in,
                    energy,
                    theta,
                    phi,
                    solver_config=solv_lu,
                    propagator_config=p_cfg,
                    post_config=post_cfg,
                    target_intensity=target_I,
                    tmat=tm_in,
                    loss_mode=loss_mode,
                    vi=4.0,
                    axis="angle",
                )["loss"]
            )

        # 1) grad_V0 FD (holding t_thermal fixed, varying V0 and k_r = sqrt(k_r0^2 + dV0 / HBAR2_2ME))
        h_v0 = 1e-4
        tm_vp = _clone_tmat(tmat)
        tm_vm = _clone_tmat(tmat)
        tm_vp["v0_eV"] = v0_0 + h_v0
        tm_vm["v0_eV"] = v0_0 - h_v0
        tm_vp["v0_per_energy_eV"] = np.array([v0_0 + h_v0], dtype=np.float64)
        tm_vm["v0_per_energy_eV"] = np.array([v0_0 - h_v0], dtype=np.float64)
        tm_vp["k_tilde"] = np.array(
            [complex(math.sqrt(kr_0**2 + h_v0 / HBAR2_2ME), ki_0)], dtype=np.complex128
        )
        tm_vm["k_tilde"] = np.array(
            [complex(math.sqrt(kr_0**2 - h_v0 / HBAR2_2ME), ki_0)], dtype=np.complex128
        )
        fd_v0 = (eval_tmat_loss(cl, tm_vp) - eval_tmat_loss(cl, tm_vm)) / (2.0 * h_v0)
        self.assertLess(_rel_grad_err(np.array([pgrad_lu["grad_V0"]]), np.array([fd_v0])), 1e-7)

        # 2) grad_imfp FD (varying imfp_A and k_i = 1 / (2 * imfp_A))
        h_lam = 1e-4
        tm_lp = _clone_tmat(tmat)
        tm_lm = _clone_tmat(tmat)
        tm_lp["imfp_A"] = np.array([imfp_0 + h_lam], dtype=np.float64)
        tm_lm["imfp_A"] = np.array([imfp_0 - h_lam], dtype=np.float64)
        tm_lp["k_tilde"] = np.array([complex(kr_0, 1.0 / (2.0 * (imfp_0 + h_lam)))], dtype=np.complex128)
        tm_lm["k_tilde"] = np.array([complex(kr_0, 1.0 / (2.0 * (imfp_0 - h_lam)))], dtype=np.complex128)
        fd_imfp = (eval_tmat_loss(cl, tm_lp) - eval_tmat_loss(cl, tm_lm)) / (2.0 * h_lam)
        self.assertLess(_rel_grad_err(np.array([pgrad_lu["grad_imfp"]]), np.array([fd_imfp])), 1e-7)

        # 3) grad_u2 FD (varying Species.u2_3d_A2 and recomputing Brouder thermal T-matrix at fixed k_tilde)
        h_u2 = 1e-6
        cl_up = _make_asymmetric_cu_cluster(temperature_K=300.0, u2_3d_A2=u2_0 + h_u2, near_surface_atom=True)
        cl_um = _make_asymmetric_cu_cluster(temperature_K=300.0, u2_3d_A2=u2_0 - h_u2, near_surface_atom=True)
        pot_d = kp.PotentialConfig(l_max=cl.l_max).to_c_dict()
        tm_up = kp._C.compute_tmatrix(phases, cl_up.to_c_dict(), pot_d, 300.0, True)
        tm_um = kp._C.compute_tmatrix(phases, cl_um.to_c_dict(), pot_d, 300.0, True)
        fd_u2 = (eval_tmat_loss(cl_up, tm_up) - eval_tmat_loss(cl_um, tm_um)) / (2.0 * h_u2)
        self.assertLess(_rel_grad_err(np.array([pgrad_lu["grad_u2"]]), np.array([fd_u2])), 1e-7)

        # 4) grad_s02 FD (scaling radial_dipole_{minus,plus} by sqrt(1 +/- h) so I ~ S0^2)
        h_s = 1e-5
        tm_sp = _clone_tmat(tmat)
        tm_sm = _clone_tmat(tmat)
        for key in ("radial_dipole_minus", "radial_dipole_plus"):
            if key in tm_sp and np.asarray(tm_sp[key]).size > 0:
                tm_sp[key] = np.asarray(tm_sp[key], dtype=np.complex128) * math.sqrt(1.0 + h_s)
                tm_sm[key] = np.asarray(tm_sm[key], dtype=np.complex128) * math.sqrt(1.0 - h_s)
        fd_s02 = (eval_tmat_loss(cl, tm_sp) - eval_tmat_loss(cl, tm_sm)) / (2.0 * h_s)
        self.assertLess(_rel_grad_err(np.array([pgrad_lu["grad_s02"]]), np.array([fd_s02])), 1e-7)

        # 5) loss_mode="pendry_rp" end-to-end parameter gradient parity
        pgrad_rp = kp.compute_parameter_gradients(
            cl,
            energy,
            theta,
            phi,
            solver_config=solv_fg,
            propagator_config=prop_cfg,
            post_config=post_cfg,
            target_intensity=target_I,
            tmat=tmat,
            loss_mode="pendry_rp",
            vi=4.0,
            axis="angle",
        )
        fd_v0_rp = (
            eval_tmat_loss(cl, tm_vp, loss_mode="pendry_rp")
            - eval_tmat_loss(cl, tm_vm, loss_mode="pendry_rp")
        ) / (2.0 * h_v0)
        self.assertLess(_rel_grad_err(np.array([pgrad_rp["grad_V0"]]), np.array([fd_v0_rp])), 1e-7)

        # 6) enable_cdw_edges=True parameter gradient parity (dw_cdw/dk_r contribution to grad_V0 and grad_imfp)
        prop_cdw = kp.PropagatorConfig(mode="pair_rtr", enable_cdw_edges=True, cdw_damping_scale=1.0)
        pgrad_cdw = kp.compute_parameter_gradients(
            cl,
            energy,
            theta,
            phi,
            solver_config=solv_lu,
            propagator_config=prop_cdw,
            post_config=post_cfg,
            target_intensity=target_I,
            tmat=tmat,
        )
        self.assertLess(
            _rel_grad_err(
                np.array([pgrad_cdw["grad_imfp"]]),
                np.array(
                    [
                        (
                            eval_tmat_loss(cl, tm_lp, p_cfg=prop_cdw)
                            - eval_tmat_loss(cl, tm_lm, p_cfg=prop_cdw)
                        )
                        / (2.0 * h_lam)
                    ]
                ),
            ),
            1e-7,
        )
        h_v0_cdw = 5e-3  # larger h avoids fp32 taper_weights quantization floor
        tm_vp2, tm_vm2 = _clone_tmat(tmat), _clone_tmat(tmat)
        tm_vp2["v0_eV"], tm_vm2["v0_eV"] = v0_0 + h_v0_cdw, v0_0 - h_v0_cdw
        tm_vp2["v0_per_energy_eV"] = np.array([v0_0 + h_v0_cdw], dtype=np.float64)
        tm_vm2["v0_per_energy_eV"] = np.array([v0_0 - h_v0_cdw], dtype=np.float64)
        tm_vp2["k_tilde"] = np.array(
            [complex(math.sqrt(kr_0**2 + h_v0_cdw / HBAR2_2ME), ki_0)], dtype=np.complex128
        )
        tm_vm2["k_tilde"] = np.array(
            [complex(math.sqrt(kr_0**2 - h_v0_cdw / HBAR2_2ME), ki_0)], dtype=np.complex128
        )
        self.assertLess(
            _rel_grad_err(
                np.array([pgrad_cdw["grad_V0"]]),
                np.array(
                    [
                        (
                            eval_tmat_loss(cl, tm_vp2, p_cfg=prop_cdw)
                            - eval_tmat_loss(cl, tm_vm2, p_cfg=prop_cdw)
                        )
                        / (2.0 * h_v0_cdw)
                    ]
                ),
            ),
            2e-6,
        )


if __name__ == "__main__":
    unittest.main()
