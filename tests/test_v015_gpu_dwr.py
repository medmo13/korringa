"""Unit, physics, and CUDA-gated tests for korringa v0.1.5 (LinearOperator, DWR, lattice dedup, GPU)."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_DIR = _REPO_ROOT / "python"
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import korringa as kp
from korringa.config import KORRINGA_CONFIG_SCHEMA, KorringaConfig

_HAS_SCIPY = importlib.util.find_spec("scipy") is not None


def _cuda_available() -> bool:
    if not kp.is_compiled():
        return False
    try:
        return bool(kp.gpu_info().get("cuda_available", False))
    except Exception:
        return False


class TestImportAndConfigV015(unittest.TestCase):
    def test_import_korringa_strictly_numpy_only_no_scipy(self) -> None:
        code = (
            f"import sys; sys.path.insert(0, {str(_PY_DIR)!r}); "
            "import korringa as kp; "
            "forbidden = [m for m in ('scipy', 'ase', 'h5py', 'matplotlib', 'nanobind', "
            "'torch', 'jax', 'lmfit', 'cma', 'pymatgen', 'taris') if m in sys.modules]; "
            "assert not forbidden, f'Forbidden modules imported on import korringa: {forbidden}'; "
            "assert 'Propagator' in kp.__all__ and 'build_propagator' in kp.__all__ "
            "and 'trim_workspace_pool' in kp.__all__"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    @unittest.skipUnless(kp.is_compiled() and _HAS_SCIPY, "Requires compiled _korringa and scipy")
    def test_scipy_imported_only_on_as_linear_operator(self) -> None:
        code = "\n".join(
            [
                f"import sys; sys.path.insert(0, {str(_PY_DIR)!r})",
                "import numpy as np",
                "import korringa as kp",
                "assert 'scipy' not in sys.modules",
                "cl = kp.cu_111(radius=3.8, l_max=3, emitter_depth_layers=1)",
                "prop = kp.build_propagator(cl, 150.0)",
                "x = np.ones(prop.n_dim, dtype=np.complex128)",
                "y = prop.apply_g0(x)",
                "assert y.shape == (prop.n_dim,)",
                "assert 'scipy' not in sys.modules, 'scipy must not be imported before as_linear_operator()'",
                "op = prop.as_linear_operator()",
                "assert 'scipy' in sys.modules",
                "assert op.shape == (prop.n_dim, prop.n_dim)",
            ]
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_config_v015_schema_backward_compat_and_validation(self) -> None:
        self.assertEqual(KORRINGA_CONFIG_SCHEMA, f"korringa.config/v{kp.__version__}")

        # Backward compatibility with v0.1.4 and v0.1.5 schema_version
        for old_schema in ("korringa.config/v0.1.4", "korringa.config/v0.1.5"):
            cfg_old = KorringaConfig.from_dict({"schema_version": old_schema})
            self.assertEqual(cfg_old.schema_version, old_schema)

        cfg = KorringaConfig(
            propagator=kp.PropagatorConfig(mode="shell_gemm", lattice_spacing_A=1.8075),
            solver=kp.SolverConfig(compute_dwr_bound=True),
        )
        cfg.validate()
        rt = KorringaConfig.from_json(cfg.to_json())
        self.assertEqual(rt, cfg)
        self.assertAlmostEqual(rt.propagator.lattice_spacing_A, 1.8075)
        self.assertTrue(rt.solver.compute_dwr_bound)

        for bad_patch in (
            {"propagator": {"lattice_spacing_A": -0.1}},
            {"propagator": {"lattice_spacing_A": float("nan")}},
            {"propagator": {"lattice_spacing_A": True}},
            {"solver": {"compute_dwr_bound": "yes"}},
            {"solver": {"compute_dwr_bound": 1}},
        ):
            with self.assertRaises(ValueError):
                KorringaConfig.from_dict(bad_patch)


@unittest.skipUnless(kp.is_compiled(), "Requires compiled _korringa C++/CUDA extension")
class TestPropagatorAndLinearOperator(unittest.TestCase):
    def setUp(self) -> None:
        self.cluster = kp.cu_111(radius=4.2, core_level="1s", l_max=4, emitter_depth_layers=1)
        self.energy_eV = 160.0

    def test_build_propagator_and_simulation_build_propagator(self) -> None:
        prop = kp.build_propagator(self.cluster, self.energy_eV)
        self.assertEqual(prop.n_atoms, self.cluster.n_atoms)
        self.assertEqual(prop.n_dim, self.cluster.n_atoms * (4 + 1) ** 2)
        self.assertAlmostEqual(prop.energy_ext_eV, self.energy_eV)

        rng = np.random.default_rng(42)
        x1 = rng.standard_normal(prop.n_dim) + 1j * rng.standard_normal(prop.n_dim)
        x2 = rng.standard_normal((prop.n_dim, 3)) + 1j * rng.standard_normal((prop.n_dim, 3))
        y1 = prop.apply_g0(x1)
        y2 = prop.apply_g0(x2)
        self.assertEqual(y1.shape, (prop.n_dim,))
        self.assertEqual(y1.dtype, np.complex128)
        self.assertEqual(y2.shape, (prop.n_dim, 3))

        sim = kp.Simulation(self.cluster)
        prop_sim = sim.build_propagator(energy_idx=0, energy_ext_eV=self.energy_eV)
        self.assertEqual(prop_sim.n_dim, prop.n_dim)
        np.testing.assert_allclose(prop_sim.apply_g0(x1), y1, rtol=1e-13, atol=1e-14)

        # Default Simulation.build_propagator(energy_idx=0) smoke check
        prop_def = sim.build_propagator(0)
        self.assertEqual(prop_def.n_dim, prop.n_dim)

    @unittest.skipUnless(_HAS_SCIPY, "Requires scipy")
    def test_as_linear_operator_adjoint_and_gmres_parity(self) -> None:
        from scipy.sparse.linalg import gmres

        prop = kp.build_propagator(self.cluster, self.energy_eV)
        n = prop.n_dim
        rng = np.random.default_rng(1234)
        x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        y = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        X_mat = rng.standard_normal((n, 4)) + 1j * rng.standard_normal((n, 4))
        Y_mat = rng.standard_normal((n, 4)) + 1j * rng.standard_normal((n, 4))

        for include_t, form in (
            (True, "forward"),
            (True, "reciprocity"),
            (False, "forward"),
        ):
            op = prop.as_linear_operator(0, include_t=include_t, formulation=form)
            self.assertEqual(op.shape, (n, n))
            self.assertEqual(op.dtype, np.complex128)

            ax = op.matvec(x)
            ahy = op.rmatvec(y)
            lhs = np.vdot(y, ax)
            rhs = np.vdot(ahy, x)
            self.assertLess(abs(lhs - rhs) / max(1.0, abs(lhs)), 1e-12)

            AX = op.matmat(X_mat)
            AHY = op.rmatmat(Y_mat)
            for col in range(4):
                np.testing.assert_allclose(AX[:, col], op.matvec(X_mat[:, col]), rtol=1e-13, atol=1e-14)
                np.testing.assert_allclose(AHY[:, col], op.rmatvec(Y_mat[:, col]), rtol=1e-13, atol=1e-14)

        # Solve (I - T G^0) C = C^0 via SciPy GMRES and verify parity with DenseLU < 1e-10
        c_mod = kp._require_extension()
        cl_dict = self.cluster.to_c_dict()
        init_d = self.cluster.emitter.to_c_dict()
        C0 = np.asarray(
            c_mod.build_initial_state_rhs(cl_dict, init_d, prop.atom_lmax, prop.atom_offset, prop.tmat, 0),
            dtype=np.complex128,
        )
        A_op = prop.as_linear_operator(0, include_t=True, formulation="forward")
        C_gmres = np.zeros_like(C0)
        for col in range(C0.shape[1]):
            sol_col, info = gmres(A_op, C0[:, col], rtol=1e-12, atol=1e-14, maxiter=200)
            self.assertEqual(info, 0)
            C_gmres[:, col] = sol_col

        sol_ref = c_mod.run_solver(
            cl_dict,
            init_d,
            prop.tmat,
            0,
            prop.plan,
            kp.SolverConfig(method="dense_lu", precision="fp64", device="cpu").to_c_dict(),
        )
        C_ref = np.asarray(sol_ref["C_total"], dtype=np.complex128)
        rel_sol = np.linalg.norm(C_gmres - C_ref) / max(1e-30, np.linalg.norm(C_ref))
        self.assertLess(rel_sol, 1e-10)

        # Also check resulting far-field intensity parity against Simulation DenseLU
        th = np.linspace(0.0, 75.0, 16)
        ph = np.zeros_like(th)
        post_res = c_mod.run_post(
            cl_dict,
            init_d,
            prop.tmat,
            0,
            np.ascontiguousarray(C_gmres),
            {"theta_ext_deg": th, "phi_ext_deg": ph},
            kp.PostConfig(device="cpu").to_c_dict(),
            prop.atom_lmax,
            prop.atom_offset,
            np.ascontiguousarray(C0),
        )
        sim_ref = kp.Simulation(
            self.cluster,
            solver_config=kp.SolverConfig(method="dense_lu", precision="fp64", device="cpu"),
            post_config=kp.PostConfig(device="cpu"),
        ).run([self.energy_eV], th, ph)
        rel_int = np.max(
            np.abs(np.asarray(post_res["intensity"]) - sim_ref.intensity.ravel())
            / np.maximum(1e-30, np.abs(sim_ref.intensity.ravel()))
        )
        self.assertLess(rel_int, 1e-10)


@unittest.skipUnless(kp.is_compiled(), "Requires compiled _korringa C++/CUDA extension")
class TestDwrAndLatticeDedup(unittest.TestCase):
    def test_dwr_bound_populates_and_bounds_true_functional_error(self) -> None:
        cl = kp.cu_111(radius=4.5, core_level="1s", l_max=4, emitter_depth_layers=1)
        th = np.linspace(0.0, 70.0, 12)
        ph = np.zeros_like(th)

        res_off = kp.Simulation(
            cl,
            solver_config=kp.SolverConfig(
                method="fgmres_p3_ord2",
                tol=0.2,
                gmres_restart=1,
                max_iters=1,
                device="cpu",
                compute_dwr_bound=False,
            ),
            post_config=kp.PostConfig(device="cpu"),
        ).run([95.0], th, ph)
        self.assertEqual(res_off.dwr_functional_bound, 0.0)

        res_on = kp.Simulation(
            cl,
            solver_config=kp.SolverConfig(
                method="fgmres_p3_ord2",
                tol=0.2,
                gmres_restart=1,
                max_iters=1,
                device="cpu",
                compute_dwr_bound=True,
            ),
            post_config=kp.PostConfig(device="cpu"),
        ).run([95.0], th, ph)
        self.assertIsNotNone(res_on.dwr_functional_bound)
        self.assertGreater(res_on.dwr_functional_bound, 0.0)
        self.assertEqual(res_on.dwr_functional_bound, res_on.certificate.dwr_functional_bound)

        # Direct solver-level check: |F(X_exact) - F(X_hat)| <= dwr_functional_bound (exact |z^* r|)
        prop = kp.build_propagator(cl, 95.0)
        c_mod = kp._require_extension()
        cl_dict = cl.to_c_dict()
        init_d = cl.emitter.to_c_dict()
        sol_ref = c_mod.run_solver(
            cl_dict,
            init_d,
            prop.tmat,
            0,
            prop.plan,
            kp.SolverConfig(method="dense_lu", precision="fp64", device="cpu").to_c_dict(),
        )
        sol_dwr = c_mod.run_solver(
            cl_dict,
            init_d,
            prop.tmat,
            0,
            prop.plan,
            kp.SolverConfig(
                method="fgmres_p3_ord2",
                tol=0.2,
                gmres_restart=1,
                max_iters=1,
                device="cpu",
                compute_dwr_bound=True,
            ).to_c_dict(),
        )
        dwr_bound = float(sol_dwr["certificate"]["dwr_functional_bound"])
        self.assertGreater(dwr_bound, 1e-8)

        B = np.asarray(sol_ref["C_direct"], dtype=np.complex128)
        X_ref = np.asarray(sol_ref["C_total"], dtype=np.complex128)
        X_hat = np.asarray(sol_dwr["C_total"], dtype=np.complex128)
        b_norm = float(np.linalg.norm(B))
        D = B / b_norm
        true_func_err = float(abs(np.vdot(D, (X_ref - X_hat) / b_norm)))
        self.assertLessEqual(true_func_err, dwr_bound + 1e-12)
        self.assertAlmostEqual(true_func_err, dwr_bound, places=8)

    def test_lattice_spacing_dedup_cu001_and_cu111_parity(self) -> None:
        th = np.linspace(0.0, 75.0, 16)
        ph = np.linspace(0.0, 180.0, 16)

        # Cu(001): FCC half-cell spacing a/2 = 1.8075 A puts every atom on integer lattice coordinates
        cl_001 = kp.cu_001(radius=5.4, core_level="3p", l_max=4, emitter_depth_layers=1)
        a_lat_001 = 3.615 / 2.0

        kp._require_extension()
        prop_ref = kp.build_propagator(
            cl_001,
            180.0,
            propagator_config=kp.PropagatorConfig(mode="shell_gemm", lattice_spacing_A=0.0, device="cpu"),
        )
        prop_lat = kp.build_propagator(
            cl_001,
            180.0,
            propagator_config=kp.PropagatorConfig(
                mode="shell_gemm", lattice_spacing_A=a_lat_001, device="cpu"
            ),
        )
        self.assertAlmostEqual(float(prop_lat.plan["lattice_spacing_A"]), a_lat_001)
        self.assertLessEqual(prop_lat.n_bond_shells, prop_ref.n_bond_shells)

        res_001_ref = kp.Simulation(
            cl_001,
            propagator_config=kp.PropagatorConfig(mode="pair_rtr", lattice_spacing_A=0.0, device="cpu"),
            solver_config=kp.SolverConfig(method="dense_lu", precision="fp64", device="cpu"),
            post_config=kp.PostConfig(device="cpu"),
        ).run([180.0], th, ph)
        res_001_lat = kp.Simulation(
            cl_001,
            propagator_config=kp.PropagatorConfig(
                mode="shell_gemm", lattice_spacing_A=a_lat_001, device="cpu"
            ),
            solver_config=kp.SolverConfig(method="dense_lu", precision="fp64", device="cpu"),
            post_config=kp.PostConfig(device="cpu"),
        ).run([180.0], th, ph)
        rel_001 = float(
            np.max(
                np.abs(res_001_lat.intensity - res_001_ref.intensity)
                / np.maximum(1e-30, np.abs(res_001_ref.intensity))
            )
        )
        self.assertLess(rel_001, 1e-12)

        # Cu(111): parity < 1e-12 (graceful fallback if non-integer cubic projection)
        cl_111 = kp.cu_111(radius=5.2, core_level="3p", l_max=4, emitter_depth_layers=1)
        res_111_ref = kp.Simulation(
            cl_111,
            propagator_config=kp.PropagatorConfig(mode="pair_rtr", lattice_spacing_A=0.0, device="cpu"),
            solver_config=kp.SolverConfig(method="dense_lu", precision="fp64", device="cpu"),
            post_config=kp.PostConfig(device="cpu"),
        ).run([180.0], th, ph)
        res_111_lat = kp.Simulation(
            cl_111,
            propagator_config=kp.PropagatorConfig(
                mode="shell_gemm", lattice_spacing_A=3.615 / math.sqrt(2.0), device="cpu"
            ),
            solver_config=kp.SolverConfig(method="dense_lu", precision="fp64", device="cpu"),
            post_config=kp.PostConfig(device="cpu"),
        ).run([180.0], th, ph)
        rel_111 = float(
            np.max(
                np.abs(res_111_lat.intensity - res_111_ref.intensity)
                / np.maximum(1e-30, np.abs(res_111_ref.intensity))
            )
        )
        self.assertLess(rel_111, 1e-12)

    def test_trim_workspace_pool_cpu_smoke(self) -> None:
        kp.trim_workspace_pool()


@unittest.skipUnless(_cuda_available(), "Requires CUDA-enabled _korringa build and accessible GPU")
class TestCudaV015Columns6AndTiledFarField(unittest.TestCase):
    def test_trim_workspace_pool_vram_release_and_reuse(self) -> None:
        cl = kp.cu_111(radius=5.2, core_level="3p", l_max=5, emitter_depth_layers=1)
        th = np.linspace(0.0, 75.0, 20)
        ph = np.zeros_like(th)
        res1 = kp.Simulation(
            cl,
            solver_config=kp.SolverConfig(method="fgmres_p3_ord2", device="gpu", tol=1e-6),
            post_config=kp.PostConfig(device="gpu"),
        ).run([180.0], th, ph)
        self.assertEqual(res1.device_used.lower(), "gpu")

        ref1 = kp.Simulation(
            cl,
            solver_config=kp.SolverConfig(method="dense_lu", precision="fp64", device="gpu"),
            post_config=kp.PostConfig(device="gpu"),
        ).run([180.0], th, ph)
        self.assertEqual(ref1.device_used.lower(), "gpu")

        info_before = kp.gpu_info()
        kp.trim_workspace_pool()
        info_after = kp.gpu_info()
        self.assertGreaterEqual(info_after["vram_free_mib"], info_before["vram_free_mib"] - 1.0)
        self.assertLessEqual(info_after["vram_used_mib"], info_before["vram_used_mib"] + 1.0)

        # Ensure subsequent GPU execution succeeds cleanly after pool trim
        res2 = kp.Simulation(
            cl,
            solver_config=kp.SolverConfig(method="fgmres_p3_ord2", device="gpu", tol=1e-6),
            post_config=kp.PostConfig(device="gpu"),
        ).run([180.0], th, ph)
        np.testing.assert_allclose(res2.intensity, res1.intensity, rtol=5e-6, atol=1e-12)

        ref2 = kp.Simulation(
            cl,
            solver_config=kp.SolverConfig(method="dense_lu", precision="fp64", device="gpu"),
            post_config=kp.PostConfig(device="gpu"),
        ).run([180.0], th, ph)
        np.testing.assert_allclose(ref2.intensity, ref1.intensity, rtol=1e-12, atol=1e-14)

    def test_columns6_grouped_gpu_solve_and_apply_g0_parity(self) -> None:
        for core_level in ("2p", "3p"):
            cl = kp.cu_111(radius=5.2, core_level=core_level, l_max=5, emitter_depth_layers=1)
            self.assertEqual(cl.emitter.q_rhs, 6)
            th = np.linspace(0.0, 75.0, 21)
            ph = np.linspace(0.0, 360.0, 21, endpoint=False)

            res_cpu = kp.Simulation(
                cl,
                solver_config=kp.SolverConfig(
                    method="dense_lu", precision="fp64", device="cpu", formulation="forward"
                ),
                post_config=kp.PostConfig(device="cpu"),
            ).run([180.0], th, ph)

            res_gpu = kp.Simulation(
                cl,
                solver_config=kp.SolverConfig(
                    method="fgmres_p3_ord2",
                    precision="mixed",
                    tol=1e-11,
                    max_iters=150,
                    device="gpu",
                    formulation="forward",
                ),
                post_config=kp.PostConfig(device="gpu"),
            ).run([180.0], th, ph)

            self.assertEqual(res_gpu.device_used.lower(), "gpu")
            rel_err = float(
                np.max(
                    np.abs(res_gpu.intensity - res_cpu.intensity)
                    / np.maximum(1e-30, np.abs(res_cpu.intensity))
                )
            )
            self.assertLess(rel_err, 1e-10, msg=f"Columns=6 ({core_level}) GPU vs CPU rel_err={rel_err}")

        # Also verify apply_g0 GPU vs CPU parity
        prop = kp.build_propagator(kp.cu_111(radius=4.5, core_level="3p", l_max=4), 180.0)
        rng = np.random.default_rng(7)
        X6 = rng.standard_normal((prop.n_dim, 6)) + 1j * rng.standard_normal((prop.n_dim, 6))
        Y_cpu = prop.apply_g0(X6, device="cpu")
        Y_gpu = prop.apply_g0(X6, device="gpu")
        np.testing.assert_allclose(Y_gpu, Y_cpu, rtol=1e-13, atol=1e-14)

    def test_4096_angle_tiled_farfield_projection_parity(self) -> None:
        cl = kp.cu_111(radius=4.8, core_level="3p", l_max=5, emitter_depth_layers=1)
        th_1d = np.linspace(0.0, 80.0, 64)
        ph_1d = np.linspace(0.0, 360.0, 64, endpoint=False)
        th_g, ph_g = np.meshgrid(th_1d, ph_1d, indexing="ij")
        self.assertEqual(th_g.size, 4096)

        prop = kp.build_propagator(cl, 200.0)
        c_mod = kp._require_extension()
        cl_dict = cl.to_c_dict()
        init_d = cl.emitter.to_c_dict()
        sol = c_mod.run_solver(
            cl_dict,
            init_d,
            prop.tmat,
            0,
            prop.plan,
            kp.SolverConfig(method="dense_lu", precision="fp64", device="cpu").to_c_dict(),
        )
        grid = {"theta_ext_deg": th_g.ravel(), "phi_ext_deg": ph_g.ravel()}

        post_cpu = c_mod.run_post(
            cl_dict,
            init_d,
            prop.tmat,
            0,
            sol,
            grid,
            kp.PostConfig(device="cpu").to_c_dict(),
            prop.atom_lmax,
            prop.atom_offset,
        )
        post_gpu = c_mod.run_post(
            cl_dict,
            init_d,
            prop.tmat,
            0,
            sol,
            grid,
            kp.PostConfig(device="gpu").to_c_dict(),
            prop.atom_lmax,
            prop.atom_offset,
        )
        I_cpu = np.asarray(post_cpu["intensity"], dtype=np.float64)
        I_gpu = np.asarray(post_gpu["intensity"], dtype=np.float64)
        rel_ff = float(np.max(np.abs(I_gpu - I_cpu) / np.maximum(1e-30, np.abs(I_cpu))))
        self.assertLess(rel_ff, 1e-14, msg=f"4096-angle far-field GPU vs CPU rel_err={rel_ff}")


@unittest.skipUnless(kp.is_compiled(), "Requires compiled _korringa C++/CUDA extension")
class TestSubnormalAndMixedRhsV015(unittest.TestCase):
    def test_cpu_cbs_and_dense_lu_mixed_handle_subnormal_and_mixed_rhs(self) -> None:
        cl = kp.cu_111(radius=5.0, core_level="1s", l_max=4, emitter_depth_layers=1)
        prop = kp.build_propagator(cl, 180.0)
        c_mod = kp._require_extension()
        cl_dict = cl.to_c_dict()
        n_dim = prop.n_dim

        rng = np.random.default_rng(77)
        base = (rng.standard_normal(n_dim) + 1j * rng.standard_normal(n_dim)) / math.sqrt(n_dim)
        P_unit = np.ascontiguousarray(base[:, None], dtype=np.complex128)
        x_unit = np.asarray(
            c_mod.run_reciprocity_solver(
                cl_dict,
                prop.tmat,
                0,
                prop.plan,
                P_unit,
                kp.SolverConfig(method="dense_lu", precision="fp64", device="cpu").to_c_dict(),
            )["C_total"],
            dtype=np.complex128,
        )[:, 0]

        P_sub = np.ascontiguousarray((base * 1e-310)[:, None], dtype=np.complex128)
        P_mix = np.ascontiguousarray(
            np.column_stack([base * 1e-310, np.zeros(n_dim, dtype=np.complex128), base * 1e150]),
            dtype=np.complex128,
        )
        ref0 = x_unit * 1e-310
        ref2 = x_unit * 1e150

        for meth in ("fgmres_p3_ord2", "cbs", "dense_lu"):
            for tag, P_rhs in (("sub_1e-310", P_sub), ("mixed_3col", P_mix)):
                with self.subTest(method=meth, rhs=tag):
                    sol = c_mod.run_reciprocity_solver(
                        cl_dict,
                        prop.tmat,
                        0,
                        prop.plan,
                        P_rhs,
                        kp.SolverConfig(
                            method=meth, precision="mixed", tol=1e-9, max_iters=150, device="cpu"
                        ).to_c_dict(),
                    )
                    X = np.asarray(sol["C_total"], dtype=np.complex128)
                    self.assertTrue(np.all(np.isfinite(X)))
                    err0 = float(np.max(np.abs(X[:, 0] - ref0)) / max(1e-320, float(np.max(np.abs(ref0)))))
                    self.assertLess(err0, 1e-7, msg=f"CPU {meth} {tag} col0 rel_err={err0}")
                    if tag == "mixed_3col":
                        self.assertTrue(np.all(X[:, 1] == 0.0))
                        err2 = float(
                            np.max(np.abs(X[:, 2] - ref2)) / max(1e-320, float(np.max(np.abs(ref2))))
                        )
                        self.assertLess(err2, 1e-7, msg=f"CPU {meth} {tag} col2 rel_err={err2}")


if __name__ == "__main__":
    unittest.main()
