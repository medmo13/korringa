"""Unit, physics, symmetry, CBS, COCG, and CUDA-gated tests for korringa v0.1.6."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_DIR = _REPO_ROOT / "python"
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import korringa as kp
from korringa import metrics
from korringa.config import KORRINGA_CONFIG_SCHEMA, KorringaConfig


def _cuda_available() -> bool:
    if not kp.is_compiled():
        return False
    try:
        return bool(kp.gpu_info().get("cuda_available", False))
    except Exception:
        return False


def _find_taris_python() -> Path | None:
    env_p = os.environ.get("TARIS_PYTHON")
    if env_p:
        p = Path(env_p)
        if p.is_dir():
            return p
    default_p = Path(__file__).resolve().parents[1] / "extern" / "taris" / "python"
    if default_p.is_dir():
        return default_p
    return None


def _rel_err(a: np.ndarray, b: np.ndarray) -> float:
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a_arr - b_arr) / np.maximum(1e-30, np.abs(b_arr))))


def _cmake_project_version() -> str:
    txt = (_REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    m = re.search(r"project\s*\(\s*korringa\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)", txt)
    if not m:
        raise AssertionError("Could not parse project(korringa VERSION ...) from CMakeLists.txt")
    return m.group(1)


class TestImportAndConfigV016(unittest.TestCase):
    def test_import_korringa_strictly_numpy_only_and_v016_exports(self) -> None:
        cmake_ver = _cmake_project_version()
        code = (
            f"import sys; sys.path.insert(0, {str(_PY_DIR)!r}); "
            "import korringa as kp; "
            "forbidden = [m for m in ('scipy', 'ase', 'h5py', 'matplotlib', 'nanobind', "
            "'torch', 'jax', 'lmfit', 'cma', 'pymatgen', 'taris') if m in sys.modules]; "
            "assert not forbidden, f'Forbidden modules imported on import korringa: {forbidden}'; "
            f"assert kp.__version__ == {cmake_ver!r}; "
            "assert len(kp.__all__) >= 86; "
            "cfg = kp.SolverConfig(); "
            "assert cfg.enable_reflection_symmetry is False; "
            "assert cfg.cbs_use_osnabrugge_shift is True; "
            "assert cfg.cocg_block_atoms == 1"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_config_v016_schema_backward_compat_and_validation(self) -> None:
        cmake_ver = _cmake_project_version()
        self.assertEqual(kp.__version__, cmake_ver)
        self.assertEqual(KORRINGA_CONFIG_SCHEMA, f"korringa.config/v{kp.__version__}")

        for old_schema in (
            "korringa.config/v0.1.4",
            "korringa.config/v0.1.5",
            "korringa.config/v0.1.6",
            "korringa.config/v0.1.7",
            "korringa.config/v0.2.0",
            "korringa.config/v0.2.1",
            "korringa.config/v0.2.2",
            "korringa.config/v0.3.0",
            "korringa.config/v0.3.1",
            "korringa.config/v0.3.2",
        ):
            cfg_old = KorringaConfig.from_dict({"schema_version": old_schema})
            self.assertEqual(cfg_old.schema_version, old_schema)

        cfg = KorringaConfig(
            solver=kp.SolverConfig(
                method="cocg",
                enable_reflection_symmetry=True,
                cbs_use_osnabrugge_shift=False,
                cocg_block_atoms=2,
            )
        )
        cfg.validate()
        rt = KorringaConfig.from_json(cfg.to_json())
        self.assertEqual(rt, cfg)
        self.assertTrue(rt.solver.enable_reflection_symmetry)
        self.assertFalse(rt.solver.cbs_use_osnabrugge_shift)
        self.assertEqual(rt.solver.cocg_block_atoms, 2)

        for bad_patch in (
            {"solver": {"enable_reflection_symmetry": 1}},
            {"solver": {"enable_reflection_symmetry": "true"}},
            {"solver": {"cbs_use_osnabrugge_shift": 0}},
            {"solver": {"cbs_use_osnabrugge_shift": "no"}},
            {"solver": {"cocg_block_atoms": 0}},
            {"solver": {"cocg_block_atoms": -3}},
            {"solver": {"cocg_block_atoms": True}},
            {"solver": {"cocg_block_atoms": 2.5}},
            {"solver": {"cocg_block_atoms": "2"}},
        ):
            with self.assertRaises(ValueError):
                KorringaConfig.from_dict(bad_patch)


@unittest.skipUnless(kp.is_compiled(), "Requires compiled _korringa C++/CUDA extension")
class TestCbs35eVAndAutoGuardV016(unittest.TestCase):
    def setUp(self) -> None:
        # 25-atom Cu(111) cluster (r=4.2 A, depth=4.2 A => 25 atoms)
        self.cu25 = kp.cu_111(
            radius=4.2,
            depth=4.2,
            core_level="3p",
            l_max=5,
            emitter_depth_layers=1,
            V0_eV=10.5,
            temperature_K=300.0,
        )
        self.th = np.linspace(0.0, 75.0, 21)
        self.ph = np.zeros_like(self.th)

    def test_cbs_35ev_native_converges_and_auto_preserves_fgmres(self) -> None:
        res_lu = kp.Simulation(
            self.cu25,
            solver_config=kp.SolverConfig(
                formulation="forward",
                method="dense_lu",
                precision="fp64",
                device="cpu",
            ),
            post_config=kp.PostConfig(device="cpu"),
        ).run([35.0], self.th, self.ph)

        res_cbs = kp.Simulation(
            self.cu25,
            solver_config=kp.SolverConfig(
                formulation="forward",
                method="cbs",
                cbs_use_osnabrugge_shift=True,
                tol=1e-7,
                max_iters=250,
                device="cpu",
            ),
            post_config=kp.PostConfig(device="cpu"),
        ).run([35.0], self.th, self.ph)
        self.assertEqual(res_cbs.method_used, "CBS")
        self.assertLess(res_cbs.final_rel_residual, 1e-6)
        rp_cbs = metrics.pendry_r_factor(self.th, res_cbs.intensity, res_lu.intensity, vi=10.0)
        self.assertLess(rp_cbs, 1e-4, msg=f"Native Cu25 35 eV CBS vs DenseLU R_P={rp_cbs}")

        # Lock 7: Auto at 35 eV must NEVER pick CBS (picks FGMRES_P3_Ord2)
        res_auto = kp.Simulation(
            self.cu25,
            solver_config=kp.SolverConfig(formulation="forward", method="auto", device="cpu"),
            post_config=kp.PostConfig(device="cpu"),
        ).run([35.0], self.th, self.ph)
        self.assertNotEqual(res_auto.method_used, "CBS")
        self.assertEqual(res_auto.method_used, "FGMRES_P3_Ord2")

    @unittest.skipUnless(_cuda_available(), "Requires CUDA-enabled _korringa build and accessible GPU")
    def test_cbs_35ev_gpu_converges_and_auto_preserves_fgmres(self) -> None:
        res_lu = kp.Simulation(
            self.cu25,
            solver_config=kp.SolverConfig(
                formulation="forward",
                method="dense_lu",
                precision="fp64",
                device="cpu",
            ),
            post_config=kp.PostConfig(device="cpu"),
        ).run([35.0], self.th, self.ph)

        res_cbs_gpu = kp.Simulation(
            self.cu25,
            solver_config=kp.SolverConfig(
                formulation="forward",
                method="cbs",
                cbs_use_osnabrugge_shift=True,
                tol=1e-7,
                max_iters=250,
                device="gpu",
            ),
            post_config=kp.PostConfig(device="gpu"),
        ).run([35.0], self.th, self.ph)
        self.assertEqual(res_cbs_gpu.method_used, "CBS")
        rp_gpu = metrics.pendry_r_factor(self.th, res_cbs_gpu.intensity, res_lu.intensity, vi=10.0)
        self.assertLess(rp_gpu, 1e-4, msg=f"GPU Cu25 35 eV CBS vs DenseLU R_P={rp_gpu}")

        res_auto_gpu = kp.Simulation(
            self.cu25,
            solver_config=kp.SolverConfig(formulation="forward", method="auto", device="gpu"),
            post_config=kp.PostConfig(device="gpu"),
        ).run([35.0], self.th, self.ph)
        self.assertNotEqual(res_auto_gpu.method_used, "CBS")
        self.assertEqual(res_auto_gpu.method_used, "FGMRES_P3_Ord2")

    def test_cbs_35ev_live_taris_cu25(self) -> None:
        taris_py = _find_taris_python()
        if taris_py is None:
            self.skipTest("Taris python path not found (set TARIS_PYTHON)")

        added = str(taris_py) not in sys.path
        if added:
            sys.path.insert(0, str(taris_py))
        try:
            import taris  # type: ignore[import-not-found]

            tc = self.cu25.to_taris()
            calc = taris.Calculator(
                spectroscopy="PED",
                xc="hl",
                relativity="sr",
                lmax_mode="imposed",
                imposed_lmax=5,
            )
            t_res = calc.calculate(tc, kinetic_energy=[35.0], level="3p")
        finally:
            if added and str(taris_py) in sys.path:
                sys.path.remove(str(taris_py))

        res_lu = kp.Simulation(
            self.cu25,
            external_phases=t_res,
            solver_config=kp.SolverConfig(
                formulation="forward", method="dense_lu", precision="fp64", device="cpu"
            ),
            post_config=kp.PostConfig(device="cpu"),
        ).run([35.0], self.th, self.ph)

        res_cbs = kp.Simulation(
            self.cu25,
            external_phases=t_res,
            solver_config=kp.SolverConfig(
                formulation="forward",
                method="cbs",
                cbs_use_osnabrugge_shift=True,
                tol=1e-7,
                max_iters=250,
                device="cpu",
            ),
            post_config=kp.PostConfig(device="cpu"),
        ).run([35.0], self.th, self.ph)
        self.assertEqual(res_cbs.method_used, "CBS")
        rp = metrics.pendry_r_factor(self.th, res_cbs.intensity, res_lu.intensity, vi=10.0)
        self.assertLess(rp, 1e-4, msg=f"Live Taris Cu25 35 eV CBS vs DenseLU R_P={rp}")

        res_auto = kp.Simulation(
            self.cu25,
            external_phases=t_res,
            solver_config=kp.SolverConfig(formulation="forward", method="auto", device="cpu"),
            post_config=kp.PostConfig(device="cpu"),
        ).run([35.0], self.th, self.ph)
        self.assertNotEqual(res_auto.method_used, "CBS")
        self.assertEqual(res_auto.method_used, "FGMRES_P3_Ord2")


@unittest.skipUnless(kp.is_compiled(), "Requires compiled _korringa C++/CUDA extension")
class TestCocgAndReflection2DV016(unittest.TestCase):
    def setUp(self) -> None:
        # 37-atom Cu(001) has exact 2D (+/-1, +/-1) reflection symmetry
        self.cu001 = kp.cu_001(
            radius=5.4,
            depth=4.6,
            core_level="2p",
            l_max=4,
            emitter_depth_layers=1,
            V0_eV=10.5,
            temperature_K=300.0,
        )
        # 31-atom Cu(111) lacks 2D (+/-1, +/-1) reflection symmetry
        self.cu111 = kp.cu_111(
            radius=4.5,
            depth=4.2,
            core_level="2p",
            l_max=4,
            emitter_depth_layers=1,
            V0_eV=10.5,
            temperature_K=300.0,
        )
        self.th = np.array([5.0, 22.0, 41.0, 63.0], dtype=np.float64)
        self.ph = np.array([17.0, 73.0, 148.0, 289.0], dtype=np.float64)

    def test_cocg_vs_fgmres_matvecs_and_block_atoms_parity(self) -> None:
        res_lu = kp.Simulation(
            self.cu001,
            solver_config=kp.SolverConfig(
                formulation="forward", method="dense_lu", precision="fp64", device="cpu"
            ),
            post_config=kp.PostConfig(device="cpu"),
        ).run([150.0], self.th, self.ph)

        res_fg = kp.Simulation(
            self.cu001,
            solver_config=kp.SolverConfig(
                formulation="forward", method="fgmres_p3_ord2", tol=1e-11, max_iters=200, device="cpu"
            ),
            post_config=kp.PostConfig(device="cpu"),
        ).run([150.0], self.th, self.ph)

        res_c1 = kp.Simulation(
            self.cu001,
            solver_config=kp.SolverConfig(
                formulation="forward",
                method="cocg",
                cocg_block_atoms=1,
                tol=1e-11,
                max_iters=250,
                device="cpu",
            ),
            post_config=kp.PostConfig(device="cpu"),
        ).run([150.0], self.th, self.ph)

        res_c2 = kp.Simulation(
            self.cu001,
            solver_config=kp.SolverConfig(
                formulation="forward",
                method="cocg",
                cocg_block_atoms=2,
                tol=1e-11,
                max_iters=250,
                device="cpu",
            ),
            post_config=kp.PostConfig(device="cpu"),
        ).run([150.0], self.th, self.ph)

        self.assertEqual(res_c1.method_used, "COCG")
        self.assertEqual(res_c2.method_used, "COCG")
        self.assertGreater(res_c1.iterations, 0)
        self.assertGreater(res_c2.iterations, 0)
        self.assertGreater(res_fg.iterations, 0)
        self.assertLessEqual(res_c2.iterations, res_c1.iterations + 2)
        self.assertLess(res_c1.final_rel_residual, 1e-9)
        self.assertLess(res_c2.final_rel_residual, 1e-9)
        self.assertLess(_rel_err(res_fg.intensity, res_lu.intensity), 1e-9)
        self.assertLess(_rel_err(res_c1.intensity, res_lu.intensity), 1e-9)
        self.assertLess(_rel_err(res_c2.intensity, res_lu.intensity), 1e-9)

    def test_reflection_2d_cu001_arbitrary_pol_and_cu111_fallback(self) -> None:
        pol_cases = [
            (
                "arbitrary_linear",
                kp.PostConfig(pol_mode="fixed_linear", pol_theta_deg=37.0, pol_phi_deg=113.0, device="cpu"),
            ),
            (
                "complex_pol_vec",
                kp.PostConfig(
                    pol_mode="fixed_linear",
                    use_pol_vec=True,
                    pol_vec=(0.6 + 0.1j, -0.3 + 0.4j, 0.5 - 0.2j),
                    device="cpu",
                ),
            ),
            ("circular_plus", kp.PostConfig(pol_mode="circular_plus", device="cpu")),
            ("circular_minus", kp.PostConfig(pol_mode="circular_minus", device="cpu")),
        ]

        for form in ("forward", "reciprocity"):
            for pol_tag, post_cfg in pol_cases:
                with self.subTest(formulation=form, pol=pol_tag):
                    res_lu = kp.Simulation(
                        self.cu001,
                        solver_config=kp.SolverConfig(
                            formulation=form,
                            method="dense_lu",
                            precision="fp64",
                            enable_reflection_symmetry=False,
                            device="cpu",
                        ),
                        post_config=post_cfg,
                    ).run([150.0], self.th, self.ph)

                    res_rf = kp.Simulation(
                        self.cu001,
                        solver_config=kp.SolverConfig(
                            formulation=form,
                            method="auto",
                            precision="fp64",
                            enable_reflection_symmetry=True,
                            device="cpu",
                        ),
                        post_config=post_cfg,
                    ).run([150.0], self.th, self.ph)

                    self.assertEqual(res_rf.method_used, "Reflection2D")
                    self.assertLess(_rel_err(res_rf.intensity, res_lu.intensity), 1e-10)

        # Asymmetric Cu(111) falls back cleanly with fallback_reason == "no_2d_reflection_symmetry"
        res_111_lu = kp.Simulation(
            self.cu111,
            solver_config=kp.SolverConfig(
                formulation="forward", method="dense_lu", precision="fp64", device="cpu"
            ),
            post_config=kp.PostConfig(device="cpu"),
        ).run([150.0], self.th, self.ph)

        res_111_fb = kp.Simulation(
            self.cu111,
            solver_config=kp.SolverConfig(
                formulation="forward",
                method="fgmres_p3_ord2",
                tol=1e-10,
                enable_reflection_symmetry=True,
                device="cpu",
            ),
            post_config=kp.PostConfig(device="cpu"),
        ).run([150.0], self.th, self.ph)
        self.assertNotEqual(res_111_fb.method_used, "Reflection2D")
        self.assertEqual(res_111_fb.fallback_reason, "no_2d_reflection_symmetry")
        self.assertLess(_rel_err(res_111_fb.intensity, res_111_lu.intensity), 1e-9)

    @unittest.skipUnless(_cuda_available(), "Requires CUDA-enabled _korringa build and accessible GPU")
    def test_reflection_2d_cu001_gpu_parity(self) -> None:
        res_lu = kp.Simulation(
            self.cu001,
            solver_config=kp.SolverConfig(
                formulation="forward", method="dense_lu", precision="fp64", device="cpu"
            ),
            post_config=kp.PostConfig(device="cpu"),
        ).run([150.0], self.th, self.ph)

        res_gpu = kp.Simulation(
            self.cu001,
            solver_config=kp.SolverConfig(
                formulation="forward",
                method="auto",
                tol=1e-11,
                enable_reflection_symmetry=True,
                device="gpu",
            ),
            post_config=kp.PostConfig(device="gpu"),
        ).run([150.0], self.th, self.ph)
        self.assertLess(_rel_err(res_gpu.intensity, res_lu.intensity), 1e-10)


@unittest.skipUnless(kp.is_compiled(), "Requires compiled _korringa C++/CUDA extension")
class TestGate2RegressionV016(unittest.TestCase):
    def test_cbs_35ev_live_taris_cu25_lmax6(self) -> None:
        taris_py = _find_taris_python()
        if taris_py is None:
            self.skipTest("Taris python path not found (set TARIS_PYTHON)")

        # Match bench_all_solvers Case 1: Cu(111) 25 atoms, l_max=6, 3p at 35 eV
        cl = kp.cu_111(
            radius=4.5,
            depth=3.825,
            core_level="3p",
            l_max=6,
            emitter_depth_layers=1,
            V0_eV=10.0,
            temperature_K=300.0,
        )
        self.assertEqual(cl.n_atoms, 25)
        added = str(taris_py) not in sys.path
        if added:
            sys.path.insert(0, str(taris_py))
        try:
            import taris  # type: ignore[import-not-found]

            tc = cl.to_taris()
            calc = taris.Calculator(
                spectroscopy="PED",
                xc="hl",
                relativity="sr",
                lmax_mode="imposed",
                imposed_lmax=6,
            )
            t_res = calc.calculate(tc, kinetic_energy=[35.0], level="3p")
        finally:
            if added and str(taris_py) in sys.path:
                sys.path.remove(str(taris_py))

        th = np.linspace(0.0, 80.0, 41)
        ph = np.zeros_like(th)
        res_lu = kp.Simulation(
            cl,
            external_phases=t_res,
            solver_config=kp.SolverConfig(
                formulation="forward", method="dense_lu", precision="fp64", device="cpu"
            ),
            post_config=kp.PostConfig(device="cpu"),
        ).run([35.0], th, ph)
        res_cbs = kp.Simulation(
            cl,
            external_phases=t_res,
            solver_config=kp.SolverConfig(
                formulation="forward",
                method="cbs",
                cbs_use_osnabrugge_shift=True,
                tol=1e-6,
                max_iters=250,
                device="cpu",
            ),
            post_config=kp.PostConfig(device="cpu"),
        ).run([35.0], th, ph)
        self.assertEqual(res_cbs.method_used, "CBS")
        rp = metrics.pendry_r_factor(th, res_cbs.intensity, res_lu.intensity, vi=10.0)
        self.assertLess(
            rp,
            1e-4,
            msg=f"Live Taris Cu25 l_max=6 35 eV CBS R_P={rp:.3e}, res={res_cbs.final_rel_residual:.3e}",
        )

    def test_reflection_2d_subnormal_1e310_no_inv_g_overflow(self) -> None:
        cl = kp.cu_001(radius=5.4, depth=4.6, core_level="3p", l_max=4, emitter_depth_layers=1)
        prop = kp.build_propagator(cl, 150.0)
        c_mod = kp._require_extension()
        cl_d = cl.to_c_dict()
        n_dim = prop.n_dim
        rng = np.random.default_rng(321)
        base = (rng.standard_normal(n_dim) + 1j * rng.standard_normal(n_dim)) / np.sqrt(n_dim)
        x_unit = np.asarray(
            c_mod.run_reciprocity_solver(
                cl_d,
                prop.tmat,
                0,
                prop.plan,
                np.ascontiguousarray(base[:, None]),
                kp.SolverConfig(method="dense_lu", precision="fp64", device="cpu").to_c_dict(),
            )["C_total"],
            dtype=np.complex128,
        )[:, 0]

        P_sub = np.ascontiguousarray((base * 1e-310)[:, None], dtype=np.complex128)
        ref = x_unit * 1e-310
        devs = ("cpu", "gpu") if _cuda_available() else ("cpu",)
        for dev in devs:
            with self.subTest(device=dev):
                sol = c_mod.run_reciprocity_solver(
                    cl_d,
                    prop.tmat,
                    0,
                    prop.plan,
                    P_sub,
                    kp.SolverConfig(
                        method="auto", precision="fp64", enable_reflection_symmetry=True, device=dev
                    ).to_c_dict(),
                )
                self.assertEqual(
                    sol["timings"]["method_used"],
                    "Reflection2D",
                    msg=f"fallback_reason={sol['timings'].get('fallback_reason')!r}",
                )
                X = np.asarray(sol["C_total"], dtype=np.complex128)[:, 0]
                err = float(np.max(np.abs(X - ref)) / np.max(np.abs(ref)))
                self.assertLess(err, 1e-8)

    def test_cocg_subnormal_1e300_rhs(self) -> None:
        cl = kp.cu_001(radius=5.4, depth=4.6, core_level="2p", l_max=4, emitter_depth_layers=1)
        prop = kp.build_propagator(cl, 150.0)
        c_mod = kp._require_extension()
        cl_d = cl.to_c_dict()
        n_dim = prop.n_dim
        rng = np.random.default_rng(55)
        base = (rng.standard_normal(n_dim) + 1j * rng.standard_normal(n_dim)) / np.sqrt(n_dim)
        x_unit = np.asarray(
            c_mod.run_reciprocity_solver(
                cl_d,
                prop.tmat,
                0,
                prop.plan,
                np.ascontiguousarray(base[:, None]),
                kp.SolverConfig(method="dense_lu", precision="fp64", device="cpu").to_c_dict(),
            )["C_total"],
            dtype=np.complex128,
        )[:, 0]

        for scale in (1e-300, 1e-310):
            with self.subTest(scale=scale):
                P_s = np.ascontiguousarray((base * scale)[:, None], dtype=np.complex128)
                sol = c_mod.run_reciprocity_solver(
                    cl_d,
                    prop.tmat,
                    0,
                    prop.plan,
                    P_s,
                    kp.SolverConfig(method="cocg", tol=1e-8, max_iters=250, device="cpu").to_c_dict(),
                )
                X = np.asarray(sol["C_total"], dtype=np.complex128)[:, 0]
                ref = x_unit * scale
                err = float(np.max(np.abs(X - ref)) / np.max(np.abs(ref)))
                self.assertLess(err, 1e-6, msg=f"COCG scale={scale:.0e} rel_err={err:.3e}")


if __name__ == "__main__":
    unittest.main()
