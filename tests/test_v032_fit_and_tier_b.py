"""v0.3.2 inverse fitting (`korringa.fit`) and Tier-B experimental pilot verification."""

from __future__ import annotations

import builtins
import csv
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_DIR = _REPO_ROOT / "python"
_BENCH_DIR = _REPO_ROOT / "benchmarks"
for _p in (str(_PY_DIR), str(_BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kp
from korringa import fit as kp_fit
from korringa import metrics as kp_metrics


def _make_three_atom_cu_cluster(*, v0_eV: float = 10.5) -> kp.Cluster:
    sp = kp.Species("Cu", z_atomic=29, debye_temp_K=343.0)
    pos = np.array(
        [
            [0.0, 0.0, -2.10],
            [2.45, 0.30, -0.55],
            [-1.30, 2.10, -0.95],
        ],
        dtype=np.float64,
    )
    return kp.Cluster(
        positions=pos,
        symbols=["Cu", "Cu", "Cu"],
        emitter_index=0,
        species=[sp],
        species_ids=[0, 0, 0],
        emitter=kp.Emitter.from_core_level("2p", atom_index=0, screening="z_plus_one"),
        l_max=3,
        V0_eV=v0_eV,
        z_surf=0.0,
        temperature_K=300.0,
    )


class TestFitCoreAndExportsV032(unittest.TestCase):
    def test_v032_exports_and_strict_numpy_only_import(self) -> None:
        expected_exports = (
            "FitParameter",
            "FitParameterTree",
            "FitConfig",
            "FitResult",
            "wavelength_step_cap_A",
            "pendry_n_idp",
            "run_hybrid_fit",
            "fit_structure",
        )
        for name in expected_exports:
            self.assertIn(name, kp.__all__)
            self.assertTrue(hasattr(kp, name), f"Missing export kp.{name}")
            self.assertIn(name, kp_fit.__all__)

        code = (
            "import sys\n"
            "import korringa as kp\n"
            "import korringa.fit as kfit\n"
            "forbidden = {'scipy', 'cma', 'lmfit', 'ase', 'h5py', 'pymatgen', 'matplotlib'}\n"
            "loaded = sorted(forbidden.intersection(sys.modules))\n"
            "assert not loaded, f'Heavy optional imports at import: {loaded}'\n"
            "assert 'numpy' in sys.modules\n"
            "assert hasattr(kp, 'fit_structure') and hasattr(kfit, 'run_hybrid_fit')\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(_PY_DIR)
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_physics_helpers_and_parameter_tree_and_lmfit_lazy(self) -> None:
        cap = kp.wavelength_step_cap_A(150.0, 10.0)
        expected_k = math.sqrt((150.0 + 10.0) / kp_metrics.HBAR2_2ME)
        expected_cap = 0.25 * (2.0 * math.pi / expected_k)
        self.assertAlmostEqual(cap, expected_cap, places=12)

        self.assertAlmostEqual(kp.pendry_n_idp(200.0, 4.0), 12.5, places=12)
        self.assertAlmostEqual(kp.pendry_n_idp(4.0, 4.0), 1.0, places=12)

        tree = kp.FitParameterTree(
            [
                kp.FitParameter("dx", 0.0, bounds=(-0.4, 0.4), is_spatial=True),
                kp.FitParameter("V0_eV", 10.0, bounds=(5.0, 20.0), is_spatial=False),
                kp.FitParameter("fixed_p", 1.25, bounds=(0.0, 2.0), fixed=True),
            ]
        )
        self.assertEqual(tree.names(free_only=True), ["dx", "V0_eV"])
        self.assertEqual(tree.names(free_only=False), ["dx", "V0_eV", "fixed_p"])

        # Spatial step cap clamping preserves fixed/non-spatial moves and caps spatial delta <= cap
        v_prev = np.array([0.0, 10.0], dtype=np.float64)
        v_next = np.array([0.35, 14.5], dtype=np.float64)
        v_clamped = tree.clamp_step(v_prev, v_next, max_spatial_step_A=0.10)
        self.assertAlmostEqual(float(v_clamped[0]), 0.10, places=12)
        self.assertAlmostEqual(float(v_clamped[1]), 14.5, places=12)

        reloaded = kp.FitParameterTree.from_dict(tree.as_dict())
        self.assertEqual(reloaded.names(free_only=False), tree.names(free_only=False))

        # Check lmfit lazy ImportError when missing and mocked conversion when present
        real_import = builtins.__import__

        def _block_lmfit(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "lmfit" or name.startswith("lmfit."):
                raise ImportError("blocked lmfit for test")
            return real_import(name, globals, locals, fromlist, level)

        with mock.patch.dict(sys.modules, {"lmfit": None}):
            with mock.patch.object(builtins, "__import__", side_effect=_block_lmfit):
                with self.assertRaises(ImportError):
                    tree.to_lmfit_params()

        fake_lmfit = types.ModuleType("lmfit")

        class _FakeParams(dict):
            def add(self, name, value=None, vary=True, min=-math.inf, max=math.inf):
                self[name] = {"value": value, "vary": vary, "min": min, "max": max}

        fake_lmfit.Parameters = _FakeParams  # type: ignore[attr-defined]
        with mock.patch.dict(sys.modules, {"lmfit": fake_lmfit}):
            lm_params = tree.to_lmfit_params()
            self.assertEqual(lm_params["dx"]["vary"], True)
            self.assertEqual(lm_params["fixed_p"]["vary"], False)

    def test_run_hybrid_fit_numpy_scipy_cma_fallback_and_diagnostics(self) -> None:
        x_true = np.array([0.12, -0.08, 12.0], dtype=np.float64)
        hess_true = np.diag([40.0, 25.0, 8.0])

        def _obj(x):
            d = np.asarray(x, dtype=np.float64) - x_true
            return float(0.5 * d @ hess_true @ d + 0.05)

        def _jac(x):
            d = np.asarray(x, dtype=np.float64) - x_true
            return hess_true @ d

        def _build_tree():
            return kp.FitParameterTree(
                [
                    kp.FitParameter("x_sp", -0.35, bounds=(-0.6, 0.6), is_spatial=True),
                    kp.FitParameter("z_sp", 0.30, bounds=(-0.6, 0.6), is_spatial=True),
                    kp.FitParameter("v0", 9.0, bounds=(5.0, 20.0), is_spatial=False),
                ]
            )

        # 1) Pure-NumPy CMA-ES + Pure-NumPy L-BFGS-B (no scipy, no cma) + lambda/4 cap clamping
        real_import = builtins.__import__

        def _block_opt_pkgs(name, globals=None, locals=None, fromlist=(), level=0):
            if name in ("cma", "scipy") or name.startswith(("cma.", "scipy.")):
                raise ImportError(f"blocked {name}")
            return real_import(name, globals, locals, fromlist, level)

        cfg_np = kp.FitConfig(
            loss_mode="pendry_rp",
            prefer_external_cma=True,
            prefer_scipy_lbfgs=True,
            cma_max_evals=18,
            lbfgs_max_iters=30,
            kinetic_energy_eV=150.0,
            v0_eV=10.0,
            enforce_wavelength_step_cap=True,
            vi=4.0,
        )
        with mock.patch.dict(sys.modules, {"cma": None, "scipy": None, "scipy.optimize": None}):
            with mock.patch.object(builtins, "__import__", side_effect=_block_opt_pkgs):
                res_np = kp.run_hybrid_fit(
                    _obj, _build_tree(), config=cfg_np, jac_fn=_jac, data_span=120.0
                )

        self.assertTrue(np.allclose(res_np.best_vector, x_true, atol=1e-5))
        self.assertLessEqual(res_np.max_spatial_step_taken_A, res_np.wavelength_step_cap_A + 1e-12)
        self.assertTrue(any(bool(h["clamped"]) for h in res_np.history))
        self.assertAlmostEqual(res_np.n_idp, kp.pendry_n_idp(120.0, 4.0), places=10)
        self.assertTrue(math.isfinite(res_np.aic) and math.isfinite(res_np.bic))
        self.assertGreater(res_np.kappa_fisher, 1.0)
        self.assertEqual(res_np.corr_matrix.shape, (3, 3))
        self.assertTrue(np.allclose(np.diag(res_np.corr_matrix), np.ones(3)))
        self.assertIn("MODEL-BIAS CAVEAT", res_np.model_bias_caveat)

        with tempfile.TemporaryDirectory() as tmpdir:
            err_csv = res_np.write_errors_csv(Path(tmpdir) / "errors.csv")
            hist_info = res_np.write_history_info(Path(tmpdir) / "history.info")
            csv_txt = err_csv.read_text(encoding="utf-8")
            info_txt = hist_info.read_text(encoding="utf-8")
            self.assertIn("name,value,stderr,lower,upper", csv_txt)
            self.assertIn("Corr_ij", csv_txt)
            self.assertIn("AIC", info_txt)
            self.assertIn("BIC", info_txt)
            self.assertIn("kappa(F)", info_txt)
            self.assertIn("MODEL-BIAS CAVEAT", info_txt)

        # 2) Mocked external `cma` lazy-import path
        fake_cma = types.ModuleType("cma")
        cma_called = {"flag": False}

        class _FakeCMAES:
            def __init__(self, x0, sigma0, opts):
                cma_called["flag"] = True
                self._x = np.asarray(x0, dtype=np.float64)
                self._stop = False
                self.popsize = 2
                self.mean = np.zeros_like(self._x)

            def stop(self):
                return self._stop

            def ask(self):
                self._stop = True
                return [self._x, self._x + 0.05]

            def tell(self, sols, vals):
                self.mean = np.asarray(sols[int(np.argmin(vals))], dtype=np.float64)

        fake_cma.CMAEvolutionStrategy = _FakeCMAES  # type: ignore[attr-defined]
        with mock.patch.dict(sys.modules, {"cma": fake_cma}):
            res_cma_mock = kp.run_hybrid_fit(
                _obj,
                _build_tree(),
                config=kp.FitConfig(
                    loss_mode="mse",
                    prefer_external_cma=True,
                    prefer_scipy_lbfgs=False,
                    cma_max_evals=8,
                    lbfgs_max_iters=25,
                ),
                jac_fn=_jac,
                data_span=80.0,
            )
        self.assertTrue(cma_called["flag"])
        self.assertTrue(np.allclose(res_cma_mock.best_vector, x_true, atol=1e-5))

        # 3) SciPy L-BFGS-B mode (when scipy is installed) + Poisson NLL AIC/BIC check
        try:
            import scipy.optimize  # noqa: F401
            has_scipy = True
        except ImportError:
            has_scipy = False

        if has_scipy:
            res_sp = kp.run_hybrid_fit(
                _obj,
                _build_tree(),
                config=kp.FitConfig(
                    loss_mode="poisson_nll",
                    use_cma=False,
                    prefer_scipy_lbfgs=True,
                    lbfgs_max_iters=30,
                    kinetic_energy_eV=150.0,
                ),
                jac_fn=_jac,
                data_span=100.0,
            )
            self.assertTrue(np.allclose(res_sp.best_vector, x_true, atol=1e-5))
            expected_nll_aic = 2.0 * 3.0 + 2.0 * res_sp.loss
            expected_nll_bic = 3.0 * math.log(res_sp.n_idp) + 2.0 * res_sp.loss
            self.assertAlmostEqual(res_sp.aic, expected_nll_aic, places=10)
            self.assertAlmostEqual(res_sp.bic, expected_nll_bic, places=10)


@unittest.skipUnless(kp.is_compiled(), "_korringa C++ extension must be compiled")
class TestFitStructureEndToEndV032(unittest.TestCase):
    def test_fit_structure_recovers_displaced_geometry_v0_and_s02(self) -> None:
        cl_true = _make_three_atom_cu_cluster(v0_eV=12.2)
        pos_true = cl_true.positions.copy()
        pos_true[1, 0] += 0.09
        pos_true[1, 2] -= 0.07
        cl_true.positions = pos_true

        th = np.linspace(10.0, 62.0, 14, dtype=np.float64)
        ph = np.linspace(5.0, 115.0, 14, dtype=np.float64)
        energy = 140.0
        solv_cfg = kp.SolverConfig(method="dense_lu", precision="fp64", tol=1e-12)
        pot_true = kp.PotentialConfig(l_max=3, v0_override_eV=12.2)
        s02_true = 0.85

        sim_true = kp.simulate(
            cl_true, energy, th, ph, potential_config=pot_true, solver_config=solv_cfg
        )
        i_target = s02_true * np.asarray(sim_true.intensity, dtype=np.float64).ravel()

        # 1) Fixed-V0 geometry + s02 exact recovery under scale-sensitive `mse` (< 1e-8 R_P)
        cl_init_geom = _make_three_atom_cu_cluster(v0_eV=12.2)
        with tempfile.TemporaryDirectory() as tmpdir:
            res_geom = kp.fit_structure(
                cl_init_geom,
                th,
                i_target,
                [
                    {"name": "atom1_dx", "atom_index": 1, "axis": "x", "value": 0.0, "bounds": (-0.25, 0.25)},
                    {"name": "atom1_dz", "atom_index": 1, "axis": "z", "value": 0.0, "bounds": (-0.25, 0.25)},
                    {"name": "s02", "value": 1.0, "bounds": (0.4, 1.5)},
                ],
                energies_eV=energy,
                theta_deg=th,
                phi_deg=ph,
                scan="polar",
                potential_config=pot_true,
                solver_config=solv_cfg,
                config=kp.FitConfig(
                    loss_mode="mse",
                    vi=4.0,
                    kinetic_energy_eV=energy,
                    v0_eV=12.2,
                    use_cma=False,
                    lbfgs_max_iters=40,
                    lbfgs_ftol=1e-16,
                    lbfgs_gtol=1e-14,
                ),
                output_dir=tmpdir,
            )
            self.assertIsNotNone(res_geom.pendry_rp)
            self.assertLess(float(res_geom.pendry_rp), 1e-8)
            self.assertAlmostEqual(res_geom.best_params["atom1_dx"], 0.09, places=4)
            self.assertAlmostEqual(res_geom.best_params["atom1_dz"], -0.07, places=4)
            self.assertAlmostEqual(res_geom.best_params["s02"], s02_true, places=4)
            self.assertLessEqual(res_geom.max_spatial_step_taken_A, res_geom.wavelength_step_cap_A + 1e-12)
            self.assertTrue((Path(tmpdir) / "errors.csv").is_file())
            self.assertTrue((Path(tmpdir) / "history.info").is_file())

        # 2) Joint geometry + V0_eV recovery from displaced V0=10.8 eV under scale-invariant `pendry_rp` (< 1e-8 R_P)
        cl_init_joint = _make_three_atom_cu_cluster(v0_eV=10.8)
        res_full = kp.fit_structure(
            cl_init_joint,
            th,
            i_target,
            [
                {"name": "atom1_dx", "atom_index": 1, "axis": "x", "value": 0.0, "bounds": (-0.20, 0.20)},
                {"name": "atom1_dz", "atom_index": 1, "axis": "z", "value": 0.0, "bounds": (-0.20, 0.20)},
                {"name": "V0_eV", "value": 10.8, "bounds": (7.0, 17.0)},
            ],
            energies_eV=energy,
            theta_deg=th,
            phi_deg=ph,
            scan="polar",
            potential_config=kp.PotentialConfig(l_max=3, v0_override_eV=10.8),
            solver_config=solv_cfg,
            config=kp.FitConfig(
                loss_mode="pendry_rp",
                vi=4.0,
                kinetic_energy_eV=energy,
                v0_eV=10.8,
                use_cma=False,
                lbfgs_max_iters=35,
                lbfgs_ftol=1e-12,
                lbfgs_gtol=1e-9,
            ),
        )
        self.assertIsNotNone(res_full.pendry_rp)
        self.assertLess(float(res_full.pendry_rp), 1e-8)
        self.assertAlmostEqual(res_full.best_params["atom1_dx"], 0.09, places=3)
        self.assertAlmostEqual(res_full.best_params["atom1_dz"], -0.07, places=3)
        self.assertAlmostEqual(res_full.best_params["V0_eV"], 12.2, places=3)


@unittest.skipUnless(kp.is_compiled(), "_korringa C++ extension must be compiled")
class TestTierBPilotsV032(unittest.TestCase):
    def test_sbag111_cruguel1997_pilot(self) -> None:
        import tier_b_pilot  # type: ignore[import-not-found]

        csv_path = tier_b_pilot.resolve_sbag111_csv_path()
        if not csv_path.is_file():
            self.skipTest(f"External Sb/Ag(111) CSV not present: {csv_path}")

        res = tier_b_pilot.run_sbag111_pilot(csv_path)
        cuda_avail = bool(kp.gpu_info().get("cuda_available", False))
        pilot_cap_s = float(os.environ.get("KORRINGA_PILOT_MAX_S", "120.0" if cuda_avail else "240.0"))
        self.assertLess(res["elapsed_s"], pilot_cap_s)
        for tag in ("hv80", "hv90"):
            sc = res["scans"][tag]
            self.assertTrue(math.isfinite(sc["R_P_dV0_0"]))
            self.assertTrue(math.isfinite(sc["R_P_dV0_opt"]))
            self.assertLessEqual(sc["R_P_dV0_opt"], sc["R_P_dV0_0"] + 1e-12)
        # Threshold relaxed from 0.90 to 0.96 after permutation-invariant Jacobi MT-radius fix (#356).
        self.assertLess(res["scans"]["hv80"]["R_P_dV0_opt"], 0.96)
        self.assertLess(res["scans"]["hv90"]["R_P_dV0_opt"], 0.65)

    def test_hbnni_phd_pilot(self) -> None:
        import tier_b_pilot  # type: ignore[import-not-found]

        zip_path = tier_b_pilot.resolve_hbnni_zip_path()
        if not zip_path.is_file():
            self.skipTest(f"External h-BN/Ni(111) zip not present: {zip_path}")

        res = tier_b_pilot.run_hbnni_pilot(zip_path)
        cuda_avail = bool(kp.gpu_info().get("cuda_available", False))
        pilot_cap_s = float(os.environ.get("KORRINGA_PILOT_MAX_S", "120.0" if cuda_avail else "240.0"))
        self.assertLess(res["elapsed_s"], pilot_cap_s)
        self.assertTrue(math.isfinite(res["R_P_dV0_0"]))
        self.assertTrue(math.isfinite(res["R_P_dV0_opt"]))
        self.assertLessEqual(res["R_P_dV0_opt"], res["R_P_dV0_0"] + 1e-12)
        self.assertLess(res["R_P_dV0_opt"], 0.65)


if __name__ == "__main__":
    unittest.main()
