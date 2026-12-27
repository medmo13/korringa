"""Tests for KorringaCache, DIRTY_* incremental updates, ASE/pymatgen, thermal_mc DAG, and Taris GPU simulate handoff (v0.2.2)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_DIR = _REPO_ROOT / "python"
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import korringa as kp
from korringa import metrics
from korringa.config import KORRINGA_CONFIG_SCHEMA, KorringaConfig

_HAS_H5PY = importlib.util.find_spec("h5py") is not None
_HAS_ASE = importlib.util.find_spec("ase") is not None
_HAS_PYMATGEN = importlib.util.find_spec("pymatgen") is not None


def _find_taris_python() -> Path | None:
    env_p = os.environ.get("TARIS_PYTHON")
    if env_p:
        p = Path(env_p)
        if p.is_dir():
            return p
    if importlib.util.find_spec("taris") is not None:
        return Path("")
    default_p = Path(__file__).resolve().parents[1] / "extern" / "taris" / "python"
    if default_p.is_dir():
        return default_p
    return None


def _cuda_available() -> bool:
    if not kp.is_compiled():
        return False
    try:
        return bool(kp.gpu_info().get("cuda_available", False))
    except Exception:
        return False


def _sample_single_site_t() -> kp.SingleSiteT:
    energies = np.array([100.0, 150.0], dtype=np.float64)
    k_tilde = np.array([5.4 + 0.08j, 6.5 + 0.07j], dtype=np.complex128)
    dl = np.array(
        [
            [[0.4 + 0.01j, -0.25 + 0.02j, 0.1 + 0.005j]],
            [[0.35 + 0.01j, -0.22 + 0.015j, 0.08 + 0.004j]],
        ],
        dtype=np.complex128,
    )
    t_mat = 0.5 * (np.exp(2.0j * dl) - 1.0)
    a2t = np.array([0, 0], dtype=np.int32)
    bm = kp.BasisMeta(l_max=2, l_max_per_atom=(2, 2), t_convention="korringa", relativistic_mode="sr")
    return kp.SingleSiteT(
        energies_ext_eV=energies,
        k_tilde_angstrom=k_tilde,
        delta_l=dl,
        t_matrix=t_mat,
        atom_to_type=a2t,
        basis_meta=bm,
        v0_per_energy_eV=np.array([10.0, 10.0]),
        radial_e1=np.array([[0.0, 1.0 + 0.1j], [0.0, 0.9 + 0.05j]], dtype=np.complex128),
        has_radial=True,
        metadata={"source": "unit_test"},
    )


class TestImportHygieneAndSchemaV022(unittest.TestCase):
    def test_import_korringa_strictly_numpy_only_no_ase_h5py_pymatgen_scipy_taris(self) -> None:
        import re

        cmake_txt = (_REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        m_ver = re.search(r"project\s*\(\s*korringa\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)", cmake_txt)
        assert m_ver is not None
        cmake_ver = m_ver.group(1)
        code = (
            f"import sys\nsys.path.insert(0, {str(_PY_DIR)!r})\n"
            "import korringa as kp\n"
            "forbidden = [m for m in ('ase', 'h5py', 'pymatgen', 'scipy', 'taris', "
            "'matplotlib', 'nanobind', 'torch', 'jax') if m in sys.modules]\n"
            "assert not forbidden, f'Forbidden modules imported on import korringa: {forbidden}'\n"
            "assert 'numpy' in sys.modules\n"
            f"assert kp.__version__ == {cmake_ver!r}\n"
            "for sym in ('DIRTY_NONE', 'DIRTY_POSITIONS', 'DIRTY_TMATRIX', 'DIRTY_PROPAGATOR', 'DIRTY_ALL', "
            "'BasisMeta', 'SingleSiteT', 'KorringaCache', 'KorringaASECalculator', 'extract_taris_device_view'):\n"
            "    assert hasattr(kp, sym) and sym in kp.__all__\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        self.assertEqual(KORRINGA_CONFIG_SCHEMA, f"korringa.config/v{cmake_ver}")
        self.assertEqual(
            KorringaConfig.from_dict({"schema_version": "korringa.config/v0.2.1"}).schema_version,
            "korringa.config/v0.2.1",
        )
        self.assertEqual(
            KorringaConfig.from_dict({"schema_version": "korringa.config/v0.2.2"}).schema_version,
            "korringa.config/v0.2.2",
        )


class TestCacheAndBasisMetaV022(unittest.TestCase):
    def test_basis_meta_and_single_site_t_validation_and_roundtrip(self) -> None:
        bm = kp.BasisMeta(l_max=4, l_max_per_atom=(4, 3), t_convention="edac", relativistic_mode="sr")
        self.assertEqual(bm.n_channels_max, 25)
        self.assertEqual(kp.BasisMeta.from_dict(bm.as_dict()), bm)

        with self.assertRaises(ValueError):
            kp.BasisMeta(l_max=-1)
        with self.assertRaises(ValueError):
            kp.BasisMeta(l_max=2, t_convention="taris_kkr", t_units="dimensionless")

        sst = _sample_single_site_t()
        pt = sst.to_phase_table()
        sst2 = kp.SingleSiteT.from_phase_table(pt)
        np.testing.assert_allclose(sst2.t_matrix, sst.t_matrix)
        np.testing.assert_allclose(sst2.delta_l, sst.delta_l)
        np.testing.assert_allclose(sst2.k_tilde_angstrom, sst.k_tilde_angstrom)
        sst_json = kp.SingleSiteT.from_dict(json.loads(json.dumps(sst.as_dict())))
        np.testing.assert_allclose(sst_json.t_matrix, sst.t_matrix)
        self.assertEqual(sst_json.basis_meta, sst.basis_meta)
        self.assertEqual(sst.fingerprint(), sst_json.fingerprint())

    def test_korringa_cache_sha256_disk_lru_and_spill_fallback(self) -> None:
        sst = _sample_single_site_t()
        cl = kp.Cluster.dimer()
        k1 = kp.KorringaCache.compute_key({"cluster": cl, "sst": sst, "ke": 150.0})
        k2 = kp.KorringaCache.compute_key({"ke": 150.0, "sst": sst, "cluster": cl})
        self.assertEqual(len(k1), 64)
        self.assertEqual(k1, k2)

        with tempfile.TemporaryDirectory() as tmpd:
            cache_dir = Path(tmpd) / "cache"
            cache = kp.KorringaCache(max_ram_entries=2, cache_dir=cache_dir, enable_hdf5_spill=False)
            cache.put(k1, sst)
            k_a = kp.KorringaCache.compute_key("entry_a")
            k_b = kp.KorringaCache.compute_key("entry_b")
            cache.put(k_a, {"val": np.array([1.0, 2.0])})
            cache.put(k_b, {"val": np.array([3.0, 4.0])})
            # k1 should have been evicted from 2-slot RAM LRU but still present on disk
            self.assertEqual(cache.stats()["ram_entries"], 2)
            self.assertTrue(cache.contains(k1))

            # Reload from fresh cache instance (disk round-trip)
            cache_reloaded = kp.KorringaCache(max_ram_entries=4, cache_dir=cache_dir, enable_hdf5_spill=False)
            loaded = cache_reloaded.get(k1)
            self.assertIsInstance(loaded, kp.SingleSiteT)
            np.testing.assert_allclose(loaded.t_matrix, sst.t_matrix)
            np.testing.assert_allclose(loaded.delta_l, sst.delta_l)

            # .npz fallback when enable_hdf5_spill=False
            k_fb = kp.KorringaCache.compute_key("npz_spill_fallback")
            spill_path = cache.spill_to_hdf5(k_fb, sst)
            self.assertEqual(spill_path.suffix, ".npz")
            self.assertTrue(spill_path.is_file())
            loaded_fb = cache.load_from_hdf5(k_fb)
            np.testing.assert_allclose(loaded_fb.t_matrix, sst.t_matrix)

    @unittest.skipUnless(_HAS_H5PY, "Requires optional h5py package")
    def test_korringa_cache_lazy_hdf5_spill(self) -> None:
        sst = _sample_single_site_t()
        with tempfile.TemporaryDirectory() as tmpd:
            cache = kp.KorringaCache(max_ram_entries=2, cache_dir=Path(tmpd), enable_hdf5_spill=True)
            k_h5 = kp.KorringaCache.compute_key("hdf5_spill")
            h5_path = cache.spill_to_hdf5(k_h5, sst)
            self.assertEqual(h5_path.suffix, ".h5")
            self.assertTrue(h5_path.is_file())
            self.assertEqual(cache.stats()["hdf5_spills"], 1)
            loaded = cache.load_from_hdf5(k_h5)
            self.assertIsInstance(loaded, kp.SingleSiteT)
            np.testing.assert_allclose(loaded.t_matrix, sst.t_matrix)
            self.assertEqual(loaded.fingerprint(), sst.fingerprint())


class TestDirtyFlagsAndPropagatorUpdateV022(unittest.TestCase):
    def test_cluster_dirty_flags_and_serialization_and_pymatgen(self) -> None:
        self.assertEqual(kp.DIRTY_NONE, 0)
        self.assertEqual(kp.DIRTY_POSITIONS, 1)
        self.assertEqual(kp.DIRTY_TMATRIX, 2)
        self.assertEqual(kp.DIRTY_PROPAGATOR, 4)
        self.assertEqual(kp.DIRTY_ALL, 0xFF)

        cl = kp.Cluster.dimer(bond_vec=(0.0, 0.0, 2.55), l_max=4)
        self.assertEqual(cl.dirty_mask, kp.DIRTY_NONE)
        new_pos = cl.positions.copy()
        new_pos[1, 2] = 2.75
        mask = cl.update_positions(new_pos)
        self.assertEqual(
            mask & (kp.DIRTY_POSITIONS | kp.DIRTY_PROPAGATOR), kp.DIRTY_POSITIONS | kp.DIRTY_PROPAGATOR
        )
        self.assertEqual(cl.clear_dirty(), kp.DIRTY_NONE)

        with self.assertRaises(ValueError):
            cl.update_positions([[0.0, 0.0, 0.0], [0.0, 0.0, float("nan")]])

        # Cluster & Structure .as_dict() / .from_dict() (@module/@class)
        cl_d = cl.as_dict()
        self.assertEqual(cl_d["@module"], "korringa.crystal")
        self.assertEqual(cl_d["@class"], "Cluster")
        cl_rt = kp.Cluster.from_dict(json.loads(json.dumps(cl_d)))
        np.testing.assert_allclose(cl_rt.positions, cl.positions)
        self.assertEqual(cl_rt.symbols, cl.symbols)

        st = kp.Structure(cl.positions, cl.symbols, cell=np.diag([10.0, 10.0, 10.0]), pbc=(True, True, False))
        st_d = st.as_dict()
        self.assertEqual(st_d["@module"], "korringa.crystal")
        self.assertEqual(st_d["@class"], "Structure")
        st_rt = kp.Structure.from_dict(json.loads(json.dumps(st_d)))
        np.testing.assert_allclose(st_rt.positions, st.positions)
        np.testing.assert_allclose(st_rt.cell, st.cell)
        self.assertEqual(st_rt.pbc, st.pbc)

        if _HAS_PYMATGEN:
            mol = cl.to_pymatgen()
            cl_pm = kp.Cluster.from_pymatgen(mol)
            np.testing.assert_allclose(cl_pm.positions, cl.positions)
            pm_s = st.to_pymatgen()
            st_pm = kp.Structure.from_pymatgen(pm_s)
            np.testing.assert_allclose(st_pm.positions, st.positions)
        else:
            with self.assertRaises(ImportError):
                cl.to_pymatgen()

    @unittest.skipUnless(kp.is_compiled(), "Requires compiled _korringa C++/CUDA extension")
    def test_propagator_update_positions_rebuilds_plan_and_matches_fresh(self) -> None:
        cl = kp.Cluster.dimer(bond_vec=(0.2, -0.1, 2.55), l_max=4, temperature_K=0.0)
        prop = kp.build_propagator(cl, 150.0)
        self.assertEqual(prop.dirty_mask, kp.DIRTY_NONE)

        rng = np.random.default_rng(7)
        x = rng.standard_normal(prop.n_dim) + 1j * rng.standard_normal(prop.n_dim)
        y_old = prop.apply_g0(x)

        new_pos = cl.positions.copy()
        new_pos[1] = np.array([0.45, 0.35, 2.85], dtype=np.float64)
        mask = prop.update_positions(new_pos)
        self.assertEqual(
            mask & (kp.DIRTY_POSITIONS | kp.DIRTY_PROPAGATOR), kp.DIRTY_POSITIONS | kp.DIRTY_PROPAGATOR
        )

        # Even if dirty_mask is manually cleared, stale plan must still rebuild before apply_g0
        prop.clear_dirty()
        y_updated = prop.apply_g0(x)
        self.assertFalse(np.allclose(y_updated, y_old))

        cl_fresh = kp.Cluster.dimer(bond_vec=new_pos[1], l_max=4, temperature_K=0.0)
        prop_fresh = kp.build_propagator(cl_fresh, 150.0)
        y_fresh = prop_fresh.apply_g0(x)
        rel_err = float(np.max(np.abs(y_updated - y_fresh)) / np.max(np.abs(y_fresh)))
        self.assertLess(rel_err, 1e-12)


@unittest.skipUnless(kp.is_compiled() and _HAS_ASE, "Requires compiled _korringa and ase")
class TestASECalculatorV022(unittest.TestCase):
    def test_ase_calculator_state_intensity_and_fd_forces(self) -> None:
        from ase import Atoms  # type: ignore[import-not-found]

        pos = np.array(
            [
                [0.0, 0.0, 0.0],
                [2.556, 0.0, 0.0],
                [1.278, 2.2135, 0.3],
            ],
            dtype=np.float64,
        )
        atoms = Atoms("Cu3", positions=pos, pbc=False)
        atoms.info["emitter_index"] = 0
        atoms.info["z_surf"] = 0.3

        th = np.array([0.0, 25.0, 50.0], dtype=np.float64)
        kcalc = kp.KorringaASECalculator(
            ke_eV=150.0,
            theta_deg=th,
            phi_deg=0.0,
            l_max=3,
            core_level="1s",
            temperature_K=0.0,
            method="dense_lu",
            precision="fp64",
            tol=1e-10,
            device="cpu",
        )
        self.assertEqual(kcalc.implemented_properties, ["intensity", "energy", "forces"])
        ase_calc = kcalc.as_ase_calculator()
        atoms.calc = ase_calc

        self.assertTrue(ase_calc.calculation_required(atoms, ["energy", "forces"]))
        e0 = float(atoms.get_potential_energy())
        f0 = np.asarray(atoms.get_forces(), dtype=np.float64)
        inten0 = np.asarray(ase_calc.get_intensity(atoms), dtype=np.float64)

        self.assertTrue(np.isfinite(e0))
        self.assertEqual(f0.shape, (3, 3))
        self.assertTrue(np.all(np.isfinite(f0)))
        self.assertEqual(inten0.shape, (3,))
        self.assertTrue(np.all(inten0 > 0.0))
        self.assertEqual(ase_calc.check_state(atoms), [])
        self.assertEqual(ase_calc.dirty_mask, kp.DIRTY_NONE)

        # Perturb position -> check_state detects "positions" and sets DIRTY_POSITIONS | DIRTY_PROPAGATOR
        atoms_p = atoms.copy()
        atoms_p.positions[1, 0] += 0.1
        changes = ase_calc.check_state(atoms_p)
        self.assertIn("positions", changes)
        self.assertEqual(
            ase_calc.dirty_mask & (kp.DIRTY_POSITIONS | kp.DIRTY_PROPAGATOR),
            kp.DIRTY_POSITIONS | kp.DIRTY_PROPAGATOR,
        )

        # Finite-difference check on atom 1, coordinate x (dE/dx == -F_x)
        h = 1e-4
        ap = atoms.copy()
        am = atoms.copy()
        ap.positions[1, 0] += h
        am.positions[1, 0] -= h
        ep = float(kcalc.get_potential_energy(ap))
        em = float(kcalc.get_potential_energy(am))
        fd_force_1x = -(ep - em) / (2.0 * h)
        self.assertAlmostEqual(f0[1, 0], fd_force_1x, delta=max(1e-6, 1e-3 * abs(fd_force_1x)))


class TestThermalMcCleanroomAndTarisDeviceSimulateV022(unittest.TestCase):
    def test_thermal_mc_dag_audit_and_smoke(self) -> None:
        script = _REPO_ROOT / "scripts" / "check_cleanroom.py"
        proc = subprocess.run(
            [sys.executable, str(script), "--audit-libs"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        summary = json.loads(proc.stdout)
        self.assertTrue(
            summary["checks"]["thermal_mc_dag"]["passed"], msg=summary["checks"]["thermal_mc_dag"]
        )

        if kp.is_compiled():
            cl = kp.Cluster.dimer(bond_vec=(0.0, 0.0, 2.556), l_max=3, temperature_K=300.0)
            mc = kp.run_mc_frozen_phonon(
                cl,
                [150.0],
                [0.0, 30.0, 60.0],
                [0.0, 0.0, 0.0],
                mc_config=kp.MonteCarloThermalConfig(mode="isotropic_debye", n_configs=2, seed=11),
                solver_config=kp.SolverConfig(method="dense_lu", precision="fp64", device="cpu"),
                post_config=kp.PostConfig(device="cpu"),
            )
            self.assertEqual(mc.n_configs, 2)
            self.assertTrue(np.all(np.isfinite(mc.intensity)))
            self.assertTrue(np.all(mc.intensity > 0.0))
            self.assertTrue(np.all(mc.sample_u2_3d_A2 >= 0.0))

    @unittest.skipUnless(kp.is_compiled(), "Requires compiled _korringa C++/CUDA extension")
    def test_simulate_taris_device_mismatch_raises_92(self) -> None:
        cl = kp.Cluster.dimer(bond_vec=(0.0, 0.0, 2.55), l_max=3, temperature_K=0.0)
        pt = {
            "energies_ext_eV": np.array([150.0], dtype=np.float64),
            "k_tilde": np.array([6.5 + 0.08j], dtype=np.complex128),
            "imfp_A": np.array([6.25], dtype=np.float64),
            "delta_l": np.zeros((1, 1, 4), dtype=np.complex128),
            "atom_to_type": np.array([0, 0], dtype=np.int32),
            "v0_eV": 10.0,
            "v_mt0_eV": 0.0,
            "radial_dipole_minus": np.array([0.0j], dtype=np.complex128),
            "radial_dipole_plus": np.array([1.0 + 0.0j], dtype=np.complex128),
            "has_radial": True,
            "taris_device_ptrs": {
                "device_id": 999,
                "n_energies": 1,
                "n_prototypes": 1,
                "stride": 4,
                "d_k_eff": 0x10000,
                "d_t_plus": 0x20000,
                "d_t_minus": 0x20000,
            },
        }
        with self.assertRaises(RuntimeError) as ctx_err:
            kp.simulate(cl, [150.0], [0.0, 20.0], [0.0, 0.0], external_phases=pt, device="gpu")
        self.assertIn("92", str(ctx_err.exception))

        # Unsupported C-ABI option (circular_plus) must STILL check device_id strictly
        with self.assertRaises(RuntimeError) as ctx_err2:
            kp.simulate(
                cl,
                [150.0],
                [0.0, 20.0],
                [0.0, 0.0],
                external_phases=pt,
                device="gpu",
                pol_mode="circular_plus",
            )
        self.assertIn("92", str(ctx_err2.exception))

    def test_from_taris_keep_device_ptrs_and_simulate_gpu_if_available(self) -> None:
        if not _cuda_available():
            self.skipTest("CUDA GPU not available in korringa")
        taris_py = _find_taris_python()
        if taris_py is None:
            self.skipTest("Taris python path not found (set TARIS_PYTHON)")

        added = bool(str(taris_py)) and str(taris_py) not in sys.path
        if added:
            sys.path.insert(0, str(taris_py))
        try:
            import taris  # type: ignore[import-not-found]

            if not taris.gpu_available():
                self.skipTest("Taris GPU backend not available")

            cl = kp.cu_111(
                radius=3.0,
                depth=2.5,
                core_level="1s",
                l_max=4,
                emitter_depth_layers=1,
                V0_eV=10.0,
                temperature_K=0.0,
            )
            calc = taris.Calculator(
                spectroscopy="PED",
                xc="hl",
                relativity="sr",
                lmax_mode="imposed",
                imposed_lmax=4,
                backend="gpu",
            )
            t_res = calc.calculate(cl.to_taris(), kinetic_energy=[150.0], level="1s")
            if not hasattr(t_res.tmatrix, "device_ptrs"):
                self.skipTest("Taris build does not expose tmatrix.device_ptrs()")

            cl_dev, pt_dev = kp.from_taris((cl, t_res), keep_device_ptrs=True)
            self.assertIsNotNone(pt_dev.get("taris_device_ptrs"))
            view = kp.extract_taris_device_view(pt_dev)
            self.assertGreater(view["d_k_eff"], 0)
            self.assertGreater(view["d_t_plus"], 0)

            th = np.array([0.0, 20.0, 40.0, 60.0], dtype=np.float64)
            ph = np.zeros_like(th)

            res_gpu = kp.simulate(
                cl_dev,
                [150.0],
                th,
                ph,
                external_phases=pt_dev,
                device="gpu",
                solver_config=kp.SolverConfig(
                    precision="fp64", thermal_tmatrix=False, tol=1e-8, device="gpu"
                ),
            )
            self.assertTrue(res_gpu.metadata.get("taris_device_scan_used"))
            self.assertTrue(np.all(np.isfinite(res_gpu.intensity)))
            self.assertTrue(np.all(res_gpu.intensity > 0.0))

            cl_host, pt_host = kp.from_taris((cl, t_res), keep_device_ptrs=False)
            res_host = kp.simulate(
                cl_host,
                [150.0],
                th,
                ph,
                external_phases=pt_host,
                device="cpu",
                solver_config=kp.SolverConfig(
                    precision="fp64", thermal_tmatrix=False, tol=1e-8, device="cpu"
                ),
                post_config=kp.PostConfig(device="cpu"),
            )
            rp = metrics.pendry_r_factor(th, res_gpu.intensity, res_host.intensity, vi=10.0)
            self.assertLess(rp, 1e-5, msg=f"simulate GPU device_ptrs vs host R_P={rp}")
        finally:
            if added and str(taris_py) in sys.path:
                sys.path.remove(str(taris_py))


class TestGate2RegressionV022(unittest.TestCase):
    @unittest.skipUnless(kp.is_compiled(), "Requires compiled _korringa C++/CUDA extension")
    def test_fmm_propagator_update_positions_preserves_fmm_plan_and_apply_g0(self) -> None:
        cl = kp.cu_111(
            radius=3.5,
            depth=3.0,
            core_level="1s",
            l_max=3,
            emitter_depth_layers=1,
            temperature_K=0.0,
        )
        prop_cfg = kp.PropagatorConfig(mode="fmm", device="cpu")
        prop = kp.build_propagator(cl, 150.0, propagator_config=prop_cfg)
        self.assertTrue(
            hasattr(prop.plan, "max_p") or (isinstance(prop.plan, dict) and "max_p" in prop.plan),
            msg="build_propagator(mode='fmm') must build an FmmPlan",
        )

        rng = np.random.default_rng(13)
        x = rng.standard_normal(prop.n_dim) + 1j * rng.standard_normal(prop.n_dim)
        y0 = prop.apply_g0(x)
        self.assertEqual(y0.shape, (prop.n_dim,))

        new_pos = cl.positions.copy()
        new_pos[-1, 2] += 0.15
        prop.update_positions(new_pos)
        prop.clear_dirty()
        y_upd = prop.apply_g0(x)
        self.assertTrue(
            hasattr(prop.plan, "max_p") or (isinstance(prop.plan, dict) and "max_p" in prop.plan),
            msg="FmmPlan downgraded to RTRPlan after update_positions()",
        )

        cl_fresh = cl.copy()
        cl_fresh.update_positions(new_pos)
        prop_fresh = kp.build_propagator(
            cl_fresh,
            150.0,
            propagator_config=prop_cfg,
            external_phases=prop.tmat,
        )
        y_fresh = prop_fresh.apply_g0(x)
        rel_err = float(np.max(np.abs(y_upd - y_fresh)) / np.max(np.abs(y_fresh)))
        self.assertLess(rel_err, 1e-12)

    def test_cache_threaded_eviction_and_atomic_tmp_cleanup(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        from korringa.cache import _atomic_write_bytes

        with tempfile.TemporaryDirectory() as tmpd:
            cache = kp.KorringaCache(
                max_ram_entries=4,
                max_ram_bytes=4096,
                cache_dir=Path(tmpd) / "cache",
                enable_hdf5_spill=False,
            )

            def worker(tid: int) -> None:
                for i in range(10):
                    k = kp.KorringaCache.compute_key(("thread", tid, i))
                    cache.put(k, {"tid": tid, "i": i, "vec": np.full(64, float(tid * 10 + i))})
                    got = cache.get(k)
                    self.assertIsNotNone(got)
                    self.assertEqual(got["tid"], tid)

            with ThreadPoolExecutor(max_workers=6) as ex:
                list(ex.map(worker, range(6)))

            st = cache.stats()
            self.assertLessEqual(st["ram_entries"], 4)
            self.assertLessEqual(st["ram_bytes"], 4096)
            self.assertEqual(st["disk_entries"], 60)

            target = Path(tmpd) / "abort.npz"
            with self.assertRaises(RuntimeError):

                def _fail(fh):
                    fh.write(b"partial")
                    raise RuntimeError("abort write")

                _atomic_write_bytes(target, _fail)
            self.assertFalse(target.exists())
            self.assertEqual(list(Path(tmpd).glob("*.tmp")), [])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
