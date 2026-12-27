"""Sprint 2 (v0.1.4) Stream B hardening tests: KorringaConfig, from_taris(), CLI, and io_legacy."""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_DIR = _REPO_ROOT / "python"
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import korringa as kp
from korringa import cli, io_legacy
from korringa.config import KORRINGA_CONFIG_SCHEMA, KorringaConfig


def _make_mock_taris_bundle_npz(
    tmp_dir: Path,
    *,
    filename: str = "bundle.npz",
    has_radial: bool = True,
    tmatrix_symmetry: int | None = None,
    v0_snell: tuple[float, ...] = (11.4, 12.8),
) -> Path:
    energies = np.array([150.0, 200.0], dtype=np.float64)
    k_tilde = np.array([6.54 + 0.09j, 7.43 + 0.08j], dtype=np.complex128)
    base = np.array([0.52 + 0.01j, -0.31 + 0.02j, 0.14 + 0.005j, 0.04], dtype=np.complex128)
    delta = np.stack([np.stack([base, base * 0.85]) for _ in range(2)], axis=0)
    delta_minus = delta.copy()
    delta_minus[:, :, 0] = 0.0j
    delta_minus[:, :, 1:] *= 0.9
    t_edac = np.exp(1.0j * delta) * np.sin(delta)
    tm_edac = np.exp(1.0j * delta_minus) * np.sin(delta_minus)

    payload: dict[str, np.ndarray] = {
        "schema_version": np.asarray("taris.korringa_bundle/v1"),
        "taris_version": np.asarray("0.1.7"),
        "spectroscopy": np.asarray("PED"),
        "relativity": np.asarray("so"),
        "xc": np.asarray("hl"),
        "level": np.asarray("2p" if has_radial else ""),
        "energies_ext_ev": energies,
        "k_tilde_angstrom": k_tilde,
        "imfp_angstrom": 0.5 / np.imag(k_tilde),
        "v0_snell_ev": np.asarray(v0_snell, dtype=np.float64),
        "v_mt0_ev": np.asarray(-11.75, dtype=np.float64),
        "ef_tr_ev": np.asarray(8.5, dtype=np.float64),
        "atom_to_proto": np.array([0, 1], dtype=np.int32),
        "lmax_used": np.full((2, 2), 3, dtype=np.int32),
        "delta": delta,
        "delta_minus": delta_minus,
        "t": t_edac,
        "t_minus": tm_edac,
        "t_convention": np.asarray("edac"),
        "t_units": np.asarray("dimensionless"),
        "wave_convention": np.asarray("exp(+i*k*r)"),
        "has_radial": np.asarray(bool(has_radial), dtype=np.bool_),
        "e1": (
            np.tile(np.array([[0.02 + 0.01j, -0.08 + 0.03j]], dtype=np.complex128), (2, 1))
            if has_radial
            else np.zeros((2, 0), dtype=np.complex128)
        ),
        "e1_so": (
            np.tile(np.array([[0.0j, -0.07 + 0.02j]], dtype=np.complex128), (2, 1))
            if has_radial
            else np.zeros((2, 0), dtype=np.complex128)
        ),
        "e2": np.zeros((2, 3 if has_radial else 0), dtype=np.complex128),
        "e2_so": np.zeros((2, 3 if has_radial else 0), dtype=np.complex128),
        "e1_units": np.asarray("Bohr^{5/2}"),
        "e2_units": np.asarray("Bohr^{7/2}"),
        "e1_includes_phase_factor": np.asarray(True, dtype=np.bool_),
        "radial_n0": np.asarray(2 if has_radial else -1, dtype=np.int32),
        "radial_l0": np.asarray(1 if has_radial else -1, dtype=np.int32),
        "radial_proto_idx": np.asarray(0 if has_radial else -1, dtype=np.int32),
        "radial_s02": np.asarray(0.88, dtype=np.float64),
        "positions_angstrom": np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.556]], dtype=np.float64),
        "symbols": np.asarray(["Cu", "Cu"], dtype=str),
        "atomic_numbers": np.array([29, 29], dtype=np.int32),
        "absorber_index": np.asarray(0, dtype=np.int32),
        "z_surf_angstrom": np.asarray(2.95, dtype=np.float64),
        "temperature_K": np.asarray(275.0, dtype=np.float64),
        "debye_temp_K": np.asarray(343.0, dtype=np.float64),
        "metadata_json": np.asarray(json.dumps({"source": "v014_test", "slab": "Cu_dimer"})),
    }
    if tmatrix_symmetry is not None:
        payload["tmatrix_symmetry"] = np.asarray(int(tmatrix_symmetry), dtype=np.int32)
    out_p = tmp_dir / filename
    np.savez_compressed(str(out_p), **payload)
    return out_p


class TestImportAndCompatSurface(unittest.TestCase):
    def test_import_korringa_strictly_numpy_only_and_acyclic(self) -> None:
        code = (
            "import sys; sys.path.insert(0, %r); "
            "from korringa.config import KorringaConfig; "
            "import korringa as kp; "
            "forbidden = [m for m in ('ase', 'scipy', 'h5py', 'matplotlib', 'nanobind', "
            "'torch', 'jax', 'lmfit', 'cma', 'pymatgen', 'taris') if m in sys.modules]; "
            "assert not forbidden, f'Forbidden imports loaded: {forbidden}'; "
            "assert kp.KorringaConfig is KorringaConfig; "
            "assert kp.PotentialConfig is __import__('korringa.config', fromlist=['PotentialConfig']).PotentialConfig"
        ) % str(_PY_DIR)
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_exports_and_version_fallback_014(self) -> None:
        import re

        cmake_txt = (_REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        m = re.search(r"project\s*\(\s*korringa\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)", cmake_txt)
        self.assertIsNotNone(m, msg="Could not parse project(korringa VERSION ...) from CMakeLists.txt")
        assert m is not None
        expected_version = m.group(1)

        self.assertIn("KorringaConfig", kp.__all__)
        self.assertIn("from_taris", kp.__all__)
        self.assertGreaterEqual(len(kp.__all__), 86)
        self.assertTrue(hasattr(kp, "_require_extension"))
        self.assertIn(
            f'return "{expected_version}"',
            (_PY_DIR / "korringa" / "__init__.py").read_text(encoding="utf-8"),
        )
        # Verify runtime version fallback matches CMakeLists.txt when _C and metadata are absent
        code = "\n".join(
            [
                "import importlib.metadata, sys",
                f"sys.path.insert(0, {str(_PY_DIR)!r})",
                "import korringa as kp",
                "kp._C = None",
                "def _miss(name): raise importlib.metadata.PackageNotFoundError(name)",
                "importlib.metadata.version = _miss",
                f"assert kp._resolve_version() == {expected_version!r}, kp._resolve_version()",
            ]
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


class TestKorringaConfig(unittest.TestCase):
    def test_roundtrip_as_dict_and_json_with_complex_pol_vec(self) -> None:
        s2 = 1.0 / math.sqrt(2.0)
        cfg = KorringaConfig(
            potential=kp.PotentialConfig(l_max=12, xc_model="xalpha", adaptive_lmax=True, l_max_min=5),
            propagator=kp.PropagatorConfig(mode="shell_gemm", precision="fp64"),
            fmm=kp.FmmConfig(leaf_max_atoms=32, multipole_order=10, mac_theta=0.45),
            solver=kp.SolverConfig(formulation="reciprocity", method="fgmres_p3_ord2", tol=1e-6),
            post=kp.PostConfig(
                pol_mode="fixed_linear",
                use_pol_vec=True,
                pol_vec=(s2, 1.0j * s2, 0.0),
                barrier_model="jennings_image",
            ),
            cluster={"builder": "cu_111", "radius": 5.5, "l_max": 12},
            scan={"type": "polar", "energy_eV": 200.0, "theta_min_deg": 0.0, "theta_max_deg": 70.0},
            domains={"symmetry": "C3v"},
            metadata={"tag": "roundtrip_test"},
        )
        cfg.validate()

        as_d = cfg.as_dict()
        self.assertEqual(as_d["@class"], "KorringaConfig")
        self.assertEqual(as_d["@module"], "korringa.config")
        self.assertEqual(as_d["schema_version"], KORRINGA_CONFIG_SCHEMA)
        self.assertEqual(as_d["post"]["pol_vec"][1], {"real": 0.0, "imag": s2})
        # Ensure pure JSON-serializability
        json.dumps(as_d, allow_nan=False)

        rt_dict = KorringaConfig.from_dict(as_d)
        self.assertEqual(rt_dict, cfg)

        json_str = cfg.to_json()
        rt_str = KorringaConfig.from_json(json_str)
        self.assertEqual(rt_str, cfg)

        with tempfile.TemporaryDirectory() as tmpd:
            cfg_path = Path(tmpd) / "nested" / "korringa_cfg.json"
            cfg.to_json(cfg_path)
            self.assertTrue(cfg_path.is_file())
            rt_file = KorringaConfig.from_json(cfg_path)
            self.assertEqual(rt_file, cfg)

        # Partial dict fills defaults cleanly
        minimal = KorringaConfig.from_dict({"potential": {"l_max": 6}})
        self.assertEqual(minimal.potential.l_max, 6)
        self.assertEqual(minimal.solver.method, "auto")

    def test_validation_rejects_bad_types_enums_ranges_unknown_and_deprecated_keys(self) -> None:
        # Unknown top-level key
        with self.assertRaisesRegex(ValueError, "Unknown top-level key"):
            KorringaConfig.from_dict({"unexpected_section": {}})

        # Deprecated top-level keys
        for dep_key in ("pot", "prop", "solv", "material", "config_version"):
            with self.assertRaisesRegex(ValueError, "Deprecated"):
                KorringaConfig.from_dict({dep_key: {}})

        # Unknown & deprecated nested keys
        with self.assertRaisesRegex(ValueError, "Unknown key"):
            KorringaConfig.from_dict({"potential": {"nonexistent_field": 1}})
        with self.assertRaisesRegex(ValueError, "Deprecated key"):
            KorringaConfig.from_dict({"potential": {"screening": "neutral"}})

        # Bad schema version
        with self.assertRaisesRegex(ValueError, "schema_version"):
            KorringaConfig.from_dict({"schema_version": "bad/v0"})

        # Bad enums
        for bad_patch in (
            {"potential": {"xc_model": "invalid_xc"}},
            {"propagator": {"mode": "unknown_prop"}},
            {"solver": {"method": "not_a_solver"}},
            {"solver": {"formulation": "backward"}},
            {"post": {"barrier_model": "magic_wall"}},
            {"post": {"pol_mode": "elliptical_magic"}},
            {"scan": {"type": "azimuthal_bad"}},
        ):
            with self.assertRaises(ValueError):
                KorringaConfig.from_dict(bad_patch)

        # Valid upper choices (3 = vector_rre / RadialShell)
        cfg_mode3 = KorringaConfig.from_dict(
            {
                "propagator": {"edgedp_extrap_mode": 3},
                "solver": {"dag_ordering": 3},
            }
        )
        self.assertEqual(cfg_mode3.propagator.edgedp_extrap_mode, 3)
        self.assertEqual(cfg_mode3.solver.dag_ordering, 3)

        # Out-of-range & bool-as-int checks
        for bad_patch in (
            {"potential": {"l_max": -1}},
            {"potential": {"l_max": 100}},
            {"potential": {"l_max": 6, "l_max_min": 8}},
            {"potential": {"l_max": True}},  # bool is a subclass of int in Python!
            {"potential": {"radial_grid_points": 2}},
            {"propagator": {"edgedp_extrap_mode": 4}},
            {"propagator": {"edgedp_extrap_mode": -1}},
            {"solver": {"dag_ordering": 4}},
            {"solver": {"dag_ordering": -1}},
            {"solver": {"tol": 0.0}},
            {"solver": {"tol": 1.5}},
            {"fmm": {"multipole_order": 0}},
            {"fmm": {"mac_theta": 0.0}},
            {"post": {"pol_vec": [1.0, 0.0]}},
            {"post": {"pol_vec": [float("nan"), 0.0, 1.0]}},
        ):
            with self.assertRaises(ValueError):
                KorringaConfig.from_dict(bad_patch)

    def test_all_six_presets(self) -> None:
        presets = {
            "ped": KorringaConfig.for_ped(),
            "xpd": KorringaConfig.for_xpd(),
            "phd": KorringaConfig.for_phd(),
            "leed": KorringaConfig.for_leed(),
            "arpefs": KorringaConfig.for_arpefs(),
            "haxpes": KorringaConfig.for_haxpes(),
        }
        for name, cfg in presets.items():
            cfg.validate()
            self.assertEqual(cfg.metadata.get("preset"), name)
            rt = KorringaConfig.from_json(cfg.to_json())
            self.assertEqual(rt, cfg)
        self.assertEqual(presets["leed"].metadata.get("has_radial"), False)
        self.assertTrue(presets["haxpes"].potential.scalar_relativistic)
        self.assertTrue(presets["haxpes"].potential.adaptive_lmax)
        self.assertEqual(presets["xpd"].scan["type"], "stereographic")
        self.assertEqual(presets["phd"].scan["type"], "energy")


class TestFromTarisAndResultSchema(unittest.TestCase):
    def test_from_taris_in_memory_and_tuple(self) -> None:
        dl = np.array([[[0.5, -0.2, 0.1]], [[0.45, -0.18, 0.09]]], dtype=np.complex128)
        k_angs = np.array([6.1 + 0.08j, 6.9 + 0.07j], dtype=np.complex128)
        mock_tc = SimpleNamespace(
            symbols=["Cu", "Cu"],
            positions_angstrom=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.556]], dtype=np.float64),
            absorber_index=0,
            core_hole_labels=["2p", None],
            z_surf_angstrom=3.15,
            temperature_K=220.0,
            debye_temp_K=343.0,
            metadata={"source": "mock_taris"},
        )
        mock_tm = SimpleNamespace(
            energies_ev=np.array([150.0, 200.0]),
            k_tilde_angstrom=k_angs,
            imfp_angstrom=0.5 / np.imag(k_angs),
            v0_snell_ev=np.array([11.3, 12.1]),
            v_mt0_ev=-10.2,
            delta_all=dl,
            lmax_used=np.array([[2], [2]], dtype=np.int32),
            rel_mode="sr",
        )
        mock_rad = SimpleNamespace(
            l0=1,
            e1=np.array([[0.01, -0.05], [0.02, -0.04]], dtype=np.complex128),
        )
        mock_res = SimpleNamespace(
            cluster=mock_tc,
            tmatrix=mock_tm,
            muffintin=SimpleNamespace(atom_to_proto=np.array([0, 0], dtype=np.int32)),
            radial=mock_rad,
            level="2p",
        )

        cl1, pt1 = kp.from_taris(mock_res)
        self.assertIsInstance(cl1, kp.Cluster)
        self.assertEqual(cl1.n_atoms, 2)
        self.assertEqual(cl1.emitter.core_level, "2p")
        self.assertAlmostEqual(cl1.z_surf, 3.15)
        self.assertAlmostEqual(cl1.temperature_K, 220.0)
        self.assertAlmostEqual(cl1.debye_temp_K, 343.0)  # type: ignore[arg-type]
        self.assertAlmostEqual(cl1.V0_eV, 11.3)
        self.assertEqual(cl1.l_max, 2)
        self.assertEqual(cl1.metadata["source"], "mock_taris")
        np.testing.assert_allclose(pt1["k_tilde"], k_angs)
        np.testing.assert_allclose(pt1["v0_per_energy_eV"], [11.3, 12.1])
        self.assertTrue(pt1["has_radial"])

        # (TarisCluster, TarisResult) tuple + overrides
        mock_res_no_cl = SimpleNamespace(
            tmatrix=mock_tm,
            muffintin=SimpleNamespace(atom_to_proto=np.array([0, 0], dtype=np.int32)),
            radial=mock_rad,
            level="2p",
        )
        with self.assertRaisesRegex(ValueError, "cluster"):
            kp.from_taris(mock_res_no_cl)

        cl2, pt2 = kp.from_taris(
            (mock_tc, mock_res_no_cl),
            core_level="3p",
            l_max=4,
            v0_eV=14.0,
            temperature_K=100.0,
        )
        self.assertEqual(cl2.emitter.core_level, "3p")
        self.assertEqual(cl2.l_max, 4)
        self.assertAlmostEqual(cl2.V0_eV, 14.0)
        self.assertAlmostEqual(cl2.temperature_K, 100.0)
        self.assertEqual(pt2["l_max"], 4)
        self.assertAlmostEqual(pt2["v0_eV"], 14.0)

    def test_from_taris_npz_bundle_and_dir_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            bp = _make_mock_taris_bundle_npz(td, v0_snell=(11.4, 12.8))
            cl, pt = kp.from_taris(bp)
            self.assertEqual(cl.n_atoms, 2)
            self.assertEqual(cl.symbols, ["Cu", "Cu"])
            self.assertEqual(cl.emitter_index, 0)
            self.assertEqual(cl.emitter.core_level, "2p")
            self.assertAlmostEqual(cl.z_surf, 2.95)
            self.assertAlmostEqual(cl.temperature_K, 275.0)
            self.assertAlmostEqual(cl.debye_temp_K, 343.0)  # type: ignore[arg-type]
            self.assertAlmostEqual(cl.V0_eV, 11.4)
            self.assertEqual(cl.l_max, 3)
            self.assertEqual(cl.metadata["source"], "v014_test")
            self.assertTrue(pt["has_radial"])
            self.assertEqual(pt["positions_angstrom"].shape, (2, 3))
            self.assertEqual(pt["symbols"], ["Cu", "Cu"])

            # Exported Taris directory without geometry must raise clear ValueError if cluster=None
            exp_dir = td / "taris_edac_dir"
            exp_dir.mkdir()
            dl = np.array([[0.3 + 0.01j, -0.1, 0.05]], dtype=np.complex128)
            io_legacy.write_edac_phase_file(exp_dir / "phases_proto_0_Cu.dat", [150.0], dl)
            with self.assertRaisesRegex(ValueError, "cluster"):
                kp.from_taris(exp_dir)

            cl_dir, pt_dir = kp.from_taris(exp_dir, cluster=cl)
            self.assertIs(cl_dir, cl)
            self.assertEqual(pt_dir["tmatrix_symmetry"], io_legacy.TMATRIX_SYMMETRY_RECIPROCAL_ORBITAL)

    def test_from_taris_live_taris_env_gated(self) -> None:
        env_py = os.environ.get("TARIS_PYTHON")
        taris_py = Path(env_py) if env_py else None
        if importlib.util.find_spec("taris") is None and not (taris_py is not None and taris_py.is_dir()):
            self.skipTest("TARIS_PYTHON not set and `taris` not installed")
        added = False
        if taris_py is not None and taris_py.is_dir() and str(taris_py) not in sys.path:
            sys.path.insert(0, str(taris_py))
            added = True
        try:
            import taris  # type: ignore[import-not-found]

            tc = taris.make_fcc_cluster("Cu", 3.615, 3.8, core_hole_label="2p")
            calc = taris.Calculator(
                spectroscopy="PED", xc="hl", relativity="sr", lmax_mode="imposed", imposed_lmax=5
            )
            res = calc.calculate(tc, kinetic_energy=[150.0], level="2p")
            cl, pt = kp.from_taris(res)
            self.assertEqual(cl.n_atoms, tc.n_atoms)
            self.assertAlmostEqual(cl.V0_eV, float(res.tmatrix.v0_snell_ev[0]))
            np.testing.assert_allclose(pt["k_tilde"], res.tmatrix.k_tilde_angstrom, rtol=1e-14)
        finally:
            if added and str(taris_py) in sys.path:
                sys.path.remove(str(taris_py))

    def test_simulation_result_to_npz_schema_version_allow_pickle_false(self) -> None:
        res = kp.SimulationResult(
            scan_type="polar",
            energies_eV=np.array([150.0]),
            theta_deg=np.array([0.0, 30.0, 60.0]),
            phi_deg=np.zeros(3),
            intensity=np.array([1.2, 0.9, 1.1]),
            intensity_direct=np.array([1.0, 1.0, 1.0]),
            metadata={"tag": "npz_schema"},
        )
        with tempfile.TemporaryDirectory() as tmpd:
            out_npz = Path(tmpd) / "result.npz"
            res.to_npz(out_npz)
            with np.load(str(out_npz), allow_pickle=False) as data:
                self.assertIn("schema_version", data.files)
                self.assertEqual(str(data["schema_version"].item()), "korringa.result/v1")
                meta_payload = json.loads(str(data["metadata_json"].item()))
                self.assertEqual(meta_payload["schema_version"], "korringa.result/v1")
                self.assertEqual(meta_payload["metadata"]["tag"], "npz_schema")
                np.testing.assert_allclose(data["intensity"], [1.2, 0.9, 1.1])


class TestCliHardening(unittest.TestCase):
    def test_cli_version_and_info_flags(self) -> None:
        env = {**os.environ, "PYTHONPATH": str(_PY_DIR)}

        p_ver = subprocess.run(
            [sys.executable, "-m", "korringa", "version"], env=env, capture_output=True, text=True
        )
        self.assertEqual(p_ver.returncode, 0, msg=p_ver.stderr)
        self.assertTrue(p_ver.stdout.strip().startswith("korringa "))
        self.assertIn(kp.version(), p_ver.stdout)

        p_ver_j = subprocess.run(
            [sys.executable, "-m", "korringa", "version", "--json"], env=env, capture_output=True, text=True
        )
        self.assertEqual(p_ver_j.returncode, 0, msg=p_ver_j.stderr)
        ver_payload = json.loads(p_ver_j.stdout)
        self.assertEqual(ver_payload["version"], kp.version())
        self.assertIn("compiled", ver_payload)

        for cmd in (["info"], ["info", "--json"]):
            p_info = subprocess.run(
                [sys.executable, "-m", "korringa", *cmd], env=env, capture_output=True, text=True
            )
            self.assertEqual(p_info.returncode, 0, msg=p_info.stderr)
            info_payload = json.loads(p_info.stdout)
            self.assertEqual(info_payload["version"], kp.version())
            self.assertIn("compiled", info_payload)

        p_txt = subprocess.run(
            [sys.executable, "-m", "korringa", "info", "--text"], env=env, capture_output=True, text=True
        )
        self.assertEqual(p_txt.returncode, 0, msg=p_txt.stderr)
        self.assertIn("korringa", p_txt.stdout)

    def test_run_config_validates_korringa_config_and_runs(self) -> None:
        # Bad schema key in KorringaConfig JSON must fail fast even before solver dispatch
        with self.assertRaisesRegex(ValueError, "Unknown top-level key"):
            cli.run_config(
                {
                    "schema_version": KORRINGA_CONFIG_SCHEMA,
                    "cluster": {"builder": "cu_111", "radius": 4.0},
                    "bogus": 123,
                }
            )

        if not kp.is_compiled():
            self.skipTest("_korringa compiled extension required for run_config execution")

        with tempfile.TemporaryDirectory() as tmpd:
            out_npz = Path(tmpd) / "cli_kc_out.npz"
            kc = KorringaConfig.for_ped(
                l_max=4,
                device="cpu",
                method="dense_lu",
                cluster={"builder": "cu_111", "radius": 4.0, "shape": "paraboloid", "l_max": 4},
                scan={
                    "type": "polar",
                    "energy_eV": 150.0,
                    "theta_min_deg": 0.0,
                    "theta_max_deg": 40.0,
                    "theta_step_deg": 20.0,
                },
            )
            kc.metadata["output"] = str(out_npz)
            res1 = cli.run_config(kc)
            self.assertTrue(out_npz.is_file())
            self.assertTrue(np.all(np.isfinite(res1.intensity)))

            cfg_json = Path(tmpd) / "kc.json"
            kc.to_json(cfg_json)
            res2 = cli.run_config(json.loads(cfg_json.read_text(encoding="utf-8")))
            np.testing.assert_allclose(res2.intensity, res1.intensity, rtol=1e-12, atol=1e-14)


class TestTmatrixSymmetryAndLegacyParsers(unittest.TestCase):
    def test_tmatrix_symmetry_propagation_all_six_loaders(self) -> None:
        dl = np.array([[[0.3 + 0.01j, -0.1, 0.04]], [[0.25 + 0.01j, -0.08, 0.03]]], dtype=np.complex128)
        cu = kp.cu_111(radius=3.5, l_max=2, emitter_depth_layers=1)

        # 1. to_korringa_phase_table
        pt_def = io_legacy.to_korringa_phase_table({"energies_ext_eV": [150.0, 200.0], "delta_l": dl})
        self.assertEqual(pt_def["tmatrix_symmetry"], -1)
        for sym in (-1, 0, 1, 2):
            pt_s = io_legacy.to_korringa_phase_table(
                {"energies_ext_eV": [150.0, 200.0], "delta_l": dl},
                tmatrix_symmetry=sym,
            )
            self.assertEqual(pt_s["tmatrix_symmetry"], sym)
        self.assertEqual(
            io_legacy.to_korringa_phase_table(
                {"energies_ext_eV": [150.0, 200.0], "delta_l": dl},
                tmatrix_symmetry="reciprocal_kramers",
            )["tmatrix_symmetry"],
            2,
        )
        with self.assertRaises(ValueError):
            io_legacy.to_korringa_phase_table(
                {"energies_ext_eV": [150.0, 200.0], "delta_l": dl},
                tmatrix_symmetry=99,
            )

        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)

            # 2. load_taris_bundle
            bp_auto = _make_mock_taris_bundle_npz(td, filename="auto.npz")
            self.assertEqual(io_legacy.load_taris_bundle(bp_auto)["tmatrix_symmetry"], -1)
            for sym in (-1, 0, 1, 2):
                bp_s = _make_mock_taris_bundle_npz(td, filename=f"sym_{sym}.npz", tmatrix_symmetry=sym)
                self.assertEqual(io_legacy.load_taris_bundle(bp_s)["tmatrix_symmetry"], sym)
                # 3. load_taris_scattering_inputs (.npz)
                self.assertEqual(io_legacy.load_taris_scattering_inputs(bp_s)["tmatrix_symmetry"], sym)

            # 4. load_mscd_scattering_inputs
            k_grid = np.array([6.0, 7.0], dtype=np.float64)
            ps_p = td / "ps_cu.txt"
            io_legacy.write_mscd_phase_file(ps_p, k_grid, dl[:, 0, :], l_max=2)
            pt_mscd_def = io_legacy.load_mscd_scattering_inputs(ps_p, cluster=cu)
            self.assertEqual(pt_mscd_def["tmatrix_symmetry"], 1)
            self.assertFalse(pt_mscd_def["has_radial"])
            self.assertEqual(
                io_legacy.load_mscd_scattering_inputs(ps_p, cluster=cu, tmatrix_symmetry=2)[
                    "tmatrix_symmetry"
                ],
                2,
            )

            # 5. load_edac_scattering_inputs
            ed_p = td / "scat_cu.dat"
            io_legacy.write_edac_phase_file(ed_p, [150.0, 200.0], dl[:, 0, :], l_max=2)
            pt_ed_def = io_legacy.load_edac_scattering_inputs(ed_p, cluster=cu)
            self.assertEqual(pt_ed_def["tmatrix_symmetry"], 1)
            self.assertFalse(pt_ed_def["has_radial"])
            self.assertEqual(
                io_legacy.load_edac_scattering_inputs(ed_p, cluster=cu, tmatrix_symmetry=0)[
                    "tmatrix_symmetry"
                ],
                0,
            )

            # 6. load_phagen_scattering_inputs
            k_ph = complex(6.4, 0.08)
            t_ms = np.sin(dl[0, 0]) * np.exp(1.0j * dl[0, 0])
            tl_p = td / "tmatrix.tl"
            tl_lines = [f"{cu.n_atoms:9d}{1:9d}{1:9d}{2:9d}{0:9d}"]
            tl_lines.extend(
                "".join(f"{2:9d}" for _ in range(min(4, cu.n_atoms - off))) for off in range(0, cu.n_atoms, 4)
            )
            for ia in range(cu.n_atoms):
                tl_lines.append(f" ATOM {ia + 1}")
                for lv in range(3):
                    tl_lines.append(
                        f" {k_ph.real:.8f} {-k_ph.imag:.8f} {t_ms[lv].real:.8f} {-t_ms[lv].imag:.8f}"
                    )
            tl_p.write_text("\n".join(tl_lines) + "\n", encoding="utf-8")
            pt_ph_def = io_legacy.load_phagen_scattering_inputs(tl_p, cluster=cu)
            self.assertEqual(pt_ph_def["tmatrix_symmetry"], 1)
            self.assertFalse(pt_ph_def["has_radial"])
            self.assertEqual(
                io_legacy.load_phagen_scattering_inputs(tl_p, cluster=cu, tmatrix_symmetry=2)[
                    "tmatrix_symmetry"
                ],
                2,
            )

    def test_phagen_and_mscd_edge_cases(self) -> None:
        # 1. PHAGEN: empty lines, multi-energy banner, n_atoms=1, tight exponents/D notation, has_radial=False vs True
        k1 = complex(6.2, 0.09)
        k2 = complex(7.1, 0.07)
        d1 = np.array([0.4 + 0.01j, -0.2 + 0.005j], dtype=np.complex128)
        d2 = np.array([0.3 + 0.02j, -0.15 + 0.004j], dtype=np.complex128)
        t1 = np.sin(d1) * np.exp(1.0j * d1)
        t2 = np.sin(d2) * np.exp(1.0j * d2)
        tl_edge = "\n".join(
            [
                "# header comment",
                "        1        2        1        2        0",
                "",
                "KINETIC ENERGY POINT   1 :   150.000 eV",
                "        1",
                "--------------------------  ATOM   1  -----------------------",
                f" {k1.real:.8f}{-k1.imag:.8f} {t1[0].real:.8E}{-t1[0].imag:.8E}".replace("E", "D"),
                f" {k1.real:.8f}{-k1.imag:.8f} {t1[1].real:.8E}{-t1[1].imag:.8E}",
                "",
                "KINETIC ENERGY POINT   2 :   200.000 eV",
                "        1",
                "--------------------------  ATOM   1  -----------------------",
                f" {k2.real:.8f}{-k2.imag:.8f} {t2[0].real:.8E}{-t2[0].imag:.8E}",
                f" {k2.real:.8f}{-k2.imag:.8f} {t2[1].real:.8E}{-t2[1].imag:.8E}",
                "",
            ]
        )
        p_no_rad = io_legacy.parse_phagen_tl(tl_edge, n_atoms=None)
        self.assertEqual(p_no_rad["delta_l"].shape, (2, 1, 2))
        self.assertFalse(p_no_rad["has_radial"])
        np.testing.assert_allclose(p_no_rad["k_tilde"], [k1, k2], atol=1e-7)
        np.testing.assert_allclose(p_no_rad["delta_l"][0, 0], d1, atol=1e-6)
        np.testing.assert_allclose(p_no_rad["delta_l"][1, 0], d2, atol=1e-6)

        rad_edge = "\n".join(
            [f"hdr {i}" for i in range(7)]
            + [
                "",
                " 3.50000000E-01-1.50000000E-01 8.00000000D-01-2.50000000D-01",
                " 2.50000000E-01-1.00000000E-01 6.00000000E-01-2.00000000E-01",
            ]
        )
        p_with_rad = io_legacy.parse_phagen_tl(tl_edge, n_atoms=1, rad_path_or_str=rad_edge)
        self.assertTrue(p_with_rad["has_radial"])
        np.testing.assert_allclose(p_with_rad["radial_dipole_minus"], [0.35 + 0.15j, 0.25 + 0.10j], atol=1e-7)
        np.testing.assert_allclose(p_with_rad["radial_dipole_plus"], [0.80 + 0.25j, 0.60 + 0.20j], atol=1e-7)

        # 2. MSCD phase file: empty lines + tight scientific notation without spaces + has_radial=False
        mscd_ps_txt = "\n".join(
            [
                "   711    10     2     datakind beginning-row linenumbers",
                "----------------------------------------------------------------",
                "Cu phase shifts",
                "        2        3",
                "",
                "   5.0000 3.000000e-01-1.000000e-01 5.000000e-02",
                "",
                "   7.0000 5.000000D-01-2.000000D-01-9.000000D-02",
                "",
            ]
        )
        p_ms_ps = io_legacy.parse_mscd_phase_file(mscd_ps_txt)
        self.assertFalse(p_ms_ps["has_radial"])
        np.testing.assert_allclose(p_ms_ps["k_int_A"], [5.0, 7.0])
        np.testing.assert_allclose(
            p_ms_ps["delta_l"].real, [[0.3, -0.1, 0.05], [0.5, -0.2, -0.09]], atol=1e-12
        )

        # 3. MSCD rmat file: empty lines + tight scientific notation + has_radial=True
        mscd_rm_txt = "\n".join(
            [
                "   721    10     2     datakind",
                "----------------------------------------------------------------",
                "        binding energy = 7.500e+01 eV",
                "            k     R(li+1)    phase(li+1)     R(li-1)    phase(li-1)",
                "",
                "       5.0000 8.00000e-01-0.2500 2.00000e-01-0.4000",
                "",
                "       7.0000 5.00000D-01 0.1500 1.20000D-01-0.6000",
            ]
        )
        p_ms_rm = io_legacy.parse_mscd_rmat_file(mscd_rm_txt)
        self.assertTrue(p_ms_rm["has_radial"])
        self.assertAlmostEqual(p_ms_rm["e_bind_eV"], 75.0)
        np.testing.assert_allclose(p_ms_rm["k_int_A"], [5.0, 7.0])
        np.testing.assert_allclose(
            p_ms_rm["radial_dipole_plus"],
            [0.8 * np.exp(-0.25j), 0.5 * np.exp(0.15j)],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            p_ms_rm["radial_dipole_minus"],
            [0.2 * np.exp(-0.40j), 0.12 * np.exp(-0.60j)],
            atol=1e-12,
        )


class TestGate2RegressionProbes(unittest.TestCase):
    def test_edgedp_rejects_has_radial_false(self) -> None:
        if not kp.is_compiled():
            self.skipTest("_korringa compiled extension required")
        cl = kp.cu_111(radius=4.5, l_max=3, emitter_depth_layers=1)
        dl = np.zeros((1, 1, 4), dtype=np.complex128)
        dl[0, 0, 0] = 0.4 + 0.01j
        dl[0, 0, 1] = -0.2 + 0.01j
        ext = {"energies_ext_eV": [150.0], "delta_l": dl, "has_radial": False}
        for method in ("edgedp", "edgedp_dag"):
            with self.subTest(method=method):
                with self.assertRaises((ValueError, RuntimeError)):
                    kp.simulate(
                        cl,
                        [150.0],
                        [0.0, 30.0],
                        [0.0, 0.0],
                        external_phases=ext,
                        device="auto",
                        method=method,
                    )

    def test_edgedp_rejects_nonfinite_phases_without_crash(self) -> None:
        if not kp.is_compiled():
            self.skipTest("_korringa compiled extension required")
        cl = kp.cu_111(radius=4.5, l_max=3, emitter_depth_layers=1)
        dl = np.zeros((1, 1, 4), dtype=np.complex128)
        dl[0, 0, 0] = 0.4 + 0.01j
        dl[0, 0, 1] = complex(float("nan"), 0.01)
        for method in ("edgedp", "edgedp_dag"):
            with self.subTest(case="delta_nan", method=method):
                with self.assertRaises((ValueError, RuntimeError)):
                    kp.simulate(
                        cl,
                        [150.0],
                        [0.0, 30.0],
                        [0.0, 0.0],
                        external_phases={"energies_ext_eV": [150.0], "delta_l": dl},
                        device="cpu",
                        method=method,
                    )

        # Run k_tilde=NaN in a subprocess so a C++ SIGABRT cannot terminate the test runner.
        for method in ("edgedp", "edgedp_dag"):
            with self.subTest(case="ktilde_nan", method=method):
                code = "\n".join(
                    [
                        "import sys",
                        f"sys.path.insert(0, {str(_PY_DIR)!r})",
                        "import numpy as np, korringa as kp",
                        "cl = kp.cu_111(radius=4.5, l_max=3, emitter_depth_layers=1)",
                        "dl = np.zeros((1, 1, 4), dtype=np.complex128)",
                        "dl[0, 0, 0] = 0.4 + 0.01j",
                        "ext = {'energies_ext_eV': [150.0], 'delta_l': dl, 'k_tilde': [complex(float('nan'), 0.08)]}",
                        f"kp.simulate(cl, [150.0], [0.0, 30.0], [0.0, 0.0], external_phases=ext, device='cpu', method={method!r})",
                    ]
                )
                proc = subprocess.run(
                    [sys.executable, "-c", code], capture_output=True, text=True, check=False
                )
                self.assertGreater(
                    proc.returncode,
                    0,
                    msg=f"{method} with NaN k_tilde returned rc={proc.returncode} (stderr={proc.stderr!r})",
                )

    def test_tmatrix_to_delta_l_does_not_mask_nan_as_zero(self) -> None:
        t_bad = np.array([[[0.1 + 0.1j, complex(float("nan"), 0.0), 0.0, 0.0]]], dtype=np.complex128)
        for conv in ("kkr", "edac", "phagen"):
            with self.subTest(convention=conv):
                try:
                    dl = io_legacy.tmatrix_to_delta_l(t_bad, convention=conv)
                except ValueError:
                    continue
                self.assertTrue(
                    np.isnan(dl[0, 0, 1].real) or np.isnan(dl[0, 0, 1].imag),
                    msg=f"tmatrix_to_delta_l({conv!r}) masked NaN to {dl[0, 0, 1]!r}",
                )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
