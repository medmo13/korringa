"""v0.1.7 documentation, fixed-z_surf slab convergence, Taris parity polish, and hygiene tests."""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
import xml.etree.ElementTree as ET

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_DIR = _REPO_ROOT / "python"
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import korringa as kp
from korringa.config import KORRINGA_CONFIG_SCHEMA, KorringaConfig

_FORBIDDEN_LEGACY = "".join(("velox", "ped"))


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


def _extract_mkdocs_nav_md_targets(mkdocs_text: str) -> list[str]:
    targets: list[str] = []
    in_nav = False
    for raw_ln in mkdocs_text.splitlines():
        if re.match(r"^nav\s*:\s*$", raw_ln):
            in_nav = True
            continue
        if in_nav:
            if raw_ln and not raw_ln[0].isspace() and not raw_ln.startswith("#"):
                break
            m = re.search(r":\s*([A-Za-z0-9_./-]+\.md)\s*$", raw_ln)
            if m:
                targets.append(m.group(1))
    return targets


class TestDocsAndCommunityInfraV017(unittest.TestCase):
    def test_mkdocs_nav_assets_and_github_templates(self) -> None:
        mkdocs_yml = _REPO_ROOT / "mkdocs.yml"
        self.assertTrue(mkdocs_yml.is_file(), "mkdocs.yml missing")
        mk_text = mkdocs_yml.read_text(encoding="utf-8")

        nav_targets = _extract_mkdocs_nav_md_targets(mk_text)
        expected_pages = {
            "index.md",
            "installation.md",
            "quickstart.md",
            "physics.md",
            "solvers.md",
            "gpu.md",
            "taris.md",
            "api.md",
            "verification.md",
        }
        self.assertTrue(
            expected_pages.issubset(set(nav_targets)),
            msg=f"Missing nav pages: {expected_pages - set(nav_targets)}",
        )
        for rel_md in nav_targets:
            p = _REPO_ROOT / "docs" / rel_md
            self.assertTrue(p.is_file(), f"Missing docs page: {p}")
            self.assertGreater(p.stat().st_size, 0, f"Empty docs page: {p}")

        mathjax_js = _REPO_ROOT / "docs" / "javascripts" / "mathjax.js"
        self.assertTrue(mathjax_js.is_file(), f"Missing {mathjax_js}")
        self.assertGreater(mathjax_js.stat().st_size, 0)

        hero_svg = _REPO_ROOT / "docs" / "assets" / "korringa_hero.svg"
        self.assertTrue(hero_svg.is_file(), f"Missing {hero_svg}")
        tree = ET.parse(hero_svg)
        self.assertTrue(tree.getroot().tag.endswith("svg"))

        required_repo_files = (
            _REPO_ROOT / "CONTRIBUTING.md",
            _REPO_ROOT / ".github" / "workflows" / "docs.yml",
            _REPO_ROOT / ".github" / "ISSUE_TEMPLATE" / "bug_report.yml",
            _REPO_ROOT / ".github" / "ISSUE_TEMPLATE" / "feature_request.yml",
            _REPO_ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md",
        )
        for rf in required_repo_files:
            self.assertTrue(rf.is_file(), f"Missing community/CI file: {rf}")
            self.assertGreater(rf.stat().st_size, 0, f"Empty file: {rf}")

    def test_mkdocs_build_strict_if_installed(self) -> None:
        mkdocs_bin = shutil.which("mkdocs")
        if mkdocs_bin is None:
            self.skipTest("mkdocs executable not installed")
        with tempfile.TemporaryDirectory() as tmpd:
            proc = subprocess.run(
                [mkdocs_bin, "build", "--strict", "--site-dir", str(Path(tmpd) / "site")],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


class TestSlabConvergenceProtocolV017(unittest.TestCase):
    def test_invalid_inputs_raise_value_error(self) -> None:
        cl = kp.cu_111(radius=3.0, core_level="3p", l_max=4)
        with self.assertRaises(ValueError):
            kp.check_slab_convergence()
        with self.assertRaises(ValueError):
            kp.check_slab_convergence(cl, radii_A=[])
        with self.assertRaises(ValueError):
            kp.check_slab_convergence(cl, depths_A=[-1.0, 3.0])
        with self.assertRaises(ValueError):
            kp.check_slab_convergence(cl, l_max_values=[])
        with self.assertRaises(ValueError):
            kp.check_slab_convergence(cl, l_max_values=[-1, 4])
        with self.assertRaises(ValueError):
            kp.check_slab_convergence(cl, ke_eV=0.0)
        with self.assertRaises(ValueError):
            kp.check_slab_convergence(cl, tol_rp=-0.01)
        with self.assertRaises(ValueError):
            kp.check_slab_convergence(cl, r_factor_vi=0.0)
        with self.assertRaises(ValueError):
            kp.check_slab_convergence(cl, z_surf_A=float("nan"))
        with self.assertRaises(ValueError):
            kp.check_slab_convergence(cl, theta_deg=[0.0, 10.0])
        with self.assertRaises(ValueError):
            kp.check_slab_convergence(cl, theta_deg=[0.0, 20.0, 40.0], phi_deg=[0.0, 90.0])

    @unittest.skipUnless(kp.is_compiled(), "Requires compiled _korringa C++/CUDA extension")
    def test_cu111_fixed_z_surf_convergence_preset_and_override(self) -> None:
        th = np.arange(0.0, 61.0, 10.0, dtype=np.float64)
        solv = kp.SolverConfig(formulation="forward", method="dense_lu", precision="fp64", device="cpu")
        post = kp.PostConfig(device="cpu")

        # 1. Preset "Cu(111)" adding deeper substrate layers holds z_surf_A strictly invariant
        conv = kp.check_slab_convergence(
            "Cu(111)",
            radii_A=(3.0, 3.8),
            depths_A=(2.5, 4.5),
            l_max_values=(4, 5),
            ke_eV=150.0,
            theta_deg=th,
            phi_deg=0.0,
            core_level="3p",
            emitter_depth_layers=1,
            solver_config=solv,
            post_config=post,
            tol_rp=0.25,
        )
        self.assertEqual(len(conv.steps), 8)
        self.assertTrue(math.isfinite(conv.z_surf_A))
        for idx, st in enumerate(conv.steps):
            self.assertAlmostEqual(st.z_surf_A, conv.z_surf_A, places=12)
            self.assertTrue(math.isfinite(st.rp_vs_ref))
            self.assertGreaterEqual(st.rp_vs_ref, 0.0)
            if idx == 0:
                self.assertIsNone(st.rp_vs_prev)
            else:
                self.assertIsNotNone(st.rp_vs_prev)
                assert st.rp_vs_prev is not None
                self.assertTrue(math.isfinite(st.rp_vs_prev))
        self.assertEqual(conv.reference_step.rp_vs_ref, 0.0)
        self.assertEqual(conv.reference_step.max_rel_diff, 0.0)

        summary_txt = conv.summary()
        self.assertIn("fixed z_surf_A=", summary_txt)
        self.assertIn("Reference:", summary_txt)
        self.assertIn("Recommended:", summary_txt)

        rep_dict = conv.to_dict(include_arrays=True)
        self.assertAlmostEqual(rep_dict["z_surf_A"], conv.z_surf_A, places=12)
        self.assertEqual(rep_dict["n_steps"], 8)
        self.assertEqual(len(rep_dict["steps"]), 8)
        json_str = json.dumps(rep_dict)
        self.assertIn("reference_step", json_str)

        # 2. Explicit z_surf_A override is respected on every step
        base_cu = kp.cu_111(radius=4.0, depth=4.5, core_level="3p", emitter_depth_layers=1, l_max=5)
        conv_ovr = kp.check_slab_convergence(
            base_cu,
            radii_A=(3.0, 3.8),
            depths_A=(2.5, 4.5),
            l_max_values=(4, 5),
            z_surf_A=2.75,
            ke_eV=150.0,
            theta_deg=th,
            phi_deg=0.0,
            solver_config=solv,
            post_config=post,
        )
        self.assertAlmostEqual(conv_ovr.z_surf_A, 2.75, places=12)
        for st in conv_ovr.steps:
            self.assertAlmostEqual(st.z_surf_A, 2.75, places=12)
        self.assertEqual(conv_ovr.reference_step.rp_vs_ref, 0.0)


class TestTarisParityPolishAndHygieneV017(unittest.TestCase):
    def test_from_taris_parity_polish_and_config_path_json(self) -> None:
        energies = np.array([150.0, 220.0], dtype=np.float64)
        # Deliberately non-NR k_tilde_angstrom to verify exact preservation
        k_angs = np.array([6.61234 + 0.092j, 7.89012 + 0.081j], dtype=np.complex128)
        v0_snell = np.array([11.4, 12.1], dtype=np.float64)
        dl = np.array(
            [
                [[0.51, -0.32, 0.14, 0.03]],
                [[0.46, -0.29, 0.12, 0.02]],
            ],
            dtype=np.complex128,
        )
        dm = dl.copy()
        dm[:, :, 0] = 0.0j
        dm[:, :, 1:] *= 0.94

        mock_tc = SimpleNamespace(
            symbols=["Cu", "Cu"],
            positions_angstrom=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.556]], dtype=np.float64),
            absorber_index=0,
            core_hole_labels=["3p", None],
            z_surf_angstrom=3.05,
        )
        e1_so = np.array([[0.03 + 0.01j, -0.08 + 0.02j], [0.04 + 0.01j, -0.07 + 0.02j]], dtype=np.complex128)
        mock_rad = SimpleNamespace(
            n0=3,
            l0=1,
            e1=np.array(
                [[0.035 + 0.01j, -0.085 + 0.02j], [0.045 + 0.01j, -0.075 + 0.02j]], dtype=np.complex128
            ),
            e1_so=e1_so,
        )
        mock_tm = SimpleNamespace(
            energies_ev=energies,
            k_tilde_angstrom=k_angs,
            imfp_angstrom=0.5 / np.imag(k_angs),
            v0_snell_ev=v0_snell,
            v_mt0_ev=-11.75,
            delta_all=dl,
            delta_minus_all=dm,
            lmax_used=np.array([[3], [3]], dtype=np.int32),
            rel_mode="so",
        )
        mock_res = SimpleNamespace(
            cluster=mock_tc,
            tmatrix=mock_tm,
            muffintin=SimpleNamespace(atom_to_proto=np.array([0, 0], dtype=np.int32)),
            radial=mock_rad,
            level="3p",
        )
        cl_so, pt_so = kp.from_taris(
            mock_res,
            spin_channel="minus",
            target_energies_ext_eV=energies,
        )
        self.assertEqual(cl_so.n_atoms, 2)
        np.testing.assert_allclose(pt_so["k_tilde"], k_angs, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(pt_so["v0_per_energy_eV"], v0_snell, rtol=0.0, atol=0.0)
        self.assertEqual(pt_so["v_mt0_eV"], 0.0)
        self.assertAlmostEqual(pt_so["metadata"]["v_mt0_ev_raw"], -11.75, places=12)
        self.assertTrue(pt_so["has_radial"])

        # With physical k_tilde = sqrt((E + V0)/HBAR2_2ME) + i/(2*imfp), e1_so passes through uninterpolated
        v0_const = np.array([11.4, 11.4], dtype=np.float64)
        k_phys = np.sqrt((energies + v0_const) / kp.io_legacy.HBAR2_2ME) + np.array([0.09j, 0.08j])
        mock_tm_phys = SimpleNamespace(
            energies_ev=energies,
            k_tilde_angstrom=k_phys,
            imfp_angstrom=0.5 / np.imag(k_phys),
            v0_snell_ev=v0_const,
            v_mt0_ev=-11.75,
            delta_all=dl,
            delta_minus_all=dm,
            lmax_used=np.array([[3], [3]], dtype=np.int32),
            rel_mode="so",
        )
        mock_res_phys = SimpleNamespace(
            cluster=mock_tc,
            tmatrix=mock_tm_phys,
            muffintin=SimpleNamespace(atom_to_proto=np.array([0, 0], dtype=np.int32)),
            radial=mock_rad,
            level="3p",
        )
        _, pt_phys = kp.from_taris(mock_res_phys, spin_channel="minus")
        np.testing.assert_allclose(pt_phys["radial_dipole_minus"], e1_so[:, 0], rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(pt_phys["radial_dipole_plus"], e1_so[:, 1], rtol=1e-13, atol=1e-14)

        # has_radial=False propagation
        mock_res_norad = SimpleNamespace(
            cluster=mock_tc,
            tmatrix=mock_tm,
            muffintin=SimpleNamespace(atom_to_proto=np.array([0, 0], dtype=np.int32)),
            radial=SimpleNamespace(has_radial=False),
            level="3p",
        )
        _, pt_norad = kp.from_taris(mock_res_norad)
        self.assertFalse(pt_norad["has_radial"])
        np.testing.assert_allclose(pt_norad["radial_dipole_plus"], np.zeros(2, dtype=np.complex128))
        np.testing.assert_allclose(pt_norad["radial_dipole_minus"], np.zeros(2, dtype=np.complex128))

        # KorringaConfig schema & to_json() with Path both as target path and inside metadata
        self.assertEqual(KORRINGA_CONFIG_SCHEMA, f"korringa.config/v{kp.__version__}")
        with tempfile.TemporaryDirectory() as tmpd:
            out_json = Path(tmpd) / "nested" / "config.json"
            cfg = KorringaConfig(
                metadata={
                    "work_dir": Path(tmpd),
                    "nested": {"bundle_path": Path(tmpd) / "bundle.npz"},
                }
            )
            txt = cfg.to_json(out_json)
            self.assertTrue(out_json.is_file())
            loaded = KorringaConfig.from_json(out_json)
            self.assertEqual(loaded.schema_version, KORRINGA_CONFIG_SCHEMA)
            self.assertEqual(loaded.metadata["work_dir"], str(Path(tmpd)))
            self.assertEqual(loaded.metadata["nested"]["bundle_path"], str(Path(tmpd) / "bundle.npz"))
            self.assertEqual(json.loads(txt)["schema_version"], KORRINGA_CONFIG_SCHEMA)

    @unittest.skipUnless(kp.is_compiled(), "Requires compiled _korringa C++/CUDA extension")
    def test_live_taris_roundtrip_if_available(self) -> None:
        taris_py = _find_taris_python()
        if taris_py is None:
            self.skipTest("Taris python path not found (set TARIS_PYTHON or install taris)")
        added = bool(str(taris_py)) and str(taris_py) not in sys.path
        if added:
            sys.path.insert(0, str(taris_py))
        try:
            import taris  # type: ignore[import-not-found]

            cl = kp.cu_111(radius=3.0, core_level="3p", emitter_depth_layers=1, l_max=5)
            calc = taris.Calculator(
                spectroscopy="PED", xc="hl", relativity="so", lmax_mode="imposed", imposed_lmax=5
            )
            t_res = calc.calculate(cl.to_taris(), kinetic_energy=[150.0], level="3p")
            with tempfile.TemporaryDirectory() as tmpd:
                bp = Path(tmpd) / "cu_so.npz"
                t_res.export_korringa(bp, t_convention="edac")
                cl_m, pt_m = kp.from_taris((cl, t_res), spin_channel="minus")
                cl_b, pt_b = kp.from_taris(bp, cluster=cl, spin_channel="minus")
                self.assertEqual(pt_m["v_mt0_eV"], 0.0)
                np.testing.assert_allclose(pt_m["k_tilde"], pt_b["k_tilde"], rtol=1e-14)
                np.testing.assert_allclose(pt_m["v0_per_energy_eV"], pt_b["v0_per_energy_eV"], rtol=1e-14)
                np.testing.assert_allclose(pt_m["radial_dipole_plus"], t_res.radial.e1_so[:, 1], rtol=1e-14)
                np.testing.assert_allclose(pt_m["radial_dipole_minus"], t_res.radial.e1_so[:, 0], rtol=1e-14)
                th = np.array([0.0, 20.0, 40.0, 60.0], dtype=np.float64)
                ph = np.zeros_like(th)
                r_m = kp.Simulation(cl_m, external_phases=pt_m).run([150.0], th, ph)
                r_b = kp.Simulation(cl_b, external_phases=pt_b).run([150.0], th, ph)
                np.testing.assert_allclose(r_m.intensity, r_b.intensity, rtol=1e-12)
        finally:
            if added and str(taris_py) in sys.path:
                sys.path.remove(str(taris_py))

    def test_import_korringa_strictly_numpy_only_and_zero_excluded_refs(self) -> None:
        code = (
            f"import sys; sys.path.insert(0, {str(_PY_DIR)!r}); "
            "import korringa as kp; "
            "forbidden = [m for m in ('scipy', 'ase', 'h5py', 'matplotlib', 'nanobind', "
            "'torch', 'jax', 'lmfit', 'cma', 'pymatgen', 'taris') if m in sys.modules]; "
            "assert not forbidden, f'Forbidden modules imported on import korringa: {forbidden}'"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

        scan_globs = (
            list((_REPO_ROOT / "python").rglob("*.py"))
            + list((_REPO_ROOT / "src").rglob("*"))
            + list((_REPO_ROOT / "include").rglob("*"))
            + list((_REPO_ROOT / "tests").rglob("*.py"))
            + list((_REPO_ROOT / "tests" / "cpp").rglob("*"))
            + list((_REPO_ROOT / "benchmarks").glob("*.py"))
            + list((_REPO_ROOT / "benchmarks").glob("*.json"))
            + list((_REPO_ROOT / "docs").rglob("*"))
        )
        hits: list[str] = []
        for p in scan_globs:
            if not p.is_file():
                continue
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if _FORBIDDEN_LEGACY in txt.lower():
                hits.append(str(p.relative_to(_REPO_ROOT)))
        self.assertEqual(hits, [], msg=f"Excluded legacy reference found in: {hits}")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
