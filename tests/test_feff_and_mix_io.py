"""Unit tests for FEFF phase-shift parsing and component-swapping helper."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_DIR = _REPO_ROOT / "python"
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import korringa as kp
from korringa import io_legacy


class TestFeffAndMixIO(unittest.TestCase):
    def setUp(self) -> None:
        self.phase01 = _REPO_ROOT / ".cache" / "ref_codes" / "feff" / "test_cu" / "phase01.dat"
        self.phase00 = _REPO_ROOT / ".cache" / "ref_codes" / "feff" / "test_cu" / "phase00.dat"

    def test_parse_and_load_feff_and_mix(self) -> None:
        if not self.phase01.exists():
            self.skipTest("FEFF6L test_cu/phase01.dat not present in .cache")
        parsed = io_legacy.parse_feff_phase_file(self.phase01)
        self.assertEqual(parsed["ipot"], 1)
        self.assertGreater(parsed["ne"], 20)
        self.assertGreaterEqual(parsed["l_max_file"], 6)
        self.assertEqual(parsed["delta_l"].shape[0], parsed["ne"])
        self.assertTrue(np.all(np.isfinite(parsed["delta_l"])))
        self.assertTrue(np.all(np.diff(parsed["k_re_A_inv"]) > 0.0))

        cl = kp.cu_111(radius=3.0, core_level="1s", emitter_depth_layers=1, l_max=6, temperature_K=0.0)
        files = [self.phase00, self.phase01] if self.phase00.exists() else [self.phase01]
        feff_pt = io_legacy.load_feff_scattering_inputs(
            files,
            energies_ext_eV=[150.0],
            cluster=cl,
            v0_eV=10.5,
            imfp_A=4.6922,
            l_max=6,
            interp_mode="k_re",
        )
        self.assertEqual(feff_pt["delta_l"].shape, (1, len(files), 7))
        self.assertEqual(feff_pt["atom_to_type"].shape, (cl.n_atoms,))
        self.assertFalse(feff_pt["has_radial"])
        # Cu fcc scatterer l=3 phase shift at ~160.5 eV should be ~1.06 rad
        sc_idx = 1 if len(files) >= 2 else 0
        self.assertAlmostEqual(float(feff_pt["delta_l"][0, sc_idx, 3].real), 1.06, delta=0.1)

        # Test mix_scattering_inputs immutability and field swaps
        alt_rad = dict(feff_pt)
        alt_rad["radial_dipole_minus"] = np.array([2.0 + 0.5j])
        alt_rad["radial_dipole_plus"] = np.array([3.0 - 0.25j])
        alt_rad["has_radial"] = True

        alt_k = dict(feff_pt)
        alt_k["k_tilde"] = np.array([6.2 + 0.08j])
        alt_k["v0_per_energy_eV"] = np.array([8.0])
        alt_k["v0_eV"] = 8.0
        alt_k["imfp_A"] = np.array([6.25])

        mixed = io_legacy.mix_scattering_inputs(feff_pt, radial_from=alt_rad, k_from=alt_k)
        np.testing.assert_allclose(mixed["delta_l"], feff_pt["delta_l"])
        np.testing.assert_allclose(mixed["radial_dipole_minus"], alt_rad["radial_dipole_minus"])
        np.testing.assert_allclose(mixed["radial_dipole_plus"], alt_rad["radial_dipole_plus"])
        np.testing.assert_allclose(mixed["k_tilde"], alt_k["k_tilde"])
        self.assertEqual(mixed["v0_eV"], 8.0)
        self.assertTrue(mixed["has_radial"])
        # Original table must remain untouched
        self.assertFalse(feff_pt["has_radial"])
        self.assertEqual(feff_pt["v0_eV"], 10.5)

    def test_from_taris_v0_override_updates_k_tilde_real(self) -> None:
        taris_py = _REPO_ROOT / "extern" / "taris" / "python"
        if not taris_py.is_dir():
            self.skipTest("Bundled Taris not present")
        if str(taris_py) not in sys.path:
            sys.path.insert(0, str(taris_py))
        import taris

        cl = kp.cu_111(radius=3.0, core_level="1s", emitter_depth_layers=1, l_max=6, temperature_K=0.0)
        t_res = taris.Calculator(
            spectroscopy="PED", xc="hl", relativity="sr", lmax_mode="imposed", imposed_lmax=6
        ).calculate(cl.to_taris(), kinetic_energy=[150.0], level="1s")
        _, pt_nat = kp.from_taris((cl, t_res))
        _, pt_ovr = kp.from_taris((cl, t_res), v0_eV=10.5, imfp_A=4.6922)
        expected_k_re = np.sqrt((150.0 + 10.5) / 3.80998212)
        self.assertAlmostEqual(float(pt_ovr["v0_per_energy_eV"][0]), 10.5, places=10)
        self.assertAlmostEqual(float(pt_ovr["k_tilde"][0].real), float(expected_k_re), delta=1e-3)
        self.assertNotAlmostEqual(
            float(pt_nat["k_tilde"][0].real), float(pt_ovr["k_tilde"][0].real), places=2
        )


if __name__ == "__main__":
    unittest.main()
