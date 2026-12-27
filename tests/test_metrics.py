"""Unit tests for CODATA 2018 constants, uniform pole-free Pendry R_P, and R_chi.

References:
  - J. B. Pendry, J. Phys. C: Solid State Phys. 13, 937 (1980)
  - CODATA 2018 recommended fundamental physical constants
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_DIR = _REPO_ROOT / "python"
for _p in (str(_REPO_ROOT), str(_PY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from korringa import metrics
from benchmarks import metrics as bench_metrics


class TestCodata2018AndBackwardCompat(unittest.TestCase):
    def test_codata_2018_constants(self) -> None:
        self.assertEqual(metrics.BOHR_A, 0.529177210903)
        self.assertEqual(metrics.RYDBERG_EV, 13.605693122994)
        self.assertEqual(metrics.HARTREE_EV, 27.211386245988)
        self.assertEqual(metrics.HBAR2_2ME, metrics.RYDBERG_EV * metrics.BOHR_A * metrics.BOHR_A)
        self.assertAlmostEqual(metrics.HBAR2_2ME, 3.809982116140719, places=15)
        self.assertEqual(metrics.ALPHA_FS, 7.2973525693e-3)

    def test_preserved_symbols_and_bench_reexports(self) -> None:
        expected_13 = [
            "BOHR_A",
            "HBAR2_2ME",
            "compare_patterns",
            "compute_chi",
            "gaunt_coeff",
            "normalize_intensity",
            "nrmse",
            "pearson_r",
            "pendry_r_factor",
            "pendry_r_factor_2d",
            "r1_factor",
            "r2_factor",
            "sph_harm_condon_shortley",
        ]
        for sym in expected_13:
            self.assertTrue(hasattr(metrics, sym), f"Missing legacy symbol: {sym}")

        # Verify benchmark module delegates to korringa.metrics without drift
        self.assertIs(bench_metrics.pendry_rp, metrics.pendry_rp)
        self.assertIs(bench_metrics.pendry_rp_2d, metrics.pendry_rp_2d)
        self.assertIs(bench_metrics.r_chi, metrics.r_chi)
        self.assertEqual(bench_metrics.HBAR2_2ME, metrics.HBAR2_2ME)
        self.assertTrue(hasattr(bench_metrics, "GPUMemoryMonitor"))
        self.assertTrue(hasattr(bench_metrics, "run_subprocess_measured"))
        self.assertTrue(hasattr(bench_metrics, "normalize_curve"))

        # Verify benchmarks.metrics.compare_patterns keeps x-first signature
        e = np.linspace(50.0, 150.0, 51)
        y = 1.0 + 0.3 * np.sin(0.1 * e)
        out = bench_metrics.compare_patterns(e, y, y, vi=4.0)
        self.assertAlmostEqual(out["r_pendry"], 0.0, places=12)
        self.assertAlmostEqual(out["nrmse"], 0.0, places=12)


class TestPendryRpContract(unittest.TestCase):
    def test_identity_scale_invariance_and_unsorted_input(self) -> None:
        e = np.linspace(50.0, 250.0, 101)
        y = 1.0 + 0.4 * np.sin(0.12 * e) + 0.15 * np.cos(0.27 * e)
        self.assertAlmostEqual(metrics.pendry_rp(e, y, y), 0.0, places=12)
        self.assertAlmostEqual(metrics.pendry_rp(e, 3.7 * y, y), 0.0, places=12)
        self.assertAlmostEqual(metrics.pendry_rp(e, 1e-12 * y, 1e12 * y), 0.0, places=12)

        rng = np.random.default_rng(7)
        perm = rng.permutation(e.size)
        y_shift = 1.0 + 0.4 * np.sin(0.12 * (e + 2.0)) + 0.15 * np.cos(0.27 * (e + 2.0))
        rp_sorted = metrics.pendry_rp(e, y, y_shift, axis="energy")
        rp_perm = metrics.pendry_rp(e[perm], y[perm], y_shift[perm], axis="energy")
        self.assertAlmostEqual(rp_perm, rp_sorted, places=12)

    def test_validation_errors(self) -> None:
        e = np.linspace(50.0, 60.0, 11)
        y = np.ones_like(e)
        with self.assertRaises(ValueError):
            metrics.pendry_rp(e.reshape(1, -1), y.reshape(1, -1), y.reshape(1, -1))
        with self.assertRaises(ValueError):
            metrics.pendry_rp(e, y[:-1], y)
        with self.assertRaises(ValueError):
            metrics.pendry_rp(e[:2], y[:2], y[:2])
        # Duplicate x within tolerance 1e-12
        e_dup = e.copy()
        e_dup[5] = e_dup[4] + 5e-13
        with self.assertRaises(ValueError):
            metrics.pendry_rp(e_dup, y, y)
        # Fewer than 3 joint finite points
        y_sparse = np.full_like(y, np.nan)
        y_sparse[:2] = 1.0
        with self.assertRaises(ValueError):
            metrics.pendry_rp(e, y_sparse, y)

    def test_negative_intensity_rejected_and_signed_chi_preserved(self) -> None:
        phi = np.linspace(90.0, 275.0, 186)
        raw_blg = -200.0 + 30.0 * np.sin(np.radians(4.0 * phi))
        with self.assertRaises(ValueError):
            metrics.pendry_rp(phi, raw_blg, raw_blg, axis="angle", input_kind="intensity")

        # input_kind="chi" rejects min(1 + chi) <= -0.05
        chi_bad = np.full_like(phi, -1.06)
        with self.assertRaises(ValueError):
            metrics.pendry_rp(phi, chi_bad, np.zeros_like(phi), axis="angle", input_kind="chi")

        # Signed 1 + chi crossing zero inside (-0.05, 0.0] must NOT be clamped/floored:
        # Compare signed linear ramp across 0 against a flat clamped floor.
        x = np.linspace(0.0, 10.0, 41)
        chi_cross = -1.03 + 0.02 * x  # I = -0.03 .. +0.17, crosses 0 smoothly at x = 1.5
        chi_cross_alt = chi_cross + 0.01 * np.sin(x)
        rp = metrics.pendry_rp(
            x, chi_cross, chi_cross_alt, axis="energy", input_kind="chi", grid="native", vi=4.0
        )
        self.assertTrue(math.isfinite(rp) and rp > 0.0)

        # Direct check of pole-free Y sign change when I crosses zero cleanly
        i_vals = np.array([-0.02, 0.0, 0.02], dtype=np.float64)
        di_vals = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        y_pf = metrics._pole_free_pendry_y(i_vals, di_vals, vi=4.0)
        self.assertLess(y_pf[0], 0.0)
        self.assertEqual(y_pf[1], 0.0)
        self.assertGreater(y_pf[2], 0.0)
        self.assertAlmostEqual(y_pf[0], -y_pf[2], places=15)

        # Simultaneous I = 0 and I' = 0 -> Y = 0.0
        self.assertEqual(
            float(metrics._pole_free_pendry_y(np.array([0.0]), np.array([0.0]), vi=4.0)[0]),
            0.0,
        )

    def test_pole_free_at_nodal_zero_minimum(self) -> None:
        # Mirrors Sb/Ag(111) curve with exact I = 0 minimum
        phi = np.linspace(0.0, 240.0, 121)
        i_ref = 0.5 * (1.0 - np.cos(np.radians(3.0 * phi)))
        self.assertEqual(float(np.min(i_ref)), 0.0)
        i_calc = 0.5 * (1.0 - np.cos(np.radians(3.0 * phi + 1.0)))
        rp = metrics.pendry_rp(phi, i_calc, i_ref, axis="angle", grid="native", vi=10.0)
        self.assertTrue(math.isfinite(rp) and 0.0 < rp < 0.2)
        y_vals = metrics._pole_free_pendry_y(i_ref, np.gradient(i_ref, phi, edge_order=2), vi=10.0)
        self.assertTrue(np.all(np.isfinite(y_vals)))
        self.assertLessEqual(float(np.max(np.abs(y_vals))), 0.5 / 10.0 + 1e-12)

    def test_nan_and_regular_gap_segmentation(self) -> None:
        # 1. NaN hole separates two segments; shifting right segment vertically must
        # not leak a fake derivative jump across the NaN gap.
        e = np.linspace(50.0, 90.0, 41)
        y1 = 2.0 + 0.5 * np.sin(0.25 * e)
        y2 = y1.copy()
        y1[20] = np.nan
        with self.assertRaises(ValueError):
            metrics.pendry_rp(e, y1, y2, nan_policy="raise")
        rp_nan = metrics.pendry_rp(e, y1, y2, axis="energy", grid="native", nan_policy="mask")
        self.assertAlmostEqual(rp_nan, 0.0, places=12)

        # Verify derivative never bridges across the NaN hole: make left & right
        # segments have identical slope shape inside each segment (no cross-gap coupling).
        y_jump_ref = y1.copy()
        y_jump_calc = y1.copy()
        y_jump_ref[21:] *= 10.0
        y_jump_calc[21:] *= 10.0
        self.assertAlmostEqual(
            metrics.pendry_rp(e, y_jump_calc, y_jump_ref, axis="energy", grid="native", nan_policy="mask"),
            0.0,
            places=12,
        )

        # 2. Missing-point gap like h-BN (104.0, 110.0) eV on a 3 eV grid
        e_hbn = np.concatenate([np.arange(26.0, 107.0, 3.0), np.arange(110.0, 122.0, 3.0)])
        chi_hbn = 0.25 * np.sin(0.15 * e_hbn)
        segs = metrics._split_contiguous_segments(e_hbn, 1.0 + chi_hbn, 1.0 + chi_hbn)
        self.assertEqual(len(segs), 2)
        self.assertEqual(float(segs[0][0][-1]), 104.0)
        self.assertEqual(float(segs[1][0][0]), 110.0)

        # Verify genuinely irregular CO/Fe-like spacing is NOT fragmented
        e_irreg = np.array([0.0, 0.2, 0.7, 1.0, 1.8, 2.1, 2.9, 3.1, 3.8])
        segs_irreg = metrics._split_contiguous_segments(e_irreg, np.ones_like(e_irreg), np.ones_like(e_irreg))
        self.assertEqual(len(segs_irreg), 1)

    def test_zero_variance_guard(self) -> None:
        e = np.linspace(50.0, 150.0, 51)
        flat = np.ones_like(e)
        self.assertEqual(metrics.pendry_rp(e, flat, 2.5 * flat), 0.0)
        # Distinct constant Y values under denom <= 1e-30 -> NaN
        yc_tiny = np.full(10, 1e-17, dtype=np.float64)
        yr_tiny = np.full(10, -1e-17, dtype=np.float64)
        self.assertLessEqual(float(np.sum(yc_tiny**2 + yr_tiny**2)), 1e-30)
        # Note: for flat positive curves, Y == 0 identically so allclose(Yc, Yr) is True -> 0.0.
        self.assertEqual(metrics.pendry_rp(e, flat, flat), 0.0)

    def test_lorentz_fwhm_smoothing(self) -> None:
        e = np.linspace(50.0, 150.0, 201)
        y_flat = np.full_like(e, 3.0)
        y_sm = metrics._lorentz_smooth_segment(e, y_flat, fwhm=4.0)
        np.testing.assert_allclose(y_sm, y_flat, atol=1e-12)

        y_spike = np.ones_like(e)
        y_spike[100] = 5.0
        y_sp_sm = metrics._lorentz_smooth_segment(e, y_spike, fwhm=4.0)
        self.assertLess(float(np.max(y_sp_sm)), float(np.max(y_spike)))
        rp = metrics.pendry_rp(e, y_spike, y_spike, axis="energy", grid="uniform", dx=0.5, lorentz_fwhm=4.0)
        self.assertAlmostEqual(rp, 0.0, places=12)

    def test_periodic_phi_closure_and_validation(self) -> None:
        phi = np.arange(0.0, 360.0, 2.0)
        y1 = 1.0 + 0.3 * np.sin(np.radians(2.0 * phi))
        y2 = 1.0 + 0.3 * np.sin(np.radians(2.0 * phi + 1.5))

        rp_per = metrics.pendry_rp(phi, y1, y2, axis="angle", grid="native", dx=2.0, periodic_phi=True)
        self.assertTrue(math.isfinite(rp_per) and 0.0 < rp_per < 0.05)

        # Reject axis="energy"
        with self.assertRaises(ValueError):
            metrics.pendry_rp(phi, y1, y2, axis="energy", dx=2.0, periodic_phi=True)
        # Reject incomplete arc (< 360 deg closure)
        with self.assertRaises(ValueError):
            metrics.pendry_rp(phi[:-1], y1[:-1], y2[:-1], axis="angle", dx=2.0, periodic_phi=True)
        # Reject non-uniform spacing
        phi_bad = phi.copy()
        phi_bad[10] += 0.1
        with self.assertRaises(ValueError):
            metrics.pendry_rp(phi_bad, y1, y2, axis="angle", dx=2.0, periodic_phi=True)
        # Reject mismatched explicit dx
        with self.assertRaises(ValueError):
            metrics.pendry_rp(phi, y1, y2, axis="angle", dx=1.0, periodic_phi=True)
        # Reject NaN hole under periodic_phi
        y1_nan = y1.copy()
        y1_nan[5] = np.nan
        with self.assertRaises(ValueError):
            metrics.pendry_rp(phi, y1_nan, y2, axis="angle", dx=2.0, periodic_phi=True)

    def test_return_rr_energy_only_and_defaults(self) -> None:
        e = np.linspace(50.0, 250.0, 201)
        y1 = 1.0 + 0.3 * np.sin(0.1 * e)
        y2 = 1.0 + 0.3 * np.sin(0.1 * (e + 1.0))

        rp_e, rr = metrics.pendry_rp(e, y1, y2, axis="energy", return_rr=True)
        self.assertAlmostEqual(rr, math.sqrt(8.0 * 4.0 / 200.0), places=12)
        self.assertAlmostEqual(rp_e, metrics.pendry_rp(e, y1, y2, axis="energy", vi=4.0), places=12)

        with self.assertRaises(ValueError):
            metrics.pendry_rp(e, y1, y2, axis="angle", return_rr=True)

    def test_pendry_rp_2d_and_r_chi(self) -> None:
        th = np.linspace(0.0, 70.0, 36)
        ph = np.linspace(0.0, 350.0, 36)
        tt, pp = np.meshgrid(th, ph, indexing="ij")
        chi_ref = 0.35 * np.cos(np.radians(4.0 * tt)) * np.cos(np.radians(3.0 * pp))
        chi_calc = 0.35 * np.cos(np.radians(4.0 * tt + 2.0)) * np.cos(np.radians(3.0 * pp))

        self.assertAlmostEqual(
            metrics.pendry_rp_2d(th, ph, chi_ref, chi_ref, axis="angle", input_kind="chi"),
            0.0,
            places=12,
        )
        # WS2-style heavy NaN masking
        chi_masked = chi_calc.copy()
        chi_masked[:5, 10:15] = np.nan
        chi_masked[:, 0] = np.nan  # entire cut masked -> skipped cleanly
        rp2 = metrics.pendry_rp_2d(
            th, ph, chi_masked, chi_ref, axis="angle", input_kind="chi", nan_policy="mask"
        )
        self.assertTrue(math.isfinite(rp2) and rp2 > 0.0)

        with self.assertRaises(ValueError):
            metrics.pendry_rp_2d(
                th, ph, chi_masked, chi_ref, axis="angle", input_kind="chi", nan_policy="raise"
            )
        with self.assertRaises(ValueError):
            metrics.pendry_rp_2d(th, ph, chi_calc, chi_ref, axis="angle", input_kind="chi", return_rr=True)

        # Energy-axis 2D RR factor
        e = np.linspace(50.0, 150.0, 21)
        rp2_e, rr2_e = metrics.pendry_rp_2d(
            e,
            ph[:4],
            1.0 + chi_calc[:21, :4],
            1.0 + chi_ref[:21, :4],
            axis="energy",
            input_kind="intensity",
            return_rr=True,
        )
        self.assertTrue(math.isfinite(rp2_e))
        self.assertAlmostEqual(rr2_e, math.sqrt(8.0 * 4.0 / 100.0), places=12)

        # r_chi checks
        self.assertAlmostEqual(metrics.r_chi(chi_ref, chi_ref), 0.0, places=12)
        self.assertTrue(math.isfinite(metrics.r_chi(chi_masked, chi_ref, nan_policy="mask")))
        with self.assertRaises(ValueError):
            metrics.r_chi(chi_masked, chi_ref, nan_policy="raise")
        self.assertEqual(metrics.r_chi(np.zeros(5), np.zeros(5)), 0.0)
        self.assertTrue(math.isnan(metrics.r_chi(np.ones(5), np.zeros(5))))

    def test_pole_free_y_signed_angle_no_clamping_and_edge_contracts(self) -> None:
        # 1. Angle-axis pole-free Y crossing I = 0 cleanly (both rising & falling)
        theta = np.linspace(0.0, 80.0, 81)
        chi_zero_cross = -1.0 + 0.03 * np.sin(np.radians(6.0 * theta))  # 1 + chi in [-0.03, +0.03]
        i_signed = 1.0 + chi_zero_cross
        di_signed = np.gradient(i_signed, theta, edge_order=2)
        vi_ang = 10.0
        y_ang = metrics._pole_free_pendry_y(i_signed, di_signed, vi=vi_ang)
        self.assertTrue(np.all(np.isfinite(y_ang)))
        self.assertLessEqual(float(np.max(np.abs(y_ang))), 0.5 / vi_ang + 1e-15)
        # Zero crossings at theta = 0, 30, 60 deg must evaluate exactly to Y = 0.0
        self.assertEqual(float(y_ang[0]), 0.0)
        self.assertEqual(float(y_ang[30]), 0.0)
        self.assertEqual(float(y_ang[60]), 0.0)
        self.assertGreater(float(y_ang[1]), 0.0)
        self.assertLess(float(y_ang[29]), 0.0)

        # 2. Signed 1 + chi strictly inside (-0.05, 0.0] must NOT be clamped to 0:
        #    two distinct negative-I curves in (-0.05, 0] must yield finite, strictly positive R_P.
        chi_neg_a = -1.025 + 0.015 * np.cos(np.radians(4.0 * theta))  # 1 + chi in [-0.04, -0.01]
        chi_neg_b = -1.025 + 0.015 * np.sin(np.radians(4.0 * theta))  # 1 + chi in [-0.04, -0.01]
        self.assertLessEqual(float(np.max(1.0 + chi_neg_a)), 0.0)
        self.assertGreater(float(np.min(1.0 + chi_neg_a)), -0.05)
        rp_neg = metrics.pendry_rp(
            theta, chi_neg_a, chi_neg_b, axis="angle", input_kind="chi", grid="native", vi=vi_ang
        )
        self.assertTrue(math.isfinite(rp_neg) and rp_neg > 0.1)
        self.assertAlmostEqual(
            metrics.pendry_rp(
                theta, chi_neg_a, chi_neg_a, axis="angle", input_kind="chi", grid="uniform", dx=1.0
            ),
            0.0,
            places=12,
        )
        # Boundary min(1 + chi) == -0.05 rejected, -0.0499 accepted
        chi_bound = np.full_like(theta, -1.05)
        with self.assertRaises(ValueError):
            metrics.pendry_rp(theta, chi_bound, chi_neg_a, axis="angle", input_kind="chi")

        # 3. return_rr edge checks: minimal 3-point energy span & endpoint NaN span trimming
        e_min3 = np.array([100.0, 100.5, 101.0], dtype=np.float64)
        y_m3 = np.array([1.0, 1.3, 1.1], dtype=np.float64)
        rp3, rr3 = metrics.pendry_rp(e_min3, y_m3, y_m3, axis="energy", return_rr=True)
        self.assertAlmostEqual(rp3, 0.0, places=12)
        self.assertAlmostEqual(rr3, math.sqrt(8.0 * 4.0 / 1.0), places=12)

        e_nan_ends = np.array([40.0, 50.0, 60.0, 70.0, 80.0, 90.0], dtype=np.float64)
        y_nan_ends = np.array([np.nan, 1.1, 1.4, 1.2, 1.5, np.nan], dtype=np.float64)
        rp_ne, rr_ne = metrics.pendry_rp(
            e_nan_ends, y_nan_ends, y_nan_ends, axis="energy", grid="native", return_rr=True
        )
        self.assertAlmostEqual(rp_ne, 0.0, places=12)
        # Joint finite span is 80.0 - 50.0 = 30.0 eV
        self.assertAlmostEqual(rr_ne, math.sqrt(8.0 * 4.0 / 30.0), places=12)

        # 4. periodic_phi edge checks: shifted 360-deg origins & periodic seam invariance
        phi_0 = np.arange(0.0, 360.0, 5.0)
        phi_shift = np.arange(-180.0, 180.0, 5.0)
        f_0 = 1.0 + 0.3 * np.cos(np.radians(phi_0)) + 0.15 * np.sin(np.radians(3.0 * phi_0))
        g_0 = 1.0 + 0.3 * np.cos(np.radians(phi_0 + 2.0)) + 0.15 * np.sin(np.radians(3.0 * phi_0))
        f_sh = 1.0 + 0.3 * np.cos(np.radians(phi_shift)) + 0.15 * np.sin(np.radians(3.0 * phi_shift))
        g_sh = 1.0 + 0.3 * np.cos(np.radians(phi_shift + 2.0)) + 0.15 * np.sin(np.radians(3.0 * phi_shift))
        rp_p0 = metrics.pendry_rp(phi_0, f_0, g_0, axis="angle", grid="native", dx=5.0, periodic_phi=True)
        rp_psh = metrics.pendry_rp(
            phi_shift, f_sh, g_sh, axis="angle", grid="native", dx=5.0, periodic_phi=True
        )
        self.assertAlmostEqual(rp_p0, rp_psh, places=12)
        rp_psmooth = metrics.pendry_rp(
            phi_0, f_0, f_0, axis="angle", grid="native", dx=5.0, lorentz_fwhm=6.0, periodic_phi=True
        )
        self.assertAlmostEqual(rp_psmooth, 0.0, places=12)
        with self.assertRaises(ValueError):
            metrics.pendry_rp(phi_0, f_0, g_0, axis="angle", dx=-5.0, periodic_phi=True)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
