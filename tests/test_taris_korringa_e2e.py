"""Unit and env-gated E2E tests for Taris v0.1.7 -> korringa v0.1.3 ingestion.

Covers:
  - CODATA 2018 constant locks in ``korringa.io_legacy``.
  - Strict ``taris.korringa_bundle/v1`` `.npz` loading (``allow_pickle=False``, schema,
    wave_convention, shapes, required finiteness, ``NaN``-only optional scalars vs ``±inf``).
  - T-matrix convention guard (bare ``"kkr"`` rejection, ``"korringa"``, ``"edac"``,
    ``"taris_kkr"``, ``"kkr"`` with ``t_units="Angstrom"``, ``|k_tilde| > 1e-12``).
  - Relativistic ``k_tilde_angstrom`` preservation, ``v0_snell_ev`` -> ``v0_per_energy_eV``
    with ``v_mt0_eV = 0.0`` and raw value in ``metadata["v_mt0_ev_raw"]``.
  - Loud ``ValueError`` on ``n_e == 1`` ``target_energies_ext_eV`` miss.
  - Taris HL ``imfp_A`` preservation and override behavior.
  - ``has_radial = False`` propagation.
  - Scalar SO ``spin_channel="minus"`` ``l=0`` fallback, ``rel_mode`` warning, and
    ``e1_so`` shape validation + ``2p -> s`` zeroing warning.
  - Bulk ``TMatrixResult`` fast-path without iterating ``tm.table``.
  - ``Cluster.from_taris()`` / ``Cluster.to_taris_dict()`` metadata round-trip.
  - Env-gated live ``Taris v0.1.7`` E2E test (``TARIS_PYTHON`` or ``find_spec("taris")``).
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import warnings

import numpy as np

# Ensure local python package is importable when run directly without editable install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_PY_DIR = _REPO_ROOT / "python"
if _PY_DIR.is_dir() and str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import korringa as kp
from korringa.crystal import Cluster
from korringa import io_legacy


def _make_bundle_payload(
    *,
    energies_ev: np.ndarray | None = None,
    k_tilde: np.ndarray | None = None,
    delta: np.ndarray | None = None,
    delta_minus: np.ndarray | None = None,
    t_convention: str = "edac",
    t_units: str = "dimensionless",
    has_radial: bool = True,
    e1: np.ndarray | None = None,
    e1_so: np.ndarray | None = None,
    e2: np.ndarray | None = None,
    e2_so: np.ndarray | None = None,
    radial_n0: int = 2,
    radial_l0: int = 1,
    relativity: str = "so",
    v0_snell_ev: np.ndarray | None = None,
    v_mt0_ev: float = -12.34,
    ef_tr_ev: float = 8.5,
    radial_s02: float = 0.87,
    z_surf_angstrom: float = 2.15,
    temperature_K: float = 300.0,
    debye_temp_K: float = 343.0,
    metadata: dict | None = None,
    schema_version: str = "taris.korringa_bundle/v1",
    wave_convention: str = "exp(+i*k*r)",
    atom_to_proto: np.ndarray | None = None,
    imfp_angstrom: np.ndarray | None = None,
    tmatrix_symmetry: int | None = None,
) -> dict[str, np.ndarray]:
    if energies_ev is None:
        energies_ev = np.array([150.0, 200.0], dtype=np.float64)
    n_e = int(energies_ev.size)
    if k_tilde is None:
        # Deliberately offset from NR sqrt((E+V0)/HBAR2_2ME) to detect accidental NR recomputation.
        k_tilde = np.array([6.54321 + 0.091j, 7.43210 + 0.082j], dtype=np.complex128)[:n_e]
    if delta is None:
        base = np.array([0.52 + 0.01j, -0.31 + 0.02j, 0.14 + 0.005j, 0.04], dtype=np.complex128)
        delta = np.stack(
            [np.stack([base * (1.0 - 0.05 * ie), base * (0.8 - 0.03 * ie)]) for ie in range(n_e)],
            axis=0,
        )
    if delta_minus is None:
        dm = delta.copy()
        # Mimic Taris continuum.cpp:1503-1505 zeroing s_{1/2} channel in delta_minus.
        dm[:, :, 0] = 0.0j
        dm[:, :, 1:] *= 0.92
        delta_minus = dm

    n_p = int(delta.shape[1])
    nl = int(delta.shape[2])
    t_edac = np.exp(1.0j * delta) * np.sin(delta)
    tm_edac = np.exp(1.0j * delta_minus) * np.sin(delta_minus)
    if t_convention == "korringa":
        t_out = 1.0j * t_edac
        tm_out = 1.0j * tm_edac
    elif t_convention in ("taris_kkr", "kkr"):
        kb = k_tilde[:, None, None]
        t_out = -t_edac / kb
        tm_out = -tm_edac / kb
    else:
        t_out = t_edac
        tm_out = tm_edac

    if atom_to_proto is None:
        atom_to_proto = np.array([0, 1 % n_p], dtype=np.int32)
    if imfp_angstrom is None:
        kim = np.imag(k_tilde)
        imfp_angstrom = np.where(kim > 1e-15, 0.5 / np.where(kim > 1e-15, kim, 1.0), np.inf)
    if v0_snell_ev is None:
        v0_snell_ev = np.linspace(11.2, 12.6, n_e, dtype=np.float64)

    if has_radial:
        if e1 is None:
            e1 = np.tile(np.array([[0.02 + 0.01j, -0.08 + 0.03j]], dtype=np.complex128), (n_e, 1))
        if e1_so is None:
            # Mimic Taris radial_integrals.cpp:241 zeroing 2p -> s channel.
            e1_so = np.tile(np.array([[0.0j, -0.075 + 0.025j]], dtype=np.complex128), (n_e, 1))
        if e2 is None:
            e2 = np.zeros((n_e, 3), dtype=np.complex128)
        if e2_so is None:
            e2_so = np.zeros((n_e, 3), dtype=np.complex128)
    else:
        e1 = np.zeros((n_e, 0), dtype=np.complex128)
        e1_so = np.zeros((n_e, 0), dtype=np.complex128)
        e2 = np.zeros((n_e, 0), dtype=np.complex128)
        e2_so = np.zeros((n_e, 0), dtype=np.complex128)

    meta_dict = {"source": "unit_test", "slab_tag": "Cu111"} if metadata is None else metadata
    payload: dict[str, np.ndarray] = {
        "schema_version": np.asarray(schema_version),
        "taris_version": np.asarray("0.1.7"),
        "spectroscopy": np.asarray("PED"),
        "relativity": np.asarray(relativity),
        "xc": np.asarray("hl"),
        "level": np.asarray("2p" if has_radial else ""),
        "energies_ext_ev": energies_ev,
        "k_tilde_angstrom": k_tilde,
        "imfp_angstrom": imfp_angstrom,
        "v0_snell_ev": v0_snell_ev,
        "v_mt0_ev": np.asarray(v_mt0_ev, dtype=np.float64),
        "ef_tr_ev": np.asarray(ef_tr_ev, dtype=np.float64),
        "atom_to_proto": atom_to_proto,
        "lmax_used": np.full((n_e, n_p), nl - 1, dtype=np.int32),
        "delta": delta,
        "delta_minus": delta_minus,
        "t": t_out,
        "t_minus": tm_out,
        "t_convention": np.asarray(t_convention),
        "t_units": np.asarray(t_units),
        "wave_convention": np.asarray(wave_convention),
        "has_radial": np.asarray(bool(has_radial), dtype=np.bool_),
        "e1": e1,
        "e1_so": e1_so,
        "e2": e2,
        "e2_so": e2_so,
        "e1_units": np.asarray("Bohr^{5/2}"),
        "e2_units": np.asarray("Bohr^{7/2}"),
        "e1_includes_phase_factor": np.asarray(True, dtype=np.bool_),
        "radial_n0": np.asarray(radial_n0 if has_radial else -1, dtype=np.int32),
        "radial_l0": np.asarray(radial_l0 if has_radial else -1, dtype=np.int32),
        "radial_proto_idx": np.asarray(0 if has_radial else -1, dtype=np.int32),
        "radial_s02": np.asarray(radial_s02, dtype=np.float64),
        "positions_angstrom": np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.556]], dtype=np.float64),
        "symbols": np.asarray(["Cu", "Cu"], dtype=str),
        "atomic_numbers": np.array([29, 29], dtype=np.int32),
        "absorber_index": np.asarray(0, dtype=np.int32),
        "z_surf_angstrom": np.asarray(z_surf_angstrom, dtype=np.float64),
        "temperature_K": np.asarray(temperature_K, dtype=np.float64),
        "debye_temp_K": np.asarray(debye_temp_K, dtype=np.float64),
        "metadata_json": np.asarray(json.dumps(meta_dict, sort_keys=True)),
    }
    if tmatrix_symmetry is not None:
        payload["tmatrix_symmetry"] = np.asarray(int(tmatrix_symmetry), dtype=np.int32)
    return payload


def _save_bundle(tmp_dir: str, payload: dict[str, np.ndarray], name: str = "bundle.npz") -> Path:
    path = Path(tmp_dir) / name
    np.savez_compressed(str(path), **payload)
    return path


def _find_live_taris_python() -> Path | None:
    """Resolve optional live Taris python path via TARIS_PYTHON env var or import discovery."""
    env_py = os.environ.get("TARIS_PYTHON")
    if env_py:
        p = Path(env_py)
        if p.is_dir():
            return p
    if importlib.util.find_spec("taris") is not None:
        return Path("")  # sentinel: already importable on sys.path
    return None


class TestTarisKorringaIngestion(unittest.TestCase):
    def test_codata_2018_constants(self) -> None:
        self.assertEqual(io_legacy.BOHR_A, 0.529177210903)
        self.assertEqual(io_legacy.RYDBERG_EV, 13.605693122994)
        self.assertEqual(io_legacy.HARTREE_EV, 27.211386245988)
        self.assertEqual(io_legacy.HBAR2_2ME, io_legacy.RYDBERG_EV * io_legacy.BOHR_A * io_legacy.BOHR_A)
        self.assertEqual(io_legacy.ALPHA_FS, 7.2973525693e-3)

    def test_bundle_roundtrip_and_dispatch(self) -> None:
        payload = _make_bundle_payload(t_convention="edac", t_units="dimensionless")
        with tempfile.TemporaryDirectory() as tmpd:
            bp = _save_bundle(tmpd, payload)
            pt = io_legacy.load_taris_bundle(bp)
            pt_disp = io_legacy.load_taris_scattering_inputs(bp)

        for key in ("energies_ext_eV", "k_tilde", "v0_per_energy_eV", "imfp_A", "delta_l"):
            np.testing.assert_allclose(pt[key], pt_disp[key], rtol=0.0, atol=0.0)
        self.assertEqual(pt["schema_version"], "taris.korringa_bundle/v1")
        self.assertEqual(pt["wave_convention"], "exp(+i*k*r)")
        self.assertTrue(pt["has_radial"])
        self.assertEqual(pt["z_surf_angstrom"], 2.15)
        self.assertEqual(pt["temperature_K"], 300.0)
        self.assertEqual(pt["debye_temp_K"], 343.0)
        self.assertEqual(pt["metadata"]["source"], "unit_test")
        self.assertAlmostEqual(pt["metadata"]["v_mt0_ev_raw"], -12.34, places=12)
        self.assertEqual(pt["v_mt0_eV"], 0.0)
        np.testing.assert_allclose(pt["v0_per_energy_eV"], payload["v0_snell_ev"], rtol=0.0, atol=0.0)
        self.assertAlmostEqual(pt["v0_eV"], float(payload["v0_snell_ev"][0]), places=15)
        np.testing.assert_allclose(pt["k_tilde"], payload["k_tilde_angstrom"], rtol=0.0, atol=0.0)
        np.testing.assert_allclose(pt["imfp_A"], payload["imfp_angstrom"], rtol=0.0, atol=0.0)
        np.testing.assert_allclose(pt["delta_l"], payload["delta"], rtol=0.0, atol=0.0)

    def test_bundle_allow_pickle_false_rejects_object_array(self) -> None:
        payload = _make_bundle_payload()
        payload["bad_obj"] = np.array([{"evil": 1}], dtype=object)
        with tempfile.TemporaryDirectory() as tmpd:
            bp = _save_bundle(tmpd, payload)
            with self.assertRaises(ValueError):
                io_legacy.load_taris_bundle(bp)

    def test_bundle_schema_wave_shape_and_metadata_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            p_bad_schema = _save_bundle(tmpd, _make_bundle_payload(schema_version="bad/v0"), "s.npz")
            with self.assertRaisesRegex(ValueError, "schema_version"):
                io_legacy.load_taris_bundle(p_bad_schema)

            p_bad_wave = _save_bundle(tmpd, _make_bundle_payload(wave_convention="exp(-i*k*r)"), "w.npz")
            with self.assertRaisesRegex(ValueError, "wave_convention"):
                io_legacy.load_taris_bundle(p_bad_wave)

            bad_shape = _make_bundle_payload()
            bad_shape["k_tilde_angstrom"] = bad_shape["k_tilde_angstrom"][:1]
            p_bad_k = _save_bundle(tmpd, bad_shape, "k.npz")
            with self.assertRaisesRegex(ValueError, "k_tilde_angstrom"):
                io_legacy.load_taris_bundle(p_bad_k)

            bad_scalar = _make_bundle_payload()
            bad_scalar["v_mt0_ev"] = np.array([1.0, 2.0])
            p_bad_sc = _save_bundle(tmpd, bad_scalar, "sc.npz")
            with self.assertRaisesRegex(ValueError, "ndim==0"):
                io_legacy.load_taris_bundle(p_bad_sc)

            bad_meta = _make_bundle_payload()
            bad_meta["metadata_json"] = np.asarray(json.dumps(["not", "a", "dict"]))
            p_bad_meta = _save_bundle(tmpd, bad_meta, "m.npz")
            with self.assertRaisesRegex(ValueError, "dict"):
                io_legacy.load_taris_bundle(p_bad_meta)

            bad_a2p = _make_bundle_payload(atom_to_proto=np.array([0, 99], dtype=np.int32))
            p_bad_a2p = _save_bundle(tmpd, bad_a2p, "a2p.npz")
            with self.assertRaisesRegex(ValueError, "atom_to_proto"):
                io_legacy.load_taris_bundle(p_bad_a2p)

    def test_bundle_finiteness_nan_vs_inf(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            # Optional scalars accept NaN as None
            p_nan = _save_bundle(
                tmpd,
                _make_bundle_payload(
                    z_surf_angstrom=float("nan"),
                    temperature_K=float("nan"),
                    debye_temp_K=float("nan"),
                ),
                "nan_opt.npz",
            )
            pt_nan = io_legacy.load_taris_bundle(p_nan)
            self.assertIsNone(pt_nan["z_surf_angstrom"])
            self.assertIsNone(pt_nan["temperature_K"])
            self.assertIsNone(pt_nan["debye_temp_K"])

            # Optional scalars reject +inf and -inf
            for bad_val, tag in ((float("inf"), "pinf"), (float("-inf"), "ninf")):
                p_inf = _save_bundle(tmpd, _make_bundle_payload(z_surf_angstrom=bad_val), f"{tag}.npz")
                with self.assertRaisesRegex(ValueError, "finite or NaN"):
                    io_legacy.load_taris_bundle(p_inf)

            # Required scalars reject NaN and inf
            for bad_req, tag in ((float("nan"), "rnan"), (float("inf"), "rinf")):
                p_req = _save_bundle(tmpd, _make_bundle_payload(radial_s02=bad_req), f"{tag}.npz")
                with self.assertRaisesRegex(ValueError, "must be finite"):
                    io_legacy.load_taris_bundle(p_req)

    def test_tmatrix_convention_guard_and_exact_conversions(self) -> None:
        dl = np.array([[[0.45 + 0.02j, -0.22 + 0.01j, 0.11 + 0.004j]]], dtype=np.complex128)
        k_tilde = np.array([6.2 + 0.08j], dtype=np.complex128)
        t_korr_ref = 1.0j * np.exp(1.0j * dl) * np.sin(dl)
        t_edac = np.exp(1.0j * dl) * np.sin(dl)
        t_taris_kkr = -t_edac / k_tilde[:, None, None]

        # Direct helper checks
        np.testing.assert_allclose(
            io_legacy._taris_tmatrix_to_korringa(t_korr_ref, "korringa", t_units="dimensionless"),
            t_korr_ref,
            rtol=1e-14,
            atol=1e-15,
        )
        np.testing.assert_allclose(
            io_legacy._taris_tmatrix_to_korringa(t_edac, "edac", t_units="dimensionless"),
            t_korr_ref,
            rtol=1e-14,
            atol=1e-15,
        )
        np.testing.assert_allclose(
            io_legacy._taris_tmatrix_to_korringa(
                t_taris_kkr, "taris_kkr", t_units="Angstrom", k_tilde_angstrom=k_tilde
            ),
            t_korr_ref,
            rtol=1e-14,
            atol=1e-15,
        )
        np.testing.assert_allclose(
            io_legacy._taris_tmatrix_to_korringa(
                t_taris_kkr, "kkr", t_units="Angstrom", k_tilde_angstrom=k_tilde
            ),
            t_korr_ref,
            rtol=1e-14,
            atol=1e-15,
        )

        # Bare ambiguous "kkr" rejected
        with self.assertRaisesRegex(ValueError, "Ambiguous bare t_convention='kkr'"):
            io_legacy._taris_tmatrix_to_korringa(t_taris_kkr, "kkr")
        with self.assertRaisesRegex(ValueError, "Ambiguous bare t_convention='kkr'"):
            io_legacy._taris_tmatrix_to_korringa(t_edac, "kkr", t_units="dimensionless")

        # |k_tilde| <= 1e-12 rejected
        with self.assertRaisesRegex(ValueError, "k_tilde_angstrom"):
            io_legacy._taris_tmatrix_to_korringa(
                t_taris_kkr, "taris_kkr", t_units="Angstrom", k_tilde_angstrom=np.array([1e-13 + 0j])
            )

        # End-to-end bundle conversion with prefer_delta=False
        with tempfile.TemporaryDirectory() as tmpd:
            for conv, units in (
                ("korringa", "dimensionless"),
                ("edac", "dimensionless"),
                ("taris_kkr", "Angstrom"),
                ("kkr", "Angstrom"),
            ):
                p = _save_bundle(
                    tmpd, _make_bundle_payload(t_convention=conv, t_units=units), f"{conv}_{units}.npz"
                )
                pt = io_legacy.load_taris_bundle(p, prefer_delta=False)
                np.testing.assert_allclose(
                    pt["delta_l"], _make_bundle_payload()["delta"], rtol=1e-12, atol=1e-13
                )

            # Bare "kkr" bundle rejected even when delta is present
            p_amb = _save_bundle(
                tmpd, _make_bundle_payload(t_convention="kkr", t_units="dimensionless"), "amb.npz"
            )
            with self.assertRaisesRegex(ValueError, "Ambiguous bare t_convention='kkr'"):
                io_legacy.load_taris_bundle(p_amb)

            # Tiny |k_tilde| bundle rejected for Taris KKR
            p_tiny = _save_bundle(
                tmpd,
                _make_bundle_payload(
                    energies_ev=np.array([150.0]),
                    k_tilde=np.array([5e-13 + 0.0j], dtype=np.complex128),
                    t_convention="kkr",
                    t_units="Angstrom",
                ),
                "tiny.npz",
            )
            with self.assertRaisesRegex(ValueError, "k_tilde_angstrom"):
                io_legacy.load_taris_bundle(p_tiny)

    def test_sr_haxpes_k_tilde_and_imfp_preservation(self) -> None:
        e_ext = np.array([2000.0], dtype=np.float64)
        v0_snell = np.array([15.0], dtype=np.float64)
        # Exact Dirac/Klein-Gordon dispersion from master plan §1.2
        e_int = e_ext + v0_snell
        c_au = 1.0 / io_legacy.ALPHA_FS
        two_mc2_ry = 2.0 * (2.0 * c_au * c_au)  # 2 * m_e * c^2 in Ry (m_e*c^2 = 2*c^2 Ry)
        k_sr = (
            np.sqrt((e_int / io_legacy.RYDBERG_EV) * (1.0 + (e_int / io_legacy.RYDBERG_EV) / two_mc2_ry))
            / io_legacy.BOHR_A
        )
        k_nr = np.sqrt(e_int / io_legacy.HBAR2_2ME)
        self.assertGreater(float(k_sr[0] - k_nr[0]), 0.02)

        imfp_hl = np.array([24.5], dtype=np.float64)
        k_tilde_sr = k_sr + 0.5j / imfp_hl
        payload = _make_bundle_payload(
            energies_ev=e_ext,
            k_tilde=k_tilde_sr,
            v0_snell_ev=v0_snell,
            imfp_angstrom=imfp_hl,
        )
        with tempfile.TemporaryDirectory() as tmpd:
            bp = _save_bundle(tmpd, payload)
            pt = io_legacy.load_taris_bundle(bp)
            np.testing.assert_allclose(pt["k_tilde"], k_tilde_sr, rtol=0.0, atol=0.0)
            np.testing.assert_allclose(pt["imfp_A"], imfp_hl, rtol=0.0, atol=0.0)

            # Explicit imfp_A override keeps SR Re(k_tilde) while updating Im(k_tilde)
            pt_ov = io_legacy.load_taris_bundle(bp, imfp_A=12.0)
            np.testing.assert_allclose(pt_ov["imfp_A"], np.array([12.0]), rtol=0.0, atol=0.0)
            np.testing.assert_allclose(np.real(pt_ov["k_tilde"]), k_sr, rtol=1e-14)
            np.testing.assert_allclose(np.imag(pt_ov["k_tilde"]), np.array([0.5 / 12.0]), rtol=1e-14)

    def test_single_energy_target_miss_raises(self) -> None:
        payload = _make_bundle_payload(energies_ev=np.array([150.0], dtype=np.float64))
        with tempfile.TemporaryDirectory() as tmpd:
            bp = _save_bundle(tmpd, payload)
            # Exact match succeeds
            pt_ok = io_legacy.load_taris_bundle(bp, target_energies_ext_eV=[150.0])
            self.assertEqual(pt_ok["energies_ext_eV"].size, 1)
            # Miss raises loudly instead of repeating dl[:1]
            with self.assertRaisesRegex(ValueError, "Single-energy"):
                io_legacy.load_taris_bundle(bp, target_energies_ext_eV=[180.0])

        # Also verify to_korringa_phase_table directly
        with self.assertRaisesRegex(ValueError, "Single-energy"):
            io_legacy.to_korringa_phase_table(
                {
                    "energies_ext_eV": np.array([150.0]),
                    "delta_l": np.zeros((1, 1, 3), dtype=np.complex128),
                },
                target_energies_ext_eV=[200.0],
            )

    def test_has_radial_false_propagation(self) -> None:
        payload = _make_bundle_payload(has_radial=False)
        with tempfile.TemporaryDirectory() as tmpd:
            bp = _save_bundle(tmpd, payload)
            pt = io_legacy.load_taris_bundle(bp)
        self.assertFalse(pt["has_radial"])
        np.testing.assert_allclose(pt["radial_dipole_plus"], 0.0)
        np.testing.assert_allclose(pt["radial_dipole_minus"], 0.0)

        # In-memory TarisResult with radial=None
        dl = np.array([[[0.3, -0.1, 0.05]]], dtype=np.complex128)
        mock_tm = SimpleNamespace(
            energies_ev=np.array([120.0]),
            k_tilde_angstrom=np.array([5.8 + 0.09j]),
            delta_all=dl,
            t_all=np.exp(1.0j * dl) * np.sin(dl),
            v0_snell_ev=np.array([10.5]),
            v_mt0_ev=-9.0,
        )
        mock_res = SimpleNamespace(
            tmatrix=mock_tm,
            muffintin=SimpleNamespace(atom_to_proto=np.array([0], dtype=np.int32)),
            radial=None,
        )
        pt_mem = io_legacy.load_taris_scattering_inputs(mock_res)
        self.assertFalse(pt_mem["has_radial"])
        np.testing.assert_allclose(pt_mem["radial_dipole_plus"], 0.0)

    def test_so_l0_fallback_and_e1_so_validation(self) -> None:
        payload = _make_bundle_payload(relativity="so", radial_l0=1)
        with tempfile.TemporaryDirectory() as tmpd:
            bp = _save_bundle(tmpd, payload)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                pt_m = io_legacy.load_taris_bundle(bp, spin_channel="minus")
            self.assertTrue(pt_m["so_l0_fallback_applied"])
            # l=0 must fall back to delta_plus[:, :, 0], NOT vanish to 0!
            np.testing.assert_allclose(
                pt_m["delta_l"][:, :, 0], payload["delta"][:, :, 0], rtol=0.0, atol=0.0
            )
            np.testing.assert_allclose(
                pt_m["delta_l"][:, :, 1:], payload["delta_minus"][:, :, 1:], rtol=0.0, atol=0.0
            )
            self.assertTrue(any("2p -> s" in str(w.message) for w in caught))

            # Bad e1_so shape raises ValueError
            bad_e1_so = np.zeros((2, 1), dtype=np.complex128)
            bp_bad = _save_bundle(tmpd, _make_bundle_payload(e1_so=bad_e1_so), "bad_e1_so.npz")
            with self.assertRaisesRegex(ValueError, "e1_so"):
                io_legacy.load_taris_bundle(bp_bad, spin_channel="minus")

            # Non-SO relativity warns when spin_channel="minus"
            bp_sr = _save_bundle(tmpd, _make_bundle_payload(relativity="sr"), "sr.npz")
            with warnings.catch_warnings(record=True) as caught_sr:
                warnings.simplefilter("always")
                io_legacy.load_taris_bundle(bp_sr, spin_channel="minus")
            self.assertTrue(any("non-SO" in str(w.message) for w in caught_sr))

    def test_inmemory_bulk_path_avoids_table_loop(self) -> None:
        dl = np.array([[[0.5, -0.2, 0.1]], [[0.45, -0.18, 0.09]]], dtype=np.complex128)
        dm = dl.copy()
        dm[:, :, 0] = 0.0j
        k_angs = np.array([6.1 + 0.08j, 6.9 + 0.07j], dtype=np.complex128)

        class _BoomTable:
            def __getitem__(self, _idx: int) -> None:
                raise AssertionError("Slow tm.table loop should not run when bulk arrays exist")

        mock_tm = SimpleNamespace(
            energies_ev=np.array([150.0, 200.0]),
            k_tilde_angstrom=k_angs,
            imfp_angstrom=0.5 / np.imag(k_angs),
            v0_snell_ev=np.array([11.0, 12.0]),
            v_mt0_ev=-10.5,
            delta_all=dl,
            delta_minus_all=dm,
            t_all=np.exp(1.0j * dl) * np.sin(dl),
            t_minus_all=np.exp(1.0j * dm) * np.sin(dm),
            lmax_used=np.array([[2], [2]], dtype=np.int32),
            rel_mode="so",
            table=_BoomTable(),
        )
        mock_rad = SimpleNamespace(
            l0=1,
            e1=np.array([[0.01, -0.05], [0.02, -0.04]], dtype=np.complex128),
            e1_so=np.array([[0.0, -0.045], [0.0, -0.038]], dtype=np.complex128),
        )
        mock_res = SimpleNamespace(
            tmatrix=mock_tm,
            muffintin=SimpleNamespace(atom_to_proto=np.array([0, 0], dtype=np.int32)),
            radial=mock_rad,
        )
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            pt = io_legacy.load_taris_scattering_inputs(mock_res, spin_channel="minus")
        np.testing.assert_allclose(pt["delta_l"][:, :, 0], dl[:, :, 0])
        np.testing.assert_allclose(pt["v0_per_energy_eV"], np.array([11.0, 12.0]))
        self.assertEqual(pt["v_mt0_eV"], 0.0)
        self.assertEqual(pt["metadata"]["v_mt0_ev_raw"], -10.5)
        self.assertTrue(pt["has_radial"])

    def test_cluster_taris_metadata_roundtrip_and_compat(self) -> None:
        mock_tc = SimpleNamespace(
            symbols=["Cu", "Cu"],
            positions_angstrom=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.556]], dtype=np.float64),
            absorber_index=0,
            core_hole_labels=["2p", None],
            z_surf_angstrom=3.12,
            temperature_K=120.0,
            debye_temp_K=343.0,
            metadata={"dataset": "cu_ref", "miller": [1, 1, 1]},
        )
        cl = Cluster.from_taris(mock_tc, l_max=6, V0_eV=11.0)
        self.assertAlmostEqual(cl.z_surf, 3.12)
        self.assertAlmostEqual(cl.temperature_K, 120.0)
        self.assertAlmostEqual(cl.debye_temp_K, 343.0)  # type: ignore[arg-type]
        self.assertEqual(cl.metadata["dataset"], "cu_ref")

        cl_copy = cl.copy()
        self.assertEqual(cl_copy.debye_temp_K, 343.0)
        self.assertEqual(cl_copy.metadata["dataset"], "cu_ref")

        td = cl.to_taris_dict(include_r_mt=True)  # atom_r_mt_A is None; must not crash
        self.assertNotIn("r_mt_angstrom", td)
        self.assertAlmostEqual(td["z_surf_angstrom"], 3.12)
        self.assertAlmostEqual(td["temperature_K"], 120.0)
        self.assertAlmostEqual(td["debye_temp_K"], 343.0)
        self.assertEqual(td["metadata"], {"dataset": "cu_ref", "miller": [1, 1, 1]})

        # Backward compatibility with minimal duck-typed object omitting metadata fields
        minimal_tc = SimpleNamespace(
            symbols=["Cu", "Cu"],
            positions_angstrom=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]], dtype=np.float64),
            absorber_index=0,
            core_hole_labels=["3p", None],
        )
        cl_min = Cluster.from_taris(minimal_tc)
        self.assertAlmostEqual(cl_min.z_surf, 2.0)
        self.assertAlmostEqual(cl_min.temperature_K, 0.0)
        self.assertIsNone(cl_min.debye_temp_K)
        self.assertEqual(cl_min.metadata, {})

    def test_from_taris_mock_bundle_and_tmatrix_symmetry(self) -> None:
        dl = np.array([[[0.52, -0.31, 0.14]], [[0.47, -0.28, 0.11]]], dtype=np.complex128)
        dm = dl.copy()
        dm[:, :, 0] = 0.0j
        energies = np.array([150.0, 200.0], dtype=np.float64)
        v0_arr = np.array([11.2, 11.2], dtype=np.float64)
        k_angs = np.sqrt((energies + v0_arr) / io_legacy.HBAR2_2ME) + np.array([0.09j, 0.08j])
        mock_tc = SimpleNamespace(
            symbols=["Cu", "Cu"],
            positions_angstrom=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.556]], dtype=np.float64),
            absorber_index=0,
            core_hole_labels=["3d", None],
            z_surf_angstrom=3.05,
            temperature_K=200.0,
            debye_temp_K=343.0,
            metadata={"tag": "mock_3d"},
        )
        # 3d initial state (l0=2) exercises E2 l_target==0 (l0 - 2 == 0) + e1/e1_so branches
        mock_rad = SimpleNamespace(
            n0=3,
            l0=2,
            e1=np.array([[0.04 + 0.01j, -0.09 + 0.02j], [0.05 + 0.01j, -0.08 + 0.02j]], dtype=np.complex128),
            e1_so=np.array(
                [[0.035 + 0.01j, -0.085 + 0.02j], [0.045 + 0.01j, -0.075 + 0.02j]], dtype=np.complex128
            ),
            e2=np.array(
                [[0.02 + 0.03j, 0.0j, -0.04 + 0.01j], [0.03 + 0.02j, 0.0j, -0.03 + 0.01j]],
                dtype=np.complex128,
            ),
            e2_so=np.array(
                [[0.018 + 0.028j, 0.0j, -0.038 + 0.01j], [0.028 + 0.018j, 0.0j, -0.028 + 0.01j]],
                dtype=np.complex128,
            ),
        )

        # 1. In-memory mock TarisResult + tmatrix_symmetry pass-through {-1, 0, 1, 2}
        for sym in (-1, 0, 1, 2):
            mock_tm = SimpleNamespace(
                energies_ev=energies,
                k_tilde_angstrom=k_angs,
                imfp_angstrom=0.5 / np.imag(k_angs),
                v0_snell_ev=v0_arr,
                v_mt0_ev=-10.0,
                delta_all=dl,
                delta_minus_all=dm,
                lmax_used=np.array([[2], [2]], dtype=np.int32),
                rel_mode="so",
                tmatrix_symmetry=sym,
            )
            mock_res = SimpleNamespace(
                cluster=mock_tc,
                tmatrix=mock_tm,
                muffintin=SimpleNamespace(atom_to_proto=np.array([0, 0], dtype=np.int32)),
                radial=mock_rad,
                level="3d",
            )
            cl_mem, pt_mem = kp.from_taris(mock_res, spin_channel="minus")
            self.assertIsInstance(cl_mem, Cluster)
            self.assertEqual(cl_mem.emitter.core_level, "3d")
            self.assertEqual(cl_mem.metadata.get("tag"), "mock_3d")
            self.assertEqual(pt_mem["tmatrix_symmetry"], sym)
            self.assertTrue(pt_mem["has_radial"])
            np.testing.assert_allclose(pt_mem["radial_dipole_minus"], mock_rad.e1_so[:, 0])
            np.testing.assert_allclose(pt_mem["radial_dipole_plus"], mock_rad.e1_so[:, 1])

        # Tuple form (TarisCluster, TarisResult) and explicit tmatrix_symmetry override
        mock_res_bare = SimpleNamespace(
            tmatrix=SimpleNamespace(
                energies_ev=energies,
                k_tilde_angstrom=k_angs,
                delta_all=dl,
                v0_snell_ev=v0_arr,
                v_mt0_ev=-10.0,
                lmax_used=np.array([[2], [2]], dtype=np.int32),
            ),
            muffintin=SimpleNamespace(atom_to_proto=np.array([0, 0], dtype=np.int32)),
            radial=mock_rad,
            level="3d",
        )
        cl_tup, pt_tup = kp.from_taris((mock_tc, mock_res_bare))
        self.assertEqual(cl_tup.n_atoms, 2)
        self.assertEqual(pt_tup["tmatrix_symmetry"], -1)
        for bad_sym in (99, True, "bad_sym"):
            with self.assertRaises(ValueError):
                io_legacy.to_korringa_phase_table(
                    {"energies_ext_eV": [150.0], "delta_l": dl[:1]},
                    tmatrix_symmetry=bad_sym,  # type: ignore[arg-type]
                )

        # 2. .npz bundle with tmatrix_symmetry {-1, 0, 1, 2} & e1/e1_so/E2 l_target==0 metadata
        e2_3d = np.tile(np.array([[0.025 + 0.015j, 0.0j, -0.04 + 0.01j]], dtype=np.complex128), (2, 1))
        e2_so_3d = np.tile(np.array([[0.022 + 0.012j, 0.0j, -0.036 + 0.01j]], dtype=np.complex128), (2, 1))
        e1_3d = np.tile(np.array([[0.04 + 0.01j, -0.09 + 0.02j]], dtype=np.complex128), (2, 1))
        e1_so_3d = np.tile(np.array([[0.035 + 0.01j, -0.085 + 0.02j]], dtype=np.complex128), (2, 1))
        with tempfile.TemporaryDirectory() as tmpd:
            for sym in (-1, 0, 1, 2):
                bp = _save_bundle(
                    tmpd,
                    _make_bundle_payload(
                        energies_ev=energies,
                        k_tilde=k_angs,
                        v0_snell_ev=v0_arr,
                        e1=e1_3d,
                        e1_so=e1_so_3d,
                        e2=e2_3d,
                        e2_so=e2_so_3d,
                        radial_n0=3,
                        radial_l0=2,
                        tmatrix_symmetry=sym,
                    ),
                    f"bundle_sym_{sym}.npz",
                )
                cl_b, pt_b = kp.from_taris(bp, core_level="3d", spin_channel="minus")
                self.assertEqual(cl_b.n_atoms, 2)
                self.assertEqual(cl_b.symbols, ["Cu", "Cu"])
                self.assertEqual(pt_b["tmatrix_symmetry"], sym)
                self.assertEqual(pt_b["radial_n0"], 3)
                self.assertEqual(pt_b["radial_l0"], 2)
                self.assertEqual(pt_b["e1_units"], "Bohr^{5/2}")
                self.assertEqual(pt_b["e2_units"], "Bohr^{7/2}")
                self.assertTrue(pt_b["has_radial"])
                np.testing.assert_allclose(pt_b["radial_dipole_minus"], e1_so_3d[:, 0])
                np.testing.assert_allclose(pt_b["radial_dipole_plus"], e1_so_3d[:, 1])

            # Check radial_l0=0 (1s) and has_radial=False bundle metadata
            bp_norad = _save_bundle(tmpd, _make_bundle_payload(has_radial=False), "norad.npz")
            _, pt_nr = kp.from_taris(bp_norad)
            self.assertFalse(pt_nr["has_radial"])
            self.assertEqual(pt_nr["radial_l0"], -1)

    def test_live_taris_e2e_env_gated(self) -> None:
        taris_py = _find_live_taris_python()
        if taris_py is None:
            self.skipTest("Set TARIS_PYTHON or install `taris` to run live Taris v0.1.7 E2E test.")

        added = False
        if str(taris_py) and str(taris_py) not in sys.path:
            sys.path.insert(0, str(taris_py))
            added = True
        try:
            import taris  # type: ignore[import-not-found]

            tc = taris.make_fcc_cluster("Cu", 3.615, 3.8, core_hole_label="2p")
            tc.z_surf_angstrom = float(np.max(tc.positions_angstrom[:, 2])) + 0.5
            tc.temperature_K = 250.0
            tc.debye_temp_K = 343.0
            tc.metadata = {"e2e": True}

            k_cl = Cluster.from_taris(tc, l_max=6, V0_eV=10.0)
            tc_rt = k_cl.to_taris()
            self.assertAlmostEqual(tc_rt.z_surf_angstrom, tc.z_surf_angstrom)
            self.assertAlmostEqual(tc_rt.temperature_K, 250.0)
            self.assertAlmostEqual(tc_rt.debye_temp_K, 343.0)
            self.assertEqual(tc_rt.metadata.get("e2e"), True)

            calc = taris.Calculator(
                spectroscopy="PED", xc="hl", relativity="sr", lmax_mode="imposed", imposed_lmax=6
            )
            res = calc.calculate(tc, kinetic_energy=[150.0, 200.0], level="2p")
            cl_ft, pt_ft = kp.from_taris(res)
            self.assertEqual(cl_ft.n_atoms, tc.n_atoms)
            self.assertEqual(pt_ft["tmatrix_symmetry"], -1)
            self.assertTrue(pt_ft["has_radial"])
            pt_mem = io_legacy.load_taris_scattering_inputs(res, cluster=k_cl)
            np.testing.assert_allclose(pt_mem["k_tilde"], res.tmatrix.k_tilde_angstrom, rtol=1e-14)
            np.testing.assert_allclose(pt_mem["v0_per_energy_eV"], res.tmatrix.v0_snell_ev, rtol=1e-14)
            self.assertEqual(pt_mem["v_mt0_eV"], 0.0)

            with tempfile.TemporaryDirectory() as tmpd:
                bp = Path(tmpd) / "cu_edac.npz"
                res.export_korringa(bp, t_convention="edac")
                cl_bp, pt_bp = kp.from_taris(bp)
                self.assertEqual(cl_bp.n_atoms, tc.n_atoms)
                pt_npz = io_legacy.load_taris_bundle(bp, cluster=k_cl)
                np.testing.assert_allclose(pt_bp["k_tilde"], pt_mem["k_tilde"], rtol=1e-14)
                np.testing.assert_allclose(pt_npz["k_tilde"], pt_mem["k_tilde"], rtol=1e-14)
                np.testing.assert_allclose(pt_npz["delta_l"], pt_mem["delta_l"], rtol=1e-14)
                np.testing.assert_allclose(pt_npz["v0_per_energy_eV"], pt_mem["v0_per_energy_eV"], rtol=1e-14)

                bp_kkr = Path(tmpd) / "cu_kkr.npz"
                res.export_korringa(bp_kkr, t_convention="kkr")
                pt_kkr = io_legacy.load_taris_bundle(bp_kkr, cluster=k_cl, prefer_delta=False)
                np.testing.assert_allclose(pt_kkr["delta_l"], pt_mem["delta_l"], rtol=1e-12, atol=1e-12)

                # Live SO 3d check verifying e1, e1_so, and E2 l_target == 0 (l0=2 -> l0-2=0) metadata
                calc_so = taris.Calculator(
                    spectroscopy="PED", xc="hl", relativity="so", lmax_mode="imposed", imposed_lmax=5
                )
                res_3d = calc_so.calculate(tc, kinetic_energy=[150.0], level="3d")
                self.assertEqual(res_3d.radial.l0, 2)
                self.assertEqual(res_3d.radial.e1.shape, (1, 2))
                self.assertEqual(res_3d.radial.e1_so.shape, (1, 2))
                self.assertEqual(res_3d.radial.e2.shape, (1, 3))
                self.assertTrue(np.isfinite(res_3d.radial.e2[0, 0]))
                self.assertGreater(abs(res_3d.radial.e2[0, 0]), 0.0)
                bp_3d = Path(tmpd) / "cu_3d_so.npz"
                res_3d.export_korringa(bp_3d, t_convention="edac")
                cl_3d, pt_3d = kp.from_taris(bp_3d, core_level="3d", spin_channel="minus")
                pt_3d_sym0 = io_legacy.load_taris_bundle(bp_3d, spin_channel="minus", tmatrix_symmetry=0)
                self.assertEqual(cl_3d.emitter.core_level, "3d")
                self.assertEqual(pt_3d["radial_l0"], 2)
                self.assertEqual(pt_3d["tmatrix_symmetry"], -1)
                self.assertEqual(pt_3d_sym0["tmatrix_symmetry"], 0)
                self.assertTrue(pt_3d["has_radial"])
                self.assertIn("e1_units", pt_3d)
                self.assertIn("e2_units", pt_3d)
                np.testing.assert_allclose(
                    pt_3d["radial_dipole_minus"], res_3d.radial.e1_so[:, 0], rtol=1e-14
                )
                np.testing.assert_allclose(pt_3d["radial_dipole_plus"], res_3d.radial.e1_so[:, 1], rtol=1e-14)
        finally:
            if added and str(taris_py) in sys.path:
                sys.path.remove(str(taris_py))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
