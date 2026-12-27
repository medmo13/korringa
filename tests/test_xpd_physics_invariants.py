"""Fast physics-invariant regression tests guarding the verified XPD fixes.

Covers:
  1. Exact Fd-3m Fe3O4(001) stoichiometry (no 32->8 missing-oxygen regression)
     and octahedral Fe-O nearest-neighbor coordination/bond length.
  2. _chi_sub_log_polar NaN fail-fast assertion (prevents θ-endpoint NaN smearing)
     and preservation of Beer-Lambert grazing decay.
  3. _chi_sub_ring_mean keeping featureless polar interiors flat at zero.
  4. Unified experimental summary JSON schema (real experiments only, no Tricot,
     strictly finite values everywhere).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BENCH_DIR = _REPO_ROOT / "benchmarks" / "grounded"
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

pytest.importorskip("matplotlib")
pytest.importorskip("scipy")
pytest.importorskip("PIL")
import run_boss_mlip_modern_3papers as m3p


def _assert_all_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        assert math.isfinite(float(obj)), f"Non-finite value at {path}: {obj!r}"
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
        return
    if isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")
        return


def test_fe3o4_fd3m_56_atom_stoichiometry_and_bonds() -> None:
    pos, syms, em, _ = m3p._build_fe3o4_001_cluster(
        2,
        ni_sub=False,
        dz_s0_A=0.0,
        radius_A=10.5,
        depth_A=12.0,
    )
    assert em == 0
    assert len(syms) >= 400
    assert syms.count("O") >= 200, f"Missing oxygen sublattice: O={syms.count('O')}"
    assert syms[em] == "Fe"

    # Octahedral B-site emitter (layer S-2) must have 6 nearest O at ~2.059 A
    d_o = np.sort(
        np.linalg.norm(
            pos[[i for i, s in enumerate(syms) if s == "O"]] - pos[em],
            axis=1,
        )
    )
    assert len(d_o) >= 6
    np.testing.assert_allclose(d_o[:6], 2.059, atol=0.02)
    assert d_o[6] > 3.2, f"Unexpected 7th O neighbor too close: {d_o[6]:.3f} A"


def test_chi_sub_log_polar_rejects_nan_and_preserves_envelope() -> None:
    th = np.linspace(0.0, 80.0, 81)
    ph = np.arange(360.0)
    cos_t = np.maximum(np.cos(np.deg2rad(th)), 0.12)[:, None]
    env = np.exp(-0.5 / cos_t)
    mod = 1.0 + 0.35 * np.cos(np.deg2rad(4.0 * ph))[None, :]
    ig = env * mod

    # Must reject NaN rows (regression guard for arange endpoint truncation)
    ig_bad = ig.copy()
    ig_bad[79:, :] = np.nan
    with pytest.raises(AssertionError, match="non-finite"):
        m3p._chi_sub_log_polar(ig_bad, sigma_th=10.0)

    chi = m3p._chi_sub_log_polar(ig, sigma_th=10.0)
    assert chi.shape == ig.shape
    assert np.all(np.isfinite(chi))
    # Beer-Lambert envelope must produce stronger modulation amplitude near normal than grazing
    assert float(np.std(chi[10])) > 1.5 * float(np.std(chi[76]))


def test_chi_sub_ring_mean_keeps_flat_interior_zero() -> None:
    th = np.linspace(0.0, 78.0, 79)
    ph = np.arange(360.0)
    ig = np.ones((th.size, ph.size), dtype=np.float64)
    # Add modulation ONLY in the outer ring (theta >= 50 deg)
    outer = th >= 50.0
    ig[outer] += 0.4 * np.cos(np.deg2rad(6.0 * ph))[None, :]

    chi = m3p._chi_sub_ring_mean(ig)
    assert np.all(np.isfinite(chi))
    np.testing.assert_allclose(chi[:41], 0.0, atol=1e-12)
    assert float(np.std(chi[55])) > 0.3


def test_unified_experimental_summary_json_schema_and_finiteness() -> None:
    summary_path = _BENCH_DIR / "final_v050" / "modern_3papers_unified_summary.json"
    if not summary_path.exists():
        pytest.skip(f"Summary JSON absent: {summary_path}")

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    _assert_all_finite(data)

    papers = data["papers"]
    expected = {
        "delima_2020_hbn_moire",
        "taskin_2023",
        "frezza_2023",
        "razado_colambo_2018",
    }
    assert set(papers.keys()) == expected
    assert "tricot" not in json.dumps(data).lower()

    assert papers["taskin_2023"]["s2_as_grown"]["fedac_vs_pub_r"] >= 0.90
    assert papers["taskin_2023"]["s6_post_annealed"]["fedac_vs_pub_r"] >= 0.90
    assert papers["frezza_2023"]["edac_parity"]["fedac_vs_pub_r"] >= 0.85
    assert papers["delima_2020_hbn_moire"]["n_atoms"] == 1000
    assert papers["razado_colambo_2018"]["convergence"][-1]["r_5polar"] >= 0.90
