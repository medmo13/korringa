"""Regression tests for `korringa.verify` contracts and single-source benchmark specs.

Every test directly guards against one of the real historical bugs caught during
grounded experimental benchmarking (wrong polarization field, double IMFP attenuation,
atomic overlap / wrong CN, collapsed site-specific phase tables, unpadded energy shift
clamping, argmax tie ring selection, wrap-around empty gaps, and hidden elif curves).
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "python"), str(_REPO_ROOT / "benchmarks" / "grounded")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import korringa as kp
from korringa.verify import (
    AttenuationOwner,
    CircularBeam,
    FixedLinearPol,
    GoniometerLinearPol,
    UnpolarizedBeam,
    audit_panel_metrics,
    extract_measured_sector,
    guard_external_attenuation,
    render_curves_all,
    select_polar_ring,
    shift_energy_padded,
    verify_cluster,
    verify_phase_export,
)
import specs as bench_specs


def test_fixed_linear_pol_rejects_light_theta() -> None:
    """Passing light_theta_deg to FixedLinearPol must fail loudly with TypeError."""
    with pytest.raises(TypeError):
        FixedLinearPol(pol_theta_deg=0.0, light_theta_deg=55.0)  # type: ignore[call-arg]
    pc = FixedLinearPol(pol_theta_deg=30.0).to_post_config()
    assert pc.pol_mode == "fixed_linear"
    assert pc.pol_theta_deg == 30.0
    assert pc.fixed_crystal is True


def test_beamline_sum_types_to_post_config() -> None:
    u = UnpolarizedBeam(light_theta_deg=-55.0).to_post_config()
    assert u.pol_mode == "unpolarized" and u.light_theta_deg == -55.0 and u.fixed_crystal is False

    g = GoniometerLinearPol.from_edac_beta(70.0).to_post_config()
    assert g.pol_mode == "goniometer_linear" and g.light_theta_deg == -70.0 and g.fixed_crystal is False

    c = CircularBeam(helicity=-1, light_theta_deg=0.0).to_post_config()
    assert c.pol_mode == "lcp"
    with pytest.raises(ValueError, match="helicity"):
        CircularBeam(helicity=0)


def test_guard_external_attenuation_blocks_double_imfp() -> None:
    """Buried BLG bottom-layer emitter (depth=3.48 A) must block external rho multiplication."""
    pos = np.array([[0.0, 0.0, 0.0], [1.42, 0.0, 0.0]], dtype=np.float64)
    cl = kp.Cluster(
        pos,
        ["C", "C"],
        emitter_index=0,
        l_max=6,
        z_surf=3.48,
        V0_eV=16.5,
        temperature_K=300.0,
        core_level="1s",
    )
    vc = verify_cluster(cl, expected_cn=1, attenuation_owner=AttenuationOwner.ENGINE_INTERNAL)
    with pytest.raises(ValueError, match="double|already ENGINE_INTERNAL"):
        guard_external_attenuation(vc)
    # Surface emitter (depth=0) and EXTERNAL_POST are both allowed
    cl_top = kp.Cluster(
        pos,
        ["C", "C"],
        emitter_index=0,
        l_max=6,
        z_surf=0.0,
        V0_eV=16.5,
        temperature_K=300.0,
        core_level="1s",
    )
    guard_external_attenuation(verify_cluster(cl_top))
    guard_external_attenuation(verify_cluster(cl, attenuation_owner=AttenuationOwner.EXTERNAL_POST))


def test_verify_cluster_catches_overlap_wrong_cn_and_above_surface() -> None:
    # Overlapping atoms
    pos_ov = np.array([[0.0, 0.0, 0.0], [0.20, 0.0, 0.0]], dtype=np.float64)
    cl_ov = kp.Cluster(pos_ov, ["C", "C"], emitter_index=0, l_max=4, z_surf=0.0, V0_eV=10.0, core_level="1s")
    with pytest.raises(ValueError, match="overlap"):
        verify_cluster(cl_ov)

    # Wrong coordination number
    pos_ok = np.array([[0.0, 0.0, 0.0], [1.70, 0.0, 0.0], [-1.70, 0.0, 0.0]], dtype=np.float64)
    cl_ok = kp.Cluster(
        pos_ok, ["B", "B", "B"], emitter_index=0, l_max=4, z_surf=0.5, V0_eV=10.0, core_level="1s"
    )
    with pytest.raises(ValueError, match="coordination"):
        verify_cluster(cl_ok, expected_cn=6, nn_cutoff_A=2.0)

    # Emitter above z_surf
    cl_ab = kp.Cluster(
        pos_ok, ["B", "B", "B"], emitter_index=0, l_max=4, z_surf=-1.0, V0_eV=10.0, core_level="1s"
    )
    with pytest.raises(ValueError, match="above z_surf"):
        verify_cluster(cl_ab)
    # Allowed explicitly for gas-phase molecules
    assert verify_cluster(cl_ab, allow_above_surface=True).certificate.depth_A == -1.0


def test_verify_phase_export_blocks_collapsed_site_types() -> None:
    """Exporting 2 element types instead of all 37 Taris site-specific IDs must fail."""
    pt = {"atom_to_type": np.arange(37, dtype=np.int32)}
    with pytest.raises(ValueError, match="35/37"):
        verify_phase_export(pt, [0, 1])
    verify_phase_export(pt, list(range(37)))


def test_shift_energy_padded_blocks_edge_clamping() -> None:
    e_exp = np.arange(72.0, 301.0, 6.0)
    y_calc = np.sin(e_exp / 20.0)
    with pytest.raises(ValueError, match="Unpadded energy grid"):
        shift_energy_padded(e_exp, y_calc, e_exp, dv_eV=12.0)

    e_pad = np.arange(54.0, 325.0, 6.0)
    y_pad = np.sin(e_pad / 20.0)
    shifted = shift_energy_padded(e_pad, y_pad, e_exp, dv_eV=12.0)
    assert np.allclose(shifted, np.sin((e_exp - 12.0) / 20.0), atol=1e-2)


def test_select_polar_ring_explicit_target() -> None:
    th = np.arange(1.0, 72.0, 1.0)
    idx = select_polar_ring(th, 48.0)
    assert th[idx] == 48.0
    with pytest.raises(ValueError, match="No polar ring"):
        select_polar_ring(th, 85.0, tol_deg=1.5)


def test_extract_measured_sector_wraps_and_rejects_sparse_nan() -> None:
    phi = np.arange(0.0, 360.0, 2.0)
    # Measured sector wraps across 0 deg: [226..358] U [0..22] => [-134, +22]
    measured = (phi >= 226.0) | (phi <= 22.0)
    exp = np.where(measured, np.cos(np.radians(phi)), np.nan)
    sim = np.cos(np.radians(phi))
    xc, ec, [sc] = extract_measured_sector(phi, exp, sim, min_coverage=0.95)
    assert xc.min() == -134.0 and xc.max() == 22.0
    assert np.all(np.isfinite(ec)) and np.allclose(ec, sc)

    # Sparse array (>30% NaN inside window) must raise
    exp_bad = np.where(phi % 4 == 0, 1.0, np.nan)
    with pytest.raises(ValueError, match="coverage"):
        extract_measured_sector(phi, exp_bad, sim, min_coverage=0.70)


def test_audit_panel_metrics_and_render_curves_all() -> None:
    a_bad = audit_panel_metrics("osterwalder_old", pearson_r=-0.14, pendry_rp=0.91)
    assert a_bad.status == "UNRESOLVED" and any("anti-correlated" in r for r in a_bad.reasons)

    a_warn = audit_panel_metrics("blg_edge", pearson_r=0.90, pendry_rp=0.58)
    assert a_warn.status == "WARN"

    a_ok = audit_panel_metrics("ws2_48", pearson_r=0.95, pendry_rp=0.14)
    assert a_ok.status == "PASS"

    # Dummy axes ensures ALL curves (both EDAC and Author) are drawn (no elif drop!)
    class _DummyAx:
        def __init__(self) -> None:
            self.labels = []

        def plot(self, x, y, label=None, **kw) -> None:
            self.labels.append(label)

    ax = _DummyAx()
    plotted = render_curves_all(
        ax,
        [0, 1, 2],
        {
            "Experiment": ([1, 2, 3], {}),
            "EDAC MT": ([1, 2, 3], {"ls": "--"}),
            "Hoeft theory": ([1, 2, 3], {"ls": ":"}),
        },
    )
    assert plotted == ["Experiment", "EDAC MT", "Hoeft theory"]
    assert ax.labels == plotted


def test_all_single_source_specs_certify() -> None:
    certs = bench_specs.certify_all_specs()
    for required in (
        "co_ni100",
        "blg_sic0001",
        "mos2_au111_bana2018",
        "ws2_au111_bignardi2019",
        "beta12_borophene_ag111",
    ):
        assert required in certs
    # Verify distinct boron sites in beta12 borophene have exact CN = 6, 5, 4
    for cn in (6, 5, 4):
        assert bench_specs.build_beta12_borophene(site_cn=cn).certificate.emitter_cn == cn
