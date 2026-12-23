"""Unit & integration tests for BOSS (aalto-boss) coupled structure determination."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from korringa import citations
from korringa.fit import FitConfig, FitParameter, FitParameterTree, run_boss_fit, run_hybrid_fit


def test_boss_import_purity() -> None:
    """Importing korringa & korringa.fit must NOT eagerly load boss, GPy, torch, matplotlib, or textual."""
    code = (
        "import sys, korringa, korringa.fit, korringa.dsl, korringa.tui.builder; "
        "bad = {'boss', 'GPy', 'torch', 'matplotlib', 'textual', 'h5py'} & set(sys.modules); "
        "assert not bad, f'leaked: {bad}'; "
        "print('ok')"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert proc.stdout.strip() == "ok"


def test_boss_citation_emitted() -> None:
    bib_no = citations.get_bibtex(include_boss=False)
    bib_yes = citations.get_bibtex(include_boss=True)
    bib_meth = citations.get_bibtex(methods=["boss+lbfgs"])
    assert "Todorovic2019BOSS" not in bib_no
    assert "@article{Todorovic2019BOSS" in bib_yes
    assert "@article{Todorovic2019BOSS" in bib_meth


def test_boss_periodic_and_bounded_fit() -> None:
    pytest.importorskip("boss")
    tree = FitParameterTree(
        [
            FitParameter("phi_rad", value=1.0, bounds=(0.0, 2.0 * np.pi), periodic=True),
            FitParameter("d_A", value=2.0, bounds=(1.5, 2.5), is_spatial=True),
        ]
    )
    true_phi = 4.2
    true_d = 1.82

    def obj(x: np.ndarray) -> float:
        return float((1.0 - np.cos(x[0] - true_phi)) * 0.5 + ((x[1] - true_d) / 0.25) ** 2)

    cfg = FitConfig(
        loss_mode="mse",
        use_boss=True,
        use_lbfgs=True,
        boss_initpts=6,
        boss_iterpts=14,
        boss_yrange=(0.0, 5.0),
        lbfgs_max_iters=12,
        enforce_wavelength_step_cap=False,
        seed=7,
    )
    res = run_boss_fit(obj, tree, config=cfg)
    assert res.boss_surrogate is not None
    assert res.boss_surrogate["kernels"] == ["stdp", "rbf"]
    assert res.boss_minima is not None and len(res.boss_minima) >= 1
    assert abs(res.best_params["d_A"] - true_d) < 0.08
    assert res.loss < 0.05


def test_boss_1d_surrogate_and_hybrid_compat() -> None:
    pytest.importorskip("boss")
    tree = FitParameterTree([FitParameter("dz", value=0.05, bounds=(0.0, 0.20), is_spatial=True)])

    def obj(x: np.ndarray) -> float:
        return float(0.15 + 12.0 * (x[0] - 0.04) ** 2)

    cfg = FitConfig(
        loss_mode="mse",
        use_boss=True,
        use_cma=False,
        use_lbfgs=False,
        boss_initpts=4,
        boss_iterpts=6,
        boss_yrange=(0.0, 1.0),
        enforce_wavelength_step_cap=False,
        seed=11,
    )
    res = run_hybrid_fit(obj, tree, config=cfg)
    assert res.boss_surrogate is not None
    assert "grid_1d" in res.boss_surrogate and len(res.boss_surrogate["mu_1d"]) == 81
    assert abs(res.best_params["dz"] - 0.04) < 0.02
    assert res.loss < 0.16


def test_fit_parameter_periodic_roundtrip() -> None:
    p = FitParameter("azim", value=0.5, bounds=(0.0, 2.0 * np.pi), periodic=True)
    d = p.as_dict()
    assert d["periodic"] is True
    p2 = FitParameter.from_dict(d)
    assert p2.periodic is True


def test_korringa_doctor_cli() -> None:
    import json

    proc = subprocess.run(["korringa", "doctor", "--json"], check=True, capture_output=True, text=True)
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    names = {c["name"] for c in payload["checks"]}
    assert {"cpp_extension", "reciprocity_identity", "job_smoke_test", "optional_extras"}.issubset(names)


def test_fit_structure_stereographic_boss() -> None:
    pytest.importorskip("boss")
    import korringa as kg
    from korringa.fit import fit_structure

    cl_true = kg.cu_111(radius=4.0, depth=3.0, l_max=3)
    th = np.array([15.0, 30.0, 45.0, 60.0])
    ph = np.linspace(0.0, 300.0, 6)
    tm, pm = np.meshgrid(th, ph, indexing="ij")
    solv = kg.SolverConfig(method="single_scattering", device="cpu", precision="fp64")
    r_true = kg.Simulation(cl_true, solver_config=solv).run([150.0], tm.ravel(), pm.ravel())
    i_2d = np.asarray(r_true.intensity, dtype=np.float64).reshape(th.size, ph.size)
    # Inject a NaN masked sector to verify sector-limited stereo handling
    i_2d[0, -1] = np.nan

    res = fit_structure(
        cl_true,
        th,
        i_2d,
        {"V0_eV": {"value": 12.5, "bounds": (8.0, 14.0)}},
        energies_eV=150.0,
        theta_deg=th,
        phi_deg=ph,
        scan="stereographic",
        solver_config=solv,
        config=FitConfig(
            loss_mode="mse",
            use_boss=True,
            use_lbfgs=False,
            boss_initpts=4,
            boss_iterpts=5,
            boss_yrange=(0.0, 1.0),
            verify_prescreen=False,
            enforce_wavelength_step_cap=False,
            seed=3,
        ),
    )
    assert res.boss_surrogate is not None
    assert np.isfinite(res.loss)
    assert 8.0 <= res.best_params["V0_eV"] <= 14.0
