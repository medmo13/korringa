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
