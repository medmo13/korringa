"""Unit and integration tests for ``korringa.mlip`` and ``korringa.fit`` MLIP priors."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import korringa
from korringa import mlip
from korringa.fit import FitConfig, FitParameter, FitParameterTree, fit_structure


def test_mlip_import_purity() -> None:
    """Importing korringa and korringa.mlip must not pull in torch, ase, or mace."""
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[1] / 'python')!r}); "
        "import korringa, korringa.mlip; "
        "assert 'torch' not in sys.modules, 'torch leaked!'; "
        "assert 'ase' not in sys.modules, 'ase leaked!'; "
        "assert 'mace' not in sys.modules, 'mace leaked!'; "
        "print('clean')"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert proc.stdout.strip() == "clean"


def test_mlip_prior_callable_forces_and_pareto() -> None:
    cl = korringa.cu_111(radius=4.2, depth=3.2, l_max=4)

    def _mock_pot(pos: np.ndarray, syms: list[str]) -> tuple[float, np.ndarray]:
        e = float(0.5 * np.sum((pos[:, 2] - pos[0, 2]) ** 2))
        f = np.zeros_like(pos)
        f[:, 2] = -(pos[:, 2] - pos[0, 2])
        # Inject huge rim force that core_radius_A should mask out
        dists = np.linalg.norm(pos - pos[0], axis=1)
        f[dists > 3.0, 2] = 50.0
        return e, f

    cfg = mlip.MLIPConfig(
        backend="callable",
        energy_weight=0.5,
        force_weight=0.1,
        energy_scale_eV=1.0,
        core_radius_A=2.8,
    )
    prior = mlip.MLIPPrior(cfg, calculator=_mock_pot)
    pen1, ev1 = prior.penalty(cl)
    assert np.isfinite(pen1)
    assert ev1.n_core < ev1.n_atoms
    assert ev1.fmax_eV_A < 10.0  # Rim force masked out

    # Higher-energy configuration yields strictly positive delta_energy and penalty
    pos2 = np.asarray(cl.positions, dtype=np.float64).copy()
    pos2[1:, 2] += 0.8
    cl2 = korringa.Cluster(pos2, list(cl.symbols), emitter_index=0, l_max=4)
    pen2, ev2 = prior.penalty(cl2)
    assert ev2.delta_energy_eV > 0.0
    assert pen2 > pen1

    recs = [
        {"r_exp": 0.20, "energy_per_atom_eV": -3.0},
        {"r_exp": 0.30, "energy_per_atom_eV": -3.5},
        {"r_exp": 0.35, "energy_per_atom_eV": -2.8},  # dominated
    ]
    pf = mlip.pareto_frontier(recs)
    assert pf == [0, 1]


def test_mlip_prior_ase_emt_and_relax() -> None:
    pytest.importorskip("ase")
    from ase.calculators.emt import EMT

    cl = korringa.cu_111(radius=3.8, depth=2.8, l_max=4)
    cfg = mlip.MLIPConfig(backend="ase", energy_weight=0.2, force_weight=0.05)
    prior = mlip.MLIPPrior(cfg, calculator=EMT())
    ev0 = prior.evaluate(cl)
    assert np.isfinite(ev0.energy_eV)
    atoms_rel, ev_rel = prior.relax(cl, fmax=0.2, steps=10)
    assert len(atoms_rel) == cl.n_atoms
    assert ev_rel.energy_eV <= ev0.energy_eV + 1e-4


def test_fit_structure_with_mlip_prior() -> None:
    cl = korringa.cu_111(radius=3.6, depth=2.6, l_max=3)
    thetas = np.array([0.0, 20.0, 40.0])
    phis = np.zeros_like(thetas)
    ek = 120.0
    solv = korringa.SolverConfig(method="single_scattering", device="cpu")
    pot = korringa.PotentialConfig(l_max=3, device="cpu")
    y_exp = korringa.Simulation(cl, potential_config=pot, solver_config=solv).run([ek], thetas, phis).intensity

    def _spring_pot(pos: np.ndarray, syms: list[str]) -> tuple[float, np.ndarray]:
        return float(0.05 * np.sum(pos[:, 2] ** 2)), np.zeros_like(pos)

    prior = mlip.MLIPPrior(
        mlip.MLIPConfig(backend="callable", energy_weight=0.1, energy_scale_eV=1.0),
        calculator=_spring_pot,
    )
    param_specs = {
        "V0_eV": {"value": float(cl.V0_eV), "bounds": (float(cl.V0_eV) - 2.0, float(cl.V0_eV) + 2.0)}
    }
    cfg = FitConfig(
        loss_mode="mse",
        use_cma=False,
        use_lbfgs=True,
        lbfgs_max_iters=2,
        enforce_wavelength_step_cap=False,
        mlip_prior=prior,
        verify_prescreen=False,
    )
    res = fit_structure(
        cl,
        x_exp=thetas,
        intensity_exp=y_exp,
        param_specs=param_specs,
        scan="polar",
        energies_eV=ek,
        phi_deg=phis,
        config=cfg,
        potential_config=pot,
        solver_config=solv,
    )
    assert res.mlip_summary is not None
    assert res.mlip_summary["n_evals"] >= 1
    assert len(res.mlip_summary["pareto_indices"]) >= 1


def test_mlip_mace_mp_small_smoke() -> None:
    pytest.importorskip("mace")
    pytest.importorskip("ase")
    cl = korringa.cu_111(radius=3.2, depth=2.4, l_max=3)
    cfg = mlip.MLIPConfig(backend="mace_mp", model="small", dispersion=False, default_dtype="float32", device="auto")
    prior = mlip.MLIPPrior(cfg)
    ev = prior.evaluate(cl)
    assert np.isfinite(ev.energy_eV)
    assert ev.n_atoms == cl.n_atoms
