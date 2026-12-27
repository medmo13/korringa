"""Verification tests for korringa v0.5.0 polish items (PRP-04, Debye defaults, EDAC beta, slab/molecule helpers)."""

from __future__ import annotations

import numpy as np
import pytest

import korringa as kp


def _make_cu_cluster(n_layers: int = 2, radius_A: float = 3.2, l_max: int = 4) -> kp.Cluster:
    a = 3.615
    h = a / 2.0
    pos = []
    for k in range(-(n_layers - 1), 1):
        for i in range(-2, 3):
            for j in range(-2, 3):
                if (i + j + k) % 2:
                    continue
                p = np.array([i * h, j * h, k * h], dtype=np.float64)
                if np.linalg.norm(p) <= radius_A:
                    pos.append(p)
    arr = np.asarray(pos, dtype=np.float64)
    em_idx = int(np.argmin(np.linalg.norm(arr, axis=1)))
    return kp.Cluster(
        arr,
        ["Cu"] * len(arr),
        emitter_index=em_idx,
        l_max=l_max,
        z_surf=0.0,
        V0_eV=10.5,
        temperature_K=300.0,
        core_level="2p",
    )


def test_solid_state_debye_defaults() -> None:
    """Light covalent/compound non-metals (N, O, S) default to 500 K instead of 100-200 K."""
    assert kp.element_info("N")[3] == pytest.approx(500.0)
    assert kp.element_info("O")[3] == pytest.approx(500.0)
    assert kp.element_info("S")[3] == pytest.approx(500.0)


def test_postconfig_from_edac_beta_runs() -> None:
    """PostConfig.from_edac_beta(60.0) flips sign to -60.0 deg for EDAC movable-cluster parity."""
    post = kp.PostConfig.from_edac_beta(60.0)
    assert post.pol_mode == "goniometer_linear"
    assert post.light_theta_deg == pytest.approx(-60.0)
    assert post.fixed_crystal is False

    cl = _make_cu_cluster(n_layers=2, radius_A=3.0, l_max=3)
    pot = kp.PotentialConfig(l_max=3, device="cpu")
    solv = kp.SolverConfig(formulation="forward", method="dense_lu", device="cpu")
    sim = kp.Simulation(cl, potential_config=pot, solver_config=solv, post_config=post)
    res = sim.run([120.0], [10.0, 30.0, 50.0], [0.0, 0.0, 0.0])
    intens = np.asarray(res.intensity, dtype=np.float64)
    assert intens.shape == (3,)
    assert np.all(np.isfinite(intens)) and np.all(intens > 0.0)


def test_prp04_pcocr_energy_scan_recycling() -> None:
    """PRP-04: Block_PCOCR multi-energy PhD scan with pcocr_recycle_k > 0 matches unrecycled baseline."""
    cl = _make_cu_cluster(n_layers=2, radius_A=3.2, l_max=3)
    energies = [100.0, 105.0, 110.0, 115.0, 120.0]
    thetas = [0.0, 0.0]
    phis = [0.0, 0.0]

    pot = kp.PotentialConfig(l_max=3, thermal_model="static", device="cpu")
    post = kp.PostConfig(pol_mode="fixed_linear", device="cpu")

    solv_ref = kp.SolverConfig(
        formulation="forward",
        method="block_pcocr",
        tol=1e-7,
        max_iters=150,
        pcocr_block_size=2,
        pcocr_recycle_k=0,
        device="cpu",
    )
    solv_rec = kp.SolverConfig(
        formulation="forward",
        method="block_pcocr",
        tol=1e-7,
        max_iters=150,
        pcocr_block_size=2,
        pcocr_recycle_k=4,
        device="cpu",
    )

    res_ref = kp.Simulation(cl, potential_config=pot, solver_config=solv_ref, post_config=post).run(
        energies, thetas, phis
    )
    res_rec = kp.Simulation(cl, potential_config=pot, solver_config=solv_rec, post_config=post).run(
        energies, thetas, phis
    )

    i_ref = np.asarray(res_ref.intensity, dtype=np.float64)
    i_rec = np.asarray(res_rec.intensity, dtype=np.float64)
    assert i_ref.shape == (5, 2)
    assert i_rec.shape == (5, 2)
    assert np.all(np.isfinite(i_rec)) and np.all(i_rec > 0.0)
    rel_diff = float(np.max(np.abs(i_rec - i_ref) / np.maximum(np.abs(i_ref), 1e-12)))
    assert rel_diff < 1e-5, f"pcocr_recycle_k mismatch: max rel diff = {rel_diff:.3e}"


def test_run_multilayer_slab_no_double_attenuation() -> None:
    """run_multilayer_slab sums per-plane intensities directly without extra exp(-depth/imfp)."""
    a = 3.615
    h = a / 2.0
    planes = []
    for depth_idx in (0, 1):
        base = _make_cu_cluster(n_layers=2, radius_A=3.0, l_max=3)
        z_surf = depth_idx * h
        cl = kp.Cluster(
            base.positions.copy(),
            list(base.symbols),
            emitter_index=base.emitter_index,
            l_max=3,
            z_surf=z_surf,
            V0_eV=10.5,
            temperature_K=300.0,
            core_level="2p",
        )
        planes.append(cl)

    pot = kp.PotentialConfig(l_max=3, imfp_override_A=5.0, device="cpu")
    solv = kp.SolverConfig(formulation="forward", method="dense_lu", device="cpu")
    post = kp.PostConfig(pol_mode="unpolarized", fixed_crystal=True, device="cpu")
    th, ph = [0.0, 25.0, 45.0], [0.0, 0.0, 0.0]

    summed = kp.run_multilayer_slab(
        planes,
        [120.0],
        th,
        ph,
        potential_config=pot,
        solver_config=solv,
        post_config=post,
    )
    direct_0 = np.asarray(
        kp.Simulation(planes[0], potential_config=pot, solver_config=solv, post_config=post)
        .run([120.0], th, ph)
        .intensity
    )
    direct_1 = np.asarray(
        kp.Simulation(planes[1], potential_config=pot, solver_config=solv, post_config=post)
        .run([120.0], th, ph)
        .intensity
    )
    assert np.allclose(summed, direct_0 + direct_1, rtol=1e-12, atol=1e-14)
    # Verify internal attenuation already acted on plane 1 (so plane 1 != plane 0)
    assert float(np.mean(direct_1)) < float(np.mean(direct_0))


def test_run_molecule_mfpad_full_sphere() -> None:
    """run_molecule_mfpad evaluates [0, 180] deg seamlessly via exact R_y(pi) hemisphere split."""
    pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.128]], dtype=np.float64)
    co = kp.Cluster(
        pos, ["C", "O"], emitter_index=0, l_max=4, z_surf=0.0, V0_eV=0.0, temperature_K=0.0, core_level="1s"
    )
    pot = kp.PotentialConfig(l_max=4, thermal_model="static", device="cpu")
    solv = kp.SolverConfig(formulation="forward", method="dense_lu", device="cpu")
    post = kp.PostConfig(pol_mode="fixed_linear", pol_theta_deg=0.0, pol_phi_deg=0.0, device="cpu")

    th = [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0]
    ph = [0.0] * len(th)
    mfpad = kp.run_molecule_mfpad(
        co,
        [100.0],
        th,
        ph,
        potential_config=pot,
        solver_config=solv,
        post_config=post,
    )
    assert mfpad.shape == (1, len(th))
    assert np.all(np.isfinite(mfpad)) and np.all(mfpad > 0.0)
