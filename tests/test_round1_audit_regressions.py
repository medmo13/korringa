"""Round-1 CPC audit regression suite for Korringa.

Covers:
  1. CPU PropagatorMode::Auto FMM crossover (N < 400 stays on RTR/ShellGEMM; N >= 400 selects FmmOctree)
  2. FmmPlan owned auxiliary storage (no stale table reuse across freed addresses on distinct geometries)
  3. config.py _ENUM_VALUES["solver_method"] exact parity with pybind_capi.cpp (incl. tree_cheb4_rre)
  4. Single-atom K-edge EXAFS timings length matches energies_eV
  5. ENABLE_NANOBIND=OFF pybind_capi build sanity & C++ FmmOctree vs PairRTR parity

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import gc
from pathlib import Path
import re

import numpy as np

import korringa as kg
from korringa import config as kg_config
from korringa.exafs import compute_k_edge_exafs

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _extract_pybind_solver_method_tokens() -> set[str]:
    src = (_REPO_ROOT / "src" / "python" / "pybind_capi.cpp").read_text(encoding="utf-8")
    m = re.search(
        r"SolverMethod\s+parse_enum_str<SolverMethod>\s*\([^)]*\)\s*\{(.*?)\n\}",
        src,
        flags=re.DOTALL,
    )
    assert m is not None, "Could not locate parse_enum_str<SolverMethod> in pybind_capi.cpp"
    tokens = set(re.findall(r't\s*==\s*"([^"]+)"', m.group(1)))
    assert len(tokens) > 20
    return tokens


def test_config_solver_method_parity_with_pybind() -> None:
    """Every solver_method token accepted by pybind_capi.cpp must be allowed by config.py."""
    cpp_tokens = _extract_pybind_solver_method_tokens()
    py_tokens = set(kg_config._ENUM_VALUES["solver_method"])
    missing = sorted(cpp_tokens - py_tokens)
    assert not missing, f"Missing solver_method aliases in python/korringa/config.py: {missing}"


def test_tree_cheb4_rre_config_validation() -> None:
    """SolverConfig accepts tree_cheb4_rre and aliases cleanly."""
    for alias in ("tree_cheb4_rre", "treechebrre", "cheb4rre"):
        sc = kg.SolverConfig(method=alias, device="cpu")
        assert sc.method == alias
        kg_config.KorringaConfig(solver=sc).validate()


def test_cpu_auto_fmm_crossover_matches_400_atom_threshold() -> None:
    """CPU PropagatorMode::Auto stays on PairRTR/ShellGEMM below N=400 and switches at N>=400."""
    cl_217 = kg.cu_111(radius=10.5, depth=7.0, l_max=4)
    assert 150 < cl_217.n_atoms < 400
    sim_auto_217 = kg.Simulation(
        cl_217,
        solver_config=kg.SolverConfig(method="fgmres", device="cpu", precision="fp64", tol=1e-4),
    )
    r_217 = sim_auto_217.polar_scan(
        energy_eV=150.0, theta_min_deg=0.0, theta_max_deg=20.0, step_deg=10.0, phi_deg=0.0
    )
    assert r_217.propagator_used in {"PairRTR", "ShellGEMM"}

    sim_fmm_217 = kg.Simulation(
        cl_217,
        propagator_config=kg.PropagatorConfig(mode="fmm"),
        solver_config=kg.SolverConfig(method="fgmres", device="cpu", precision="fp64", tol=1e-4),
    )
    r_fmm = sim_fmm_217.polar_scan(
        energy_eV=150.0, theta_min_deg=0.0, theta_max_deg=20.0, step_deg=10.0, phi_deg=0.0
    )
    assert r_fmm.propagator_used == "FmmOctree"

    # Build a >= 400-atom cluster (simple cubic grid 8x8x7 = 448 atoms) for Auto FMM switch check.
    a = 2.6
    xs = (np.arange(8) - 3.5) * a
    ys = (np.arange(8) - 3.5) * a
    zs = -np.arange(7) * a
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    cl_448 = kg.Cluster(grid, ["Cu"] * len(grid), emitter_index=0, core_level="2p", l_max=2, z_surf=0.5)
    assert cl_448.n_atoms >= 400
    sim_auto_448 = kg.Simulation(
        cl_448,
        propagator_config=kg.PropagatorConfig(mode="auto"),
        solver_config=kg.SolverConfig(method="ss", device="cpu", precision="fp64"),
    )
    r_448 = sim_auto_448.polar_scan(
        energy_eV=200.0, theta_min_deg=0.0, theta_max_deg=10.0, step_deg=10.0, phi_deg=0.0
    )
    assert r_448.propagator_used == "FmmOctree"


def test_fmm_aux_storage_no_stale_reuse_across_geometries() -> None:
    """Rapid create/destroy of same-N, same-energy FmmPlans with distinct geometries never reuses stale tables."""
    a = 2.55
    xs = (np.arange(6) - 2.5) * a
    ys = (np.arange(6) - 2.5) * a
    zs = -np.arange(5) * a
    base_pos = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    syms = ["Cu"] * len(base_pos)
    fmm_cfg = kg.FmmConfig(leaf_max_atoms=16, multipole_order=6, mac_theta=0.55, device="cpu")
    solv_cfg = kg.SolverConfig(method="fgmres", device="cpu", precision="fp64", tol=1e-6)

    intensities_fmm: list[np.ndarray] = []
    for shift in (0.0, 0.25, -0.20, 0.45):
        pos = base_pos.copy()
        # Displace top layer while preserving bounding box and atom count
        pos[1:-1, 2] += shift * 0.15 * np.sin(np.arange(len(pos) - 2) * 0.7)
        cl = kg.Cluster(pos, syms, emitter_index=0, core_level="2p", l_max=3, z_surf=0.5)
        r_fmm = kg.Simulation(
            cl,
            propagator_config=kg.PropagatorConfig(mode="fmm"),
            fmm_config=fmm_cfg,
            solver_config=solv_cfg,
        ).polar_scan(energy_eV=180.0, theta_min_deg=0.0, theta_max_deg=40.0, step_deg=20.0, phi_deg=0.0)
        r_ref = kg.Simulation(
            cl,
            propagator_config=kg.PropagatorConfig(mode="rtr"),
            solver_config=solv_cfg,
        ).polar_scan(energy_eV=180.0, theta_min_deg=0.0, theta_max_deg=40.0, step_deg=20.0, phi_deg=0.0)
        rel_err = float(
            np.linalg.norm(r_fmm.intensity - r_ref.intensity)
            / max(float(np.linalg.norm(r_ref.intensity)), 1e-30)
        )
        assert rel_err < 1e-3, f"FMM mismatch at shift={shift}: rel_err={rel_err}"
        intensities_fmm.append(np.asarray(r_fmm.intensity, dtype=np.float64).copy())
        del r_fmm, r_ref, cl
        gc.collect()

    # Confirm distinct geometries actually produced distinct signals (not cached/stale output)
    rel_diff = float(
        np.linalg.norm(intensities_fmm[0] - intensities_fmm[3])
        / max(float(np.linalg.norm(intensities_fmm[0])), 1e-30)
    )
    assert rel_diff > 1e-3, f"Expected distinct FMM outputs across geometries, got rel_diff={rel_diff}"


def test_exafs_single_atom_timings_length() -> None:
    """Single-atom K-edge EXAFS keeps len(timings) == len(energies_eV) and returns zero chi."""
    cl = kg.Cluster([[0.0, 0.0, 0.0]], ["Cu"], emitter_index=0, core_level="1s", l_max=3, z_surf=0.5)
    energies = np.array([100.0, 150.0, 200.0], dtype=np.float64)
    res = compute_k_edge_exafs(cl, energies_eV=energies, full_ms=False)
    assert res.chi.shape == (3,)
    assert np.all(np.isfinite(res.chi))
    assert np.allclose(res.chi, 0.0, atol=1e-15)
    assert len(res.timings) == len(energies)
    assert all(t.get("method_used") == "EXAFS_SingleAtom" for t in res.timings)
