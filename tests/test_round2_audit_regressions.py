"""Round-2 CPC audit regression suite for Korringa v0.5.0 + bundled Taris v0.2.0.

Covers all 10 Round-2 code fixes:
  1. Default-env OpenMP x OpenBLAS deadlock prevention (OPENBLAS_NUM_THREADS unset)
  2. Low-Ek / high-l_max CUDA FP32 & Mixed Hankel overflow auto-promotion + DenseLU_FP16 residual fallback
  3. Division-free scattered-wave Ramsauer-Townsend continuity (|delta_1| = 0, 1e-14, 9.9e-13, 1.01e-12, 1e-8)
  4. StarRootTreePrecond active for N > 600 atoms + ScanWorkspace pcocr_recycle_k wiring
  5. Default FmmConfig(leaf_max_atoms=16) active V-lists + ErrorCertificate amplification factor
  6. Taris v0_eV override synchronization in from_taris / load_taris_scattering_inputs
  7. audit_optical_theorem passivity + compute_k_edge_exafs API + Probe.spectroscopy strict dispatch
  8. Exact +1j dimensionless T-matrix phase in K-edge full-MS EXAFS
  9. GPL-3.0-or-later SPDX header uniformity, untracked libtaris blobs, and NumPy-only clean import
 10. BOSS global unaliased evaluation (no lambda_e/4 GP clamping) + MLIP gradient inclusion in fit_structure

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import pytest

import korringa as kp
from korringa import _korringa
from korringa.workflow import (
    Engine,
    Probe,
    Sample,
    audit_optical_theorem,
    run_workflow,
)


_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_default_env_no_openblas_deadlock() -> None:
    """Verify tree-preconditioned CPU solvers complete fast when OPENBLAS_NUM_THREADS is unset."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
    }
    env["PYTHONPATH"] = str(_REPO_ROOT / "python")
    code = (
        "import numpy as np, korringa as kp\n"
        "pos_sym = [[0,0,0]]\n"
        "for s1 in (-2.5, 2.5):\n"
        "    pos_sym += [[s1,0,0],[0,s1,0],[s1,s1,-1.8],[s1,-s1,-1.8],[2*s1,0,-3.6],[0,2*s1,-3.6],[s1,s1,0],[s1,-s1,0]]\n"
        "pos_asym = pos_sym + [[0.15, -0.22, 2.10]]\n"
        "th = np.array([10.0, 30.0, 50.0]); ph = np.array([0.0, 45.0, 90.0])\n"
        "for pts in (pos_sym, pos_asym):\n"
        "    for meth, lmax in (('block_pcocr_startree', 8), ('block_pcocr_startree', 12), ('bicgstab_tree', 12)):\n"
        "        cl = kp.Cluster(np.array(pts, float), ['Cu']*len(pts), emitter_index=0, core_level='1s', l_max=lmax)\n"
        "        ref = kp.Simulation(cl, solver_config=kp.SolverConfig(method='dense_lu', device='cpu')).run([150.0], th, ph)\n"
        "        out = kp.Simulation(cl, solver_config=kp.SolverConfig(method=meth, device='cpu')).run([150.0], th, ph)\n"
        "        err = np.max(np.abs(out.intensity - ref.intensity)) / max(np.max(np.abs(ref.intensity)), 1e-30)\n"
        "        assert err < 1e-4, f'{meth} l={lmax} err={err}'\n"
        "print('DEADLOCK_CHECK_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed/hung: stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "DEADLOCK_CHECK_OK" in proc.stdout


@pytest.mark.skipif(
    not bool(kp.gpu_info().get("cuda_available", False)),
    reason="CUDA GPU required for low-Ek Hankel overflow and DenseLU_FP16 fallback test",
)
def test_cuda_low_ek_high_lmax_hankel_and_fp16_fallback() -> None:
    """Verify CUDA FP32/Mixed at Ek=20 eV, l_max=20 and DenseLU_FP16 at l_max=12,16 auto-promote cleanly."""
    pos = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.13], [1.8, 0.0, -1.2], [-1.8, 0.0, -1.2], [0.0, 1.8, -1.2]],
        dtype=np.float64,
    )
    th = np.linspace(10.0, 60.0, 6)
    ph = np.zeros(6)
    cases = [
        (20, "fgmres_p3_ord2", "fp32"),
        (20, "fgmres_p3_ord2", "mixed_fp32_fp64"),
        (12, "dense_lu_fp16", "fp16_fp64"),
        (16, "dense_lu_fp16", "fp16_fp64"),
    ]
    for lmax, meth, prec in cases:
        cl = kp.Cluster(pos, ["C", "O", "Ni", "Ni", "Ni"], emitter_index=0, core_level="1s", l_max=lmax)
        pot = kp.PotentialConfig(l_max=lmax)
        ref = kp.Simulation(
            cl,
            potential_config=pot,
            solver_config=kp.SolverConfig(method="dense_lu", device="cpu", precision="fp64"),
        ).run([20.0], th, ph)
        out = kp.Simulation(
            cl,
            potential_config=pot,
            solver_config=kp.SolverConfig(method=meth, device="gpu", precision=prec, tol=1e-7),
        ).run([20.0], th, ph)
        assert np.all(np.isfinite(out.intensity))
        rel_err = float(
            np.max(np.abs(out.intensity - ref.intensity)) / max(float(np.max(np.abs(ref.intensity))), 1e-30)
        )
        t0 = out.timings[0]
        assert rel_err < 1e-4, f"{meth}/{prec}/l={lmax} rel_err={rel_err}"
        assert float(t0["final_rel_residual"]) < 1e-5
        assert str(t0.get("fallback_reason", "")) != "", (
            f"Expected fallback_reason for {meth}/{prec}/l={lmax}"
        )


def test_ramsauer_townsend_division_free_continuity() -> None:
    """Verify division-free scattered-wave solvers across |delta_1| = 0, 1e-14, 9.9e-13, 1.01e-12, 1e-8."""
    pos = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 2.5, 0.0], [1.25, 1.25, -1.8]], dtype=np.float64)
    cl = kp.Cluster(pos, ["Cu"] * 4, emitter_index=0, core_level="1s", l_max=3)
    th = np.linspace(10.0, 60.0, 6)
    ph = np.linspace(0.0, 75.0, 6)
    cuda_ok = bool(kp.gpu_info().get("cuda_available", False))

    methods = [
        ("sym_ldl", "cpu"),
        ("cocg", "cpu"),
        ("block_pcocr", "cpu"),
        ("block_pcocr_startree", "cpu"),
    ]
    if cuda_ok:
        methods.append(("block_pcocr", "gpu"))

    intensities_at_cut: dict[tuple[str, str, str], dict[float, np.ndarray]] = {}
    for form in ("forward", "reciprocity"):
        for d1 in (0.0, 1e-14, 9.9e-13, 1.01e-12, 1e-8):
            ext = {
                "energies_ext_eV": np.array([100.0]),
                "k_tilde": np.array([2.5 + 0.1j]),
                "delta_l": np.array([[[0.3, d1, 0.2, 0.1]]], dtype=np.complex128),
                "atom_to_type": np.zeros(4, dtype=np.int32),
            }
            ref = kp.Simulation(
                cl,
                external_phases=ext,
                potential_config=kp.PotentialConfig(l_max=3, thermal_model="static"),
                solver_config=kp.SolverConfig(
                    method="dense_lu",
                    device="cpu",
                    precision="fp64",
                    formulation=form,
                    thermal_tmatrix=False,
                    enable_reflection_symmetry=False,
                ),
            ).run([100.0], th, ph)

            for meth, dev in methods:
                out = kp.Simulation(
                    cl,
                    external_phases=ext,
                    potential_config=kp.PotentialConfig(l_max=3, thermal_model="static"),
                    solver_config=kp.SolverConfig(
                        method=meth,
                        device=dev,
                        precision="fp64",
                        formulation=form,
                        thermal_tmatrix=False,
                        tol=1e-10,
                        max_iters=120,
                        enable_reflection_symmetry=False,
                    ),
                ).run([100.0], th, ph)
                rel_err = float(
                    np.max(np.abs(out.intensity - ref.intensity))
                    / max(float(np.max(np.abs(ref.intensity))), 1e-30)
                )
                assert rel_err < 1e-8, f"{form} d1={d1} {meth}/{dev}: rel_err={rel_err}"
                assert float(out.timings[0]["final_rel_residual"]) < 1e-8
                if d1 in (9.9e-13, 1.01e-12):
                    intensities_at_cut.setdefault((form, meth, dev), {})[d1] = out.intensity.copy()

    for key, pair in intensities_at_cut.items():
        jump = float(np.max(np.abs(pair[1.01e-12] - pair[9.9e-13])))
        assert jump < 1e-11, f"Discontinuity across 1e-12 for {key}: {jump}"


def test_startree_above_600_atoms_and_pcocr_recycle() -> None:
    """Verify StarRootTreePrecond remains active for N > 600 and pcocr_recycle_k runs cleanly across energies."""
    # Build 9x9x8 = 648-atom simple lattice cluster (> 600 atoms) with l_max=1
    gx, gy, gz = np.meshgrid(np.arange(9), np.arange(9), np.arange(8), indexing="ij")
    pts = np.column_stack([gx.ravel(), gy.ravel(), -gz.ravel()]).astype(np.float64) * 2.55
    cl_big = kp.Cluster(pts, ["Cu"] * len(pts), emitter_index=0, core_level="1s", l_max=1)
    assert cl_big.n_atoms == 648

    ext_big = {
        "energies_ext_eV": np.array([120.0]),
        "k_tilde": np.array([2.8 + 0.15j]),
        "delta_l": np.array([[[0.25, 0.15]]], dtype=np.complex128),
        "atom_to_type": np.zeros(cl_big.n_atoms, dtype=np.int32),
    }
    out_star = kp.Simulation(
        cl_big,
        external_phases=ext_big,
        potential_config=kp.PotentialConfig(l_max=1, thermal_model="static"),
        solver_config=kp.SolverConfig(
            method="block_pcocr_startree",
            device="cpu",
            formulation="forward",
            thermal_tmatrix=False,
            tol=1e-6,
            enable_reflection_symmetry=False,
        ),
    ).run([120.0], [15.0, 35.0], [0.0, 30.0])
    t0 = out_star.timings[0]
    assert t0["method_used"] == "Block_PCOCR_StarTree"
    assert float(t0["preconditioner_ms"]) > 0.0
    assert str(t0.get("fallback_reason", "")) == ""

    # Multi-energy pcocr_recycle_k parity check
    cl_sm = kp.cu_001(radius=4.0, depth=3.0, l_max=3)
    energies = [120.0, 125.0, 130.0]
    r_no_rec = kp.Simulation(
        cl_sm,
        solver_config=kp.SolverConfig(
            method="block_pcocr_startree",
            device="cpu",
            formulation="forward",
            pcocr_recycle_k=0,
            tol=1e-8,
            enable_reflection_symmetry=False,
        ),
    ).run(energies, [10.0, 30.0], [0.0, 45.0])
    r_rec = kp.Simulation(
        cl_sm,
        solver_config=kp.SolverConfig(
            method="block_pcocr_startree",
            device="cpu",
            formulation="forward",
            pcocr_recycle_k=4,
            tol=1e-8,
            enable_reflection_symmetry=False,
        ),
    ).run(energies, [10.0, 30.0], [0.0, 45.0])
    assert np.allclose(r_rec.intensity, r_no_rec.intensity, rtol=1e-6, atol=1e-8)


def test_fmm_active_vlists_and_error_certificate() -> None:
    """Verify FmmConfig defaults leaf_max_atoms=16 (active V-lists for N ~ 180) and ErrorCertificate bounds error."""
    fmm_cfg = kp.FmmConfig()
    assert fmm_cfg.leaf_max_atoms == 16

    cl_fmm = kp.cu_001(radius=8.5, depth=8.0, l_max=4)
    assert 129 <= cl_fmm.n_atoms <= 384
    fplan = _korringa.build_fmm_plan(
        cl_fmm.to_c_dict(),
        complex(4.5, 0.08),
        fmm_cfg.to_c_dict(),
        kp.PropagatorConfig(mode="fmm_octree", device="cpu").to_c_dict(),
    )
    assert int(fplan["n_m2l_pairs"]) > 0
    assert float(fplan["multipole_error_bound"]) > 0.0

    # 55-atom Cu Ek=30 eV ErrorCertificate check vs DenseLU FP64
    cl_55 = kp.cu_111(radius=5.5, depth=4.5, l_max=6)
    th = np.linspace(5.0, 65.0, 13)
    ph = np.zeros_like(th)
    ref = kp.Simulation(
        cl_55,
        solver_config=kp.SolverConfig(method="dense_lu", device="cpu", precision="fp64"),
    ).run([30.0], th, ph)
    approx = kp.Simulation(
        cl_55,
        solver_config=kp.SolverConfig(method="fgmres_p3_ord2", device="cpu", precision="fp64", tol=1e-7),
    ).run([30.0], th, ph)
    rel_l2 = float(
        np.linalg.norm(approx.intensity - ref.intensity) / max(float(np.linalg.norm(ref.intensity)), 1e-30)
    )
    est_bnd = float(approx.certificates[0].total_estimated_bound)
    assert est_bnd >= rel_l2, f"ErrorCertificate underpredicted: est_bnd={est_bnd} < rel_l2={rel_l2}"


def test_taris_v0_override_updates_k_tilde() -> None:
    """Verify from_taris(..., v0_eV=5) vs v0_eV=25 updates Re(k_tilde) instead of clobbering it."""
    taris_py = _REPO_ROOT / "extern" / "taris" / "python"
    if (taris_py / "taris" / "__init__.py").is_file() and str(taris_py) not in sys.path:
        sys.path.insert(0, str(taris_py))
    import taris

    cl = kp.Cluster(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.55]]), ["Cu", "Cu"], emitter_index=0, l_max=4)
    tc = cl.to_taris()
    t_res = taris.Calculator(
        spectroscopy="PED",
        xc="hl",
        relativity="sr",
        mt_mode="norman",
        imfp="tpp2m",
        lmax_mode="imposed",
        imposed_lmax=4,
    ).calculate(tc, kinetic_energy=[100.0], level="1s")
    _, pt5 = kp.from_taris((cl, t_res), v0_eV=5.0)
    _, pt25 = kp.from_taris((cl, t_res), v0_eV=25.0)
    k5 = complex(np.asarray(pt5["k_tilde"]).ravel()[0])
    k25 = complex(np.asarray(pt25["k_tilde"]).ravel()[0])
    expected_k5 = float(np.sqrt((100.0 + 5.0) / 3.8099821161548598))
    expected_k25 = float(np.sqrt((100.0 + 25.0) / 3.8099821161548598))
    assert abs(k5.real - expected_k5) < 1e-4
    assert abs(k25.real - expected_k25) < 1e-4
    assert k25.real > k5.real + 0.2


def test_optical_theorem_and_exafs_api_and_probe_dispatch() -> None:
    """Verify audit_optical_theorem, compute_k_edge_exafs (+1j MS phase), and Probe.spectroscopy validation."""
    d_real = np.linspace(0.05, 1.1, 10)
    assert audit_optical_theorem(np.exp(1j * d_real) * np.sin(d_real)) == 0.0
    assert audit_optical_theorem(1j * np.exp(1j * d_real) * np.sin(d_real), convention="korringa") == 0.0
    assert audit_optical_theorem(np.array([0.0 + 0.5j])) == 0.0
    assert audit_optical_theorem(np.array([0.0 + 1.5j])) > 0.7
    assert audit_optical_theorem(np.array([0.0 - 0.5j])) > 0.7

    # Equilateral 3-atom Cu triangle where 3-leg double scattering 0 -> 1 -> 2 -> 0 tests the +1j T-matrix phase
    r0 = 2.55
    pos = np.array(
        [[0.0, 0.0, 0.0], [r0, 0.0, 0.0], [0.5 * r0, 0.5 * np.sqrt(3.0) * r0, 0.0]],
        dtype=np.float64,
    )
    l_max = 3
    cl = kp.Cluster(
        pos, ["Cu"] * 3, emitter_index=0, l_max=l_max, V0_eV=0.0, temperature_K=0.0, core_level="1s"
    )
    pk = 3.6 + 0.06j
    deltas = np.array([0.42 + 0.02j, -0.28 + 0.01j, 0.35 + 0.015j, 0.08 + 0.005j], dtype=np.complex128)
    phases = {
        "delta_l": deltas[None, None, :],
        "k_tilde": np.array([pk], dtype=np.complex128),
        "atom_to_type": np.zeros(3, dtype=np.int32),
        "v0_eV": 0.0,
    }
    res_ms = kp.compute_k_edge_exafs(
        cl,
        phases,
        full_ms=True,
        solver_config=kp.SolverConfig(method="dense_lu", device="cpu", thermal_tmatrix=False),
    )
    res_ss = kp.compute_k_edge_exafs(
        cl,
        phases,
        full_ms=False,
        solver_config=kp.SolverConfig(method="dense_lu", device="cpu", thermal_tmatrix=False),
    )

    # Direct dense matrix inversion reference in Python using exact t_l = +1j * exp(i*d) * sin(d)
    n_lm = (l_max + 1) ** 2
    n_dim = 3 * n_lm
    plan = _korringa.build_rtr_plan(
        cl.to_c_dict(), pk, kp.PropagatorConfig(mode="pair_rtr", device="cpu").to_c_dict()
    )
    G0 = np.asarray(_korringa.apply_g0(plan, np.eye(n_dim, dtype=np.complex128)), dtype=np.complex128)
    t_diag = np.zeros(n_dim, dtype=np.complex128)
    t_bug = np.zeros(n_dim, dtype=np.complex128)
    for a in range(3):
        for l in range(l_max + 1):
            sl = slice(a * n_lm + l * l, a * n_lm + (l + 1) * (l + 1))
            t_diag[sl] = 1j * np.exp(1j * deltas[l]) * np.sin(deltas[l])
            t_bug[sl] = np.exp(1j * deltas[l]) * np.sin(deltas[l])
    T = np.diag(t_diag)
    T_sc = T.copy()
    T_sc[:n_lm, :n_lm] = 0.0
    M_ms = G0 @ np.linalg.solve(np.eye(n_dim) - T @ G0, T @ G0)
    M_ss = G0 @ T_sc @ G0
    p_idx = [1, 2, 3]
    chi_ms_exact = float(np.real(np.exp(2j * deltas[1]) * np.trace(M_ms[np.ix_(p_idx, p_idx)])) / 3.0)
    chi_ss_exact = float(np.real(np.exp(2j * deltas[1]) * np.trace(M_ss[np.ix_(p_idx, p_idx)])) / 3.0)

    T_b = np.diag(t_bug)
    M_bug = G0 @ np.linalg.solve(np.eye(n_dim) - T_b @ G0, T_b @ G0)
    chi_bug = float(-np.imag(np.exp(2j * deltas[1]) * np.trace(M_bug[np.ix_(p_idx, p_idx)])) / 3.0)

    assert abs(float(res_ss.chi[0]) - chi_ss_exact) < 1e-12
    assert abs(float(res_ms.chi[0]) - chi_ms_exact) < 1e-12
    assert abs(chi_ms_exact - chi_bug) > 1e-4

    # Workflow dispatch for EXAFS vs unsupported XANES/LEED
    wf_res, wf_rep = run_workflow(
        Sample(structure=cl, temperature_k=0.0),
        Probe(spectroscopy="EXAFS", energies_ev=[100.0, 150.0], core_level="1s"),
        Engine(potential_backend="builtin", thermal_tmatrix=False, method="DenseLU", device="CPU"),
    )
    assert hasattr(wf_res, "chi") and wf_res.chi.shape == (2,)
    assert wf_rep.geometry.n_atoms == 3

    for bad_spec in ("XANES", "LEED"):
        with pytest.raises(ValueError, match="Unsupported Probe.spectroscopy"):
            run_workflow(
                Sample(structure=cl), Probe(spectroscopy=bad_spec), Engine(potential_backend="builtin")
            )


def test_spdx_cleanroom_and_numpy_only_import() -> None:
    """Verify zero MIT SPDX tags, zero git-tracked libtaris.so* blobs, and strict NumPy-only import."""
    proc_ls = subprocess.run(
        ["git", "ls-files", "extern/taris/python/taris/libtaris.so*"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc_ls.stdout.strip() == ""

    proc_cr = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / "check_cleanroom.py"), "--audit-libs"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_cr.returncode == 0, proc_cr.stdout + proc_cr.stderr


def test_fit_boss_no_step_aliasing_and_mlip_jac() -> None:
    """Verify stage='boss' bypasses lambda_e/4 step clamping while stage='lbfgs' enforces it, and _jac includes MLIP."""
    from korringa.fit import FitConfig, FitParameter, FitParameterTree, _FitObjectiveTracker, fit_structure
    from korringa.mlip import MLIPConfig, MLIPPrior

    tree = FitParameterTree([FitParameter("dz", 0.0, (-2.0, 2.0), is_spatial=True)])
    cfg = FitConfig(kinetic_energy_eV=150.0, v0_eV=10.0, enforce_wavelength_step_cap=True)
    cap = cfg.effective_step_cap_A()
    assert 0.2 < cap < 0.4

    seen_x: list[float] = []
    tracker = _FitObjectiveTracker(
        lambda x: seen_x.append(float(x[0])) or float((x[0] - 1.2) ** 2), tree, cfg
    )
    _, x_boss = tracker.evaluate(np.array([1.2]), np.array([0.0]), stage="boss")
    assert abs(float(x_boss[0]) - 1.2) < 1e-12
    assert abs(seen_x[-1] - 1.2) < 1e-12

    _, x_lbfgs = tracker.evaluate(np.array([1.2]), np.array([0.0]), stage="lbfgs")
    assert abs(float(x_lbfgs[0]) - cap) < 1e-12

    # Verify fit_structure L-BFGS-B gradient includes MLIP penalty derivative
    cl = kp.Cluster(
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.40]]), ["C", "O"], emitter_index=0, l_max=2, core_level="1s"
    )
    th = np.array([0.0, 25.0, 50.0])
    ph = np.zeros(3)
    i_exp = (
        kp.Simulation(
            cl,
            potential_config=kp.PotentialConfig(l_max=2, thermal_model="static"),
            solver_config=kp.SolverConfig(method="dense_lu", device="cpu", thermal_tmatrix=False),
        )
        .run([100.0], th, ph)
        .intensity
    )

    prior = MLIPPrior(
        MLIPConfig(backend="callable", energy_weight=2.0, force_weight=0.0, energy_scale_eV=1.0),
        calculator=lambda pos, syms: (float(5.0 * (pos[1, 2] - 1.90) ** 2), np.zeros((2, 3))),
        e_ref_eV=0.0,
    )
    res = fit_structure(
        cl,
        th,
        i_exp,
        [
            {
                "name": "z_O",
                "atom_index": 1,
                "axis": "z",
                "bounds": (1.50, 2.60),
                "mode": "absolute",
                "value": 2.40,
            }
        ],
        scan="polar",
        energies_eV=100.0,
        phi_deg=0.0,
        potential_config=kp.PotentialConfig(l_max=2, thermal_model="static"),
        solver_config=kp.SolverConfig(method="dense_lu", device="cpu", thermal_tmatrix=False),
        config=FitConfig(
            use_cma=False,
            use_boss=False,
            use_lbfgs=True,
            lbfgs_max_iters=15,
            loss_mode="mse",
            verify_prescreen=False,
            mlip_prior=prior,
        ),
    )
    # With heavy MLIP spring pulling z_O toward 1.90 A from 2.40 A, L-BFGS-B must move z_O downward significantly
    assert float(res.best_params["z_O"]) < 2.25


def test_sym_ldl_fallback_lu_populates_fallback_reason() -> None:
    """Verify every SymLDL_FallbackLU branch on CPU populates a non-empty fallback_reason."""
    cl = kp.Cluster(
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.13]], dtype=np.float64),
        ["C", "O"],
        emitter_index=0,
        l_max=16,
        core_level="1s",
    )
    th = np.array([0.0, 30.0, 60.0], dtype=np.float64)
    ph = np.zeros_like(th)

    # 1. Explicit gate fallback (use_diagonal_balancing=False)
    res_gate = kp.Simulation(
        cl,
        potential_config=kp.PotentialConfig(l_max=16, thermal_model="static"),
        solver_config=kp.SolverConfig(
            method="sym_ldl",
            device="cpu",
            precision="fp64",
            use_diagonal_balancing=False,
        ),
    ).run([20.0], th, ph)
    assert res_gate.method_used == "SymLDL_FallbackLU"
    assert res_gate.fallback_reason == "diagonal_balancing_disabled"

    # 2. Pure FP32 (no IR) at Ek=20 eV, l_max=16 triggers !ok -> SymLDL_FallbackLU rescue
    res_rescue = kp.Simulation(
        cl,
        potential_config=kp.PotentialConfig(l_max=16, thermal_model="static"),
        solver_config=kp.SolverConfig(
            method="sym_ldl",
            device="cpu",
            precision="fp32",
            formulation="reciprocity",
        ),
    ).run([20.0], th, ph)
    assert res_rescue.method_used == "SymLDL_FallbackLU"
    assert res_rescue.fallback_reason == "sym_ldl_growth_or_residual_exceeded"
    assert np.all(np.isfinite(res_rescue.intensity))
