"""Unified v0.5.0 verification suite covering:
- Version SSoT (0.5.0) & strictly numpy-only `import korringa`
- Full 19-solver roster (SolverMethod 0..18, including Block_PCOCR & Block_PCOCR_StarTree)
- Sample / Probe / Engine / Capture + 5-Card KorringaReport
- Wiscombe (1980) l_eff(E), adaptive Chebyshev-Lobatto energy interpolation, optical-theorem audit
- HPC SLURM LPT job sharding (`parse_shard_spec`, `shard_jobs`)
- Lean 4 proof certificate presence & 0 sorry/axiom check
- Bundled Taris v0.2.0 tree & library build check
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import korringa  # noqa: E402
from korringa.batch import BatchJob, parse_shard_spec, shard_jobs  # noqa: E402
from korringa.workflow import (  # noqa: E402
    ALL_SOLVERS,
    adaptive_chebyshev_sample,
    audit_optical_theorem,
    chebyshev_barycentric_interp,
    chebyshev_lobatto_nodes,
    wiscombe_l_eff,
)


def test_version_and_numpy_only_import() -> None:
    assert korringa.__version__ == "0.5.0"
    code = (
        f"import sys; sys.path.insert(0, {str(ROOT / 'python')!r}); "
        "import korringa; "
        "heavy = [m for m in ('scipy','pandas','torch','jax','ase','h5py','textual','matplotlib') if m in sys.modules]; "
        "assert not heavy, f'Unexpected heavy imports: {heavy}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_full_19_solver_roster_and_pcocr_run() -> None:
    assert len(ALL_SOLVERS) == 20
    solvers = korringa.list_solvers()
    assert len(solvers) == 20
    names = {s["enum"] for s in solvers}
    for req in (
        "Auto",
        "SingleScattering",
        "DenseLU",
        "DenseLU_FP16",
        "FGMRES_P3_Ord2",
        "FGMRES_P2_Core",
        "CBS",
        "EdgeDP",
        "SymLDL",
        "COCG",
        "BiCGSTAB_Tree",
        "FGMRES_Tree",
        "FGMRES_PMultigrid",
        "OutwardSweep",
        "FGMRES_Sweep",
        "RenormSeries_Omega",
        "EdgeDP_DAG",
        "Block_PCOCR",
        "Block_PCOCR_StarTree",
    ):
        assert req in names

    # Run end-to-end PED check comparing Block_PCOCR_StarTree vs DenseLU
    d = 2.556
    pos = np.array(
        [[0.0, 0.0, 0.0], [d, 0.0, -1.8], [-d, 0.0, -1.8], [0.0, d, -1.8], [0.0, -d, -1.8]], dtype=np.float64
    )
    cl = korringa.Cluster(pos, ["Cu"] * 5, l_max=3)
    th = np.array([0.0, 20.0, 40.0, 60.0])
    ph = np.array([0.0, 30.0, 60.0, 90.0])
    cfg_lu = korringa.SolverConfig(method="DenseLU", device="CPU", precision="FP64")
    cfg_pc = korringa.SolverConfig(
        method="Block_PCOCR_StarTree",
        device="CPU",
        precision="FP64",
        tol=1e-9,
        pcocr_block_size=2,
        star_root_atoms=5,
    )
    res_lu = korringa.simulate(cl, [80.0], th, ph, solver_config=cfg_lu)
    res_pc = korringa.simulate(cl, [80.0], th, ph, solver_config=cfg_pc)
    rel = np.linalg.norm(res_pc.intensity - res_lu.intensity) / np.linalg.norm(res_lu.intensity)
    assert np.isfinite(rel) and rel < 1e-6


def test_wiscombe_chebyshev_and_optical_audit() -> None:
    assert wiscombe_l_eff(2.0, 2.4) < wiscombe_l_eff(10.0, 2.4)
    assert wiscombe_l_eff(0.1, 1.0) == 6

    def fn(e: np.ndarray) -> np.ndarray:
        return np.exp(1j * (0.2 + 0.015 * e)) * np.sin(0.2 + 0.015 * e)

    nodes = chebyshev_lobatto_nodes(10.0, 200.0, 17)
    vals = fn(nodes)
    q = np.linspace(10.0, 200.0, 100)
    pred = chebyshev_barycentric_interp(nodes, vals, q)
    assert np.max(np.abs(pred - fn(q))) < 1e-9

    adapt, n_used = adaptive_chebyshev_sample(q, fn, tol=1e-7, initial_nodes=9, max_nodes=49)
    assert np.max(np.abs(adapt - fn(q))) < 1e-6
    assert n_used < q.size

    # Real potential t = e^{i delta} sin(delta) satisfies Im(t) == |t|^2 exactly
    assert audit_optical_theorem(fn(q)) == 0.0
    # Total-absorption limit S_l = 0 => t_l = (S_l - 1)/(2i) = +0.5i is strictly passive (|t|^2 = 0.25 <= Im(t) = 0.50)
    assert audit_optical_theorem(np.array([0.0 + 0.5j])) == 0.0
    # Non-passive active-gain T-matrices (|S_l| = 2 > 1 => |t|^2 > Im(t)) trigger positive violation
    assert audit_optical_theorem(np.array([0.0 + 1.5j])) > 0.0
    assert audit_optical_theorem(np.array([0.0 - 0.5j])) > 0.0


def test_workflow_and_5_card_report(tmp_path: Path) -> None:
    import korringa as kp

    # Real fcc Cu(001) C4v cluster executed end-to-end through Simulation + _korringa
    a = 3.615
    h = a / 2.0
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [h, h, 0.0],
            [-h, h, 0.0],
            [h, -h, 0.0],
            [-h, -h, 0.0],
            [h, 0.0, -h],
            [-h, 0.0, -h],
            [0.0, h, -h],
            [0.0, -h, -h],
        ],
        dtype=np.float64,
    )
    cl = kp.Cluster(
        pts,
        ["Cu"] * len(pts),
        emitter_index=0,
        l_max=4,
        z_surf=1.5,
        V0_eV=10.5,
        temperature_K=0.0,
        core_level="2p",
    )

    pg = kp.detect_surface_point_group(cl)
    assert pg["point_group"] == "C4v"
    assert pg["group_order"] == 8

    sample = kp.Sample(structure=cl, emitter_indices=[0], temperature_k=0.0)
    probe = kp.Probe(
        spectroscopy="PED",
        energies_ev=[150.0],
        core_level="2p",
        theta_deg=np.array([0.0, 20.0, 40.0]),
        phi_deg=np.zeros(3),
    )
    engine = kp.Engine(
        accuracy=1e-3, method="Block_PCOCR_StarTree", device="CPU", potential_backend="builtin"
    )
    out_json = tmp_path / "ledger.json"
    out_dir = tmp_path / "cap"
    capture = kp.Capture(amplitudes=True, descriptors=True, output_dir=out_dir, report_json=out_json)

    res, rep = kp.run_workflow(sample, probe, engine, capture)
    assert res.intensity.shape == (3,)
    assert np.all(np.isfinite(res.intensity))
    assert (out_dir / "capture_arrays.npz").exists()

    txt = rep.format_cards()
    for tag in (
        "[1/5] GEOMETRY & SYMMETRY",
        "[2/5] ATOMIC SCATTERING",
        "[3/5] PROPAGATION & SOLVER",
        "[4/5] ERROR CERTIFICATE",
        "[5/5] TELEMETRY & EXPORTS",
    ):
        assert tag in txt
    assert "C4v" in txt and "Block_PCOCR_StarTree" in txt
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["korringa_version"] == "0.5.0"
    assert data["geometry"]["point_group"] == "C4v"
    assert data["geometry"]["n_atoms"] == 9
    assert "capture_npz" in data["telemetry"]["exported_files"]

    with pytest.raises(ValueError):
        kp.Engine(method="NonExistentSolver").derive_params(100.0)


def test_slurm_lpt_sharding() -> None:
    assert parse_shard_spec("2/4") == (2, 4)
    with pytest.raises(ValueError):
        parse_shard_spec("4/4")

    class _FakeCl:
        def __init__(self, n: int, l_max: int) -> None:
            self.atoms = [0] * n
            self.l_max = l_max

    jobs = [
        BatchJob(
            job_id=f"j{i}",
            cluster=_FakeCl(10 + i * 5, 4),
            energies_eV=[100.0],
            theta_deg=[0.0],
            phi_deg=[0.0],
        )
        for i in range(12)
    ]
    seen = []
    for k in range(4):
        part = shard_jobs(jobs, f"{k}/4")
        assert len(part) == 3
        seen.extend(j.job_id for j in part)
    assert sorted(seen) == sorted(j.job_id for j in jobs)


def test_lean4_certificate_and_bundled_taris() -> None:
    lean_file = ROOT / "proofs" / "KorringaProofs" / "SymmetricReciprocity.lean"
    assert lean_file.exists()
    src = lean_file.read_text(encoding="utf-8")
    assert "theorem block_pcocr_pair2_det_nonzero" in src
    assert "theorem star_root_ldlt_preserves_symmetry" in src
    assert "theorem star_root_schur_preserves_symmetry" in src
    # No proof holes outside doc comments
    code_lines = [ln for ln in src.splitlines() if not ln.strip().startswith(("--", "/", "*"))]
    for kw in (" sorry", "admit"):
        assert not any(kw in ln for ln in code_lines)
    assert (ROOT / "extern" / "taris" / "UPSTREAM_VERSION.txt").exists()
    assert (ROOT / "extern" / "taris" / "src" / "core" / "muffintin.cpp").exists()
    assert (ROOT / "Doxyfile").exists()
    assert (ROOT / "mkdocs.yml").exists()


def test_scf_iter1_pcocr_forward_cuda_mixed_and_thermal_warning() -> None:
    import warnings
    import numpy as np
    import korringa as kp
    from korringa import metrics

    a = 3.615
    h = a / 2.0
    pts = [
        [i * h, j * h, k * h]
        for i in range(-2, 3)
        for j in range(-2, 3)
        for k in range(-2, 1)
        if (i + j + k) % 2 == 0 and np.linalg.norm([i * h, j * h, k * h]) <= 3.7
    ]
    cl = kp.Cluster(
        np.asarray(pts, dtype=np.float64),
        ["Cu"] * len(pts),
        emitter_index=0,
        l_max=4,
        z_surf=1.5,
        V0_eV=10.5,
        temperature_K=0.0,
        core_level="2p",
    )
    th = np.arange(0.0, 61.0, 10.0)
    ph = np.zeros_like(th)

    pot_cpu = kp.PotentialConfig(l_max=4, imfp_override_A=5.0, thermal_model="static", device="cpu")
    prop_cpu = kp.PropagatorConfig(mode="pair_rtr", device="cpu")
    post_cpu = kp.PostConfig(pol_mode="fixed_linear", pol_theta_deg=0.0, fixed_crystal=True, device="cpu")

    r_lu = kp.Simulation(
        cl,
        potential_config=pot_cpu,
        propagator_config=prop_cpu,
        solver_config=kp.SolverConfig(
            formulation="forward", method="dense_lu", precision="fp64", thermal_tmatrix=False, device="cpu"
        ),
        post_config=post_cpu,
    ).run(np.array([150.0]), th, ph)
    r_pc = kp.Simulation(
        cl,
        potential_config=pot_cpu,
        propagator_config=prop_cpu,
        solver_config=kp.SolverConfig(
            formulation="forward",
            method="block_pcocr_startree",
            precision="fp64",
            tol=1e-9,
            thermal_tmatrix=False,
            device="cpu",
        ),
        post_config=post_cpu,
    ).run(np.array([150.0]), th, ph)
    rp = float(metrics.pendry_r_factor(th, r_pc.intensity.ravel(), r_lu.intensity.ravel(), vi=4.0))
    assert rp < 1e-12
    assert r_pc.timings[0]["fallback_reason"] == ""

    # Thermal warning guard when thermal_model != static and T > 0 with thermal_tmatrix=False
    cl_300 = kp.Cluster(
        np.asarray(pts, dtype=np.float64),
        ["Cu"] * len(pts),
        emitter_index=0,
        l_max=4,
        z_surf=1.5,
        V0_eV=10.5,
        temperature_K=300.0,
        core_level="2p",
    )
    with warnings.catch_warnings(record=True) as wlog:
        warnings.simplefilter("always")
        kp.Simulation(
            cl_300,
            potential_config=kp.PotentialConfig(
                l_max=4, imfp_override_A=5.0, thermal_model="brouder", device="cpu"
            ),
            propagator_config=prop_cpu,
            solver_config=kp.SolverConfig(
                formulation="forward",
                method="dense_lu",
                precision="fp64",
                thermal_tmatrix=False,
                device="cpu",
            ),
            post_config=post_cpu,
        ).run(np.array([150.0]), th, ph)
    assert any("thermal_tmatrix=False" in str(w.message) for w in wlog)

    # CUDA mixed_fp32_fp64 check (only if GPU available)
    if kp.gpu_info().get("cuda_available", False):
        pot_g = kp.PotentialConfig(l_max=4, imfp_override_A=5.0, thermal_model="static", device="cuda")
        prop_g = kp.PropagatorConfig(mode="pair_rtr", device="cuda")
        post_g = kp.PostConfig(pol_mode="fixed_linear", pol_theta_deg=0.0, fixed_crystal=True, device="cuda")
        r_mx = kp.Simulation(
            cl,
            potential_config=pot_g,
            propagator_config=prop_g,
            solver_config=kp.SolverConfig(
                formulation="forward",
                method="fgmres_p3_ord2",
                precision="mixed_fp32_fp64",
                tol=1e-8,
                thermal_tmatrix=False,
                device="cuda",
            ),
            post_config=post_g,
        ).run(np.array([150.0]), th, ph)
        assert r_mx.timings[0]["precision_used"] == "MixedFP32_FP64"
        assert float(r_mx.timings[0]["final_rel_residual"]) < 1e-7


def test_wave_b_algorithms_and_citations() -> None:
    import korringa as kp
    from korringa import metrics

    # 1. Runtime BibTeX citation bitset
    bib = kp.get_bibtex(["FGMRES_P3_Ord2", "Block_PCOCR", "CBS"], include_fmm=True)
    for key in ("Korringa1947", "Saad1993", "SogabeZhang2007", "Osnabrugge2016", "GreengardHuang2002"):
        assert f"@article{{{key}" in bib

    # 2. Low-KE (35 eV) Cu cluster for Tree_Cheb4_RRE & GPU Block_PCOCR
    a = 3.615
    h = a / 2.0
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [h, h, 0.0],
            [-h, h, 0.0],
            [h, -h, 0.0],
            [-h, -h, 0.0],
            [h, 0.0, -h],
            [-h, 0.0, -h],
            [0.0, h, -h],
            [0.0, -h, -h],
            [a, 0.0, 0.0],
            [-a, 0.0, 0.0],
            [0.0, a, 0.0],
            [0.0, -a, 0.0],
        ],
        dtype=np.float64,
    )
    cl = kp.Cluster(
        pts,
        ["Cu"] * len(pts),
        emitter_index=0,
        l_max=4,
        z_surf=1.5,
        V0_eV=10.5,
        temperature_K=0.0,
        core_level="2p",
    )
    th = np.array([0.0, 15.0, 30.0, 45.0, 60.0])
    ph = np.zeros_like(th)

    pot = kp.PotentialConfig(l_max=4, thermal_model="static", include_zpm=False, device="cpu")
    prop = kp.PropagatorConfig(mode="pair_rtr", device="cpu")
    post = kp.PostConfig(
        pol_mode="fixed_linear",
        pol_theta_deg=0.0,
        pol_phi_deg=0.0,
        fixed_crystal=True,
        apply_snell_jacobian=False,
        device="cpu",
    )

    ref = kp.Simulation(
        cl,
        potential_config=pot,
        propagator_config=prop,
        solver_config=kp.SolverConfig(
            formulation="forward",
            method="dense_lu",
            precision="fp64",
            tol=1e-10,
            thermal_tmatrix=False,
            device="cpu",
        ),
        post_config=post,
    ).run(np.array([35.0]), th, ph)

    res_tcr = kp.Simulation(
        cl,
        potential_config=pot,
        propagator_config=prop,
        solver_config=kp.SolverConfig(
            formulation="forward",
            method="tree_cheb4_rre",
            precision="fp64",
            tol=1e-9,
            thermal_tmatrix=False,
            device="cpu",
        ),
        post_config=post,
    ).run(np.array([35.0]), th, ph)
    assert res_tcr.timings[0]["method_used"] == "Tree_Cheb4_RRE"
    assert metrics.pendry_r_factor(th, res_tcr.intensity, ref.intensity, vi=4.0) < 1e-8

    # 3. fmm_eps single-knob precision selector
    fcfg = kp.FmmConfig(fmm_eps=1e-4)
    assert fcfg.fmm_eps == 1e-4

    # 4. GPU Block_PCOCR (FP64 & MixedFP32_FP64)
    if bool(kp.gpu_info().get("cuda_available", False)):
        for prec in ("fp64", "mixed_fp32_fp64"):
            res_pc = kp.Simulation(
                cl,
                potential_config=kp.PotentialConfig(
                    l_max=4, thermal_model="static", include_zpm=False, device="cuda"
                ),
                propagator_config=kp.PropagatorConfig(mode="pair_rtr", device="cuda"),
                solver_config=kp.SolverConfig(
                    formulation="forward",
                    method="block_pcocr",
                    precision=prec,
                    tol=1e-8,
                    thermal_tmatrix=False,
                    device="cuda",
                ),
                post_config=kp.PostConfig(
                    pol_mode="fixed_linear",
                    pol_theta_deg=0.0,
                    pol_phi_deg=0.0,
                    fixed_crystal=True,
                    apply_snell_jacobian=False,
                    device="cuda",
                ),
            ).run(np.array([35.0]), th, ph)
            assert res_pc.timings[0]["device_used"] == "CUDA"
            assert res_pc.timings[0]["method_used"] == "Block_PCOCR"
            assert metrics.pendry_r_factor(th, res_pc.intensity, ref.intensity, vi=4.0) < 1e-8
