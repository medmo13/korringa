"""Tests for korringa.batch (VRAM-admitted batch runner) and korringa.surface (ASE surface toolkit)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from korringa import Cluster, KorringaCache, KorringaConfig, SolverConfig
from korringa.batch import (
    BatchJob,
    BatchResult,
    _admit_device,
    _compute_vram_budget_mib,
    estimate_job_vram_mib,
    load_batch_manifest,
    run_batch,
)
from korringa.surface import (
    add_adsorbate_cluster,
    apply_strain_and_buckling,
    apply_substitution,
    apply_vacancy,
    build_ase_slab,
    carve_hemisphere_from_ase,
    generate_height_sweep_jobs,
)


def _fast_ss_config(device: str = "auto") -> KorringaConfig:
    cfg = KorringaConfig.for_ped(l_max=4, device=device, method="single_scattering")
    cfg.solver = SolverConfig(method="single_scattering", device=device)
    cfg.potential.l_max = 4
    return cfg


def _make_cluster(n_atoms: int, l_max: int = 4, symbol: str = "Cu") -> Cluster:
    pos = np.array([[0.0, 0.0, 0.0]] + [[2.5 * i, 0.0, 0.0] for i in range(1, n_atoms)], dtype=np.float64)
    return Cluster(
        positions=pos,
        symbols=[symbol] * n_atoms,
        emitter_index=0,
        l_max=l_max,
        core_level="1s",
        V0_eV=10.0,
        temperature_K=0.0,
    )


def test_import_purity_no_ase_on_batch_or_surface_import() -> None:
    """Importing korringa.batch (and korringa.surface) must not import ase."""
    py_dir = str(Path(__file__).resolve().parents[1] / "python")
    code = (
        f"import sys; sys.path.insert(0, {py_dir!r}); "
        "import korringa.batch; "
        "assert 'ase' not in sys.modules, 'ase leaked on batch import'; "
        "import korringa.surface; "
        "assert 'ase' not in sys.modules, 'ase leaked on surface import'; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "OK" in proc.stdout


def test_estimate_job_vram_mib_and_admission(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check fitted RTX A500 VRAM formula, reserve env var, and admission/spill rules."""
    # Exact fitted formula for FP16-stored / auto: 1.15 * (1.175 * 4 * n^2 / 2^20 + 338.0)
    n_atoms, l_max = 100, 9  # n = 100 * 100 = 10000
    n = n_atoms * (l_max + 1) ** 2
    expected_auto = 1.15 * (1.175 * 4.0 * n * n / (1024.0 * 1024.0) + 338.0)
    assert estimate_job_vram_mib(n_atoms, l_max, method="auto") == pytest.approx(expected_auto, rel=1e-9)
    assert estimate_job_vram_mib(n_atoms, l_max, method="dense_lu_fp16") == pytest.approx(
        expected_auto, rel=1e-9
    )

    expected_fp32 = 1.15 * (1.175 * 8.0 * n * n / (1024.0 * 1024.0) + 338.0)
    assert estimate_job_vram_mib(n_atoms, l_max, method="dense_lu") == pytest.approx(expected_fp32, rel=1e-9)
    assert estimate_job_vram_mib(n_atoms, l_max, method="single_scattering") < expected_auto

    with pytest.raises(ValueError):
        estimate_job_vram_mib(0, 4)
    with pytest.raises(ValueError):
        estimate_job_vram_mib(4, -1)

    monkeypatch.setenv("KORRINGA_VRAM_RESERVE_MIB", "512")
    avail, b_vram, free, res = _compute_vram_budget_mib(free_mib=2812.0)
    assert avail is True
    assert free == pytest.approx(2812.0)
    assert res == pytest.approx(512.0)
    assert b_vram == pytest.approx((2812.0 - 512.0) / 1.15)

    # Admission: fits budget -> GPU; exceeds budget with active GPU -> wait; exceeds alone -> CPU spill
    assert _admit_device("auto", True, 500.0, 2000.0, 400.0, 1) == ("gpu", 500.0, None)
    dev_wait, rsv_wait, note_wait = _admit_device("auto", True, 1800.0, 2000.0, 400.0, 1)
    assert dev_wait is None and rsv_wait == 0.0 and note_wait == "waiting_for_vram"
    dev_spill, rsv_spill, note_spill = _admit_device("auto", True, 2500.0, 2000.0, 0.0, 0)
    assert dev_spill == "cpu" and rsv_spill == 0.0 and note_spill is not None and "spill" in note_spill


def test_run_batch_serial_ordering_resume_progress_and_error_isolation(tmp_path: Path) -> None:
    """Verify largest_first ordering, manifest/progress schemas, error isolation, and resume hits."""
    cfg = _fast_ss_config(device="cpu")
    jobs = [
        BatchJob(
            job_id="small",
            cluster=_make_cluster(2, l_max=4),
            energies_eV=[120.0],
            theta_deg=[0.0, 30.0],
            phi_deg=[0.0, 0.0],
            config=cfg,
        ),
        BatchJob(
            job_id="large",
            cluster=_make_cluster(4, l_max=4),
            energies_eV=[120.0],
            theta_deg=[0.0, 30.0],
            phi_deg=[0.0, 0.0],
            config=cfg,
        ),
        BatchJob(
            job_id="bad_energy",
            cluster=_make_cluster(2, l_max=4),
            energies_eV=[-50.0],
            theta_deg=[0.0, 30.0],
            phi_deg=[0.0, 0.0],
            config=cfg,
        ),
        BatchJob(
            job_id="medium",
            cluster=_make_cluster(3, l_max=4),
            energies_eV=[120.0],
            theta_deg=[0.0, 30.0],
            phi_deg=[0.0, 0.0],
            config=cfg,
        ),
    ]

    out_dir = tmp_path / "batch_serial"
    prog_path = out_dir / "progress.json"
    cache = KorringaCache(max_ram_entries=16, cache_dir=tmp_path / "kcache")

    summary = run_batch(
        jobs,
        output_dir=out_dir,
        max_workers=1,
        device="cpu",
        resume=True,
        cache=cache,
        progress_path=prog_path,
        keep_results_in_memory=True,
    )

    assert summary["n_total"] == 4
    assert summary["n_ok"] == 3
    assert summary["n_cached"] == 0
    assert summary["n_error"] == 1
    assert summary["order_policy"] == "largest_first"
    assert summary["job_order"] == ["large", "medium", "small", "bad_energy"]
    assert summary["wall_s"] >= 0.0
    assert summary["throughput_jobs_per_s"] > 0.0
    assert len(summary["results"]) == 4
    assert all(isinstance(r, BatchResult) for r in summary["results"])

    by_id = {r.job_id: r for r in summary["results"]}
    assert by_id["large"].status == "ok" and Path(by_id["large"].result_path).is_file()
    assert by_id["medium"].status == "ok" and Path(by_id["medium"].result_path).is_file()
    assert by_id["small"].status == "ok" and Path(by_id["small"].result_path).is_file()
    assert by_id["bad_energy"].status == "error" and by_id["bad_energy"].error is not None
    assert set(summary["in_memory_results"].keys()) == {"large", "medium", "small"}

    # Check manifest schema
    manifest = load_batch_manifest(out_dir / "manifest.json")
    assert manifest["schema"] == "korringa.batch_manifest/v1"
    assert manifest["n_ok"] == 3 and manifest["n_error"] == 1
    assert len(manifest["jobs"]) == 4

    # Check progress.json schema
    progress = json.loads(prog_path.read_text(encoding="utf-8"))
    for key in (
        "schema",
        "n_total",
        "n_done",
        "n_ok",
        "n_cached",
        "n_error",
        "n_in_flight",
        "n_pending",
        "elapsed_s",
        "throughput_jobs_per_s",
        "b_vram_mib",
        "completed",
        "updated_at",
    ):
        assert key in progress
    assert progress["schema"] == "korringa.batch_progress/v1"
    assert progress["n_done"] == 4
    assert progress["completed"] is True

    # Resume run: valid jobs hit disk cache with status="cached"
    resumed = run_batch(
        jobs,
        output_dir=out_dir,
        max_workers=1,
        device="cpu",
        resume=True,
        cache=cache,
        keep_results_in_memory=True,
    )
    assert resumed["n_total"] == 4
    assert resumed["n_cached"] == 3
    assert resumed["n_ok"] == 0
    assert resumed["n_error"] == 1
    assert set(resumed["in_memory_results"].keys()) == {"large", "medium", "small"}


def test_run_batch_multiprocess_workers_2(tmp_path: Path) -> None:
    """Verify multi-process (max_workers=2, spawn) execution and thread capping."""
    cfg = _fast_ss_config(device="cpu")
    jobs = [
        BatchJob(
            job_id=f"mp_{i}",
            cluster=_make_cluster(2 + (i % 2), l_max=4),
            energies_eV=[110.0 + 10.0 * i],
            theta_deg=[0.0, 25.0],
            phi_deg=[0.0, 0.0],
            config=cfg,
        )
        for i in range(4)
    ]
    out_dir = tmp_path / "batch_mp"
    summary = run_batch(
        jobs, output_dir=out_dir, max_workers=2, device="cpu", resume=True, keep_results_in_memory=True
    )
    assert summary["n_total"] == 4
    assert summary["n_ok"] == 4
    assert summary["n_error"] == 0
    assert summary["max_workers"] == 2
    assert summary["threads_per_worker"] >= 1
    assert len(summary["in_memory_results"]) == 4
    for br in summary["results"]:
        assert br.status == "ok"
        assert br.result_path is not None and Path(br.result_path).is_file()
        assert br.telemetry["threads_per_worker"] == summary["threads_per_worker"]


def test_surface_slab_adsorbate_defects_and_strain() -> None:
    """Test build_ase_slab, add_adsorbate_cluster, apply_vacancy, apply_substitution, apply_strain_and_buckling."""
    pytest.importorskip("ase")

    slab = build_ase_slab("Cu", facet="111", size=(3, 3, 4), vacuum=10.0, l_max=2)
    assert slab.n_atoms == 36
    assert slab.metadata["facet"] == [1, 1, 1]
    assert slab.metadata["z_surf_A"] == pytest.approx(slab.z_surf)
    assert slab.z_surf == pytest.approx(float(np.max(slab.positions[:, 2])))
    assert slab.debye_temp_K == pytest.approx(343.0)

    # Atomic adsorbate on fcc hollow site
    o_slab = add_adsorbate_cluster(slab, "O", site="fcc", height_A=1.8, emitter_index="adsorbate")
    assert o_slab.n_atoms == 37
    assert o_slab.symbols[-1] == "O"
    assert o_slab.emitter_index == 36
    assert o_slab.z_surf > slab.z_surf + 1.5
    assert o_slab.metadata["z_surf_A"] == pytest.approx(o_slab.z_surf)
    assert o_slab.metadata["is_adsorbate"][-1] == 1

    # Diatomic CO molecule with tilt and azimuth
    co_slab = add_adsorbate_cluster(
        slab, "CO", site="ontop", height_A=1.9, tilt_deg=20.0, azimuth_deg=45.0, emitter_index="adsorbate"
    )
    assert co_slab.n_atoms == 38
    assert sorted(co_slab.symbols[-2:]) == ["C", "O"]
    assert co_slab.symbols[co_slab.emitter_index] == "C"
    assert co_slab.z_surf == pytest.approx(float(np.max(co_slab.positions[:, 2])))
    assert co_slab.metadata["z_surf_A"] == pytest.approx(co_slab.z_surf)
    bond_vec = co_slab.positions[-2] - co_slab.positions[-1]
    if bond_vec[2] < 0:
        bond_vec = -bond_vec
    tilt_meas = np.degrees(np.arccos(np.clip(bond_vec[2] / np.linalg.norm(bond_vec), -1.0, 1.0)))
    assert tilt_meas == pytest.approx(20.0, abs=1.0)

    # Vacancy guard on emitter atom
    with pytest.raises(ValueError, match="emitter"):
        apply_vacancy(o_slab, o_slab.emitter_index)

    # Vacancy before emitter remaps emitter_index cleanly
    old_em_pos = o_slab.positions[o_slab.emitter_index].copy()
    vac = apply_vacancy(o_slab, [0, 2])
    assert vac.n_atoms == o_slab.n_atoms - 2
    assert vac.emitter_index == o_slab.emitter_index - 2
    assert np.allclose(vac.positions[vac.emitter_index], old_em_pos)
    assert len(vac.metadata["is_adsorbate"]) == vac.n_atoms

    # Substitution preserves emitter_index and updates species
    sub = apply_substitution(vac, {0: "Ni", 1: "Au"})
    assert sub.symbols[0] == "Ni"
    assert sub.symbols[1] == "Au"
    assert sub.emitter_index == vac.emitter_index

    # Strain and buckling
    strained = apply_strain_and_buckling(
        slab,
        biaxial_strain=0.05,
        top_layer_shift_A=0.15,
        buckling_A=0.2,
    )
    assert strained.n_atoms == slab.n_atoms
    top_mask = np.asarray(slab.metadata["layer"]) == 1
    orig_xy_span = np.ptp(slab.positions[:, 0])
    new_xy_span = np.ptp(strained.positions[:, 0])
    assert new_xy_span == pytest.approx(orig_xy_span * 1.05, rel=1e-6)
    dz_top = strained.positions[top_mask, 2] - slab.positions[top_mask, 2]
    assert np.ptp(dz_top) == pytest.approx(0.2, abs=1e-6)
    assert np.max(strained.positions[top_mask, 2]) == pytest.approx(
        float(np.max(slab.positions[top_mask, 2])) + 0.15 + 0.1, abs=1e-6
    )


def test_carve_hemisphere_from_ase_taris_roundtrip() -> None:
    """Verify carve_hemisphere_from_ase auto-populates z_surf_A, temperature_K, debye_temp_K, metadata."""
    ase_build = pytest.importorskip("ase.build")
    bulk = ase_build.bulk("Cu", "fcc", a=3.615)
    slab_ase = ase_build.surface(bulk, (1, 1, 1), layers=4, vacuum=10.0, periodic=True)
    slab_ase.info["taris_temperature_K"] = 180.0
    slab_ase.info["taris_debye_temp_K"] = 315.0
    slab_ase.info["taris_metadata"] = json.dumps({"tag": "cu111_demo"})

    top_idx = int(np.argmax(slab_ase.positions[:, 2]))
    cl = carve_hemisphere_from_ase(slab_ase, top_idx, radius_A=5.5, depth_A=4.5)
    assert cl.emitter_index == 0
    assert np.allclose(cl.positions[0], [0.0, 0.0, 0.0])
    assert cl.temperature_K == pytest.approx(180.0)
    assert cl.debye_temp_K == pytest.approx(315.0)
    assert cl.z_surf == pytest.approx(0.0, abs=1e-6)
    assert cl.metadata["z_surf_A"] == pytest.approx(cl.z_surf)
    assert cl.metadata["tag"] == "cu111_demo"
    assert np.all(np.linalg.norm(cl.positions, axis=1) <= 5.5 + 1e-6)

    taris_dict = cl.to_taris_dict()
    assert taris_dict["z_surf_angstrom"] == pytest.approx(cl.z_surf)
    assert taris_dict["temperature_K"] == pytest.approx(180.0)
    assert taris_dict["debye_temp_K"] == pytest.approx(315.0)
    assert taris_dict["metadata"]["tag"] == "cu111_demo"


def test_height_sweep_jobs_fed_into_run_batch(tmp_path: Path) -> None:
    """End-to-end: build ASE slab -> add O -> generate height sweep jobs -> run_batch."""
    pytest.importorskip("ase")
    slab = build_ase_slab("Cu", facet="111", size=(2, 2, 2), vacuum=8.0, l_max=4)
    base = add_adsorbate_cluster(slab, "O", site="ontop", height_A=1.8, emitter_index="adsorbate")
    cfg = _fast_ss_config(device="cpu")

    jobs = generate_height_sweep_jobs(
        base,
        heights_A=[1.6, 1.8, 2.0],
        energies_eV=[150.0],
        theta_deg=[0.0, 30.0],
        phi_deg=[0.0, 0.0],
        config=cfg,
    )
    assert len(jobs) == 3
    for h_exp, job in zip([1.6, 1.8, 2.0], jobs):
        assert job.metadata["height_A"] == pytest.approx(h_exp)
        z_sub = float(np.max(job.cluster.positions[:-1, 2]))
        z_ads = float(job.cluster.positions[-1, 2])
        assert (z_ads - z_sub) == pytest.approx(h_exp, abs=1e-6)
        assert job.cluster.z_surf == pytest.approx(z_ads)

    summary = run_batch(
        jobs, output_dir=tmp_path / "h_sweep", max_workers=1, device="cpu", keep_results_in_memory=True
    )
    assert summary["n_total"] == 3
    assert summary["n_ok"] == 3
    assert summary["n_error"] == 0
    for j in jobs:
        res = summary["in_memory_results"][j.job_id]
        assert np.all(np.isfinite(res.intensity))
