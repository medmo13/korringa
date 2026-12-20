"""Tests for Phase 2 Wave 2A: ML descriptors, DLPack v1.0, and PyTorch/JAX adapters."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_DIR = _REPO_ROOT / "python"
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import korringa as kp
from korringa import descriptors as desc
from korringa import dlpack as dlp
from korringa import ml as kml


def _make_asymmetric_cluster(with_mixed_species: bool = False) -> kp.Cluster:
    positions = np.array(
        [
            [0.0, 0.0, -2.10],
            [2.45, 0.25, -0.45],
            [-1.35, 2.15, -0.85],
            [-0.80, -1.75, -2.65],
        ],
        dtype=np.float64,
    )
    symbols = ["Cu", "O", "Cu", "Si"] if with_mixed_species else ["Cu", "Cu", "Cu", "Cu"]
    return kp.Cluster(
        positions=positions,
        symbols=symbols,
        emitter_index=0,
        emitter=kp.Emitter.from_core_level("2p", atom_index=0, screening="z_plus_one"),
        l_max=3,
        V0_eV=11.5,
        z_surf=0.0,
        temperature_K=300.0,
    )


def _random_so3_rotation(rng: np.random.Generator) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    return q


def test_import_purity_no_optional_deps() -> None:
    """Importing descriptors, dlpack, and ml must never import torch, jax, or h5py."""
    code = (
        "import sys\n"
        "import korringa.descriptors\n"
        "import korringa.dlpack\n"
        "import korringa.ml\n"
        "for mod in ('torch', 'jax', 'h5py'):\n"
        "    assert mod not in sys.modules, f'{mod} leaked into sys.modules'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env={"PYTHONPATH": str(_PY_DIR)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"


@pytest.mark.parametrize("emitter_only", [True, False])
def test_local_descriptors_so3_translation_permutation_invariance(emitter_only: bool) -> None:
    cl = _make_asymmetric_cluster(with_mixed_species=True)
    # Include a vector exactly aligned with the +z pole to test polar stability.
    cl.positions = np.vstack([cl.positions, cl.positions[0] + np.array([0.0, 0.0, 2.3])])
    cl = kp.Cluster(
        positions=cl.positions,
        symbols=["Cu", "O", "Cu", "Si", "Cu"],
        emitter_index=0,
        l_max=3,
    )
    base = desc.compute_local_descriptors(
        cl, r_cut_A=8.0, n_radial=12, l_max=4, sigma_A=0.35, emitter_only=emitter_only
    )

    # All values must be finite float64 ndarrays.
    for key, val in base.items():
        assert isinstance(val, np.ndarray), f"{key} must be np.ndarray"
        assert np.all(np.isfinite(val)), f"{key} has non-finite values"
    assert base["power_spectrum"].shape == (5, 12)
    assert base["steinhardt_q"].shape == (5,)
    assert np.any(base["steinhardt_q"] > 0.0)

    # SO(3) rotation invariance (< 1e-10).
    rng = np.random.default_rng(42)
    for _ in range(4):
        rot = _random_so3_rotation(rng)
        cl_rot = cl.copy()
        cl_rot.positions = cl.positions @ rot.T
        d_rot = desc.compute_local_descriptors(
            cl_rot, r_cut_A=8.0, n_radial=12, l_max=4, sigma_A=0.35, emitter_only=emitter_only
        )
        for key in base:
            max_diff = float(np.max(np.abs(d_rot[key] - base[key])))
            assert max_diff < 1e-10, f"SO(3) invariance failed for {key}: {max_diff:.3e}"

    # Translation invariance (< 1e-12).
    shift = np.array([13.7, -8.2, 4.9], dtype=np.float64)
    cl_tr = cl.copy()
    cl_tr.positions = cl.positions + shift[None, :]
    d_tr = desc.compute_local_descriptors(
        cl_tr, r_cut_A=8.0, n_radial=12, l_max=4, sigma_A=0.35, emitter_only=emitter_only
    )
    for key in base:
        max_diff = float(np.max(np.abs(d_tr[key] - base[key])))
        assert max_diff < 1e-12, f"Translation invariance failed for {key}: {max_diff:.3e}"

    # Atom-permutation invariance (< 1e-12).
    perm = np.array([3, 1, 4, 0, 2], dtype=np.int64)
    new_emitter = int(np.where(perm == cl.emitter_index)[0][0])
    cl_perm = kp.Cluster(
        positions=cl.positions[perm],
        symbols=[cl.symbols[i] for i in perm],
        emitter_index=new_emitter,
        l_max=3,
    )
    d_perm = desc.compute_local_descriptors(
        cl_perm, r_cut_A=8.0, n_radial=12, l_max=4, sigma_A=0.35, emitter_only=emitter_only
    )
    for key in base:
        max_diff = float(np.max(np.abs(d_perm[key] - base[key])))
        assert max_diff < 1e-12, f"Permutation invariance failed for {key}: {max_diff:.3e}"


def test_diffraction_descriptors_fixed_length() -> None:
    th1 = np.linspace(0.0, 70.0, 32)
    ph1 = np.linspace(0.0, 180.0, 32)
    i1 = 10.0 + 3.0 * np.cos(np.radians(4.0 * th1)) + 1.2 * np.sin(np.radians(2.0 * ph1))
    d1 = desc.compute_diffraction_descriptors(i1, th1, ph1, n_fourier=12)

    th2 = np.linspace(0.0, 70.0, 80)
    i2 = 25.0 * (10.0 + 3.0 * np.cos(np.radians(4.0 * th2)))
    d2 = desc.compute_diffraction_descriptors(i2, th2, n_fourier=12)

    assert d1["feature_vector"].shape == d2["feature_vector"].shape == (37,)
    assert np.all(np.isfinite(d1["feature_vector"]))
    assert np.all(np.isfinite(d2["feature_vector"]))
    assert d1["contrast"][0] > 0.0  # Michelson contrast

    # 2D energy-angle map with explicit energies_eV and chi.
    energies = np.linspace(200.0, 320.0, 10)
    th_2d = np.linspace(10.0, 60.0, 16)
    e_grid, t_grid = np.meshgrid(energies, th_2d, indexing="ij")
    i_map = 5.0 + 1.5 * np.sin(0.08 * e_grid) * np.cos(np.radians(3.0 * t_grid))
    chi_map = (i_map - np.mean(i_map)) / np.mean(i_map)
    d_map = desc.compute_diffraction_descriptors(
        i_map, th_2d, chi=chi_map, energies_eV=energies, n_fourier=12
    )
    assert d_map["feature_vector"].shape == (37,)
    assert np.all(d_map["energy_grad_norms"] > 0.0)


def test_export_ml_dataset_npz_and_h5(tmp_path: Path) -> None:
    cl = _make_asymmetric_cluster()
    d_loc = desc.compute_local_descriptors(cl, emitter_only=True)
    samples = [
        {
            "X_struct": d_loc["feature_vector"],
            "y_spectrum": np.linspace(1.0, 2.0, 16) + 0.1 * i,
            "metadata": {"sample_id": i, "system": "Cu"},
        }
        for i in range(3)
    ]

    npz_path = desc.export_ml_dataset(samples, tmp_path / "dataset.npz", format="auto", compression=True)
    assert npz_path.is_file()
    with np.load(npz_path, allow_pickle=False) as loaded:
        assert loaded["X_struct"].shape == (3, d_loc["feature_vector"].size)
        assert loaded["y_spectrum"].shape == (3, 16)
        meta = json.loads(str(loaded["metadata_json"]))
        assert meta["n_samples"] == 3
        assert meta["samples"][2]["sample_id"] == 2

    h5py = pytest.importorskip("h5py")
    h5_path = desc.export_ml_dataset(samples, tmp_path / "dataset.h5", format="auto", compression=True)
    assert h5_path.is_file()
    with h5py.File(h5_path, "r") as h5f:
        assert h5f["X_struct"].shape == (3, d_loc["feature_vector"].size)
        assert h5f["y_spectrum"].shape == (3, 16)
        np.testing.assert_allclose(h5f["y_spectrum"][:], np.stack([s["y_spectrum"] for s in samples]))
        raw_meta = h5f["metadata_json"][()]
        meta_h5 = json.loads(raw_meta.decode("utf-8") if isinstance(raw_meta, bytes) else str(raw_meta))
        assert meta_h5["n_samples"] == 3


def test_dlpack_zero_copy_and_array_namespace() -> None:
    arr = np.arange(12, dtype=np.float64).reshape(3, 4)
    cap = dlp.to_dlpack(arr)
    assert cap is not None
    arr_rt = dlp.from_dlpack(arr, copy=False)
    assert np.shares_memory(arr, arr_rt)
    np.testing.assert_array_equal(arr, arr_rt)
    assert dlp.dlpack_device(arr) == (dlp.DL_DEVICE_CPU, 0)
    assert dlp.cuda_array_interface(arr) is None
    assert dlp.get_array_namespace(arr) is np

    torch = pytest.importorskip("torch")
    t_cpu = torch.from_dlpack(arr)
    assert t_cpu.data_ptr() == arr.ctypes.data
    arr_from_t = dlp.from_dlpack(t_cpu, copy=False)
    assert arr_from_t.ctypes.data == t_cpu.data_ptr()
    assert dlp.get_array_namespace(t_cpu) is torch
    with pytest.raises(TypeError, match="Incompatible array namespaces"):
        dlp.get_array_namespace(arr, t_cpu)

    if torch.cuda.is_available():
        t_cuda = t_cpu.cuda()
        assert dlp.dlpack_device(t_cuda)[0] == dlp.DL_DEVICE_CUDA
        assert dlp.has_cuda_array_interface(t_cuda)
        cai = dlp.cuda_array_interface(t_cuda)
        assert isinstance(cai, dict) and cai["shape"] == (3, 4)
        with pytest.raises(ValueError, match="CUDA"):
            dlp.from_dlpack(t_cuda, device="cpu", copy=False)


def test_ml_jax_missing_dependency_guard() -> None:
    if kml.has_jax():
        pytest.skip("jax is installed in this environment")
    from korringa.ml import jax as kjax

    cl = _make_asymmetric_cluster()
    with pytest.raises(ImportError, match="Install jax to use korringa.ml.jax"):
        kjax.predict_ped_jax(
            cl.positions,
            cl,
            [300.0],
            np.linspace(10.0, 50.0, 4),
            np.linspace(0.0, 90.0, 4),
        )


@pytest.mark.skipif(not kp.is_compiled(), reason="_korringa C++ extension must be compiled")
def test_ml_torch_autograd_finite_diff_cpu_and_cuda() -> None:
    torch = pytest.importorskip("torch")
    assert kml.has_torch() is True
    from korringa.ml.torch import predict_ped_torch

    cl = _make_asymmetric_cluster()
    energies = np.array([300.0], dtype=np.float64)
    theta = np.linspace(8.0, 63.0, 8, dtype=np.float64)
    phi = np.linspace(5.0, 140.0, 8, dtype=np.float64)
    solv = kp.SolverConfig(method="dense_lu", tol=1e-9, device="cpu")
    prop = kp.PropagatorConfig(mode="pair_rtr")
    post = kp.PostConfig(device="cpu")
    weights = torch.linspace(0.5, 2.0, theta.size, dtype=torch.float64)

    pos_t = torch.tensor(cl.positions, dtype=torch.float64, requires_grad=True)
    intensity = predict_ped_torch(
        pos_t,
        cl,
        energies,
        theta,
        phi,
        solver_config=solv,
        propagator_config=prop,
        post_config=post,
    )
    assert intensity.shape == (theta.size,)
    assert intensity.dtype == torch.float64
    loss = torch.sum(weights * intensity)
    loss.backward()
    assert pos_t.grad is not None
    grad_analytic = pos_t.grad.detach().numpy()
    assert np.all(np.isfinite(grad_analytic))
    assert float(np.linalg.norm(grad_analytic)) > 0.0

    # Central finite differences at fixed cluster_template potential.
    h = 1e-5
    grad_fd = np.zeros_like(cl.positions)
    for a in range(cl.n_atoms):
        for axis in range(3):
            p_plus = cl.positions.copy()
            p_minus = cl.positions.copy()
            p_plus[a, axis] += h
            p_minus[a, axis] -= h
            with torch.no_grad():
                ip = predict_ped_torch(
                    torch.tensor(p_plus, dtype=torch.float64),
                    cl,
                    energies,
                    theta,
                    phi,
                    solver_config=solv,
                    propagator_config=prop,
                    post_config=post,
                )
                im = predict_ped_torch(
                    torch.tensor(p_minus, dtype=torch.float64),
                    cl,
                    energies,
                    theta,
                    phi,
                    solver_config=solv,
                    propagator_config=prop,
                    post_config=post,
                )
            lp = float(torch.sum(weights * ip).item())
            lm = float(torch.sum(weights * im).item())
            grad_fd[a, axis] = (lp - lm) / (2.0 * h)

    rel_err = float(
        np.linalg.norm(grad_analytic - grad_fd)
        / max(np.linalg.norm(grad_fd), np.linalg.norm(grad_analytic), 1e-12)
    )
    assert rel_err < 1e-4, f"PyTorch autograd vs FD rel_err={rel_err:.3e}"

    # Verify multi-energy nonlinear loss pullback.
    energies_m = np.array([280.0, 320.0], dtype=np.float64)
    pos_m = torch.tensor(cl.positions, dtype=torch.float64, requires_grad=True)
    i_m = predict_ped_torch(
        pos_m,
        cl,
        energies_m,
        theta,
        phi,
        solver_config=solv,
        propagator_config=prop,
        post_config=post,
    )
    assert i_m.shape == (2, theta.size)
    target_m = i_m.detach() * 1.05
    loss_m = torch.mean((i_m - target_m) ** 2)
    loss_m.backward()
    assert pos_m.grad is not None and torch.all(torch.isfinite(pos_m.grad))
    assert float(torch.linalg.norm(pos_m.grad).item()) > 0.0

    # Verify CUDA tensor round-trip (device & dtype preservation + matching grad).
    if torch.cuda.is_available():
        pos_gpu = torch.tensor(cl.positions, dtype=torch.float64, device="cuda", requires_grad=True)
        i_gpu = predict_ped_torch(
            pos_gpu,
            cl,
            energies,
            theta,
            phi,
            solver_config=solv,
            propagator_config=prop,
            post_config=post,
        )
        assert i_gpu.is_cuda and i_gpu.dtype == torch.float64
        loss_gpu = torch.sum(weights.cuda() * i_gpu)
        loss_gpu.backward()
        assert pos_gpu.grad is not None and pos_gpu.grad.is_cuda
        np.testing.assert_allclose(pos_gpu.grad.cpu().numpy(), grad_analytic, rtol=1e-12, atol=1e-14)
