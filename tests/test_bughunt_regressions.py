"""Taris-grade physical invariance, determinism, leak, and boundary bug-hunt suite (Phase 1 Wave 1B).

Covers:
  1. Rigid 3D SO(3) rotation invariance (Euler + QR orthogonal frames, native & external phases).
  2. Rigid 3D translation invariance (cluster + emitter + z_surf with finite IMFP and V0).
  3. Atom-permutation invariance (5 random seeds shuffling scatterers and tracking emitter index).
  4. OpenMP thread-count determinism (OMP_NUM_THREADS = 1, 2, 4, 6).
  5. Repeated-call RSS memory stability (25 consecutive simulate() calls, growth < 32 MiB).
  6. Extreme physical energy & boundary regimes (20, 150, 1000, 2000 eV; N=1 analytic check;
     homonuclear dimer; l_max=0/1; T=0/150/300 K Debye-Waller attenuation).
  7. Adversarial Python API boundary fuzzing (NaN/Inf, coincident atoms, negative energy,
     empty grids, negative IMFP, has_radial=False, bare 'kkr', invalid t_convention,
     polar_theta out-of-range / grazing 90 deg, NaN pol_vec, negative l_max).
  8. Bug-hunt regression locks (CODATA 2018, EdgeDP_DAG modes, FGMRES_Sweep max_col_iters,
     total_ms >= preconditioner_ms, Auto @ 35 eV, DenseLU_FP16 CPU honesty, COCG warm-start,
     pole-free pendry_rp at I=0, SO l=0 fallback, import korringa numpy-only purity).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_DIR = _REPO_ROOT / "python"
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import korringa as kp
from korringa import io_legacy, metrics


pytestmark = pytest.mark.skipif(not kp.is_compiled(), reason="Requires compiled _korringa extension")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _euler_so3(alpha_deg: float, beta_deg: float, gamma_deg: float) -> np.ndarray:
    ca, sa = math.cos(math.radians(alpha_deg)), math.sin(math.radians(alpha_deg))
    cb, sb = math.cos(math.radians(beta_deg)), math.sin(math.radians(beta_deg))
    cg, sg = math.cos(math.radians(gamma_deg)), math.sin(math.radians(gamma_deg))
    rz1 = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]])
    rz2 = np.array([[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]])
    return rz1 @ ry @ rz2


def _random_so3(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    return q


def _vec_to_theta_phi(v: np.ndarray) -> tuple[float, float]:
    vn = v / np.linalg.norm(v)
    theta = math.degrees(math.acos(float(np.clip(vn[2], -1.0, 1.0))))
    phi = math.degrees(math.atan2(float(vn[1]), float(vn[0]))) % 360.0
    return theta, phi


def _max_rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.maximum(np.abs(b), 1e-30)
    return float(np.max(np.abs(a - b) / denom))


def _rss_mib() -> float:
    statm = Path("/proc/self/statm")
    if statm.is_file():
        pages = int(statm.read_text(encoding="utf-8").split()[1])
        return (pages * os.sysconf("SC_PAGE_SIZE")) / (1024.0 * 1024.0)
    # Fallback on non-Linux hosts
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _asym_cu4_positions() -> np.ndarray:
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [1.8, 0.5, 1.4],
            [-1.2, 1.7, 0.9],
            [0.3, -1.6, 2.0],
        ],
        dtype=np.float64,
    )


def _make_mock_so_bundle_npz(
    tmp_dir: Path, filename: str = "so_bundle.npz"
) -> tuple[Path, np.ndarray, np.ndarray]:
    energies = np.array([150.0, 200.0], dtype=np.float64)
    k_tilde = np.array([6.54 + 0.09j, 7.43 + 0.08j], dtype=np.complex128)
    base = np.array([0.52 + 0.01j, -0.31 + 0.02j, 0.14 + 0.005j, 0.04], dtype=np.complex128)
    delta = np.stack([np.stack([base, base * 0.85]) for _ in range(2)], axis=0)
    delta_minus = delta.copy()
    delta_minus[:, :, 0] = 0.0j
    delta_minus[:, :, 1:] *= 0.9
    t_edac = np.exp(1.0j * delta) * np.sin(delta)
    tm_edac = np.exp(1.0j * delta_minus) * np.sin(delta_minus)
    payload: dict[str, np.ndarray] = {
        "schema_version": np.asarray("taris.korringa_bundle/v1"),
        "taris_version": np.asarray("0.1.7"),
        "spectroscopy": np.asarray("PED"),
        "relativity": np.asarray("so"),
        "xc": np.asarray("hl"),
        "level": np.asarray("2p"),
        "energies_ext_ev": energies,
        "k_tilde_angstrom": k_tilde,
        "imfp_angstrom": 0.5 / np.imag(k_tilde),
        "v0_snell_ev": np.array([11.4, 12.8], dtype=np.float64),
        "v_mt0_ev": np.asarray(-11.75, dtype=np.float64),
        "ef_tr_ev": np.asarray(8.5, dtype=np.float64),
        "atom_to_proto": np.array([0, 1], dtype=np.int32),
        "lmax_used": np.full((2, 2), 3, dtype=np.int32),
        "delta": delta,
        "delta_minus": delta_minus,
        "t": t_edac,
        "t_minus": tm_edac,
        "t_convention": np.asarray("edac"),
        "t_units": np.asarray("dimensionless"),
        "wave_convention": np.asarray("exp(+i*k*r)"),
        "has_radial": np.asarray(True, dtype=np.bool_),
        "e1": np.tile(np.array([[0.02 + 0.01j, -0.08 + 0.03j]], dtype=np.complex128), (2, 1)),
        "e1_so": np.tile(np.array([[0.0j, -0.07 + 0.02j]], dtype=np.complex128), (2, 1)),
        "e2": np.zeros((2, 3), dtype=np.complex128),
        "e2_so": np.zeros((2, 3), dtype=np.complex128),
        "e1_units": np.asarray("Bohr^{5/2}"),
        "e2_units": np.asarray("Bohr^{7/2}"),
        "e1_includes_phase_factor": np.asarray(True, dtype=np.bool_),
        "radial_n0": np.asarray(2, dtype=np.int32),
        "radial_l0": np.asarray(1, dtype=np.int32),
        "radial_proto_idx": np.asarray(0, dtype=np.int32),
        "radial_s02": np.asarray(0.88, dtype=np.float64),
        "positions_angstrom": np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.556]], dtype=np.float64),
        "symbols": np.asarray(["Cu", "Cu"], dtype=str),
        "atomic_numbers": np.array([29, 29], dtype=np.int32),
        "absorber_index": np.asarray(0, dtype=np.int32),
        "z_surf_angstrom": np.asarray(2.95, dtype=np.float64),
        "temperature_K": np.asarray(275.0, dtype=np.float64),
        "debye_temp_K": np.asarray(343.0, dtype=np.float64),
        "metadata_json": np.asarray(json.dumps({"source": "bughunt_so"})),
    }
    out_p = tmp_dir / filename
    np.savez_compressed(str(out_p), **payload)
    return out_p, delta, delta_minus


# ---------------------------------------------------------------------------
# 1. Rigid 3D SO(3) rotation invariance
# ---------------------------------------------------------------------------


class TestRotationInvariance:
    @pytest.mark.parametrize(
        "euler_angles",
        [(37.0, 25.0, 113.0), (-142.0, 32.0, 61.0), (215.0, 19.0, -47.0)],
    )
    def test_so3_euler_rotation_invariance_native(self, euler_angles: tuple[float, float, float]) -> None:
        pos0 = _asym_cu4_positions()
        syms = ["Cu"] * 4
        th0 = np.array([15.0, 22.0, 28.0, 32.0, 35.0, 18.0, 25.0, 30.0])
        ph0 = np.array([0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0])
        k0 = np.column_stack(
            [
                np.sin(np.radians(th0)) * np.cos(np.radians(ph0)),
                np.sin(np.radians(th0)) * np.sin(np.radians(ph0)),
                np.cos(np.radians(th0)),
            ]
        )
        eps0 = np.array([0.8, 0.4, -math.sqrt(0.2)], dtype=np.complex128)
        eps0 /= np.linalg.norm(eps0)

        pot = kp.PotentialConfig(l_max=4, v0_model="constant", imfp_model="fixed", imfp_override_A=1e30)
        solv = kp.SolverConfig(device="cpu", method="dense_lu", precision="fp64", thermal_tmatrix=False)
        post0 = kp.PostConfig(
            pol_mode="fixed_linear", use_pol_vec=True, pol_vec=tuple(eps0), barrier_model="sharp_snell"
        )
        cl0 = kp.Cluster(
            pos0, syms, emitter_index=0, l_max=4, z_surf=100.0, V0_eV=0.0, temperature_K=0.0, core_level="2p"
        )
        r0 = kp.simulate(cl0, [150.0], th0, ph0, potential_config=pot, solver_config=solv, post_config=post0)

        rot = _euler_so3(*euler_angles)
        assert abs(float(np.linalg.det(rot)) - 1.0) < 1e-12
        k_r = k0 @ rot.T
        assert np.all(k_r[:, 2] > 0.15)
        th_r, ph_r = zip(*(_vec_to_theta_phi(v) for v in k_r))

        post_r = kp.PostConfig(
            pol_mode="fixed_linear", use_pol_vec=True, pol_vec=tuple(rot @ eps0), barrier_model="sharp_snell"
        )
        cl_r = kp.Cluster(
            pos0 @ rot.T,
            syms,
            emitter_index=0,
            l_max=4,
            z_surf=100.0,
            V0_eV=0.0,
            temperature_K=0.0,
            core_level="2p",
        )
        rr = kp.simulate(
            cl_r, [150.0], th_r, ph_r, potential_config=pot, solver_config=solv, post_config=post_r
        )

        rel = _max_rel_diff(rr.intensity, r0.intensity)
        rp = metrics.pendry_rp(
            np.arange(th0.size, dtype=np.float64), rr.intensity, r0.intensity, axis="angle", grid="native"
        )
        assert np.all(np.isfinite(rr.intensity))
        assert rel < 1e-6, f"SO(3) Euler {euler_angles} max_rel_diff={rel:.3e}"
        assert rp < 1e-9, f"SO(3) Euler {euler_angles} pendry_rp={rp:.3e}"

    @pytest.mark.parametrize("seed", [101, 202, 303])
    def test_so3_qr_rotation_invariance_external_phases(self, seed: int) -> None:
        pos0 = _asym_cu4_positions()
        syms = ["Cu"] * 4
        dl = np.zeros((1, 1, 5), dtype=np.complex128)
        dl[0, 0, :] = [0.45 + 0.01j, -0.25 + 0.008j, 0.14 + 0.004j, -0.06 + 0.002j, 0.02]
        ext = {
            "energies_ext_eV": [150.0],
            "delta_l": dl,
            "k_tilde": [math.sqrt(150.0 / metrics.HBAR2_2ME) + 0.0j],
            "v0_per_energy_eV": [0.0],
            "v_mt0_eV": 0.0,
            "imfp_A": [1e30],
            "has_radial": True,
            "radial_dipole_minus": [0.15 + 0.05j],
            "radial_dipole_plus": [0.75 - 0.12j],
        }
        q = _random_so3(seed)
        assert abs(float(np.linalg.det(q)) - 1.0) < 1e-12
        rng = np.random.default_rng(seed + 1)
        k_list: list[np.ndarray] = []
        while len(k_list) < 6:
            v = rng.standard_normal(3)
            v /= np.linalg.norm(v)
            if v[2] > 0.25 and (q @ v)[2] > 0.25:
                k_list.append(v)
        kb = np.asarray(k_list)
        kr = kb @ q.T
        thb, phb = zip(*(_vec_to_theta_phi(v) for v in kb))
        thr, phr = zip(*(_vec_to_theta_phi(v) for v in kr))

        eps0 = np.array([0.8, 0.4, -math.sqrt(0.2)], dtype=np.complex128)
        eps0 /= np.linalg.norm(eps0)
        pot = kp.PotentialConfig(l_max=4, v0_model="constant", imfp_model="fixed", imfp_override_A=1e30)
        solv = kp.SolverConfig(device="cpu", method="dense_lu", precision="fp64", thermal_tmatrix=False)
        post0 = kp.PostConfig(
            pol_mode="fixed_linear", use_pol_vec=True, pol_vec=tuple(eps0), barrier_model="sharp_snell"
        )
        postq = kp.PostConfig(
            pol_mode="fixed_linear", use_pol_vec=True, pol_vec=tuple(q @ eps0), barrier_model="sharp_snell"
        )

        cl0 = kp.Cluster(
            pos0, syms, emitter_index=0, l_max=4, z_surf=100.0, V0_eV=0.0, temperature_K=0.0, core_level="2p"
        )
        clq = kp.Cluster(
            pos0 @ q.T,
            syms,
            emitter_index=0,
            l_max=4,
            z_surf=100.0,
            V0_eV=0.0,
            temperature_K=0.0,
            core_level="2p",
        )
        rb = kp.simulate(
            cl0,
            [150.0],
            thb,
            phb,
            potential_config=pot,
            solver_config=solv,
            post_config=post0,
            external_phases=ext,
        )
        rq = kp.simulate(
            clq,
            [150.0],
            thr,
            phr,
            potential_config=pot,
            solver_config=solv,
            post_config=postq,
            external_phases=ext,
        )

        rel = _max_rel_diff(rq.intensity, rb.intensity)
        rp = metrics.pendry_rp(
            np.arange(len(thb), dtype=np.float64), rq.intensity, rb.intensity, axis="angle", grid="native"
        )
        assert rel < 1e-6, f"SO(3) QR seed={seed} max_rel_diff={rel:.3e}"
        assert rp < 1e-9, f"SO(3) QR seed={seed} pendry_rp={rp:.3e}"


# ---------------------------------------------------------------------------
# 2. Rigid 3D translation invariance
# ---------------------------------------------------------------------------


class TestTranslationInvariance:
    def test_rigid_translation_with_finite_imfp_and_v0(self) -> None:
        pos0 = _asym_cu4_positions()
        shift = np.array([12.3, -7.8, 4.5], dtype=np.float64)
        th = np.array([0.0, 18.0, 35.0, 52.0, 68.0])
        ph = np.array([0.0, 42.0, 117.0, 210.0, 305.0])
        pot = kp.PotentialConfig(l_max=4)
        solv = kp.SolverConfig(device="cpu", method="dense_lu", precision="fp64")

        cl0 = kp.Cluster(
            pos0,
            ["Cu"] * 4,
            emitter_index=0,
            l_max=4,
            z_surf=3.0,
            V0_eV=10.5,
            temperature_K=300.0,
            core_level="2p",
        )
        cl1 = kp.Cluster(
            pos0 + shift,
            ["Cu"] * 4,
            emitter_index=0,
            l_max=4,
            z_surf=3.0 + shift[2],
            V0_eV=10.5,
            temperature_K=300.0,
            core_level="2p",
        )

        r0 = kp.simulate(cl0, [150.0], th, ph, potential_config=pot, solver_config=solv)
        r1 = kp.simulate(cl1, [150.0], th, ph, potential_config=pot, solver_config=solv)

        rel_i = _max_rel_diff(r1.intensity, r0.intensity)
        rel_i0 = _max_rel_diff(r1.intensity_direct, r0.intensity_direct)
        assert rel_i < 1e-10, f"Translation intensity max_rel_diff={rel_i:.3e}"
        assert rel_i0 < 1e-10, f"Translation direct max_rel_diff={rel_i0:.3e}"


# ---------------------------------------------------------------------------
# 3. Atom-permutation invariance
# ---------------------------------------------------------------------------


class TestPermutationInvariance:
    def test_scatterer_and_emitter_permutation_5_seeds_homonuclear(self) -> None:
        pos0 = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.8, 0.5, 1.4],
                [-1.2, 1.7, 0.9],
                [0.3, -1.6, 2.0],
                [2.1, -1.1, 0.2],
            ],
            dtype=np.float64,
        )
        syms0 = ["Cu"] * 5
        th = np.array([5.0, 20.0, 40.0, 60.0])
        ph = np.array([0.0, 72.0, 144.0, 288.0])
        pot = kp.PotentialConfig(l_max=4)
        solv = kp.SolverConfig(device="cpu", method="dense_lu", precision="fp64")

        cl_ref = kp.Cluster(
            pos0,
            syms0,
            emitter_index=0,
            l_max=4,
            z_surf=3.0,
            V0_eV=10.5,
            temperature_K=300.0,
            core_level="2p",
        )
        r_ref = kp.simulate(cl_ref, [150.0], th, ph, potential_config=pot, solver_config=solv)

        for seed in (11, 22, 33, 44, 55):
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(syms0))
            new_em = int(np.where(perm == 0)[0][0])
            cl_p = kp.Cluster(
                pos0[perm],
                [syms0[i] for i in perm],
                emitter_index=new_em,
                l_max=4,
                z_surf=3.0,
                V0_eV=10.5,
                temperature_K=300.0,
                core_level="2p",
            )
            r_p = kp.simulate(cl_p, [150.0], th, ph, potential_config=pot, solver_config=solv)
            rel = _max_rel_diff(r_p.intensity, r_ref.intensity)
            assert rel < 1e-10, f"Homonuclear permutation seed={seed} max_rel_diff={rel:.3e}"

    def test_heterogeneous_permutation_with_fixed_species_order_5_seeds(self) -> None:
        pos0 = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.8, 0.5, 1.4],
                [-1.2, 1.7, 0.9],
                [0.3, -1.6, 2.0],
                [2.1, -1.1, 0.2],
            ],
            dtype=np.float64,
        )
        syms0 = ["Cu", "O", "Cu", "Ag", "Cu"]
        th = np.array([5.0, 20.0, 40.0, 60.0])
        ph = np.array([0.0, 72.0, 144.0, 288.0])
        pot = kp.PotentialConfig(l_max=4)
        solv = kp.SolverConfig(device="cpu", method="dense_lu", precision="fp64")

        cl_ref = kp.Cluster(
            pos0,
            syms0,
            emitter_index=0,
            l_max=4,
            z_surf=3.0,
            V0_eV=10.5,
            temperature_K=300.0,
            core_level="2p",
        )
        r_ref = kp.simulate(cl_ref, [150.0], th, ph, potential_config=pot, solver_config=solv)

        for seed in (11, 22, 33, 44, 55):
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(syms0))
            new_em = int(np.where(perm == 0)[0][0])
            cl_p = kp.Cluster(
                pos0[perm],
                [syms0[i] for i in perm],
                emitter_index=new_em,
                l_max=4,
                z_surf=3.0,
                V0_eV=10.5,
                temperature_K=300.0,
                core_level="2p",
                species=cl_ref.species,
            )
            r_p = kp.simulate(cl_p, [150.0], th, ph, potential_config=pot, solver_config=solv)
            rel = _max_rel_diff(r_p.intensity, r_ref.intensity)
            assert rel < 1e-10, (
                f"Heterogeneous (fixed species) permutation seed={seed} max_rel_diff={rel:.3e}"
            )

    def test_heterogeneous_permutation_reordered_species_invariant(self) -> None:
        pos0 = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.8, 0.5, 1.4],
                [-1.2, 1.7, 0.9],
                [0.3, -1.6, 2.0],
                [2.1, -1.1, 0.2],
            ],
            dtype=np.float64,
        )
        syms0 = ["Cu", "O", "Cu", "Ag", "Cu"]
        th = np.array([5.0, 20.0, 40.0, 60.0])
        ph = np.array([0.0, 72.0, 144.0, 288.0])
        pot = kp.PotentialConfig(l_max=4)
        solv = kp.SolverConfig(device="cpu", method="dense_lu", precision="fp64")

        cl_ref = kp.Cluster(
            pos0,
            syms0,
            emitter_index=0,
            l_max=4,
            z_surf=3.0,
            V0_eV=10.5,
            temperature_K=300.0,
            core_level="2p",
        )
        r_ref = kp.simulate(cl_ref, [150.0], th, ph, potential_config=pot, solver_config=solv)

        for seed in (11, 22, 33, 44, 55):
            perm = np.random.default_rng(seed).permutation(len(syms0))
            new_em = int(np.where(perm == 0)[0][0])
            cl_p = kp.Cluster(
                pos0[perm],
                [syms0[i] for i in perm],
                emitter_index=new_em,
                l_max=4,
                z_surf=3.0,
                V0_eV=10.5,
                temperature_K=300.0,
                core_level="2p",
            )
            r_p = kp.simulate(cl_p, [150.0], th, ph, potential_config=pot, solver_config=solv)
            rel = _max_rel_diff(r_p.intensity, r_ref.intensity)
            assert rel < 1e-10, f"Heterogeneous permutation seed={seed} max_rel_diff={rel:.3e}"


# ---------------------------------------------------------------------------
# 4. OpenMP thread-count determinism
# ---------------------------------------------------------------------------


class TestOpenMPDeterminism:
    def test_thread_count_determinism_1_2_4_6(self) -> None:
        script = "\n".join(
            [
                "import json, sys, numpy as np",
                f"sys.path.insert(0, {str(_PY_DIR)!r})",
                "import korringa as kp",
                "cl = kp.cu_111(radius=4.0, l_max=4, emitter_depth_layers=1)",
                "th = np.array([0.0, 15.0, 30.0, 45.0, 60.0])",
                "ph = np.array([0.0, 30.0, 60.0, 90.0, 120.0])",
                "r_lu = kp.simulate(cl, [150.0], th, ph, solver_config=kp.SolverConfig(device='cpu', method='dense_lu', precision='fp64'))",
                "r_p3 = kp.simulate(cl, [150.0], th, ph, solver_config=kp.SolverConfig(device='cpu', method='fgmres_p3_ord2', tol=1e-10))",
                "print(json.dumps({'lu': r_lu.intensity.tolist(), 'p3': r_p3.intensity.tolist()}))",
            ]
        )
        outputs: dict[int, dict[str, np.ndarray]] = {}
        for nt in (1, 2, 4, 6):
            env = {
                **os.environ,
                "OMP_NUM_THREADS": str(nt),
                "OPENBLAS_NUM_THREADS": "1",
                "PYTHONPATH": str(_PY_DIR),
            }
            proc = subprocess.run(
                [sys.executable, "-c", script],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            assert proc.returncode == 0, f"OMP_NUM_THREADS={nt} failed: {proc.stderr or proc.stdout}"
            data = json.loads(proc.stdout.strip().splitlines()[-1])
            outputs[nt] = {k: np.asarray(v, dtype=np.float64) for k, v in data.items()}
            assert np.all(np.isfinite(outputs[nt]["lu"]))
            assert np.all(np.isfinite(outputs[nt]["p3"]))

        ref_lu = outputs[1]["lu"]
        ref_p3 = outputs[1]["p3"]
        for nt in (2, 4, 6):
            rel_lu = _max_rel_diff(outputs[nt]["lu"], ref_lu)
            rel_p3 = _max_rel_diff(outputs[nt]["p3"], ref_p3)
            assert rel_lu < 1e-9, f"DenseLU OMP_NUM_THREADS={nt} max_rel_diff={rel_lu:.3e}"
            assert rel_p3 < 1e-9, f"FGMRES_P3 OMP_NUM_THREADS={nt} max_rel_diff={rel_p3:.3e}"


# ---------------------------------------------------------------------------
# 5. Repeated-call RSS memory stability
# ---------------------------------------------------------------------------


class TestMemoryStability:
    def test_25_consecutive_simulate_calls_no_rss_leak(self) -> None:
        cl = kp.cu_111(radius=4.0, l_max=4, emitter_depth_layers=1)
        th = np.linspace(0.0, 60.0, 9)
        ph = np.zeros_like(th)
        solv = kp.SolverConfig(device="cpu", method="fgmres_p3_ord2", tol=1e-7)

        # Warm up allocator caches
        for _ in range(3):
            kp.simulate(cl, [150.0], th, ph, solver_config=solv)

        rss_before = _rss_mib()
        for _ in range(25):
            res = kp.simulate(cl, [150.0], th, ph, solver_config=solv)
            assert np.all(np.isfinite(res.intensity))
        rss_after = _rss_mib()
        growth = rss_after - rss_before
        assert growth < 32.0, f"RSS grew by {growth:.2f} MiB over 25 simulate() calls (limit 32 MiB)"


# ---------------------------------------------------------------------------
# 6. Extreme physical energy & boundary regimes
# ---------------------------------------------------------------------------


class TestExtremePhysicalRegimes:
    @pytest.mark.parametrize("ke_eV,l_max", [(20.0, 4), (150.0, 4), (1000.0, 8), (2000.0, 10)])
    def test_energy_regimes_20_to_2000_eV(self, ke_eV: float, l_max: int) -> None:
        cl = kp.Cluster(
            _asym_cu4_positions(),
            ["Cu"] * 4,
            emitter_index=0,
            l_max=l_max,
            z_surf=3.0,
            V0_eV=10.5,
            temperature_K=300.0,
            core_level="2p",
        )
        res = kp.simulate(
            cl,
            [ke_eV],
            [0.0, 20.0, 40.0],
            [0.0, 0.0, 0.0],
            potential_config=kp.PotentialConfig(l_max=l_max),
            solver_config=kp.SolverConfig(device="cpu", method="dense_lu"),
        )
        assert np.all(np.isfinite(res.intensity))
        assert np.all(res.intensity > 0.0)

    def test_single_atom_emitter_only_analytic_check(self) -> None:
        pot = kp.PotentialConfig(l_max=3, v0_model="constant", imfp_model="fixed", imfp_override_A=1e30)
        solv = kp.SolverConfig(device="cpu", method="dense_lu", precision="fp64")
        th = np.array([0.0, 20.0, 45.0, 60.0])
        ph = np.zeros_like(th)

        cl_1s = kp.Cluster(
            [[0.0, 0.0, 0.0]],
            ["Cu"],
            emitter_index=0,
            l_max=3,
            z_surf=0.0,
            V0_eV=0.0,
            temperature_K=0.0,
            core_level="1s",
        )
        r_1s = kp.simulate(
            cl_1s,
            [150.0],
            th,
            ph,
            potential_config=pot,
            solver_config=solv,
            post_config=kp.PostConfig(pol_mode="fixed_linear", use_pol_vec=True, pol_vec=(0.0, 0.0, 1.0)),
        )
        np.testing.assert_allclose(
            r_1s.intensity / r_1s.intensity[0], np.cos(np.radians(th)) ** 2, atol=1e-12
        )
        np.testing.assert_allclose(r_1s.chi, 0.0, atol=1e-12)

        cl_2p = kp.Cluster(
            [[0.0, 0.0, 0.0]],
            ["Cu"],
            emitter_index=0,
            l_max=3,
            z_surf=0.0,
            V0_eV=0.0,
            temperature_K=0.0,
            core_level="2p",
        )
        r_2p = kp.simulate(cl_2p, [150.0], th, ph, potential_config=pot, solver_config=solv)
        np.testing.assert_allclose(r_2p.intensity, r_2p.intensity_direct, rtol=1e-12, atol=1e-20)
        np.testing.assert_allclose(r_2p.chi, 0.0, atol=1e-12)

    def test_homonuclear_dimer_and_lmax_0_1(self) -> None:
        pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.556]], dtype=np.float64)
        solv = kp.SolverConfig(device="cpu", method="dense_lu", precision="fp64")

        # Homonuclear dimer forward scattering modulation
        cl_d = kp.Cluster(
            pos,
            ["Cu", "Cu"],
            emitter_index=0,
            l_max=6,
            z_surf=3.0,
            V0_eV=10.5,
            temperature_K=300.0,
            core_level="2p",
        )
        r_d = kp.simulate(
            cl_d,
            [150.0],
            [0.0, 20.0, 40.0],
            [0.0, 0.0, 0.0],
            potential_config=kp.PotentialConfig(l_max=6),
            solver_config=solv,
        )
        assert np.all(np.isfinite(r_d.intensity))
        assert float(np.max(np.abs(r_d.chi))) > 1e-2

        # l_max = 0: 1s -> p is truncated (exact 0); 2p -> s remains nonzero
        cl_l0_1s = kp.Cluster(pos, ["Cu", "Cu"], emitter_index=0, l_max=0, core_level="1s")
        r_l0_1s = kp.simulate(
            cl_l0_1s,
            [150.0],
            [0.0, 30.0],
            [0.0, 0.0],
            potential_config=kp.PotentialConfig(l_max=0),
            solver_config=solv,
        )
        np.testing.assert_array_equal(r_l0_1s.intensity, 0.0)

        cl_l0_2p = kp.Cluster(pos, ["Cu", "Cu"], emitter_index=0, l_max=0, core_level="2p")
        r_l0_2p = kp.simulate(
            cl_l0_2p,
            [150.0],
            [0.0, 30.0],
            [0.0, 0.0],
            potential_config=kp.PotentialConfig(l_max=0),
            solver_config=solv,
        )
        assert np.all(np.isfinite(r_l0_2p.intensity))
        assert np.all(r_l0_2p.intensity > 0.0)

        # l_max = 1: 1s -> p is allowed and strictly positive
        cl_l1_1s = kp.Cluster(pos, ["Cu", "Cu"], emitter_index=0, l_max=1, core_level="1s")
        r_l1_1s = kp.simulate(
            cl_l1_1s,
            [150.0],
            [0.0, 30.0],
            [0.0, 0.0],
            potential_config=kp.PotentialConfig(l_max=1),
            solver_config=solv,
        )
        assert np.all(np.isfinite(r_l1_1s.intensity))
        assert np.all(r_l1_1s.intensity > 0.0)

    def test_debye_waller_monotonic_attenuation_0_150_300K(self) -> None:
        pos_dim = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -2.556]], dtype=np.float64)
        e_grid = np.linspace(120.0, 260.0, 15)
        solv = kp.SolverConfig(device="cpu", method="dense_lu", thermal_tmatrix=True)
        pot = kp.PotentialConfig(l_max=6)
        chi_rms: dict[float, float] = {}
        chi_max: dict[float, float] = {}
        for temp in (0.0, 150.0, 300.0):
            cl = kp.Cluster(
                pos_dim,
                ["Cu", "Cu"],
                emitter_index=0,
                l_max=6,
                z_surf=0.0,
                V0_eV=10.5,
                temperature_K=temp,
                core_level="2p",
            )
            r = kp.simulate(cl, e_grid, [0.0], [0.0], potential_config=pot, solver_config=solv)
            assert np.all(np.isfinite(r.chi))
            chi_rms[temp] = float(np.std(r.chi))
            chi_max[temp] = float(np.max(np.abs(r.chi)))
        assert chi_rms[0.0] > chi_rms[150.0] > chi_rms[300.0], f"chi_rms not monotonic: {chi_rms}"
        assert chi_max[0.0] > chi_max[150.0] > chi_max[300.0], f"chi_max not monotonic: {chi_max}"


# ---------------------------------------------------------------------------
# 7. Adversarial Python API boundary fuzzing
# ---------------------------------------------------------------------------


class TestAdversarialBoundaryFuzzing:
    @pytest.mark.parametrize("method", ["dense_lu", "fgmres_p3_ord2", "single_scattering", "edgedp"])
    def test_nan_and_inf_positions_raise(self, method: str) -> None:
        for bad in (float("nan"), float("inf")):
            cl = kp.Cluster([[0.0, 0.0, 0.0], [bad, 0.0, 2.5]], ["Cu", "Cu"], emitter_index=0, l_max=2)
            with pytest.raises((ValueError, RuntimeError)):
                kp.simulate(
                    cl,
                    [150.0],
                    [0.0, 30.0],
                    [0.0, 0.0],
                    solver_config=kp.SolverConfig(device="cpu", method=method),
                )

    @pytest.mark.parametrize("method", ["dense_lu", "single_scattering", "edgedp"])
    def test_duplicate_coincident_atoms_raise(self, method: str) -> None:
        cl = kp.Cluster([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], ["Cu", "Cu"], emitter_index=0, l_max=2)
        with pytest.raises((ValueError, RuntimeError)):
            kp.simulate(
                cl,
                [150.0],
                [0.0, 30.0],
                [0.0, 0.0],
                solver_config=kp.SolverConfig(device="cpu", method=method),
            )

    def test_empty_angles_and_energies_raise(self) -> None:
        cl = kp.Cluster([[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]], ["Cu", "Cu"], emitter_index=0, l_max=2)
        solv = kp.SolverConfig(device="cpu", method="dense_lu")
        with pytest.raises((ValueError, RuntimeError)):
            kp.simulate(cl, [150.0], [], [], solver_config=solv)
        with pytest.raises((ValueError, RuntimeError)):
            kp.simulate(cl, [], [0.0, 30.0], [0.0, 0.0], solver_config=solv)

    def test_nonfinite_angles_and_energy_raise(self) -> None:
        cl = kp.Cluster([[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]], ["Cu", "Cu"], emitter_index=0, l_max=2)
        solv = kp.SolverConfig(device="cpu", method="dense_lu")
        for args in (
            ([150.0], [float("nan")], [0.0]),
            ([150.0], [float("inf")], [0.0]),
            ([150.0], [20.0], [float("nan")]),
            ([float("nan")], [20.0], [0.0]),
        ):
            with pytest.raises((ValueError, RuntimeError)):
                kp.simulate(cl, *args, solver_config=solv)

    @pytest.mark.parametrize("method", ["dense_lu", "edgedp", "edgedp_dag"])
    def test_has_radial_false_guard_raises(self, method: str) -> None:
        cl = kp.cu_111(radius=4.0, l_max=3, emitter_depth_layers=1)
        dl = np.zeros((1, 1, 4), dtype=np.complex128)
        dl[0, 0, 0] = 0.4 + 0.01j
        ext = {"energies_ext_eV": [150.0], "delta_l": dl, "has_radial": False}
        with pytest.raises((ValueError, RuntimeError)):
            kp.simulate(
                cl,
                [150.0],
                [0.0, 30.0],
                [0.0, 0.0],
                external_phases=ext,
                solver_config=kp.SolverConfig(device="cpu", method=method),
            )

    def test_bare_kkr_and_invalid_t_convention_rejected(self) -> None:
        t_dummy = np.array([[[0.1 + 0.2j, -0.05 + 0.01j]]], dtype=np.complex128)
        with pytest.raises(ValueError, match="kkr"):
            io_legacy._taris_tmatrix_to_korringa(t_dummy, "kkr")
        with pytest.raises(ValueError, match="Unsupported Taris t_convention"):
            io_legacy._taris_tmatrix_to_korringa(t_dummy, "invalid_conv")
        with tempfile.TemporaryDirectory() as tmpd:
            bp, _, _ = _make_mock_so_bundle_npz(Path(tmpd))
            with pytest.raises(ValueError, match="kkr"):
                io_legacy.load_taris_bundle(bp, t_convention="kkr")
            with pytest.raises(ValueError, match="Unsupported Taris bundle t_convention"):
                io_legacy.load_taris_bundle(bp, t_convention="bogus_conv")

    def test_negative_lmax_raises_cleanly(self) -> None:
        cl = kp.Cluster([[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]], ["Cu", "Cu"], emitter_index=0, l_max=-1)
        with pytest.raises((ValueError, RuntimeError)):
            kp.simulate(
                cl,
                [150.0],
                [20.0],
                [0.0],
                potential_config=kp.PotentialConfig(l_max=-1),
                solver_config=kp.SolverConfig(device="cpu", method="dense_lu"),
            )

    def test_grazing_theta_90_finite_no_crash(self) -> None:
        cl_v10 = kp.Cluster(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]], ["Cu", "Cu"], emitter_index=0, l_max=2, V0_eV=10.5
        )
        r_v10 = kp.simulate(
            cl_v10, [150.0], [90.0], [0.0], solver_config=kp.SolverConfig(device="cpu", method="dense_lu")
        )
        assert np.all(np.isfinite(r_v10.intensity))
        assert float(r_v10.intensity[0]) > 0.0

        dl = np.zeros((1, 1, 3), dtype=np.complex128)
        dl[0, 0, 0] = 0.4 + 0.01j
        ext = {
            "energies_ext_eV": [150.0],
            "delta_l": dl,
            "k_tilde": [math.sqrt(150.0 / metrics.HBAR2_2ME) + 0.0j],
            "v0_per_energy_eV": [0.0],
            "v_mt0_eV": 0.0,
            "imfp_A": [1e30],
            "has_radial": True,
            "radial_dipole_minus": [0.1],
            "radial_dipole_plus": [0.5],
        }
        cl_v0 = kp.Cluster(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]], ["Cu", "Cu"], emitter_index=0, l_max=2, V0_eV=0.0
        )
        r_v0 = kp.simulate(
            cl_v0,
            [150.0],
            [90.0],
            [0.0],
            external_phases=ext,
            potential_config=kp.PotentialConfig(l_max=2, v0_model="constant"),
            solver_config=kp.SolverConfig(device="cpu", method="dense_lu"),
        )
        assert np.all(np.isfinite(r_v0.intensity))
        assert float(r_v0.intensity[0]) == 0.0

    # --- Boundary-validation regression locks (fixed in #356) ---

    @pytest.mark.parametrize("bad_ke", [-50.0, -10.0, 0.0])
    def test_negative_or_zero_energy_raises(self, bad_ke: float) -> None:
        cl = kp.Cluster([[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]], ["Cu", "Cu"], emitter_index=0, l_max=2)
        with pytest.raises((ValueError, RuntimeError)):
            kp.simulate(
                cl,
                [bad_ke],
                [0.0, 30.0],
                [0.0, 0.0],
                solver_config=kp.SolverConfig(device="cpu", method="dense_lu"),
            )

    def test_negative_imfp_override_raises(self) -> None:
        cl = kp.Cluster([[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]], ["Cu", "Cu"], emitter_index=0, l_max=2)
        with pytest.raises((ValueError, RuntimeError)):
            kp.simulate(
                cl,
                [150.0],
                [0.0, 30.0],
                [0.0, 0.0],
                potential_config=kp.PotentialConfig(l_max=2, imfp_model="fixed", imfp_override_A=-5.0),
                solver_config=kp.SolverConfig(device="cpu", method="dense_lu"),
            )

    def test_negative_external_imfp_raises(self) -> None:
        cl = kp.Cluster([[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]], ["Cu", "Cu"], emitter_index=0, l_max=2)
        dl = np.zeros((1, 1, 3), dtype=np.complex128)
        dl[0, 0, 0] = 0.4
        ext = {"energies_ext_eV": [150.0], "delta_l": dl, "imfp_A": [-5.0]}
        with pytest.raises((ValueError, RuntimeError)):
            kp.simulate(
                cl,
                [150.0],
                [0.0, 30.0],
                [0.0, 0.0],
                external_phases=ext,
                solver_config=kp.SolverConfig(device="cpu", method="dense_lu"),
            )

    @pytest.mark.parametrize("bad_theta", [-10.0, 120.0])
    def test_polar_theta_out_of_range_raises(self, bad_theta: float) -> None:
        cl = kp.Cluster([[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]], ["Cu", "Cu"], emitter_index=0, l_max=2)
        with pytest.raises((ValueError, RuntimeError)):
            kp.simulate(
                cl,
                [150.0],
                [bad_theta],
                [0.0],
                solver_config=kp.SolverConfig(device="cpu", method="dense_lu"),
            )

    def test_nan_pol_vec_raises_in_simulate(self) -> None:
        cl = kp.Cluster([[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]], ["Cu", "Cu"], emitter_index=0, l_max=2)
        post = kp.PostConfig(use_pol_vec=True, pol_vec=(float("nan"), 0.0, 1.0))
        with pytest.raises((ValueError, RuntimeError)):
            kp.simulate(
                cl,
                [150.0],
                [20.0],
                [0.0],
                post_config=post,
                solver_config=kp.SolverConfig(device="cpu", method="dense_lu"),
            )


# ---------------------------------------------------------------------------
# 8. Bug-hunt regression locks
# ---------------------------------------------------------------------------


class TestBugHuntRegressionLocks:
    def test_codata2018_hbar2_2me(self) -> None:
        assert metrics.BOHR_A == 0.529177210903
        assert metrics.RYDBERG_EV == 13.605693122994
        assert metrics.HBAR2_2ME == metrics.RYDBERG_EV * metrics.BOHR_A * metrics.BOHR_A
        assert abs(metrics.HBAR2_2ME - 3.809982116140719) < 1e-15

    def test_edgedp_dag_mode_count_and_execution(self) -> None:
        nu = 3
        ra_modes = sum((nu - abs(mu)) // 2 + 1 for mu in range(-nu, nu + 1))
        assert ra_modes == 10
        cl = kp.cu_111(radius=4.5, l_max=4, emitter_depth_layers=1)
        res = kp.polar_scan(
            cl,
            ke_eV=150.0,
            theta_deg=np.linspace(0.0, 60.0, 13),
            phi_deg=0.0,
            propagator_config=kp.PropagatorConfig(
                mode="edgedp", ra_nu=nu, max_scattering_order=6, edgedp_extrap_mode=2
            ),
            solver_config=kp.SolverConfig(
                formulation="forward", method="edgedp_dag", device="cpu", dag_ordering=1
            ),
        )
        assert np.all(np.isfinite(res.intensity))
        assert float(np.max(res.intensity)) > 0.0

    def test_fgmres_sweep_max_col_iters_and_total_ge_precond(self) -> None:
        cl = kp.cu_111(radius=4.5, l_max=4, emitter_depth_layers=1)
        th = np.linspace(0.0, 60.0, 13)
        res_sw = kp.polar_scan(
            cl,
            ke_eV=150.0,
            theta_deg=th,
            phi_deg=0.0,
            solver_config=kp.SolverConfig(
                formulation="forward", method="fgmres_sweep", device="cpu", tol=1e-7
            ),
        )
        assert np.all(np.isfinite(res_sw.intensity))
        assert 1 <= int(res_sw.iterations) <= 15, f"FGMRES_Sweep iterations={res_sw.iterations} looks summed"

        res_p3 = kp.polar_scan(
            cl,
            ke_eV=150.0,
            theta_deg=th,
            phi_deg=0.0,
            solver_config=kp.SolverConfig(
                formulation="forward", method="fgmres_p3_ord2", device="cpu", tol=1e-7
            ),
        )
        assert float(res_p3.total_ms) + 1e-6 >= float(res_p3.preconditioner_ms)

    def test_auto_never_picks_cbs_at_35eV_and_fp16_cpu_honesty(self) -> None:
        cl = kp.cu_111(radius=4.5, l_max=4, emitter_depth_layers=1)
        th = np.linspace(0.0, 60.0, 13)
        res_auto = kp.polar_scan(
            cl,
            ke_eV=35.0,
            theta_deg=th,
            phi_deg=0.0,
            solver_config=kp.SolverConfig(formulation="forward", method="auto", device="cpu", tol=1e-6),
        )
        assert res_auto.method_used == "FGMRES_P3_Ord2"
        assert "CBS" not in str(res_auto.method_used).upper()

        res_fp16 = kp.polar_scan(
            cl,
            ke_eV=150.0,
            theta_deg=th,
            phi_deg=0.0,
            solver_config=kp.SolverConfig(formulation="forward", method="dense_lu_fp16", device="cpu"),
        )
        assert res_fp16.precision_used == "FP32_IR"
        assert res_fp16.fallback_reason == "no_cpu_fp16_lu"

    def test_cocg_warm_start_cu111(self) -> None:
        cl = kp.cu_111(radius=4.5, l_max=4, emitter_depth_layers=1)
        energies = np.array([120.0, 128.0, 136.0, 144.0, 152.0, 160.0], dtype=np.float64)
        res_cocg = kp.energy_scan(
            cl,
            energies_eV=energies,
            theta_deg=20.0,
            phi_deg=0.0,
            solver_config=kp.SolverConfig(
                formulation="forward", method="cocg", device="cpu", tol=1e-7, warm_start=True
            ),
        )
        res_ref = kp.energy_scan(
            cl,
            energies_eV=energies,
            theta_deg=20.0,
            phi_deg=0.0,
            solver_config=kp.SolverConfig(
                formulation="forward", method="dense_lu", device="cpu", precision="fp64"
            ),
        )
        assert np.all(np.isfinite(res_cocg.intensity))
        rp = metrics.pendry_rp(energies, res_cocg.intensity, res_ref.intensity, axis="energy", grid="native")
        assert rp < 1e-4, f"COCG multi-E warm-start R_P={rp:.3e}"

    def test_pole_free_pendry_rp_at_exact_zero(self) -> None:
        phi = np.linspace(0.0, 60.0, 61)
        i_zero = (phi - 30.0) ** 2  # Exact I = 0 node at phi = 30 deg
        i_shift = (phi - 32.0) ** 2
        rp_self = metrics.pendry_rp(phi, i_zero, i_zero, axis="angle", grid="native", vi=10.0)
        rp_shift = metrics.pendry_rp(phi, i_zero, i_shift, axis="angle", grid="native", vi=10.0)
        assert math.isfinite(rp_self) and rp_self == 0.0
        assert math.isfinite(rp_shift) and 0.0 < rp_shift <= 2.0

    def test_so_l0_nonvanishing_scattering(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            bp, delta_plus, delta_minus = _make_mock_so_bundle_npz(Path(tmpd))
            pt_m = io_legacy.load_taris_bundle(bp, spin_channel="minus")
            assert pt_m["so_l0_fallback_applied"] is True
            assert np.all(np.abs(pt_m["delta_l"][:, :, 0]) > 0.1)
            np.testing.assert_allclose(pt_m["delta_l"][:, :, 0], delta_plus[:, :, 0], rtol=0.0, atol=0.0)
            np.testing.assert_allclose(pt_m["delta_l"][:, :, 1:], delta_minus[:, :, 1:], rtol=0.0, atol=0.0)

    def test_import_korringa_numpy_only_purity(self) -> None:
        code = (
            f"import sys; sys.path.insert(0, {str(_PY_DIR)!r}); "
            "import korringa; "
            "bad = [m for m in ('ase', 'scipy', 'h5py', 'matplotlib', 'nanobind', "
            "'torch', 'jax', 'lmfit', 'cma', 'pymatgen', 'taris') if m in sys.modules]; "
            "assert not bad, f'Forbidden modules imported: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=10, check=False
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout
