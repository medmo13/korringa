"""Taris-grade randomized CPU-vs-GPU differential fuzzer for korringa.

Covers Phase 1 Wave 1B verification:
  1. Multi-geometry & randomized perturbations: Cu(111), Ag(111), MgO(001)
     with deterministic jitter (+/-0.03 A), random polar/azimuthal angles,
     T = 0 K and T = 300 K.
  2. Cross-solver CPU-vs-GPU differential checks: DenseLU, FGMRES_P3_Ord2,
     FGMRES_P2_Core, SymLDL (Forward + Reciprocity fallback honesty), and
     DenseLU_FP16 across FP64, FP32, MixedFP32_FP64, and FP16_FP64 across
     energies 35, 150, 300, 500 eV (both Forward and Reciprocity).
  3. FMM vs PairRTR CPU/GPU differential check on a medium cluster (~163 atoms).
  4. Live B_vram / Auto router honesty checks: telemetry consistency, Auto
     never selecting stalled CBS at 35 eV, trim_workspace_pool(), and bounded
     VRAM growth across repeated GPU runs.
  5. Adjoint CPU-vs-GPU differential check for compute_adjoint_gradients across
     solvers, precisions, temperatures, and loss modes (sum(I), weighted MSE,
     pendry_rp).

Deterministic seed: rng = np.random.default_rng(20261220).
Cleanly skips GPU tests when CUDA is unavailable.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Tuple
import unittest

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_DIR = _REPO_ROOT / "python"
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import korringa as kp
from korringa import metrics


def _cuda_available() -> bool:
    if not kp.is_compiled():
        return False
    try:
        info = kp.gpu_info()
        return bool(info.get("cuda_available", False))
    except Exception:
        return False


def _rel_nrmse(calc: np.ndarray, ref: np.ndarray) -> float:
    a = np.asarray(calc, dtype=np.float64).ravel()
    b = np.asarray(ref, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(b))
    if denom <= 1e-30:
        return float(np.linalg.norm(a - b))
    return float(np.linalg.norm(a - b) / denom)


def _pendry_rp_safe(
    x_axis: np.ndarray,
    calc: np.ndarray,
    ref: np.ndarray,
    vi: float = 10.0,
) -> float:
    """Compute Pendry R_P safely on either monotonic polar grids or unsorted angles."""
    x = np.asarray(x_axis, dtype=np.float64).ravel()
    c = np.asarray(calc, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    if x.size < 3:
        return 0.0
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    # Ensure strictly increasing x (break exact ties slightly or use uniform index)
    if np.any(np.diff(xs) <= 1e-9):
        xs = np.linspace(0.0, 1.0, x.size, dtype=np.float64)
        return float(metrics.pendry_rp(xs, c, r, vi=vi))
    return float(metrics.pendry_rp(xs, c[order], r[order], vi=vi))


def _jitter_cluster(
    base: kp.Cluster,
    rng: np.random.Generator,
    *,
    jitter_A: float = 0.03,
    temperature_K: float = 300.0,
) -> kp.Cluster:
    """Apply uniform +/-jitter_A coordinate perturbations while preserving physics bounds."""
    pos = base.positions.copy()
    delta = rng.uniform(-jitter_A, jitter_A, size=pos.shape)
    pos += delta
    # Keep surface plane above all atoms so barrier/attenuation stays physical.
    z_max = float(np.max(pos[:, 2]))
    z_surf = max(float(base.z_surf), z_max + 0.5)
    return kp.Cluster(
        positions=pos,
        symbols=list(base.symbols),
        emitter_index=int(base.emitter_index),
        core_level=str(base.emitter.core_level),
        l_max=int(base.l_max),
        V0_eV=float(base.V0_eV),
        z_surf=z_surf,
        temperature_K=float(temperature_K),
    )


def _random_angles(
    rng: np.random.Generator,
    n_pts: int = 16,
    *,
    sorted_polar: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    if sorted_polar:
        # Random polar points well away from grazing 90 deg, strictly separated for Pendry R_P.
        base = np.linspace(4.0, 72.0, n_pts, dtype=np.float64)
        jitter = rng.uniform(-1.5, 1.5, size=n_pts)
        theta = np.clip(base + jitter, 1.0, 78.0)
        theta = np.sort(theta)
        for i in range(1, n_pts):
            if theta[i] <= theta[i - 1] + 0.25:
                theta[i] = min(79.0, theta[i - 1] + 0.25)
    else:
        theta = rng.uniform(2.0, 74.0, size=n_pts)
    phi = rng.uniform(0.0, 360.0, size=n_pts)
    return theta, phi


def _assert_valid_intensity(tc: unittest.TestCase, arr: np.ndarray, label: str) -> None:
    vals = np.asarray(arr, dtype=np.float64)
    tc.assertGreater(vals.size, 0, msg=f"{label}: empty intensity array")
    tc.assertTrue(np.all(np.isfinite(vals)), msg=f"{label}: NaN/Inf in intensity")
    tc.assertGreaterEqual(float(np.min(vals)), 0.0, msg=f"{label}: negative intensity {float(np.min(vals))}")
    tc.assertGreater(float(np.max(vals)), 0.0, msg=f"{label}: all-zero intensity")


@unittest.skipUnless(_cuda_available(), "CUDA-capable korringa GPU build not available")
class TestDifferentialGPU(unittest.TestCase):
    """Randomized CPU-vs-GPU differential fuzzing suite."""

    SEED = 20261220
    worst_rp: float = 0.0
    worst_rp_label: str = ""
    worst_nrmse: float = 0.0
    worst_nrmse_label: str = ""
    worst_adj_rel: float = 0.0
    worst_adj_label: str = ""
    n_diff_checks: int = 0

    @classmethod
    def setUpClass(cls) -> None:
        cls.rng = np.random.default_rng(cls.SEED)
        cls.energies = (35.0, 150.0, 300.0, 500.0)

        # Compact multi-material base clusters (l_max=3/4 for fast runtime < 25 s)
        cls.base_cu111 = kp.cu_111(radius=4.2, core_level="3p", l_max=4, emitter_depth_layers=1)
        cls.base_ag111 = kp.ag_111(radius=4.6, core_level="3d", l_max=4, emitter_depth_layers=1)
        cls.base_mgo001 = kp.mgo_001(
            radius=4.4, emitter_symbol="O", core_level="1s", l_max=4, emitter_depth_layers=1
        )
        cls.base_cu111_l3 = kp.cu_111(radius=4.2, core_level="3p", l_max=3, emitter_depth_layers=1)
        # Medium cluster (~163 atoms, 2608 DOF) for FMM vs PairRTR check
        cls.med_cu111 = kp.cu_111(radius=9.0, depth=7.5, core_level="3p", l_max=3, emitter_depth_layers=1)

    @classmethod
    def _record_diff(cls, label: str, rp: float, err: float) -> None:
        cls.n_diff_checks += 1
        if rp > cls.worst_rp:
            cls.worst_rp = rp
            cls.worst_rp_label = label
        if err > cls.worst_nrmse:
            cls.worst_nrmse = err
            cls.worst_nrmse_label = label

    @classmethod
    def _record_adj(cls, label: str, rel: float) -> None:
        if rel > cls.worst_adj_rel:
            cls.worst_adj_rel = rel
            cls.worst_adj_label = label

    @classmethod
    def tearDownClass(cls) -> None:
        kp.trim_workspace_pool()
        print(
            f"\n[differential_gpu summary] checks={cls.n_diff_checks} "
            f"worst_R_P={cls.worst_rp:.3e} ({cls.worst_rp_label}) "
            f"worst_NRMSE={cls.worst_nrmse:.3e} ({cls.worst_nrmse_label}) "
            f"worst_adjoint_rel={cls.worst_adj_rel:.3e} ({cls.worst_adj_label})"
        )

    def _compare_cpu_gpu(
        self,
        cluster: kp.Cluster,
        ke_eV: float,
        theta_deg: np.ndarray,
        phi_deg: np.ndarray,
        *,
        method: str,
        precision: str,
        formulation: str,
        label: str,
        tol: float = 1e-7,
        max_iters: int = 250,
    ) -> Tuple[kp.SimulationResult, kp.SimulationResult, float, float]:
        solv_cpu = kp.SolverConfig(
            formulation=formulation,
            method=method,
            device="cpu",
            precision=precision,
            tol=tol,
            max_iters=max_iters,
            max_refinement_steps=8,
            refinement_tol=1e-12,
        )
        solv_gpu = kp.SolverConfig(
            formulation=formulation,
            method=method,
            device="gpu",
            precision=precision,
            tol=tol,
            max_iters=max_iters,
            max_refinement_steps=8,
            refinement_tol=1e-12,
        )
        res_cpu = kp.Simulation(
            cluster,
            solver_config=solv_cpu,
            post_config=kp.PostConfig(device="cpu"),
        ).run([ke_eV], theta_deg, phi_deg)
        res_gpu = kp.Simulation(
            cluster,
            solver_config=solv_gpu,
            post_config=kp.PostConfig(device="gpu"),
        ).run([ke_eV], theta_deg, phi_deg)

        _assert_valid_intensity(self, res_cpu.intensity, f"{label} [CPU]")
        _assert_valid_intensity(self, res_gpu.intensity, f"{label} [GPU]")

        rp = _pendry_rp_safe(theta_deg, res_gpu.intensity, res_cpu.intensity)
        err = _rel_nrmse(res_gpu.intensity, res_cpu.intensity)
        self._record_diff(label, rp, err)

        rp_tol = 1e-5 if precision in ("fp64", "mixed") else 1e-4
        self.assertLess(rp, rp_tol, msg=f"{label}: R_P={rp:.3e} >= {rp_tol:.1e} (NRMSE={err:.3e})")
        self.assertLess(err, 1e-3, msg=f"{label}: rel_nrmse={err:.3e} >= 1e-3 (R_P={rp:.3e})")
        return res_cpu, res_gpu, rp, err

    def test_01_multi_geometry_jitter_and_temperature_matrix(self) -> None:
        """Randomized jitter (+/-0.03 A), random angles, and T=0/300 K across Cu/Ag/MgO."""
        rng = np.random.default_rng(self.SEED + 1)
        geometries = [
            ("Cu111", self.base_cu111),
            ("Ag111", self.base_ag111),
            ("MgO001", self.base_mgo001),
        ]
        combos = [
            ("dense_lu", "fp64", "forward"),
            ("dense_lu", "mixed", "reciprocity"),
            ("fgmres_p3_ord2", "fp64", "forward"),
            ("fgmres_p3_ord2", "fp32", "reciprocity"),
            ("fgmres_p2_core", "mixed", "forward"),
            ("sym_ldl", "mixed", "forward"),
        ]

        for geo_idx, (geo_name, base_cl) in enumerate(geometries):
            for temp_K in (0.0, 300.0):
                cl = _jitter_cluster(base_cl, rng, jitter_A=0.03, temperature_K=temp_K)
                th, ph = _random_angles(rng, n_pts=15, sorted_polar=True)
                ke_eV = self.energies[(geo_idx + (0 if temp_K == 0.0 else 2)) % len(self.energies)]
                for meth, prec, form in combos:
                    # Also vary energy across combos on Cu111
                    ke_use = (
                        self.energies[combos.index((meth, prec, form)) % len(self.energies)]
                        if geo_name == "Cu111"
                        else ke_eV
                    )
                    label = f"{geo_name}/T={int(temp_K)}K/E={int(ke_use)}/{form}/{meth}/{prec}"
                    with self.subTest(case=label):
                        _, rg, _, _ = self._compare_cpu_gpu(
                            cl,
                            ke_use,
                            th,
                            ph,
                            method=meth,
                            precision=prec,
                            formulation=form,
                            label=label,
                        )
                        self.assertEqual(
                            rg.device_used.upper(),
                            "GPU",
                            msg=f"{label}: unexpected device_used={rg.device_used!r}",
                        )

    def test_02_cross_solver_precision_formulation_energy_sweep(self) -> None:
        """Exhaustive solver x precision x formulation x energy CPU-vs-GPU differential sweep."""
        rng = np.random.default_rng(self.SEED + 2)
        cl = _jitter_cluster(self.base_cu111_l3, rng, jitter_A=0.025, temperature_K=300.0)
        th, ph = _random_angles(rng, n_pts=14, sorted_polar=True)

        # Exact Forward vs Reciprocity reciprocity check on reference CPU FP64 DenseLU
        for ke_eV in self.energies:
            r_fwd = kp.Simulation(
                cl,
                solver_config=kp.SolverConfig(
                    formulation="forward", method="dense_lu", device="cpu", precision="fp64"
                ),
                post_config=kp.PostConfig(device="cpu"),
            ).run([ke_eV], th, ph)
            r_rec = kp.Simulation(
                cl,
                solver_config=kp.SolverConfig(
                    formulation="reciprocity", method="dense_lu", device="cpu", precision="fp64"
                ),
                post_config=kp.PostConfig(device="cpu"),
            ).run([ke_eV], th, ph)
            rp_fr = _pendry_rp_safe(th, r_rec.intensity, r_fwd.intensity)
            err_fr = _rel_nrmse(r_rec.intensity, r_fwd.intensity)
            self._record_diff(f"fwd_vs_rec/E={int(ke_eV)}", rp_fr, err_fr)
            self.assertLess(rp_fr, 1e-5, msg=f"Forward vs Reciprocity @ {ke_eV} eV R_P={rp_fr:.3e}")

        # Full matrix: 4 core solvers x 3 precisions x 2 formulations x 4 energies
        methods = ("dense_lu", "fgmres_p3_ord2", "fgmres_p2_core", "sym_ldl")
        precisions = ("fp64", "fp32", "mixed")
        formulations = ("forward", "reciprocity")

        for ke_eV in self.energies:
            for form in formulations:
                for meth in methods:
                    for prec in precisions:
                        label = f"sweep/E={int(ke_eV)}/{form}/{meth}/{prec}"
                        with self.subTest(case=label):
                            _, rg, _, _ = self._compare_cpu_gpu(
                                cl,
                                ke_eV,
                                th,
                                ph,
                                method=meth,
                                precision=prec,
                                formulation=form,
                                label=label,
                            )
                            if meth == "sym_ldl" and form == "reciprocity":
                                # Honest fallback contract: GPU reciprocity SymLDL falls back to CPU
                                self.assertEqual(rg.device_used.upper(), "CPU")
                                self.assertEqual(rg.fallback_reason, "gpu_reciprocity_unsupported_method")
                            else:
                                self.assertEqual(
                                    rg.device_used.upper(), "GPU", msg=f"{label}: device={rg.device_used!r}"
                                )

        # FP16_FP64 sanity across energies for DenseLU_FP16 and SymLDL (Forward)
        for ke_eV in self.energies:
            for meth in ("dense_lu_fp16", "sym_ldl"):
                label = f"fp16_sanity/E={int(ke_eV)}/forward/{meth}/fp16_fp64"
                with self.subTest(case=label):
                    rc, rg, _, _ = self._compare_cpu_gpu(
                        cl,
                        ke_eV,
                        th,
                        ph,
                        method=meth,
                        precision="fp16_fp64",
                        formulation="forward",
                        label=label,
                    )
                    self.assertEqual(rg.device_used.upper(), "GPU")
                    self.assertEqual(rg.precision_used, "FP16_FP64")
                    if meth == "dense_lu_fp16":
                        self.assertEqual(rc.precision_used, "FP32_IR")
                        self.assertEqual(rc.fallback_reason, "no_cpu_fp16_lu")

    def test_03_fmm_vs_pair_rtr_medium_cluster(self) -> None:
        """FMM vs PairRTR CPU/GPU differential check on ~163-atom Cu(111) cluster."""
        cl = self.med_cu111
        self.assertGreaterEqual(cl.n_atoms, 150)
        self.assertLessEqual(cl.n_atoms, 210)
        rng = np.random.default_rng(self.SEED + 3)
        th, ph = _random_angles(rng, n_pts=16, sorted_polar=True)
        ke_eV = 180.0

        fmm_cfg_cpu = kp.FmmConfig(leaf_max_atoms=32, multipole_order=12, mac_theta=0.45, device="cpu")
        fmm_cfg_gpu = kp.FmmConfig(leaf_max_atoms=32, multipole_order=12, mac_theta=0.45, device="gpu")
        solv_cpu = kp.SolverConfig(
            method="fgmres_p3_ord2", device="cpu", precision="mixed", tol=1e-6, max_iters=200
        )
        solv_gpu = kp.SolverConfig(
            method="fgmres_p3_ord2", device="gpu", precision="mixed", tol=1e-6, max_iters=200
        )

        r_rtr_cpu = kp.Simulation(
            cl,
            propagator_config=kp.PropagatorConfig(mode="pair_rtr", device="cpu"),
            solver_config=solv_cpu,
            post_config=kp.PostConfig(device="cpu"),
        ).run([ke_eV], th, ph)
        r_fmm_cpu = kp.Simulation(
            cl,
            propagator_config=kp.PropagatorConfig(mode="fmm", device="cpu"),
            fmm_config=fmm_cfg_cpu,
            solver_config=solv_cpu,
            post_config=kp.PostConfig(device="cpu"),
        ).run([ke_eV], th, ph)
        r_fmm_gpu = kp.Simulation(
            cl,
            propagator_config=kp.PropagatorConfig(mode="fmm", device="gpu"),
            fmm_config=fmm_cfg_gpu,
            solver_config=solv_gpu,
            post_config=kp.PostConfig(device="gpu"),
        ).run([ke_eV], th, ph)

        _assert_valid_intensity(self, r_rtr_cpu.intensity, "PairRTR CPU medium")
        _assert_valid_intensity(self, r_fmm_cpu.intensity, "FMM CPU medium")
        _assert_valid_intensity(self, r_fmm_gpu.intensity, "FMM GPU medium")

        self.assertEqual(r_fmm_gpu.device_used.upper(), "GPU")
        self.assertIn("FMM", r_fmm_gpu.propagator_used.upper())
        self.assertIn("FMM", r_fmm_cpu.propagator_used.upper())

        for tag, cand, ref in (
            ("FMM_CPU_vs_PairRTR_CPU", r_fmm_cpu.intensity, r_rtr_cpu.intensity),
            ("FMM_GPU_vs_PairRTR_CPU", r_fmm_gpu.intensity, r_rtr_cpu.intensity),
            ("FMM_GPU_vs_FMM_CPU", r_fmm_gpu.intensity, r_fmm_cpu.intensity),
        ):
            rp = _pendry_rp_safe(th, cand, ref)
            err = _rel_nrmse(cand, ref)
            self._record_diff(f"{tag}({cl.n_atoms}at)", rp, err)
            self.assertLess(rp, 1e-4, msg=f"{tag}: R_P={rp:.3e} >= 1e-4 (NRMSE={err:.3e})")
            self.assertLess(err, 1e-3, msg=f"{tag}: rel_nrmse={err:.3e} >= 1e-3")

    def test_04_auto_router_telemetry_and_vram_boundedness(self) -> None:
        """Live Auto router honesty, telemetry consistency, CBS-free 35 eV, and bounded VRAM."""
        cl = self.base_cu111
        th = np.linspace(5.0, 70.0, 14)
        ph = np.zeros_like(th)

        # 1. Auto router telemetry across energies and devices
        for ke_eV in self.energies:
            for req_dev in ("cpu", "gpu", "auto"):
                label = f"auto/E={int(ke_eV)}/dev={req_dev}"
                with self.subTest(case=label):
                    res = kp.Simulation(
                        cl,
                        solver_config=kp.SolverConfig(method="auto", device=req_dev, tol=1e-6),
                        post_config=kp.PostConfig(device=req_dev),
                    ).run([ke_eV], th, ph)
                    _assert_valid_intensity(self, res.intensity, label)
                    self.assertEqual(res.requested_method, "Auto")
                    self.assertTrue(isinstance(res.method_used, str) and len(res.method_used) > 0)
                    self.assertIn(res.device_used.upper(), ("CPU", "GPU"))
                    self.assertTrue(isinstance(res.precision_used, str) and len(res.precision_used) > 0)
                    self.assertIsInstance(res.fallback_reason, str)
                    if ke_eV <= 40.0:
                        self.assertNotIn(
                            "CBS",
                            res.method_used.upper(),
                            msg=f"{label}: Auto must never pick stalled CBS at {ke_eV} eV",
                        )

        # 2. Honest fallback telemetry for SymLDL FP64 on GPU
        res_sym_fp64 = kp.Simulation(
            cl,
            solver_config=kp.SolverConfig(
                formulation="forward", method="sym_ldl", device="gpu", precision="fp64"
            ),
            post_config=kp.PostConfig(device="gpu"),
        ).run([150.0], th, ph)
        _assert_valid_intensity(self, res_sym_fp64.intensity, "sym_ldl_fp64_gpu")
        if res_sym_fp64.precision_used != "FP64":
            self.assertTrue(len(res_sym_fp64.fallback_reason) > 0)

        # 3. Live gpu_info / B_vram sanity and repeated GPU runs + trim_workspace_pool()
        info0 = kp.gpu_info()
        self.assertTrue(info0.get("cuda_available", False))
        vram_total = float(info0["vram_total_mib"])
        self.assertGreater(vram_total, 0.0)
        self.assertLessEqual(float(info0["vram_free_mib"]), vram_total + 1.0)

        # Warm up once to initialize CUDA context & cuBLAS/cuSOLVER handles
        for run_cl in (self.base_cu111, self.med_cu111):
            kp.Simulation(
                run_cl,
                solver_config=kp.SolverConfig(method="fgmres_p3_ord2", device="gpu", tol=1e-6),
                post_config=kp.PostConfig(device="gpu"),
            ).run([150.0], th, ph)
        kp.trim_workspace_pool()
        used_baseline = float(kp.gpu_info()["vram_used_mib"])

        for i in range(10):
            run_cl = self.base_cu111 if (i % 2 == 0) else self.med_cu111
            meth = "dense_lu" if (i % 2 == 0) else "fgmres_p3_ord2"
            r = kp.Simulation(
                run_cl,
                solver_config=kp.SolverConfig(method=meth, device="gpu", precision="mixed", tol=1e-6),
                post_config=kp.PostConfig(device="gpu"),
            ).run([self.energies[i % len(self.energies)]], th, ph)
            _assert_valid_intensity(self, r.intensity, f"vram_loop_{i}")
            self.assertEqual(r.device_used.upper(), "GPU")

        kp.trim_workspace_pool()
        info_end = kp.gpu_info()
        used_end = float(info_end["vram_used_mib"])
        drift_mib = used_end - used_baseline
        self.assertLessEqual(float(info_end["vram_free_mib"]), vram_total + 1.0)
        self.assertLess(
            drift_mib,
            64.0,
            msg=f"Bounded VRAM check failed: baseline={used_baseline:.1f} MiB, end={used_end:.1f} MiB, drift={drift_mib:.1f} MiB",
        )

    def test_05_adjoint_cpu_vs_gpu_differential(self) -> None:
        """Verify compute_adjoint_gradients agrees between CPU and GPU with zero NaNs."""
        rng = np.random.default_rng(self.SEED + 5)
        cases = [
            (
                "Cu111_T300_sumI",
                _jitter_cluster(self.base_cu111_l3, rng, jitter_A=0.025, temperature_K=300.0),
                150.0,
                "sum",
            ),
            (
                "Cu111_T0_mse",
                _jitter_cluster(self.base_cu111_l3, rng, jitter_A=0.025, temperature_K=0.0),
                300.0,
                "mse",
            ),
            (
                "Ag111_T300_rp",
                _jitter_cluster(self.base_ag111, rng, jitter_A=0.025, temperature_K=300.0),
                150.0,
                "pendry_rp",
            ),
        ]
        methods_precs = [
            ("dense_lu", "fp64"),
            ("dense_lu", "mixed"),
            ("fgmres_p3_ord2", "fp64"),
            ("fgmres_p3_ord2", "mixed"),
        ]

        for case_name, cl, ke_eV, loss_kind in cases:
            th, ph = _random_angles(rng, n_pts=8, sorted_polar=True)
            target = None
            weights = None
            loss_mode = "auto"
            if loss_kind in ("mse", "pendry_rp"):
                base_res = kp.Simulation(
                    cl,
                    solver_config=kp.SolverConfig(method="dense_lu", device="cpu", precision="fp64"),
                    post_config=kp.PostConfig(device="cpu"),
                ).run([ke_eV], th, ph)
                base_i = np.asarray(base_res.intensity, dtype=np.float64).ravel()
                target = base_i * rng.uniform(0.85, 1.15, size=base_i.shape)
                if loss_kind == "mse":
                    weights = rng.uniform(0.5, 2.5, size=base_i.shape)
                else:
                    loss_mode = "pendry_rp"

            for meth, prec in methods_precs:
                # Keep Ag111 l_max=4 adjoint concise (dense_lu fp64 + fgmres mixed)
                if case_name.startswith("Ag111") and (meth, prec) not in (
                    ("dense_lu", "fp64"),
                    ("fgmres_p3_ord2", "mixed"),
                ):
                    continue
                label = f"adjoint/{case_name}/{meth}/{prec}"
                with self.subTest(case=label):
                    solv_cpu = kp.SolverConfig(
                        formulation="forward",
                        method=meth,
                        device="cpu",
                        precision=prec,
                        tol=1e-9,
                        max_iters=250,
                        refinement_tol=1e-12,
                    )
                    solv_gpu = kp.SolverConfig(
                        formulation="forward",
                        method=meth,
                        device="gpu",
                        precision=prec,
                        tol=1e-9,
                        max_iters=250,
                        refinement_tol=1e-12,
                    )
                    adj_cpu = kp.compute_adjoint_gradients(
                        cl,
                        energies_eV=[ke_eV],
                        theta_deg=th,
                        phi_deg=ph,
                        solver_config=solv_cpu,
                        post_config=kp.PostConfig(device="cpu"),
                        target_intensity=target,
                        weights=weights,
                        loss_mode=loss_mode,
                        vi=4.0,
                        axis="angle",
                    )
                    adj_gpu = kp.compute_adjoint_gradients(
                        cl,
                        energies_eV=[ke_eV],
                        theta_deg=th,
                        phi_deg=ph,
                        solver_config=solv_gpu,
                        post_config=kp.PostConfig(device="gpu"),
                        target_intensity=target,
                        weights=weights,
                        loss_mode=loss_mode,
                        vi=4.0,
                        axis="angle",
                    )
                    g_cpu = np.asarray(adj_cpu["grad_R"], dtype=np.float64)
                    g_gpu = np.asarray(adj_gpu["grad_R"], dtype=np.float64)
                    self.assertEqual(g_cpu.shape, (cl.n_atoms, 3))
                    self.assertEqual(g_gpu.shape, (cl.n_atoms, 3))
                    self.assertTrue(np.all(np.isfinite(g_cpu)), msg=f"{label}: CPU grad_R non-finite")
                    self.assertTrue(np.all(np.isfinite(g_gpu)), msg=f"{label}: GPU grad_R non-finite")
                    self.assertEqual(
                        str(adj_gpu.get("timings", {}).get("device_used", "")).upper(),
                        "GPU",
                        msg=f"{label}: adjoint did not execute on GPU: {adj_gpu.get('timings', {})}",
                    )

                    denom = max(float(np.linalg.norm(g_cpu)), float(np.linalg.norm(g_gpu)), 1e-12)
                    rel_diff = float(np.linalg.norm(g_gpu - g_cpu) / denom)
                    self._record_adj(label, rel_diff)
                    self.assertLess(
                        rel_diff,
                        1e-4,
                        msg=f"{label}: adjoint GPU vs CPU rel_diff={rel_diff:.3e} >= 1e-4",
                    )

                    l_cpu = float(adj_cpu["loss"])
                    l_gpu = float(adj_gpu["loss"])
                    self.assertTrue(math.isfinite(l_cpu) and math.isfinite(l_gpu))
                    loss_rel = abs(l_gpu - l_cpu) / max(abs(l_cpu), abs(l_gpu), 1e-12)
                    self.assertLess(loss_rel, 1e-5, msg=f"{label}: loss rel diff={loss_rel:.3e}")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
