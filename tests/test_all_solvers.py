"""Comprehensive verification suite for all 17 korringa solvers, SU(2) clustering,
warm-start/adaptive-tol/r0-start options, EdgeDP/EdgeDP_DAG, and exact adjoint gradients.

Covers:
  - All 17 solvers (0..16) from korringa.list_solvers() on built-in Cu(001)/Cu(111)
    clusters AND live Taris v0.1.7+ inputs when available (via TARIS_PYTHON or installed).
  - Exact solvers on both Forward and Reciprocity formulations vs FP64 DenseLU
    (R_P < 1e-5, NRMSE < 1e-4).
  - SymLDL & DenseLU_FP16 on both CPU and CUDA (when CUDA build is active).
  - EdgeDP (edgedp_extrap_mode=0,1,2,3) & EdgeDP_DAG (dag_ordering=0,1,2,3)
    including a collinear forward-focusing chain at low KE.
  - use_r0_start, adaptive_tol, and warm_start_max_dE_eV energy scan.
  - SU(2) Taylor displacement clustering on a thermally rattled Cu cluster
    (R_P < 1e-3 vs exact PairRTR).
  - Exact implicit adjoint gradients (korringa.compute_adjoint_gradients) against
    central finite differences (h = 1e-4 A) for both sum(I) and weighted MSE loss.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
from typing import Any, Optional, Tuple
import unittest
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_DIR = _REPO_ROOT / "python"
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import korringa as kp
from korringa import metrics

_TARIS_PY_ENV = os.environ.get("TARIS_PYTHON")
_TARIS_PY: Optional[Path] = Path(_TARIS_PY_ENV) if _TARIS_PY_ENV else None


def _has_cuda() -> bool:
    if not kp.is_compiled():
        return False
    try:
        info = kp.gpu_info()
        return bool(info.get("available", False) or info.get("cuda_available", False))
    except Exception:
        return False


def _load_taris_cu_inputs(
    surface: str = "Cu(111)",
    radius: float = 4.2,
    ke_eV: float = 150.0,
    l_max: int = 5,
    core_level: str = "2p",
) -> Optional[Tuple[kp.Cluster, Any]]:
    has_installed = importlib.util.find_spec("taris") is not None
    has_env_dir = _TARIS_PY is not None and _TARIS_PY.is_dir()
    if not has_installed and not has_env_dir:
        return None
    added = bool(has_env_dir and str(_TARIS_PY) not in sys.path)
    if added:
        sys.path.insert(0, str(_TARIS_PY))
    try:
        import taris  # type: ignore[import-not-found]

        tc = taris.make_fcc_cluster("Cu", 3.615, float(radius), core_hole_label=core_level)
        calc = taris.Calculator(
            spectroscopy="PED",
            xc="hl",
            relativity="sr",
            lmax_mode="imposed",
            imposed_lmax=int(l_max),
        )
        t_res = calc.calculate(tc, kinetic_energy=[float(ke_eV)], level=core_level)
        k_cl = kp.Cluster.from_taris(tc, l_max=int(l_max), V0_eV=10.0, temperature_K=300.0)
        return k_cl, t_res
    finally:
        if added and _TARIS_PY is not None and str(_TARIS_PY) in sys.path:
            sys.path.remove(str(_TARIS_PY))


def _make_collinear_chain(
    symbol: str = "Cu",
    n_atoms: int = 5,
    spacing_A: float = 2.55,
    l_max: int = 4,
    core_level: str = "3p",
) -> kp.Cluster:
    """Build a collinear forward-focusing chain along +z (emitter at bottom)."""
    pos = np.zeros((n_atoms, 3), dtype=np.float64)
    for i in range(n_atoms):
        pos[i, 2] = -float(n_atoms - 1 - i) * spacing_A
    syms = [symbol] * n_atoms
    # Emitter is the deepest atom (index 0) so all others lie directly along +z
    return kp.Cluster(
        positions=pos,
        symbols=syms,
        emitter_index=0,
        core_level=core_level,
        l_max=l_max,
        V0_eV=10.0,
        z_surf=1.2,
        temperature_K=0.0,
    )


def _pendry_and_nrmse(
    theta_deg: np.ndarray,
    calc_i: np.ndarray,
    ref_i: np.ndarray,
    vi: float = 10.0,
) -> Tuple[float, float]:
    rp = metrics.pendry_r_factor(theta_deg, calc_i, ref_i, vi=vi)
    err = metrics.nrmse(calc_i, ref_i)
    return float(rp), float(err)


@unittest.skipUnless(kp.is_compiled(), "korringa C++ extension is not built")
class TestAllSolvers(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.has_cuda = _has_cuda()
        cls.theta_deg = np.linspace(0.0, 75.0, 31)
        cls.ke_eV = 150.0

        # Small built-in Cu(001) and Cu(111) clusters (l_max=4 => N >= 128 for SymLDL GPU)
        cls.cu001 = kp.cu_001(radius=4.2, depth=3.8, emitter_depth_layers=1, l_max=4, core_level="3p")
        cls.cu111 = kp.cu_111(radius=4.4, depth=4.4, emitter_depth_layers=1, l_max=4, core_level="3p")

        # Live Taris v0.1.7+ inputs (via TARIS_PYTHON or installed package)
        cls.taris_pair = _load_taris_cu_inputs(radius=4.0, ke_eV=cls.ke_eV, l_max=4, core_level="2p")

        # Reference FP64 DenseLU Forward & Reciprocity on Cu(111)
        ref_solv_fwd = kp.SolverConfig(
            formulation="forward",
            method="dense_lu",
            device="cpu",
            precision="fp64",
            refinement_tol=1e-13,
            max_refinement_steps=6,
        )
        ref_solv_rec = kp.SolverConfig(
            formulation="reciprocity",
            method="dense_lu",
            device="cpu",
            precision="fp64",
            refinement_tol=1e-13,
            max_refinement_steps=6,
        )
        cls.ref_cu111_fwd = kp.polar_scan(
            cls.cu111, ke_eV=cls.ke_eV, theta_deg=cls.theta_deg, phi_deg=0.0, solver_config=ref_solv_fwd
        )
        cls.ref_cu111_rec = kp.polar_scan(
            cls.cu111, ke_eV=cls.ke_eV, theta_deg=cls.theta_deg, phi_deg=0.0, solver_config=ref_solv_rec
        )
        cls.ref_cu001_fwd = kp.polar_scan(
            cls.cu001, ke_eV=cls.ke_eV, theta_deg=cls.theta_deg, phi_deg=0.0, solver_config=ref_solv_fwd
        )

        if cls.taris_pair is not None:
            t_cl, t_res = cls.taris_pair
            cls.ref_taris_fwd = kp.polar_scan(
                t_cl,
                ke_eV=cls.ke_eV,
                theta_deg=cls.theta_deg,
                phi_deg=0.0,
                solver_config=ref_solv_fwd,
                external_phases=t_res,
            )
            cls.ref_taris_rec = kp.polar_scan(
                t_cl,
                ke_eV=cls.ke_eV,
                theta_deg=cls.theta_deg,
                phi_deg=0.0,
                solver_config=ref_solv_rec,
                external_phases=t_res,
            )
        else:
            cls.ref_taris_fwd = None
            cls.ref_taris_rec = None

    def _base_solver_cfg(self, method: str, formulation: str, device: str = "cpu") -> kp.SolverConfig:
        return kp.SolverConfig(
            formulation=formulation,
            method=method,
            device=device,
            precision="mixed",
            tol=1e-7,
            gmres_restart=16,
            max_iters=400,
            max_refinement_steps=8,
            refinement_tol=1e-12,
            p2_core_atoms=6,
            p3_order=2,
            sweep_max_order=20,
            omega_arnoldi_m=12,
            dag_ordering=1,
            dag_symmetric_sgs=True,
            dag_max_sweeps=12,
        )

    def test_01_list_solvers_catalog_complete(self) -> None:
        solvers = kp.list_solvers()
        self.assertEqual(len(solvers), 20)
        ids = [s["id"] for s in solvers]
        self.assertEqual(ids, list(range(20)))
        names = [s["name"] for s in solvers]
        for required in (
            "auto",
            "single_scattering",
            "dense_lu",
            "dense_lu_fp16",
            "fgmres_p3_ord2",
            "fgmres_p2_core",
            "cbs",
            "edgedp",
            "sym_ldl",
            "cocg",
            "bicgstab_tree",
            "fgmres_tree",
            "fgmres_pmultigrid",
            "outward_sweep",
            "fgmres_sweep",
            "renorm_series_omega",
            "edgedp_dag",
        ):
            self.assertIn(required, names)

    def test_02_all_exact_solvers_cpu_forward_and_reciprocity_cu111(self) -> None:
        exact_methods = [
            "dense_lu",
            "dense_lu_fp16",
            "sym_ldl",
            "cocg",
            "fgmres_p3_ord2",
            "fgmres_p2_core",
            "fgmres_tree",
            "bicgstab_tree",
            "fgmres_pmultigrid",
            "outward_sweep",
            "fgmres_sweep",
            "cbs",
            "renorm_series_omega",
        ]
        # Verify forward == reciprocity on reference first
        rp_fr, nrmse_fr = _pendry_and_nrmse(
            self.theta_deg, self.ref_cu111_rec.intensity, self.ref_cu111_fwd.intensity
        )
        self.assertLess(rp_fr, 1e-8, msg=f"Ref Forward vs Reciprocity R_P={rp_fr}")
        self.assertLess(nrmse_fr, 1e-6, msg=f"Ref Forward vs Reciprocity NRMSE={nrmse_fr}")

        for method in exact_methods:
            for form, ref_res in (("forward", self.ref_cu111_fwd), ("reciprocity", self.ref_cu111_rec)):
                with self.subTest(method=method, formulation=form):
                    solv = self._base_solver_cfg(method, form, device="cpu")
                    res = kp.polar_scan(
                        self.cu111,
                        ke_eV=self.ke_eV,
                        theta_deg=self.theta_deg,
                        phi_deg=0.0,
                        solver_config=solv,
                    )
                    self.assertTrue(
                        np.all(np.isfinite(res.intensity)), f"{method}/{form} produced non-finite values"
                    )
                    rp, err = _pendry_and_nrmse(self.theta_deg, res.intensity, ref_res.intensity)
                    self.assertLess(rp, 1e-5, msg=f"{method}/{form} R_P={rp:.3e} >= 1e-5")
                    self.assertLess(err, 1e-4, msg=f"{method}/{form} NRMSE={err:.3e} >= 1e-4")

    def test_03_all_exact_solvers_cu001_and_taris_live(self) -> None:
        exact_methods = [
            "auto",
            "dense_lu",
            "sym_ldl",
            "cocg",
            "fgmres_p3_ord2",
            "fgmres_p2_core",
            "fgmres_tree",
            "bicgstab_tree",
            "fgmres_pmultigrid",
            "outward_sweep",
            "fgmres_sweep",
            "cbs",
            "renorm_series_omega",
        ]
        # Cu(001) forward
        for method in exact_methods:
            with self.subTest(cluster="cu001", method=method):
                solv = self._base_solver_cfg(method, "forward", device="cpu")
                res = kp.polar_scan(
                    self.cu001,
                    ke_eV=self.ke_eV,
                    theta_deg=self.theta_deg,
                    phi_deg=0.0,
                    solver_config=solv,
                )
                self.assertTrue(np.all(np.isfinite(res.intensity)))
                rp, err = _pendry_and_nrmse(self.theta_deg, res.intensity, self.ref_cu001_fwd.intensity)
                self.assertLess(rp, 1e-5, msg=f"cu001/{method} R_P={rp:.3e}")
                self.assertLess(err, 1e-4, msg=f"cu001/{method} NRMSE={err:.3e}")

        # SingleScattering smoke check
        ss = kp.polar_scan(
            self.cu001,
            ke_eV=self.ke_eV,
            theta_deg=self.theta_deg,
            phi_deg=0.0,
            solver_config=self._base_solver_cfg("single_scattering", "forward", device="cpu"),
        )
        self.assertTrue(np.all(np.isfinite(ss.intensity)))
        self.assertGreater(float(np.max(ss.intensity)), 0.0)

        # Live Taris v0.1.5 inputs
        if self.taris_pair is None:
            self.skipTest("Taris package not found")
        t_cl, t_res = self.taris_pair
        for method in exact_methods:
            for form, ref_res in (("forward", self.ref_taris_fwd), ("reciprocity", self.ref_taris_rec)):
                with self.subTest(cluster="taris_cu111", method=method, formulation=form):
                    solv = self._base_solver_cfg(method, form, device="cpu")
                    res = kp.polar_scan(
                        t_cl,
                        ke_eV=self.ke_eV,
                        theta_deg=self.theta_deg,
                        phi_deg=0.0,
                        solver_config=solv,
                        external_phases=t_res,
                    )
                    self.assertTrue(np.all(np.isfinite(res.intensity)))
                    rp, err = _pendry_and_nrmse(self.theta_deg, res.intensity, ref_res.intensity)
                    self.assertLess(rp, 1e-5, msg=f"taris/{method}/{form} R_P={rp:.3e}")
                    self.assertLess(err, 1e-4, msg=f"taris/{method}/{form} NRMSE={err:.3e}")

    def test_04_cuda_solvers_dense_lu_fp16_and_sym_ldl_gpu(self) -> None:
        if not self.has_cuda:
            self.skipTest("CUDA backend not available in this build")
        # Ensure N >= 128 on cu111
        n_dof = self.cu111.n_atoms * (self.cu111.l_max + 1) ** 2
        self.assertGreaterEqual(n_dof, 128)
        for method in ("dense_lu", "dense_lu_fp16", "sym_ldl"):
            with self.subTest(device="cuda", method=method):
                solv = self._base_solver_cfg(method, "forward", device="cuda")
                res = kp.polar_scan(
                    self.cu111,
                    ke_eV=self.ke_eV,
                    theta_deg=self.theta_deg,
                    phi_deg=0.0,
                    solver_config=solv,
                )
                self.assertTrue(np.all(np.isfinite(res.intensity)))
                rp, err = _pendry_and_nrmse(self.theta_deg, res.intensity, self.ref_cu111_fwd.intensity)
                self.assertLess(rp, 1e-5, msg=f"cuda/{method} R_P={rp:.3e}")
                self.assertLess(err, 1e-4, msg=f"cuda/{method} NRMSE={err:.3e}")

        # Also test SymLDL GPU on live Taris inputs if present
        if self.taris_pair is not None:
            t_cl, t_res = self.taris_pair
            solv = self._base_solver_cfg("sym_ldl", "forward", device="cuda")
            res = kp.polar_scan(
                t_cl,
                ke_eV=self.ke_eV,
                theta_deg=self.theta_deg,
                phi_deg=0.0,
                solver_config=solv,
                external_phases=t_res,
            )
            rp, err = _pendry_and_nrmse(self.theta_deg, res.intensity, self.ref_taris_fwd.intensity)
            self.assertLess(rp, 1e-5, msg=f"cuda/taris/sym_ldl R_P={rp:.3e}")
            self.assertLess(err, 1e-4, msg=f"cuda/taris/sym_ldl NRMSE={err:.3e}")

    def test_05_edgedp_extrap_modes_and_dag_orderings(self) -> None:
        # 1. Standard Cu(111) cluster at 150 eV: modes 0, 1, 2 (MPE), 3 (RRE)
        for mode in (0, 1, 2, 3):
            with self.subTest(solver="edgedp", extrap_mode=mode):
                prop = kp.PropagatorConfig(
                    mode="edgedp",
                    ra_nu=3,
                    max_scattering_order=6,
                    edgedp_extrap_mode=mode,
                    edgedp_wynn_pade=(mode == 1),
                )
                solv = kp.SolverConfig(formulation="forward", method="edgedp", device="cpu")
                res = kp.polar_scan(
                    self.cu111,
                    ke_eV=self.ke_eV,
                    theta_deg=self.theta_deg,
                    phi_deg=0.0,
                    propagator_config=prop,
                    solver_config=solv,
                )
                self.assertTrue(np.all(np.isfinite(res.intensity)), f"EdgeDP mode={mode} non-finite")
                self.assertGreater(float(np.max(res.intensity)), 0.0)

        # 2. Collinear forward-focusing chain at low KE (50 eV) where raw SE diverges / degrades
        chain = _make_collinear_chain(symbol="Pt", n_atoms=5, spacing_A=2.77, l_max=4, core_level="4f")
        ke_low = 50.0
        th_chain = np.linspace(0.0, 60.0, 25)
        ref_chain = kp.polar_scan(
            chain,
            ke_eV=ke_low,
            theta_deg=th_chain,
            phi_deg=0.0,
            solver_config=kp.SolverConfig(
                formulation="forward", method="dense_lu", device="cpu", precision="fp64"
            ),
        )
        raw_se = kp.polar_scan(
            chain,
            ke_eV=ke_low,
            theta_deg=th_chain,
            phi_deg=0.0,
            propagator_config=kp.PropagatorConfig(
                mode="edgedp", ra_nu=3, max_scattering_order=6, edgedp_extrap_mode=0
            ),
            solver_config=kp.SolverConfig(formulation="forward", method="edgedp", device="cpu"),
        )
        raw_err = (
            metrics.nrmse(raw_se.intensity, ref_chain.intensity)
            if np.all(np.isfinite(raw_se.intensity))
            else float("inf")
        )

        best_dag_err = float("inf")
        for dag_ord in (0, 1, 2, 3):
            with self.subTest(solver="edgedp_dag", dag_ordering=dag_ord):
                prop = kp.PropagatorConfig(
                    mode="edgedp",
                    ra_nu=3,
                    max_scattering_order=6,
                    edgedp_extrap_mode=2,
                )
                solv = kp.SolverConfig(
                    formulation="forward",
                    method="edgedp_dag",
                    device="cpu",
                    dag_ordering=dag_ord,
                    dag_symmetric_sgs=True,
                    dag_max_sweeps=12,
                )
                res = kp.polar_scan(
                    chain,
                    ke_eV=ke_low,
                    theta_deg=th_chain,
                    phi_deg=0.0,
                    propagator_config=prop,
                    solver_config=solv,
                )
                self.assertTrue(np.all(np.isfinite(res.intensity)), f"EdgeDP_DAG ord={dag_ord} non-finite")
                self.assertGreater(float(np.max(res.intensity)), 0.0)
                dag_err = metrics.nrmse(res.intensity, ref_chain.intensity)
                best_dag_err = min(best_dag_err, dag_err)

        # EdgeDP with MPE/RRE on the chain
        best_extrap_err = float("inf")
        for mode in (2, 3):
            with self.subTest(solver="edgedp_chain", extrap_mode=mode):
                prop = kp.PropagatorConfig(
                    mode="edgedp",
                    ra_nu=3,
                    max_scattering_order=8,
                    edgedp_extrap_mode=mode,
                )
                res = kp.polar_scan(
                    chain,
                    ke_eV=ke_low,
                    theta_deg=th_chain,
                    phi_deg=0.0,
                    propagator_config=prop,
                    solver_config=kp.SolverConfig(formulation="forward", method="edgedp", device="cpu"),
                )
                self.assertTrue(np.all(np.isfinite(res.intensity)), f"EdgeDP chain mode={mode} non-finite")
                best_extrap_err = min(best_extrap_err, metrics.nrmse(res.intensity, ref_chain.intensity))

        # Either raw SE is already very bad or extrapolated/DAG improves dramatically over raw SE
        self.assertTrue(
            best_dag_err < 1e-3 and best_dag_err < raw_err,
            msg=f"EdgeDP_DAG did not beat raw SE (raw={raw_err:.3e}, best_dag={best_dag_err:.3e})",
        )
        self.assertTrue(
            best_extrap_err < 1e-2 and best_extrap_err < raw_err,
            msg=f"EdgeDP MPE/RRE did not beat raw SE (raw={raw_err:.3e}, best_extrap={best_extrap_err:.3e})",
        )

    def test_06_r0_start_adaptive_tol_and_warm_start_energy_scan(self) -> None:
        # use_r0_start + adaptive_tol on FGMRES, CBS, BiCGSTAB_Tree
        for method in ("fgmres_p3_ord2", "cbs", "bicgstab_tree"):
            with self.subTest(method=method):
                solv = self._base_solver_cfg(method, "forward", device="cpu")
                solv.use_r0_start = True
                solv.adaptive_tol = True
                res = kp.polar_scan(
                    self.cu111,
                    ke_eV=self.ke_eV,
                    theta_deg=self.theta_deg,
                    phi_deg=0.0,
                    solver_config=solv,
                )
                self.assertTrue(np.all(np.isfinite(res.intensity)))
                rp, err = _pendry_and_nrmse(self.theta_deg, res.intensity, self.ref_cu111_fwd.intensity)
                # adaptive_tol relaxes tol gracefully while staying well within physical accuracy
                self.assertLess(rp, 1e-3, msg=f"{method} (r0_start+adaptive_tol) R_P={rp:.3e}")
                self.assertLess(err, 1e-2, msg=f"{method} (r0_start+adaptive_tol) NRMSE={err:.3e}")

        # warm_start_max_dE_eV energy scan (step=2 eV <= 5 eV vs step=10 eV > 5 eV)
        energies = np.array([140.0, 142.0, 144.0, 154.0, 156.0], dtype=np.float64)
        solv_ws = self._base_solver_cfg("fgmres_p3_ord2", "forward", device="cpu")
        solv_ws.warm_start = True
        solv_ws.warm_start_max_dE_eV = 5.0
        solv_ref = kp.SolverConfig(formulation="forward", method="dense_lu", device="cpu", precision="fp64")

        res_ws = kp.energy_scan(
            self.cu001, energies_eV=energies, theta_deg=20.0, phi_deg=0.0, solver_config=solv_ws
        )
        res_ref = kp.energy_scan(
            self.cu001, energies_eV=energies, theta_deg=20.0, phi_deg=0.0, solver_config=solv_ref
        )
        self.assertTrue(np.all(np.isfinite(res_ws.intensity)))
        self.assertLess(metrics.nrmse(res_ws.intensity, res_ref.intensity), 1e-4)

    def test_07_su2_taylor_displacement_clustering(self) -> None:
        rng = np.random.default_rng(42)
        base = kp.cu_001(radius=4.5, depth=4.0, emitter_depth_layers=1, l_max=4, core_level="3p")
        # Small thermal rattling (~0.008 A rms) so SU(2) Taylor clustering groups near-equivalent bonds
        pos_rattled = base.positions.copy()
        pos_rattled += rng.normal(0.0, 0.008, size=pos_rattled.shape)
        rattled = kp.Cluster(
            positions=pos_rattled,
            symbols=list(base.symbols),
            emitter=base.emitter,
            l_max=base.l_max,
            V0_eV=base.V0_eV,
            z_surf=base.z_surf,
            temperature_K=base.temperature_K,
        )
        solv = kp.SolverConfig(formulation="forward", method="dense_lu", device="cpu", precision="fp64")
        res_exact = kp.polar_scan(
            rattled,
            ke_eV=self.ke_eV,
            theta_deg=self.theta_deg,
            phi_deg=0.0,
            propagator_config=kp.PropagatorConfig(mode="pair_rtr", enable_su2_taylor_cluster=False),
            solver_config=solv,
        )
        res_su2 = kp.polar_scan(
            rattled,
            ke_eV=self.ke_eV,
            theta_deg=self.theta_deg,
            phi_deg=0.0,
            propagator_config=kp.PropagatorConfig(
                mode="pair_rtr", enable_su2_taylor_cluster=True, su2_taylor_tol=0.008
            ),
            solver_config=solv,
        )
        self.assertTrue(np.all(np.isfinite(res_su2.intensity)))
        rp, err = _pendry_and_nrmse(self.theta_deg, res_su2.intensity, res_exact.intensity)
        self.assertLess(rp, 1e-3, msg=f"SU(2) Taylor clustering R_P={rp:.3e} >= 1e-3")
        # If unique bond counts are exposed in timings telemetry, assert compression
        t_ex = res_exact.timings[0] if res_exact.timings else {}
        t_su = res_su2.timings[0] if res_su2.timings else {}
        for key in ("n_unique_bonds", "unique_bonds", "rtr_unique_bonds"):
            if key in t_ex and key in t_su and t_ex[key] > 0:
                self.assertLessEqual(t_su[key], t_ex[key])

    def test_08_adjoint_gradients_vs_finite_difference(self) -> None:
        # 5-atom non-collinear Cu cluster (all 3*N = 15 position derivatives checked)
        pos = np.array(
            [
                [0.0, 0.0, -2.10],
                [1.80, 0.25, 0.00],
                [-1.70, 0.30, 0.05],
                [0.15, 1.85, -0.10],
                [-0.20, -1.75, -0.05],
            ],
            dtype=np.float64,
        )
        cl = kp.Cluster(
            positions=pos,
            symbols=["Cu"] * 5,
            emitter_index=0,
            core_level="3p",
            l_max=4,
            V0_eV=10.0,
            z_surf=1.5,
            temperature_K=300.0,
        )
        ke = 150.0
        th = np.array([10.0, 28.0, 46.0, 62.0], dtype=np.float64)
        ph = np.array([0.0, 35.0, 120.0, 240.0], dtype=np.float64)
        pot_cfg = kp.PotentialConfig(l_max=4)
        solv_cfg = kp.SolverConfig(
            formulation="forward",
            method="dense_lu",
            device="cpu",
            precision="fp64",
            thermal_tmatrix=True,
            refinement_tol=1e-13,
        )
        prop_cfg = kp.PropagatorConfig(mode="pair_rtr", precision="fp64")
        post_cfg = kp.PostConfig(barrier_model="sharp_snell", apply_snell_jacobian=True)

        # Precompute fixed tmat so FD differentiates geometry only (matching adjoint)
        pot_data = kp.compute_potential(cl, potential_config=pot_cfg)
        phases = kp.compute_phase_shifts(cl, pot_data, [ke], potential_config=pot_cfg)
        tmat = kp.compute_tmatrix(phases, cl, thermal_enabled=True, potential_config=pot_cfg)

        def _make_cluster(p: np.ndarray) -> kp.Cluster:
            return kp.Cluster(
                positions=p,
                symbols=list(cl.symbols),
                emitter=cl.emitter,
                l_max=cl.l_max,
                V0_eV=cl.V0_eV,
                z_surf=cl.z_surf,
                temperature_K=cl.temperature_K,
            )

        def _eval_loss(
            p: np.ndarray,
            target: Optional[np.ndarray],
            weights: Optional[np.ndarray],
        ) -> float:
            res = kp.simulate(
                _make_cluster(p),
                energies_eV=[ke],
                theta_deg=th,
                phi_deg=ph,
                solver_config=solv_cfg,
                propagator_config=prop_cfg,
                post_config=post_cfg,
                external_phases=phases,
            )
            inten = np.asarray(res.intensity, dtype=np.float64).ravel()
            if target is None:
                return float(np.sum(inten))
            w = np.ones_like(inten) if weights is None else np.asarray(weights, dtype=np.float64).ravel()
            return float(0.5 * np.sum(w * (inten - target) ** 2))

        h = 1e-4

        # Case A: target_intensity=None => loss = sum(I)
        adj_a = kp.compute_adjoint_gradients(
            cl,
            energies_eV=[ke],
            theta_deg=th,
            phi_deg=ph,
            potential_config=pot_cfg,
            propagator_config=prop_cfg,
            solver_config=solv_cfg,
            post_config=post_cfg,
            target_intensity=None,
            tmat=tmat,
        )
        grad_a = np.asarray(adj_a["grad_R"], dtype=np.float64)
        self.assertEqual(grad_a.shape, pos.shape)
        self.assertTrue(np.all(np.isfinite(grad_a)))
        fd_a = np.zeros_like(pos)
        for a in range(pos.shape[0]):
            for k in range(3):
                pp = pos.copy()
                pm = pos.copy()
                pp[a, k] += h
                pm[a, k] -= h
                fd_a[a, k] = (_eval_loss(pp, None, None) - _eval_loss(pm, None, None)) / (2.0 * h)
        rel_a = float(np.linalg.norm(grad_a - fd_a) / max(np.linalg.norm(fd_a), 1e-30))
        self.assertLess(rel_a, 1e-4, msg=f"Adjoint sum(I) rel err = {rel_a:.3e}\nadj={grad_a}\nfd={fd_a}")

        # Case B: weighted MSE loss = 0.5 * sum w * (I - target)^2
        i0 = np.asarray(adj_a["intensity"], dtype=np.float64).ravel()
        target = i0 * np.array([1.15, 0.85, 1.05, 0.90], dtype=np.float64)
        weights = np.array([2.0, 0.5, 1.5, 3.0], dtype=np.float64)
        adj_b = kp.compute_adjoint_gradients(
            cl,
            energies_eV=[ke],
            theta_deg=th,
            phi_deg=ph,
            potential_config=pot_cfg,
            propagator_config=prop_cfg,
            solver_config=solv_cfg,
            post_config=post_cfg,
            target_intensity=target,
            weights=weights,
            tmat=tmat,
        )
        grad_b = np.asarray(adj_b["grad_R"], dtype=np.float64)
        self.assertEqual(grad_b.shape, pos.shape)
        self.assertTrue(np.all(np.isfinite(grad_b)))
        fd_b = np.zeros_like(pos)
        for a in range(pos.shape[0]):
            for k in range(3):
                pp = pos.copy()
                pm = pos.copy()
                pp[a, k] += h
                pm[a, k] -= h
                fd_b[a, k] = (_eval_loss(pp, target, weights) - _eval_loss(pm, target, weights)) / (2.0 * h)
        rel_b = float(np.linalg.norm(grad_b - fd_b) / max(np.linalg.norm(fd_b), 1e-30))
        self.assertLess(
            rel_b, 1e-4, msg=f"Adjoint weighted MSE rel err = {rel_b:.3e}\nadj={grad_b}\nfd={fd_b}"
        )

        # Also test live Taris external_phases pass-through in compute_adjoint_gradients wrapper
        if self.taris_pair is not None:
            t_cl, t_res = self.taris_pair
            adj_t = kp.compute_adjoint_gradients(
                t_cl,
                energies_eV=[self.ke_eV],
                theta_deg=th,
                phi_deg=ph,
                solver_config=kp.SolverConfig(formulation="forward", method="dense_lu", device="cpu"),
                external_phases=t_res,
            )
            self.assertEqual(np.asarray(adj_t["grad_R"]).shape, (t_cl.n_atoms, 3))
            self.assertTrue(np.all(np.isfinite(adj_t["grad_R"])))

    def test_09_v013_p0_solver_and_telemetry_contracts(self) -> None:
        """Verify v0.1.3 P0 fixes: EdgeDP_DAG modes, Sweep max_col_iters, total_ms,
        Auto router (never CBS @ 35 eV), DenseLU_FP16 CPU honesty, and COCG multi-E warm-start."""
        # 1. EdgeDP_DAG mode count formula: n_k = (nu - |mu|) / 2 + 1 => 10 modes for nu = 3
        nu = 3
        ra_modes = sum((nu - abs(mu)) // 2 + 1 for mu in range(-nu, nu + 1))
        self.assertEqual(ra_modes, 10)
        res_dag = kp.polar_scan(
            self.cu111,
            ke_eV=self.ke_eV,
            theta_deg=self.theta_deg,
            phi_deg=0.0,
            propagator_config=kp.PropagatorConfig(
                mode="edgedp", ra_nu=nu, max_scattering_order=6, edgedp_extrap_mode=2
            ),
            solver_config=kp.SolverConfig(
                formulation="forward", method="edgedp_dag", device="cpu", dag_ordering=1
            ),
        )
        self.assertTrue(np.all(np.isfinite(res_dag.intensity)))
        self.assertGreater(float(np.max(res_dag.intensity)), 0.0)

        # 2. FGMRES_Sweep reports max_col_iters (not summed across all q_rhs columns)
        res_sw = kp.polar_scan(
            self.cu111,
            ke_eV=self.ke_eV,
            theta_deg=self.theta_deg,
            phi_deg=0.0,
            solver_config=self._base_solver_cfg("fgmres_sweep", "forward", device="cpu"),
        )
        self.assertTrue(np.all(np.isfinite(res_sw.intensity)))
        self.assertGreaterEqual(int(res_sw.iterations), 1)
        self.assertLessEqual(
            int(res_sw.iterations), 15, msg=f"Sweep iterations={res_sw.iterations} looks summed across cols"
        )

        # 3. total_ms >= preconditioner_ms and SimulationResult exposes v0.1.3 telemetry
        res_p3 = kp.polar_scan(
            self.cu111,
            ke_eV=self.ke_eV,
            theta_deg=self.theta_deg,
            phi_deg=0.0,
            solver_config=self._base_solver_cfg("fgmres_p3_ord2", "forward", device="cpu"),
        )
        pre_ms = float(res_p3.preconditioner_ms)
        self.assertGreaterEqual(float(res_p3.total_ms) + 1e-6, pre_ms)
        for prop_name in (
            "preconditioner_ms",
            "propagator_build_ms",
            "fmm_build_ms",
            "post_ms",
            "final_rel_residual",
            "estimated_spectral_radius",
            "simd_isa_used",
            "requested_method",
            "device_used",
            "precision_used",
            "fallback_reason",
        ):
            self.assertTrue(hasattr(res_p3, prop_name), f"SimulationResult missing property {prop_name}")

        # 4. Auto picks FGMRES_P3_Ord2 and never CBS at 35 eV
        res_auto_35 = kp.polar_scan(
            self.cu111,
            ke_eV=35.0,
            theta_deg=self.theta_deg,
            phi_deg=0.0,
            solver_config=kp.SolverConfig(formulation="forward", method="auto", device="cpu", tol=1e-6),
        )
        self.assertEqual(res_auto_35.method_used, "FGMRES_P3_Ord2")
        self.assertNotIn("CBS", str(res_auto_35.method_used).upper())

        # 5. DenseLU_FP16 CPU reports honest FP32_IR precision & fallback_reason
        res_fp16_cpu = kp.polar_scan(
            self.cu111,
            ke_eV=self.ke_eV,
            theta_deg=self.theta_deg,
            phi_deg=0.0,
            solver_config=self._base_solver_cfg("dense_lu_fp16", "forward", device="cpu"),
        )
        self.assertEqual(res_fp16_cpu.precision_used, "FP32_IR")
        self.assertEqual(res_fp16_cpu.fallback_reason, "no_cpu_fp16_lu")

        # 6. COCG multi-energy warm-start scan on Cu(111) converges across ie=0..5
        energies = np.array([120.0, 128.0, 136.0, 144.0, 152.0, 160.0], dtype=np.float64)
        solv_cocg = self._base_solver_cfg("cocg", "forward", device="cpu")
        solv_cocg.warm_start = True
        solv_ref = kp.SolverConfig(formulation="forward", method="dense_lu", device="cpu", precision="fp64")
        res_cocg = kp.energy_scan(
            self.cu111, energies_eV=energies, theta_deg=20.0, phi_deg=0.0, solver_config=solv_cocg
        )
        res_ref = kp.energy_scan(
            self.cu111, energies_eV=energies, theta_deg=20.0, phi_deg=0.0, solver_config=solv_ref
        )
        self.assertTrue(np.all(np.isfinite(res_cocg.intensity)))
        rp_cocg = metrics.pendry_rp(
            energies, res_cocg.intensity, res_ref.intensity, axis="energy", grid="native"
        )
        self.assertLess(rp_cocg, 1e-4, msg=f"COCG multi-E warm-start R_P={rp_cocg:.3e}")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
