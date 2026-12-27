"""C17/C23 public ABI, cleanroom audit, DAG cycle break, binding sunsetting, and GPU Taris bridge tests for korringa v0.2.1."""

from __future__ import annotations

import ctypes
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unittest

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_DIR = _REPO_ROOT / "python"
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import korringa as kp
from korringa import metrics
from korringa.config import KORRINGA_CONFIG_SCHEMA, KorringaConfig

_FORBIDDEN_LEGACY = "".join(("velox", "ped"))

KORRINGA_STATUS_OK = 0
KORRINGA_STATUS_INVALID_ARGUMENT = 1
KORRINGA_STATUS_NULL_POINTER = 2
KORRINGA_STATUS_BAD_STRUCT_SIZE = 3
KORRINGA_STATUS_NOT_SUPPORTED = 4
KORRINGA_STATUS_RUNTIME_ERROR = 5
KORRINGA_STATUS_DEVICE_MISMATCH = 92

KORRINGA_DIRTY_NONE = 0
KORRINGA_DIRTY_POSITIONS = 1 << 0
KORRINGA_DIRTY_TMATRIX = 1 << 1
KORRINGA_DIRTY_PROPAGATOR = 1 << 2
KORRINGA_DIRTY_ALL = 0xFF


class KorringaSolverOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("method_id", ctypes.c_int32),
        ("formulation_id", ctypes.c_int32),
        ("precision_id", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
        ("max_iters", ctypes.c_int32),
        ("tol", ctypes.c_double),
        ("use_dwr_bound", ctypes.c_int32),
        ("enable_reflection_symmetry", ctypes.c_int32),
    ]


class KorringaClusterDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("n_atoms", ctypes.c_size_t),
        ("positions_angstrom", ctypes.POINTER(ctypes.c_double)),
        ("atomic_numbers", ctypes.POINTER(ctypes.c_int32)),
        ("emitter_index", ctypes.c_int32),
        ("l_max", ctypes.c_int32),
        ("v0_eV", ctypes.c_double),
        ("temperature_K", ctypes.c_double),
        ("core_n0", ctypes.c_int32),
        ("core_l0", ctypes.c_int32),
    ]


class KorringaDeviceTmatrixView(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("device_id", ctypes.c_int32),
        ("n_energies", ctypes.c_int32),
        ("n_proto", ctypes.c_int32),
        ("n_lmax_stride", ctypes.c_int32),
        ("d_k_eff", ctypes.c_void_p),
        ("d_t_plus", ctypes.c_void_p),
        ("d_t_minus", ctypes.c_void_p),
        ("d_lmax_used", ctypes.c_void_p),
        ("d_atom_to_proto", ctypes.c_void_p),
        ("imfp_A", ctypes.c_double),
        ("v0_eV", ctypes.c_double),
    ]


class KorringaScanResult(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("n_points", ctypes.c_size_t),
        ("intensity", ctypes.POINTER(ctypes.c_double)),
        ("iterations", ctypes.c_int32),
        ("final_rel_residual", ctypes.c_double),
        ("method_used_code", ctypes.c_int32),
        ("device_used_code", ctypes.c_int32),
        ("solve_ms", ctypes.c_double),
    ]


def _find_libkorringa() -> Path | None:
    candidates = [
        _REPO_ROOT / "build" / "cuda-release" / "libkorringa.so",
        _REPO_ROOT / "build" / "cpu-release" / "libkorringa.so",
        _REPO_ROOT / "build" / "libkorringa.so",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def _load_c_abi() -> tuple[ctypes.CDLL, Path] | None:
    lib_path = _find_libkorringa()
    if lib_path is None:
        return None
    lib = ctypes.CDLL(str(lib_path))

    lib.korringa_abi_version.argtypes = []
    lib.korringa_abi_version.restype = ctypes.c_uint32

    lib.korringa_version_string.argtypes = []
    lib.korringa_version_string.restype = ctypes.c_char_p

    lib.korringa_last_error.argtypes = []
    lib.korringa_last_error.restype = ctypes.c_char_p

    lib.korringa_active_device_id.argtypes = []
    lib.korringa_active_device_id.restype = ctypes.c_int32

    lib.korringa_trim_workspace_pool.argtypes = []
    lib.korringa_trim_workspace_pool.restype = None

    lib.korringa_context_create.argtypes = [
        ctypes.POINTER(KorringaClusterDesc),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.korringa_context_create.restype = ctypes.c_int

    lib.korringa_context_destroy.argtypes = [ctypes.c_void_p]
    lib.korringa_context_destroy.restype = None

    lib.korringa_context_update_positions.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.korringa_context_update_positions.restype = ctypes.c_int

    lib.korringa_context_dirty_mask.argtypes = [ctypes.c_void_p]
    lib.korringa_context_dirty_mask.restype = ctypes.c_uint32

    lib.korringa_context_validate_device_tmat.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(KorringaDeviceTmatrixView),
    ]
    lib.korringa_context_validate_device_tmat.restype = ctypes.c_int

    lib.korringa_context_run_polar_scan.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(KorringaSolverOptions),
        ctypes.POINTER(KorringaScanResult),
    ]
    lib.korringa_context_run_polar_scan.restype = ctypes.c_int

    lib.korringa_context_run_device_scan.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(KorringaDeviceTmatrixView),
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(KorringaSolverOptions),
        ctypes.POINTER(KorringaScanResult),
    ]
    lib.korringa_context_run_device_scan.restype = ctypes.c_int

    lib.korringa_scan_result_free.argtypes = [ctypes.POINTER(KorringaScanResult)]
    lib.korringa_scan_result_free.restype = None

    return lib, lib_path


def _find_taris_python() -> Path | None:
    env_p = os.environ.get("TARIS_PYTHON")
    if env_p:
        p = Path(env_p)
        if p.is_dir():
            return p
    if importlib.util.find_spec("taris") is not None:
        return Path("")
    default_p = Path(__file__).resolve().parents[1] / "extern" / "taris" / "python"
    if default_p.is_dir():
        return default_p
    return None


def _cuda_available() -> bool:
    if not kp.is_compiled():
        return False
    try:
        return bool(kp.gpu_info().get("cuda_available", False))
    except Exception:
        return False


class TestCleanroomDagAndBindingMetadataV021(unittest.TestCase):
    def test_check_cleanroom_audit_libs_exits_zero(self) -> None:
        script = _REPO_ROOT / "scripts" / "check_cleanroom.py"
        self.assertTrue(script.is_file(), f"Missing {script}")
        cmd = [sys.executable, str(script), "--audit-libs"]
        proc = subprocess.run(cmd, cwd=str(_REPO_ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        payload = json.loads(proc.stdout)
        self.assertTrue(payload.get("passed"), msg=proc.stdout)

    def test_propagator_cpp_dag_cycle_broken(self) -> None:
        prop_cpp = _REPO_ROOT / "src" / "core" / "propagator.cpp"
        self.assertTrue(prop_cpp.is_file())
        raw = prop_cpp.read_text(encoding="utf-8")
        stripped = re.sub(r"/\*.*?\*/", "", raw, flags=re.DOTALL)
        for lineno, line in enumerate(stripped.splitlines(), start=1):
            code = line.split("//", 1)[0]
            self.assertNotRegex(
                code,
                r'^\s*#\s*include\s*[<"]korringa/(solvers_ext|solver)\.hpp[>"]',
                msg=f"Circular include still present at propagator.cpp:{lineno}: {code.strip()}",
            )

    def test_pybind_capi_sunsetting_notice_and_binding_metadata(self) -> None:
        pybind_cpp = _REPO_ROOT / "src" / "python" / "pybind_capi.cpp"
        nanobind_cpp = _REPO_ROOT / "src" / "python" / "bindings_nanobind.cpp"
        pybind_txt = pybind_cpp.read_text(encoding="utf-8")
        nanobind_txt = nanobind_cpp.read_text(encoding="utf-8")

        self.assertIn("LEGACY / SUNSETTING NOTICE", pybind_txt)
        self.assertIn("deprecated", pybind_txt.lower())
        self.assertIn("nanobind", pybind_txt)
        for src_txt in (pybind_txt, nanobind_txt):
            self.assertIn("_BINDING_BACKEND", src_txt)
            self.assertIn("_PYBIND_CAPI_DEPRECATED", src_txt)
            self.assertIn("abi_version", src_txt)
            self.assertIn("DEVICE_MISMATCH_STATUS", src_txt)

        if kp.is_compiled():
            ext = kp._require_extension()
            self.assertIn(ext._BINDING_BACKEND, ("nanobind", "pybind_capi_legacy"))
            self.assertIs(ext._PYBIND_CAPI_DEPRECATED, True)
            self.assertEqual(ext.abi_version(), 1)
            self.assertEqual(ext.DEVICE_MISMATCH_STATUS, 92)

    def test_import_korringa_numpy_only_zero_legacy_and_v021_schema(self) -> None:
        code = (
            f"import sys; sys.path.insert(0, {str(_PY_DIR)!r}); "
            "import korringa as kp; "
            "forbidden = [m for m in ('scipy', 'ase', 'h5py', 'matplotlib', 'nanobind', "
            "'torch', 'jax', 'lmfit', 'cma', 'pymatgen', 'taris') if m in sys.modules]; "
            "assert not forbidden, f'Forbidden modules imported on import korringa: {forbidden}'; "
            "assert 'numpy' in sys.modules"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

        cmake_txt = (_REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        m_ver = re.search(r"project\s*\(\s*korringa\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)", cmake_txt)
        assert m_ver is not None
        cmake_ver = m_ver.group(1)
        self.assertEqual(kp.__version__, cmake_ver)
        self.assertEqual(KORRINGA_CONFIG_SCHEMA, f"korringa.config/v{cmake_ver}")
        self.assertEqual(
            KorringaConfig.from_dict({"schema_version": "korringa.config/v0.2.0"}).schema_version,
            "korringa.config/v0.2.0",
        )
        self.assertEqual(
            KorringaConfig.from_dict({"schema_version": "korringa.config/v0.2.1"}).schema_version,
            "korringa.config/v0.2.1",
        )

        scan_globs = (
            list((_REPO_ROOT / "python").rglob("*.py"))
            + list((_REPO_ROOT / "src").rglob("*"))
            + list((_REPO_ROOT / "include").rglob("*"))
            + list((_REPO_ROOT / "scripts").rglob("*.py"))
            + list((_REPO_ROOT / "tests").rglob("*.py"))
            + list((_REPO_ROOT / "tests").rglob("*.c"))
            + list((_REPO_ROOT / "tests" / "cpp").rglob("*"))
        )
        hits: list[str] = []
        for p in scan_globs:
            if not p.is_file():
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if _FORBIDDEN_LEGACY in txt.lower():
                hits.append(str(p.relative_to(_REPO_ROOT)))
        self.assertEqual(hits, [], msg=f"Forbidden legacy token found in: {hits}")


class TestCAbiCtypesV021(unittest.TestCase):
    def test_c_abi_lifecycle_struct_size_dirty_mask_and_polar_scan(self) -> None:
        loaded = _load_c_abi()
        if loaded is None:
            self.skipTest("libkorringa.so not built yet in build/{cuda,cpu}-release")
        lib, _ = loaded

        self.assertEqual(lib.korringa_abi_version(), 1)
        self.assertEqual(lib.korringa_version_string(), kp.__version__.encode("utf-8"))

        # Null safety checks
        lib.korringa_context_destroy(None)
        lib.korringa_scan_result_free(None)

        cl = kp.cu_111(
            radius=3.2,
            depth=3.5,
            core_level="3p",
            l_max=4,
            emitter_depth_layers=1,
            V0_eV=10.5,
            temperature_K=300.0,
        )
        pos = np.ascontiguousarray(cl.positions, dtype=np.float64)
        z_nums = np.ascontiguousarray(cl.z_atomic, dtype=np.int32)
        cl.z_surf = float(np.max(pos[:, 2]))

        desc = KorringaClusterDesc()
        desc.n_atoms = pos.shape[0]
        desc.positions_angstrom = pos.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        desc.atomic_numbers = z_nums.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        desc.emitter_index = int(cl.emitter_index)
        desc.l_max = int(cl.l_max)
        desc.v0_eV = float(cl.V0_eV)
        desc.temperature_K = float(cl.temperature_K)
        desc.core_n0 = 3
        desc.core_l0 = 1

        ctx = ctypes.c_void_p(None)

        # Invalid struct_size = 0 -> BAD_STRUCT_SIZE (3)
        desc.struct_size = 0
        self.assertEqual(
            lib.korringa_context_create(ctypes.byref(desc), ctypes.byref(ctx)),
            KORRINGA_STATUS_BAD_STRUCT_SIZE,
        )
        self.assertIsNone(ctx.value)

        # Oversized struct_size = 4096 -> BAD_STRUCT_SIZE (3)
        desc.struct_size = 4096
        self.assertEqual(
            lib.korringa_context_create(ctypes.byref(desc), ctypes.byref(ctx)),
            KORRINGA_STATUS_BAD_STRUCT_SIZE,
        )
        self.assertIsNone(ctx.value)

        # Valid struct_size -> OK (0)
        desc.struct_size = ctypes.sizeof(KorringaClusterDesc)
        self.assertEqual(
            lib.korringa_context_create(ctypes.byref(desc), ctypes.byref(ctx)),
            KORRINGA_STATUS_OK,
        )
        self.assertIsNotNone(ctx.value)

        try:
            self.assertEqual(lib.korringa_context_dirty_mask(ctx), KORRINGA_DIRTY_ALL)

            # Polar scan matching korringa.polar_scan
            theta = np.ascontiguousarray([0.0, 20.0, 40.0, 60.0], dtype=np.float64)
            phi = np.zeros_like(theta)

            opts = KorringaSolverOptions()
            opts.struct_size = ctypes.sizeof(KorringaSolverOptions)
            opts.method_id = 0  # Auto
            opts.formulation_id = 0  # Auto
            opts.precision_id = 0  # FP64
            opts.device_id = 1  # CPU
            opts.max_iters = 200
            opts.tol = 1e-6

            res = KorringaScanResult()
            res.struct_size = ctypes.sizeof(KorringaScanResult)
            st = lib.korringa_context_run_polar_scan(
                ctx,
                150.0,
                theta.size,
                theta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                phi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.byref(opts),
                ctypes.byref(res),
            )
            self.assertEqual(st, KORRINGA_STATUS_OK, msg=str(lib.korringa_last_error()))
            self.assertEqual(res.n_points, theta.size)
            self.assertTrue(bool(res.intensity))
            c_inten = np.ctypeslib.as_array(res.intensity, shape=(res.n_points,)).copy()
            self.assertTrue(np.all(np.isfinite(c_inten)))
            self.assertTrue(np.all(c_inten > 0.0))
            self.assertEqual(lib.korringa_context_dirty_mask(ctx), KORRINGA_DIRTY_NONE)

            lib.korringa_scan_result_free(ctypes.byref(res))
            self.assertEqual(res.n_points, 0)
            self.assertFalse(bool(res.intensity))

            if kp.is_compiled():
                py_res = kp.polar_scan(
                    cl,
                    ke_eV=150.0,
                    theta_deg=theta,
                    phi_deg=0.0,
                    device="cpu",
                    solver_config=kp.SolverConfig(precision="fp64", tol=1e-6, device="cpu"),
                    post_config=kp.PostConfig(device="cpu"),
                )
                np.testing.assert_allclose(c_inten, py_res.intensity, rtol=1e-6, atol=1e-12)

            # Position update sets KORRINGA_DIRTY_POSITIONS | KORRINGA_DIRTY_PROPAGATOR
            moved = np.ascontiguousarray(pos.copy(), dtype=np.float64)
            moved[-1, 2] -= 0.05
            self.assertEqual(
                lib.korringa_context_update_positions(
                    ctx,
                    moved.shape[0],
                    moved.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ),
                KORRINGA_STATUS_OK,
            )
            dirty = lib.korringa_context_dirty_mask(ctx)
            expected_dirty = KORRINGA_DIRTY_POSITIONS | KORRINGA_DIRTY_PROPAGATOR
            self.assertEqual(dirty & expected_dirty, expected_dirty)

            # Device ID mismatch returns 92 (KORRINGA_STATUS_DEVICE_MISMATCH)
            dev_view = KorringaDeviceTmatrixView()
            dev_view.struct_size = ctypes.sizeof(KorringaDeviceTmatrixView)
            dev_view.device_id = 999
            dev_view.n_energies = 1
            dev_view.n_proto = 1
            dev_view.n_lmax_stride = 5
            dev_view.imfp_A = 6.5
            dev_view.v0_eV = 10.5
            self.assertEqual(
                lib.korringa_context_validate_device_tmat(ctx, ctypes.byref(dev_view)),
                KORRINGA_STATUS_DEVICE_MISMATCH,
            )
        finally:
            lib.korringa_context_destroy(ctx)

    def test_taris_zero_copy_gpu_device_scan_if_available(self) -> None:
        loaded = _load_c_abi()
        if loaded is None:
            self.skipTest("libkorringa.so not built yet")
        lib, _ = loaded

        if not _cuda_available():
            self.skipTest("CUDA GPU not available in korringa")

        taris_py = _find_taris_python()
        if taris_py is None:
            self.skipTest("Taris python path not found (set TARIS_PYTHON)")

        added = bool(str(taris_py)) and str(taris_py) not in sys.path
        if added:
            sys.path.insert(0, str(taris_py))
        try:
            import taris  # type: ignore[import-not-found]

            if not taris.gpu_available():
                self.skipTest("Taris GPU backend not available")

            cl = kp.cu_111(
                radius=3.0,
                depth=2.5,
                core_level="1s",
                l_max=4,
                emitter_depth_layers=1,
                V0_eV=10.0,
                temperature_K=0.0,
            )
            calc = taris.Calculator(
                spectroscopy="PED",
                xc="hl",
                relativity="sr",
                lmax_mode="imposed",
                imposed_lmax=4,
                backend="gpu",
            )
            t_res = calc.calculate(cl.to_taris(), kinetic_energy=[150.0], level="1s")
            if not hasattr(t_res.tmatrix, "device_ptrs"):
                self.skipTest("Taris build does not expose tmatrix.device_ptrs()")
            ptrs = t_res.tmatrix.device_ptrs()
            if not ptrs.get("d_k_eff") or not ptrs.get("d_t_plus"):
                self.skipTest("Taris device_ptrs() returned null device pointers")

            pos = np.ascontiguousarray(cl.positions, dtype=np.float64)
            z_nums = np.ascontiguousarray(cl.z_atomic, dtype=np.int32)
            cl.z_surf = float(np.max(pos[:, 2]))

            desc = KorringaClusterDesc()
            desc.struct_size = ctypes.sizeof(KorringaClusterDesc)
            desc.n_atoms = pos.shape[0]
            desc.positions_angstrom = pos.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            desc.atomic_numbers = z_nums.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            desc.emitter_index = int(cl.emitter_index)
            desc.l_max = int(cl.l_max)
            desc.v0_eV = float(t_res.tmatrix.v0_snell_ev[0])
            desc.temperature_K = 0.0
            desc.core_n0 = 1
            desc.core_l0 = 0

            ctx = ctypes.c_void_p(None)
            self.assertEqual(
                lib.korringa_context_create(ctypes.byref(desc), ctypes.byref(ctx)),
                KORRINGA_STATUS_OK,
            )
            try:
                theta = np.ascontiguousarray([0.0, 20.0, 40.0, 60.0], dtype=np.float64)
                phi = np.zeros_like(theta)

                opts = KorringaSolverOptions()
                opts.struct_size = ctypes.sizeof(KorringaSolverOptions)
                opts.method_id = 0
                opts.formulation_id = 0
                opts.precision_id = 0  # FP64
                opts.device_id = 2  # GPU
                opts.max_iters = 200
                opts.tol = 1e-8

                view = KorringaDeviceTmatrixView()
                view.struct_size = ctypes.sizeof(KorringaDeviceTmatrixView)
                view.device_id = 999
                view.n_energies = int(ptrs["n_energies"])
                view.n_proto = int(ptrs["n_prototypes"])
                view.n_lmax_stride = int(ptrs["stride"])
                view.d_k_eff = ctypes.c_void_p(int(ptrs["d_k_eff"]))
                view.d_t_plus = ctypes.c_void_p(int(ptrs["d_t_plus"]))
                view.d_t_minus = ctypes.c_void_p(int(ptrs.get("d_t_minus") or ptrs["d_t_plus"]))
                view.d_lmax_used = ctypes.c_void_p(int(ptrs.get("d_lmax_used") or 0))
                view.d_atom_to_proto = ctypes.c_void_p(int(ptrs.get("d_atom_to_proto") or 0))
                view.imfp_A = float(t_res.tmatrix.imfp_angstrom[0])
                view.v0_eV = float(t_res.tmatrix.v0_snell_ev[0])

                res_bad = KorringaScanResult()
                res_bad.struct_size = ctypes.sizeof(KorringaScanResult)
                self.assertEqual(
                    lib.korringa_context_run_device_scan(
                        ctx,
                        ctypes.byref(view),
                        0,
                        150.0,
                        theta.size,
                        theta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        phi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        ctypes.byref(opts),
                        ctypes.byref(res_bad),
                    ),
                    KORRINGA_STATUS_DEVICE_MISMATCH,
                )

                view.device_id = int(ptrs["device_id"])
                self.assertEqual(
                    lib.korringa_context_validate_device_tmat(ctx, ctypes.byref(view)),
                    KORRINGA_STATUS_OK,
                    msg=str(lib.korringa_last_error()),
                )

                res = KorringaScanResult()
                res.struct_size = ctypes.sizeof(KorringaScanResult)
                st = lib.korringa_context_run_device_scan(
                    ctx,
                    ctypes.byref(view),
                    0,
                    150.0,
                    theta.size,
                    theta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    phi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.byref(opts),
                    ctypes.byref(res),
                )
                self.assertEqual(st, KORRINGA_STATUS_OK, msg=str(lib.korringa_last_error()))
                dev_inten = np.ctypeslib.as_array(res.intensity, shape=(res.n_points,)).copy()
                lib.korringa_scan_result_free(ctypes.byref(res))

                self.assertTrue(np.all(np.isfinite(dev_inten)))
                self.assertTrue(np.all(dev_inten > 0.0))

                cl_host, pt_host = kp.from_taris((cl, t_res))
                cl_host.z_surf = float(np.max(cl_host.positions[:, 2]))

                # Scale-invariant Pendry R-factor vs raw from_taris() + polar_scan
                py_raw = kp.polar_scan(
                    cl_host,
                    ke_eV=150.0,
                    theta_deg=theta,
                    phi_deg=0.0,
                    external_phases=pt_host,
                    device="cpu",
                    solver_config=kp.SolverConfig(
                        precision="fp64", thermal_tmatrix=False, tol=1e-8, device="cpu"
                    ),
                    post_config=kp.PostConfig(device="cpu"),
                )
                rp = metrics.pendry_r_factor(theta, dev_inten, py_raw.intensity, vi=10.0)
                self.assertLess(rp, 1e-5, msg=f"Device scan vs host from_taris R_P={rp}")

                # Exact unit-dipole parity matching c_api.cpp radial_dipole = 1.0
                # (rtol=5e-3 accounts for c_api.cpp eval_post_forward using non-relativistic
                # compute_k_tilde while Taris device_ptrs uses scalar-relativistic k_eff).
                pt_unit = dict(pt_host)
                pt_unit["radial_dipole_plus"] = np.ones_like(pt_host["radial_dipole_plus"])
                pt_unit["radial_dipole_minus"] = np.ones_like(pt_host["radial_dipole_minus"])
                py_unit = kp.polar_scan(
                    cl_host,
                    ke_eV=150.0,
                    theta_deg=theta,
                    phi_deg=0.0,
                    external_phases=pt_unit,
                    device="cpu",
                    solver_config=kp.SolverConfig(
                        precision="fp64", thermal_tmatrix=False, tol=1e-8, device="cpu"
                    ),
                    post_config=kp.PostConfig(device="cpu"),
                )
                np.testing.assert_allclose(dev_inten, py_unit.intensity, rtol=5e-3, atol=1e-10)
            finally:
                lib.korringa_context_destroy(ctx)
        finally:
            if added and str(taris_py) in sys.path:
                sys.path.remove(str(taris_py))


class TestGate2RegressionV021(unittest.TestCase):
    def test_libkorringa_exports_only_c_abi_symbols(self) -> None:
        nm_bin = shutil.which("nm")
        if nm_bin is None:
            self.skipTest("'nm' binary not found in PATH")

        libs = [
            p
            for p in (
                _REPO_ROOT / "build" / "cuda-release" / "libkorringa.so",
                _REPO_ROOT / "build" / "cpu-release" / "libkorringa.so",
                _REPO_ROOT / "build" / "libkorringa.so",
            )
            if p.is_file()
        ]
        if not libs:
            self.skipTest("libkorringa.so not built yet in build/{cuda,cpu}-release")

        elf_boilerplate = {"_init", "_fini", "__bss_start", "_edata", "_end"}
        expected_c_api = {
            "korringa_abi_version",
            "korringa_active_device_id",
            "korringa_context_create",
            "korringa_context_destroy",
            "korringa_context_dirty_mask",
            "korringa_context_run_device_scan",
            "korringa_context_run_polar_scan",
            "korringa_context_update_positions",
            "korringa_context_validate_device_tmat",
            "korringa_last_error",
            "korringa_scan_result_free",
            "korringa_trim_workspace_pool",
            "korringa_version_string",
        }
        for lib_path in libs:
            proc = subprocess.run(
                [nm_bin, "-D", "--defined-only", str(lib_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            exported: set[str] = set()
            leaked: list[str] = []
            for ln in proc.stdout.splitlines():
                parts = ln.strip().split()
                if not parts:
                    continue
                sym = parts[-1]
                exported.add(sym)
                if not sym.startswith("korringa_") and sym not in elf_boilerplate:
                    leaked.append(sym)
            self.assertTrue(
                expected_c_api.issubset(exported),
                msg=f"{lib_path.relative_to(_REPO_ROOT)} missing C ABI symbols: {expected_c_api - exported}",
            )
            self.assertEqual(
                leaked,
                [],
                msg=(
                    f"{lib_path.relative_to(_REPO_ROOT)} leaked {len(leaked)} internal C++/CUDA "
                    f"symbols (sample: {leaked[:5]})"
                ),
            )

    def test_c_abi_hostile_boundaries_and_cuda_recovery(self) -> None:
        loaded = _load_c_abi()
        if loaded is None:
            self.skipTest("libkorringa.so not built yet in build/{cuda,cpu}-release")
        lib, _ = loaded

        cl = kp.cu_111(
            radius=2.8,
            depth=2.5,
            core_level="1s",
            l_max=3,
            emitter_depth_layers=1,
            V0_eV=10.5,
            temperature_K=0.0,
        )
        pos = np.ascontiguousarray(cl.positions, dtype=np.float64)
        z_nums = np.ascontiguousarray(cl.z_atomic, dtype=np.int32)

        def make_desc() -> KorringaClusterDesc:
            d = KorringaClusterDesc()
            d.struct_size = ctypes.sizeof(KorringaClusterDesc)
            d.n_atoms = pos.shape[0]
            d.positions_angstrom = pos.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            d.atomic_numbers = z_nums.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            d.emitter_index = int(cl.emitter_index)
            d.l_max = int(cl.l_max)
            d.v0_eV = float(cl.V0_eV)
            d.temperature_K = float(cl.temperature_K)
            d.core_n0 = 1
            d.core_l0 = 0
            return d

        ctx = ctypes.c_void_p(None)
        for bad_sz in (3, ctypes.sizeof(KorringaClusterDesc) + 8):
            d = make_desc()
            d.struct_size = bad_sz
            self.assertEqual(
                lib.korringa_context_create(ctypes.byref(d), ctypes.byref(ctx)),
                KORRINGA_STATUS_BAD_STRUCT_SIZE,
            )

        d_trunc = make_desc()
        d_trunc.struct_size = KorringaClusterDesc.core_n0.offset
        d_trunc.core_n0 = 99
        d_trunc.core_l0 = 99
        self.assertEqual(
            lib.korringa_context_create(ctypes.byref(d_trunc), ctypes.byref(ctx)),
            KORRINGA_STATUS_OK,
        )
        lib.korringa_context_destroy(ctx)
        ctx = ctypes.c_void_p(None)

        self.assertEqual(
            lib.korringa_context_create(ctypes.byref(make_desc()), None),
            KORRINGA_STATUS_NULL_POINTER,
        )
        for bad_z in (0, 93):
            z_bad = z_nums.copy()
            z_bad[0] = bad_z
            db = make_desc()
            db.atomic_numbers = z_bad.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            self.assertEqual(
                lib.korringa_context_create(ctypes.byref(db), ctypes.byref(ctx)),
                KORRINGA_STATUS_INVALID_ARGUMENT,
            )

        pos_nan = pos.copy()
        pos_nan[0, 1] = float("nan")
        db = make_desc()
        db.positions_angstrom = pos_nan.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        self.assertEqual(
            lib.korringa_context_create(ctypes.byref(db), ctypes.byref(ctx)),
            KORRINGA_STATUS_INVALID_ARGUMENT,
        )

        self.assertEqual(
            lib.korringa_context_create(ctypes.byref(make_desc()), ctypes.byref(ctx)),
            KORRINGA_STATUS_OK,
        )
        try:
            theta = np.ascontiguousarray([0.0, 20.0], dtype=np.float64)
            phi = np.ascontiguousarray([0.0, 0.0], dtype=np.float64)

            opts_trunc = KorringaSolverOptions()
            opts_trunc.struct_size = KorringaSolverOptions.formulation_id.offset
            opts_trunc.method_id = 1
            opts_trunc.device_id = 999
            res = KorringaScanResult()
            res.struct_size = ctypes.sizeof(KorringaScanResult)
            self.assertEqual(
                lib.korringa_context_run_polar_scan(
                    ctx,
                    150.0,
                    theta.size,
                    theta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    phi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.byref(opts_trunc),
                    ctypes.byref(res),
                ),
                KORRINGA_STATUS_OK,
            )
            self.assertEqual(res.method_used_code, 1)
            lib.korringa_scan_result_free(ctypes.byref(res))

            res_small = KorringaScanResult()
            res_small.struct_size = KorringaScanResult.intensity.offset
            self.assertEqual(
                lib.korringa_context_run_polar_scan(
                    ctx,
                    150.0,
                    theta.size,
                    theta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    phi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    None,
                    ctypes.byref(res_small),
                ),
                KORRINGA_STATUS_OK,
            )
            self.assertEqual(res_small.n_points, theta.size)
            self.assertFalse(bool(res_small.intensity))

            if _cuda_available():
                host_buf = np.zeros(4, dtype=np.complex128)
                v = KorringaDeviceTmatrixView()
                v.struct_size = ctypes.sizeof(KorringaDeviceTmatrixView)
                v.device_id = lib.korringa_active_device_id()
                v.n_energies = 1
                v.n_proto = 1
                v.n_lmax_stride = 16
                v.d_k_eff = ctypes.c_void_p(host_buf.ctypes.data)
                v.d_t_plus = ctypes.c_void_p(host_buf.ctypes.data)
                v.d_t_minus = ctypes.c_void_p(host_buf.ctypes.data)
                v.imfp_A = 6.0
                v.v0_eV = 10.5
                self.assertEqual(
                    lib.korringa_context_validate_device_tmat(ctx, ctypes.byref(v)),
                    KORRINGA_STATUS_INVALID_ARGUMENT,
                )

                v.d_k_eff = ctypes.c_void_p(0xDEADBEEF)
                self.assertEqual(
                    lib.korringa_context_validate_device_tmat(ctx, ctypes.byref(v)),
                    KORRINGA_STATUS_INVALID_ARGUMENT,
                )

                v.d_k_eff = None
                v.d_t_plus = None
                v.d_t_minus = None
                self.assertEqual(
                    lib.korringa_context_validate_device_tmat(ctx, ctypes.byref(v)),
                    KORRINGA_STATUS_NULL_POINTER,
                )

                opts_gpu = KorringaSolverOptions()
                opts_gpu.struct_size = ctypes.sizeof(KorringaSolverOptions)
                opts_gpu.device_id = 2
                res_gpu = KorringaScanResult()
                res_gpu.struct_size = ctypes.sizeof(KorringaScanResult)
                self.assertEqual(
                    lib.korringa_context_run_polar_scan(
                        ctx,
                        150.0,
                        theta.size,
                        theta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        phi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        ctypes.byref(opts_gpu),
                        ctypes.byref(res_gpu),
                    ),
                    KORRINGA_STATUS_OK,
                    msg=str(lib.korringa_last_error()),
                )
                self.assertEqual(res_gpu.device_used_code, 2)
                lib.korringa_scan_result_free(ctypes.byref(res_gpu))
        finally:
            lib.korringa_context_destroy(ctx)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
