"""Many-Pole GW (MPSE), Full Penn (FPA), ELF fitting, and off-shell self-energy API."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from enum import IntEnum
import hashlib
import json
from typing import Any, Mapping, Sequence

import numpy as np

from ._lib import C_TarisMpseConfig, C_TarisPolesDiagnostics, get_lib
from .constants import BOHR_TO_ANGSTROM, EV_TO_RY, RY_TO_EV


class DispersionMode(IntEnum):
    """Plasmon dispersion law for single- and multi-pole self-energies."""

    LUNDQVIST = 0
    QUADRATIC = 1
    PENN_SPA = 2
    PENN_FPA = 3


class MpseScalingMode(IntEnum):
    """Spatial scaling law from reference interstitial density to local r_s(r)."""

    KAS_SHIFT = 0
    UNIFORM = 1


class MpseEvalMode(IntEnum):
    """Universal correlation-kernel evaluation backend."""

    CHEB = 0
    ANALYTIC = 1


class ElfFitMethod(IntEnum):
    """Energy-Loss Function (ELF) multi-pole decomposition method."""

    KAS_EQUAL_AREA = 0
    NNLS_LORENTZ = 1


def parse_dispersion(mode: str | int | DispersionMode) -> DispersionMode:
    if isinstance(mode, DispersionMode):
        return mode
    if isinstance(mode, int):
        return DispersionMode(mode)
    key = mode.strip().lower().replace("-", "_")
    mapping = {
        "lundqvist": DispersionMode.LUNDQVIST,
        "quadratic": DispersionMode.QUADRATIC,
        "penn_spa": DispersionMode.PENN_SPA,
        "spa": DispersionMode.PENN_SPA,
        "penn_fpa": DispersionMode.PENN_FPA,
        "fpa": DispersionMode.PENN_FPA,
        "penn": DispersionMode.PENN_FPA,
    }
    if key in mapping:
        return mapping[key]
    raise ValueError(f"Unknown dispersion mode: {mode!r}")


def parse_mpse_scaling(mode: str | int | MpseScalingMode) -> MpseScalingMode:
    if isinstance(mode, MpseScalingMode):
        return mode
    if isinstance(mode, int):
        return MpseScalingMode(mode)
    key = mode.strip().lower().replace("-", "_")
    mapping = {
        "kas_shift": MpseScalingMode.KAS_SHIFT,
        "kas": MpseScalingMode.KAS_SHIFT,
        "uniform": MpseScalingMode.UNIFORM,
    }
    if key in mapping:
        return mapping[key]
    raise ValueError(f"Unknown MPSE scaling mode: {mode!r}")


def parse_mpse_eval(mode: str | int | MpseEvalMode) -> MpseEvalMode:
    if isinstance(mode, MpseEvalMode):
        return mode
    if isinstance(mode, int):
        return MpseEvalMode(mode)
    key = mode.strip().lower().replace("-", "_")
    mapping = {
        "cheb": MpseEvalMode.CHEB,
        "chebyshev": MpseEvalMode.CHEB,
        "analytic": MpseEvalMode.ANALYTIC,
    }
    if key in mapping:
        return mapping[key]
    raise ValueError(f"Unknown MPSE eval mode: {mode!r}")


def parse_elf_fit(mode: str | int | ElfFitMethod) -> ElfFitMethod:
    if isinstance(mode, ElfFitMethod):
        return mode
    if isinstance(mode, int):
        return ElfFitMethod(mode)
    key = mode.strip().lower().replace("-", "_")
    mapping = {
        "kas_equal_area": ElfFitMethod.KAS_EQUAL_AREA,
        "kas": ElfFitMethod.KAS_EQUAL_AREA,
        "equal_area": ElfFitMethod.KAS_EQUAL_AREA,
        "nnls_lorentz": ElfFitMethod.NNLS_LORENTZ,
        "nnls": ElfFitMethod.NNLS_LORENTZ,
    }
    if key in mapping:
        return mapping[key]
    raise ValueError(f"Unknown ELF fit method: {mode!r}")


@dataclass
class MpseConfig:
    """Configuration controlling dispersion, spatial scaling, and kernel evaluation."""

    dispersion: str | int | DispersionMode = "lundqvist"
    scaling: str | int | MpseScalingMode = "kas_shift"
    eval_mode: str | int | MpseEvalMode = "cheb"
    onshell_dyson: bool = False
    rs_empty_cutoff_bohr: float = 30.0
    cheb_tol_ry: float = 1.0e-12
    atomic_density_bohr3: float = 0.0

    def __post_init__(self) -> None:
        self.dispersion = parse_dispersion(self.dispersion).name.lower()
        self.scaling = parse_mpse_scaling(self.scaling).name.lower()
        self.eval_mode = parse_mpse_eval(self.eval_mode).name.lower()
        self.onshell_dyson = bool(self.onshell_dyson)
        self.rs_empty_cutoff_bohr = float(self.rs_empty_cutoff_bohr)
        self.cheb_tol_ry = float(self.cheb_tol_ry)
        self.atomic_density_bohr3 = float(self.atomic_density_bohr3)
        if self.rs_empty_cutoff_bohr <= 0.0:
            raise ValueError("rs_empty_cutoff_bohr must be positive.")
        if self.cheb_tol_ry <= 0.0:
            raise ValueError("cheb_tol_ry must be positive.")

    def to_c_struct(self) -> C_TarisMpseConfig:
        cfg = C_TarisMpseConfig()
        get_lib().taris_mpse_config_default(ctypes.byref(cfg))
        cfg.struct_size = ctypes.sizeof(C_TarisMpseConfig)
        cfg.dispersion_mode = int(parse_dispersion(self.dispersion))
        cfg.scaling_mode = int(parse_mpse_scaling(self.scaling))
        cfg.eval_mode = int(parse_mpse_eval(self.eval_mode))
        cfg.onshell_dyson = 1 if self.onshell_dyson else 0
        cfg.rs_empty_cutoff_bohr = self.rs_empty_cutoff_bohr
        cfg.cheb_tol_ry = self.cheb_tol_ry
        cfg.atomic_density_bohr3 = self.atomic_density_bohr3
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return {
            "dispersion": str(self.dispersion),
            "scaling": str(self.scaling),
            "eval_mode": str(self.eval_mode),
            "onshell_dyson": bool(self.onshell_dyson),
            "rs_empty_cutoff_bohr": float(self.rs_empty_cutoff_bohr),
            "cheb_tol_ry": float(self.cheb_tol_ry),
            "atomic_density_bohr3": float(self.atomic_density_bohr3),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MpseConfig":
        return cls(
            dispersion=data.get("dispersion", "lundqvist"),
            scaling=data.get("scaling", "kas_shift"),
            eval_mode=data.get("eval_mode", "cheb"),
            onshell_dyson=bool(data.get("onshell_dyson", False)),
            rs_empty_cutoff_bohr=float(data.get("rs_empty_cutoff_bohr", 30.0)),
            cheb_tol_ry=float(data.get("cheb_tol_ry", 1.0e-12)),
            atomic_density_bohr3=float(data.get("atomic_density_bohr3", 0.0)),
        )


def normalize_mpse_config(
    mpse_config: MpseConfig | Mapping[str, Any] | None,
) -> MpseConfig | None:
    if mpse_config is None:
        return None
    if isinstance(mpse_config, MpseConfig):
        return mpse_config
    if isinstance(mpse_config, Mapping):
        return MpseConfig.from_dict(mpse_config)
    raise TypeError(f"Expected MpseConfig, mapping, or None, got {type(mpse_config).__name__}")


@dataclass(frozen=True)
class PolesDiagnostics:
    """Physical sum-rule and fit diagnostics for a `PoleSet` (user units: eV, Bohr)."""

    n_poles: int
    omega_p_ref_ev: float
    rs_ref_bohr: float
    gap_ev: float
    f_sum_ratio: float
    kk_ps_sum: float
    bethe_mean_exc_ev: float
    elf_l2_rel_err: float

    @classmethod
    def from_c_struct(cls, d: C_TarisPolesDiagnostics) -> "PolesDiagnostics":
        return cls(
            n_poles=int(d.n_poles),
            omega_p_ref_ev=float(d.omega_p_ref_ry) * RY_TO_EV,
            rs_ref_bohr=float(d.rs_ref_bohr),
            gap_ev=float(d.gap_ry) * RY_TO_EV,
            f_sum_ratio=float(d.f_sum_ratio),
            kk_ps_sum=float(d.kk_ps_sum),
            bethe_mean_exc_ev=float(d.bethe_mean_exc_ry) * RY_TO_EV,
            elf_l2_rel_err=float(d.elf_l2_rel_err),
        )


@dataclass
class SelfEnergyResult:
    """On-shell complex self-energy, IMFP, wavevector, and optional per-pole breakdown."""

    energies_ev: np.ndarray
    re_sigma_ev: np.ndarray
    im_sigma_mag_ev: np.ndarray
    imfp_angstrom: np.ndarray
    k_tilde_angstrom: np.ndarray
    v0_snell_ev: np.ndarray
    z_qp: np.ndarray
    pole_re_ev: np.ndarray | None = None
    pole_im_mag_ev: np.ndarray | None = None


@dataclass
class OffShellSelfEnergyResult:
    """Fixed-momentum off-shell retarded self-energy Sigma_c^R(k, E)."""

    e_tot_ev: np.ndarray
    k_bohr: float
    re_sigma_ev: np.ndarray
    im_sigma_mag_ev: np.ndarray


def _parse_relativity_int(relativity: str | int) -> int:
    if isinstance(relativity, int):
        if relativity not in (0, 1, 2):
            raise ValueError(f"Unknown relativistic mode: {relativity!r}")
        return int(relativity)
    key = relativity.strip().lower().replace("-", "_")
    mapping = {
        "nr": 0,
        "non_relativistic": 0,
        "nonrelativistic": 0,
        "sr": 1,
        "scalar_relativistic": 1,
        "so": 2,
        "spin_orbit": 2,
        "dirac": 2,
    }
    if key in mapping:
        return mapping[key]
    raise ValueError(f"Unknown relativistic mode: {relativity!r}")


class PoleSet:
    """RAII wrapper around an opaque `taris_poles_t*` multi-pole optical representation."""

    def __init__(self, handle: int) -> None:
        if not handle:
            raise ValueError("Invalid null taris_poles_t handle.")
        self._handle = int(handle)

    def close(self) -> None:
        if getattr(self, "_handle", 0):
            try:
                get_lib().taris_poles_free(ctypes.c_void_p(self._handle))
            finally:
                self._handle = 0

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "PoleSet":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _require_handle(self) -> int:
        if not self._handle:
            raise RuntimeError("PoleSet handle has been freed.")
        return self._handle

    @classmethod
    def from_poles(
        cls,
        omega_ev: Sequence[float] | np.ndarray,
        gamma_ev: Sequence[float] | np.ndarray,
        weight: Sequence[float] | np.ndarray,
        omega_p_ref_ev: float,
        gap_ev: float = 0.0,
    ) -> "PoleSet":
        """Create a `PoleSet` from explicit pole energies, broadenings, and weights (eV)."""
        w_ev = np.ascontiguousarray(omega_ev, dtype=np.float64)
        g_ev = np.ascontiguousarray(gamma_ev, dtype=np.float64)
        wt = np.ascontiguousarray(weight, dtype=np.float64)
        if w_ev.ndim != 1 or w_ev.size == 0:
            raise ValueError("omega_ev must be a non-empty 1D array.")
        if g_ev.shape != w_ev.shape or wt.shape != w_ev.shape:
            raise ValueError("omega_ev, gamma_ev, and weight must have identical 1D shapes.")
        if not (np.all(np.isfinite(w_ev)) and np.all(np.isfinite(g_ev)) and np.all(np.isfinite(wt))):
            raise ValueError("Pole arrays must contain only finite values.")
        if np.any(w_ev <= 0.0) or np.any(g_ev < 0.0) or np.any(wt < 0.0):
            raise ValueError("Require omega_ev > 0, gamma_ev >= 0, and weight >= 0.")
        if float(omega_p_ref_ev) <= 0.0 or not np.isfinite(float(omega_p_ref_ev)):
            raise ValueError("omega_p_ref_ev must be positive and finite.")
        if float(gap_ev) < 0.0 or not np.isfinite(float(gap_ev)):
            raise ValueError("gap_ev must be non-negative and finite.")

        w_ry = np.ascontiguousarray(w_ev * EV_TO_RY, dtype=np.float64)
        g_ry = np.ascontiguousarray(g_ev * EV_TO_RY, dtype=np.float64)
        err = ctypes.c_int(0)
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        handle = get_lib().taris_poles_create(
            w_ry.size,
            w_ry.ctypes.data_as(c_dbl_p),
            g_ry.ctypes.data_as(c_dbl_p),
            wt.ctypes.data_as(c_dbl_p),
            float(omega_p_ref_ev) * EV_TO_RY,
            float(gap_ev) * EV_TO_RY,
            ctypes.byref(err),
        )
        if err.value != 0 or not handle:
            raise ValueError(f"taris_poles_create failed with code {err.value}")
        return cls(int(handle))

    @classmethod
    def from_elf(
        cls,
        omega_ev: Sequence[float] | np.ndarray,
        elf: Sequence[float] | np.ndarray,
        *,
        omega_p_ref_ev: float = 0.0,
        gap_ev: float = 0.0,
        n_poles: int = 12,
        method: str | int | ElfFitMethod = "kas_equal_area",
        broaden_poles: bool = True,
        min_gamma_ev: float = 0.25,
        enforce_fsum: bool = True,
    ) -> "PoleSet":
        """Fit an optical Energy-Loss Function `Im[-1/eps(omega)]` into a passive `PoleSet`."""
        w_ev = np.ascontiguousarray(omega_ev, dtype=np.float64)
        elf_a = np.ascontiguousarray(elf, dtype=np.float64)
        if w_ev.ndim != 1 or w_ev.size < 2 or elf_a.shape != w_ev.shape:
            raise ValueError("omega_ev and elf must be matching 1D arrays with at least 2 points.")
        if int(n_poles) <= 0:
            raise ValueError("n_poles must be positive.")
        fit_enum = parse_elf_fit(method)
        w_ry = np.ascontiguousarray(w_ev * EV_TO_RY, dtype=np.float64)
        diag = C_TarisPolesDiagnostics()
        err = ctypes.c_int(0)
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        handle = get_lib().taris_poles_fit_elf(
            w_ry.size,
            w_ry.ctypes.data_as(c_dbl_p),
            elf_a.ctypes.data_as(c_dbl_p),
            float(omega_p_ref_ev) * EV_TO_RY,
            float(gap_ev) * EV_TO_RY,
            int(n_poles),
            int(fit_enum),
            1 if broaden_poles else 0,
            float(min_gamma_ev) * EV_TO_RY,
            1 if enforce_fsum else 0,
            ctypes.byref(diag),
            ctypes.byref(err),
        )
        if err.value != 0 or not handle:
            raise ValueError(f"taris_poles_fit_elf failed with code {err.value}")
        return cls(int(handle))

    @classmethod
    def auto_from_muffintin(
        cls,
        mt: Any,
        *,
        atomic_density_bohr3: float = 0.0,
        gap_ev: float = 0.0,
        n_poles: int = 16,
    ) -> "PoleSet":
        """Build an automatic Voronoi/STP `PoleSet` from an immutable `MuffinTinResult`."""
        if not getattr(mt, "_handle", 0):
            raise RuntimeError("MuffinTinResult handle has been freed.")
        if int(n_poles) <= 0:
            raise ValueError("n_poles must be positive.")
        diag = C_TarisPolesDiagnostics()
        err = ctypes.c_int(0)
        handle = get_lib().taris_poles_auto_from_mt(
            ctypes.c_void_p(mt._handle),
            float(atomic_density_bohr3),
            float(gap_ev) * EV_TO_RY,
            int(n_poles),
            ctypes.byref(diag),
            ctypes.byref(err),
        )
        if err.value != 0 or not handle:
            raise ValueError(f"taris_poles_auto_from_mt failed with code {err.value}")
        return cls(int(handle))

    @property
    def diagnostics(self) -> PolesDiagnostics:
        h = self._require_handle()
        d = C_TarisPolesDiagnostics()
        rc = get_lib().taris_poles_get_diagnostics(ctypes.c_void_p(h), ctypes.byref(d))
        if rc != 0:
            raise RuntimeError(f"taris_poles_get_diagnostics failed with code {rc}")
        return PolesDiagnostics.from_c_struct(d)

    def _unpack(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        h = self._require_handle()
        n = self.diagnostics.n_poles
        w_ry = np.empty(n, dtype=np.float64)
        g_ry = np.empty(n, dtype=np.float64)
        wt = np.empty(n, dtype=np.float64)
        wp_ry = ctypes.c_double(0.0)
        eg_ry = ctypes.c_double(0.0)
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        rc = get_lib().taris_poles_unpack(
            ctypes.c_void_p(h),
            n,
            w_ry.ctypes.data_as(c_dbl_p),
            g_ry.ctypes.data_as(c_dbl_p),
            wt.ctypes.data_as(c_dbl_p),
            ctypes.byref(wp_ry),
            ctypes.byref(eg_ry),
        )
        if rc != 0:
            raise RuntimeError(f"taris_poles_unpack failed with code {rc}")
        return (
            w_ry * RY_TO_EV,
            g_ry * RY_TO_EV,
            wt,
            float(wp_ry.value) * RY_TO_EV,
            float(eg_ry.value) * RY_TO_EV,
        )

    @property
    def n_poles(self) -> int:
        return self.diagnostics.n_poles

    @property
    def omega_ev(self) -> np.ndarray:
        return self._unpack()[0]

    @property
    def gamma_ev(self) -> np.ndarray:
        return self._unpack()[1]

    @property
    def weight(self) -> np.ndarray:
        return self._unpack()[2]

    @property
    def omega_p_ref_ev(self) -> float:
        return self._unpack()[3]

    @property
    def gap_ev(self) -> float:
        return self._unpack()[4]

    def to_dict(self) -> dict[str, Any]:
        w, g, wt, wp, gap = self._unpack()
        return {
            "omega_ev": w.tolist(),
            "gamma_ev": g.tolist(),
            "weight": wt.tolist(),
            "omega_p_ref_ev": float(wp),
            "gap_ev": float(gap),
        }

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PoleSet":
        return cls.from_poles(
            omega_ev=data["omega_ev"],
            gamma_ev=data["gamma_ev"],
            weight=data["weight"],
            omega_p_ref_ev=float(data["omega_p_ref_ev"]),
            gap_ev=float(data.get("gap_ev", 0.0)),
        )

    def eval_self_energy(
        self,
        energies_ev: Sequence[float] | np.ndarray,
        rs_bohr: float,
        *,
        mpse_config: MpseConfig | Mapping[str, Any] | None = None,
        v_cons_ev: float = 0.0,
        ef_tr_ev: float = 0.0,
        v0_shift_ev: float = 0.0,
        relativity: str | int = "sr",
        per_pole: bool = False,
    ) -> SelfEnergyResult:
        """Evaluate on-shell self-energy, IMFP, k_tilde, V0_snell, and Z_qp at fixed `rs_bohr`."""
        h = self._require_handle()
        e_ev = np.ascontiguousarray(energies_ev, dtype=np.float64)
        if e_ev.ndim != 1 or e_ev.size == 0:
            raise ValueError("energies_ev must be a non-empty 1D array.")
        e_ry = np.ascontiguousarray(e_ev * EV_TO_RY, dtype=np.float64)
        mcfg = normalize_mpse_config(mpse_config)
        c_cfg = mcfg.to_c_struct() if mcfg is not None else None
        cfg_ptr = ctypes.byref(c_cfg) if c_cfg is not None else None
        rel_int = _parse_relativity_int(relativity)

        n_e = e_ry.size
        n_p = self.n_poles
        re_ry = np.empty(n_e, dtype=np.float64)
        im_ry = np.empty(n_e, dtype=np.float64)
        lam_bohr = np.empty(n_e, dtype=np.float64)
        kre_bohr = np.empty(n_e, dtype=np.float64)
        kim_bohr = np.empty(n_e, dtype=np.float64)
        v0_ry = np.empty(n_e, dtype=np.float64)
        z_qp = np.empty(n_e, dtype=np.float64)
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        p_re_ry = np.empty((n_e, n_p), dtype=np.float64) if per_pole else None
        p_im_ry = np.empty((n_e, n_p), dtype=np.float64) if per_pole else None

        rc = get_lib().taris_se_eval_batch(
            ctypes.c_void_p(h),
            cfg_ptr,
            float(rs_bohr),
            float(v_cons_ev) * EV_TO_RY,
            float(ef_tr_ev) * EV_TO_RY,
            float(v0_shift_ev) * EV_TO_RY,
            rel_int,
            n_e,
            e_ry.ctypes.data_as(c_dbl_p),
            re_ry.ctypes.data_as(c_dbl_p),
            im_ry.ctypes.data_as(c_dbl_p),
            lam_bohr.ctypes.data_as(c_dbl_p),
            kre_bohr.ctypes.data_as(c_dbl_p),
            kim_bohr.ctypes.data_as(c_dbl_p),
            v0_ry.ctypes.data_as(c_dbl_p),
            z_qp.ctypes.data_as(c_dbl_p),
            p_re_ry.ctypes.data_as(c_dbl_p) if p_re_ry is not None else ctypes.POINTER(ctypes.c_double)(),
            p_im_ry.ctypes.data_as(c_dbl_p) if p_im_ry is not None else ctypes.POINTER(ctypes.c_double)(),
        )
        if rc != 0:
            raise RuntimeError(f"taris_se_eval_batch failed with code {rc}")
        return SelfEnergyResult(
            energies_ev=e_ev,
            re_sigma_ev=re_ry * RY_TO_EV,
            im_sigma_mag_ev=im_ry * RY_TO_EV,
            imfp_angstrom=lam_bohr * BOHR_TO_ANGSTROM,
            k_tilde_angstrom=(kre_bohr + 1j * kim_bohr) / BOHR_TO_ANGSTROM,
            v0_snell_ev=v0_ry * RY_TO_EV,
            z_qp=z_qp,
            pole_re_ev=p_re_ry * RY_TO_EV if p_re_ry is not None else None,
            pole_im_mag_ev=p_im_ry * RY_TO_EV if p_im_ry is not None else None,
        )

    def eval_offshell(
        self,
        e_tot_ev: Sequence[float] | np.ndarray,
        rs_bohr: float,
        k_bohr: float,
        *,
        mpse_config: MpseConfig | Mapping[str, Any] | None = None,
    ) -> OffShellSelfEnergyResult:
        """Evaluate fixed-momentum off-shell retarded self-energy Sigma_c^R(k, E)."""
        h = self._require_handle()
        e_ev = np.ascontiguousarray(e_tot_ev, dtype=np.float64)
        if e_ev.ndim != 1 or e_ev.size == 0:
            raise ValueError("e_tot_ev must be a non-empty 1D array.")
        e_ry = np.ascontiguousarray(e_ev * EV_TO_RY, dtype=np.float64)
        mcfg = normalize_mpse_config(mpse_config)
        c_cfg = mcfg.to_c_struct() if mcfg is not None else None
        cfg_ptr = ctypes.byref(c_cfg) if c_cfg is not None else None
        re_ry = np.empty(e_ry.size, dtype=np.float64)
        im_ry = np.empty(e_ry.size, dtype=np.float64)
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        rc = get_lib().taris_se_eval_offshell_ry(
            ctypes.c_void_p(h),
            cfg_ptr,
            float(rs_bohr),
            float(k_bohr),
            e_ry.size,
            e_ry.ctypes.data_as(c_dbl_p),
            re_ry.ctypes.data_as(c_dbl_p),
            im_ry.ctypes.data_as(c_dbl_p),
        )
        if rc != 0:
            raise RuntimeError(f"taris_se_eval_offshell_ry failed with code {rc}")
        return OffShellSelfEnergyResult(
            e_tot_ev=e_ev,
            k_bohr=float(k_bohr),
            re_sigma_ev=re_ry * RY_TO_EV,
            im_sigma_mag_ev=im_ry * RY_TO_EV,
        )


def query_muffintin_self_energy(
    mt: Any,
    energies_ev: Sequence[float] | np.ndarray,
    *,
    poles: PoleSet | None = None,
    mpse_config: MpseConfig | Mapping[str, Any] | None = None,
    relativity: str | int = "sr",
    gamma_ev: float = 0.0,
    v0_shift_ev: float = 0.0,
    per_pole: bool = False,
) -> SelfEnergyResult:
    """Query the interstitial optical self-energy directly on an immutable `MuffinTinResult`."""
    if not getattr(mt, "_handle", 0):
        raise RuntimeError("MuffinTinResult handle has been freed.")
    e_ev = np.ascontiguousarray(energies_ev, dtype=np.float64)
    if e_ev.ndim != 1 or e_ev.size == 0:
        raise ValueError("energies_ev must be a non-empty 1D array.")
    e_ry = np.ascontiguousarray(e_ev * EV_TO_RY, dtype=np.float64)
    mcfg = normalize_mpse_config(mpse_config)
    c_cfg = mcfg.to_c_struct() if mcfg is not None else None
    cfg_ptr = ctypes.byref(c_cfg) if c_cfg is not None else None
    poles_ptr = ctypes.c_void_p(poles._require_handle()) if poles is not None else ctypes.c_void_p(0)
    rel_int = _parse_relativity_int(relativity)

    n_e = e_ry.size
    n_p = 0
    if per_pole:
        if poles is not None:
            n_p = poles.n_poles
        else:
            with PoleSet.auto_from_muffintin(mt) as auto_p:
                n_p = auto_p.n_poles

    re_ry = np.empty(n_e, dtype=np.float64)
    im_ry = np.empty(n_e, dtype=np.float64)
    lam_bohr = np.empty(n_e, dtype=np.float64)
    kre_bohr = np.empty(n_e, dtype=np.float64)
    kim_bohr = np.empty(n_e, dtype=np.float64)
    v0_ry = np.empty(n_e, dtype=np.float64)
    z_qp = np.empty(n_e, dtype=np.float64)
    c_dbl_p = ctypes.POINTER(ctypes.c_double)
    p_re_ry = np.empty((n_e, n_p), dtype=np.float64) if per_pole and n_p > 0 else None
    p_im_ry = np.empty((n_e, n_p), dtype=np.float64) if per_pole and n_p > 0 else None

    rc = get_lib().taris_mt_query_self_energy(
        ctypes.c_void_p(mt._handle),
        poles_ptr,
        cfg_ptr,
        rel_int,
        float(gamma_ev) * EV_TO_RY,
        float(v0_shift_ev) * EV_TO_RY,
        n_e,
        e_ry.ctypes.data_as(c_dbl_p),
        re_ry.ctypes.data_as(c_dbl_p),
        im_ry.ctypes.data_as(c_dbl_p),
        lam_bohr.ctypes.data_as(c_dbl_p),
        kre_bohr.ctypes.data_as(c_dbl_p),
        kim_bohr.ctypes.data_as(c_dbl_p),
        v0_ry.ctypes.data_as(c_dbl_p),
        z_qp.ctypes.data_as(c_dbl_p),
        p_re_ry.ctypes.data_as(c_dbl_p) if p_re_ry is not None else ctypes.POINTER(ctypes.c_double)(),
        p_im_ry.ctypes.data_as(c_dbl_p) if p_im_ry is not None else ctypes.POINTER(ctypes.c_double)(),
    )
    if rc != 0:
        raise RuntimeError(f"taris_mt_query_self_energy failed with code {rc}")
    return SelfEnergyResult(
        energies_ev=e_ev,
        re_sigma_ev=re_ry * RY_TO_EV,
        im_sigma_mag_ev=im_ry * RY_TO_EV,
        imfp_angstrom=lam_bohr * BOHR_TO_ANGSTROM,
        k_tilde_angstrom=(kre_bohr + 1j * kim_bohr) / BOHR_TO_ANGSTROM,
        v0_snell_ev=v0_ry * RY_TO_EV,
        z_qp=z_qp,
        pole_re_ev=p_re_ry * RY_TO_EV if p_re_ry is not None else None,
        pole_im_mag_ev=p_im_ry * RY_TO_EV if p_im_ry is not None else None,
    )


__all__ = [
    "DispersionMode",
    "MpseScalingMode",
    "MpseEvalMode",
    "ElfFitMethod",
    "parse_dispersion",
    "parse_mpse_scaling",
    "parse_mpse_eval",
    "parse_elf_fit",
    "MpseConfig",
    "PolesDiagnostics",
    "SelfEnergyResult",
    "OffShellSelfEnergyResult",
    "PoleSet",
    "query_muffintin_self_energy",
]
