"""Inverse structural & electronic fitting engine for `korringa` (v0.3.2).

Combines global (mu, lambda) CMA-ES exploration with local projected L-BFGS-B
refinement, strictly enforcing the photoelectron-wavelength Nyquist/aliasing
spatial step cap (<= lambda_e / 4) on every candidate step, and computes
Fisher/Hessian covariance matrices, parameter uncertainties, correlation
matrices, condition numbers, Pendry N_idp, AIC/BIC, and explicit model-bias
caveats.

Strict Runtime Dependency Rule:
    Top-level imports use strictly Python >=3.11 stdlib, NumPy, and NumPy-only
    sibling modules in `korringa`. Optional `scipy.optimize`, `cma`, and `lmfit`
    are imported lazily inside helper branches only when enabled and installed,
    with full pure-NumPy fallbacks for both CMA-ES and L-BFGS-B.
"""

from __future__ import annotations

from collections import deque
import copy
import csv
from dataclasses import asdict, dataclass, field
import io
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .metrics import HBAR2_2ME


# ---------------------------------------------------------------------------
# Physics & Information-Content Helpers
# ---------------------------------------------------------------------------


def _require_real_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def wavelength_step_cap_A(kinetic_energy_eV: float, v0_eV: float = 0.0) -> float:
    """Return the photoelectron quarter-wavelength spatial step cap (lambda_e / 4) in Angstroms.

    Uses CODATA 2018 ``HBAR2_2ME`` from :mod:`korringa.metrics`:
        k_r = sqrt(max(E_k + V_0, 0.1) / HBAR2_2ME)
        lambda_e = 2 * pi / k_r
        step_cap = 0.25 * lambda_e
    """
    ek = _require_real_float(kinetic_energy_eV, "kinetic_energy_eV")
    if ek <= 0.0:
        raise ValueError(f"kinetic_energy_eV must be > 0, got {ek!r}")
    v0 = _require_real_float(v0_eV, "v0_eV")
    e_eff = max(ek + v0, 0.1)
    k_r = math.sqrt(e_eff / HBAR2_2ME)
    wavelength_A = (2.0 * math.pi) / k_r
    return 0.25 * wavelength_A


def pendry_n_idp(span: float, vi: float) -> float:
    """Compute Pendry independent degrees of freedom N_idp = max(1.0, span / (4 * V_i)).

    Supports both energy-scan spans (Delta_E / (4 * V_0i)) and angular-scan
    spans (Delta_angle / (4 * V_i_eff)).
    """
    sp = _require_real_float(span, "span")
    if sp < 0.0:
        raise ValueError(f"span must be non-negative, got {sp!r}")
    vi_val = _require_real_float(vi, "vi")
    if vi_val <= 0.0:
        raise ValueError(f"vi must be > 0, got {vi_val!r}")
    return max(1.0, sp / (4.0 * vi_val))


# ---------------------------------------------------------------------------
# Parameter Tree
# ---------------------------------------------------------------------------


@dataclass
class FitParameter:
    """Single scalar parameter in a structural/electronic fitting problem."""

    name: str
    value: float
    bounds: Tuple[float, float] = (-math.inf, math.inf)
    step_scale: Optional[float] = None
    is_spatial: bool = False
    fixed: bool = False
    periodic: bool = False
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"Parameter name must be a non-empty string, got {self.name!r}")
        self.name = self.name.strip()
        self.value = _require_real_float(self.value, f"FitParameter({self.name}).value")

        if len(self.bounds) != 2:
            raise ValueError(f"bounds for {self.name!r} must be a 2-tuple (lower, upper)")
        lo_raw, hi_raw = self.bounds
        if isinstance(lo_raw, bool) or isinstance(hi_raw, bool):
            raise ValueError(f"bounds for {self.name!r} cannot be booleans")
        lo = float(lo_raw)
        hi = float(hi_raw)
        if math.isnan(lo) or math.isnan(hi):
            raise ValueError(f"bounds for {self.name!r} cannot contain NaN")
        if lo > hi:
            raise ValueError(f"lower bound {lo} > upper bound {hi} for {self.name!r}")
        self.bounds = (lo, hi)

        if self.value < lo or self.value > hi:
            raise ValueError(f"Initial value {self.value} for {self.name!r} lies outside bounds [{lo}, {hi}]")

        if self.step_scale is not None:
            sc = _require_real_float(self.step_scale, f"FitParameter({self.name}).step_scale")
            if sc <= 0.0:
                raise ValueError(f"step_scale for {self.name!r} must be > 0, got {sc!r}")
            self.step_scale = sc

        self.is_spatial = bool(self.is_spatial)
        self.fixed = bool(self.fixed)
        self.periodic = bool(self.periodic)
        self.description = str(self.description)

    def effective_step_scale(self) -> float:
        """Return a positive characteristic step scale for global search."""
        if self.step_scale is not None:
            return float(self.step_scale)
        lo, hi = self.bounds
        if math.isfinite(lo) and math.isfinite(hi):
            width = hi - lo
            if width <= 0.0:
                return 1e-6
            if self.is_spatial:
                return min(1.0, max(1e-6, 0.5 * width))
            return max(1e-6, 0.5 * width)
        if self.is_spatial:
            return 1.0
        return max(1.0, abs(self.value))

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "value": float(self.value),
            "bounds": [float(self.bounds[0]), float(self.bounds[1])],
            "step_scale": None if self.step_scale is None else float(self.step_scale),
            "is_spatial": bool(self.is_spatial),
            "fixed": bool(self.fixed),
            "periodic": bool(self.periodic),
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FitParameter":
        raw_bounds = data.get("bounds", (-math.inf, math.inf))
        lo = -math.inf if raw_bounds[0] is None else float(raw_bounds[0])
        hi = math.inf if raw_bounds[1] is None else float(raw_bounds[1])
        return cls(
            name=str(data["name"]),
            value=float(data["value"]),
            bounds=(lo, hi),
            step_scale=None if data.get("step_scale") is None else float(data["step_scale"]),
            is_spatial=bool(data.get("is_spatial", False)),
            fixed=bool(data.get("fixed", False)),
            periodic=bool(data.get("periodic", False)),
            description=str(data.get("description", "")),
        )


def _flatten_param_entries(
    items: Union[FitParameter, Sequence[FitParameter], Mapping[str, Any], "FitParameterTree"],
    prefix: str = "",
) -> List[FitParameter]:
    out: List[FitParameter] = []
    if isinstance(items, FitParameterTree):
        for p in items._params:
            out.append(_prefix_param(p, prefix))
        return out
    if isinstance(items, FitParameter):
        out.append(_prefix_param(items, prefix))
        return out
    if isinstance(items, Mapping):
        for key, val in items.items():
            key_str = str(key).strip()
            sub_prefix = f"{prefix}.{key_str}" if prefix else key_str
            if isinstance(val, FitParameter):
                if val.name == key_str or val.name.startswith(f"{key_str}."):
                    out.append(_prefix_param(val, prefix))
                else:
                    out.append(_prefix_param(val, sub_prefix))
            else:
                out.extend(_flatten_param_entries(val, prefix=sub_prefix))
        return out
    for item in items:
        out.extend(_flatten_param_entries(item, prefix=prefix))
    return out


def _prefix_param(param: FitParameter, prefix: str) -> FitParameter:
    pref = prefix.strip(".")
    if not pref or param.name == pref or param.name.startswith(f"{pref}."):
        return FitParameter(
            name=param.name,
            value=param.value,
            bounds=param.bounds,
            step_scale=param.step_scale,
            is_spatial=param.is_spatial,
            fixed=param.fixed,
            periodic=param.periodic,
            description=param.description,
        )
    return FitParameter(
        name=f"{pref}.{param.name}",
        value=param.value,
        bounds=param.bounds,
        step_scale=param.step_scale,
        is_spatial=param.is_spatial,
        fixed=param.fixed,
        periodic=param.periodic,
        description=param.description,
    )


class FitParameterTree:
    """Ordered parameter collection supporting nested group prefixes, packing, and spatial step caps."""

    def __init__(
        self,
        params: Union[Sequence[FitParameter], Mapping[str, Any]] = (),
        *,
        prefix: str = "",
    ) -> None:
        self._params: List[FitParameter] = []
        self._by_name: Dict[str, int] = {}
        for p in _flatten_param_entries(params, prefix=prefix):
            self.add(p)

    def add(self, param: FitParameter, *, prefix: str = "") -> FitParameter:
        """Append a FitParameter (optionally with group prefix), enforcing unique names."""
        if not isinstance(param, FitParameter):
            raise TypeError(f"Expected FitParameter, got {type(param).__name__}")
        p = _prefix_param(param, prefix)
        if p.name in self._by_name:
            raise ValueError(f"Duplicate parameter name {p.name!r} in FitParameterTree")
        self._by_name[p.name] = len(self._params)
        self._params.append(p)
        return p

    def add_group(
        self,
        prefix: str,
        params: Union[Sequence[FitParameter], Mapping[str, Any]],
    ) -> None:
        """Add a nested group of parameters under ``prefix``."""
        for p in _flatten_param_entries(params, prefix=prefix):
            self.add(p)

    def __len__(self) -> int:
        return len(self._params)

    def __iter__(self):
        return iter(self._params)

    def __getitem__(self, key: Union[str, int]) -> FitParameter:
        if isinstance(key, str):
            return self._params[self._by_name[key]]
        return self._params[key]

    @property
    def params(self) -> Tuple[FitParameter, ...]:
        return tuple(self._params)

    @property
    def free_params(self) -> List[FitParameter]:
        """Ordered list of non-fixed parameters."""
        return [p for p in self._params if not p.fixed]

    def names(self, free_only: bool = True) -> List[str]:
        """Return ordered parameter names."""
        src = self.free_params if free_only else self._params
        return [p.name for p in src]

    def pack(self, free_only: bool = True) -> np.ndarray:
        """Pack parameter values into a contiguous float64 1D vector."""
        src = self.free_params if free_only else self._params
        return np.asarray([p.value for p in src], dtype=np.float64)

    def unpack(
        self,
        vec: Union[Sequence[float], np.ndarray],
        *,
        include_fixed: bool = True,
    ) -> Dict[str, float]:
        """Unpack a free-parameter vector into an ordered ``{name: value}`` dictionary."""
        arr = np.asarray(vec, dtype=np.float64).ravel()
        free = self.free_params
        if arr.size != len(free):
            raise ValueError(f"Expected vector of length {len(free)} (free parameters), got {arr.size}")
        free_map = {p.name: float(arr[i]) for i, p in enumerate(free)}
        out: Dict[str, float] = {}
        for p in self._params:
            if not p.fixed:
                out[p.name] = free_map[p.name]
            elif include_fixed:
                out[p.name] = float(p.value)
        return out

    def bounds(self, free_only: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(lower_bounds, upper_bounds)`` float64 arrays."""
        src = self.free_params if free_only else self._params
        if not src:
            empty = np.zeros(0, dtype=np.float64)
            return empty, empty.copy()
        lb = np.asarray([p.bounds[0] for p in src], dtype=np.float64)
        ub = np.asarray([p.bounds[1] for p in src], dtype=np.float64)
        return lb, ub

    def bounds_list(self, free_only: bool = True) -> List[Tuple[float, float]]:
        """Return list of ``(lower, upper)`` tuples."""
        src = self.free_params if free_only else self._params
        return [p.bounds for p in src]

    def spatial_mask(self, free_only: bool = True) -> np.ndarray:
        """Return boolean mask identifying spatial coordinates (subject to lambda/4 cap)."""
        src = self.free_params if free_only else self._params
        return np.asarray([bool(p.is_spatial) for p in src], dtype=bool)

    def step_scales(self, free_only: bool = True) -> np.ndarray:
        """Return positive step scales for each parameter."""
        src = self.free_params if free_only else self._params
        return np.asarray([p.effective_step_scale() for p in src], dtype=np.float64)

    def clamp(self, vec: Union[Sequence[float], np.ndarray]) -> np.ndarray:
        """Clamp free-parameter vector to parameter box bounds."""
        arr = np.asarray(vec, dtype=np.float64).ravel()
        free = self.free_params
        if arr.size != len(free):
            raise ValueError(f"Expected vector of length {len(free)}, got {arr.size}")
        if arr.size == 0:
            return arr.copy()
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("Parameter vector contains non-finite values")
        lb, ub = self.bounds(free_only=True)
        return np.clip(arr, lb, ub)

    def clamp_step(
        self,
        vec_prev: Union[Sequence[float], np.ndarray],
        vec_next: Union[Sequence[float], np.ndarray],
        max_spatial_step_A: Optional[float],
    ) -> np.ndarray:
        """Clamp ``vec_next`` to bounds and cap spatial displacement from ``vec_prev`` to ``<= max_spatial_step_A``."""
        v_prev = self.clamp(vec_prev)
        v_next = self.clamp(vec_next)
        if v_next.size == 0:
            return v_next
        if max_spatial_step_A is None:
            return v_next
        cap = _require_real_float(max_spatial_step_A, "max_spatial_step_A")
        if cap <= 0.0:
            raise ValueError(f"max_spatial_step_A must be > 0, got {cap!r}")

        mask = self.spatial_mask(free_only=True)
        if not bool(np.any(mask)):
            return v_next

        delta = v_next - v_prev
        spatial_delta = delta[mask]
        max_move = float(np.max(np.abs(spatial_delta)))
        if max_move > cap:
            scale = cap / max_move
            delta_adj = delta.copy()
            delta_adj[mask] = spatial_delta * scale
            out = self.clamp(v_prev + delta_adj)
            # Guard against rounding overshoot
            rem_move = float(np.max(np.abs(out[mask] - v_prev[mask])))
            if rem_move > cap:
                out_sp = v_prev[mask] + np.clip(out[mask] - v_prev[mask], -cap, cap)
                out[mask] = out_sp
                out = self.clamp(out)
            return out
        return v_next

    def to_lmfit_params(self) -> Any:
        """Convert to ``lmfit.Parameters`` (lazy-imports ``lmfit``)."""
        try:
            import lmfit  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "lmfit is required for FitParameterTree.to_lmfit_params(); "
                "install it with `pip install lmfit`."
            ) from exc

        params = lmfit.Parameters()
        for p in self._params:
            lo, hi = p.bounds
            params.add(
                p.name,
                value=float(p.value),
                vary=not p.fixed,
                min=-math.inf if math.isinf(lo) and lo < 0 else float(lo),
                max=math.inf if math.isinf(hi) and hi > 0 else float(hi),
            )
        return params

    def as_dict(self) -> Dict[str, Any]:
        return {
            "schema": "korringa.fit_params/v1",
            "parameters": [p.as_dict() for p in self._params],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FitParameterTree":
        raw_list = data.get("parameters", data.get("params"))
        if raw_list is None:
            raise ValueError("Dictionary must contain 'parameters' list")
        return cls([FitParameter.from_dict(item) for item in raw_list])


# ---------------------------------------------------------------------------
# Configuration & Result Containers
# ---------------------------------------------------------------------------

_VALID_LOSS_MODES = frozenset({"pendry_rp", "r_chi", "mse", "poisson_nll", "custom"})


@dataclass
class FitConfig:
    """Hybrid CMA-ES -> L-BFGS-B inverse fitting configuration."""

    loss_mode: str = "pendry_rp"
    use_cma: bool = True
    cma_max_evals: int = 80
    cma_popsize: Optional[int] = None
    cma_sigma0: float = 0.15
    prefer_external_cma: bool = True
    use_lbfgs: bool = True
    lbfgs_max_iters: int = 40
    lbfgs_ftol: float = 1e-8
    lbfgs_gtol: float = 1e-6
    prefer_scipy_lbfgs: bool = True
    enforce_wavelength_step_cap: bool = True
    kinetic_energy_eV: float = 150.0
    v0_eV: float = 10.0
    step_cap_fraction: float = 0.25
    vi: float = 4.0
    n_idp_override: Optional[float] = None
    fd_hessian_eps: float = 1e-4
    seed: int = 42
    # Optional BOSS (Bayesian Optimization Structure Search, aalto-boss) Stage-1 options
    use_boss: bool = False
    boss_initpts: int = 8
    boss_iterpts: int = 20
    boss_kernel: str = "rbf"
    boss_backend: str = "auto"
    boss_yrange: Tuple[float, float] = (0.0, 2.0)
    boss_acqf: str = "elcb"
    verify_prescreen: bool = True
    verify_penalty: float = 2.0
    mlip_prior: Optional[Any] = None

    def __post_init__(self) -> None:
        mode = str(self.loss_mode).strip().lower()
        if mode not in _VALID_LOSS_MODES:
            raise ValueError(
                f"Unsupported loss_mode={self.loss_mode!r}; expected one of {sorted(_VALID_LOSS_MODES)}"
            )
        self.loss_mode = mode
        self.use_cma = bool(self.use_cma)
        self.cma_max_evals = int(self.cma_max_evals)
        if self.cma_max_evals < 0:
            raise ValueError(f"cma_max_evals must be >= 0, got {self.cma_max_evals}")
        if self.cma_popsize is not None:
            self.cma_popsize = int(self.cma_popsize)
            if self.cma_popsize < 2:
                raise ValueError(f"cma_popsize must be >= 2, got {self.cma_popsize}")
        self.cma_sigma0 = _require_real_float(self.cma_sigma0, "cma_sigma0")
        if self.cma_sigma0 <= 0.0:
            raise ValueError(f"cma_sigma0 must be > 0, got {self.cma_sigma0}")
        self.prefer_external_cma = bool(self.prefer_external_cma)

        self.use_lbfgs = bool(self.use_lbfgs)
        self.lbfgs_max_iters = int(self.lbfgs_max_iters)
        if self.lbfgs_max_iters < 0:
            raise ValueError(f"lbfgs_max_iters must be >= 0, got {self.lbfgs_max_iters}")
        self.lbfgs_ftol = _require_real_float(self.lbfgs_ftol, "lbfgs_ftol")
        self.lbfgs_gtol = _require_real_float(self.lbfgs_gtol, "lbfgs_gtol")
        if self.lbfgs_ftol < 0.0 or self.lbfgs_gtol < 0.0:
            raise ValueError("lbfgs_ftol and lbfgs_gtol must be >= 0")
        self.prefer_scipy_lbfgs = bool(self.prefer_scipy_lbfgs)

        self.enforce_wavelength_step_cap = bool(self.enforce_wavelength_step_cap)
        self.kinetic_energy_eV = _require_real_float(self.kinetic_energy_eV, "kinetic_energy_eV")
        if self.kinetic_energy_eV <= 0.0:
            raise ValueError(f"kinetic_energy_eV must be > 0, got {self.kinetic_energy_eV}")
        self.v0_eV = _require_real_float(self.v0_eV, "v0_eV")
        self.step_cap_fraction = _require_real_float(self.step_cap_fraction, "step_cap_fraction")
        if self.step_cap_fraction <= 0.0:
            raise ValueError(f"step_cap_fraction must be > 0, got {self.step_cap_fraction}")

        self.vi = _require_real_float(self.vi, "vi")
        if self.vi <= 0.0:
            raise ValueError(f"vi must be > 0, got {self.vi}")
        if self.n_idp_override is not None:
            nidp = _require_real_float(self.n_idp_override, "n_idp_override")
            if nidp <= 0.0:
                raise ValueError(f"n_idp_override must be > 0, got {nidp}")
            self.n_idp_override = nidp
        self.fd_hessian_eps = _require_real_float(self.fd_hessian_eps, "fd_hessian_eps")
        if self.fd_hessian_eps <= 0.0:
            raise ValueError(f"fd_hessian_eps must be > 0, got {self.fd_hessian_eps}")
        self.seed = int(self.seed)
        self.use_boss = bool(self.use_boss)
        self.boss_initpts = int(self.boss_initpts)
        self.boss_iterpts = int(self.boss_iterpts)
        if self.boss_initpts < 1:
            raise ValueError(f"boss_initpts must be >= 1, got {self.boss_initpts}")
        if self.boss_iterpts < 0:
            raise ValueError(f"boss_iterpts must be >= 0, got {self.boss_iterpts}")
        self.boss_kernel = str(self.boss_kernel).strip().lower() or "rbf"
        self.boss_backend = str(self.boss_backend).strip().lower() or "auto"
        self.boss_acqf = str(self.boss_acqf).strip().lower() or "elcb"
        if len(self.boss_yrange) != 2:
            raise ValueError("boss_yrange must be a 2-tuple (ymin, ymax)")
        y0 = _require_real_float(self.boss_yrange[0], "boss_yrange[0]")
        y1 = _require_real_float(self.boss_yrange[1], "boss_yrange[1]")
        if y1 <= y0:
            raise ValueError(f"boss_yrange upper ({y1}) must exceed lower ({y0})")
        self.boss_yrange = (y0, y1)
        self.verify_prescreen = bool(self.verify_prescreen)
        self.verify_penalty = _require_real_float(self.verify_penalty, "verify_penalty")

    def effective_step_cap_A(self) -> float:
        """Compute spatial step cap in Angstroms using ``step_cap_fraction * lambda_e``."""
        base_quarter = wavelength_step_cap_A(self.kinetic_energy_eV, self.v0_eV)
        return (self.step_cap_fraction / 0.25) * base_quarter


def _build_model_bias_caveat(pendry_rp: Optional[float]) -> str:
    rp_note = (
        f" (observed Pendry R_P = {pendry_rp:.4f} > 0)"
        if pendry_rp is not None and math.isfinite(pendry_rp) and pendry_rp > 0.0
        else ""
    )
    return (
        f"SCIENTIFIC MODEL-BIAS CAVEAT{rp_note}: When Pendry R_P > 0, systematic "
        "model errors (muffin-tin potential approximation, inelastic mean-free-path "
        "and inner-potential V0(E) dispersion, surface barrier shape, and thermal "
        "multiple-scattering approximations) typically dominate statistical parameter "
        "uncertainties derived from the local Fisher/Hessian inverse."
    )


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


@dataclass
class FitResult:
    """Complete outcome, uncertainty quantification, and diagnostics from inverse fitting."""

    best_params: Dict[str, float]
    best_vector: np.ndarray
    param_names: List[str]
    loss: float
    pendry_rp: Optional[float]
    n_evals: int
    n_iters: int
    converged: bool
    n_idp: float
    aic: float
    bic: float
    param_errors: np.ndarray
    cov_matrix: np.ndarray
    corr_matrix: np.ndarray
    kappa_fisher: float
    model_bias_caveat: str
    max_spatial_step_taken_A: float
    wavelength_step_cap_A: float
    history: List[Dict[str, Any]] = field(default_factory=list)
    boss_minima: Optional[List[Dict[str, Any]]] = None
    boss_surrogate: Optional[Dict[str, Any]] = None
    mlip_summary: Optional[Dict[str, Any]] = None

    def write_errors_csv(self, path: Union[str, Path]) -> Path:
        """Write ``errors.csv`` with ``name,value,stderr,lower,upper`` and ``Corr_ij`` matrix."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        vec = np.asarray(self.best_vector, dtype=np.float64).ravel()
        errs = np.asarray(self.param_errors, dtype=np.float64).ravel()
        corr = np.asarray(self.corr_matrix, dtype=np.float64)

        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(["name", "value", "stderr", "lower", "upper"])
        for idx, name in enumerate(self.param_names):
            val = float(vec[idx])
            err = float(errs[idx]) if idx < errs.size else float("nan")
            lo = val - err if math.isfinite(err) else float("nan")
            hi = val + err if math.isfinite(err) else float("nan")
            writer.writerow([name, f"{val:.10g}", f"{err:.10g}", f"{lo:.10g}", f"{hi:.10g}"])

        writer.writerow([])
        writer.writerow(["# Correlation Matrix Corr_ij"])
        writer.writerow(["Corr_ij", *self.param_names])
        for i, name in enumerate(self.param_names):
            row = [name] + [f"{float(corr[i, j]):.8f}" for j in range(len(self.param_names))]
            writer.writerow(row)

        out_path.write_text(buf.getvalue(), encoding="utf-8")
        return out_path

    def write_history_info(self, path: Union[str, Path]) -> Path:
        """Write human-readable ``history.info`` with AIC, BIC, n_idp, kappa(F), caveat, and history."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        vec = np.asarray(self.best_vector, dtype=np.float64).ravel()
        errs = np.asarray(self.param_errors, dtype=np.float64).ravel()
        clamped_entries = [h for h in self.history if bool(h.get("clamped", False))]

        lines: List[str] = [
            "# korringa Inverse Fit History & Statistical Diagnostics (history.info)",
            "",
            "[Summary]",
            f"loss = {self.loss:.12g}",
            f"pendry_rp = {'N/A' if self.pendry_rp is None else f'{self.pendry_rp:.12g}'}",
            f"n_evals = {self.n_evals}",
            f"n_iters = {self.n_iters}",
            f"converged = {self.converged}",
            f"n_idp = {self.n_idp:.8g}",
            f"AIC = {self.aic:.10g}",
            f"BIC = {self.bic:.10g}",
            f"kappa(F) = {self.kappa_fisher:.10g}",
            f"wavelength_step_cap_A = {self.wavelength_step_cap_A:.10g}",
            f"max_spatial_step_taken_A = {self.max_spatial_step_taken_A:.10g}",
            f"step_cap_clamped_count = {len(clamped_entries)}",
            "",
            "[Model Bias Caveat]",
            self.model_bias_caveat,
            "",
            "[Parameters]",
            "name,value,stderr,lower,upper",
        ]
        for idx, name in enumerate(self.param_names):
            val = float(vec[idx])
            err = float(errs[idx]) if idx < errs.size else float("nan")
            lo = val - err if math.isfinite(err) else float("nan")
            hi = val + err if math.isfinite(err) else float("nan")
            lines.append(f"{name},{val:.10g},{err:.10g},{lo:.10g},{hi:.10g}")

        lines.extend(["", "[Step-Cap Log]"])
        if not clamped_entries:
            lines.append("No candidate spatial steps required wavelength lambda/4 clamping.")
        else:
            lines.append("eval_idx,stage,spatial_step_A,wavelength_step_cap_A,loss")
            for h in clamped_entries:
                lines.append(
                    f"{int(h.get('eval_idx', -1))},{h.get('stage', '')},"
                    f"{float(h.get('spatial_step_A', 0.0)):.8g},"
                    f"{self.wavelength_step_cap_A:.8g},"
                    f"{float(h.get('loss', math.nan)):.10g}"
                )

        lines.extend(
            ["", "[Iteration History]", "eval_idx,stage,loss,step_norm,spatial_step_A,clamped,params"]
        )
        for h in self.history:
            p_str = json.dumps(_json_safe(h.get("params", {})), separators=(",", ":"))
            lines.append(
                f"{int(h.get('eval_idx', -1))},{h.get('stage', '')},"
                f"{float(h.get('loss', math.nan)):.10g},"
                f"{float(h.get('step_norm', 0.0)):.8g},"
                f"{float(h.get('spatial_step_A', 0.0)):.8g},"
                f"{bool(h.get('clamped', False))},{p_str}"
            )

        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out_path

    def to_dict(self) -> Dict[str, Any]:
        return _json_safe(asdict(self))

    def summary(self) -> str:
        lines = [
            f"korringa FitResult: loss={self.loss:.6g}"
            + (f", R_P={self.pendry_rp:.5f}" if self.pendry_rp is not None else "")
            + f", n_evals={self.n_evals}, n_iters={self.n_iters}, converged={self.converged}",
            f"  n_idp={self.n_idp:.3f}, AIC={self.aic:.4f}, BIC={self.bic:.4f}, kappa(F)={self.kappa_fisher:.3e}",
            f"  spatial step cap={self.wavelength_step_cap_A:.4f} A, max taken={self.max_spatial_step_taken_A:.4f} A",
        ]
        for idx, name in enumerate(self.param_names):
            val = float(self.best_vector[idx])
            err = float(self.param_errors[idx]) if idx < self.param_errors.size else float("nan")
            lines.append(f"  {name}: {val:.6g} +/- {err:.3g}")
        lines.append(f"  {self.model_bias_caveat}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Internal Objective Adapter & Pure-NumPy Optimizers
# ---------------------------------------------------------------------------


def _parse_obj_output(raw: Any) -> Tuple[float, Optional[float]]:
    if isinstance(raw, Mapping):
        loss = float(raw["loss"])
        rp = None if raw.get("pendry_rp") is None else float(raw["pendry_rp"])
        return loss, rp
    if isinstance(raw, tuple) and len(raw) == 2:
        return float(np.asarray(raw[0], dtype=np.float64).item()), (
            None if raw[1] is None else float(np.asarray(raw[1], dtype=np.float64).item())
        )
    return float(np.asarray(raw, dtype=np.float64).item()), None


class _FitObjectiveTracker:
    """Tracks evaluations, history, best state, and enforces lambda/4 spatial step caps."""

    def __init__(
        self,
        objective_fn: Callable[[Any], Any],
        param_tree: FitParameterTree,
        config: FitConfig,
        *,
        jac_fn: Optional[Callable[[Any], Any]] = None,
    ) -> None:
        self.objective_fn = objective_fn
        self.param_tree = param_tree
        self.config = config
        self.jac_fn = jac_fn
        self.free_names = param_tree.names(free_only=True)
        self.spatial_mask = param_tree.spatial_mask(free_only=True)
        self.lb, self.ub = param_tree.bounds(free_only=True)
        self.cap_A: Optional[float] = (
            config.effective_step_cap_A() if config.enforce_wavelength_step_cap else None
        )
        self.wavelength_cap_A = config.effective_step_cap_A()
        self.accepts_dict = False

        self.history: List[Dict[str, Any]] = []
        self.n_evals = 0
        self.max_spatial_step_taken_A = 0.0
        self.best_x = param_tree.clamp(param_tree.pack(free_only=True))
        self.best_loss = math.inf
        self.best_rp: Optional[float] = None

    def _call_raw(self, x: np.ndarray) -> Tuple[float, Optional[float]]:
        if self.accepts_dict:
            raw = self.objective_fn(self.param_tree.unpack(x))
            return _parse_obj_output(raw)
        try:
            raw = self.objective_fn(x.copy())
            return _parse_obj_output(raw)
        except IndexError:
            if self.n_evals == 0:
                raw = self.objective_fn(self.param_tree.unpack(x))
                self.accepts_dict = True
                return _parse_obj_output(raw)
            raise

    def call_raw_unlogged(self, x: np.ndarray) -> float:
        x_c = self.param_tree.clamp(x)
        loss, _ = self._call_raw(x_c)
        return loss

    def call_jac(self, x: np.ndarray) -> Optional[np.ndarray]:
        if self.jac_fn is None:
            return None
        x_c = self.param_tree.clamp(x)
        arg = self.param_tree.unpack(x_c) if self.accepts_dict else x_c.copy()
        raw = self.jac_fn(arg)
        if isinstance(raw, Mapping):
            return np.asarray([float(raw[n]) for n in self.free_names], dtype=np.float64)
        return np.asarray(raw, dtype=np.float64).ravel()

    def evaluate(
        self,
        x_cand: np.ndarray,
        x_ref: np.ndarray,
        *,
        stage: str,
        clamped_override: bool = False,
    ) -> Tuple[float, np.ndarray]:
        """Clamp ``x_cand`` relative to ``x_ref``, evaluate objective, and log history.

        Global Bayesian optimization stages (``stage in ('boss', 'boss_glmin')``) evaluate
        candidates directly inside ``[lb, ub]`` without local ``lambda_e / 4`` step clamping
        so the Gaussian-process surrogate never observes aliased objective values.
        """
        x_ref_c = self.param_tree.clamp(x_ref)
        x_raw_bounded = self.param_tree.clamp(x_cand)
        is_global_bo = stage in ("boss", "boss_glmin")
        eff_cap = None if is_global_bo else self.cap_A
        x_exec = self.param_tree.clamp_step(x_ref_c, x_raw_bounded, eff_cap)

        clamped = bool(clamped_override)
        if eff_cap is not None and bool(np.any(self.spatial_mask)):
            raw_sp = float(np.max(np.abs((x_raw_bounded - x_ref_c)[self.spatial_mask])))
            if raw_sp > eff_cap + 1e-12:
                clamped = True

        loss, rp = self._call_raw(x_exec)
        if not math.isfinite(loss):
            loss = 1e30

        delta = x_exec - x_ref_c
        step_norm = float(np.linalg.norm(delta))
        spatial_step = (
            float(np.max(np.abs(delta[self.spatial_mask]))) if bool(np.any(self.spatial_mask)) else 0.0
        )
        if stage != "init" and spatial_step > self.max_spatial_step_taken_A:
            self.max_spatial_step_taken_A = spatial_step

        eval_idx = self.n_evals
        self.n_evals += 1
        params_dict = self.param_tree.unpack(x_exec)

        self.history.append(
            {
                "stage": stage,
                "eval_idx": eval_idx,
                "loss": float(loss),
                "step_norm": step_norm,
                "spatial_step_A": spatial_step,
                "clamped": clamped,
                "params": params_dict,
            }
        )

        if loss < self.best_loss:
            self.best_loss = float(loss)
            self.best_rp = rp
            self.best_x = x_exec.copy()

        return float(loss), x_exec


def _fd_gradient(
    tracker: _FitObjectiveTracker,
    x: np.ndarray,
    *,
    eps_rel: float = 1e-6,
) -> np.ndarray:
    """Bounds-respecting central (or one-sided at boundary) finite-difference gradient."""
    n = x.size
    grad = np.zeros(n, dtype=np.float64)
    lb, ub = tracker.lb, tracker.ub
    cap = tracker.cap_A
    sp_mask = tracker.spatial_mask

    f0: Optional[float] = None
    for i in range(n):
        h = eps_rel * max(1.0, abs(float(x[i])))
        if cap is not None and sp_mask[i]:
            h = min(h, 0.25 * cap)
        can_plus = (x[i] + h) <= ub[i]
        can_minus = (x[i] - h) >= lb[i]
        if can_plus and can_minus:
            xp = x.copy()
            xm = x.copy()
            xp[i] += h
            xm[i] -= h
            grad[i] = (tracker.call_raw_unlogged(xp) - tracker.call_raw_unlogged(xm)) / (2.0 * h)
        elif can_plus:
            if f0 is None:
                f0 = tracker.call_raw_unlogged(x)
            xp = x.copy()
            xp[i] += h
            grad[i] = (tracker.call_raw_unlogged(xp) - f0) / h
        elif can_minus:
            if f0 is None:
                f0 = tracker.call_raw_unlogged(x)
            xm = x.copy()
            xm[i] -= h
            grad[i] = (f0 - tracker.call_raw_unlogged(xm)) / h
        else:
            grad[i] = 0.0
    return grad


def _grad_eval(tracker: _FitObjectiveTracker, x: np.ndarray) -> np.ndarray:
    g = tracker.call_jac(x)
    if g is not None:
        return g
    return _fd_gradient(tracker, x)


def _run_cma_stage(
    tracker: _FitObjectiveTracker,
    x0: np.ndarray,
    config: FitConfig,
) -> Tuple[np.ndarray, int, bool]:
    """Run Stage 1 CMA-ES (external `cma` if enabled & installed, else pure-NumPy)."""
    n = x0.size
    if n == 0 or not config.use_cma or config.cma_max_evals <= 0:
        return x0.copy(), 0, False

    scales = tracker.param_tree.step_scales(free_only=True)
    popsize = (
        int(config.cma_popsize)
        if config.cma_popsize is not None
        else max(4, 4 + int(math.floor(3.0 * math.log(max(n, 1)))))
    )

    if config.prefer_external_cma:
        try:
            import cma  # type: ignore[import-not-found]

            return _run_external_cma(tracker, x0, scales, popsize, config, cma)
        except ImportError:
            pass

    return _run_numpy_cma(tracker, x0, scales, popsize, config)


def _run_external_cma(
    tracker: _FitObjectiveTracker,
    x0: np.ndarray,
    scales: np.ndarray,
    popsize: int,
    config: FitConfig,
    cma_mod: Any,
) -> Tuple[np.ndarray, int, bool]:
    n = x0.size
    lb_norm = (tracker.lb - x0) / scales
    ub_norm = (tracker.ub - x0) / scales
    opts: Dict[str, Any] = {
        "popsize": popsize,
        "maxfevals": int(config.cma_max_evals),
        "seed": int(config.seed),
        "verbose": -9,
        "verb_log": 0,
        "bounds": [lb_norm.tolist(), ub_norm.tolist()],
    }
    if n == 1:
        # pycma requires special handling for 1D or works with sigma0
        opts["CMA_diagonal"] = True
    es = cma_mod.CMAEvolutionStrategy(np.zeros(n, dtype=np.float64), float(config.cma_sigma0), opts)
    evals_used = 0
    iters = 0
    mean_x = x0.copy()
    while not es.stop() and evals_used < config.cma_max_evals:
        iters += 1
        ask_norm = es.ask()
        if evals_used + len(ask_norm) > config.cma_max_evals:
            ask_norm = ask_norm[: config.cma_max_evals - evals_used]
        if not ask_norm:
            break
        tell_norm = []
        losses = []
        for z in ask_norm:
            cand_raw = x0 + scales * np.asarray(z, dtype=np.float64)
            loss_k, x_exec = tracker.evaluate(cand_raw, mean_x, stage="cma_es")
            tell_norm.append((x_exec - x0) / scales)
            losses.append(loss_k)
            evals_used += 1
        if len(tell_norm) == es.popsize:
            es.tell(tell_norm, losses)
            raw_mean_x = x0 + scales * np.asarray(es.mean, dtype=np.float64)
            mean_x = tracker.param_tree.clamp_step(mean_x, raw_mean_x, tracker.cap_A)
        else:
            mean_x = tracker.best_x.copy()
            break
    converged = bool(es.stop()) and tracker.best_loss < math.inf
    return tracker.best_x.copy(), iters, converged


def _run_numpy_cma(
    tracker: _FitObjectiveTracker,
    x0: np.ndarray,
    scales: np.ndarray,
    popsize: int,
    config: FitConfig,
) -> Tuple[np.ndarray, int, bool]:
    """Pure-NumPy (mu, lambda) CMA-ES in scaled coordinates with strict lambda/4 clamping."""
    n = x0.size
    rng = np.random.default_rng(config.seed)
    lam = max(4, popsize)
    mu = max(1, lam // 2)

    raw_w = np.array([math.log(mu + 0.5) - math.log(i + 1) for i in range(mu)], dtype=np.float64)
    weights = raw_w / np.sum(raw_w)
    mu_eff = 1.0 / float(np.sum(weights * weights))

    cc = (4.0 + mu_eff / n) / (n + 4.0 + 2.0 * mu_eff / n)
    cs = (mu_eff + 2.0) / (n + mu_eff + 5.0)
    c1 = 2.0 / ((n + 1.3) ** 2 + mu_eff)
    cmu = min(1.0 - c1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n + 2.0) ** 2 + mu_eff))
    damps = 1.0 + 2.0 * max(0.0, math.sqrt((mu_eff - 1.0) / (n + 1.0)) - 1.0) + cs
    chi_n = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

    mean_x = tracker.param_tree.clamp(x0)
    sigma = float(config.cma_sigma0)
    pc = np.zeros(n, dtype=np.float64)
    ps = np.zeros(n, dtype=np.float64)
    cov = np.eye(n, dtype=np.float64)

    evals_used = 0
    iters = 0
    converged = False
    prev_best = tracker.best_loss

    while evals_used < config.cma_max_evals:
        iters += 1
        cov_sym = 0.5 * (cov + cov.T)
        eigvals, eigvecs = np.linalg.eigh(cov_sym)
        eigvals = np.maximum(eigvals, 1e-24)
        inv_sqrt_d = 1.0 / np.sqrt(eigvals)
        sqrt_d = np.sqrt(eigvals)

        k_batch = min(lam, config.cma_max_evals - evals_used)
        cand_x = np.empty((k_batch, n), dtype=np.float64)
        cand_f = np.empty(k_batch, dtype=np.float64)

        for k in range(k_batch):
            z = rng.standard_normal(n)
            y = eigvecs @ (sqrt_d * z)
            x_raw = mean_x + sigma * scales * y
            loss_k, x_exec = tracker.evaluate(x_raw, mean_x, stage="cma_es")
            cand_x[k] = x_exec
            cand_f[k] = loss_k
            evals_used += 1

        order = np.argsort(cand_f, kind="mergesort")
        mu_use = min(mu, k_batch)
        w_use = weights[:mu_use]
        w_use = w_use / np.sum(w_use)

        old_mean = mean_x
        top_steps = (cand_x[order[:mu_use]] - old_mean[None, :]) / np.maximum(sigma * scales[None, :], 1e-18)
        y_w = np.sum(w_use[:, None] * top_steps, axis=0)
        raw_new_mean = old_mean + sigma * scales * y_w
        mean_x = tracker.param_tree.clamp_step(old_mean, raw_new_mean, tracker.cap_A)

        inv_sqrt_c_yw = eigvecs @ (inv_sqrt_d * (eigvecs.T @ y_w))
        ps = (1.0 - cs) * ps + math.sqrt(cs * (2.0 - cs) * mu_eff) * inv_sqrt_c_yw
        ps_norm = float(np.linalg.norm(ps))
        hsig_thresh = (1.4 + 2.0 / (n + 1.0)) * chi_n * math.sqrt(max(1e-12, 1.0 - (1.0 - cs) ** (2 * iters)))
        hsig = 1.0 if ps_norm < hsig_thresh else 0.0

        pc = (1.0 - cc) * pc + hsig * math.sqrt(cc * (2.0 - cc) * mu_eff) * y_w
        rank_mu = np.zeros((n, n), dtype=np.float64)
        for j in range(mu_use):
            yj = top_steps[j]
            rank_mu += float(w_use[j]) * np.outer(yj, yj)

        cov = (
            (1.0 - c1 - cmu) * cov_sym
            + c1 * (np.outer(pc, pc) + (1.0 - hsig) * cc * (2.0 - cc) * cov_sym)
            + cmu * rank_mu
        )
        sigma = sigma * math.exp(min(1.0, max(-1.0, (cs / damps) * (ps_norm / chi_n - 1.0))))
        sigma = float(min(max(sigma, 1e-12), 1e3))

        rel_impr = abs(prev_best - tracker.best_loss) / max(abs(prev_best), abs(tracker.best_loss), 1.0)
        prev_best = tracker.best_loss
        if sigma < 1e-5 or (
            iters >= 4 and float(np.ptp(cand_f)) <= config.lbfgs_ftol and rel_impr <= config.lbfgs_ftol
        ):
            converged = True
            break

    return tracker.best_x.copy(), iters, converged


def _run_lbfgs_stage(
    tracker: _FitObjectiveTracker,
    x_start: np.ndarray,
    config: FitConfig,
) -> Tuple[np.ndarray, int, bool]:
    """Run Stage 2 local refinement (SciPy L-BFGS-B with trust-region cap, or pure-NumPy)."""
    n = x_start.size
    if n == 0 or not config.use_lbfgs or config.lbfgs_max_iters <= 0:
        return x_start.copy(), 0, False

    x_init = tracker.param_tree.clamp(x_start)
    f_init = tracker.call_raw_unlogged(x_init)
    g_init = _grad_eval(tracker, x_init)
    g_init_norm = _projected_grad_norm(x_init, g_init, tracker.lb, tracker.ub)
    if 0.0 < abs(f_init) < 1e-5 and 0.0 < g_init_norm < 1e-4:
        obj_scale = 1.0 / max(abs(f_init), g_init_norm, 1e-30)
    else:
        obj_scale = 1.0

    if config.prefer_scipy_lbfgs:
        try:
            from scipy import optimize as sp_opt  # type: ignore[import-not-found]

            return _run_scipy_lbfgs(tracker, x_init, config, sp_opt, obj_scale=obj_scale)
        except ImportError:
            pass

    return _run_numpy_lbfgs(tracker, x_init, config, obj_scale=obj_scale)


def _run_scipy_lbfgs(
    tracker: _FitObjectiveTracker,
    x_start: np.ndarray,
    config: FitConfig,
    sp_opt: Any,
    *,
    obj_scale: float = 1.0,
) -> Tuple[np.ndarray, int, bool]:
    """SciPy L-BFGS-B wrapped in a lambda/4 spatial trust-region box."""
    x_curr = tracker.param_tree.clamp(x_start)
    cap = tracker.cap_A
    sp_mask = tracker.spatial_mask
    has_spatial = bool(np.any(sp_mask)) and cap is not None

    total_iters = 0
    converged = False
    iters_budget = int(config.lbfgs_max_iters)

    while total_iters < iters_budget:
        anchor = x_curr.copy()
        if has_spatial:
            assert cap is not None
            tr_lb = tracker.lb.copy()
            tr_ub = tracker.ub.copy()
            tr_lb[sp_mask] = np.maximum(tr_lb[sp_mask], anchor[sp_mask] - cap)
            tr_ub[sp_mask] = np.minimum(tr_ub[sp_mask], anchor[sp_mask] + cap)
            bounds = list(zip(tr_lb.tolist(), tr_ub.tolist()))
        else:
            bounds = list(zip(tracker.lb.tolist(), tracker.ub.tolist()))

        def _fun_and_grad(x_vec: np.ndarray, _anchor: np.ndarray = anchor) -> Tuple[float, np.ndarray]:
            val, x_exec = tracker.evaluate(x_vec, _anchor, stage="lbfgs_b")
            g = _grad_eval(tracker, x_exec)
            return val * obj_scale, g * obj_scale

        rem_iters = max(1, iters_budget - total_iters)
        res = sp_opt.minimize(
            _fun_and_grad,
            anchor,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={
                "maxiter": rem_iters,
                "ftol": float(config.lbfgs_ftol),
                "gtol": float(config.lbfgs_gtol),
            },
        )
        nit = max(1, int(getattr(res, "nit", 1)))
        total_iters += nit
        x_next = tracker.param_tree.clamp_step(anchor, np.asarray(res.x, dtype=np.float64), cap)

        hit_tr_boundary = False
        if has_spatial:
            assert cap is not None
            dx_sp = np.abs(x_next[sp_mask] - anchor[sp_mask])
            at_cap = dx_sp >= (cap - 1e-9)
            not_global_bound = (x_next[sp_mask] > tracker.lb[sp_mask] + 1e-9) & (
                x_next[sp_mask] < tracker.ub[sp_mask] - 1e-9
            )
            hit_tr_boundary = bool(np.any(at_cap & not_global_bound))
            if hit_tr_boundary and tracker.history:
                tracker.history[-1]["clamped"] = True

        x_curr = x_next
        if bool(getattr(res, "success", False)) and not hit_tr_boundary:
            converged = True
            break
        if float(np.linalg.norm(x_curr - anchor)) <= 1e-12:
            converged = bool(getattr(res, "success", False))
            break

    return tracker.best_x.copy(), total_iters, converged


def _projected_grad_norm(x: np.ndarray, g: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> float:
    proj = np.clip(x - g, lb, ub)
    return float(np.max(np.abs(proj - x)))


def _run_numpy_lbfgs(
    tracker: _FitObjectiveTracker,
    x_start: np.ndarray,
    config: FitConfig,
    *,
    obj_scale: float = 1.0,
) -> Tuple[np.ndarray, int, bool]:
    """Pure-NumPy projected L-BFGS-B with two-loop recursion, Armijo backtracking, and lambda/4 cap."""
    lb, ub = tracker.lb, tracker.ub
    cap = tracker.cap_A
    sp_mask = tracker.spatial_mask
    has_spatial = bool(np.any(sp_mask)) and cap is not None

    x = tracker.param_tree.clamp(x_start)
    f_raw, x = tracker.evaluate(x, x, stage="lbfgs_b")
    f = f_raw * obj_scale
    g = _grad_eval(tracker, x) * obj_scale

    m_mem = 10
    s_hist: deque[np.ndarray] = deque(maxlen=m_mem)
    y_hist: deque[np.ndarray] = deque(maxlen=m_mem)
    rho_hist: deque[float] = deque(maxlen=m_mem)

    iters = 0
    converged = False

    for _ in range(config.lbfgs_max_iters):
        pg_norm = _projected_grad_norm(x, g, lb, ub)
        if pg_norm <= config.lbfgs_gtol:
            converged = True
            break

        iters += 1
        eps_act = min(1e-8, 0.1 * float(np.linalg.norm(np.clip(x - g, lb, ub) - x)))
        at_lb = (x <= lb + eps_act) & (g > 0.0)
        at_ub = (x >= ub - eps_act) & (g < 0.0)
        free_mask = ~(at_lb | at_ub)

        # Two-loop L-BFGS recursion restricted to active-free subspace
        q = np.where(free_mask, g, 0.0)
        k_mem = len(s_hist)
        alphas = [0.0] * k_mem
        for idx in range(k_mem - 1, -1, -1):
            a_i = rho_hist[idx] * float(np.dot(s_hist[idx], q))
            alphas[idx] = a_i
            q = q - a_i * y_hist[idx]

        if k_mem > 0:
            s_last = s_hist[-1]
            y_last = y_hist[-1]
            yy = float(np.dot(y_last, y_last))
            gamma = float(np.dot(s_last, y_last)) / yy if yy > 1e-30 else 1.0
            gamma = max(min(gamma, 1e6), 1e-6)
        else:
            gamma = 1.0
        r = gamma * q
        for idx in range(k_mem):
            b_i = rho_hist[idx] * float(np.dot(y_hist[idx], r))
            r = r + s_hist[idx] * (alphas[idx] - b_i)

        d = np.where(free_mask, -r, 0.0)
        if float(np.dot(g, d)) >= -1e-16 * max(float(np.linalg.norm(g)) * float(np.linalg.norm(d)), 1.0):
            # Fallback to projected steepest descent
            d = np.clip(x - g, lb, ub) - x

        if float(np.linalg.norm(d)) <= 1e-15:
            converged = True
            break

        alpha0 = 1.0
        clamped_step = False
        if has_spatial:
            assert cap is not None
            max_sp_d = float(np.max(np.abs(d[sp_mask])))
            if max_sp_d > cap:
                alpha0 = cap / max_sp_d
                clamped_step = True

        # Armijo backtracking line search along projected path
        accepted = False
        alpha = alpha0
        x_new = x
        f_new = f
        c1 = 1e-4

        for ls_idx in range(25):
            x_trial_raw = tracker.param_tree.clamp(x + alpha * d)
            f_trial_raw, x_trial = tracker.evaluate(
                x_trial_raw, x, stage="lbfgs_b", clamped_override=(clamped_step and ls_idx == 0)
            )
            f_trial = f_trial_raw * obj_scale
            step_vec = x_trial - x
            slope = float(np.dot(g, step_vec))
            if f_trial <= f + c1 * min(0.0, slope):
                x_new = x_trial
                f_new = f_trial
                accepted = True
                break
            alpha *= 0.5
            if float(np.max(np.abs(alpha * d))) < 1e-14:
                break

        if not accepted:
            if k_mem > 0:
                s_hist.clear()
                y_hist.clear()
                rho_hist.clear()
                continue
            break

        g_new = _grad_eval(tracker, x_new) * obj_scale
        s_k = np.where(free_mask, x_new - x, 0.0)
        y_k = np.where(free_mask, g_new - g, 0.0)
        sy = float(np.dot(s_k, y_k))
        if sy > 1e-12 * float(np.linalg.norm(s_k)) * float(np.linalg.norm(y_k)):
            s_hist.append(s_k)
            y_hist.append(y_k)
            rho_hist.append(1.0 / sy)

        rel_df = abs(f - f_new) / max(abs(f), abs(f_new), 1.0)
        step_dx = float(np.max(np.abs(x_new - x)))
        x = x_new
        f = f_new
        g = g_new

        if _projected_grad_norm(x, g, lb, ub) <= config.lbfgs_gtol:
            converged = True
            break
        if rel_df <= config.lbfgs_ftol and step_dx <= 1e-12:
            converged = True
            break

    return tracker.best_x.copy(), iters, converged


# ---------------------------------------------------------------------------
# Hessian / Fisher Information & Statistical Diagnostics
# ---------------------------------------------------------------------------


def _compute_fisher_hessian(
    tracker: _FitObjectiveTracker,
    x_opt: np.ndarray,
    config: FitConfig,
    *,
    hess_fn: Optional[Callable[[Any], Any]] = None,
) -> np.ndarray:
    """Evaluate Hessian / Fisher matrix F at x_opt."""
    n = x_opt.size
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)

    if hess_fn is not None:
        arg = tracker.param_tree.unpack(x_opt) if tracker.accepts_dict else x_opt.copy()
        h_mat = np.asarray(hess_fn(arg), dtype=np.float64)
        if h_mat.shape != (n, n):
            raise ValueError(f"hess_fn returned shape {h_mat.shape}, expected ({n}, {n})")
        return 0.5 * (h_mat + h_mat.T)

    lb, ub = tracker.lb, tracker.ub
    cap = tracker.cap_A
    sp_mask = tracker.spatial_mask

    h_vec = np.empty(n, dtype=np.float64)
    for i in range(n):
        hi = float(config.fd_hessian_eps) * max(1.0, abs(float(x_opt[i])))
        if cap is not None and sp_mask[i]:
            hi = min(hi, 0.25 * cap)
        if math.isfinite(lb[i]) and math.isfinite(ub[i]):
            hi = min(hi, 0.25 * max(ub[i] - lb[i], 1e-12))
        h_vec[i] = max(hi, 1e-9)

    if tracker.jac_fn is not None:
        jac_mat = np.zeros((n, n), dtype=np.float64)
        g0: Optional[np.ndarray] = None
        for j in range(n):
            hj = h_vec[j]
            can_p = (x_opt[j] + hj) <= ub[j]
            can_m = (x_opt[j] - hj) >= lb[j]
            if can_p and can_m:
                xp = x_opt.copy()
                xm = x_opt.copy()
                xp[j] += hj
                xm[j] -= hj
                gp = tracker.call_jac(xp)
                gm = tracker.call_jac(xm)
                assert gp is not None and gm is not None
                jac_mat[:, j] = (gp - gm) / (2.0 * hj)
            elif can_p:
                if g0 is None:
                    g0 = tracker.call_jac(x_opt)
                xp = x_opt.copy()
                xp[j] += hj
                gp = tracker.call_jac(xp)
                assert gp is not None and g0 is not None
                jac_mat[:, j] = (gp - g0) / hj
            elif can_m:
                if g0 is None:
                    g0 = tracker.call_jac(x_opt)
                xm = x_opt.copy()
                xm[j] -= hj
                gm = tracker.call_jac(xm)
                assert gm is not None and g0 is not None
                jac_mat[:, j] = (g0 - gm) / hj
        return 0.5 * (jac_mat + jac_mat.T)

    # Central finite-difference Hessian of scalar objective_fn
    f0 = tracker.call_raw_unlogged(x_opt)
    hess = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        hi = h_vec[i]
        can_p = (x_opt[i] + hi) <= ub[i]
        can_m = (x_opt[i] - hi) >= lb[i]
        if can_p and can_m:
            xp = x_opt.copy()
            xm = x_opt.copy()
            xp[i] += hi
            xm[i] -= hi
            fp = tracker.call_raw_unlogged(xp)
            fm = tracker.call_raw_unlogged(xm)
            hess[i, i] = (fp - 2.0 * f0 + fm) / (hi * hi)
        elif (x_opt[i] + 2.0 * hi) <= ub[i]:
            x1 = x_opt.copy()
            x2 = x_opt.copy()
            x1[i] += hi
            x2[i] += 2.0 * hi
            hess[i, i] = (tracker.call_raw_unlogged(x2) - 2.0 * tracker.call_raw_unlogged(x1) + f0) / (
                hi * hi
            )
        elif (x_opt[i] - 2.0 * hi) >= lb[i]:
            x1 = x_opt.copy()
            x2 = x_opt.copy()
            x1[i] -= hi
            x2[i] -= 2.0 * hi
            hess[i, i] = (f0 - 2.0 * tracker.call_raw_unlogged(x1) + tracker.call_raw_unlogged(x2)) / (
                hi * hi
            )

        for j in range(i + 1, n):
            hj = h_vec[j]
            pi_p = (x_opt[i] + hi) <= ub[i]
            pi_m = (x_opt[i] - hi) >= lb[i]
            pj_p = (x_opt[j] + hj) <= ub[j]
            pj_m = (x_opt[j] - hj) >= lb[j]
            if pi_p and pi_m and pj_p and pj_m:
                xpp = x_opt.copy()
                xpp[i] += hi
                xpp[j] += hj
                xpm = x_opt.copy()
                xpm[i] += hi
                xpm[j] -= hj
                xmp = x_opt.copy()
                xmp[i] -= hi
                xmp[j] += hj
                xmm = x_opt.copy()
                xmm[i] -= hi
                xmm[j] -= hj
                val = (
                    tracker.call_raw_unlogged(xpp)
                    - tracker.call_raw_unlogged(xpm)
                    - tracker.call_raw_unlogged(xmp)
                    + tracker.call_raw_unlogged(xmm)
                ) / (4.0 * hi * hj)
            elif pi_p and pj_p:
                xpp = x_opt.copy()
                xpp[i] += hi
                xpp[j] += hj
                xp0 = x_opt.copy()
                xp0[i] += hi
                x0p = x_opt.copy()
                x0p[j] += hj
                val = (
                    tracker.call_raw_unlogged(xpp)
                    - tracker.call_raw_unlogged(xp0)
                    - tracker.call_raw_unlogged(x0p)
                    + f0
                ) / (hi * hj)
            elif pi_m and pj_m:
                xmm = x_opt.copy()
                xmm[i] -= hi
                xmm[j] -= hj
                xm0 = x_opt.copy()
                xm0[i] -= hi
                x0m = x_opt.copy()
                x0m[j] -= hj
                val = (
                    f0
                    - tracker.call_raw_unlogged(xm0)
                    - tracker.call_raw_unlogged(x0m)
                    + tracker.call_raw_unlogged(xmm)
                ) / (hi * hj)
            else:
                val = 0.0
            hess[i, j] = val
            hess[j, i] = val
    return 0.5 * (hess + hess.T)


def _invert_fisher_diagnostics(
    fisher: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute regularized covariance, stderr, correlation matrix, and kappa(F)."""
    n = fisher.shape[0]
    if n == 0:
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros((0, 0), dtype=np.float64),
            np.zeros((0, 0), dtype=np.float64),
            1.0,
        )

    f_sym = 0.5 * (fisher + fisher.T)
    svals = np.linalg.svd(f_sym, compute_uv=False)
    sigma_max = float(svals[0])
    sigma_min = float(svals[-1])
    kappa = sigma_max / max(sigma_min, 1e-30) if sigma_max > 0.0 else math.inf

    eigvals, eigvecs = np.linalg.eigh(f_sym)
    max_eig = float(np.max(np.abs(eigvals)))
    scale_f = max_eig if max_eig > 0.0 else 1.0
    eigvals_reg = np.maximum(eigvals, 1e-12 * scale_f)
    cov = (eigvecs / eigvals_reg[None, :]) @ eigvecs.T
    cov = 0.5 * (cov + cov.T)

    errs = np.sqrt(np.maximum(np.diag(cov), 0.0))
    outer_err = np.outer(errs, errs)
    safe_outer = np.where(outer_err > 1e-30, outer_err, 1.0)
    corr = np.where(outer_err > 1e-30, cov / safe_outer, 0.0)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return errs, cov, corr, kappa


def _compute_information_criteria(
    loss: float,
    n_free: int,
    n_idp: float,
    loss_mode: str,
) -> Tuple[float, float]:
    k = float(n_free)
    n_eff = max(float(n_idp), 1.0)
    if loss_mode == "poisson_nll":
        aic = 2.0 * k + 2.0 * float(loss)
        bic = k * math.log(n_eff) + 2.0 * float(loss)
    else:
        loss_scale = max(float(loss), 1e-15)
        log_l = math.log(loss_scale)
        aic = 2.0 * k + n_eff * log_l
        bic = k * math.log(n_eff) + n_eff * log_l
    return float(aic), float(bic)


# ---------------------------------------------------------------------------
# Public Entrypoints: run_hybrid_fit & fit_structure
# ---------------------------------------------------------------------------


def _run_boss_stage(
    tracker: _FitObjectiveTracker,
    x0: np.ndarray,
    cfg: FitConfig,
    param_tree: FitParameterTree,
) -> Tuple[np.ndarray, int, bool, List[Dict[str, Any]], Dict[str, Any]]:
    """Run BOSS (Bayesian Optimization Structure Search) global GP surrogate search.

    Lazily imports ``boss`` (``aalto-boss``) so ``import korringa.fit`` stays NumPy-only.
    Mixed periodic/bounded parameters map automatically to ``'stdp'`` vs ``cfg.boss_kernel``.
    """
    import tempfile

    try:
        from boss.bo.bo_main import BOMain
    except ImportError as exc:
        raise ImportError(
            'Optional BOSS optimizer not installed. Install with: pip install "korringa[boss]" (aalto-boss)'
        ) from exc

    lb, ub = param_tree.bounds(free_only=True)
    if not (np.all(np.isfinite(lb)) and np.all(np.isfinite(ub))):
        raise ValueError("BOSS requires finite lower and upper bounds on every free FitParameter.")
    bounds = np.column_stack([lb, ub]).astype(np.float64)

    free_params = list(param_tree.free_params)
    kernels = ["stdp" if p.periodic else cfg.boss_kernel for p in free_params]
    backend = "gpy" if cfg.boss_backend in ("auto", "gpy") else cfg.boss_backend

    def _boss_obj(x_in: Any) -> float:
        arr = np.asarray(x_in, dtype=np.float64).ravel()
        arr = np.clip(arr, lb, ub)
        val, _ = tracker.evaluate(arr, tracker.best_x, stage="boss")
        return float(val)

    # Isolate BOSS output files (.out / .rst) in a temporary directory without mutating process CWD
    with tempfile.TemporaryDirectory(prefix="korringa_boss_") as td:
        td_path = Path(td)
        bo = BOMain(
            _boss_obj,
            bounds=bounds,
            yrange=list(cfg.boss_yrange),
            kernel=kernels,
            acqfn_name=cfg.boss_acqf,
            initpts=int(cfg.boss_initpts),
            iterpts=int(cfg.boss_iterpts),
            model_backend=backend,
            seed=int(cfg.seed),
            outfile=str(td_path / "boss.out"),
            rstfile=str(td_path / "boss.rst"),
        )
        res = bo.run()
        x_glmin = np.clip(np.asarray(res.select("x_glmin", -1), dtype=np.float64).ravel(), lb, ub)
        mu_glmin = float(np.asarray(res.select("mu_glmin", -1)).ravel()[0])
        nu_glmin = float(np.asarray(res.select("nu_glmin", -1)).ravel()[0])
        X_obs = np.asarray(res.select("X"), dtype=np.float64)
        Y_obs = np.asarray(res.select("Y"), dtype=np.float64).ravel()
        model = getattr(bo, "model", None)

        # Build compact surrogate summary & top distinct observed local basins
        order = np.argsort(Y_obs)
        minima: List[Dict[str, Any]] = []
        span = np.maximum(ub - lb, 1e-12)
        for idx in order:
            cand = X_obs[idx]
            if any(float(np.linalg.norm((cand - m["x"]) / span)) < 0.12 for m in minima):
                continue
            minima.append(
                {
                    "x": cand.tolist(),
                    "y": float(Y_obs[idx]),
                    "params": param_tree.unpack(cand),
                }
            )
            if len(minima) >= 5:
                break

        surrogate: Dict[str, Any] = {
            "kernels": kernels,
            "backend": backend,
            "acqfn_name": cfg.boss_acqf,
            "n_obs": int(Y_obs.size),
            "x_glmin": x_glmin.tolist(),
            "mu_glmin": mu_glmin,
            "sigma_glmin": float(np.sqrt(max(nu_glmin, 0.0))),
            "X_obs": X_obs.tolist(),
            "Y_obs": Y_obs.tolist(),
        }
        if model is not None and X_obs.ndim == 2:
            if X_obs.shape[1] == 1:
                g = np.linspace(float(lb[0]), float(ub[0]), 81)[:, None]
                mu, var = model.predict(g)
                surrogate["grid_1d"] = g.ravel().tolist()
                surrogate["mu_1d"] = np.asarray(mu).ravel().tolist()
                surrogate["sigma_1d"] = np.sqrt(np.maximum(np.asarray(var).ravel(), 0.0)).tolist()
            elif X_obs.shape[1] == 2:
                g0 = np.linspace(float(lb[0]), float(ub[0]), 31)
                g1 = np.linspace(float(lb[1]), float(ub[1]), 31)
                G0, G1 = np.meshgrid(g0, g1, indexing="ij")
                pts = np.column_stack([G0.ravel(), G1.ravel()])
                mu, var = model.predict(pts)
                surrogate["grid_2d_axes"] = [g0.tolist(), g1.tolist()]
                surrogate["mu_2d"] = np.asarray(mu).reshape(G0.shape).tolist()
                surrogate["sigma_2d"] = np.sqrt(np.maximum(np.asarray(var).reshape(G0.shape), 0.0)).tolist()

    # Prefer the better of GP global minimum vs best directly observed point
    x_best = tracker.best_x.copy()
    if x_glmin.shape == x_best.shape:
        _, x_glmin_exec = tracker.evaluate(x_glmin, x_best, stage="boss_glmin")
        x_best = tracker.best_x.copy() if tracker.best_loss <= float("inf") else x_glmin_exec
    return x_best, int(cfg.boss_initpts + cfg.boss_iterpts), True, minima, surrogate


def run_boss_fit(
    objective_fn: Callable[[Any], Any],
    param_tree: FitParameterTree,
    *,
    config: Optional[FitConfig] = None,
    jac_fn: Optional[Callable[[Any], Any]] = None,
    hess_fn: Optional[Callable[[Any], Any]] = None,
    data_span: Optional[float] = None,
) -> FitResult:
    """Run BOSS Bayesian Optimization global search (optionally polished by L-BFGS-B)."""
    if config is None:
        cfg = FitConfig(use_boss=True, use_cma=False, use_lbfgs=False)
    else:
        cfg = copy.deepcopy(config)
        cfg.use_boss = True
        cfg.use_cma = False
    return run_hybrid_fit(
        objective_fn,
        param_tree,
        config=cfg,
        jac_fn=jac_fn,
        hess_fn=hess_fn,
        data_span=data_span,
    )


def run_hybrid_fit(
    objective_fn: Callable[[Any], Any],
    param_tree: FitParameterTree,
    *,
    config: Optional[FitConfig] = None,
    jac_fn: Optional[Callable[[Any], Any]] = None,
    hess_fn: Optional[Callable[[Any], Any]] = None,
    data_span: Optional[float] = None,
) -> FitResult:
    """Run hybrid Stage 1 (CMA-ES or BOSS) -> Stage 2 (L-BFGS-B) optimization with lambda/4 clamping."""
    if not isinstance(param_tree, FitParameterTree):
        raise TypeError(f"param_tree must be FitParameterTree, got {type(param_tree).__name__}")
    cfg = FitConfig() if config is None else config
    tracker = _FitObjectiveTracker(objective_fn, param_tree, cfg, jac_fn=jac_fn)

    x0 = param_tree.clamp(param_tree.pack(free_only=True))
    _, x0_exec = tracker.evaluate(x0, x0, stage="init")

    n_iters = 0
    converged = x0.size == 0
    boss_minima: Optional[List[Dict[str, Any]]] = None
    boss_surrogate: Optional[Dict[str, Any]] = None

    if x0.size > 0:
        x_stage1 = x0_exec
        if cfg.use_boss:
            x_stage1, iters_boss, conv_boss, boss_minima, boss_surrogate = _run_boss_stage(
                tracker, x0_exec, cfg, param_tree
            )
            n_iters += iters_boss
            converged = conv_boss
        elif cfg.use_cma and cfg.cma_max_evals > 0:
            x_stage1, iters_cma, conv_cma = _run_cma_stage(tracker, x0_exec, cfg)
            n_iters += iters_cma
            converged = conv_cma

        if cfg.use_lbfgs and cfg.lbfgs_max_iters > 0:
            _, iters_lbfgs, conv_lbfgs = _run_lbfgs_stage(tracker, x_stage1, cfg)
            n_iters += iters_lbfgs
            converged = conv_lbfgs
        elif not cfg.use_cma and not cfg.use_boss:
            converged = True

    x_best = tracker.best_x.copy()
    best_loss = float(tracker.best_loss)
    best_params = param_tree.unpack(x_best)
    param_names = param_tree.names(free_only=True)

    fisher = _compute_fisher_hessian(tracker, x_best, cfg, hess_fn=hess_fn)
    param_errors, cov_matrix, corr_matrix, kappa_fisher = _invert_fisher_diagnostics(fisher)

    if cfg.n_idp_override is not None:
        n_idp = float(cfg.n_idp_override)
    elif data_span is not None:
        n_idp = pendry_n_idp(float(data_span), cfg.vi)
    else:
        n_idp = 1.0

    aic, bic = _compute_information_criteria(best_loss, x_best.size, n_idp, cfg.loss_mode)
    pendry_rp = tracker.best_rp
    if pendry_rp is None and cfg.loss_mode == "pendry_rp":
        pendry_rp = best_loss

    caveat = _build_model_bias_caveat(pendry_rp)

    return FitResult(
        best_params=best_params,
        best_vector=x_best,
        param_names=param_names,
        loss=best_loss,
        pendry_rp=pendry_rp,
        n_evals=tracker.n_evals,
        n_iters=n_iters,
        converged=bool(converged),
        n_idp=float(n_idp),
        aic=float(aic),
        bic=float(bic),
        param_errors=param_errors,
        cov_matrix=cov_matrix,
        corr_matrix=corr_matrix,
        kappa_fisher=float(kappa_fisher),
        model_bias_caveat=caveat,
        max_spatial_step_taken_A=float(tracker.max_spatial_step_taken_A),
        wavelength_step_cap_A=float(tracker.wavelength_cap_A),
        history=tracker.history,
        boss_minima=boss_minima,
        boss_surrogate=boss_surrogate,
    )


# ---------------------------------------------------------------------------
# High-Level Korringa Structure & Electronic Fitting Driver
# ---------------------------------------------------------------------------

_ELECTRONIC_ALIASES: Dict[str, str] = {
    "v0_ev": "V0_eV",
    "v0": "V0_eV",
    "imfp_a": "imfp_A",
    "imfp": "imfp_A",
    "lambda": "imfp_A",
    "s02": "s02",
    "scale": "s02",
    "u2_a2": "u2_A2",
    "u2": "u2_A2",
    "u2_3d_a2": "u2_A2",
}

_ELECTRONIC_DEFAULTS: Dict[str, Tuple[Tuple[float, float], str]] = {
    "V0_eV": ((0.0, 30.0), "Inner potential V0 (eV)"),
    "imfp_A": ((1.0, 50.0), "Inelastic mean free path (A)"),
    "s02": ((0.05, 5.0), "Amplitude reduction / scale factor S0^2"),
    "u2_A2": ((1e-5, 0.2), "Mean-square thermal vibration <u^2> (A^2)"),
}

_AXIS_MAP: Dict[Union[str, int], Tuple[int, ...]] = {
    0: (0,),
    1: (1,),
    2: (2,),
    "x": (0,),
    "y": (1,),
    "z": (2,),
    "xy": (0, 1),
    "xz": (0, 2),
    "yz": (1, 2),
    "xyz": (0, 1, 2),
}


@dataclass
class _BoundSpec:
    kind: str  # "spatial" | "V0_eV" | "imfp_A" | "s02" | "u2_A2"
    param_names: List[str]
    atom_indices: Tuple[int, ...] = ()
    axes: Tuple[int, ...] = ()
    mode: str = "displacement"  # "displacement" or "absolute"
    per_atom: bool = False


def _initial_electronic_value(
    kind: str,
    cluster: Any,
    pot_cfg: Any,
) -> float:
    if kind == "V0_eV":
        if getattr(pot_cfg, "v0_override_eV", -1.0) >= 0.0:
            return float(pot_cfg.v0_override_eV)
        return float(cluster.V0_eV)
    if kind == "imfp_A":
        if getattr(pot_cfg, "imfp_override_A", -1.0) > 0.0:
            return float(pot_cfg.imfp_override_A)
        return 8.0
    if kind == "s02":
        return 1.0
    if kind == "u2_A2":
        if getattr(cluster, "atom_u2_3d_A2", None) is not None and len(cluster.atom_u2_3d_A2) > 0:
            val = float(cluster.atom_u2_3d_A2[0])
            if val > 0.0:
                return val
        for sp in getattr(cluster, "species", ()):
            if getattr(sp, "u2_3d_A2", -1.0) > 0.0:
                return float(sp.u2_3d_A2)
        return 0.01
    raise ValueError(f"Unknown electronic parameter kind: {kind!r}")


def _parse_param_specs(
    param_specs: Any,
    cluster: Any,
    pot_cfg: Any,
) -> Tuple[FitParameterTree, List[_BoundSpec]]:
    base_pos = np.asarray(cluster.positions, dtype=np.float64)
    n_atoms = base_pos.shape[0]
    tree = FitParameterTree()
    bound_specs: List[_BoundSpec] = []

    if isinstance(param_specs, FitParameterTree):
        for p in param_tree_iter(param_specs):
            tree.add(p)
            norm = _ELECTRONIC_ALIASES.get(p.name.lower())
            if norm is not None:
                bound_specs.append(_BoundSpec(kind=norm, param_names=[p.name]))
            elif p.is_spatial:
                raise ValueError(
                    "Spatial FitParameterTree passed directly to fit_structure must use "
                    "param_specs dicts with atom_indices and axis"
                )
            else:
                raise ValueError(f"Unrecognized parameter {p.name!r} in FitParameterTree")
        return tree, bound_specs

    if isinstance(param_specs, Mapping):
        spec_items: List[Dict[str, Any]] = []
        for k, v in param_specs.items():
            d = dict(v) if isinstance(v, Mapping) else {"value": v}
            d.setdefault("name", str(k))
            spec_items.append(d)
    else:
        spec_items = []
        for item in param_specs:
            if isinstance(item, str):
                spec_items.append({"name": item, "kind": item})
            elif isinstance(item, Mapping):
                spec_items.append(dict(item))
            else:
                raise TypeError(f"Unsupported param_spec entry: {item!r}")

    axis_letters = ("x", "y", "z")
    for idx_spec, spec in enumerate(spec_items):
        raw_name = str(spec.get("name", "")).strip()
        raw_kind = str(spec.get("kind", "")).strip()
        elec_kind = _ELECTRONIC_ALIASES.get(raw_kind.lower()) or _ELECTRONIC_ALIASES.get(raw_name.lower())

        if "atom_indices" in spec or "atom_index" in spec or raw_kind.lower() == "spatial":
            if "atom_indices" in spec:
                atom_idx = tuple(int(a) for a in spec["atom_indices"])
            elif "atom_index" in spec:
                atom_idx = (int(spec["atom_index"]),)
            else:
                raise ValueError(f"Spatial spec {spec!r} requires 'atom_indices' or 'atom_index'")
            if not atom_idx:
                raise ValueError("Spatial spec atom_indices cannot be empty")
            for a in atom_idx:
                if not (0 <= a < n_atoms):
                    raise IndexError(f"atom index {a} out of range for cluster with {n_atoms} atoms")

            raw_axis = spec.get("axis", "z")
            ax_key = raw_axis if isinstance(raw_axis, int) else str(raw_axis).strip().lower()
            if ax_key not in _AXIS_MAP:
                raise ValueError(f"Unsupported spatial axis {raw_axis!r}; expected x/y/z/xyz")
            axes = _AXIS_MAP[ax_key]

            raw_bounds = spec.get("bounds", (-0.5, 0.5))
            if len(raw_bounds) != 2:
                raise ValueError(f"Spatial bounds must have length 2, got {raw_bounds!r}")
            bounds = (float(raw_bounds[0]), float(raw_bounds[1]))
            step_scale = spec.get("step_scale")
            fixed = bool(spec.get("fixed", False))
            per_atom = bool(spec.get("per_atom", len(atom_idx) > 1 and not raw_name))
            mode_spec = str(spec.get("mode", "")).strip().lower()

            if len(axes) == 1 and not per_atom:
                ax = axes[0]
                pname = raw_name or f"atom_{'_'.join(str(a) for a in atom_idx)}_{axis_letters[ax]}"
                if mode_spec:
                    mode = mode_spec
                elif (
                    len(atom_idx) == 1
                    and spec.get("value") is None
                    and not (float(bounds[0]) <= 0.0 <= float(bounds[1]))
                    and (float(bounds[0]) <= float(base_pos[atom_idx[0], ax]) <= float(bounds[1]))
                ):
                    mode = "absolute"
                else:
                    mode = "displacement"

                if spec.get("value") is not None:
                    val0 = float(spec["value"])
                elif mode == "absolute":
                    val0 = float(base_pos[int(atom_idx[0]), ax])  # type: ignore[misc]
                else:
                    val0 = 0.0

                tree.add(
                    FitParameter(
                        name=pname,
                        value=val0,
                        bounds=(float(bounds[0]), float(bounds[1])),
                        step_scale=step_scale,
                        is_spatial=True,
                        fixed=fixed,
                        description=str(
                            spec.get("description", f"Spatial {axis_letters[ax]} for atoms {atom_idx}")
                        ),
                    )
                )
                bound_specs.append(
                    _BoundSpec(
                        kind="spatial",
                        param_names=[pname],
                        atom_indices=atom_idx,
                        axes=(ax,),
                        mode=mode,
                        per_atom=False,
                    )
                )
            elif not per_atom:
                # Rigid multi-axis shift for atom_idx group
                pnames: List[str] = []
                mode = mode_spec or "displacement"
                base_name = raw_name or f"atom_{'_'.join(str(a) for a in atom_idx)}"
                val_raw = spec.get("value")
                for k_ax, ax in enumerate(axes):
                    pname = f"{base_name}.{axis_letters[ax]}"
                    if isinstance(val_raw, (list, tuple, np.ndarray)):
                        val0 = float(val_raw[k_ax])
                    elif mode == "absolute" and len(atom_idx) == 1:
                        val0 = float(base_pos[atom_idx[0], ax])
                    else:
                        val0 = 0.0
                    tree.add(
                        FitParameter(
                            name=pname,
                            value=val0,
                            bounds=(float(bounds[0]), float(bounds[1])),
                            step_scale=step_scale,
                            is_spatial=True,
                            fixed=fixed,
                            description=str(
                                spec.get("description", f"Spatial {axis_letters[ax]} for atoms {atom_idx}")
                            ),
                        )
                    )
                    pnames.append(pname)
                bound_specs.append(
                    _BoundSpec(
                        kind="spatial",
                        param_names=pnames,
                        atom_indices=atom_idx,
                        axes=axes,
                        mode=mode,
                        per_atom=False,
                    )
                )
            else:
                # Per-atom parameters
                mode = mode_spec or "displacement"
                for a in atom_idx:
                    pnames_a: List[str] = []
                    for ax in axes:
                        pname = (
                            f"atom_{a}.{axis_letters[ax]}"
                            if not raw_name
                            else f"{raw_name}.atom_{a}.{axis_letters[ax]}"
                        )
                        val0 = float(base_pos[a, ax]) if mode == "absolute" else 0.0
                        tree.add(
                            FitParameter(
                                name=pname,
                                value=val0,
                                bounds=(float(bounds[0]), float(bounds[1])),
                                step_scale=step_scale,
                                is_spatial=True,
                                fixed=fixed,
                                description=f"Atom {a} {axis_letters[ax]} coordinate",
                            )
                        )
                        pnames_a.append(pname)
                    bound_specs.append(
                        _BoundSpec(
                            kind="spatial",
                            param_names=pnames_a,
                            atom_indices=(a,),
                            axes=axes,
                            mode=mode,
                            per_atom=True,
                        )
                    )
        elif elec_kind is not None:
            pname = raw_name or elec_kind
            def_bounds, def_desc = _ELECTRONIC_DEFAULTS[elec_kind]
            bounds = tuple(spec.get("bounds", def_bounds))
            val0 = (
                float(spec["value"])
                if spec.get("value") is not None
                else _initial_electronic_value(elec_kind, cluster, pot_cfg)
            )
            val0 = min(max(val0, float(bounds[0])), float(bounds[1]))
            tree.add(
                FitParameter(
                    name=pname,
                    value=val0,
                    bounds=(float(bounds[0]), float(bounds[1])),
                    step_scale=spec.get("step_scale"),
                    is_spatial=False,
                    fixed=bool(spec.get("fixed", False)),
                    description=str(spec.get("description", def_desc)),
                )
            )
            bound_specs.append(_BoundSpec(kind=elec_kind, param_names=[pname]))
        else:
            raise ValueError(
                f"Cannot interpret param_spec[{idx_spec}]={spec!r}: expected spatial "
                "('atom_indices'/'axis') or electronic ('V0_eV', 'imfp_A', 's02', 'u2_A2')"
            )

    return tree, bound_specs


def param_tree_iter(tree: FitParameterTree):
    return iter(tree.params)


def _compute_curve_loss_and_dL_dI(
    loss_mode: str,
    x_exp: np.ndarray,
    intensity_calc: np.ndarray,
    intensity_exp: np.ndarray,
    *,
    vi: float,
    axis: str,
    metrics_mod: Any,
) -> Tuple[float, np.ndarray]:
    if loss_mode == "pendry_rp":
        ax = "energy" if axis == "energy" else "angle"
        val, grad = metrics_mod.pendry_rp_with_grad(x_exp, intensity_calc, intensity_exp, vi=vi, axis=ax)
        return float(val), np.asarray(grad, dtype=np.float64).ravel()

    if loss_mode == "poisson_nll":
        val, grad = metrics_mod.poisson_nll_with_grad(intensity_calc, intensity_exp)
        return float(val), np.asarray(grad, dtype=np.float64).ravel()

    if loss_mode == "mse":
        diff = intensity_calc - intensity_exp
        n = max(float(diff.size), 1.0)
        val = float(np.mean(diff * diff))
        grad = (2.0 / n) * diff
        return val, grad

    if loss_mode == "r_chi":
        mu_c = float(np.mean(intensity_calc))
        mu_r = float(np.mean(intensity_exp))
        safe_c = mu_c if abs(mu_c) > 1e-30 else 1.0
        safe_r = mu_r if abs(mu_r) > 1e-30 else 1.0
        chi_c = (intensity_calc - mu_c) / safe_c
        chi_r = (intensity_exp - mu_r) / safe_r
        den = float(np.sum(chi_r * chi_r))
        if den <= 1e-30:
            return 0.0, np.zeros_like(intensity_calc)
        diff = chi_c - chi_r
        val = math.sqrt(float(np.sum(diff * diff)) / den)
        if val <= 1e-15 or abs(mu_c) <= 1e-30:
            return float(val), np.zeros_like(intensity_calc)
        dL_dchi = diff / (val * den)
        n = float(intensity_calc.size)
        dL_dI = dL_dchi / safe_c - float(np.dot(dL_dchi, intensity_calc)) / (n * safe_c * safe_c)
        return float(val), dL_dI

    raise ValueError(f"Unsupported loss_mode={loss_mode!r} in fit_structure")


def fit_structure(
    cluster: Any,
    x_exp: Sequence[float],
    intensity_exp: Sequence[float],
    param_specs: Any,
    *,
    energies_eV: Union[float, Sequence[float], None] = None,
    theta_deg: Union[float, Sequence[float], None] = None,
    phi_deg: Union[float, Sequence[float], None] = None,
    scan: str = "polar",
    potential_config: Optional[Any] = None,
    propagator_config: Optional[Any] = None,
    solver_config: Optional[Any] = None,
    post_config: Optional[Any] = None,
    external_phases: Optional[Any] = None,
    dft_grid: Optional[Any] = None,
    domain_rotations: Optional[Any] = None,
    config: Optional[FitConfig] = None,
    output_dir: Optional[Union[str, Path]] = None,
) -> FitResult:
    """Fit atomic coordinates and/or electronic parameters to experimental PED data.

    Lazily imports ``korringa`` forward & adjoint gradient routines inside this
    function so ``import korringa.fit`` stays strictly NumPy-only.
    """
    import korringa as kp
    from . import metrics as kp_metrics

    scan_tok = str(scan).strip().lower()
    is_stereo = scan_tok in ("stereographic", "stereo", "2d")
    grid_shape: Optional[Tuple[int, int]] = None
    th_1d_stereo: Optional[np.ndarray] = None
    ph_1d_stereo: Optional[np.ndarray] = None

    if is_stereo:
        y_2d = np.asarray(intensity_exp, dtype=np.float64)
        if len(y_2d.shape) != 2:
            raise ValueError(
                f"stereographic fit_structure expects 2D intensity_exp (n_theta, n_phi), got shape {y_2d.shape}"
            )
        n_th, n_ph = int(y_2d.shape[0]), int(y_2d.shape[1])
        if n_th < 2 or n_ph < 2:
            raise ValueError(f"stereographic intensity_exp must be at least (2, 2), got {y_2d.shape}")
        grid_shape = (n_th, n_ph)
        e_arr = np.atleast_1d(
            np.ascontiguousarray(150.0 if energies_eV is None else energies_eV, dtype=np.float64)
        ).ravel()
        th_in = x_exp if theta_deg is None else theta_deg
        th_tmp = np.asarray(th_in, dtype=np.float64)
        if th_tmp.ndim == 2:
            th_arr = np.ascontiguousarray(th_tmp, dtype=np.float64).ravel()
            ph_arr = np.ascontiguousarray(phi_deg, dtype=np.float64).ravel()
            th_1d_stereo = np.asarray(th_tmp[:, 0], dtype=np.float64)
            ph_1d_stereo = np.asarray(np.asarray(phi_deg, dtype=np.float64)[0, :], dtype=np.float64)
        else:
            th_1d_stereo = np.ascontiguousarray(th_tmp, dtype=np.float64).ravel()
            if phi_deg is None:
                ph_1d_stereo = np.linspace(0.0, 360.0, n_ph, endpoint=False, dtype=np.float64)
            else:
                ph_1d_stereo = np.ascontiguousarray(phi_deg, dtype=np.float64).ravel()
            if th_1d_stereo.size != n_th or ph_1d_stereo.size != n_ph:
                raise ValueError(
                    f"theta_deg/phi_deg sizes ({th_1d_stereo.size}, {ph_1d_stereo.size}) do not match intensity_exp {y_2d.shape}"
                )
            th_m, ph_m = np.meshgrid(th_1d_stereo, ph_1d_stereo, indexing="ij")
            th_arr = np.ascontiguousarray(th_m, dtype=np.float64).ravel()
            ph_arr = np.ascontiguousarray(ph_m, dtype=np.float64).ravel()
        x_arr = th_1d_stereo
        y_arr = np.ascontiguousarray(y_2d, dtype=np.float64).ravel()
    else:
        x_arr = np.ascontiguousarray(x_exp, dtype=np.float64).ravel()
        y_arr = np.ascontiguousarray(intensity_exp, dtype=np.float64).ravel()
        if x_arr.shape != y_arr.shape or x_arr.size < 3:
            raise ValueError("x_exp and intensity_exp must be 1D sequences of equal length >= 3")

        if scan_tok == "energy":
            e_arr = (
                x_arr
                if energies_eV is None
                else np.atleast_1d(np.ascontiguousarray(energies_eV, dtype=np.float64)).ravel()
            )
            th_val = 0.0 if theta_deg is None else theta_deg
            ph_val = 0.0 if phi_deg is None else phi_deg
            th_arr = np.atleast_1d(np.ascontiguousarray(th_val, dtype=np.float64)).ravel()
            ph_arr = np.atleast_1d(np.ascontiguousarray(ph_val, dtype=np.float64)).ravel()
        elif scan_tok in ("azimuthal", "phi"):
            e_arr = np.atleast_1d(
                np.ascontiguousarray(150.0 if energies_eV is None else energies_eV, dtype=np.float64)
            ).ravel()
            ph_arr = x_arr if phi_deg is None else np.ascontiguousarray(phi_deg, dtype=np.float64).ravel()
            th_in = 45.0 if theta_deg is None else theta_deg
            th_arr = (
                np.full_like(ph_arr, float(th_in))
                if isinstance(th_in, (int, float, np.integer, np.floating)) and not isinstance(th_in, bool)
                else np.ascontiguousarray(th_in, dtype=np.float64).ravel()
            )
        else:
            # "polar" or "custom"
            e_arr = np.atleast_1d(
                np.ascontiguousarray(150.0 if energies_eV is None else energies_eV, dtype=np.float64)
            ).ravel()
            th_arr = x_arr if theta_deg is None else np.ascontiguousarray(theta_deg, dtype=np.float64).ravel()
            ph_in = 0.0 if phi_deg is None else phi_deg
            ph_arr = (
                np.full_like(th_arr, float(ph_in))
                if isinstance(ph_in, (int, float, np.integer, np.floating)) and not isinstance(ph_in, bool)
                else np.ascontiguousarray(ph_in, dtype=np.float64).ravel()
            )

    if th_arr.shape != ph_arr.shape:
        raise ValueError(f"theta_deg and phi_deg shapes must match, got {th_arr.shape} vs {ph_arr.shape}")

    pot_base = (
        kp.PotentialConfig(l_max=cluster.l_max)
        if potential_config is None
        else copy.deepcopy(potential_config)
    )
    prop_base = kp.PropagatorConfig() if propagator_config is None else copy.deepcopy(propagator_config)
    solv_base = kp.SolverConfig(tol=1e-9) if solver_config is None else copy.deepcopy(solver_config)
    post_base = kp.PostConfig() if post_config is None else copy.deepcopy(post_config)

    if config is None:
        cfg = FitConfig(
            kinetic_energy_eV=float(np.min(e_arr)),
            v0_eV=float(cluster.V0_eV),
        )
    else:
        cfg = config

    param_tree, bound_specs = _parse_param_specs(param_specs, cluster, pot_base)
    base_positions = np.asarray(cluster.positions, dtype=np.float64).copy()
    has_spatial = any(bs.kind == "spatial" for bs in bound_specs)
    has_elec_grad = any(bs.kind in ("V0_eV", "imfp_A", "u2_A2") for bs in bound_specs)
    vary_tmat = any(bs.kind in ("V0_eV", "imfp_A", "u2_A2") for bs in bound_specs)

    dom_mats = None
    if domain_rotations is not None:
        dom_mats = kp._resolve_domain_matrices(domain_rotations, (), ())
    dom_avg_after = dom_mats is not None

    # Precompute static T-matrix when electronic potential parameters do not vary
    cached_tmat: Optional[Dict[str, Any]] = None
    if not vary_tmat and e_arr.size == 1:
        c_mod = kp._require_extension()
        cl_d0 = cluster.to_c_dict()
        init_d0 = cluster.emitter.to_c_dict()
        if cluster.emitter.screening == "neutral":
            init_d0["screening"] = pot_base.emitter_screening
        dft_d0 = None if dft_grid is None else dft_grid.to_c_dict()
        if external_phases is not None:
            phases0 = kp.io_legacy.normalize_external_phases(external_phases, cluster=cluster)
        else:
            pot_d0 = c_mod.compute_potential(cl_d0, init_d0, pot_base.to_c_dict(), dft_d0)
            phases0 = c_mod.compute_phase_shifts(cl_d0, pot_d0, init_d0, e_arr, pot_base.to_c_dict())
        cached_tmat = c_mod.compute_tmatrix(
            phases0,
            cl_d0,
            pot_base.to_c_dict(),
            float(cluster.temperature_K),
            bool(solv_base.thermal_tmatrix),
        )

    def _materialize_state(params_dict: Dict[str, float]) -> Tuple[Any, Any, float]:
        cl_curr = copy.deepcopy(cluster)
        pot_curr = copy.deepcopy(pot_base)
        pos_curr = base_pos_copy = base_positions.copy()
        s02_val = 1.0

        for bs in bound_specs:
            if bs.kind == "spatial":
                for k_ax, ax in enumerate(bs.axes):
                    val = float(params_dict[bs.param_names[k_ax]])
                    for a in bs.atom_indices:
                        pos_curr[a, ax] = val if bs.mode == "absolute" else (base_pos_copy[a, ax] + val)
            elif bs.kind == "V0_eV":
                v0 = float(params_dict[bs.param_names[0]])
                cl_curr.V0_eV = v0
                pot_curr.v0_override_eV = v0
            elif bs.kind == "imfp_A":
                pot_curr.imfp_override_A = float(params_dict[bs.param_names[0]])
            elif bs.kind == "s02":
                s02_val = float(params_dict[bs.param_names[0]])
            elif bs.kind == "u2_A2":
                u2 = float(params_dict[bs.param_names[0]])
                for sp in cl_curr.species:
                    sp.u2_3d_A2 = u2
                if cl_curr.atom_u2_3d_A2 is not None:
                    cl_curr.atom_u2_3d_A2 = np.full(cl_curr.n_atoms, u2, dtype=np.float64)

        cl_curr.positions = np.ascontiguousarray(pos_curr, dtype=np.float64)
        return cl_curr, pot_curr, s02_val

    eval_cache: Dict[bytes, Tuple[float, np.ndarray, np.ndarray]] = {}

    def _eval_forward(x_vec: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        key = np.asarray(x_vec, dtype=np.float64).tobytes()
        if key in eval_cache:
            return eval_cache[key]

        p_dict = param_tree.unpack(x_vec)
        cl_curr, pot_curr, s02_val = _materialize_state(p_dict)
        if e_arr.size == 1 and not vary_tmat and cached_tmat is not None:
            res_fwd = kp.compute_adjoint_gradients(
                cl_curr,
                float(e_arr[0]),
                th_arr,
                ph_arr,
                potential_config=pot_curr,
                propagator_config=prop_base,
                solver_config=solv_base,
                post_config=post_base,
                tmat=cached_tmat,
                dft_grid=dft_grid,
                domain_rotations=dom_mats,
                domain_average_after=dom_avg_after,
            )
            i_sim = np.asarray(res_fwd["intensity"], dtype=np.float64).ravel()
        else:
            sim = kp.Simulation(
                cl_curr,
                potential_config=pot_curr,
                propagator_config=prop_base,
                solver_config=solv_base,
                post_config=post_base,
                dft_grid=dft_grid,
                external_phases=external_phases,
                domain_rotations=domain_rotations,
            )
            sim_res = sim.run(e_arr, th_arr, ph_arr)
            i_sim = np.asarray(sim_res.intensity, dtype=np.float64).ravel()

        i_eff = s02_val * i_sim
        if is_stereo and grid_shape is not None:
            sim_2d = i_eff.reshape(grid_shape)
            exp_2d = y_arr.reshape(grid_shape)
            valid = np.isfinite(sim_2d) & np.isfinite(exp_2d)
            if not np.any(valid):
                loss_val = float(cfg.verify_penalty)
                dL_dI_eff = np.zeros_like(i_eff)
            elif cfg.loss_mode == "r_chi":
                # Ring-normalized 2D chi R-factor on finite pixels
                mean_r = np.nanmean(sim_2d, axis=1, keepdims=True)
                chi_s = np.where(
                    np.isfinite(mean_r) & (mean_r > 1e-30),
                    (sim_2d - mean_r) / np.maximum(mean_r, 1e-30),
                    np.nan,
                )
                vm = np.isfinite(chi_s) & np.isfinite(exp_2d)
                cs, es = chi_s[vm], exp_2d[vm]
                den = float(np.dot(cs, cs))
                scale = max(float(np.dot(cs, es) / den) if den > 1e-30 else 1.0, 0.0)
                ref = max(float(np.sum(es**2)), 1e-30)
                loss_val = float(np.sum((scale * cs - es) ** 2) / ref)
                dL_dI_eff = np.zeros_like(i_eff)
            elif cfg.loss_mode == "pendry_rp" and th_1d_stereo is not None and ph_1d_stereo is not None:
                # NaN-safe 2D Pendry R_P across rings
                s_fill = np.where(valid, sim_2d, 0.0)
                e_fill = np.where(valid, exp_2d, 0.0)
                rp_2d_val = kp_metrics.pendry_rp_2d(th_1d_stereo, ph_1d_stereo, s_fill, e_fill, vi=cfg.vi)
                loss_val = float(rp_2d_val[0] if isinstance(rp_2d_val, tuple) else rp_2d_val)
                dL_dI_eff = np.zeros_like(i_eff)
            else:
                sm, em = sim_2d[valid], exp_2d[valid]
                loss_val = float(np.mean((sm - em) ** 2))
                dL_dI_eff = np.zeros_like(i_eff)
        else:
            ax_str = "energy" if scan_tok == "energy" else "angle"
            loss_val, dL_dI_eff = _compute_curve_loss_and_dL_dI(
                cfg.loss_mode,
                x_arr,
                i_eff,
                y_arr,
                vi=cfg.vi,
                axis=ax_str,
                metrics_mod=kp_metrics,
            )
        if len(eval_cache) > 16:
            eval_cache.clear()
        eval_cache[key] = (loss_val, i_sim, dL_dI_eff)
        return loss_val, i_sim, dL_dI_eff

    mlip_history: List[Dict[str, Any]] = []

    def _objective(x_vec: np.ndarray) -> float:
        p_dict = param_tree.unpack(x_vec)
        cl_chk: Optional[Any] = None
        if cfg.verify_prescreen:
            from .verify import verify_cluster

            cl_chk, _, _ = _materialize_state(p_dict)
            if cl_chk is not None:
                try:
                    verify_cluster(cl_chk, allow_above_surface=True)
                except Exception:
                    return float(cfg.verify_penalty)
        loss_val, _, _ = _eval_forward(x_vec)
        if cfg.mlip_prior is not None:
            cl_ml = cl_chk if cl_chk is not None else _materialize_state(p_dict)[0]
            pen_ml, ev_ml = cfg.mlip_prior.penalty(cl_ml)
            rec = {
                "r_exp": float(loss_val),
                "penalty": float(pen_ml),
                "loss_total": float(loss_val + pen_ml),
                **ev_ml.as_dict(),
            }
            mlip_history.append(rec)
            loss_val = float(loss_val + pen_ml)
        return loss_val

    def _jac(x_vec: np.ndarray) -> np.ndarray:
        _, i_sim, dL_dI_eff = _eval_forward(x_vec)
        p_dict = param_tree.unpack(x_vec)
        cl_curr, pot_curr, s02_val = _materialize_state(p_dict)
        custom_dl = s02_val * dL_dI_eff

        grad_R_tot = np.zeros((cl_curr.n_atoms, 3), dtype=np.float64)
        grad_V0_tot = 0.0
        grad_imfp_tot = 0.0
        grad_u2_tot = 0.0

        # Analytic adjoint gradients for single-energy (or summed across multi-energy)
        for e_i in range(e_arr.size):
            if e_arr.size == 1:
                dl_e = custom_dl
            else:
                m_det = th_arr.size
                dl_e = custom_dl[e_i * m_det : (e_i + 1) * m_det]

            tmat_use = cached_tmat if (not vary_tmat and e_arr.size == 1) else None
            if has_spatial:
                adj_res = kp.compute_adjoint_gradients(
                    cl_curr,
                    e_arr,
                    th_arr,
                    ph_arr,
                    potential_config=pot_curr,
                    propagator_config=prop_base,
                    solver_config=solv_base,
                    post_config=post_base,
                    tmat=tmat_use,
                    external_phases=external_phases,
                    dft_grid=dft_grid,
                    energy_idx=e_i,
                    loss_mode="auto",
                    custom_dL_dI=dl_e,
                    domain_rotations=dom_mats,
                    domain_average_after=dom_avg_after,
                )
                grad_R_tot += np.asarray(adj_res["grad_R"], dtype=np.float64)

            if has_elec_grad:
                pgrad_res = kp.compute_parameter_gradients(
                    cl_curr,
                    e_arr,
                    th_arr,
                    ph_arr,
                    potential_config=pot_curr,
                    propagator_config=prop_base,
                    solver_config=solv_base,
                    post_config=post_base,
                    tmat=tmat_use,
                    external_phases=external_phases,
                    dft_grid=dft_grid,
                    energy_idx=e_i,
                    loss_mode="auto",
                    custom_dL_dI=dl_e,
                )
                grad_V0_tot += float(pgrad_res["grad_V0"])
                grad_imfp_tot += float(pgrad_res["grad_imfp"])
                grad_u2_tot += float(pgrad_res["grad_u2"])

        grad_s02_tot = float(np.dot(dL_dI_eff, i_sim))

        grad_map: Dict[str, float] = {}
        for bs in bound_specs:
            if bs.kind == "spatial":
                for k_ax, ax in enumerate(bs.axes):
                    g_sum = sum(float(grad_R_tot[a, ax]) for a in bs.atom_indices)
                    grad_map[bs.param_names[k_ax]] = g_sum
            elif bs.kind == "V0_eV":
                grad_map[bs.param_names[0]] = grad_V0_tot
            elif bs.kind == "imfp_A":
                grad_map[bs.param_names[0]] = grad_imfp_tot
            elif bs.kind == "u2_A2":
                grad_map[bs.param_names[0]] = grad_u2_tot
            elif bs.kind == "s02":
                grad_map[bs.param_names[0]] = grad_s02_tot

        free_names = param_tree.names(free_only=True)
        grad_arr = np.asarray([grad_map[name] for name in free_names], dtype=np.float64)

        # Include MLIP prior penalty gradient when mlip_prior is active so L-BFGS-B sees the exact total gradient
        if cfg.mlip_prior is not None:
            lb_f, ub_f = param_tree.bounds(free_only=True)
            h_ml = max(float(getattr(cfg, "fd_hessian_eps", 1e-4)), 1e-5)
            p0_ml = None
            for idx_p in range(x_vec.size):
                xp_m = x_vec.copy()
                xm_m = x_vec.copy()
                can_p = (x_vec[idx_p] + h_ml) <= ub_f[idx_p] + 1e-15
                can_m = (x_vec[idx_p] - h_ml) >= lb_f[idx_p] - 1e-15
                if can_p and can_m:
                    xp_m[idx_p] += h_ml
                    xm_m[idx_p] -= h_ml
                    cp, _, _ = _materialize_state(param_tree.unpack(xp_m))
                    cm, _, _ = _materialize_state(param_tree.unpack(xm_m))
                    gp_ml = float(cfg.mlip_prior.evaluate(cp).penalty)
                    gm_ml = float(cfg.mlip_prior.evaluate(cm).penalty)
                    grad_arr[idx_p] += (gp_ml - gm_ml) / (2.0 * h_ml)
                elif can_p:
                    if p0_ml is None:
                        p0_ml = float(cfg.mlip_prior.evaluate(cl_curr).penalty)
                    xp_m[idx_p] += h_ml
                    cp, _, _ = _materialize_state(param_tree.unpack(xp_m))
                    grad_arr[idx_p] += (float(cfg.mlip_prior.evaluate(cp).penalty) - p0_ml) / h_ml
                elif can_m:
                    if p0_ml is None:
                        p0_ml = float(cfg.mlip_prior.evaluate(cl_curr).penalty)
                    xm_m[idx_p] -= h_ml
                    cm, _, _ = _materialize_state(param_tree.unpack(xm_m))
                    grad_arr[idx_p] += (p0_ml - float(cfg.mlip_prior.evaluate(cm).penalty)) / h_ml

        return grad_arr

    data_span = float(np.ptp(x_arr))
    _method_name = str(getattr(solv_base.method, "name", solv_base.method)).strip().lower()
    _no_exact_adj = is_stereo or _method_name in (
        "single_scattering",
        "singlescattering",
        "edgedp",
        "edgedp_dag",
    )
    result = run_hybrid_fit(
        _objective,
        param_tree,
        config=cfg,
        jac_fn=(None if _no_exact_adj else _jac),
        data_span=data_span,
    )

    # Always compute Pendry R_P at the best point for diagnostic reporting & caveat
    _, i_sim_best, _ = _eval_forward(result.best_vector)
    _, _, s02_best = _materialize_state(result.best_params)
    i_eff_best = s02_best * i_sim_best
    if is_stereo and grid_shape is not None and th_1d_stereo is not None and ph_1d_stereo is not None:
        s2 = i_eff_best.reshape(grid_shape)
        e2 = y_arr.reshape(grid_shape)
        vm = np.isfinite(s2) & np.isfinite(e2)
        rp_best_raw = kp_metrics.pendry_rp_2d(
            th_1d_stereo,
            ph_1d_stereo,
            np.where(vm, s2, 0.0),
            np.where(vm, e2, 0.0),
            vi=cfg.vi,
        )
        rp_best = float(rp_best_raw[0] if isinstance(rp_best_raw, tuple) else rp_best_raw)
    else:
        ax_str = "energy" if scan_tok == "energy" else "angle"
        rp_best_raw = kp_metrics.pendry_rp(x_arr, i_eff_best, y_arr, vi=cfg.vi, axis=ax_str)
        rp_best = float(rp_best_raw[0] if isinstance(rp_best_raw, tuple) else rp_best_raw)
    result.pendry_rp = rp_best
    result.model_bias_caveat = _build_model_bias_caveat(rp_best)
    if cfg.mlip_prior is not None:
        result.mlip_summary = cfg.mlip_prior.summary(mlip_history)

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        result.write_errors_csv(out_dir / "errors.csv")
        result.write_history_info(out_dir / "history.info")

    return result


__all__ = [
    "FitConfig",
    "FitParameter",
    "FitParameterTree",
    "FitResult",
    "fit_structure",
    "pendry_n_idp",
    "run_boss_fit",
    "run_hybrid_fit",
    "wavelength_step_cap_A",
]
