"""Standalone JSON-schema-validated configuration hierarchy and presets for `korringa`.

Runtime dependencies: strictly Python >=3.11 stdlib + NumPy (zero external packages).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import json
import math
from pathlib import Path, PurePath
from typing import Any, Dict, Mapping, Optional, Tuple, Union
import numpy as np

KORRINGA_CONFIG_SCHEMA = "korringa.config/v0.5.0"
_SUPPORTED_CONFIG_SCHEMAS = frozenset(
    {
        "korringa.config/v0.1.4",
        "korringa.config/v0.1.5",
        "korringa.config/v0.1.6",
        "korringa.config/v0.1.7",
        "korringa.config/v0.2.0",
        "korringa.config/v0.2.1",
        "korringa.config/v0.2.2",
        "korringa.config/v0.3.0",
        "korringa.config/v0.3.1",
        "korringa.config/v0.3.2",
        KORRINGA_CONFIG_SCHEMA,
    }
)


# ---------------------------------------------------------------------------
# Configuration Dataclasses (1:1 mapping to C++ include/korringa/*.hpp)
# ---------------------------------------------------------------------------


@dataclass
class PotentialConfig:
    """Muffin-tin potential, core-hole screening, dynamic V0, and adaptive-lmax settings."""

    xc_model: str = "hedin_lundqvist_complex"
    mt_rule: str = "norman"
    imfp_model: str = "tpp2m"
    v0_model: str = "constant"
    emitter_screening: str = "neutral"
    imfp_override_A: float = -1.0
    use_v_mt0_override: bool = False
    v_mt0_override_eV: float = 0.0
    v0_override_eV: float = -1.0
    scalar_relativistic: bool = True
    radial_grid_points: int = 601
    r_min_A: float = 1e-5
    mattheiss_cutoff_A: float = 12.0
    l_max: int = 10
    l_max_thermal_pad: int = 4
    adaptive_lmax: bool = False
    lmax_trunc_eps: float = 1e-4
    l_max_min: int = 4
    thermal_model: str = "brouder_debye"
    include_zpm: bool = True
    einstein_temp_K: float = 0.0
    surface_debye_ratio: float = 0.7071067811865475
    surface_decay_length_A: float = 2.5
    device: str = "auto"

    def to_c_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PropagatorConfig:
    """Free-space Green function G^0 kernel selector (PairRTR / ShellGEMM / FMM / EdgeDP)."""

    mode: str = "auto"
    precision: str = "mixed"
    device: str = "auto"
    enable_k3_dedup: bool = True
    dedup_tol: float = 1e-8
    enable_k5_prune: bool = False
    prune_tau: float = 5e-3
    enable_k5_ltrunc: bool = False
    born_ltrunc_tol: float = 1e-2
    use_c2_taper: bool = False
    taper_rc_A: float = 0.0
    taper_width_A: float = 1.0
    enable_cdw_edges: bool = False
    cdw_damping_scale: float = 1.0
    cdw_include_zpm: bool = True
    cdw_temperature_K: float = -1.0
    near_neighbor_cutoff_factor: float = 1.15
    shell_gemm_tol_A: float = 1e-5
    shell_min_batch: int = 4
    shell_gemm_max_mb: float = 256.0
    lattice_spacing_A: float = 0.0
    ra_nu: int = 3
    max_scattering_order: int = 8
    edgedp_wynn_pade: bool = False
    edgedp_max_gb: float = 1.5
    edgedp_ss_bootstrap: bool = True
    enable_su2_taylor_cluster: bool = False
    su2_taylor_tol: float = 0.01
    edgedp_extrap_mode: int = 0

    def to_c_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FmmConfig:
    """Damped-Helmholtz O(N log N) Fast Multipole Method octree & MAC parameters."""

    leaf_max_atoms: int = 16
    multipole_order: int = 12
    fmm_eps: float = 0.0
    mac_theta: float = 0.55
    imfp_prune_tau: float = 1e-5
    precision: str = "mixed"
    device: str = "auto"

    def to_c_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SolverConfig:
    """Multiple-scattering solver configuration (Formulation + Krylov/LU/CBS method).

    Note:
        For accurate adjoint atomic-position gradients (``compute_adjoint_gradients``),
        set ``tol <= 1e-8`` so forward and adjoint linear solves stay below finite-difference
        verification noise.
    """

    formulation: str = "auto"
    method: str = "auto"
    device: str = "auto"
    precision: str = "mixed"
    thermal_tmatrix: bool = True
    tol: float = 1e-4
    gmres_restart: int = 6
    max_iters: int = 200
    max_refinement_steps: int = 5
    refinement_tol: float = 1e-12
    fp16_refine: bool = True
    p2_core_atoms: int = 8
    p3_order: int = 2
    cbs_alpha_re: float = 0.0
    cbs_alpha_im: float = 0.0
    cbs_t_cutoff: float = 1e-6
    auto_dense_lu_max_n: int = 2500
    auto_rho_crossover: float = 0.85
    warm_start: bool = True
    compute_I0_direct: bool = True
    compute_dwr_bound: bool = False
    use_diagonal_balancing: bool = True
    use_r0_start: bool = False
    adaptive_tol: bool = False
    warm_start_max_dE_eV: float = 5.0
    pmg_l_coarse: int = 3
    pmg_t_thresh: float = 0.15
    sweep_group_size: int = 0
    sweep_max_order: int = 8
    sweep_omega: float = 1.0
    omega_arnoldi_m: int = 10
    dag_ordering: int = 1
    dag_symmetric_sgs: bool = True
    dag_max_sweeps: int = 12
    enable_reflection_symmetry: bool = False
    cbs_use_osnabrugge_shift: bool = True
    cocg_block_atoms: int = 1
    pcocr_block_size: int = 2
    pcocr_recycle_k: int = 0
    star_root_atoms: int = 13
    ramsauer_t_cutoff: float = 1e-12

    def to_c_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PostConfig:
    """Light polarization, photon geometry, surface barrier model, and detector output options.

    Angle sign convention for ``pol_mode="goniometer_linear"``:
      ``korringa`` evaluates the beam direction in the crystal frame using
      ``e_th = theta + light_theta_deg`` (matching ``MsSpec`` ``src_theta``), which has the
      **opposite sign** to ``EDAC``'s ``movable cluster`` convention (``e_th = theta - beta``).
      Use :meth:`from_edac_beta` to match a fixed synchrotron beam-to-analyzer angle ``beta``
      directly (e.g. PEARL ``beta=60`` -> ``light_theta_deg=-60.0``).
    """

    pol_mode: str = "fixed_linear"
    pol_theta_deg: float = 0.0
    pol_phi_deg: float = 0.0
    use_pol_vec: bool = False
    pol_vec: Tuple[Union[float, complex], Union[float, complex], Union[float, complex]] = (0.0, 0.0, 1.0)
    light_theta_deg: float = 54.7356
    light_phi_deg: float = 0.0
    light_pol_alpha_deg: float = 0.0
    fixed_crystal: bool = False
    barrier_model: str = "sharp_snell"
    jennings_z_im_A: float = 0.0
    jennings_lambda_inv_A: float = 1.0
    z_surf_softplus_tau_A: float = 0.0
    apply_snell_jacobian: bool = False
    cone_sigma_deg: float = 0.0
    farfield_dw: bool = False
    farfield_dw_correlated: bool = False
    store_detector_amps: bool = False
    store_per_emitter: bool = False
    device: str = "auto"

    @classmethod
    def from_edac_beta(cls, beta_deg: float, **kwargs: Any) -> "PostConfig":
        """Construct a ``goniometer_linear`` PostConfig matching EDAC ``movable cluster`` + ``beta``."""
        kwargs.setdefault("pol_mode", "goniometer_linear")
        kwargs.setdefault("light_theta_deg", -float(beta_deg))
        kwargs.setdefault("fixed_crystal", False)
        return cls(**kwargs)

    def to_c_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["pol_vec"] = [complex(x) for x in self.pol_vec]
        return d


# ---------------------------------------------------------------------------
# JSON-Schema Validation Tables (matching pybind_capi.cpp norm_enum_token)
# ---------------------------------------------------------------------------


def _norm_token(value: str) -> str:
    return "".join(ch.lower() for ch in value if ch not in ("_", "-") and not ch.isspace())


_ENUM_VALUES: Dict[str, frozenset[str]] = {
    "xc_model": frozenset(
        {
            "hedinlundqvistreal",
            "hlreal",
            "hedinlundqvistcomplex",
            "hlcomplex",
            "hl",
            "xalpha",
            "slaterlda",
            "slater",
            "lda",
        }
    ),
    "mt_rule": frozenset({"norman", "touching", "fixed"}),
    "imfp_model": frozenset({"fixed", "const", "tpp2m", "tpp", "seahdench", "seah", "hedinlundqvist", "hl"}),
    "v0_model": frozenset(
        {"constant", "const", "hedinlundqvistdynamic", "hldynamic", "dynamic", "hl", "dftprojected", "dft"}
    ),
    "emitter_screening": frozenset(
        {"neutral", "none", "gs", "zplusone", "z+1", "zplus1", "slatertransition", "slater", "transition"}
    ),
    "thermal_model": frozenset(
        {
            "static",
            "frozen",
            "none",
            "brouderdebye",
            "debye",
            "brouder",
            "broudereinstein",
            "einstein",
            "surfacedebyebrouder",
            "surfacedebye",
            "surface",
            "correlateddebyeedge",
            "correlateddebye",
            "cdw",
            "beniplatzman",
        }
    ),
    "device": frozenset({"auto", "cpu", "gpu", "cuda"}),
    "propagator_mode": frozenset(
        {
            "auto",
            "pairrtr",
            "rtr",
            "shellgemm",
            "gemm",
            "shell",
            "fmmoctree",
            "fmm",
            "edgedp",
            "ra",
            "rehralbers",
            "rehraibers",
        }
    ),
    "precision": frozenset(
        {
            "fp64",
            "f64",
            "double",
            "64",
            "fp32",
            "f32",
            "float",
            "32",
            "mixedfp32fp64",
            "mixed",
            "fp32fp64",
            "fp16fp64",
            "fp16",
        }
    ),
    "formulation": frozenset({"auto", "forward", "fwd", "reciprocity", "recip", "adjoint"}),
    "solver_method": frozenset(
        {
            "auto",
            "singlescattering",
            "ss",
            "denselu",
            "lu",
            "denselufp16",
            "lufp16",
            "fp16",
            "fgmresp3ord2",
            "p3ord2",
            "fgmresp3",
            "gmresp3",
            "p3",
            "fgmres",
            "gmres",
            "fgmresp2core",
            "p2core",
            "fgmresp2",
            "gmresp2",
            "p2",
            "cbs",
            "born",
            "edgedp",
            "symldl",
            "ldl",
            "cocg",
            "bicgstabtree",
            "bicgstab",
            "fgmrestree",
            "gmrestree",
            "fgmrespmultigrid",
            "pmultigrid",
            "pmg",
            "outwardsweep",
            "sweep",
            "fgmressweep",
            "gmressweep",
            "renormseriesomega",
            "omegaseries",
            "renormomega",
            "edgedpdag",
            "dag",
            "blockpcocr",
            "pcocr",
            "blockpcocrpair2",
            "blockpcocrpair4",
            "blockpcocrstartree",
            "pcocrstartree",
            "startree",
            "treecheb4rre",
            "treechebrre",
            "cheb4rre",
        }
    ),
    "pol_mode": frozenset(
        {
            "fixedlinear",
            "fixed",
            "linear",
            "goniometerlinear",
            "goniometer",
            "unpolarized",
            "unpol",
            "circularplus",
            "rcp",
            "plus",
            "circ+",
            "circularminus",
            "lcp",
            "minus",
            "circ-",
        }
    ),
    "barrier_model": frozenset(
        {"sharpsnell", "sharp", "snell", "smoothdft", "dft", "jenningsimage", "jennings"}
    ),
    "scan_type": frozenset({"polar", "stereographic", "stereo", "energy"}),
}

_TOP_LEVEL_KEYS = frozenset(
    {
        "@module",
        "@class",
        "schema_version",
        "potential",
        "propagator",
        "fmm",
        "solver",
        "post",
        "cluster",
        "scan",
        "domains",
        "metadata",
    }
)

_DEPRECATED_TOP_LEVEL_KEYS: Dict[str, str] = {
    "config_version": "schema_version",
    "pot": "potential",
    "prop": "propagator",
    "solv": "solver",
    "material": "cluster['builder']",
    "tmat_convention": "t_convention",
}

_DEPRECATED_SUB_KEYS: Dict[str, Dict[str, str]] = {
    "potential": {"screening": "emitter_screening"},
    "propagator": {"propagator": "mode"},
    "solver": {},
    "fmm": {},
    "post": {},
}


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, bool)


def _is_strict_real(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        return False
    return math.isfinite(float(val))


def _is_strict_bool(val: Any) -> bool:
    return isinstance(val, (bool, np.bool_))


def _require_bool(val: Any, path: str) -> None:
    if not _is_strict_bool(val):
        raise ValueError(f"{path} must be a bool, got {type(val).__name__} ({val!r})")


def _require_int(
    val: Any,
    path: str,
    *,
    min_val: Optional[int] = None,
    max_val: Optional[int] = None,
    choices: Optional[Tuple[int, ...]] = None,
) -> None:
    if not _is_strict_int(val):
        raise ValueError(f"{path} must be an int, got {type(val).__name__} ({val!r})")
    iv = int(val)
    if min_val is not None and iv < min_val:
        raise ValueError(f"{path} must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"{path} must be <= {max_val}, got {iv}")
    if choices is not None and iv not in choices:
        raise ValueError(f"{path} must be one of {choices}, got {iv}")


def _require_float(
    val: Any,
    path: str,
    *,
    min_val: Optional[float] = None,
    gt_val: Optional[float] = None,
    max_val: Optional[float] = None,
    lt_val: Optional[float] = None,
) -> None:
    if not _is_strict_real(val):
        raise ValueError(f"{path} must be a finite real number, got {type(val).__name__} ({val!r})")
    fv = float(val)
    if min_val is not None and fv < min_val:
        raise ValueError(f"{path} must be >= {min_val}, got {fv}")
    if gt_val is not None and fv <= gt_val:
        raise ValueError(f"{path} must be > {gt_val}, got {fv}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"{path} must be <= {max_val}, got {fv}")
    if lt_val is not None and fv >= lt_val:
        raise ValueError(f"{path} must be < {lt_val}, got {fv}")


def _require_enum(val: Any, enum_name: str, path: str) -> None:
    if not isinstance(val, str):
        raise ValueError(f"{path} must be a str, got {type(val).__name__} ({val!r})")
    tok = _norm_token(val)
    allowed = _ENUM_VALUES[enum_name]
    if tok not in allowed:
        raise ValueError(f"Invalid {path}={val!r}; expected one of {sorted(allowed)}")


def _encode_pol_vec_element(val: Union[float, complex]) -> Union[float, Dict[str, float]]:
    if isinstance(val, (complex, np.complexfloating)):
        re = float(val.real)
        im = float(val.imag)
        if im == 0.0:
            return re
        return {"real": re, "imag": im}
    if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool):
        return float(val)
    raise ValueError(f"Unsupported pol_vec entry {val!r}")


def decode_pol_vec_element(val: Any) -> Union[float, complex]:
    """Decode a JSON-safe or complex ``pol_vec`` entry into ``float`` or ``complex``."""
    if isinstance(val, bool):
        raise ValueError(f"pol_vec element cannot be bool ({val!r})")
    if isinstance(val, (int, float, np.integer, np.floating)):
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"pol_vec element must be finite, got {val!r}")
        return fv
    if isinstance(val, (complex, np.complexfloating)):
        re, im = float(val.real), float(val.imag)
        if not (math.isfinite(re) and math.isfinite(im)):
            raise ValueError(f"pol_vec element must be finite, got {val!r}")
        return re if im == 0.0 else complex(re, im)
    if isinstance(val, Mapping):
        if "real" not in val or "imag" not in val:
            raise ValueError(f"Complex pol_vec dict must have 'real' and 'imag' keys, got {dict(val)!r}")
        re = float(val["real"])
        im = float(val["imag"])
        if not (math.isfinite(re) and math.isfinite(im)):
            raise ValueError(f"pol_vec element must be finite, got {val!r}")
        return re if im == 0.0 else complex(re, im)
    if isinstance(val, (list, tuple)) and len(val) == 2:
        re = float(val[0])
        im = float(val[1])
        if not (math.isfinite(re) and math.isfinite(im)):
            raise ValueError(f"pol_vec element must be finite, got {val!r}")
        return re if im == 0.0 else complex(re, im)
    if isinstance(val, str):
        c = complex(val)
        if not (math.isfinite(c.real) and math.isfinite(c.imag)):
            raise ValueError(f"pol_vec element must be finite, got {val!r}")
        return float(c.real) if c.imag == 0.0 else c
    raise ValueError(f"Cannot decode pol_vec element {val!r}")


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        if np.iscomplexobj(obj):
            return {"real": obj.real.tolist(), "imag": obj.imag.tolist()}
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.complexfloating, complex)):
        return {"real": float(obj.real), "imag": float(obj.imag)}
    if isinstance(obj, PurePath):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "__dataclass_fields__"):
        return _json_safe(asdict(obj))
    return obj


def _validate_subdict_keys(sub_data: Mapping[str, Any], dc_cls: type, section: str) -> None:
    allowed = {f.name for f in fields(dc_cls)}
    deprecated = _DEPRECATED_SUB_KEYS.get(section, {})
    for key in sub_data:
        if key in deprecated:
            raise ValueError(f"Deprecated key {key!r} in '{section}'; use {deprecated[key]!r} instead.")
        if key not in allowed:
            raise ValueError(f"Unknown key {key!r} in '{section}'; valid keys: {sorted(allowed)}")


# ---------------------------------------------------------------------------
# Unified KorringaConfig Schema & Presets
# ---------------------------------------------------------------------------


@dataclass
class KorringaConfig:
    """Complete, schema-versioned configuration for a reproducible `korringa` calculation."""

    schema_version: str = KORRINGA_CONFIG_SCHEMA
    potential: PotentialConfig = field(default_factory=PotentialConfig)
    propagator: PropagatorConfig = field(default_factory=PropagatorConfig)
    fmm: FmmConfig = field(default_factory=FmmConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    post: PostConfig = field(default_factory=PostConfig)
    cluster: Optional[Dict[str, Any]] = None
    scan: Optional[Dict[str, Any]] = None
    domains: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate schema version, types, enums, ranges, and nested sections (zero external deps)."""
        if not isinstance(self.schema_version, str) or self.schema_version not in _SUPPORTED_CONFIG_SCHEMAS:
            raise ValueError(
                f"Unsupported KorringaConfig schema_version={self.schema_version!r}; "
                f"expected one of {sorted(_SUPPORTED_CONFIG_SCHEMAS)}"
            )

        if not isinstance(self.potential, PotentialConfig):
            raise ValueError(f"potential must be PotentialConfig, got {type(self.potential).__name__}")
        if not isinstance(self.propagator, PropagatorConfig):
            raise ValueError(f"propagator must be PropagatorConfig, got {type(self.propagator).__name__}")
        if not isinstance(self.fmm, FmmConfig):
            raise ValueError(f"fmm must be FmmConfig, got {type(self.fmm).__name__}")
        if not isinstance(self.solver, SolverConfig):
            raise ValueError(f"solver must be SolverConfig, got {type(self.solver).__name__}")
        if not isinstance(self.post, PostConfig):
            raise ValueError(f"post must be PostConfig, got {type(self.post).__name__}")

        # --- PotentialConfig ---
        pot = self.potential
        _require_enum(pot.xc_model, "xc_model", "potential.xc_model")
        _require_enum(pot.mt_rule, "mt_rule", "potential.mt_rule")
        _require_enum(pot.imfp_model, "imfp_model", "potential.imfp_model")
        _require_enum(pot.v0_model, "v0_model", "potential.v0_model")
        _require_enum(pot.emitter_screening, "emitter_screening", "potential.emitter_screening")
        _require_enum(pot.thermal_model, "thermal_model", "potential.thermal_model")
        _require_enum(pot.device, "device", "potential.device")
        _require_float(pot.imfp_override_A, "potential.imfp_override_A")
        _require_bool(pot.use_v_mt0_override, "potential.use_v_mt0_override")
        _require_float(pot.v_mt0_override_eV, "potential.v_mt0_override_eV")
        _require_float(pot.v0_override_eV, "potential.v0_override_eV")
        _require_bool(pot.scalar_relativistic, "potential.scalar_relativistic")
        _require_int(pot.radial_grid_points, "potential.radial_grid_points", min_val=3)
        _require_float(pot.r_min_A, "potential.r_min_A", gt_val=0.0)
        _require_float(pot.mattheiss_cutoff_A, "potential.mattheiss_cutoff_A", gt_val=0.0)
        _require_int(pot.l_max, "potential.l_max", min_val=0, max_val=64)
        _require_int(pot.l_max_thermal_pad, "potential.l_max_thermal_pad", min_val=0, max_val=32)
        _require_bool(pot.adaptive_lmax, "potential.adaptive_lmax")
        _require_float(pot.lmax_trunc_eps, "potential.lmax_trunc_eps", gt_val=0.0, max_val=1.0)
        _require_int(pot.l_max_min, "potential.l_max_min", min_val=0, max_val=int(pot.l_max))
        _require_bool(pot.include_zpm, "potential.include_zpm")
        _require_float(pot.einstein_temp_K, "potential.einstein_temp_K", min_val=0.0)
        _require_float(pot.surface_debye_ratio, "potential.surface_debye_ratio", gt_val=0.0)
        _require_float(pot.surface_decay_length_A, "potential.surface_decay_length_A", gt_val=0.0)

        # --- PropagatorConfig ---
        prop = self.propagator
        _require_enum(prop.mode, "propagator_mode", "propagator.mode")
        _require_enum(prop.precision, "precision", "propagator.precision")
        _require_enum(prop.device, "device", "propagator.device")
        _require_bool(prop.enable_k3_dedup, "propagator.enable_k3_dedup")
        _require_float(prop.dedup_tol, "propagator.dedup_tol", min_val=0.0)
        _require_bool(prop.enable_k5_prune, "propagator.enable_k5_prune")
        _require_float(prop.prune_tau, "propagator.prune_tau", min_val=0.0)
        _require_bool(prop.enable_k5_ltrunc, "propagator.enable_k5_ltrunc")
        _require_float(prop.born_ltrunc_tol, "propagator.born_ltrunc_tol", min_val=0.0)
        _require_bool(prop.use_c2_taper, "propagator.use_c2_taper")
        _require_float(prop.taper_rc_A, "propagator.taper_rc_A", min_val=0.0)
        _require_float(prop.taper_width_A, "propagator.taper_width_A", gt_val=0.0)
        _require_bool(prop.enable_cdw_edges, "propagator.enable_cdw_edges")
        _require_float(prop.cdw_damping_scale, "propagator.cdw_damping_scale", min_val=0.0)
        _require_bool(prop.cdw_include_zpm, "propagator.cdw_include_zpm")
        _require_float(prop.cdw_temperature_K, "propagator.cdw_temperature_K")
        _require_float(prop.near_neighbor_cutoff_factor, "propagator.near_neighbor_cutoff_factor", gt_val=0.0)
        _require_float(prop.shell_gemm_tol_A, "propagator.shell_gemm_tol_A", min_val=0.0)
        _require_int(prop.shell_min_batch, "propagator.shell_min_batch", min_val=1)
        _require_float(prop.lattice_spacing_A, "propagator.lattice_spacing_A", min_val=0.0)
        _require_int(prop.ra_nu, "propagator.ra_nu", min_val=0, max_val=12)
        _require_int(prop.max_scattering_order, "propagator.max_scattering_order", min_val=0)
        _require_bool(prop.edgedp_wynn_pade, "propagator.edgedp_wynn_pade")
        _require_float(prop.edgedp_max_gb, "propagator.edgedp_max_gb", gt_val=0.0)
        _require_bool(prop.edgedp_ss_bootstrap, "propagator.edgedp_ss_bootstrap")
        _require_bool(prop.enable_su2_taylor_cluster, "propagator.enable_su2_taylor_cluster")
        _require_float(prop.su2_taylor_tol, "propagator.su2_taylor_tol", min_val=0.0)
        _require_int(prop.edgedp_extrap_mode, "propagator.edgedp_extrap_mode", choices=(0, 1, 2, 3))

        # --- FmmConfig ---
        fmm = self.fmm
        _require_int(fmm.leaf_max_atoms, "fmm.leaf_max_atoms", min_val=1)
        _require_int(fmm.multipole_order, "fmm.multipole_order", min_val=1, max_val=32)
        _require_float(fmm.mac_theta, "fmm.mac_theta", gt_val=0.0, max_val=1.5)
        _require_float(fmm.imfp_prune_tau, "fmm.imfp_prune_tau", min_val=0.0)
        _require_enum(fmm.precision, "precision", "fmm.precision")
        _require_enum(fmm.device, "device", "fmm.device")

        # --- SolverConfig ---
        solv = self.solver
        _require_enum(solv.formulation, "formulation", "solver.formulation")
        _require_enum(solv.method, "solver_method", "solver.method")
        _require_enum(solv.device, "device", "solver.device")
        _require_enum(solv.precision, "precision", "solver.precision")
        _require_bool(solv.thermal_tmatrix, "solver.thermal_tmatrix")
        _require_float(solv.tol, "solver.tol", gt_val=0.0, lt_val=1.0)
        _require_int(solv.gmres_restart, "solver.gmres_restart", min_val=1)
        _require_int(solv.max_iters, "solver.max_iters", min_val=1)
        _require_int(solv.max_refinement_steps, "solver.max_refinement_steps", min_val=0)
        _require_float(solv.refinement_tol, "solver.refinement_tol", gt_val=0.0)
        _require_bool(solv.fp16_refine, "solver.fp16_refine")
        _require_int(solv.p2_core_atoms, "solver.p2_core_atoms", min_val=1)
        _require_int(solv.p3_order, "solver.p3_order", min_val=0)
        _require_float(solv.cbs_alpha_re, "solver.cbs_alpha_re")
        _require_float(solv.cbs_alpha_im, "solver.cbs_alpha_im")
        _require_float(solv.cbs_t_cutoff, "solver.cbs_t_cutoff", min_val=0.0)
        _require_int(solv.auto_dense_lu_max_n, "solver.auto_dense_lu_max_n", min_val=0)
        _require_float(solv.auto_rho_crossover, "solver.auto_rho_crossover", gt_val=0.0, max_val=2.0)
        _require_bool(solv.warm_start, "solver.warm_start")
        _require_bool(solv.compute_I0_direct, "solver.compute_I0_direct")
        _require_bool(solv.compute_dwr_bound, "solver.compute_dwr_bound")
        _require_bool(solv.use_diagonal_balancing, "solver.use_diagonal_balancing")
        _require_bool(solv.use_r0_start, "solver.use_r0_start")
        _require_bool(solv.adaptive_tol, "solver.adaptive_tol")
        _require_float(solv.warm_start_max_dE_eV, "solver.warm_start_max_dE_eV", min_val=0.0)
        _require_int(solv.pmg_l_coarse, "solver.pmg_l_coarse", min_val=0)
        _require_float(solv.pmg_t_thresh, "solver.pmg_t_thresh", min_val=0.0, max_val=1.0)
        _require_int(solv.sweep_group_size, "solver.sweep_group_size", min_val=0)
        _require_int(solv.sweep_max_order, "solver.sweep_max_order", min_val=1)
        _require_float(solv.sweep_omega, "solver.sweep_omega", gt_val=0.0, max_val=2.0)
        _require_int(solv.omega_arnoldi_m, "solver.omega_arnoldi_m", min_val=1)
        _require_int(solv.dag_ordering, "solver.dag_ordering", choices=(0, 1, 2, 3))
        _require_bool(solv.dag_symmetric_sgs, "solver.dag_symmetric_sgs")
        _require_int(solv.dag_max_sweeps, "solver.dag_max_sweeps", min_val=1)
        _require_bool(solv.enable_reflection_symmetry, "solver.enable_reflection_symmetry")
        _require_bool(solv.cbs_use_osnabrugge_shift, "solver.cbs_use_osnabrugge_shift")
        _require_int(solv.cocg_block_atoms, "solver.cocg_block_atoms", min_val=1)
        _require_int(solv.pcocr_block_size, "solver.pcocr_block_size", min_val=1)
        _require_int(solv.pcocr_recycle_k, "solver.pcocr_recycle_k", min_val=0)
        _require_int(solv.star_root_atoms, "solver.star_root_atoms", min_val=1)
        _require_float(solv.ramsauer_t_cutoff, "solver.ramsauer_t_cutoff", min_val=0.0)

        # --- PostConfig ---
        post = self.post
        _require_enum(post.pol_mode, "pol_mode", "post.pol_mode")
        _require_float(post.pol_theta_deg, "post.pol_theta_deg")
        _require_float(post.pol_phi_deg, "post.pol_phi_deg")
        _require_bool(post.use_pol_vec, "post.use_pol_vec")
        if not isinstance(post.pol_vec, (tuple, list)) or len(post.pol_vec) != 3:
            raise ValueError(f"post.pol_vec must be a length-3 sequence, got {post.pol_vec!r}")
        for idx, elem in enumerate(post.pol_vec):
            if isinstance(elem, bool) or not isinstance(
                elem, (int, float, complex, np.integer, np.floating, np.complexfloating)
            ):
                raise ValueError(
                    f"post.pol_vec[{idx}] must be numeric/complex, got {type(elem).__name__} ({elem!r})"
                )
            c = complex(elem)
            if not (math.isfinite(c.real) and math.isfinite(c.imag)):
                raise ValueError(f"post.pol_vec[{idx}] must be finite, got {elem!r}")
        _require_float(post.light_theta_deg, "post.light_theta_deg")
        _require_float(post.light_phi_deg, "post.light_phi_deg")
        _require_float(post.light_pol_alpha_deg, "post.light_pol_alpha_deg")
        _require_bool(post.fixed_crystal, "post.fixed_crystal")
        _require_enum(post.barrier_model, "barrier_model", "post.barrier_model")
        _require_float(post.jennings_z_im_A, "post.jennings_z_im_A")
        _require_float(post.jennings_lambda_inv_A, "post.jennings_lambda_inv_A", gt_val=0.0)
        _require_float(post.z_surf_softplus_tau_A, "post.z_surf_softplus_tau_A", min_val=0.0)
        _require_bool(post.apply_snell_jacobian, "post.apply_snell_jacobian")
        _require_float(post.cone_sigma_deg, "post.cone_sigma_deg", min_val=0.0)
        _require_bool(post.farfield_dw, "post.farfield_dw")
        _require_bool(post.farfield_dw_correlated, "post.farfield_dw_correlated")
        _require_bool(post.store_detector_amps, "post.store_detector_amps")
        _require_bool(post.store_per_emitter, "post.store_per_emitter")
        _require_enum(post.device, "device", "post.device")

        # --- Optional sections ---
        if self.cluster is not None:
            if not isinstance(self.cluster, dict):
                raise ValueError(f"cluster must be a dict or None, got {type(self.cluster).__name__}")
            if "l_max" in self.cluster and self.cluster["l_max"] is not None:
                _require_int(self.cluster["l_max"], "cluster.l_max", min_val=0, max_val=64)
            if "temperature_K" in self.cluster and self.cluster["temperature_K"] is not None:
                _require_float(self.cluster["temperature_K"], "cluster.temperature_K", min_val=0.0)
            if "positions" in self.cluster and "symbols" in self.cluster:
                if len(self.cluster["positions"]) != len(self.cluster["symbols"]):
                    raise ValueError("cluster.positions and cluster.symbols length mismatch")

        if self.scan is not None:
            if not isinstance(self.scan, dict):
                raise ValueError(f"scan must be a dict or None, got {type(self.scan).__name__}")
            if "type" in self.scan and self.scan["type"] is not None:
                _require_enum(self.scan["type"], "scan_type", "scan.type")
            for ek in ("energy_eV", "ke_eV", "e_min_eV", "e_max_eV", "e_step_eV"):
                if ek in self.scan and self.scan[ek] is not None:
                    _require_float(self.scan[ek], f"scan.{ek}", gt_val=0.0)

        if self.domains is not None and not isinstance(self.domains, dict):
            raise ValueError(f"domains must be a dict or None, got {type(self.domains).__name__}")

        if not isinstance(self.metadata, dict):
            raise ValueError(f"metadata must be a dict, got {type(self.metadata).__name__}")

    def as_dict(self) -> Dict[str, Any]:
        """Serialize into a JSON-safe dictionary with ``@module`` / ``@class`` / ``schema_version``."""
        post_dict = asdict(self.post)
        post_dict["pol_vec"] = [_encode_pol_vec_element(v) for v in self.post.pol_vec]
        return {
            "@module": self.__class__.__module__,
            "@class": self.__class__.__name__,
            "schema_version": self.schema_version,
            "potential": asdict(self.potential),
            "propagator": asdict(self.propagator),
            "fmm": asdict(self.fmm),
            "solver": asdict(self.solver),
            "post": post_dict,
            "cluster": None if self.cluster is None else _json_safe(dict(self.cluster)),
            "scan": None if self.scan is None else _json_safe(dict(self.scan)),
            "domains": None if self.domains is None else _json_safe(dict(self.domains)),
            "metadata": _json_safe(dict(self.metadata)),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "KorringaConfig":
        """Reconstruct and validate a ``KorringaConfig`` from a mapping, filling defaults."""
        if not isinstance(data, Mapping):
            raise ValueError(f"KorringaConfig.from_dict expected a mapping, got {type(data).__name__}")

        for key in data:
            if key in _DEPRECATED_TOP_LEVEL_KEYS:
                raise ValueError(
                    f"Deprecated top-level key {key!r} in KorringaConfig; "
                    f"use {_DEPRECATED_TOP_LEVEL_KEYS[key]!r} instead."
                )
            if key not in _TOP_LEVEL_KEYS:
                raise ValueError(
                    f"Unknown top-level key {key!r} in KorringaConfig; "
                    f"allowed keys: {sorted(_TOP_LEVEL_KEYS)}"
                )

        if "@class" in data and data["@class"] != cls.__name__:
            raise ValueError(f"Mismatched @class={data['@class']!r}; expected {cls.__name__!r}")
        if "@module" in data and not isinstance(data["@module"], str):
            raise ValueError(f"@module must be a str, got {type(data['@module']).__name__}")

        def _build_sub(section: str, dc_cls: type) -> Any:
            raw = data.get(section)
            if raw is None:
                return dc_cls()
            if isinstance(raw, dc_cls):
                return dc_cls(**asdict(raw))
            if not isinstance(raw, Mapping):
                raise ValueError(f"'{section}' must be a mapping or None, got {type(raw).__name__}")
            _validate_subdict_keys(raw, dc_cls, section)
            kw = dict(raw)
            if section == "post" and "pol_vec" in kw and kw["pol_vec"] is not None:
                pv = kw["pol_vec"]
                if not isinstance(pv, (list, tuple)) or len(pv) != 3:
                    raise ValueError(f"post.pol_vec must have length 3, got {pv!r}")
                kw["pol_vec"] = tuple(decode_pol_vec_element(v) for v in pv)
            return dc_cls(**kw)

        cluster_raw = data.get("cluster")
        if cluster_raw is not None and not isinstance(cluster_raw, Mapping):
            raise ValueError(f"'cluster' must be a mapping or None, got {type(cluster_raw).__name__}")
        scan_raw = data.get("scan")
        if scan_raw is not None and not isinstance(scan_raw, Mapping):
            raise ValueError(f"'scan' must be a mapping or None, got {type(scan_raw).__name__}")
        domains_raw = data.get("domains")
        if domains_raw is not None and not isinstance(domains_raw, Mapping):
            raise ValueError(f"'domains' must be a mapping or None, got {type(domains_raw).__name__}")
        meta_raw = data.get("metadata")
        if meta_raw is not None and not isinstance(meta_raw, Mapping):
            raise ValueError(f"'metadata' must be a mapping or None, got {type(meta_raw).__name__}")

        cfg = cls(
            schema_version=str(data.get("schema_version", KORRINGA_CONFIG_SCHEMA)),
            potential=_build_sub("potential", PotentialConfig),
            propagator=_build_sub("propagator", PropagatorConfig),
            fmm=_build_sub("fmm", FmmConfig),
            solver=_build_sub("solver", SolverConfig),
            post=_build_sub("post", PostConfig),
            cluster=None if cluster_raw is None else dict(cluster_raw),
            scan=None if scan_raw is None else dict(scan_raw),
            domains=None if domains_raw is None else dict(domains_raw),
            metadata={} if meta_raw is None else dict(meta_raw),
        )
        cfg.validate()
        return cfg

    def to_json(self, path: Optional[Union[str, Path]] = None, indent: int = 2) -> str:
        """Validate and serialize this configuration to a deterministic JSON string."""
        self.validate()

        def _json_default(obj: Any) -> Any:
            if isinstance(obj, PurePath):
                return str(obj)
            raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

        text = json.dumps(self.as_dict(), indent=indent, default=_json_default) + "\n"
        if path is not None:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_json(cls, source: Union[str, Path]) -> "KorringaConfig":
        """Load and validate a ``KorringaConfig`` from a JSON string or ``.json`` path."""
        if isinstance(source, Path):
            text = source.read_text(encoding="utf-8")
        else:
            s = str(source)
            if s.lstrip().startswith("{"):
                text = s
            else:
                p = Path(s)
                if p.is_file():
                    text = p.read_text(encoding="utf-8")
                elif s.lower().endswith(".json") or "/" in s or "\\" in s:
                    raise FileNotFoundError(f"KorringaConfig JSON file not found: {s}")
                else:
                    text = s
        return cls.from_dict(json.loads(text))

    # --- Spectroscopy Presets ---

    @classmethod
    def for_ped(
        cls,
        *,
        l_max: int = 10,
        device: str = "auto",
        method: str = "auto",
        formulation: str = "auto",
        tol: float = 1e-4,
        cluster: Optional[Dict[str, Any]] = None,
        scan: Optional[Dict[str, Any]] = None,
    ) -> "KorringaConfig":
        """Standard Photoelectron Diffraction (PED) configuration preset."""
        cfg = cls(
            potential=PotentialConfig(
                xc_model="hedin_lundqvist_complex",
                imfp_model="tpp2m",
                v0_model="constant",
                l_max=int(l_max),
                thermal_model="brouder_debye",
                device=device,
            ),
            propagator=PropagatorConfig(mode="auto", enable_k3_dedup=True, device=device),
            fmm=FmmConfig(device=device),
            solver=SolverConfig(formulation=formulation, method=method, tol=float(tol), device=device),
            post=PostConfig(pol_mode="fixed_linear", barrier_model="sharp_snell", device=device),
            cluster=cluster,
            scan=scan
            or {
                "type": "polar",
                "energy_eV": 150.0,
                "theta_min_deg": 0.0,
                "theta_max_deg": 80.0,
                "theta_step_deg": 2.0,
                "phi_deg": 0.0,
            },
            metadata={"preset": "ped", "spectroscopy": "PED"},
        )
        cfg.validate()
        return cfg

    @classmethod
    def for_xpd(
        cls,
        *,
        l_max: int = 14,
        energy_eV: float = 800.0,
        device: str = "auto",
        method: str = "auto",
        formulation: str = "auto",
        tol: float = 1e-4,
        cluster: Optional[Dict[str, Any]] = None,
        scan: Optional[Dict[str, Any]] = None,
    ) -> "KorringaConfig":
        """X-ray Photoelectron Diffraction (XPD) stereographic forward-focusing preset."""
        cfg = cls(
            potential=PotentialConfig(
                xc_model="hedin_lundqvist_complex",
                imfp_model="tpp2m",
                v0_model="constant",
                l_max=int(l_max),
                thermal_model="brouder_debye",
                device=device,
            ),
            propagator=PropagatorConfig(mode="auto", enable_k3_dedup=True, device=device),
            fmm=FmmConfig(multipole_order=12, device=device),
            solver=SolverConfig(formulation=formulation, method=method, tol=float(tol), device=device),
            post=PostConfig(pol_mode="fixed_linear", barrier_model="sharp_snell", device=device),
            cluster=cluster,
            scan=scan
            or {
                "type": "stereographic",
                "energy_eV": float(energy_eV),
                "n_theta": 41,
                "theta_max_deg": 80.0,
                "n_phi": 72,
                "phi_max_deg": 355.0,
            },
            metadata={"preset": "xpd", "spectroscopy": "XPD"},
        )
        cfg.validate()
        return cfg

    @classmethod
    def for_phd(
        cls,
        *,
        l_max: int = 10,
        e_min_eV: float = 50.0,
        e_max_eV: float = 400.0,
        e_step_eV: float = 5.0,
        device: str = "auto",
        method: str = "auto",
        formulation: str = "auto",
        tol: float = 1e-4,
        cluster: Optional[Dict[str, Any]] = None,
        scan: Optional[Dict[str, Any]] = None,
    ) -> "KorringaConfig":
        """Scanned-Energy Photoelectron Diffraction (PhD) preset with warm-start & dynamic V0."""
        cfg = cls(
            potential=PotentialConfig(
                xc_model="hedin_lundqvist_complex",
                imfp_model="tpp2m",
                v0_model="hedin_lundqvist_dynamic",
                l_max=int(l_max),
                thermal_model="brouder_debye",
                device=device,
            ),
            propagator=PropagatorConfig(mode="auto", enable_k3_dedup=True, device=device),
            fmm=FmmConfig(device=device),
            solver=SolverConfig(
                formulation=formulation,
                method=method,
                tol=float(tol),
                warm_start=True,
                device=device,
            ),
            post=PostConfig(pol_mode="fixed_linear", barrier_model="sharp_snell", device=device),
            cluster=cluster,
            scan=scan
            or {
                "type": "energy",
                "e_min_eV": float(e_min_eV),
                "e_max_eV": float(e_max_eV),
                "e_step_eV": float(e_step_eV),
                "theta_deg": 0.0,
                "phi_deg": 0.0,
            },
            metadata={"preset": "phd", "spectroscopy": "PhD"},
        )
        cfg.validate()
        return cfg

    @classmethod
    def for_leed(
        cls,
        *,
        l_max: int = 8,
        e_min_eV: float = 30.0,
        e_max_eV: float = 250.0,
        e_step_eV: float = 2.0,
        device: str = "auto",
        method: str = "dense_lu",
        tol: float = 1e-6,
        cluster: Optional[Dict[str, Any]] = None,
        scan: Optional[Dict[str, Any]] = None,
    ) -> "KorringaConfig":
        """Low-Energy Electron Diffraction (LEED, no core-hole screening) preset."""
        cfg = cls(
            potential=PotentialConfig(
                xc_model="hedin_lundqvist_complex",
                imfp_model="tpp2m",
                v0_model="constant",
                emitter_screening="neutral",
                l_max=int(l_max),
                thermal_model="brouder_debye",
                device=device,
            ),
            propagator=PropagatorConfig(mode="auto", enable_k3_dedup=True, device=device),
            fmm=FmmConfig(device=device),
            solver=SolverConfig(
                formulation="auto",
                method=method,
                tol=float(tol),
                warm_start=True,
                device=device,
            ),
            post=PostConfig(pol_mode="unpolarized", barrier_model="sharp_snell", device=device),
            cluster=cluster,
            scan=scan
            or {
                "type": "energy",
                "e_min_eV": float(e_min_eV),
                "e_max_eV": float(e_max_eV),
                "e_step_eV": float(e_step_eV),
                "theta_deg": 0.0,
                "phi_deg": 0.0,
            },
            metadata={"preset": "leed", "spectroscopy": "LEED", "has_radial": False},
        )
        cfg.validate()
        return cfg

    @classmethod
    def for_arpefs(
        cls,
        *,
        l_max: int = 12,
        e_min_eV: float = 100.0,
        e_max_eV: float = 500.0,
        e_step_eV: float = 4.0,
        device: str = "auto",
        method: str = "auto",
        formulation: str = "auto",
        tol: float = 1e-4,
        cluster: Optional[Dict[str, Any]] = None,
        scan: Optional[Dict[str, Any]] = None,
    ) -> "KorringaConfig":
        """Angle-Resolved Photoemission Extended Fine Structure (ARPEFS) preset."""
        cfg = cls(
            potential=PotentialConfig(
                xc_model="hedin_lundqvist_complex",
                imfp_model="tpp2m",
                v0_model="hedin_lundqvist_dynamic",
                l_max=int(l_max),
                thermal_model="correlated_debye_edge",
                device=device,
            ),
            propagator=PropagatorConfig(
                mode="auto", enable_k3_dedup=True, enable_cdw_edges=True, device=device
            ),
            fmm=FmmConfig(device=device),
            solver=SolverConfig(
                formulation=formulation,
                method=method,
                tol=float(tol),
                warm_start=True,
                device=device,
            ),
            post=PostConfig(pol_mode="fixed_linear", barrier_model="sharp_snell", device=device),
            cluster=cluster,
            scan=scan
            or {
                "type": "energy",
                "e_min_eV": float(e_min_eV),
                "e_max_eV": float(e_max_eV),
                "e_step_eV": float(e_step_eV),
                "theta_deg": 0.0,
                "phi_deg": 0.0,
            },
            metadata={"preset": "arpefs", "spectroscopy": "ARPEFS"},
        )
        cfg.validate()
        return cfg

    @classmethod
    def for_haxpes(
        cls,
        *,
        l_max: int = 16,
        energy_eV: float = 3000.0,
        device: str = "auto",
        method: str = "auto",
        formulation: str = "auto",
        tol: float = 1e-4,
        cluster: Optional[Dict[str, Any]] = None,
        scan: Optional[Dict[str, Any]] = None,
    ) -> "KorringaConfig":
        """Hard X-ray Photoelectron Diffraction / Spectroscopy (HAXPES) preset."""
        cfg = cls(
            potential=PotentialConfig(
                xc_model="hedin_lundqvist_complex",
                imfp_model="tpp2m",
                v0_model="constant",
                scalar_relativistic=True,
                l_max=int(l_max),
                adaptive_lmax=True,
                l_max_min=6,
                thermal_model="brouder_debye",
                device=device,
            ),
            propagator=PropagatorConfig(
                mode="auto",
                enable_k3_dedup=True,
                enable_k5_prune=True,
                enable_k5_ltrunc=True,
                device=device,
            ),
            fmm=FmmConfig(multipole_order=14, device=device),
            solver=SolverConfig(formulation=formulation, method=method, tol=float(tol), device=device),
            post=PostConfig(pol_mode="fixed_linear", barrier_model="sharp_snell", device=device),
            cluster=cluster,
            scan=scan
            or {
                "type": "polar",
                "energy_eV": float(energy_eV),
                "theta_min_deg": 0.0,
                "theta_max_deg": 75.0,
                "theta_step_deg": 1.0,
                "phi_deg": 0.0,
            },
            metadata={"preset": "haxpes", "spectroscopy": "HAXPES"},
        )
        cfg.validate()
        return cfg


__all__ = [
    "KORRINGA_CONFIG_SCHEMA",
    "PotentialConfig",
    "PropagatorConfig",
    "FmmConfig",
    "SolverConfig",
    "PostConfig",
    "KorringaConfig",
    "decode_pol_vec_element",
]
