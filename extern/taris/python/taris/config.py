"""Typed configuration hierarchy, JSON serialization, and spectroscopy presets for Taris."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import IntEnum
import json
import pathlib
from typing import Any, Mapping


class MtMode(IntEnum):
    """Muffin-tin sphere construction rule."""

    NORMAN = 0
    TOUCHING = 1
    AFOLP = 2
    NORMAN_CHARGE = 3


def parse_mt_mode(mode: str | int | MtMode) -> MtMode:
    if isinstance(mode, MtMode):
        return mode
    if isinstance(mode, int):
        return MtMode(mode)
    key = mode.strip().lower().replace("-", "_")
    mapping = {
        "norman": MtMode.NORMAN,
        "overlap": MtMode.NORMAN,
        "touching": MtMode.TOUCHING,
        "afolp": MtMode.AFOLP,
        "auto_overlap": MtMode.AFOLP,
        "norman_charge": MtMode.NORMAN_CHARGE,
        "norman_q": MtMode.NORMAN_CHARGE,
        "stdcrm": MtMode.NORMAN_CHARGE,
    }
    if key in mapping:
        return mapping[key]
    raise ValueError(f"Unknown muffin-tin mode: {mode!r}")


@dataclass
class CoreHole:
    """Explicit final-state core-hole specification (Slater transition-state capable).

    Parameters
    ----------
    level : str | None
        Core shell label (e.g. ``"1s"``, ``"2p"``, ``"2p3/2"``, ``"3d"``, ``"4f"``) or ``None``.
    fraction : float
        Fractional occupation removed from ``level`` in ``[0.0, 1.0]``.
        ``1.0`` = full Z+1 / screened core hole; ``0.5`` = Slater transition state; ``0.0`` = ground state.
    relaxed : bool
        If True, add ``fraction`` screening electron to the outermost valence shell.
    """

    level: str | None = "2p"
    fraction: float = 1.0
    relaxed: bool = True

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.fraction) <= 1.0):
            raise ValueError(f"CoreHole.fraction must be in [0.0, 1.0], got {self.fraction}")
        self.fraction = float(self.fraction)
        self.relaxed = bool(self.relaxed)
        if self.level is not None:
            self.level = str(self.level).strip() or None


@dataclass
class PotentialConfig:
    """Mattheiss muffin-tin potential and radial-overlap settings."""

    xc: str = "hl"
    alpha_xalpha: float = 2.0 / 3.0
    mt_mode: str = "norman"
    radius_overlapping: float = 0.0
    element_overlaps: dict[str, float] = field(default_factory=dict)
    r_mt_overrides: dict[str, float] = field(default_factory=dict)
    hydrogen_radius_angstrom: float = 0.9
    use_prototypes: bool = True
    proto_tol_bohr: float = 1e-4

    def __post_init__(self) -> None:
        parse_mt_mode(self.mt_mode)
        if self.proto_tol_bohr <= 0.0:
            raise ValueError("proto_tol_bohr must be positive.")


@dataclass
class OpticalConfig:
    """Optical potential self-energy, empirical IMFP damping, and inner-potential shift."""

    gamma_ev: float = 0.0
    imfp: str | float | list[float] | None = None
    imfp_params: dict[str, Any] | None = None
    v0_shift_ev: float = 0.0
    mpse: dict[str, Any] | None = None


@dataclass
class ContinuumConfig:
    """Continuum solver relativity, angular-momentum truncation, and spectroscopy scaling."""

    relativistic: str = "sr"
    lmax_mode: str = "true_ke"
    imposed_lmax: int = 15
    max_tl: int = 40
    tl_threshold: float = 1e-4
    real_phases_only: bool = False
    s02: float = 1.0

    def __post_init__(self) -> None:
        if not (0.0 < float(self.s02) <= 2.0):
            raise ValueError(f"ContinuumConfig.s02 must be in (0, 2.0], got {self.s02}")


@dataclass
class ExecutionConfig:
    """Compute backend, precision policy, centrifugal promotion cutoff, and interactive viewer default."""

    backend: str = "cpu"
    precision: str = "fp64"
    l_promote_cutoff: int = 14
    visualize: bool = False


@dataclass
class CacheConfig:
    """Three-level SCF / Muffin-Tin RAM + optional `.npz` disk cache policy.

    Notes on resource consumption
    -----------------------------
    - L1 (`scf_cache=True`): caches isolated-atom `AtomResult` (~120 KB per unique species/hole).
    - L2 (`mt_cache_mb`): in-memory LRU cache of `MuffinTinResult` (~0.5–4 MB per distinct cluster).
      Set ``mt_cache_mb=0`` to disable L2 RAM caching when sweeping thousands of unique structures.
    - L3 (`disk_dir`): optional compressed `.npz` disk cache of final `TMatrixResult` +
      `RadialIntegralsResult` capped at `disk_max_mb` MB (disabled when ``disk_dir=None``).
    """

    scf_cache: bool = True
    mt_cache_mb: int = 512
    disk_dir: str | None = None
    disk_max_mb: int = 2048

    def __post_init__(self) -> None:
        if self.mt_cache_mb < 0 or self.disk_max_mb < 0:
            raise ValueError("Cache size limits must be non-negative.")


@dataclass
class TarisConfig:
    """Complete, schema-versioned configuration for a reproducible Taris calculation."""

    spectroscopy: str = "PED"
    core_hole: CoreHole = field(default_factory=CoreHole)
    potential: PotentialConfig = field(default_factory=PotentialConfig)
    optical: OpticalConfig = field(default_factory=OpticalConfig)
    continuum: ContinuumConfig = field(default_factory=ContinuumConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    schema_version: str = "taris.config/v0.2.0"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable nested dictionary of all parameters."""
        return asdict(self)

    def to_json(self, path: str | pathlib.Path | None = None, *, indent: int = 2) -> str:
        """Serialize configuration to a deterministic JSON string (optionally writing to `path`)."""
        text = json.dumps(self.to_dict(), indent=indent, sort_keys=True, default=str)
        if path is not None:
            pathlib.Path(path).write_text(text + "\n", encoding="utf-8")
        return text

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TarisConfig":
        """Reconstruct a `TarisConfig` from a dictionary (e.g., JSON/HDF5 provenance)."""
        return cls(
            spectroscopy=str(data.get("spectroscopy", "PED")),
            core_hole=CoreHole(**data["core_hole"]) if data.get("core_hole") is not None else CoreHole(),
            potential=PotentialConfig(**data["potential"])
            if data.get("potential") is not None
            else PotentialConfig(),
            optical=OpticalConfig(**data["optical"]) if data.get("optical") is not None else OpticalConfig(),
            continuum=ContinuumConfig(**data["continuum"])
            if data.get("continuum") is not None
            else ContinuumConfig(),
            execution=ExecutionConfig(**data["execution"])
            if data.get("execution") is not None
            else ExecutionConfig(),
            cache=CacheConfig(**data["cache"]) if data.get("cache") is not None else CacheConfig(),
            schema_version=str(data.get("schema_version", "taris.config/v0.2.0")),
        )

    @classmethod
    def from_json(cls, source: str | pathlib.Path) -> "TarisConfig":
        """Load a `TarisConfig` from a JSON string or `.json` file path."""
        if isinstance(source, pathlib.Path):
            text = source.read_text(encoding="utf-8")
        else:
            s = str(source)
            if s.lstrip().startswith("{"):
                text = s
            else:
                p = pathlib.Path(s)
                if p.is_file():
                    text = p.read_text(encoding="utf-8")
                elif s.lower().endswith(".json") or "/" in s or "\\" in s:
                    raise FileNotFoundError(f"TarisConfig JSON file not found: {s}")
                else:
                    text = s
        return cls.from_dict(json.loads(text))

    @classmethod
    def for_ped(
        cls,
        level: str = "2p",
        *,
        fraction: float = 1.0,
        relaxed: bool = True,
        xc: str = "hl",
        relativistic: str = "sr",
        imfp: str | float | None = None,
        backend: str = "cpu",
        precision: str = "fp64",
    ) -> "TarisConfig":
        """Standard Photoelectron Diffraction (PED/XPD/ARPEFS) preset."""
        return cls(
            spectroscopy="PED",
            core_hole=CoreHole(level=level, fraction=fraction, relaxed=relaxed),
            potential=PotentialConfig(xc=xc),
            optical=OpticalConfig(imfp=imfp),
            continuum=ContinuumConfig(relativistic=relativistic),
            execution=ExecutionConfig(backend=backend, precision=precision),
        )

    @classmethod
    def for_xas(
        cls,
        level: str = "1s",
        *,
        fraction: float = 1.0,
        relaxed: bool = True,
        xc: str = "hl",
        relativistic: str = "sr",
        s02: float = 1.0,
        backend: str = "cpu",
        precision: str = "fp64",
    ) -> "TarisConfig":
        """X-ray Absorption Spectroscopy (XANES / EXAFS) preset."""
        return cls(
            spectroscopy="XAS",
            core_hole=CoreHole(level=level, fraction=fraction, relaxed=relaxed),
            potential=PotentialConfig(xc=xc),
            continuum=ContinuumConfig(relativistic=relativistic, s02=s02),
            execution=ExecutionConfig(backend=backend, precision=precision),
        )

    @classmethod
    def for_leed(
        cls,
        *,
        xc: str = "hl",
        relativistic: str = "sr",
        imfp: str | float | None = "tpp2m",
        backend: str = "cpu",
        precision: str = "fp64",
    ) -> "TarisConfig":
        """Low-Energy Electron Diffraction (LEED, no core hole) preset."""
        return cls(
            spectroscopy="LEED",
            core_hole=CoreHole(level=None, fraction=0.0, relaxed=False),
            potential=PotentialConfig(xc=xc),
            optical=OpticalConfig(imfp=imfp),
            continuum=ContinuumConfig(relativistic=relativistic),
            execution=ExecutionConfig(backend=backend, precision=precision),
        )

    @classmethod
    def for_aed(
        cls,
        *,
        xc: str = "hl",
        relativistic: str = "sr",
        imfp: str | float | None = None,
        backend: str = "cpu",
        precision: str = "fp64",
    ) -> "TarisConfig":
        """Auger Electron Diffraction (AED, unpolarized outgoing angular state) preset."""
        return cls(
            spectroscopy="AED",
            core_hole=CoreHole(level=None, fraction=0.0, relaxed=False),
            potential=PotentialConfig(xc=xc),
            optical=OpticalConfig(imfp=imfp),
            continuum=ContinuumConfig(relativistic=relativistic),
            execution=ExecutionConfig(backend=backend, precision=precision),
        )
