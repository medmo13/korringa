"""Korringa: Next-Generation KKR Multiple-Scattering Photoelectron Diffraction Engine.

Implements full multiple-scattering photoelectron diffraction (PED / XPD / PhD / EELFS)
combining:
  - KKR multiple scattering, core-hole Z+1 / Slater transition-state screening, Brouder
    thermal T-matrix, dynamic Hedin-Lundqvist V0(E), and TPP-2M IMFP:
      J. Korringa, Physica 13, 392 (1947); W. Kohn and N. Rostoker, Phys. Rev. 94, 1111 (1954).
      J. C. Slater, Adv. Quantum Chem. 6, 1 (1972); C. Brouder, J. Phys. C 21, 5075 (1988).
      L. Hedin and B. I. Lundqvist, J. Phys. C 4, 2064 (1971);
      S. Tanuma, C. J. Powell, and D. R. Penn, Surf. Interface Anal. 21, 165 (1994).
  - Exact Rotate-Translate-Rotate (RTR), Crystal Bond-Shell Batched BLAS3 (Shell-GEMM),
    Damped-Helmholtz Fast Multipole Method (FMM), and Rehr-Albers Edge-DP + Wynn-epsilon:
      J. J. Rehr and R. C. Albers, Phys. Rev. B 41, 8139 (1990).
      L. Greengard and J. Huang, J. Comput. Phys. 180, 642 (2002);
      H. Cheng et al., J. Comput. Phys. 216, 300 (2006); P. Wynn, Math. Tables Aids Comput. 10, 91 (1956).
  - Helmholtz/Lorentz Reciprocity solver (one RHS per detector direction) and Forward
    multiple-scattering solver (FGMRES+CGS2 with P3/P2 preconditioners, Dense LU+IR,
    Optical-Theorem Convergent Born Series):
      J. B. Pendry, Surf. Sci. 57, 679 (1976); J. B. Pendry, J. Phys. C 13, 937 (1980).
      J. J. Barton and D. A. Shirley, Phys. Rev. B 32, 1892 (1985).
      Y. Saad, SIAM J. Sci. Comput. 14, 461 (1993).
  - Coherent multi-center LCAO/Wannier molecular orbital interference (Cohen-Fano) and
    1D SmoothDFT / Jennings-Jones-Jepsen surface barrier transmission:
      J. Cohen and U. Fano, Phys. Rev. 150, 30 (1966).
      P. J. Jennings, R. O. Jones, and M. Weinert, Phys. Rev. B 37, 6113 (1988).

Runtime dependencies: strictly Python >=3.11 stdlib + NumPy (+ optional matplotlib for plots).
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
import importlib.metadata
import io as _stdlib_io
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import warnings
import numpy as np

from .crystal import (
    Cluster,
    DIRTY_ALL,
    DIRTY_NONE,
    DIRTY_POSITIONS,
    DIRTY_PROPAGATOR,
    DIRTY_TMATRIX,
    Emitter,
    EmitterGroup,
    Species,
    Structure,
    ag_111,
    average_domains,
    build_surface_cluster,
    cu_001,
    cu_111,
    element_info,
    expand_domain_angles,
    mgo_001,
    parse_core_level,
    si_001,
    w_110,
)
from .ase_calc import KorringaASECalculator
from .cache import BasisMeta, KorringaCache, SingleSiteT
from .dft_io import (
    DftGrid,
    build_synthetic_dft_slab,
    read_cube,
    read_vasp_locpot,
    write_cube_file,
)
from .orbitals import MolecularOrbital, OrbitalTerm
from .slab import (
    SlabCarver,
    SlabConvergenceResult,
    SlabConvergenceStep,
    SlabDimensions,
    apply_domain_average_python,
    carve_slab,
    check_slab_convergence,
    run_molecule_mfpad,
    run_multilayer_slab,
    discover_depth_emitters,
    domain_matrices,
    recommend_cluster_dimensions,
    symmetry_rotations_c2v,
    symmetry_rotations_c3v,
    symmetry_rotations_c4v,
    symmetry_rotations_from_rotations_mirrors,
    symmetry_rotations_si001_2x1,
    tpp2m_imfp_A,
)
from .config import (
    FmmConfig,
    KorringaConfig,
    PostConfig,
    PotentialConfig,
    PropagatorConfig,
    SolverConfig,
)
from . import fit
from .fit import (
    FitConfig,
    FitParameter,
    FitParameterTree,
    FitResult,
    fit_structure,
    pendry_n_idp,
    run_hybrid_fit,
    wavelength_step_cap_A,
)
from . import io_legacy
from . import metrics
from .metrics import pendry_rp_with_grad, poisson_nll_with_grad

_C_IMPORT_ERROR: Optional[BaseException] = None
try:
    from . import _korringa as _C  # type: ignore[attr-defined]
except ImportError as exc:
    _C = None  # Pure-Python utilities remain importable before building _korringa.so
    _C_IMPORT_ERROR = exc


def _resolve_version() -> str:
    if _C is not None and hasattr(_C, "version"):
        return str(_C.version())
    try:
        return importlib.metadata.version("korringa")
    except importlib.metadata.PackageNotFoundError:
        return "0.5.0"


__version__ = _resolve_version()


def version() -> str:
    """Return the korringa version string (queried from compiled extension when loaded)."""
    if _C is not None and hasattr(_C, "version"):
        return str(_C.version())
    return __version__


def is_compiled() -> bool:
    """Return True if the compiled C++/CUDA `_korringa` extension is loaded."""
    return _C is not None


def _require_extension() -> Any:
    if _C is None:
        detail = f" ({_C_IMPORT_ERROR})" if _C_IMPORT_ERROR is not None else ""
        raise RuntimeError(
            "korringa._korringa C++/CUDA extension is not built yet"
            f"{detail}. Run `make` inside korringa/ to compile it."
        )
    return _C


# Configuration Dataclasses are defined in `.config` (zero circular imports)
# and re-exported here for backward compatibility.


@dataclass
class ErrorCertificate:
    """Quantitative error & DOF compression certificate from solver/FMM/adaptive-lmax."""

    krylov_rel_residual: float = 0.0
    lmax_truncation_bound: float = 0.0
    fmm_multipole_bound: float = 0.0
    total_estimated_bound: float = 0.0
    dof_compression_ratio: float = 1.0
    lmax_min_used: int = 0
    lmax_max_used: int = 0
    dwr_functional_bound: float = 0.0

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ErrorCertificate":
        return cls(
            krylov_rel_residual=float(d.get("krylov_rel_residual", 0.0)),
            lmax_truncation_bound=float(d.get("lmax_truncation_bound", 0.0)),
            fmm_multipole_bound=float(d.get("fmm_multipole_bound", 0.0)),
            total_estimated_bound=float(d.get("total_estimated_bound", 0.0)),
            dof_compression_ratio=float(d.get("dof_compression_ratio", 1.0)),
            lmax_min_used=int(d.get("lmax_min_used", 0)),
            lmax_max_used=int(d.get("lmax_max_used", 0)),
            dwr_functional_bound=float(d.get("dwr_functional_bound", 0.0)),
        )


def _timing_get(entry: Any, key: str, default: Any) -> Any:
    if isinstance(entry, dict):
        return entry.get(key, default)
    return getattr(entry, key, default)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        if np.iscomplexobj(obj):
            return {"real": obj.real.tolist(), "imag": obj.imag.tolist()}
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, complex):
        return {"real": float(obj.real), "imag": float(obj.imag)}
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "__dataclass_fields__"):
        return _json_safe(asdict(obj))
    return obj


# ---------------------------------------------------------------------------
# SimulationResult
# ---------------------------------------------------------------------------


class SimulationResult:
    """Container for PED scan observables, error certificates, hardware telemetry, and exporters."""

    def __init__(
        self,
        scan_type: str,
        energies_eV: np.ndarray,
        theta_deg: np.ndarray,
        phi_deg: np.ndarray,
        intensity: np.ndarray,
        intensity_direct: np.ndarray,
        chi: Optional[np.ndarray] = None,
        per_emitter_intensity: Optional[np.ndarray] = None,
        detector_amps: Optional[np.ndarray] = None,
        certificates: Optional[Sequence[Union[ErrorCertificate, Dict[str, Any]]]] = None,
        timings: Optional[Sequence[Dict[str, Any]]] = None,
        grid_shape: Optional[Tuple[int, ...]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.scan_type = str(scan_type)
        self.energies_eV = np.asarray(energies_eV, dtype=np.float64).ravel()
        self.theta_deg = np.asarray(theta_deg, dtype=np.float64)
        self.phi_deg = np.asarray(phi_deg, dtype=np.float64)
        self.intensity = np.asarray(intensity, dtype=np.float64)
        self.intensity_direct = np.asarray(intensity_direct, dtype=np.float64)
        if chi is None:
            valid = np.isfinite(self.intensity_direct) & (np.abs(self.intensity_direct) > 1e-30)
            self.chi = np.zeros_like(self.intensity, dtype=np.float64)
            np.divide(
                self.intensity - self.intensity_direct, self.intensity_direct, out=self.chi, where=valid
            )
        else:
            self.chi = np.asarray(chi, dtype=np.float64)
        self.per_emitter_intensity = (
            None if per_emitter_intensity is None else np.asarray(per_emitter_intensity, dtype=np.float64)
        )
        self.detector_amps = None if detector_amps is None else np.asarray(detector_amps, dtype=np.complex128)
        self.certificates: List[ErrorCertificate] = [
            c if isinstance(c, ErrorCertificate) else ErrorCertificate.from_dict(c)
            for c in (certificates or [])
        ]
        self.timings: List[Dict[str, Any]] = list(timings or [])
        self.grid_shape = grid_shape or self.intensity.shape
        self.metadata = dict(metadata or {})

    @property
    def certificate(self) -> ErrorCertificate:
        """Aggregate / worst-case quantitative error certificate across energy points."""
        if not self.certificates:
            return ErrorCertificate()
        if len(self.certificates) == 1:
            return self.certificates[0]
        return ErrorCertificate(
            krylov_rel_residual=max(c.krylov_rel_residual for c in self.certificates),
            lmax_truncation_bound=max(c.lmax_truncation_bound for c in self.certificates),
            fmm_multipole_bound=max(c.fmm_multipole_bound for c in self.certificates),
            total_estimated_bound=max(c.total_estimated_bound for c in self.certificates),
            dof_compression_ratio=min(c.dof_compression_ratio for c in self.certificates),
            lmax_min_used=min(c.lmax_min_used for c in self.certificates),
            lmax_max_used=max(c.lmax_max_used for c in self.certificates),
            dwr_functional_bound=max(c.dwr_functional_bound for c in self.certificates),
        )

    @property
    def dwr_functional_bound(self) -> Optional[float]:
        """Dual-Weighted Residual (DWR) functional error bound |z^* r| when certificates exist."""
        if not self.certificates:
            return None
        return float(self.certificate.dwr_functional_bound)

    @property
    def host_rss_mib(self) -> float:
        return max((float(_timing_get(t, "host_rss_mib", 0.0)) for t in self.timings), default=0.0)

    @property
    def gpu_vram_mib(self) -> float:
        return max((float(_timing_get(t, "gpu_vram_mib", 0.0)) for t in self.timings), default=0.0)

    @property
    def iterations_per_energy(self) -> List[int]:
        return [int(_timing_get(t, "iterations", 0)) for t in self.timings]

    @property
    def iterations(self) -> int:
        return int(sum(int(_timing_get(t, "iterations", 0)) for t in self.timings))

    @property
    def method_used(self) -> str:
        return str(_timing_get(self.timings[0], "method_used", "unknown")) if self.timings else "unknown"

    @property
    def requested_method(self) -> str:
        return str(_timing_get(self.timings[0], "requested_method", "unknown")) if self.timings else "unknown"

    @property
    def device_used(self) -> str:
        return str(_timing_get(self.timings[0], "device_used", "unknown")) if self.timings else "unknown"

    @property
    def precision_used(self) -> str:
        return str(_timing_get(self.timings[0], "precision_used", "unknown")) if self.timings else "unknown"

    @property
    def fallback_reason(self) -> str:
        return str(_timing_get(self.timings[0], "fallback_reason", "")) if self.timings else ""

    @property
    def formulation_used(self) -> str:
        return str(_timing_get(self.timings[0], "formulation_used", "unknown")) if self.timings else "unknown"

    @property
    def propagator_used(self) -> str:
        return str(_timing_get(self.timings[0], "propagator_used", "unknown")) if self.timings else "unknown"

    @property
    def simd_isa_used(self) -> str:
        return str(_timing_get(self.timings[0], "simd_isa_used", "unknown")) if self.timings else "unknown"

    @property
    def propagator_build_ms(self) -> float:
        return float(_timing_get(self.timings[0], "propagator_build_ms", 0.0)) if self.timings else 0.0

    @property
    def fmm_build_ms(self) -> float:
        return float(_timing_get(self.timings[0], "fmm_build_ms", 0.0)) if self.timings else 0.0

    @property
    def preconditioner_ms(self) -> float:
        return float(_timing_get(self.timings[0], "preconditioner_ms", 0.0)) if self.timings else 0.0

    @property
    def post_ms(self) -> float:
        return float(_timing_get(self.timings[0], "post_ms", 0.0)) if self.timings else 0.0

    @property
    def final_rel_residual(self) -> float:
        return float(_timing_get(self.timings[0], "final_rel_residual", 0.0)) if self.timings else 0.0

    @property
    def estimated_spectral_radius(self) -> float:
        return float(_timing_get(self.timings[0], "estimated_spectral_radius", 0.0)) if self.timings else 0.0

    @property
    def total_ms(self) -> float:
        return float(sum(float(_timing_get(t, "total_ms", 0.0)) for t in self.timings))

    @property
    def solve_ms(self) -> float:
        return float(sum(float(_timing_get(t, "solve_ms", 0.0)) for t in self.timings))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scan_type": self.scan_type,
            "energies_eV": self.energies_eV,
            "theta_deg": self.theta_deg,
            "phi_deg": self.phi_deg,
            "intensity": self.intensity,
            "intensity_direct": self.intensity_direct,
            "chi": self.chi,
            "per_emitter_intensity": self.per_emitter_intensity,
            "certificates": [asdict(c) for c in self.certificates],
            "timings": self.timings,
            "host_rss_mib": self.host_rss_mib,
            "gpu_vram_mib": self.gpu_vram_mib,
            "iterations": self.iterations,
            "preconditioner_ms": self.preconditioner_ms,
            "propagator_build_ms": self.propagator_build_ms,
            "fmm_build_ms": self.fmm_build_ms,
            "post_ms": self.post_ms,
            "final_rel_residual": self.final_rel_residual,
            "estimated_spectral_radius": self.estimated_spectral_radius,
            "requested_method": self.requested_method,
            "method_used": self.method_used,
            "device_used": self.device_used,
            "precision_used": self.precision_used,
            "fallback_reason": self.fallback_reason,
            "formulation_used": self.formulation_used,
            "propagator_used": self.propagator_used,
            "simd_isa_used": self.simd_isa_used,
            "dwr_functional_bound": self.dwr_functional_bound,
            "metadata": self.metadata,
        }

    def to_json(self, path: Optional[Union[str, Path]] = None, indent: int = 2) -> str:
        text = json.dumps(_json_safe(self.to_dict()), indent=indent) + "\n"
        if path is not None:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        return text

    def to_csv(self, path: Optional[Union[str, Path]] = None) -> str:
        buf = _stdlib_io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["energy_eV", "theta_deg", "phi_deg", "intensity", "intensity_direct", "chi"])

        th = self.theta_deg.ravel()
        ph = self.phi_deg.ravel()
        inten = self.intensity
        i0 = self.intensity_direct
        ch = self.chi

        if self.energies_eV.size == 1 or inten.ndim == 1:
            e0 = float(self.energies_eV[0]) if self.energies_eV.size == 1 else None
            in_f, i0_f, ch_f = inten.ravel(), i0.ravel(), ch.ravel()
            for idx in range(in_f.size):
                e_val = e0 if e0 is not None else float(self.energies_eV[idx])
                t_val = float(th[idx] if th.size > 1 else th[0])
                p_val = float(ph[idx] if ph.size > 1 else ph[0])
                writer.writerow(
                    [
                        f"{e_val:.6f}",
                        f"{t_val:.6f}",
                        f"{p_val:.6f}",
                        f"{in_f[idx]:.10e}",
                        f"{i0_f[idx]:.10e}",
                        f"{ch_f[idx]:.10e}",
                    ]
                )
        else:
            in_2 = inten.reshape(self.energies_eV.size, -1)
            i0_2 = i0.reshape(self.energies_eV.size, -1)
            ch_2 = ch.reshape(self.energies_eV.size, -1)
            for ie, ev in enumerate(self.energies_eV):
                for ia in range(in_2.shape[1]):
                    t_val = float(th[ia] if th.size > 1 else th[0])
                    p_val = float(ph[ia] if ph.size > 1 else ph[0])
                    writer.writerow(
                        [
                            f"{float(ev):.6f}",
                            f"{t_val:.6f}",
                            f"{p_val:.6f}",
                            f"{in_2[ie, ia]:.10e}",
                            f"{i0_2[ie, ia]:.10e}",
                            f"{ch_2[ie, ia]:.10e}",
                        ]
                    )

        text = buf.getvalue()
        if path is not None:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        return text

    def to_npz(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        arrays: Dict[str, Any] = {
            "schema_version": np.array("korringa.result/v1"),
            "energies_eV": self.energies_eV,
            "theta_deg": self.theta_deg,
            "phi_deg": self.phi_deg,
            "intensity": self.intensity,
            "intensity_direct": self.intensity_direct,
            "chi": self.chi,
            "metadata_json": np.array(
                json.dumps(
                    _json_safe(
                        {
                            "schema_version": "korringa.result/v1",
                            "scan_type": self.scan_type,
                            "certificates": [asdict(c) for c in self.certificates],
                            "timings": self.timings,
                            "method_used": self.method_used,
                            "formulation_used": self.formulation_used,
                            "propagator_used": self.propagator_used,
                            "simd_isa_used": self.simd_isa_used,
                            "metadata": self.metadata,
                        }
                    )
                )
            ),
        }
        if self.per_emitter_intensity is not None:
            arrays["per_emitter_intensity"] = self.per_emitter_intensity
        if self.detector_amps is not None:
            arrays["detector_amps"] = self.detector_amps
        np.savez_compressed(p, **arrays)
        return p

    def save(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        suf = p.suffix.lower()
        if suf == ".json":
            self.to_json(p)
        elif suf == ".csv":
            self.to_csv(p)
        elif suf == ".npz":
            self.to_npz(p)
        else:
            raise ValueError(f"Unsupported export extension {suf!r}; use .json, .csv, or .npz")
        return p

    def to_hdf5(self, path: Union[str, Path], **kwargs: Any) -> Path:
        """Save simulation result to NeXus-style HDF5 via lazy ``korringa.io.hdf5`` import."""
        from .io.hdf5 import save_result_hdf5

        return save_result_hdf5(self, path, **kwargs)

    def plot(self, quantity: str = "intensity", ax: Any = None, title: Optional[str] = None) -> Any:
        """Optional lazy matplotlib visualization for 1D scans or 2D stereograms."""
        import matplotlib.pyplot as plt  # Lazy import so headless runtime never requires matplotlib

        q = quantity.lower().strip()
        vals = {"intensity": self.intensity, "chi": self.chi, "direct": self.intensity_direct}.get(q)
        if vals is None:
            raise ValueError(f"Unknown quantity {quantity!r}; expected 'intensity', 'chi', or 'direct'")
        if self.scan_type == "stereographic" and vals.ndim >= 2:
            th = self.theta_deg if self.theta_deg.ndim == 2 else self.theta_deg.reshape(vals.shape[-2:])
            ph = self.phi_deg if self.phi_deg.ndim == 2 else self.phi_deg.reshape(vals.shape[-2:])
            v2 = vals if vals.ndim == 2 else vals[0]
            fig = None
            if ax is None:
                fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
            r = np.tan(0.5 * np.radians(th))
            im = ax.pcolormesh(np.radians(ph), r, v2, shading="auto")
            if fig is not None:
                fig.colorbar(im, ax=ax, label=q)
            ax.set_title(title or f"korringa stereographic {q}")
            return ax
        if ax is None:
            _, ax = plt.subplots()
        x = self.energies_eV if self.scan_type == "energy" else self.theta_deg.ravel()
        y = vals.ravel()
        ax.plot(x, y, lw=1.8)
        ax.set_xlabel("Kinetic Energy (eV)" if self.scan_type == "energy" else "Polar angle theta (deg)")
        ax.set_ylabel(q)
        ax.set_title(title or f"korringa {self.scan_type} scan")
        ax.grid(True, alpha=0.3)
        return ax


# ---------------------------------------------------------------------------
# Internal Domain-Rotation Helpers
# ---------------------------------------------------------------------------


def _resolve_domain_matrices(
    domain_rotations: Optional[Union[str, Sequence[Sequence[Sequence[float]]], np.ndarray]],
    rotations_deg: Union[Sequence[float], np.ndarray],
    mirrors_deg: Union[Sequence[float], np.ndarray],
) -> Optional[np.ndarray]:
    if domain_rotations is not None:
        if isinstance(domain_rotations, str):
            return domain_matrices(domain_rotations)
        mats = np.asarray(domain_rotations, dtype=np.float64).reshape(-1, 3, 3)
        for d in range(mats.shape[0]):
            if np.max(np.abs(mats[d].T @ mats[d] - np.eye(3))) > 1e-6:
                raise ValueError(f"domain_rotations[{d}] is not an orthogonal 3x3 matrix")
        return mats
    if (
        len(rotations_deg) > 1
        or len(mirrors_deg) > 0
        or (len(rotations_deg) == 1 and abs(rotations_deg[0]) > 1e-9)
    ):
        return symmetry_rotations_from_rotations_mirrors(rotations_deg, mirrors_deg)
    return None


def _can_post_interpolate_domains(th_flat: np.ndarray, ph_flat: np.ndarray) -> bool:
    """Return True iff every non-normal polar ring has >= 3 distinct azimuth samples for interpolation."""
    ph_mod = ph_flat % 360.0
    for tk in np.unique(np.round(th_flat, 5)):
        if abs(float(tk)) <= 1e-4:
            continue
        ring_ph = np.sort(ph_mod[np.round(th_flat, 5) == tk])
        if ring_ph.size < 3:
            return False
        uniq = np.sum(np.diff(ring_ph) > 1e-6) + 1
        if uniq < 3:
            return False
    return True


def _expand_vectors_with_domains(
    th_flat: np.ndarray,
    ph_flat: np.ndarray,
    mats: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply each 3x3 O(3) domain matrix D to unit detector vectors k_hat(theta, phi)."""
    st = np.sin(np.radians(th_flat))
    ct = np.cos(np.radians(th_flat))
    pr = np.radians(ph_flat)
    k_vec = np.column_stack([st * np.cos(pr), st * np.sin(pr), ct])  # (M_det, 3)

    th_list: List[np.ndarray] = []
    ph_list: List[np.ndarray] = []
    for d in range(mats.shape[0]):
        kr = k_vec @ mats[d].T
        th_d = np.degrees(np.arccos(np.clip(kr[:, 2], -1.0, 1.0)))
        ph_d = np.degrees(np.arctan2(kr[:, 1], kr[:, 0])) % 360.0
        th_list.append(th_d)
        ph_list.append(ph_d)
    return np.concatenate(th_list), np.concatenate(ph_list)


# ---------------------------------------------------------------------------
# High-Level OOP & Functional API
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Lazy C17/C23 C-ABI Loader & Taris Zero-Copy GPU Device Scan Helper
# ---------------------------------------------------------------------------

_C_ABI_CACHE: Optional[Tuple[Any, Dict[str, Any]]] = None


def _load_korringa_c_abi() -> Optional[Any]:
    """Lazily load ``libkorringa.so`` via ``ctypes`` when available."""
    global _C_ABI_CACHE
    if _C_ABI_CACHE is not None:
        return _C_ABI_CACHE[0]

    import ctypes
    import ctypes.util

    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parents[1] if len(pkg_dir.parents) >= 2 else pkg_dir
    candidates: List[Path] = [
        pkg_dir / "libkorringa.so",
        repo_root / "build" / "cuda-release" / "libkorringa.so",
        repo_root / "build" / "cpu-release" / "libkorringa.so",
        repo_root / "build" / "libkorringa.so",
    ]
    lib_path: Optional[Path] = None
    for cand in candidates:
        if cand.is_file():
            lib_path = cand
            break
    if lib_path is None:
        found = ctypes.util.find_library("korringa")
        if found:
            lib_path = Path(found)
    if lib_path is None:
        return None

    class _KorringaSolverOptions(ctypes.Structure):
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

    class _KorringaClusterDesc(ctypes.Structure):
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

    class _KorringaDeviceTmatrixView(ctypes.Structure):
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

    class _KorringaScanResult(ctypes.Structure):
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

    try:
        lib = ctypes.CDLL(str(lib_path))
    except OSError:
        return None

    lib.korringa_active_device_id.argtypes = []
    lib.korringa_active_device_id.restype = ctypes.c_int32
    lib.korringa_last_error.argtypes = []
    lib.korringa_last_error.restype = ctypes.c_char_p
    lib.korringa_context_create.argtypes = [
        ctypes.POINTER(_KorringaClusterDesc),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.korringa_context_create.restype = ctypes.c_int
    lib.korringa_context_destroy.argtypes = [ctypes.c_void_p]
    lib.korringa_context_destroy.restype = None
    lib.korringa_context_run_device_scan.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_KorringaDeviceTmatrixView),
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(_KorringaSolverOptions),
        ctypes.POINTER(_KorringaScanResult),
    ]
    lib.korringa_context_run_device_scan.restype = ctypes.c_int
    lib.korringa_scan_result_free.argtypes = [ctypes.POINTER(_KorringaScanResult)]
    lib.korringa_scan_result_free.restype = None

    structs = {
        "SolverOptions": _KorringaSolverOptions,
        "ClusterDesc": _KorringaClusterDesc,
        "DeviceTmatrixView": _KorringaDeviceTmatrixView,
        "ScanResult": _KorringaScanResult,
    }
    _C_ABI_CACHE = (lib, structs)
    return lib


def _try_run_taris_device_scan(
    *,
    c_abi: Optional[Any],
    cuda_avail: bool,
    active_dev: int,
    cluster: Cluster,
    initial_state: Optional[Union[Emitter, MolecularOrbital]],
    ext_phases: Dict[str, Any],
    dev_view: Dict[str, Any],
    e_arr: np.ndarray,
    th_arr: np.ndarray,
    ph_arr: np.ndarray,
    th_flat: np.ndarray,
    ph_flat: np.ndarray,
    solv: SolverConfig,
    prop: PropagatorConfig,
    post: PostConfig,
    dom_mats: Optional[np.ndarray],
    dft_grid: Optional[DftGrid],
    scan_type: str,
    grid_shape: Optional[Tuple[int, ...]],
) -> Optional[SimulationResult]:
    """Execute zero-copy GPU device scan via ``libkorringa.so`` when options match C ABI."""
    if c_abi is None or _C_ABI_CACHE is None or not cuda_avail or active_dev < 0:
        return None
    if dom_mats is not None or dft_grid is not None:
        return None
    if isinstance(initial_state, MolecularOrbital):
        return None
    if isinstance(initial_state, Emitter) and initial_state.emitter_indices is not None:
        return None
    if cluster.atom_l_max is not None:
        return None
    if abs(float(cluster.z_surf) - float(np.max(cluster.positions[:, 2]))) > 1e-9:
        return None
    if solv.thermal_tmatrix and float(cluster.temperature_K) != 0.0:
        return None

    prop_mode_tok = str(prop.mode).strip().lower().replace("_", "").replace("-", "")
    if prop_mode_tok != "auto":
        return None
    form_tok = str(solv.formulation).strip().lower().replace("_", "").replace("-", "")
    if form_tok not in ("auto", "forward", "fwd"):
        return None
    pol_tok = str(post.pol_mode).strip().lower().replace("_", "").replace("-", "")
    if pol_tok not in ("fixedlinear", "fixed", "linear"):
        return None
    if (
        abs(float(post.pol_theta_deg)) > 1e-12
        or abs(float(post.pol_phi_deg)) > 1e-12
        or bool(post.use_pol_vec)
    ):
        return None
    bar_tok = str(post.barrier_model).strip().lower().replace("_", "").replace("-", "")
    if bar_tok not in ("sharpsnell", "sharp", "snell"):
        return None
    if (
        bool(post.apply_snell_jacobian)
        or abs(float(post.cone_sigma_deg)) > 1e-12
        or bool(post.farfield_dw)
        or bool(post.farfield_dw_correlated)
        or bool(post.store_detector_amps)
        or bool(post.store_per_emitter)
    ):
        return None
    if (
        int(dev_view.get("n_energies", 0)) <= 0
        or int(dev_view.get("n_proto", 0)) <= 0
        or int(dev_view.get("n_lmax_stride", 0)) <= 0
    ):
        return None

    method_tok = str(solv.method).strip().lower().replace("-", "_")
    method_map = {
        "auto": 0,
        "single_scattering": 1,
        "ss": 1,
        "dense_lu": 2,
        "lu": 2,
        "dense_lu_fp16": 3,
        "lu_fp16": 3,
        "fp16": 3,
        "fgmres_p3_ord2": 4,
        "p3_ord2": 4,
        "fgmres_p3": 4,
        "p3": 4,
        "fgmres": 4,
        "gmres": 4,
        "fgmres_p2_core": 5,
        "p2_core": 5,
        "fgmres_p2": 5,
        "p2": 5,
        "cbs": 6,
        "born": 6,
        "edgedp": 7,
        "sym_ldl": 8,
        "ldl": 8,
        "cocg": 9,
        "bicgstab_tree": 10,
        "bicgstab": 10,
        "fgmres_tree": 11,
        "gmres_tree": 11,
        "fgmres_pmultigrid": 12,
        "pmultigrid": 12,
        "pmg": 12,
        "outward_sweep": 13,
        "sweep": 13,
        "fgmres_sweep": 14,
        "gmres_sweep": 14,
        "renorm_series_omega": 15,
        "omega_series": 15,
        "renorm_omega": 15,
        "edgedp_dag": 16,
        "dag": 16,
    }
    if method_tok not in method_map:
        return None
    prec_tok = str(solv.precision).strip().lower().replace("_", "").replace("-", "")
    prec_map = {
        "fp64": 0,
        "f64": 0,
        "double": 0,
        "64": 0,
        "fp32": 1,
        "f32": 1,
        "float": 1,
        "32": 1,
        "mixedfp32fp64": 2,
        "mixed": 2,
        "fp32fp64": 2,
        "fp16fp64": 3,
        "fp16": 3,
    }
    if prec_tok not in prec_map:
        return None

    ext_e = np.asarray(ext_phases.get("energies_ext_eV", []), dtype=np.float64).ravel()
    if ext_e.size == 0:
        return None
    energy_indices: List[int] = []
    for ev in e_arr:
        diffs = np.abs(ext_e - float(ev))
        idx = int(np.argmin(diffs))
        if float(diffs[idx]) > 1e-8:
            return None
        energy_indices.append(idx)

    import ctypes

    structs = _C_ABI_CACHE[1]
    SolverOptions = structs["SolverOptions"]
    ClusterDesc = structs["ClusterDesc"]
    DeviceTmatrixView = structs["DeviceTmatrixView"]
    ScanResult = structs["ScanResult"]

    pos = np.ascontiguousarray(cluster.positions, dtype=np.float64)
    z_nums = np.ascontiguousarray(cluster.z_atomic, dtype=np.int32)
    th_c = np.ascontiguousarray(th_flat, dtype=np.float64)
    ph_c = np.ascontiguousarray(ph_flat, dtype=np.float64)

    em_obj = initial_state if isinstance(initial_state, Emitter) else cluster.emitter
    v0_pe = ext_phases.get("v0_per_energy_eV")
    imfp_pe = ext_phases.get("imfp_A")
    v0_0 = (
        float(np.asarray(v0_pe, dtype=np.float64).ravel()[energy_indices[0]])
        if v0_pe is not None
        else float(ext_phases.get("v0_eV", dev_view.get("v0_eV", cluster.V0_eV)))
    )

    desc = ClusterDesc()
    desc.struct_size = ctypes.sizeof(ClusterDesc)
    desc.n_atoms = pos.shape[0]
    desc.positions_angstrom = pos.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    desc.atomic_numbers = z_nums.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    desc.emitter_index = int(
        em_obj.atom_index if isinstance(initial_state, Emitter) else cluster.emitter_index
    )
    desc.l_max = int(cluster.l_max)
    desc.v0_eV = v0_0
    desc.temperature_K = float(cluster.temperature_K)
    desc.core_n0 = int(em_obj.n_core)
    desc.core_l0 = int(em_obj.l_core)

    ctx = ctypes.c_void_p(None)
    st_create = int(c_abi.korringa_context_create(ctypes.byref(desc), ctypes.byref(ctx)))
    if st_create != 0 or not ctx.value:
        err_raw = c_abi.korringa_last_error()
        raise RuntimeError(
            f"korringa_context_create failed ({st_create}): {err_raw.decode('utf-8', 'replace') if err_raw else ''}"
        )

    opts = SolverOptions()
    opts.struct_size = ctypes.sizeof(SolverOptions)
    opts.method_id = method_map[method_tok]
    opts.formulation_id = 0 if form_tok == "auto" else 1
    opts.precision_id = prec_map[prec_tok]
    opts.device_id = 2  # GPU
    opts.max_iters = int(solv.max_iters)
    opts.tol = float(solv.tol)
    opts.use_dwr_bound = 1 if solv.compute_dwr_bound else 0
    opts.enable_reflection_symmetry = 1 if solv.enable_reflection_symmetry else 0

    inten_rows: List[np.ndarray] = []
    timings_list: List[Dict[str, Any]] = []
    try:
        for ie_req, e_idx in enumerate(energy_indices):
            ev = float(e_arr[ie_req])
            v0_i = (
                float(np.asarray(v0_pe, dtype=np.float64).ravel()[e_idx])
                if v0_pe is not None
                else float(ext_phases.get("v0_eV", dev_view.get("v0_eV", cluster.V0_eV)))
            )
            imfp_i = (
                float(np.asarray(imfp_pe, dtype=np.float64).ravel()[e_idx])
                if imfp_pe is not None
                else float(dev_view.get("imfp_A", 10.0))
            )

            view = DeviceTmatrixView()
            view.struct_size = ctypes.sizeof(DeviceTmatrixView)
            view.device_id = int(dev_view["device_id"])
            view.n_energies = int(dev_view["n_energies"])
            view.n_proto = int(dev_view["n_proto"])
            view.n_lmax_stride = int(dev_view["n_lmax_stride"])
            view.d_k_eff = ctypes.c_void_p(int(dev_view["d_k_eff"]))
            view.d_t_plus = ctypes.c_void_p(int(dev_view["d_t_plus"]))
            view.d_t_minus = ctypes.c_void_p(int(dev_view["d_t_minus"]))
            view.d_lmax_used = ctypes.c_void_p(int(dev_view.get("d_lmax_used") or 0))
            view.d_atom_to_proto = ctypes.c_void_p(int(dev_view.get("d_atom_to_proto") or 0))
            view.imfp_A = imfp_i
            view.v0_eV = v0_i

            res = ScanResult()
            res.struct_size = ctypes.sizeof(ScanResult)
            st = int(
                c_abi.korringa_context_run_device_scan(
                    ctx,
                    ctypes.byref(view),
                    int(e_idx),
                    ev,
                    th_c.size,
                    th_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ph_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ctypes.byref(opts),
                    ctypes.byref(res),
                )
            )
            if st == 92:
                err_raw = c_abi.korringa_last_error()
                c_abi.korringa_scan_result_free(ctypes.byref(res))
                raise RuntimeError(
                    f"Taris GPU device_id mismatch (status=92): "
                    f"{err_raw.decode('utf-8', 'replace') if err_raw else ''}"
                )
            if st != 0:
                err_raw = c_abi.korringa_last_error()
                c_abi.korringa_scan_result_free(ctypes.byref(res))
                raise RuntimeError(
                    f"korringa_context_run_device_scan failed (status={st}): "
                    f"{err_raw.decode('utf-8', 'replace') if err_raw else ''}"
                )
            arr = np.ctypeslib.as_array(res.intensity, shape=(int(res.n_points),)).copy()
            method_entry = SOLVER_CATALOG.get(int(res.method_used_code), {})
            timings_list.append(
                {
                    "iterations": int(res.iterations),
                    "final_rel_residual": float(res.final_rel_residual),
                    "method_used": str(method_entry.get("enum", "Auto")),
                    "requested_method": str(solv.method),
                    "device_used": "GPU" if int(res.device_used_code) == 2 else "CPU",
                    "solve_ms": float(res.solve_ms),
                    "total_ms": float(res.solve_ms),
                    "formulation_used": "Forward",
                }
            )
            c_abi.korringa_scan_result_free(ctypes.byref(res))
            inten_rows.append(arr)
    finally:
        c_abi.korringa_context_destroy(ctx)

    inten_e = np.stack(inten_rows, axis=0)
    i0_e = np.zeros_like(inten_e)
    chi_e = np.zeros_like(inten_e)

    n_e = int(e_arr.size)
    m_det = int(th_flat.size)
    if grid_shape is not None:
        out_shape = tuple(int(s) for s in grid_shape)
    elif n_e == 1:
        out_shape = th_arr.shape
    elif m_det == 1:
        out_shape = (n_e,)
    else:
        out_shape = (n_e,) + th_arr.shape

    return SimulationResult(
        scan_type=scan_type,
        energies_eV=e_arr,
        theta_deg=th_arr,
        phi_deg=ph_arr,
        intensity=inten_e.reshape(out_shape),
        intensity_direct=i0_e.reshape(out_shape),
        chi=chi_e.reshape(out_shape),
        timings=timings_list,
        grid_shape=out_shape,
        metadata={
            "cluster_n_atoms": cluster.n_atoms,
            "domain_count": 1,
            "taris_device_scan_used": True,
        },
    )


class Simulation:
    """High-level automatable PED/XPD simulation driver for `korringa`."""

    def __init__(
        self,
        cluster: Cluster,
        initial_state: Optional[Union[Emitter, MolecularOrbital]] = None,
        potential_config: Optional[PotentialConfig] = None,
        propagator_config: Optional[PropagatorConfig] = None,
        fmm_config: Optional[FmmConfig] = None,
        solver_config: Optional[SolverConfig] = None,
        post_config: Optional[PostConfig] = None,
        dft_grid: Optional[DftGrid] = None,
        external_phases: Optional[Any] = None,
        domain_rotations: Optional[Union[str, np.ndarray]] = None,
        domain_weights: Optional[Sequence[float]] = None,
        rotations_deg: Sequence[float] = (0.0,),
        mirrors_deg: Sequence[float] = (),
    ) -> None:
        self.cluster = cluster
        self.initial_state = initial_state
        self.potential_config = (
            PotentialConfig(l_max=cluster.l_max) if potential_config is None else potential_config
        )
        self.propagator_config = PropagatorConfig() if propagator_config is None else propagator_config
        self.fmm_config = FmmConfig() if fmm_config is None else fmm_config
        self.solver_config = SolverConfig() if solver_config is None else solver_config
        self.post_config = PostConfig() if post_config is None else post_config
        self.dft_grid = dft_grid
        self._external_phases_source = external_phases
        self.external_phases = io_legacy.normalize_external_phases(external_phases, cluster=cluster)
        self.domain_rotations = domain_rotations
        self.domain_weights = None if domain_weights is None else list(domain_weights)
        self.rotations_deg = tuple(float(x) for x in rotations_deg)
        self.mirrors_deg = tuple(float(x) for x in mirrors_deg)

    def _effective_configs(
        self,
        device: Optional[str] = None,
        formulation: Optional[str] = None,
        method: Optional[str] = None,
        propagator: Optional[str] = None,
        precision: Optional[str] = None,
        screening: Optional[str] = None,
        v0_model: Optional[str] = None,
        barrier_model: Optional[str] = None,
        adaptive_lmax: Optional[bool] = None,
        pol_mode: Optional[str] = None,
        pol_theta_deg: Optional[float] = None,
        pol_phi_deg: Optional[float] = None,
        pol_vec: Optional[Sequence[Union[float, complex]]] = None,
        fixed_crystal: Optional[bool] = None,
        apply_snell_jacobian: Optional[bool] = None,
        store_per_emitter: Optional[bool] = None,
    ) -> Tuple[PotentialConfig, PropagatorConfig, FmmConfig, SolverConfig, PostConfig]:
        pot = PotentialConfig(**asdict(self.potential_config))
        prop = PropagatorConfig(**asdict(self.propagator_config))
        fmm = FmmConfig(**asdict(self.fmm_config))
        solv = SolverConfig(**asdict(self.solver_config))
        post = PostConfig(**asdict(self.post_config))

        if device is not None:
            for c in (pot, prop, fmm, solv, post):
                c.device = str(device)
        if precision is not None:
            for c in (prop, fmm, solv):
                c.precision = str(precision)
        if formulation is not None:
            solv.formulation = str(formulation)
        if method is not None:
            solv.method = str(method)
        if propagator is not None:
            prop.mode = str(propagator)
        if screening is not None:
            pot.emitter_screening = str(screening)
        if v0_model is not None:
            pot.v0_model = str(v0_model)
        if adaptive_lmax is not None:
            pot.adaptive_lmax = bool(adaptive_lmax)
        if barrier_model is not None:
            post.barrier_model = str(barrier_model)
        if pol_mode is not None:
            post.pol_mode = str(pol_mode)
        if pol_theta_deg is not None:
            post.pol_theta_deg = float(pol_theta_deg)
        if pol_phi_deg is not None:
            post.pol_phi_deg = float(pol_phi_deg)
        if pol_vec is not None:
            post.use_pol_vec = True
            post.pol_vec = (complex(pol_vec[0]), complex(pol_vec[1]), complex(pol_vec[2]))
        if fixed_crystal is not None:
            post.fixed_crystal = bool(fixed_crystal)
        if apply_snell_jacobian is not None:
            post.apply_snell_jacobian = bool(apply_snell_jacobian)
        if store_per_emitter is not None:
            post.store_per_emitter = bool(store_per_emitter)
        return pot, prop, fmm, solv, post

    def _init_state_dict(self, pot_screening: str) -> Dict[str, Any]:
        if isinstance(self.initial_state, MolecularOrbital):
            return self.initial_state.to_c_dict(screening=pot_screening)
        if isinstance(self.initial_state, Emitter):
            d = self.initial_state.to_c_dict()
            d.setdefault("screening", pot_screening)
            return d
        d = self.cluster.emitter.to_c_dict()
        d["screening"] = (
            pot_screening if self.cluster.emitter.screening == "neutral" else self.cluster.emitter.screening
        )
        return d

    def run(
        self,
        energies_eV: Union[float, Sequence[float], np.ndarray],
        theta_deg: Union[float, Sequence[float], np.ndarray],
        phi_deg: Union[float, Sequence[float], np.ndarray],
        scan_type: str = "custom",
        grid_shape: Optional[Tuple[int, ...]] = None,
        device: Optional[str] = None,
        formulation: Optional[str] = None,
        method: Optional[str] = None,
        propagator: Optional[str] = None,
        precision: Optional[str] = None,
        screening: Optional[str] = None,
        v0_model: Optional[str] = None,
        barrier_model: Optional[str] = None,
        adaptive_lmax: Optional[bool] = None,
        pol_mode: Optional[str] = None,
        pol_theta_deg: Optional[float] = None,
        pol_phi_deg: Optional[float] = None,
        pol_vec: Optional[Sequence[Union[float, complex]]] = None,
        fixed_crystal: Optional[bool] = None,
        apply_snell_jacobian: Optional[bool] = None,
        store_per_emitter: Optional[bool] = None,
        domain_rotations: Optional[Union[str, np.ndarray]] = None,
        domain_weights: Optional[Union[Sequence[float], np.ndarray]] = None,
        rotations_deg: Optional[Union[Sequence[float], np.ndarray]] = None,
        mirrors_deg: Optional[Union[Sequence[float], np.ndarray]] = None,
    ) -> SimulationResult:
        """Execute a full PED scan through `_korringa.run_ped_scan` with optional domain averaging."""
        c_mod = _require_extension()
        e_arr = np.ascontiguousarray(energies_eV, dtype=np.float64).ravel()
        th_arr = np.asarray(theta_deg, dtype=np.float64)
        ph_arr = np.asarray(phi_deg, dtype=np.float64)
        th_flat = th_arr.ravel()
        ph_flat = ph_arr.ravel()
        if th_flat.shape != ph_flat.shape:
            raise ValueError(
                f"theta_deg and phi_deg must have equal size, got {th_flat.size} vs {ph_flat.size}"
            )
        m_det = int(th_flat.size)
        n_e = int(e_arr.size)

        pot, prop, fmm, solv, post = self._effective_configs(
            device=device,
            formulation=formulation,
            method=method,
            propagator=propagator,
            precision=precision,
            screening=screening,
            v0_model=v0_model,
            barrier_model=barrier_model,
            adaptive_lmax=adaptive_lmax,
            pol_mode=pol_mode,
            pol_theta_deg=pol_theta_deg,
            pol_phi_deg=pol_phi_deg,
            pol_vec=pol_vec,
            fixed_crystal=fixed_crystal,
            apply_snell_jacobian=apply_snell_jacobian,
            store_per_emitter=store_per_emitter,
        )
        _th_tok = str(pot.thermal_model).strip().lower().replace("_", "").replace("-", "")
        if (
            _th_tok not in ("static", "frozen", "none")
            and float(self.cluster.temperature_K) > 0.0
            and not bool(solv.thermal_tmatrix)
        ):
            warnings.warn(
                f"thermal_model={pot.thermal_model!r} with temperature_K={float(self.cluster.temperature_K):g} K "
                "has no effect when solver_config.thermal_tmatrix=False (running static T=0 K propagation). "
                "Set thermal_tmatrix=True to enable Brouder Debye-Waller damping.",
                UserWarning,
                stacklevel=2,
            )

        dom_spec = self.domain_rotations if domain_rotations is None else domain_rotations
        rots = self.rotations_deg if rotations_deg is None else rotations_deg
        mirs = self.mirrors_deg if mirrors_deg is None else mirrors_deg
        dom_w = self.domain_weights if domain_weights is None else domain_weights
        dom_mats = _resolve_domain_matrices(dom_spec, rots, mirs)

        cl_dict = self.cluster.to_c_dict()
        init_dict = self._init_state_dict(pot.emitter_screening)
        dft_dict = None if self.dft_grid is None else self.dft_grid.to_c_dict()

        use_post_interp = (
            dom_mats is not None
            and dom_w is None
            and hasattr(c_mod, "apply_domain_average")
            and _can_post_interpolate_domains(th_flat, ph_flat)
        )

        if dom_mats is not None and not use_post_interp:
            # Evaluate every orthogonal domain direction explicitly in one batched C++ call
            th_exec, ph_exec = _expand_vectors_with_domains(th_flat, ph_flat, dom_mats)
            n_dom = dom_mats.shape[0]
            w_arr = (
                np.full(n_dom, 1.0 / n_dom, dtype=np.float64)
                if dom_w is None
                else np.asarray(dom_w, dtype=np.float64)
            )
            w_arr = w_arr / np.sum(w_arr)
        else:
            th_exec, ph_exec = th_flat, ph_flat
            n_dom = 1
            w_arr = np.ones(1, dtype=np.float64)

        grid_dict = {
            "theta_ext_deg": np.ascontiguousarray(th_exec, dtype=np.float64),
            "phi_ext_deg": np.ascontiguousarray(ph_exec, dtype=np.float64),
        }

        ext_phases_run = self.external_phases
        if io_legacy.is_taris_result(getattr(self, "_external_phases_source", None)):
            if (
                ext_phases_run is None
                or ext_phases_run["energies_ext_eV"].shape != e_arr.shape
                or not np.allclose(ext_phases_run["energies_ext_eV"], e_arr, rtol=0.0, atol=1e-8)
            ):
                ext_phases_run = io_legacy.load_taris_scattering_inputs(
                    self._external_phases_source,
                    cluster=self.cluster,
                    target_energies_ext_eV=e_arr,
                )

        # Zero-copy Taris GPU device_ptrs handoff + strict device_id check
        if isinstance(ext_phases_run, dict) and isinstance(ext_phases_run.get("taris_device_ptrs"), dict):
            raw_ptrs = ext_phases_run["taris_device_ptrs"]
            has_nonnull_ptrs = (
                int(raw_ptrs.get("d_k_eff") or 0) != 0 and int(raw_ptrs.get("d_t_plus") or 0) != 0
            )
            req_dev_tok = str(solv.device).strip().lower()
            gpu_status = dict(c_mod.gpu_info()) if hasattr(c_mod, "gpu_info") else {}
            cuda_avail = bool(gpu_status.get("cuda_available", False))
            if has_nonnull_ptrs and (
                req_dev_tok in ("gpu", "cuda") or (req_dev_tok == "auto" and cuda_avail)
            ):
                c_abi = _load_korringa_c_abi()
                active_dev = (
                    int(c_abi.korringa_active_device_id()) if c_abi is not None else (0 if cuda_avail else -1)
                )
                expected_dev = active_dev if active_dev >= 0 else 0
                dev_view = io_legacy.extract_taris_device_view(
                    ext_phases_run,
                    expected_device_id=expected_dev,
                )
                dev_res = _try_run_taris_device_scan(
                    c_abi=c_abi,
                    cuda_avail=cuda_avail,
                    active_dev=active_dev,
                    cluster=self.cluster,
                    initial_state=self.initial_state,
                    ext_phases=ext_phases_run,
                    dev_view=dev_view,
                    e_arr=e_arr,
                    th_arr=th_arr,
                    ph_arr=ph_arr,
                    th_flat=th_flat,
                    ph_flat=ph_flat,
                    solv=solv,
                    prop=prop,
                    post=post,
                    dom_mats=dom_mats,
                    dft_grid=self.dft_grid,
                    scan_type=scan_type,
                    grid_shape=grid_shape,
                )
                if dev_res is not None:
                    return dev_res

        raw = c_mod.run_ped_scan(
            cl_dict,
            init_dict,
            pot.to_c_dict(),
            prop.to_c_dict(),
            fmm.to_c_dict(),
            solv.to_c_dict(),
            post.to_c_dict(),
            grid_dict,
            e_arr,
            ext_phases_run,
            dft_dict,
        )

        inten_raw = np.asarray(raw["intensity"], dtype=np.float64).reshape(n_e, -1)
        i0_raw = np.asarray(raw["intensity_direct"], dtype=np.float64).reshape(n_e, -1)
        per_em_raw = raw.get("per_emitter_intensity")

        if dom_mats is not None and not use_post_interp:
            inten_e = np.tensordot(w_arr, inten_raw.reshape(n_e, n_dom, m_det), axes=([0], [1]))
            i0_e = np.tensordot(w_arr, i0_raw.reshape(n_e, n_dom, m_det), axes=([0], [1]))
            per_em_out = None
            if per_em_raw is not None:
                pe = np.asarray(per_em_raw, dtype=np.float64)
                # Expected shape (n_e, n_emitters, n_dom * m_det) or (n_emitters, n_dom * m_det)
                if pe.ndim == 2 and n_e == 1:
                    pe = pe[None, :, :]
                if pe.ndim == 3:
                    n_em = pe.shape[1]
                    per_em_out = np.tensordot(w_arr, pe.reshape(n_e, n_em, n_dom, m_det), axes=([0], [2]))
        elif use_post_interp:
            base_grid = {
                "theta_ext_deg": np.ascontiguousarray(th_flat, dtype=np.float64),
                "phi_ext_deg": np.ascontiguousarray(ph_flat, dtype=np.float64),
            }
            inten_e = np.zeros((n_e, m_det), dtype=np.float64)
            i0_e = np.zeros((n_e, m_det), dtype=np.float64)
            pe_slices: List[np.ndarray] = []
            for ie in range(n_e):
                single_payload: Dict[str, Any] = {
                    "intensity": np.ascontiguousarray(inten_raw[ie]),
                    "intensity_direct": np.ascontiguousarray(i0_raw[ie]),
                    "chi": np.zeros(m_det, dtype=np.float64),
                }
                if per_em_raw is not None:
                    pe_arr = np.asarray(per_em_raw, dtype=np.float64)
                    pe_sl = pe_arr[ie] if pe_arr.ndim == 3 else pe_arr
                    single_payload["per_emitter_intensity"] = np.ascontiguousarray(pe_sl.ravel())
                avg_res = c_mod.apply_domain_average(base_grid, single_payload, dom_mats)
                inten_e[ie] = np.asarray(avg_res["intensity"], dtype=np.float64).ravel()
                i0_e[ie] = np.asarray(avg_res["intensity_direct"], dtype=np.float64).ravel()
                if per_em_raw is not None and "per_emitter_intensity" in avg_res:
                    pe_slices.append(np.asarray(avg_res["per_emitter_intensity"], dtype=np.float64))
            if per_em_raw is None:
                per_em_out = None
            elif pe_slices:
                per_em_out = np.stack(pe_slices, axis=0)
            else:
                per_em_out = np.asarray(per_em_raw, dtype=np.float64)
        else:
            inten_e, i0_e = inten_raw, i0_raw
            per_em_out = None if per_em_raw is None else np.asarray(per_em_raw, dtype=np.float64)

        chi_e = np.where(
            np.abs(i0_e) > 1e-30, (inten_e - i0_e) / np.where(np.abs(i0_e) > 1e-30, i0_e, 1.0), 0.0
        )

        out_shape: Tuple[int, ...]
        if grid_shape is not None:
            out_shape = tuple(int(s) for s in grid_shape)
        elif n_e == 1:
            out_shape = th_arr.shape
        elif m_det == 1:
            out_shape = (n_e,)
        else:
            out_shape = (n_e,) + th_arr.shape

        det_amps = raw.get("detector_amps")
        return SimulationResult(
            scan_type=scan_type,
            energies_eV=e_arr,
            theta_deg=th_arr,
            phi_deg=ph_arr,
            intensity=inten_e.reshape(out_shape),
            intensity_direct=i0_e.reshape(out_shape),
            chi=chi_e.reshape(out_shape),
            per_emitter_intensity=per_em_out,
            detector_amps=det_amps,
            certificates=raw.get("certificates", []),
            timings=raw.get("timings", []),
            grid_shape=out_shape,
            metadata={
                "cluster_n_atoms": self.cluster.n_atoms,
                "domain_count": int(dom_mats.shape[0]) if dom_mats is not None else 1,
            },
        )

    def polar_scan(
        self,
        ke_eV: float = 150.0,
        theta_deg: Optional[Sequence[float]] = None,
        phi_deg: float = 0.0,
        energy_eV: Optional[float] = None,
        theta_min_deg: float = 0.0,
        theta_max_deg: float = 80.0,
        step_deg: float = 1.0,
        **kwargs: Any,
    ) -> SimulationResult:
        """1D polar scan I(theta) at fixed kinetic energy E_k and azimuth phi_deg."""
        e_use = float(ke_eV if energy_eV is None else energy_eV)
        if theta_deg is None:
            th = np.arange(
                float(theta_min_deg),
                float(theta_max_deg) + 0.5 * float(step_deg),
                float(step_deg),
                dtype=np.float64,
            )
        else:
            th = np.asarray(theta_deg, dtype=np.float64).ravel()
        ph = np.full_like(th, float(phi_deg))
        return self.run([e_use], th, ph, scan_type="polar", grid_shape=(th.size,), **kwargs)

    def stereographic_scan(
        self,
        ke_eV: float = 500.0,
        theta_deg: Optional[Sequence[float]] = None,
        phi_deg: Optional[Sequence[float]] = None,
        energy_eV: Optional[float] = None,
        theta_1d_deg: Optional[Sequence[float]] = None,
        phi_1d_deg: Optional[Sequence[float]] = None,
        n_theta: int = 41,
        theta_max_deg: float = 80.0,
        n_phi: int = 72,
        phi_max_deg: float = 355.0,
        osterwalder: bool = False,
        **kwargs: Any,
    ) -> SimulationResult:
        """2D hemispherical stereographic intensity map I(theta, phi) at fixed E_k."""
        e_use = float(ke_eV if energy_eV is None else energy_eV)
        if osterwalder:
            th_vals = np.linspace(0.0, float(theta_max_deg), int(n_theta), dtype=np.float64)
            th_pts, ph_pts = [], []
            for thv in th_vals:
                if thv <= 1e-6:
                    th_pts.append(0.0)
                    ph_pts.append(0.0)
                else:
                    n_ring = max(4, int(round(float(n_phi) * math.sin(math.radians(float(thv))))))
                    for ip in range(n_ring):
                        th_pts.append(float(thv))
                        ph_pts.append(360.0 * ip / n_ring)
            th_arr = np.asarray(th_pts, dtype=np.float64)
            ph_arr = np.asarray(ph_pts, dtype=np.float64)
            return self.run(
                [e_use], th_arr, ph_arr, scan_type="stereographic", grid_shape=(th_arr.size,), **kwargs
            )

        if theta_deg is not None and phi_deg is not None:
            th_raw = np.asarray(theta_deg, dtype=np.float64)
            ph_raw = np.asarray(phi_deg, dtype=np.float64)
            if th_raw.ndim == 2 and ph_raw.shape == th_raw.shape:
                return self.run(
                    [e_use], th_raw, ph_raw, scan_type="stereographic", grid_shape=th_raw.shape, **kwargs
                )
            if (
                th_raw.ndim == 1
                and ph_raw.ndim == 1
                and th_raw.size == ph_raw.size
                and not (theta_1d_deg is not None)
            ):
                # Disambiguate matched 1D coordinate list vs orthogonal axes via kwargs or grid shape
                th_g, ph_g = np.meshgrid(th_raw, ph_raw, indexing="ij")
                return self.run(
                    [e_use], th_g, ph_g, scan_type="stereographic", grid_shape=th_g.shape, **kwargs
                )
            th_g, ph_g = np.meshgrid(th_raw.ravel(), ph_raw.ravel(), indexing="ij")
            return self.run([e_use], th_g, ph_g, scan_type="stereographic", grid_shape=th_g.shape, **kwargs)

        th_1d = (
            np.linspace(0.0, float(theta_max_deg), int(n_theta), dtype=np.float64)
            if theta_1d_deg is None
            else np.asarray(theta_1d_deg, dtype=np.float64).ravel()
        )
        ph_1d = (
            np.linspace(0.0, float(phi_max_deg), int(n_phi), dtype=np.float64)
            if phi_1d_deg is None
            else np.asarray(phi_1d_deg, dtype=np.float64).ravel()
        )
        th_g, ph_g = np.meshgrid(th_1d, ph_1d, indexing="ij")
        return self.run([e_use], th_g, ph_g, scan_type="stereographic", grid_shape=th_g.shape, **kwargs)

    def energy_scan(
        self,
        energies_eV: Optional[Sequence[float]] = None,
        theta_deg: float = 0.0,
        phi_deg: float = 0.0,
        e_min_eV: float = 50.0,
        e_max_eV: float = 400.0,
        step_eV: float = 5.0,
        **kwargs: Any,
    ) -> SimulationResult:
        """Scanned-energy PED curve I(E_k) at fixed emission angle (theta_deg, phi_deg)."""
        if energies_eV is None:
            e_arr = np.arange(
                float(e_min_eV), float(e_max_eV) + 0.5 * float(step_eV), float(step_eV), dtype=np.float64
            )
        else:
            e_arr = np.asarray(energies_eV, dtype=np.float64).ravel()
        return self.run(
            e_arr,
            [float(theta_deg)],
            [float(phi_deg)],
            scan_type="energy",
            grid_shape=(e_arr.size,),
            **kwargs,
        )

    def build_propagator(
        self,
        energy_idx: int = 0,
        *,
        energy_ext_eV: Optional[float] = None,
    ) -> "Propagator":
        """Build a compiled ``Propagator`` using this simulation's cluster and configs."""
        c_mod = _require_extension()
        e_idx = int(energy_idx)
        ext_src = getattr(self, "_external_phases_source", None)
        ext_phases = self.external_phases
        if io_legacy.is_taris_result(ext_src) and ext_phases is None:
            ext_phases = io_legacy.load_taris_scattering_inputs(ext_src, cluster=self.cluster)

        if energy_ext_eV is not None:
            return build_propagator(
                self.cluster,
                float(energy_ext_eV),
                potential_config=self.potential_config,
                propagator_config=self.propagator_config,
                fmm_config=self.fmm_config,
                external_phases=ext_src if ext_src is not None else ext_phases,
                dft_grid=self.dft_grid,
                initial_state=self.initial_state,
                thermal_tmatrix=self.solver_config.thermal_tmatrix,
            )

        if ext_phases is not None and "energies_ext_eV" in ext_phases:
            energies_tm = np.asarray(ext_phases["energies_ext_eV"], dtype=np.float64).ravel()
            if e_idx < 0 or e_idx >= energies_tm.size:
                raise IndexError(f"energy_idx={e_idx} out of range [0, {energies_tm.size})")
            cl_dict = self.cluster.to_c_dict()
            tmat = c_mod.compute_tmatrix(
                ext_phases,
                cl_dict,
                self.potential_config.to_c_dict(),
                float(self.cluster.temperature_K),
                bool(self.solver_config.thermal_tmatrix),
            )
            kt_arr = np.asarray(_attr_or_key(tmat, "k_tilde"), dtype=np.complex128).ravel()
            if _is_fmm_mode(self.propagator_config):
                plan = c_mod.build_fmm_plan(
                    cl_dict,
                    complex(kt_arr[e_idx]),
                    self.fmm_config.to_c_dict(),
                    self.propagator_config.to_c_dict(),
                    tmat,
                    e_idx,
                )
            else:
                plan = c_mod.build_rtr_plan(
                    cl_dict,
                    complex(kt_arr[e_idx]),
                    self.propagator_config.to_c_dict(),
                    tmat,
                    e_idx,
                )
            return Propagator(
                cluster=self.cluster,
                energy_ext_eV=float(energies_tm[e_idx]),
                plan=plan,
                tmat=tmat,
                potential_config=self.potential_config,
                propagator_config=self.propagator_config,
                fmm_config=self.fmm_config,
                thermal_tmatrix=self.solver_config.thermal_tmatrix,
                energy_idx=e_idx,
            )

        if e_idx != 0:
            raise IndexError(
                f"energy_idx={e_idx} requires external_phases with multiple energies or explicit energy_ext_eV"
            )
        return build_propagator(
            self.cluster,
            100.0,
            potential_config=self.potential_config,
            propagator_config=self.propagator_config,
            fmm_config=self.fmm_config,
            external_phases=None,
            dft_grid=self.dft_grid,
            initial_state=self.initial_state,
            thermal_tmatrix=self.solver_config.thermal_tmatrix,
        )


def _attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _is_fmm_mode(prop_cfg: PropagatorConfig) -> bool:
    tok = "".join(ch.lower() for ch in str(prop_cfg.mode) if ch not in ("_", "-") and not ch.isspace())
    return tok in ("fmm", "fmmoctree")


def _is_fmm_plan(plan: Any) -> bool:
    return hasattr(plan, "max_p") or (isinstance(plan, dict) and "max_p" in plan)


class Propagator:
    """Compiled free-space multiple-scattering propagator wrapper (RTR / ShellGEMM / FMM).

    Provides matrix-free application of :math:`G^0`, :math:`(G^0)^T`, and :math:`(G^0)^H`,
    plus lazy SciPy :class:`~scipy.sparse.linalg.LinearOperator` wrapping of
    :math:`(I - T G^0)`, :math:`(I - (G^0)^T T)`, or :math:`G^0`.
    """

    def __init__(
        self,
        *,
        cluster: Cluster,
        energy_ext_eV: float,
        plan: Any,
        tmat: Any,
        potential_config: Optional[PotentialConfig] = None,
        propagator_config: Optional[PropagatorConfig] = None,
        fmm_config: Optional[FmmConfig] = None,
        thermal_tmatrix: bool = True,
        energy_idx: int = 0,
    ) -> None:
        self.cluster = cluster
        self._energy_ext_eV = float(energy_ext_eV)
        self._plan = plan
        self._tmat = tmat
        self.potential_config = (
            PotentialConfig(l_max=cluster.l_max) if potential_config is None else potential_config
        )
        self.propagator_config = PropagatorConfig() if propagator_config is None else propagator_config
        self.fmm_config = FmmConfig() if fmm_config is None else fmm_config
        self._is_fmm: bool = _is_fmm_plan(plan)
        self.thermal_tmatrix = bool(thermal_tmatrix)
        self._plan_energy_idx = int(energy_idx)
        self._dirty_mask: int = DIRTY_NONE
        self._plan_stale: bool = False

    @property
    def dirty_mask(self) -> int:
        return int(self._dirty_mask | self.cluster.dirty_mask)

    def clear_dirty(self, mask: int = DIRTY_ALL) -> int:
        m = int(mask) & DIRTY_ALL
        self._dirty_mask &= (~m) & DIRTY_ALL
        self.cluster.clear_dirty(m)
        return self.dirty_mask

    def update_positions(
        self,
        positions: Union[Sequence[Sequence[float]], np.ndarray],
        *,
        z_surf: Optional[float] = None,
    ) -> int:
        """Update cluster positions in-place and mark ``DIRTY_POSITIONS | DIRTY_PROPAGATOR``."""
        prev_pos = self.cluster.positions.copy()
        prev_z = float(self.cluster.z_surf)
        self.cluster.update_positions(positions, z_surf=z_surf)
        changed = bool(np.any(self.cluster.positions != prev_pos)) or (float(self.cluster.z_surf) != prev_z)
        if changed or ((self.cluster.dirty_mask & (DIRTY_POSITIONS | DIRTY_PROPAGATOR)) != 0):
            self._dirty_mask |= DIRTY_POSITIONS | DIRTY_PROPAGATOR
            self._plan_stale = True
        return self.dirty_mask

    def _ensure_plan_fresh(self) -> None:
        if not self._plan_stale and ((self.dirty_mask & (DIRTY_POSITIONS | DIRTY_PROPAGATOR)) == 0):
            return
        c_mod = _require_extension()
        cl_dict = self.cluster.to_c_dict()
        if self._is_fmm or _is_fmm_plan(self._plan):
            self._plan = c_mod.build_fmm_plan(
                cl_dict,
                self.k_tilde,
                self.fmm_config.to_c_dict(),
                self.propagator_config.to_c_dict(),
                self._tmat,
                self._plan_energy_idx,
            )
            self._is_fmm = True
        else:
            self._plan = c_mod.build_rtr_plan(
                cl_dict,
                self.k_tilde,
                self.propagator_config.to_c_dict(),
                self._tmat,
                self._plan_energy_idx,
            )
        self._plan_stale = False
        self._dirty_mask &= (~(DIRTY_POSITIONS | DIRTY_PROPAGATOR)) & DIRTY_ALL
        self.cluster.clear_dirty(DIRTY_POSITIONS | DIRTY_PROPAGATOR)

    @property
    def n_dim(self) -> int:
        self._ensure_plan_fresh()
        return int(_attr_or_key(self._plan, "n_dim", 0))

    @property
    def n_atoms(self) -> int:
        self._ensure_plan_fresh()
        return int(_attr_or_key(self._plan, "n_atoms", self.cluster.n_atoms))

    @property
    def energy_ext_eV(self) -> float:
        energies = np.asarray(
            _attr_or_key(self._tmat, "energies_ext_eV", [self._energy_ext_eV]),
            dtype=np.float64,
        ).ravel()
        if 0 <= self._plan_energy_idx < energies.size:
            return float(energies[self._plan_energy_idx])
        return self._energy_ext_eV

    @property
    def k_tilde(self) -> complex:
        kt = np.asarray(_attr_or_key(self._tmat, "k_tilde"), dtype=np.complex128).ravel()
        if kt.size == 0:
            return 0j
        idx = self._plan_energy_idx if 0 <= self._plan_energy_idx < kt.size else 0
        return complex(kt[idx])

    @property
    def atom_lmax(self) -> np.ndarray:
        self._ensure_plan_fresh()
        return np.asarray(_attr_or_key(self._plan, "atom_lmax"), dtype=np.int32)

    @property
    def atom_offset(self) -> np.ndarray:
        self._ensure_plan_fresh()
        return np.asarray(_attr_or_key(self._plan, "atom_offset"), dtype=np.int32)

    @property
    def n_edges(self) -> int:
        self._ensure_plan_fresh()
        return int(_attr_or_key(self._plan, "n_edges", 0))

    @property
    def n_bond_shells(self) -> int:
        self._ensure_plan_fresh()
        return int(_attr_or_key(self._plan, "n_bond_shells", 0))

    @property
    def plan(self) -> Any:
        self._ensure_plan_fresh()
        return self._plan

    @property
    def tmat(self) -> Any:
        return self._tmat

    def _ensure_energy(self, energy_idx: int) -> int:
        self._ensure_plan_fresh()
        energies = np.asarray(
            _attr_or_key(self._tmat, "energies_ext_eV", [self._energy_ext_eV]),
            dtype=np.float64,
        ).ravel()
        n_e = max(1, int(energies.size))
        e_idx = int(energy_idx)
        if e_idx < 0 or e_idx >= n_e:
            raise IndexError(f"energy_idx={e_idx} out of range [0, {n_e})")
        if e_idx != self._plan_energy_idx:
            c_mod = _require_extension()
            kt_arr = np.asarray(_attr_or_key(self._tmat, "k_tilde"), dtype=np.complex128).ravel()
            if self._is_fmm or _is_fmm_plan(self._plan):
                updated = c_mod.update_fmm_energy(
                    self._plan,
                    self.cluster.to_c_dict(),
                    complex(kt_arr[e_idx]),
                    self.fmm_config.to_c_dict(),
                    self.propagator_config.to_c_dict(),
                    self._tmat,
                    e_idx,
                )
            else:
                updated = c_mod.update_rtr_energy(
                    self._plan,
                    self.cluster.to_c_dict(),
                    complex(kt_arr[e_idx]),
                    self.propagator_config.to_c_dict(),
                    self._tmat,
                    e_idx,
                )
            if updated is not None:
                self._plan = updated
            self._plan_energy_idx = e_idx
        return e_idx

    def t_diag(self, energy_idx: int = 0, thermal: Optional[bool] = None) -> np.ndarray:
        """Return the diagonal single-site T-matrix vector of length ``n_dim``."""
        e_idx = int(energy_idx)
        use_th = self.thermal_tmatrix if thermal is None else bool(thermal)
        t_raw = np.asarray(
            _attr_or_key(self._tmat, "t_thermal" if use_th else "t_bare"),
            dtype=np.complex128,
        )
        n_e = int(t_raw.shape[0])
        if e_idx < 0 or e_idx >= n_e:
            raise IndexError(f"energy_idx={e_idx} out of range [0, {n_e})")
        t_lmax = int(_attr_or_key(self._tmat, "l_max", t_raw.shape[2] - 1))
        a2t = np.asarray(_attr_or_key(self._tmat, "atom_to_type", []), dtype=np.int32).ravel()
        almax = self.atom_lmax
        aoff = self.atom_offset
        n_at = self.n_atoms
        n_dim = self.n_dim
        out = np.zeros(n_dim, dtype=np.complex128)
        for a in range(n_at):
            l_lim = min(int(almax[a]), t_lmax)
            base = int(aoff[a])
            tid = int(a2t[a]) if a < a2t.size else 0
            if tid < 0 or tid >= t_raw.shape[1]:
                tid = 0
            for l in range(l_lim + 1):
                tl = t_raw[e_idx, tid, l]
                L0 = l * l
                L1 = (l + 1) * (l + 1)
                out[base + L0 : base + L1] = tl
        return out

    def apply_g0(
        self,
        x: Any,
        transpose: bool = False,
        conjugate: bool = False,
        device: Optional[str] = None,
    ) -> np.ndarray:
        """Apply matrix-free free-space propagator ``G^0``, ``(G^0)^T``, or ``(G^0)^H``."""
        self._ensure_plan_fresh()
        c_mod = _require_extension()
        x_arr = np.ascontiguousarray(x, dtype=np.complex128)
        dev = self.propagator_config.device if device is None else str(device)
        return np.asarray(
            c_mod.apply_g0(self._plan, x_arr, bool(transpose), bool(conjugate), dev),
            dtype=np.complex128,
        )

    def as_linear_operator(
        self,
        energy_idx: int = 0,
        *,
        include_t: bool = True,
        formulation: str = "forward",
    ) -> Any:
        """Return a lazy SciPy ``LinearOperator`` for ``(I - T G^0)``, ``(I - (G^0)^T T)``, or ``G^0``."""
        from scipy.sparse.linalg import LinearOperator  # Lazy import so `import korringa` stays numpy-only

        e_idx = self._ensure_energy(energy_idx)
        n = self.n_dim
        form_tok = str(formulation).strip().lower().replace("_", "").replace("-", "")
        if form_tok in ("forward", "fwd", "auto"):
            is_recip = False
        elif form_tok in ("reciprocity", "recip", "adjoint"):
            is_recip = True
        else:
            raise ValueError(f"Unknown formulation={formulation!r}; expected 'forward' or 'reciprocity'")

        t_vec = self.t_diag(e_idx) if include_t else None
        t_conj = np.conj(t_vec) if t_vec is not None else None
        c_mod = _require_extension()
        dev = self.propagator_config.device

        def _normalize_input(arr: Any) -> Tuple[np.ndarray, bool]:
            a = np.asarray(arr, dtype=np.complex128)
            if a.ndim == 1:
                if a.shape[0] != n:
                    raise ValueError(f"Expected vector of length {n}, got shape {a.shape}")
                return np.ascontiguousarray(a), True
            if a.ndim == 2:
                if a.shape[0] != n:
                    raise ValueError(f"Expected array with {n} rows, got shape {a.shape}")
                return np.ascontiguousarray(a), False
            raise ValueError(f"Expected 1D or 2D array, got shape {a.shape}")

        def _apply_op(arr: Any) -> np.ndarray:
            self._ensure_plan_fresh()
            plan = self._plan
            x_c, was_1d = _normalize_input(arr)
            if not include_t:
                return np.asarray(c_mod.apply_g0(plan, x_c, is_recip, False, dev), dtype=np.complex128)
            assert t_vec is not None
            if not is_recip:
                g0_x = np.asarray(c_mod.apply_g0(plan, x_c, False, False, dev), dtype=np.complex128)
                t_scale = t_vec if was_1d else t_vec[:, None]
                return x_c - t_scale * g0_x
            t_scale = t_vec if was_1d else t_vec[:, None]
            tx = t_scale * x_c
            g0t_tx = np.asarray(c_mod.apply_g0(plan, tx, True, False, dev), dtype=np.complex128)
            return x_c - g0t_tx

        def _apply_adjoint(arr: Any) -> np.ndarray:
            self._ensure_plan_fresh()
            plan = self._plan
            y_c, was_1d = _normalize_input(arr)
            if not include_t:
                return np.asarray(c_mod.apply_g0(plan, y_c, not is_recip, True, dev), dtype=np.complex128)
            assert t_conj is not None
            t_scale = t_conj if was_1d else t_conj[:, None]
            if not is_recip:
                th_y = t_scale * y_c
                g0h_thy = np.asarray(c_mod.apply_g0(plan, th_y, True, True, dev), dtype=np.complex128)
                return y_c - g0h_thy
            g0c_y = np.asarray(c_mod.apply_g0(plan, y_c, False, True, dev), dtype=np.complex128)
            return y_c - t_scale * g0c_y

        return LinearOperator(  # type: ignore[call-arg]
            shape=(n, n),
            dtype=np.complex128,
            matvec=_apply_op,  # type: ignore[call-arg]
            rmatvec=_apply_adjoint,  # type: ignore[call-arg]
            matmat=_apply_op,  # type: ignore[call-arg]
            rmatmat=_apply_adjoint,  # type: ignore[call-arg]
        )


def build_propagator(
    cluster: Cluster,
    energy_ext_eV: float,
    *,
    potential_config: Optional[PotentialConfig] = None,
    propagator_config: Optional[PropagatorConfig] = None,
    fmm_config: Optional[FmmConfig] = None,
    external_phases: Optional[Any] = None,
    dft_grid: Optional[DftGrid] = None,
    initial_state: Optional[Union[Emitter, MolecularOrbital]] = None,
    thermal_tmatrix: bool = True,
) -> Propagator:
    """Build a compiled ``Propagator`` (``RTRPlan`` or ``FmmPlan`` + ``TMatrixTable``) at ``energy_ext_eV``."""
    c_mod = _require_extension()
    e_val = float(energy_ext_eV)
    e_arr = np.array([e_val], dtype=np.float64)
    pot = PotentialConfig(l_max=cluster.l_max) if potential_config is None else potential_config
    prop = PropagatorConfig() if propagator_config is None else propagator_config
    fmm_cfg = FmmConfig() if fmm_config is None else fmm_config

    if isinstance(initial_state, MolecularOrbital):
        init_d = initial_state.to_c_dict(screening=pot.emitter_screening)
    elif isinstance(initial_state, Emitter):
        init_d = initial_state.to_c_dict()
        init_d.setdefault("screening", pot.emitter_screening)
    else:
        init_d = cluster.emitter.to_c_dict()
        if cluster.emitter.screening == "neutral":
            init_d["screening"] = pot.emitter_screening

    cl_dict = cluster.to_c_dict()
    dft_dict = None if dft_grid is None else dft_grid.to_c_dict()

    if external_phases is not None and (
        (
            isinstance(external_phases, dict)
            and ("t_bare" in external_phases or "t_thermal" in external_phases)
        )
        or hasattr(external_phases, "t_bare")
        or hasattr(external_phases, "t_thermal")
    ):
        tmat = external_phases
    else:
        ext_norm = io_legacy.normalize_external_phases(external_phases, cluster=cluster)
        if io_legacy.is_taris_result(external_phases) and (
            ext_norm is None
            or ext_norm["energies_ext_eV"].shape != e_arr.shape
            or not np.allclose(ext_norm["energies_ext_eV"], e_arr, rtol=0.0, atol=1e-8)
        ):
            ext_norm = io_legacy.load_taris_scattering_inputs(
                external_phases, cluster=cluster, target_energies_ext_eV=e_arr
            )
        if ext_norm is not None:
            phases = ext_norm
        else:
            pot_data = c_mod.compute_potential(cl_dict, init_d, pot.to_c_dict(), dft_dict)
            phases = c_mod.compute_phase_shifts(cl_dict, pot_data, init_d, e_arr, pot.to_c_dict())
        tmat = c_mod.compute_tmatrix(
            phases, cl_dict, pot.to_c_dict(), float(cluster.temperature_K), bool(thermal_tmatrix)
        )

    e_idx = 0
    energies_tm = np.asarray(_attr_or_key(tmat, "energies_ext_eV", [e_val]), dtype=np.float64).ravel()
    if energies_tm.size > 1:
        e_idx = int(np.argmin(np.abs(energies_tm - e_val)))
    kt_arr = np.asarray(_attr_or_key(tmat, "k_tilde"), dtype=np.complex128).ravel()
    if _is_fmm_mode(prop):
        plan = c_mod.build_fmm_plan(
            cl_dict,
            complex(kt_arr[e_idx]),
            fmm_cfg.to_c_dict(),
            prop.to_c_dict(),
            tmat,
            e_idx,
        )
    else:
        plan = c_mod.build_rtr_plan(cl_dict, complex(kt_arr[e_idx]), prop.to_c_dict(), tmat, e_idx)
    return Propagator(
        cluster=cluster,
        energy_ext_eV=e_val,
        plan=plan,
        tmat=tmat,
        potential_config=pot,
        propagator_config=prop,
        fmm_config=fmm_cfg,
        thermal_tmatrix=thermal_tmatrix,
        energy_idx=e_idx,
    )


def simulate(
    cluster: Cluster,
    energies_eV: Union[float, Sequence[float], np.ndarray],
    theta_deg: Union[float, Sequence[float], np.ndarray],
    phi_deg: Union[float, Sequence[float], np.ndarray],
    **kwargs: Any,
) -> SimulationResult:
    """Functional one-shot PED execution wrapper."""
    sim_keys = {
        "initial_state",
        "potential_config",
        "propagator_config",
        "fmm_config",
        "solver_config",
        "post_config",
        "dft_grid",
        "external_phases",
        "domain_rotations",
        "domain_weights",
        "rotations_deg",
        "mirrors_deg",
    }
    sim_kw = {k: kwargs.pop(k) for k in list(kwargs) if k in sim_keys}
    return Simulation(cluster, **sim_kw).run(energies_eV, theta_deg, phi_deg, **kwargs)


def polar_scan(cluster: Cluster, **kwargs: Any) -> SimulationResult:
    """Functional wrapper around Simulation(cluster).polar_scan(...)."""
    sim_keys = {
        "initial_state",
        "potential_config",
        "propagator_config",
        "fmm_config",
        "solver_config",
        "post_config",
        "dft_grid",
        "external_phases",
        "domain_rotations",
        "domain_weights",
        "rotations_deg",
        "mirrors_deg",
    }
    sim_kw = {k: kwargs.pop(k) for k in list(kwargs) if k in sim_keys}
    return Simulation(cluster, **sim_kw).polar_scan(**kwargs)


def stereographic_scan(cluster: Cluster, **kwargs: Any) -> SimulationResult:
    """Functional wrapper around Simulation(cluster).stereographic_scan(...)."""
    sim_keys = {
        "initial_state",
        "potential_config",
        "propagator_config",
        "fmm_config",
        "solver_config",
        "post_config",
        "dft_grid",
        "external_phases",
        "domain_rotations",
        "domain_weights",
        "rotations_deg",
        "mirrors_deg",
    }
    sim_kw = {k: kwargs.pop(k) for k in list(kwargs) if k in sim_keys}
    return Simulation(cluster, **sim_kw).stereographic_scan(**kwargs)


def energy_scan(
    cluster: Cluster, energies_eV: Optional[Sequence[float]] = None, **kwargs: Any
) -> SimulationResult:
    """Functional wrapper around Simulation(cluster).energy_scan(...)."""
    sim_keys = {
        "initial_state",
        "potential_config",
        "propagator_config",
        "fmm_config",
        "solver_config",
        "post_config",
        "dft_grid",
        "external_phases",
        "domain_rotations",
        "domain_weights",
        "rotations_deg",
        "mirrors_deg",
    }
    sim_kw = {k: kwargs.pop(k) for k in list(kwargs) if k in sim_keys}
    return Simulation(cluster, **sim_kw).energy_scan(energies_eV, **kwargs)


# ---------------------------------------------------------------------------
# Low-Level Extension & Hardware Telemetry Wrappers
# ---------------------------------------------------------------------------


def cpu_info() -> Dict[str, Any]:
    """Return host OpenMP / SIMD ISA capability dictionary."""
    return dict(_require_extension().cpu_info())


def gpu_info() -> Dict[str, Any]:
    """Return compiled CUDA capability & free/total VRAM dictionary."""
    return dict(_require_extension().gpu_info())


def trim_workspace_pool() -> None:
    """Free all cached CUDA workspace and pinned memory slabs (no-op on CPU-only builds)."""
    c_mod = _require_extension()
    if hasattr(c_mod, "trim_workspace_pool"):
        c_mod.trim_workspace_pool()


def backend_info() -> Dict[str, Any]:
    """Query compiled CPU SIMD ISA, thread count, CUDA availability, VRAM, and host RSS."""
    c_mod = _require_extension()
    if hasattr(c_mod, "backend_info"):
        return dict(c_mod.backend_info())
    return {**dict(c_mod.cpu_info()), **dict(c_mod.gpu_info())}


def selftest() -> Union[float, Dict[str, Any]]:
    """Run C++ math special-function self-test suite (Y_lm, h_l^(1), Wigner-d, Gaunt)."""
    res = _require_extension().math_special_selftest()
    return dict(res) if isinstance(res, dict) else float(res)


def math_special_selftest() -> Union[float, Dict[str, Any]]:
    """Alias matching `_korringa.math_special_selftest()`."""
    return selftest()


def parse_phagen(path: Union[str, Path], l_max_target: int = -1) -> Dict[str, Any]:
    """Parse PHAGEN `tmatrix.tl` via compiled `_korringa.parse_phagen`."""
    return dict(_require_extension().parse_phagen(str(path), int(l_max_target)))


def parse_edac(path: Union[str, Path], l_max_target: int = -1) -> Dict[str, Any]:
    """Parse EDAC `scatterer` phase file via compiled `_korringa.parse_edac`."""
    return dict(_require_extension().parse_edac(str(path), int(l_max_target)))


def parse_cube_dft(vtot_path: Union[str, Path], rho_path: Union[str, Path] = "") -> Dict[str, Any]:
    """Parse Gaussian `.cube` DFT potential (and optional density) via `_korringa.parse_cube_dft`."""
    return dict(_require_extension().parse_cube_dft(str(vtot_path), str(rho_path)))


def compute_potential(
    cluster: Cluster,
    initial_state: Optional[Union[Emitter, MolecularOrbital]] = None,
    potential_config: Optional[PotentialConfig] = None,
    dft_grid: Optional[DftGrid] = None,
) -> Dict[str, Any]:
    c_mod = _require_extension()
    pot = PotentialConfig(l_max=cluster.l_max) if potential_config is None else potential_config
    init_d = (
        initial_state.to_c_dict(screening=pot.emitter_screening)
        if isinstance(initial_state, MolecularOrbital)
        else (initial_state.to_c_dict() if initial_state is not None else cluster.emitter.to_c_dict())
    )
    return dict(
        c_mod.compute_potential(
            cluster.to_c_dict(), init_d, pot.to_c_dict(), None if dft_grid is None else dft_grid.to_c_dict()
        )
    )


def compute_phase_shifts(
    cluster: Cluster,
    pot_data: Dict[str, Any],
    energies_eV: Union[Sequence[float], np.ndarray],
    initial_state: Optional[Union[Emitter, MolecularOrbital]] = None,
    potential_config: Optional[PotentialConfig] = None,
) -> Dict[str, Any]:
    c_mod = _require_extension()
    pot = PotentialConfig(l_max=cluster.l_max) if potential_config is None else potential_config
    init_d = (
        initial_state.to_c_dict(screening=pot.emitter_screening)
        if isinstance(initial_state, MolecularOrbital)
        else (initial_state.to_c_dict() if initial_state is not None else cluster.emitter.to_c_dict())
    )
    e_arr = np.ascontiguousarray(energies_eV, dtype=np.float64)
    return dict(c_mod.compute_phase_shifts(cluster.to_c_dict(), pot_data, init_d, e_arr, pot.to_c_dict()))


def compute_tmatrix(
    phases: Dict[str, Any],
    cluster: Cluster,
    temperature_K: Optional[float] = None,
    thermal_enabled: bool = True,
    potential_config: Optional[PotentialConfig] = None,
) -> Dict[str, Any]:
    c_mod = _require_extension()
    pot = PotentialConfig(l_max=cluster.l_max) if potential_config is None else potential_config
    temp = cluster.temperature_K if temperature_K is None else float(temperature_K)
    return dict(
        c_mod.compute_tmatrix(
            phases, cluster.to_c_dict(), pot.to_c_dict(), float(temp), bool(thermal_enabled)
        )
    )


SOLVER_CATALOG: Dict[int, Dict[str, Any]] = {
    0: {
        "id": 0,
        "name": "auto",
        "enum": "Auto",
        "aliases": ["auto"],
        "category": "dispatcher",
        "best_regime": "General default (selects DenseLU <= 2500 DOF, else FGMRES_P3/P2 or CBS)",
        "memory_scaling": "adaptive",
    },
    1: {
        "id": 1,
        "name": "single_scattering",
        "enum": "SingleScattering",
        "aliases": ["ss", "single_scattering"],
        "category": "approximation",
        "best_regime": "0-iteration Born baseline / rapid screening",
        "memory_scaling": "O(N_dim * q)",
    },
    2: {
        "id": 2,
        "name": "dense_lu",
        "enum": "DenseLU",
        "aliases": ["lu", "dense_lu"],
        "category": "direct",
        "best_regime": "Small-to-medium dense systems (N_dim <= 2500), arbitrary spectral radius",
        "memory_scaling": "O(N_dim^2)",
    },
    3: {
        "id": 3,
        "name": "dense_lu_fp16",
        "enum": "DenseLU_FP16",
        "aliases": ["lu_fp16", "fp16", "dense_lu_fp16"],
        "category": "direct_mixed",
        "best_regime": "GPU FP16/Tensor-Core LU with FP64 iterative refinement",
        "memory_scaling": "O(N_dim^2) (half bytes on GPU)",
    },
    4: {
        "id": 4,
        "name": "fgmres_p3_ord2",
        "enum": "FGMRES_P3_Ord2",
        "aliases": ["p3_ord2", "fgmres_p3", "p3", "fgmres", "gmres"],
        "category": "krylov",
        "best_regime": "Large moderate-coupling clusters (rho < 0.85), RTR/ShellGEMM/FMM",
        "memory_scaling": "O(m * N_dim * q)",
    },
    5: {
        "id": 5,
        "name": "fgmres_p2_core",
        "enum": "FGMRES_P2_Core",
        "aliases": ["p2_core", "fgmres_p2", "p2"],
        "category": "krylov",
        "best_regime": "Strong multiple scattering (rho >= 0.85), exact coupled core block",
        "memory_scaling": "O(m * N_dim * q + k_core^2 * N_blk)",
    },
    6: {
        "id": 6,
        "name": "cbs",
        "enum": "CBS",
        "aliases": ["cbs", "born"],
        "category": "stationary",
        "best_regime": "Memory-constrained / GPU low-VRAM Optical-Theorem Convergent Born Series",
        "memory_scaling": "O(N_dim * q)",
    },
    7: {
        "id": 7,
        "name": "edgedp",
        "enum": "EdgeDP",
        "aliases": ["edgedp"],
        "category": "path_dp",
        "best_regime": "Rehr-Albers separable directed edge-state DP (detector amplitudes directly)",
        "memory_scaling": "O(N_edges * N_lambda * q)",
    },
    8: {
        "id": 8,
        "name": "sym_ldl",
        "enum": "SymLDL",
        "aliases": ["sym_ldl", "ldl"],
        "category": "direct_symmetric",
        "best_regime": "Large reciprocal dense systems with atom-aligned block pivots + S_b balancing + FP64 IR",
        "memory_scaling": "O(0.5 * N_dim^2)",
    },
    9: {
        "id": 9,
        "name": "cocg",
        "enum": "COCG",
        "aliases": ["cocg"],
        "category": "krylov_symmetric",
        "best_regime": "Short-recurrence complex-symmetric S_b (1 matvec/iter, 4 vectors, RTR/FMM)",
        "memory_scaling": "O(N_dim * q)",
    },
    10: {
        "id": 10,
        "name": "bicgstab_tree",
        "enum": "BiCGSTAB_Tree",
        "aliases": ["bicgstab_tree", "bicgstab"],
        "category": "krylov_tree",
        "best_regime": "Medium-to-large clusters (N = 50..300) at tol ~ 1e-3 with Prim MST preconditioner",
        "memory_scaling": "O(N_dim * q + N_atoms * n_ch^2)",
    },
    11: {
        "id": 11,
        "name": "fgmres_tree",
        "enum": "FGMRES_Tree",
        "aliases": ["fgmres_tree", "gmres_tree"],
        "category": "krylov_tree",
        "best_regime": "High-accuracy Prim MST block-tree preconditioned restarted FGMRES",
        "memory_scaling": "O(m * N_dim * q + N_atoms * n_ch^2)",
    },
    12: {
        "id": 12,
        "name": "fgmres_pmultigrid",
        "enum": "FGMRES_PMultigrid",
        "aliases": ["fgmres_pmultigrid", "pmultigrid", "pmg"],
        "category": "krylov_multigrid",
        "best_regime": "Resonance-aware coarse-l_max DSA / p-Multigrid FGMRES for stiff/low-KE MS",
        "memory_scaling": "O(m * N_dim * q + N_coarse^2)",
    },
    13: {
        "id": 13,
        "name": "outward_sweep",
        "enum": "OutwardSweep",
        "aliases": ["outward_sweep", "sweep"],
        "category": "stationary_sweep",
        "best_regime": "Outward geometry-grouped domain-block GS/SSOR sweep for layered/large clusters",
        "memory_scaling": "O(N_dim * q + g^2 * N_grp)",
    },
    14: {
        "id": 14,
        "name": "fgmres_sweep",
        "enum": "FGMRES_Sweep",
        "aliases": ["fgmres_sweep", "gmres_sweep"],
        "category": "krylov_sweep",
        "best_regime": "Outward domain-block sweep preconditioned restarted FGMRES",
        "memory_scaling": "O(m * N_dim * q + g^2 * N_grp)",
    },
    15: {
        "id": 15,
        "name": "renorm_series_omega",
        "enum": "RenormSeries_Omega",
        "aliases": ["renorm_series_omega", "omega_series", "renorm_omega"],
        "category": "series_renorm",
        "best_regime": "Arnoldi Ritz-hull optimal shift omega_opt renormalized Born series",
        "memory_scaling": "O(m_arnoldi * N_dim * q)",
    },
    16: {
        "id": 16,
        "name": "edgedp_dag",
        "enum": "EdgeDP_DAG",
        "aliases": ["edgedp_dag", "dag"],
        "category": "path_dp",
        "best_regime": "3D DAG nilpotent Edge-DP splitting (forward-GS or SGS along z/radial ordering)",
        "memory_scaling": "O(N_edges * N_lambda * q)",
    },
    17: {
        "id": 17,
        "name": "block_pcocr",
        "enum": "Block_PCOCR",
        "aliases": ["block_pcocr", "pcocr", "block_pcocr_pair2", "block_pcocr_pair4"],
        "category": "krylov_symmetric",
        "best_regime": "P_tilde-native (+m,-m) pair2/4 Block PCOCR (O(1) memory, zero restarts, strong low-KE)",
        "memory_scaling": "O(N_dim * b)",
    },
    18: {
        "id": 18,
        "name": "block_pcocr_startree",
        "enum": "Block_PCOCR_StarTree",
        "aliases": ["block_pcocr_startree", "pcocr_startree", "startree"],
        "category": "krylov_symmetric_tree",
        "best_regime": "StarRoot(Shell-1) symmetric LDL^T spanning-tree + Block PCOCR (RTR & FMM, low-KE)",
        "memory_scaling": "O(N_dim * b + N_atoms * n_ch^2)",
    },
    19: {
        "id": 19,
        "name": "tree_cheb4_rre",
        "enum": "Tree_Cheb4_RRE",
        "aliases": ["tree_cheb4_rre", "treecheb4rre", "tree_cheb_rre", "cheb4_rre"],
        "category": "krylov_tree_series",
        "best_regime": "Prim MST spanning tree + 4-node damped Chebyshev + RRE(12) (extreme low-KE rho > 1)",
        "memory_scaling": "O(N_dim * 13 + N_atoms * n_ch^2)",
    },
}


def list_solvers() -> List[Dict[str, Any]]:
    """Return metadata records for all 20 registered multiple-scattering solvers (0..19)."""
    return [dict(SOLVER_CATALOG[k]) for k in sorted(SOLVER_CATALOG)]


def _prepare_adjoint_inputs(
    cluster: Cluster,
    energies_eV: Union[float, Sequence[float], np.ndarray],
    theta_deg: Union[float, Sequence[float], np.ndarray],
    phi_deg: Union[float, Sequence[float], np.ndarray],
    *,
    initial_state: Optional[Union[Emitter, MolecularOrbital]],
    potential_config: Optional[PotentialConfig],
    propagator_config: Optional[PropagatorConfig],
    solver_config: Optional[SolverConfig],
    post_config: Optional[PostConfig],
    target_intensity: Optional[Union[Sequence[float], np.ndarray]],
    weights: Optional[Union[Sequence[float], np.ndarray]],
    tmat: Optional[Dict[str, Any]],
    external_phases: Optional[Any],
    dft_grid: Optional[DftGrid],
    energy_idx: int,
) -> Tuple[
    Any,
    Dict[str, Any],
    Dict[str, Any],
    Any,
    Dict[str, Any],
    SolverConfig,
    PropagatorConfig,
    PostConfig,
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[Dict[str, Any]],
    np.ndarray,
    np.ndarray,
]:
    c_mod = _require_extension()
    e_arr = np.atleast_1d(np.ascontiguousarray(energies_eV, dtype=np.float64)).ravel()
    th_arr = np.ascontiguousarray(theta_deg, dtype=np.float64).ravel()
    ph_arr = np.ascontiguousarray(phi_deg, dtype=np.float64).ravel()
    if th_arr.shape != ph_arr.shape:
        raise ValueError(f"theta_deg and phi_deg must have equal size, got {th_arr.size} vs {ph_arr.size}")

    pot = PotentialConfig(l_max=cluster.l_max) if potential_config is None else potential_config
    prop = PropagatorConfig() if propagator_config is None else propagator_config
    solv = SolverConfig() if solver_config is None else solver_config
    post = PostConfig() if post_config is None else post_config

    if isinstance(initial_state, MolecularOrbital):
        init_d = initial_state.to_c_dict(screening=pot.emitter_screening)
    elif isinstance(initial_state, Emitter):
        init_d = initial_state.to_c_dict()
        init_d.setdefault("screening", pot.emitter_screening)
    else:
        init_d = cluster.emitter.to_c_dict()
        if cluster.emitter.screening == "neutral":
            init_d["screening"] = pot.emitter_screening

    cl_dict = cluster.to_c_dict()
    dft_dict = None if dft_grid is None else dft_grid.to_c_dict()
    if tmat is None:
        ext_norm = io_legacy.normalize_external_phases(external_phases, cluster=cluster)
        if io_legacy.is_taris_result(external_phases) and (
            ext_norm is None
            or ext_norm["energies_ext_eV"].shape != e_arr.shape
            or not np.allclose(ext_norm["energies_ext_eV"], e_arr, rtol=0.0, atol=1e-8)
        ):
            ext_norm = io_legacy.load_taris_scattering_inputs(
                external_phases, cluster=cluster, target_energies_ext_eV=e_arr
            )
        if ext_norm is not None:
            phases = ext_norm
        else:
            pot_data = c_mod.compute_potential(cl_dict, init_d, pot.to_c_dict(), dft_dict)
            phases = c_mod.compute_phase_shifts(cl_dict, pot_data, init_d, e_arr, pot.to_c_dict())
        tmat_use = c_mod.compute_tmatrix(
            phases, cl_dict, pot.to_c_dict(), float(cluster.temperature_K), bool(solv.thermal_tmatrix)
        )
    else:
        tmat_use = tmat

    grid_dict = {"theta_ext_deg": th_arr, "phi_ext_deg": ph_arr}
    tgt_arr = (
        None if target_intensity is None else np.ascontiguousarray(target_intensity, dtype=np.float64).ravel()
    )
    w_arr = None if weights is None else np.ascontiguousarray(weights, dtype=np.float64).ravel()
    return (
        c_mod,
        cl_dict,
        init_d,
        tmat_use,
        grid_dict,
        solv,
        prop,
        post,
        tgt_arr,
        w_arr,
        dft_dict,
        th_arr,
        ph_arr,
    )


def _compute_adjoint_loss_and_dL_dI(
    c_mod: Any,
    cl_dict: Dict[str, Any],
    init_d: Dict[str, Any],
    tmat_use: Any,
    e_idx: int,
    grid_dict: Dict[str, Any],
    th_arr: np.ndarray,
    ph_arr: np.ndarray,
    solv: SolverConfig,
    prop: PropagatorConfig,
    post: PostConfig,
    dft_dict: Optional[Dict[str, Any]],
    tgt_arr: Optional[np.ndarray],
    *,
    loss_mode: str,
    vi: float,
    axis: str,
    x_axis: Optional[Union[Sequence[float], np.ndarray]],
    custom_dL_dI: Optional[Union[Sequence[float], np.ndarray]],
    dom_mats: Optional[np.ndarray],
    domain_average_after: bool,
) -> Tuple[Optional[float], Optional[np.ndarray]]:
    mode_tok = str(loss_mode).strip().lower()
    if mode_tok in ("auto", "l2"):
        if custom_dL_dI is None:
            return None, None
        return None, np.ascontiguousarray(custom_dL_dI, dtype=np.float64).ravel()

    if mode_tok not in ("pendry_rp", "poisson_nll"):
        raise ValueError(
            f"Unsupported loss_mode={loss_mode!r}; expected 'auto', 'pendry_rp', or 'poisson_nll'"
        )
    if custom_dL_dI is not None:
        raise ValueError("custom_dL_dI cannot be combined with loss_mode='pendry_rp' or 'poisson_nll'")
    if tgt_arr is None:
        raise ValueError(f"target_intensity is required when loss_mode={loss_mode!r}")

    kt_arr = np.asarray(
        tmat_use["k_tilde"] if isinstance(tmat_use, dict) else tmat_use.k_tilde,
        dtype=np.complex128,
    ).ravel()
    prop_fwd = PropagatorConfig(**{**asdict(prop), "mode": "pair_rtr", "enable_su2_taylor_cluster": False})
    plan = c_mod.build_rtr_plan(cl_dict, complex(kt_arr[e_idx]), prop_fwd.to_c_dict(), tmat_use, e_idx)

    solv_fwd = SolverConfig(**{**asdict(solv), "formulation": "forward"})
    post_fwd = PostConfig(**{**asdict(post), "store_detector_amps": True, "device": solv.device})
    solv_fwd_d = solv_fwd.to_c_dict()
    post_fwd_d = post_fwd.to_c_dict()

    coherent = bool(init_d.get("coherent_terms"))
    if coherent:
        em_list = [int(init_d["coherent_terms"][0]["atom_index"])]
        em_weights = [1.0]
    else:
        raw_ems = init_d.get("emitter_indices") or [int(cl_dict["emitter_index"])]
        em_list = [int(idx) for idx in raw_ems]
        raw_w = list(init_d.get("emitter_weights") or [])
        if len(raw_w) == len(em_list) and sum(float(w) for w in raw_w) > 0.0:
            w_tot = sum(float(w) for w in raw_w)
            em_weights = [float(w) / w_tot for w in raw_w]
        else:
            em_weights = [1.0 / len(em_list)] * len(em_list)

    atom_lmax_use = plan["atom_lmax"] if isinstance(plan, dict) else plan.atom_lmax
    atom_offset_use = plan["atom_offset"] if isinstance(plan, dict) else plan.atom_offset

    I_fwd = np.zeros(th_arr.size, dtype=np.float64)
    I0_fwd = np.zeros(th_arr.size, dtype=np.float64)
    for em_idx, ew in zip(em_list, em_weights):
        sol_res = c_mod.run_solver(cl_dict, init_d, tmat_use, e_idx, plan, solv_fwd_d, None, None, em_idx)
        c_tot = np.ascontiguousarray(sol_res["C_total"], dtype=np.complex128)
        c_dir_raw = sol_res.get("C_direct")
        c_dir = (
            None
            if c_dir_raw is None or np.asarray(c_dir_raw).size == 0
            else np.ascontiguousarray(c_dir_raw, dtype=np.complex128).ravel()
        )
        single_init = dict(init_d)
        if not coherent:
            single_init["emitter_indices"] = [int(em_idx)]
            single_init["emitter_weights"] = []
        pr = c_mod.run_post(
            cl_dict,
            single_init,
            tmat_use,
            e_idx,
            c_tot,
            grid_dict,
            post_fwd_d,
            atom_lmax_use,
            atom_offset_use,
            c_dir,
            dft_dict,
            False,
        )
        I_fwd += ew * np.asarray(pr["intensity"], dtype=np.float64).ravel()
        I0_fwd += ew * np.asarray(pr["intensity_direct"], dtype=np.float64).ravel()

    if domain_average_after and dom_mats is not None and dom_mats.shape[0] > 0:
        avg_pr = c_mod.apply_domain_average(
            grid_dict,
            {"intensity": I_fwd, "intensity_direct": I0_fwd, "chi": np.zeros_like(I_fwd)},
            dom_mats,
        )
        I_fwd = np.asarray(avg_pr["intensity"], dtype=np.float64).ravel()

    if mode_tok == "pendry_rp":
        if x_axis is not None:
            x_vals = np.ascontiguousarray(x_axis, dtype=np.float64).ravel()
        elif th_arr.size > 1 and np.ptp(th_arr) < 1e-9 and np.ptp(ph_arr) >= 1e-9:
            x_vals = ph_arr
        else:
            x_vals = th_arr
        loss_val, d_loss_dI = metrics.pendry_rp_with_grad(
            x_vals,
            I_fwd,
            tgt_arr,
            vi=vi,
            axis=axis,  # type: ignore[arg-type]
        )
    else:
        loss_val, d_loss_dI = metrics.poisson_nll_with_grad(I_fwd, tgt_arr)

    return float(loss_val), np.ascontiguousarray(d_loss_dI, dtype=np.float64).ravel()


def compute_adjoint_gradients(
    cluster: Cluster,
    energies_eV: Union[float, Sequence[float], np.ndarray],
    theta_deg: Union[float, Sequence[float], np.ndarray],
    phi_deg: Union[float, Sequence[float], np.ndarray],
    *,
    initial_state: Optional[Union[Emitter, MolecularOrbital]] = None,
    potential_config: Optional[PotentialConfig] = None,
    propagator_config: Optional[PropagatorConfig] = None,
    solver_config: Optional[SolverConfig] = None,
    post_config: Optional[PostConfig] = None,
    target_intensity: Optional[Union[Sequence[float], np.ndarray]] = None,
    weights: Optional[Union[Sequence[float], np.ndarray]] = None,
    tmat: Optional[Dict[str, Any]] = None,
    external_phases: Optional[Any] = None,
    dft_grid: Optional[DftGrid] = None,
    energy_idx: int = 0,
    loss_mode: str = "auto",
    vi: float = 4.0,
    axis: str = "angle",
    x_axis: Optional[Union[Sequence[float], np.ndarray]] = None,
    custom_dL_dI: Optional[Union[Sequence[float], np.ndarray]] = None,
    domain_rotations: Optional[Union[str, Sequence[Sequence[Sequence[float]]], np.ndarray]] = None,
    domain_average_after: bool = False,
) -> Dict[str, Any]:
    """Compute exact implicit-differentiation (adjoint) atomic-position gradients dL/dR_a.

    Supports ``loss_mode="auto"`` (weighted L2 / sum(I)), ``"pendry_rp"``, or
    ``"poisson_nll"``, arbitrary ``custom_dL_dI``, and incoherent domain averaging
    via ``domain_rotations`` + ``domain_average_after=True``.
    Returns a dict with ``grad_R`` (shape ``(N_atoms, 3)`` float64),
    ``intensity``, ``intensity_direct``, ``chi``, ``loss``, and ``timings``.
    """
    (
        c_mod,
        cl_dict,
        init_d,
        tmat_use,
        grid_dict,
        solv,
        prop,
        post,
        tgt_arr,
        w_arr,
        dft_dict,
        th_arr,
        ph_arr,
    ) = _prepare_adjoint_inputs(
        cluster,
        energies_eV,
        theta_deg,
        phi_deg,
        initial_state=initial_state,
        potential_config=potential_config,
        propagator_config=propagator_config,
        solver_config=solver_config,
        post_config=post_config,
        target_intensity=target_intensity,
        weights=weights,
        tmat=tmat,
        external_phases=external_phases,
        dft_grid=dft_grid,
        energy_idx=energy_idx,
    )
    e_idx = int(energy_idx)
    dom_mats = None if domain_rotations is None else _resolve_domain_matrices(domain_rotations, (), ())
    override_loss, custom_dl = _compute_adjoint_loss_and_dL_dI(
        c_mod,
        cl_dict,
        init_d,
        tmat_use,
        e_idx,
        grid_dict,
        th_arr,
        ph_arr,
        solv,
        prop,
        post,
        dft_dict,
        tgt_arr,
        loss_mode=loss_mode,
        vi=vi,
        axis=axis,
        x_axis=x_axis,
        custom_dL_dI=custom_dL_dI,
        dom_mats=dom_mats,
        domain_average_after=bool(domain_average_after),
    )
    out = dict(
        c_mod.compute_adjoint_gradients(
            cl_dict,
            init_d,
            tmat_use,
            e_idx,
            grid_dict,
            solv.to_c_dict(),
            prop.to_c_dict(),
            post.to_c_dict(),
            tgt_arr,
            w_arr,
            dft_grid=dft_dict,
            custom_dL_dI=custom_dl,
            domain_rotations=dom_mats,
            domain_average_after=bool(domain_average_after),
        )
    )
    if override_loss is not None:
        out["loss"] = float(override_loss)
    return out


def compute_parameter_gradients(
    cluster: Cluster,
    energies_eV: Union[float, Sequence[float], np.ndarray],
    theta_deg: Union[float, Sequence[float], np.ndarray],
    phi_deg: Union[float, Sequence[float], np.ndarray],
    *,
    initial_state: Optional[Union[Emitter, MolecularOrbital]] = None,
    potential_config: Optional[PotentialConfig] = None,
    propagator_config: Optional[PropagatorConfig] = None,
    solver_config: Optional[SolverConfig] = None,
    post_config: Optional[PostConfig] = None,
    target_intensity: Optional[Union[Sequence[float], np.ndarray]] = None,
    weights: Optional[Union[Sequence[float], np.ndarray]] = None,
    tmat: Optional[Dict[str, Any]] = None,
    external_phases: Optional[Any] = None,
    dft_grid: Optional[DftGrid] = None,
    energy_idx: int = 0,
    loss_mode: str = "auto",
    vi: float = 4.0,
    axis: str = "angle",
    x_axis: Optional[Union[Sequence[float], np.ndarray]] = None,
    custom_dL_dI: Optional[Union[Sequence[float], np.ndarray]] = None,
) -> Dict[str, Any]:
    """Compute exact adjoint gradients w.r.t. optical/thermal scalar parameters.

    Returns ``{loss, grad_V0, grad_imfp, grad_u2, grad_s02, intensity, intensity_direct, timings}``.
    """
    (
        c_mod,
        cl_dict,
        init_d,
        tmat_use,
        grid_dict,
        solv,
        prop,
        post,
        tgt_arr,
        w_arr,
        dft_dict,
        th_arr,
        ph_arr,
    ) = _prepare_adjoint_inputs(
        cluster,
        energies_eV,
        theta_deg,
        phi_deg,
        initial_state=initial_state,
        potential_config=potential_config,
        propagator_config=propagator_config,
        solver_config=solver_config,
        post_config=post_config,
        target_intensity=target_intensity,
        weights=weights,
        tmat=tmat,
        external_phases=external_phases,
        dft_grid=dft_grid,
        energy_idx=energy_idx,
    )
    e_idx = int(energy_idx)
    override_loss, custom_dl = _compute_adjoint_loss_and_dL_dI(
        c_mod,
        cl_dict,
        init_d,
        tmat_use,
        e_idx,
        grid_dict,
        th_arr,
        ph_arr,
        solv,
        prop,
        post,
        dft_dict,
        tgt_arr,
        loss_mode=loss_mode,
        vi=vi,
        axis=axis,
        x_axis=x_axis,
        custom_dL_dI=custom_dL_dI,
        dom_mats=None,
        domain_average_after=False,
    )
    out = dict(
        c_mod.compute_parameter_gradients(
            cl_dict,
            init_d,
            tmat_use,
            e_idx,
            grid_dict,
            solv.to_c_dict(),
            prop.to_c_dict(),
            post.to_c_dict(),
            tgt_arr,
            w_arr,
            dft_grid=dft_dict,
            custom_dL_dI=custom_dl,
        )
    )
    if override_loss is not None:
        out["loss"] = float(override_loss)
    return out


def compute_debye_u2_3d(
    mass_amu: float,
    debye_temp_K: float,
    temperature_K: float,
    include_zpm: bool = True,
) -> float:
    """Compute 3D isotropic Debye mean-square displacement <u^2>_3D in A^2."""
    return float(
        _require_extension().compute_debye_u2_3d(
            float(mass_amu), float(debye_temp_K), float(temperature_K), bool(include_zpm)
        )
    )


def compute_einstein_u2_3d(
    mass_amu: float,
    einstein_temp_K: float,
    temperature_K: float,
    include_zpm: bool = True,
) -> float:
    """Compute 3D isotropic Einstein harmonic oscillator <u^2>_3D in A^2."""
    return float(
        _require_extension().compute_einstein_u2_3d(
            float(mass_amu), float(einstein_temp_K), float(temperature_K), bool(include_zpm)
        )
    )


def compute_correlated_debye_msrd(
    R_A: float,
    mass_a_amu: float,
    mass_b_amu: float,
    debye_temp_K: float,
    temperature_K: float,
    rho_g_cm3: float = 0.0,
    include_zpm: bool = True,
) -> float:
    """Compute Beni & Platzman (1976) correlated bond MSRD sigma^2_CDW(R, T) in A^2."""
    return float(
        _require_extension().compute_correlated_debye_msrd(
            float(R_A),
            float(mass_a_amu),
            float(mass_b_amu),
            float(debye_temp_K),
            float(temperature_K),
            float(rho_g_cm3),
            bool(include_zpm),
        )
    )


def eval_smooth_barrier_1d(
    e_ext_eV: float,
    theta_ext_rad: float,
    v0_eV: float,
    v_mt0_eV: float = 0.0,
    post_config: Optional[PostConfig] = None,
    dft_grid: Optional[DftGrid] = None,
) -> Tuple[complex, complex]:
    """Evaluate 1D surface transmission/reflection amplitudes (t_bar, r_bar) via C++ post."""
    c_mod = _require_extension()
    pc = None if post_config is None else post_config.to_c_dict()
    dg = None if dft_grid is None else dft_grid.to_c_dict()
    t_bar, r_bar = c_mod.eval_smooth_barrier_1d(
        float(e_ext_eV), float(theta_ext_rad), float(v0_eV), float(v_mt0_eV), pc, dg
    )
    return complex(t_bar), complex(r_bar)


def from_taris(
    source: Any,
    *,
    cluster: Optional[Cluster] = None,
    core_level: Optional[str] = None,
    l_max: Optional[int] = None,
    v0_eV: Optional[float] = None,
    temperature_K: Optional[float] = None,
    spin_channel: str = "plus",
    target_energies_ext_eV: Optional[Sequence[float]] = None,
    imfp_A: Optional[Union[float, Sequence[float]]] = None,
    keep_device_ptrs: bool = False,
) -> Tuple[Cluster, Dict[str, Any]]:
    """Construct a ``(Cluster, PhaseShiftTable)`` pair from a Taris result, bundle, or export folder.

    Supports:
      - In-memory ``TarisResult`` (using ``source.cluster`` when ``cluster`` is None)
        or a 2-tuple ``(TarisCluster, TarisResult)``.
      - ``.npz`` bundle path (``taris.korringa_bundle/v1``) with embedded geometry.
      - Exported Taris directory (requires explicit ``cluster=...`` if geometry is absent).
    """

    def _resolve_core_for_taris(taris_cl: Any, taris_res: Any) -> Optional[str]:
        if core_level is not None:
            return str(core_level)
        em_idx = int(getattr(taris_cl, "absorber_index", 0))
        holes = getattr(taris_cl, "core_hole_labels", None)
        if holes is not None and 0 <= em_idx < len(holes) and holes[em_idx]:
            return str(holes[em_idx])
        lvl = getattr(taris_res, "level", None)
        if isinstance(lvl, str) and lvl.strip():
            return lvl.strip()
        return None

    if isinstance(source, tuple) and len(source) == 2:
        src_cluster, taris_obj = source
        pt = io_legacy.load_taris_scattering_inputs(
            taris_obj,
            cluster=cluster,
            v0_eV=v0_eV,
            imfp_A=imfp_A,
            target_energies_ext_eV=target_energies_ext_eV,
            l_max=l_max,
            spin_channel=spin_channel,
            keep_device_ptrs=keep_device_ptrs,
        )
        if cluster is not None:
            out_cluster = cluster
        elif isinstance(src_cluster, Cluster):
            out_cluster = src_cluster
        else:
            eff_v0 = float(v0_eV) if v0_eV is not None else float(pt.get("v0_eV", 10.0))
            eff_lmax = int(l_max) if l_max is not None else int(pt.get("l_max", 10))
            out_cluster = Cluster.from_taris(
                src_cluster,
                core_level=_resolve_core_for_taris(src_cluster, taris_obj),
                l_max=eff_lmax,
                V0_eV=eff_v0,
                temperature_K=temperature_K,
            )
        if pt["atom_to_type"].size != out_cluster.n_atoms:
            raise ValueError(
                f"Taris atom_to_proto length {pt['atom_to_type'].size} != cluster.n_atoms={out_cluster.n_atoms}"
            )
        return out_cluster, pt

    if io_legacy.is_taris_result(source):
        pt = io_legacy.load_taris_scattering_inputs(
            source,
            cluster=cluster,
            v0_eV=v0_eV,
            imfp_A=imfp_A,
            target_energies_ext_eV=target_energies_ext_eV,
            l_max=l_max,
            spin_channel=spin_channel,
            keep_device_ptrs=keep_device_ptrs,
        )
        if cluster is not None:
            out_cluster = cluster
        else:
            src_cluster = getattr(source, "cluster", None)
            if src_cluster is None:
                raise ValueError(
                    "In-memory TarisResult lacks '.cluster'; pass cluster=... or (taris_cluster, taris_result)."
                )
            if isinstance(src_cluster, Cluster):
                out_cluster = src_cluster
            else:
                eff_v0 = float(v0_eV) if v0_eV is not None else float(pt.get("v0_eV", 10.0))
                eff_lmax = int(l_max) if l_max is not None else int(pt.get("l_max", 10))
                out_cluster = Cluster.from_taris(
                    src_cluster,
                    core_level=_resolve_core_for_taris(src_cluster, source),
                    l_max=eff_lmax,
                    V0_eV=eff_v0,
                    temperature_K=temperature_K,
                )
        if pt["atom_to_type"].size != out_cluster.n_atoms:
            raise ValueError(
                f"Taris atom_to_proto length {pt['atom_to_type'].size} != cluster.n_atoms={out_cluster.n_atoms}"
            )
        return out_cluster, pt

    if isinstance(source, (str, Path)):
        src_path = Path(source)
        if src_path.is_file() and src_path.suffix.lower() == ".npz":
            pt = io_legacy.load_taris_bundle(
                src_path,
                cluster=cluster,
                v0_eV=v0_eV,
                imfp_A=imfp_A,
                target_energies_ext_eV=target_energies_ext_eV,
                l_max=l_max,
                spin_channel=spin_channel,
            )
            if keep_device_ptrs:
                pt["taris_device_ptrs"] = None
            if cluster is not None:
                out_cluster = cluster
            else:
                if "positions_angstrom" not in pt or "symbols" not in pt:
                    raise ValueError(
                        "Taris .npz bundle lacks 'positions_angstrom'/'symbols'; pass cluster=... explicitly."
                    )
                pos = np.asarray(pt["positions_angstrom"], dtype=np.float64)
                syms = list(pt["symbols"])
                em_idx = int(pt.get("absorber_index", 0))
                z_surf_val = pt.get("z_surf_angstrom")
                raw_temp = pt.get("temperature_K")
                temp_val = (
                    float(temperature_K)
                    if temperature_K is not None
                    else (0.0 if raw_temp is None else float(raw_temp))
                )
                raw_debye = pt.get("debye_temp_K")
                debye_val = (
                    float(raw_debye)
                    if (raw_debye is not None and math.isfinite(float(raw_debye)) and float(raw_debye) > 0.0)
                    else None
                )
                eff_v0 = float(v0_eV) if v0_eV is not None else float(pt.get("v0_eV", 10.0))
                eff_lmax = int(l_max) if l_max is not None else int(pt.get("l_max", 10))
                if core_level is not None:
                    eff_core = str(core_level)
                elif isinstance(pt.get("level"), str) and str(pt["level"]).strip():
                    eff_core = str(pt["level"]).strip()
                else:
                    eff_core = "1s"
                meta = dict(pt.get("metadata", {}))
                out_cluster = Cluster(
                    positions=pos,
                    symbols=syms,
                    emitter_index=em_idx,
                    l_max=eff_lmax,
                    z_surf=z_surf_val,
                    V0_eV=eff_v0,
                    temperature_K=temp_val,
                    core_level=eff_core,
                    metadata=meta,
                    debye_temp_K=debye_val,
                )
            if pt["atom_to_type"].size != out_cluster.n_atoms:
                raise ValueError(
                    f"Taris bundle atom_to_proto length {pt['atom_to_type'].size} != cluster.n_atoms={out_cluster.n_atoms}"
                )
            return out_cluster, pt

        if src_path.is_dir():
            if cluster is None:
                raise ValueError(
                    f"Exported Taris directory {str(src_path)!r} lacks complete cluster geometry; "
                    "pass cluster=... explicitly to korringa.from_taris()."
                )
            pt = io_legacy.load_taris_scattering_inputs(
                src_path,
                cluster=cluster,
                v0_eV=v0_eV,
                imfp_A=imfp_A,
                target_energies_ext_eV=target_energies_ext_eV,
                l_max=l_max,
                spin_channel=spin_channel,
                keep_device_ptrs=keep_device_ptrs,
            )
            if pt["atom_to_type"].size != cluster.n_atoms:
                raise ValueError(
                    f"Taris atom_to_proto length {pt['atom_to_type'].size} != cluster.n_atoms={cluster.n_atoms}"
                )
            return cluster, pt

        raise FileNotFoundError(f"Taris source path not found: {src_path}")

    raise TypeError(
        "source must be a TarisResult, (TarisCluster, TarisResult) tuple, .npz bundle path, or Taris export folder"
    )


from .io_legacy import (  # noqa: E402
    build_phase_table_from_tmatrix,
    delta_l_to_tmatrix,
    extract_taris_device_view,
    korringa_cluster_to_taris,
    load_edac_scattering_inputs,
    load_mscd_scattering_inputs,
    load_phagen_scattering_inputs,
    load_taris_scattering_inputs,
    taris_cluster_to_korringa,
    tmatrix_to_delta_l,
)
from .thermal_mc import (  # noqa: E402
    MonteCarloThermalConfig,
    MonteCarloThermalResult,
    run_mc_frozen_phonon,
    sample_atomic_displacements,
)

__all__ = [
    "__version__",
    "version",
    "is_compiled",
    "cpu_info",
    "gpu_info",
    "trim_workspace_pool",
    "backend_info",
    "selftest",
    "math_special_selftest",
    "parse_phagen",
    "parse_edac",
    "parse_cube_dft",
    "compute_potential",
    "compute_phase_shifts",
    "compute_tmatrix",
    "compute_adjoint_gradients",
    "compute_parameter_gradients",
    "pendry_rp_with_grad",
    "poisson_nll_with_grad",
    "SOLVER_CATALOG",
    "list_solvers",
    "tmatrix_to_delta_l",
    "delta_l_to_tmatrix",
    "build_phase_table_from_tmatrix",
    "load_mscd_scattering_inputs",
    "load_edac_scattering_inputs",
    "load_phagen_scattering_inputs",
    "load_taris_scattering_inputs",
    "extract_taris_device_view",
    "from_taris",
    "taris_cluster_to_korringa",
    "korringa_cluster_to_taris",
    "compute_debye_u2_3d",
    "compute_einstein_u2_3d",
    "compute_correlated_debye_msrd",
    "eval_smooth_barrier_1d",
    # Cache & Dirty Flags & ASE
    "DIRTY_NONE",
    "DIRTY_POSITIONS",
    "DIRTY_TMATRIX",
    "DIRTY_PROPAGATOR",
    "DIRTY_ALL",
    "BasisMeta",
    "SingleSiteT",
    "KorringaCache",
    "KorringaASECalculator",
    # Thermal Monte Carlo Frozen-Phonon
    "MonteCarloThermalConfig",
    "MonteCarloThermalResult",
    "sample_atomic_displacements",
    "run_mc_frozen_phonon",
    # Configs & results
    "KorringaConfig",
    "PotentialConfig",
    "PropagatorConfig",
    "FmmConfig",
    "SolverConfig",
    "PostConfig",
    "ErrorCertificate",
    "SimulationResult",
    "Simulation",
    "Propagator",
    "build_propagator",
    "simulate",
    "polar_scan",
    "stereographic_scan",
    "energy_scan",
    # Crystal / Structure / Cluster
    "Species",
    "Emitter",
    "EmitterGroup",
    "Cluster",
    "Structure",
    "element_info",
    "parse_core_level",
    "build_surface_cluster",
    "cu_111",
    "cu_001",
    "ag_111",
    "w_110",
    "si_001",
    "mgo_001",
    "expand_domain_angles",
    "average_domains",
    # Slab / IMFP / Domains
    "SlabDimensions",
    "SlabConvergenceStep",
    "SlabConvergenceResult",
    "tpp2m_imfp_A",
    "recommend_cluster_dimensions",
    "discover_depth_emitters",
    "SlabCarver",
    "carve_slab",
    "check_slab_convergence",
    "run_multilayer_slab",
    "run_molecule_mfpad",
    "symmetry_rotations_from_rotations_mirrors",
    "symmetry_rotations_c3v",
    "symmetry_rotations_c4v",
    "symmetry_rotations_c2v",
    "symmetry_rotations_si001_2x1",
    "domain_matrices",
    "apply_domain_average_python",
    # Orbitals & DFT I/O
    "OrbitalTerm",
    "MolecularOrbital",
    "DftGrid",
    "read_cube",
    "read_vasp_locpot",
    "build_synthetic_dft_slab",
    "write_cube_file",
    # Inverse Structure & Electronic Fitting
    "FitParameter",
    "FitParameterTree",
    "FitConfig",
    "FitResult",
    "wavelength_step_cap_A",
    "pendry_n_idp",
    "run_hybrid_fit",
    "fit_structure",
    # Submodules
    "fit",
    "io_legacy",
    "metrics",
    # v0.5.0 Physics-native workflow, 5-card ledger & surface symmetry
    "Sample",
    "Probe",
    "Engine",
    "Capture",
    "KorringaReport",
    "build_report",
    "run_workflow",
    "detect_surface_point_group",
    "CitationSet",
    "get_bibtex",
    # Verification contracts, algebraic beamlines & verified scan operators
    "verify",
    "UnpolarizedBeam",
    "FixedLinearPol",
    "GoniometerLinearPol",
    "CircularBeam",
    "Beamline",
    "AttenuationOwner",
    "ExperimentSpec",
    "ClusterCertificate",
    "VerifiedCluster",
    "verify_cluster",
    "guard_external_attenuation",
    "verify_phase_export",
    "shift_energy_padded",
    "select_polar_ring",
    "extract_measured_sector",
    "PanelAudit",
    "audit_panel_metrics",
    "render_curves_all",
    # Unified Korringa + Taris Job DSL
    "Job",
    "StructureSpec",
    "PotentialSpec",
    "ProbeSpec",
    # Pure-import visualization & FAIR I/O submodules/helpers
    "viz",
    "viz_studio",
    "render_cluster_figure",
    "io",
    "save_result_hdf5",
    "load_result_hdf5",
    "build_nomad_archive",
    "bundle_nomad_zip",
    # Native MLIP physics priors (pure NumPy top-level)
    "mlip",
    "MLIPConfig",
    "MLIPEval",
    "MLIPPrior",
    "load_mlip_calculator",
]


from .citations import CitationSet, get_bibtex  # noqa: E402


def detect_surface_point_group(
    cluster: "Cluster",
    emitter_atom_idx: Optional[int] = None,
    tol_A: float = 1e-4,
) -> Dict[str, Any]:
    """Detect exact surface point-group symmetry (``C6v``..``C1``) centered on the emitter."""
    c_mod = _require_extension()
    em = int(cluster.emitter_index if emitter_atom_idx is None else emitter_atom_idx)
    return dict(c_mod.detect_surface_point_group(cluster.to_c_dict(), em, float(tol_A)))


from .report import KorringaReport  # noqa: E402
from .exafs import (  # noqa: E402
    ExafsResult,
    compute_k_edge_exafs,
)
from .workflow import (  # noqa: E402
    Capture,
    Engine,
    Probe,
    Sample,
    build_report,
    run_workflow,
)
from . import verify  # noqa: E402
from .verify import (  # noqa: E402
    AttenuationOwner,
    Beamline,
    CircularBeam,
    ClusterCertificate,
    ExperimentSpec,
    FixedLinearPol,
    GoniometerLinearPol,
    PanelAudit,
    UnpolarizedBeam,
    VerifiedCluster,
    audit_panel_metrics,
    extract_measured_sector,
    guard_external_attenuation,
    render_curves_all,
    select_polar_ring,
    shift_energy_padded,
    verify_cluster,
    verify_phase_export,
)
from .dsl import (  # noqa: E402
    Job,
    PotentialSpec,
    ProbeSpec,
    StructureSpec,
)
from . import io, viz, viz_studio  # noqa: E402
from .viz_studio import render_cluster_figure  # noqa: E402
from .io import (  # noqa: E402
    build_nomad_archive,
    bundle_nomad_zip,
    load_result_hdf5,
    save_result_hdf5,
)
from . import mlip  # noqa: E402
from .mlip import (  # noqa: E402
    MLIPConfig,
    MLIPEval,
    MLIPPrior,
    load_mlip_calculator,
)
