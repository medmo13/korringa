"""First-principles physical & scripting verification contracts for `korringa`.

Prevents silent benchmark and simulation mistakes by making illegal physical states
unrepresentable and failing loudly (< 5 ms) on geometric, attenuation, phase-export,
energy-shift, angular-selection, and plotting bugs.

Design principles:
  1. Algebraic beamline sum types (``UnpolarizedBeam``, ``FixedLinearPol``,
     ``GoniometerLinearPol``, ``CircularBeam``) so ignored parameters raise ``TypeError``
     instead of silently changing polarization geometry.
  2. Single-source declarative ``ExperimentSpec`` records carrying provenance (DOI,
     source input file, reference code) and a deterministic SHA-256 content hash.
  3. Constructive ``VerifiedCluster`` certificates enforcing non-overlapping atoms,
     emitter coordination number / bond-length ranges, ``z_surf >= z_em``, single-owner
     IMFP attenuation (no double-counting ``exp(-d / (lambda cos theta))``), and complete
     site-specific ``atom_to_type`` phase-shift exports:
       - F. J. Garcia de Abajo, M. A. Van Hove, and C. S. Fadley,
         Phys. Rev. B 63, 075404 (2001).
       - S. Tanuma, C. J. Powell, and D. R. Penn, Surf. Interface Anal. 21, 165 (1994).
       - B. Cordero et al., Dalton Trans., 2832 (2008) [covalent radii].
  4. Verified post-processing operators banning silent ``np.argmax`` ties, unpadded
     ``np.interp`` edge clamping, hidden ``elif`` reference curves, and ``> 30%`` empty
     NaN spans on 1D cuts.

Runtime dependencies: strictly Python >=3.11 stdlib + NumPy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .config import PostConfig
from .crystal import Cluster


# ---------------------------------------------------------------------------
# Covalent radii (Angstrom; Cordero et al., Dalton Trans. 2008, 2832)
# ---------------------------------------------------------------------------

_COVALENT_RADII_A: Dict[str, float] = {
    "X": 0.0,
    "H": 0.31,
    "He": 0.28,
    "Li": 1.28,
    "Be": 0.96,
    "B": 0.84,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "Ne": 0.58,
    "Na": 1.66,
    "Mg": 1.41,
    "Al": 1.21,
    "Si": 1.11,
    "P": 1.07,
    "S": 1.05,
    "Cl": 1.02,
    "Ar": 1.06,
    "K": 2.03,
    "Ca": 1.76,
    "Sc": 1.70,
    "Ti": 1.60,
    "V": 1.53,
    "Cr": 1.39,
    "Mn": 1.39,
    "Fe": 1.32,
    "Co": 1.26,
    "Ni": 1.24,
    "Cu": 1.32,
    "Zn": 1.22,
    "Ga": 1.22,
    "Ge": 1.20,
    "As": 1.19,
    "Se": 1.20,
    "Br": 1.20,
    "Kr": 1.16,
    "Rb": 2.20,
    "Sr": 1.95,
    "Y": 1.90,
    "Zr": 1.75,
    "Nb": 1.64,
    "Mo": 1.54,
    "Ru": 1.46,
    "Rh": 1.42,
    "Pd": 1.39,
    "Ag": 1.45,
    "Cd": 1.44,
    "In": 1.42,
    "Sn": 1.39,
    "Sb": 1.39,
    "Te": 1.38,
    "I": 1.39,
    "Xe": 1.40,
    "Cs": 2.44,
    "Ba": 2.15,
    "La": 2.07,
    "Ce": 2.04,
    "Pr": 2.03,
    "Nd": 2.01,
    "Pm": 1.99,
    "Sm": 1.98,
    "Eu": 1.98,
    "Gd": 1.96,
    "Tb": 1.94,
    "Dy": 1.92,
    "Ho": 1.92,
    "Er": 1.89,
    "Tm": 1.90,
    "Yb": 1.87,
    "Lu": 1.87,
    "Hf": 1.75,
    "Ta": 1.70,
    "W": 1.62,
    "Re": 1.51,
    "Os": 1.44,
    "Ir": 1.41,
    "Pt": 1.36,
    "Au": 1.36,
    "Hg": 1.32,
    "Pb": 1.46,
    "Bi": 1.48,
    "Th": 2.06,
    "U": 1.96,
}


def _covalent_radius_A(symbol: str) -> float:
    return float(_COVALENT_RADII_A.get(symbol, 1.30))


# ---------------------------------------------------------------------------
# Layer 1: Algebraic Beamline Sum Types (illegal states unrepresentable)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UnpolarizedBeam:
    """Unpolarized photon source (e.g. Mg K-alpha / Al K-alpha lab tube)."""

    light_theta_deg: float
    light_phi_deg: float = 0.0
    fixed_crystal: bool = False

    def to_post_config(self, **overrides: Any) -> PostConfig:
        kw: Dict[str, Any] = {
            "pol_mode": "unpolarized",
            "pol_theta_deg": 0.0,
            "pol_phi_deg": 0.0,
            "light_theta_deg": float(self.light_theta_deg),
            "light_phi_deg": float(self.light_phi_deg),
            "fixed_crystal": bool(self.fixed_crystal),
            "apply_snell_jacobian": False,
        }
        kw.update(overrides)
        return PostConfig(**kw)


@dataclass(frozen=True)
class FixedLinearPol:
    """Linear polarization fixed in the crystal frame.

    Intentionally omits ``light_theta_deg`` so passing an ignored incidence angle
    raises ``TypeError`` at construction time.
    """

    pol_theta_deg: float
    pol_phi_deg: float = 0.0
    fixed_crystal: bool = True

    def to_post_config(self, **overrides: Any) -> PostConfig:
        kw: Dict[str, Any] = {
            "pol_mode": "fixed_linear",
            "pol_theta_deg": float(self.pol_theta_deg),
            "pol_phi_deg": float(self.pol_phi_deg),
            "light_theta_deg": 0.0,
            "light_phi_deg": 0.0,
            "fixed_crystal": bool(self.fixed_crystal),
            "apply_snell_jacobian": False,
        }
        kw.update(overrides)
        return PostConfig(**kw)


@dataclass(frozen=True)
class GoniometerLinearPol:
    """Rotating-sample linear p-polarization with fixed beam-to-analyzer geometry.

    Always sets ``fixed_crystal=False``. Use :meth:`from_edac_beta` to match
    ``EDAC``'s ``movable cluster`` + ``beta`` sign convention directly.
    """

    light_theta_deg: float
    light_phi_deg: float = 0.0

    @classmethod
    def from_edac_beta(cls, beta_deg: float, light_phi_deg: float = 0.0) -> "GoniometerLinearPol":
        return cls(light_theta_deg=-float(beta_deg), light_phi_deg=float(light_phi_deg))

    def to_post_config(self, **overrides: Any) -> PostConfig:
        kw: Dict[str, Any] = {
            "pol_mode": "goniometer_linear",
            "pol_theta_deg": 0.0,
            "pol_phi_deg": 0.0,
            "light_theta_deg": float(self.light_theta_deg),
            "light_phi_deg": float(self.light_phi_deg),
            "fixed_crystal": False,
            "apply_snell_jacobian": False,
        }
        kw.update(overrides)
        return PostConfig(**kw)


@dataclass(frozen=True)
class CircularBeam:
    """Circularly polarized photon source (``helicity = +1`` RCP or ``-1`` LCP)."""

    helicity: int
    light_theta_deg: float = 0.0
    light_phi_deg: float = 0.0
    fixed_crystal: bool = True

    def __post_init__(self) -> None:
        if self.helicity not in (-1, +1):
            raise ValueError(f"CircularBeam helicity must be +1 (RCP) or -1 (LCP), got {self.helicity!r}")

    def to_post_config(self, **overrides: Any) -> PostConfig:
        mode = "rcp" if self.helicity == +1 else "lcp"
        kw: Dict[str, Any] = {
            "pol_mode": mode,
            "pol_theta_deg": 0.0,
            "pol_phi_deg": 0.0,
            "light_theta_deg": float(self.light_theta_deg),
            "light_phi_deg": float(self.light_phi_deg),
            "fixed_crystal": bool(self.fixed_crystal),
            "apply_snell_jacobian": False,
        }
        kw.update(overrides)
        return PostConfig(**kw)


Beamline = Union[UnpolarizedBeam, FixedLinearPol, GoniometerLinearPol, CircularBeam]


# ---------------------------------------------------------------------------
# Layer 2: Single-Source Attenuation Ownership & Declarative ExperimentSpec
# ---------------------------------------------------------------------------


class AttenuationOwner(str, Enum):
    """Declares which layer applies ``exp(-(z_surf - z_em) / (IMFP cos theta_int))``."""

    ENGINE_INTERNAL = "engine_internal"
    EXTERNAL_POST = "external_post"


@dataclass(frozen=True)
class ExperimentSpec:
    """Single-source immutable specification for a benchmark or production experiment."""

    name: str
    doi: str
    source_file: str
    reference_code: str
    core_level: str
    V0_eV: float
    temperature_K: float
    beamline: Beamline
    debye_overrides: Tuple[Tuple[str, float], ...] = ()
    domains_deg: Tuple[float, ...] = (0.0,)
    expected_cn: Optional[int] = None
    expected_nn_range_A: Optional[Tuple[float, float]] = None
    attenuation_owner: AttenuationOwner = AttenuationOwner.ENGINE_INTERNAL
    notes: str = ""

    def debye_dict(self) -> Dict[str, float]:
        return {str(k): float(v) for k, v in self.debye_overrides}

    def content_hash(self) -> str:
        payload = {
            "name": self.name,
            "doi": self.doi,
            "source_file": self.source_file,
            "reference_code": self.reference_code,
            "core_level": self.core_level,
            "V0_eV": self.V0_eV,
            "temperature_K": self.temperature_K,
            "beamline_type": type(self.beamline).__name__,
            "beamline": asdict(self.beamline),
            "debye_overrides": list(self.debye_overrides),
            "domains_deg": list(self.domains_deg),
            "expected_cn": self.expected_cn,
            "expected_nn_range_A": list(self.expected_nn_range_A) if self.expected_nn_range_A else None,
            "attenuation_owner": self.attenuation_owner.value,
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Layer 3: VerifiedCluster & Geometric / Phase-Export Certificates
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClusterCertificate:
    """Immutable geometric and physical audit certificate for a ``korringa.Cluster``."""

    n_atoms: int
    emitter_index: int
    emitter_symbol: str
    emitter_cn: int
    emitter_nn_min_A: Optional[float]
    emitter_nn_max_A: Optional[float]
    min_pair_dist_A: float
    min_pair_ratio: float
    depth_A: float
    attenuation_owner: AttenuationOwner
    rotational_order: int
    domains_deg: Tuple[float, ...]
    checks_passed: Tuple[str, ...]
    warnings: Tuple[str, ...] = ()

    def summary(self) -> str:
        nn_str = (
            f"[{self.emitter_nn_min_A:.3f}, {self.emitter_nn_max_A:.3f}] A"
            if self.emitter_nn_min_A is not None and self.emitter_nn_max_A is not None
            else "none"
        )
        ratio_str = (
            f"{self.min_pair_ratio:.2f}" if self.n_atoms > 1 and math.isfinite(self.min_pair_ratio) else "n/a"
        )
        return (
            f"VerifiedCluster(N={self.n_atoms}, em={self.emitter_symbol}[{self.emitter_index}], "
            f"CN={self.emitter_cn}, d_nn={nn_str}, depth={self.depth_A:.3f} A, "
            f"C{self.rotational_order}, atten={self.attenuation_owner.value}, "
            f"min_ratio={ratio_str})"
        )


@dataclass(frozen=True)
class VerifiedCluster:
    """A ``korringa.Cluster`` paired with its verified :class:`ClusterCertificate`."""

    cluster: Cluster
    certificate: ClusterCertificate

    def summary(self) -> str:
        return self.certificate.summary()

    def render_preview(
        self,
        out_png: Union[str, Path],
        *,
        width: int = 640,
        height: int = 480,
        elev_deg: float = 24.0,
        azim_deg: float = 38.0,
        backend: str = "studio",
        title: Optional[str] = None,
        dpi: int = 220,
    ) -> Path:
        """Render a publication-grade 3-panel Matplotlib studio preview (or pure-NumPy fallback).

        Parameters
        ----------
        backend:
            ``"studio"`` (default) uses :func:`korringa.viz_studio.render_cluster_figure`
            with automatic fallback to pure-NumPy ``korringa.viz.render_cluster_rgb`` if
            ``matplotlib`` is unavailable; ``"numpy"`` forces the pure-NumPy ray-caster.
        """
        if backend not in ("studio", "numpy"):
            raise ValueError(f"Unknown preview backend {backend!r}; expected 'studio' or 'numpy'.")
        out_p = Path(out_png)
        if backend == "studio":
            try:
                from . import viz_studio

                return viz_studio.render_cluster_figure(
                    self,
                    out_p,
                    title=title,
                    certificate=self.certificate,
                    elev_deg=elev_deg,
                    azim_deg=azim_deg,
                    dpi=dpi,
                )
            except ImportError:
                if out_p.suffix.lower() in (".pdf", ".svg"):
                    raise
        from . import viz

        rgb = viz.render_cluster_rgb(
            self.cluster,
            width=width,
            height=height,
            elev_deg=elev_deg,
            azim_deg=azim_deg,
        )
        return viz.save_png(rgb, out_p)


def _detect_rotational_order(pos_rel: np.ndarray, syms: Sequence[str], tol_A: float = 0.08) -> int:
    """Detect highest rotational order ``n in (6, 4, 3, 2, 1)`` around emitter z-axis."""
    if pos_rel.shape[0] <= 1:
        return 1
    for order in (6, 4, 3, 2):
        ang = 2.0 * math.pi / order
        c, s = math.cos(ang), math.sin(ang)
        ok = True
        for i in range(pos_rel.shape[0]):
            x, y, z = pos_rel[i]
            xr = c * x - s * y
            yr = s * x + c * y
            # Fast matching check with same species
            sym_i = syms[i]
            found = False
            for j in range(pos_rel.shape[0]):
                if syms[j] != sym_i:
                    continue
                if (
                    abs(pos_rel[j, 0] - xr) <= tol_A
                    and abs(pos_rel[j, 1] - yr) <= tol_A
                    and abs(pos_rel[j, 2] - z) <= tol_A
                ):
                    found = True
                    break
            if not found:
                ok = False
                break
        if ok:
            return order
    return 1


def verify_cluster(
    cluster: Cluster,
    *,
    expected_cn: Optional[int] = None,
    expected_nn_range_A: Optional[Tuple[float, float]] = None,
    nn_cutoff_A: float = 3.2,
    min_bond_factor: float = 0.70,
    allow_above_surface: bool = False,
    attenuation_owner: AttenuationOwner = AttenuationOwner.ENGINE_INTERNAL,
    domains_deg: Sequence[float] = (0.0,),
    unsafe_skip_checks: bool = False,
) -> VerifiedCluster:
    """Verify geometric, coordination, attenuation, and symmetry invariants of a cluster.

    Raises ``ValueError`` loudly on any violated invariant unless ``unsafe_skip_checks=True``
    (in which case violations are recorded in ``certificate.warnings``).
    """
    pos = np.asarray(cluster.positions, dtype=np.float64)
    syms = list(cluster.symbols)
    n_at = int(pos.shape[0])
    issues: List[str] = []
    passed: List[str] = []

    if n_at < 1 or pos.shape != (n_at, 3):
        raise ValueError(f"Cluster positions must have shape (N, 3) with N >= 1, got {pos.shape}")
    em_idx = int(cluster.emitter_index)
    if not (0 <= em_idx < n_at):
        raise ValueError(f"emitter_index={em_idx} out of range [0, {n_at})")
    if len(syms) != n_at:
        raise ValueError(f"len(symbols)={len(syms)} does not match n_atoms={n_at}")
    all_finite = bool(np.all(np.isfinite(pos)))
    if not all_finite:
        issues.append("Non-finite coordinates (NaN/Inf) found in cluster positions.")
    else:
        passed.append("finite_and_bounds")

    # Exclude Voronoi empty spheres (Z=0 / 'X') from physical overlap & CN checks
    z_raw = getattr(cluster, "z_atomic", None)
    if z_raw is not None and len(z_raw) == n_at:
        real_mask = np.asarray(z_raw, dtype=np.int32) > 0
    else:
        real_mask = np.array([s.strip().upper() not in ("X", "ES", "EMPTY") for s in syms], dtype=bool)
    real_idx = np.where(real_mask)[0]

    # Pairwise overlap check on real atoms only
    min_dist = float("inf")
    min_ratio = float("inf")
    worst_pair: Optional[Tuple[int, int]] = None
    if all_finite and real_idx.size > 1:
        pr = pos[real_idx]
        diff = pr[:, None, :] - pr[None, :, :]
        dist_mat = np.linalg.norm(diff, axis=-1)
        radii = np.array([_covalent_radius_A(syms[int(k)]) for k in real_idx], dtype=np.float64)
        rc_sum = radii[:, None] + radii[None, :]
        mask = ~np.eye(real_idx.size, dtype=bool)
        ratio_mat = np.where(mask, dist_mat / np.maximum(rc_sum, 1e-6), float("inf"))
        ia, ja = np.unravel_index(int(np.argmin(ratio_mat)), ratio_mat.shape)
        i_w, j_w = int(real_idx[ia]), int(real_idx[ja])
        min_ratio = float(ratio_mat[ia, ja])
        min_dist = float(dist_mat[ia, ja])
        worst_pair = (i_w, j_w)
        if not math.isfinite(min_ratio) or min_ratio < float(min_bond_factor):
            issues.append(
                f"Atomic overlap detected: pair ({i_w}:{syms[i_w]}, {j_w}:{syms[j_w]}) "
                f"d={min_dist:.3f} A ({min_ratio:.2f}x covalent sum < {min_bond_factor:.2f}x)."
            )
        else:
            passed.append("no_atomic_overlap")

    # Emitter nearest-neighbor coordination and bond lengths (real atoms only)
    pos_rel = pos - pos[em_idx : em_idx + 1, :]
    d_em = np.linalg.norm(pos_rel, axis=1)
    nn_mask = real_mask & (d_em > 1e-6) & (d_em <= float(nn_cutoff_A)) & np.isfinite(d_em)
    nn_dists = np.sort(d_em[nn_mask])
    em_cn = int(nn_dists.size)
    nn_min = float(nn_dists[0]) if em_cn > 0 else None
    nn_max = float(nn_dists[-1]) if em_cn > 0 else None
    if expected_cn is not None and em_cn != int(expected_cn):
        issues.append(
            f"Emitter coordination mismatch: got CN={em_cn} within {nn_cutoff_A:.2f} A, "
            f"expected CN={int(expected_cn)}."
        )
    elif expected_cn is not None:
        passed.append(f"emitter_cn={em_cn}")
    if expected_nn_range_A is not None:
        lo_A, hi_A = float(expected_nn_range_A[0]), float(expected_nn_range_A[1])
        if em_cn == 0 or nn_min is None or nn_max is None or nn_min < lo_A or nn_max > hi_A:
            issues.append(
                f"Emitter bond-length range [{nn_min}, {nn_max}] A outside expected [{lo_A:.3f}, {hi_A:.3f}] A."
            )
        else:
            passed.append("emitter_nn_range")

    # Surface depth / attenuation ownership check (handle z_surf=None cleanly)
    z_surf_raw = getattr(cluster, "z_surf", None)
    depth_A = (float(z_surf_raw) - float(pos[em_idx, 2])) if (z_surf_raw is not None and all_finite) else 0.0
    if depth_A < -1e-6 and not allow_above_surface:
        issues.append(
            f"Emitter lies above z_surf (depth_A={depth_A:.4f} A < 0). "
            f"Set allow_above_surface=True only for gas-phase or vacuum-exposed adsorbates."
        )
    else:
        passed.append("surface_depth_valid")

    rot_order = _detect_rotational_order(pos_rel, syms)
    passed.append(f"symmetry_C{rot_order}")

    if issues and not unsafe_skip_checks:
        extra = f" (worst pair={worst_pair})" if worst_pair is not None else ""
        raise ValueError("Cluster verification failed" + extra + ":\n  - " + "\n  - ".join(issues))

    cert = ClusterCertificate(
        n_atoms=n_at,
        emitter_index=em_idx,
        emitter_symbol=syms[em_idx],
        emitter_cn=em_cn,
        emitter_nn_min_A=nn_min,
        emitter_nn_max_A=nn_max,
        min_pair_dist_A=float("nan") if (n_at <= 1 and not math.isfinite(min_dist)) else min_dist,
        min_pair_ratio=float("nan") if (n_at <= 1 and not math.isfinite(min_ratio)) else min_ratio,
        depth_A=depth_A,
        attenuation_owner=attenuation_owner,
        rotational_order=rot_order,
        domains_deg=tuple(float(d) for d in domains_deg),
        checks_passed=tuple(passed),
        warnings=tuple(issues),
    )
    return VerifiedCluster(cluster=cluster, certificate=cert)


def guard_external_attenuation(cert_or_vc: Union[ClusterCertificate, VerifiedCluster]) -> None:
    """Prevent double-IMFP attenuation when the engine already attenuates buried emitters."""
    cert = cert_or_vc.certificate if isinstance(cert_or_vc, VerifiedCluster) else cert_or_vc
    if cert.attenuation_owner == AttenuationOwner.ENGINE_INTERNAL and cert.depth_A > 1e-6:
        raise ValueError(
            f"Refusing external IMFP attenuation on buried emitter (depth_A={cert.depth_A:.3f} A): "
            f"attenuation_owner is already ENGINE_INTERNAL. Multiplying by exp(-d/(lambda cos theta)) "
            f"again would square the attenuation (rho^2)."
        )


def verify_phase_export(
    phase_table: Mapping[str, Any],
    exported_type_ids: Iterable[int],
) -> None:
    """Verify a peer-code export includes every unique site-specific ``atom_to_type`` ID.

    Prevents silently collapsing e.g. 37 inequivalent ``Taris`` site phase shifts into
    2 element-averaged species when exporting to ``EDAC`` or ``MsSpec``.
    """
    if "atom_to_type" not in phase_table:
        return
    required = {int(x) for x in phase_table["atom_to_type"]}
    provided = {int(x) for x in exported_type_ids}
    missing = sorted(required - provided)
    if missing:
        raise ValueError(
            f"Incomplete phase-shift export: missing {len(missing)}/{len(required)} "
            f"site-specific atom_to_type IDs (first missing: {missing[:8]})."
        )


# ---------------------------------------------------------------------------
# Layer 4: Verified Scan, Post-Processing & Panel Audit Operators
# ---------------------------------------------------------------------------


def shift_energy_padded(
    e_calc: Sequence[float],
    chi_calc: Sequence[float],
    e_exp: Sequence[float],
    dv_eV: float,
    *,
    tol_eV: float = 1e-6,
) -> np.ndarray:
    """Interpolate ``chi_calc(e_calc + dv_eV)`` onto ``e_exp`` with NO silent edge clamping.

    Raises ``ValueError`` if ``e_calc`` does not cover the full shifted window
    ``[e_exp.min() - dv_eV, e_exp.max() - dv_eV]``.
    """
    ec = np.asarray(e_calc, dtype=np.float64).ravel()
    yc = np.asarray(chi_calc, dtype=np.float64).ravel()
    ee = np.asarray(e_exp, dtype=np.float64).ravel()
    if ec.size != yc.size or ec.size < 2:
        raise ValueError("e_calc and chi_calc must have matching length >= 2.")
    shifted = ec + float(dv_eV)
    if float(shifted.min()) > float(ee.min()) + tol_eV or float(shifted.max()) < float(ee.max()) - tol_eV:
        raise ValueError(
            f"Unpadded energy grid for dv={dv_eV:+.2f} eV: shifted range "
            f"[{shifted.min():.2f}, {shifted.max():.2f}] eV does not cover experimental range "
            f"[{ee.min():.2f}, {ee.max():.2f}] eV. Pad e_calc before shifting to prevent flat edge clamping."
        )
    return np.interp(ee, shifted, yc)


def select_polar_ring(
    theta_grid: Sequence[float],
    target_deg: float,
    *,
    tol_deg: float = 1.5,
) -> int:
    """Select an explicit physical polar ring index (bans silent ``np.argmax`` tie selection)."""
    th = np.asarray(theta_grid, dtype=np.float64).ravel()
    if th.size == 0:
        raise ValueError("theta_grid must be non-empty.")
    idx = int(np.argmin(np.abs(th - float(target_deg))))
    err = abs(float(th[idx]) - float(target_deg))
    if err > float(tol_deg):
        raise ValueError(
            f"No polar ring within {tol_deg:.2f} deg of target theta={target_deg:.2f} deg "
            f"(closest is {th[idx]:.2f} deg, err={err:.2f} deg)."
        )
    return idx


def extract_measured_sector(
    phi_deg: Sequence[float],
    exp_arr: Sequence[float],
    *sim_arrs: Sequence[float],
    min_coverage: float = 0.70,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """Wrap azimuth continuously into ``[-180, +180]`` and crop to the measured sector.

    Allows at most a single-bin interior NaN gap and raises ``ValueError`` if the
    cropped finite fraction falls below ``min_coverage`` (bans ``> 30%`` empty whitespace).
    """
    phi = np.asarray(phi_deg, dtype=np.float64).ravel()
    exp = np.asarray(exp_arr, dtype=np.float64).ravel()
    if phi.size != exp.size or phi.size == 0:
        raise ValueError("phi_deg and exp_arr must have matching non-zero length.")
    sims = [np.asarray(a, dtype=np.float64).ravel() for a in sim_arrs]
    for k, s in enumerate(sims):
        if s.size != phi.size:
            raise ValueError(f"sim_arrs[{k}] length {s.size} != phi_deg length {phi.size}.")

    pw = ((phi + 180.0) % 360.0) - 180.0
    ord_i = np.argsort(pw)
    pw_s = pw[ord_i]
    e_s = exp[ord_i]
    sims_s = [a[ord_i] for a in sims]

    fin = np.isfinite(e_s)
    if not np.any(fin):
        raise ValueError("Measured array contains zero finite points.")

    best_s, best_e = 0, -1
    i = 0
    n = fin.size
    while i < n:
        if not fin[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and (fin[j + 1] or (j + 2 < n and fin[j + 2])):
            j += 1
        if (j - i) > (best_e - best_s):
            best_s, best_e = i, j
        i = j + 1

    sl = slice(best_s, best_e + 1)
    cov = float(np.mean(fin[sl]))
    if cov < float(min_coverage):
        raise ValueError(f"Measured sector coverage {cov:.2%} is below min_coverage={min_coverage:.0%}.")
    return pw_s[sl], e_s[sl], [a[sl] for a in sims_s]


@dataclass(frozen=True)
class PanelAudit:
    """Whole-figure panel-by-panel referee audit verdict."""

    name: str
    status: str  # "PASS" | "WARN" | "UNRESOLVED"
    pearson_r: Optional[float]
    pendry_rp: Optional[float]
    reasons: Tuple[str, ...] = ()


def audit_panel_metrics(
    name: str,
    pearson_r: Optional[float],
    pendry_rp: Optional[float] = None,
    *,
    r_min: float = 0.70,
    rp_max: float = 0.45,
) -> PanelAudit:
    """Classify a single validation panel against hard referee thresholds."""
    reasons: List[str] = []
    if pearson_r is not None:
        if not math.isfinite(float(pearson_r)):
            reasons.append("non-finite correlation (r=NaN/Inf)")
        elif float(pearson_r) < 0.0:
            reasons.append(f"anti-correlated (r={float(pearson_r):.3f} < 0)")
        elif float(pearson_r) < float(r_min):
            reasons.append(f"low correlation (r={float(pearson_r):.3f} < {r_min:.2f})")
    if pendry_rp is not None:
        if not math.isfinite(float(pendry_rp)):
            reasons.append("non-finite R_P (NaN/Inf)")
        elif float(pendry_rp) > float(rp_max):
            reasons.append(f"high R_P ({float(pendry_rp):.3f} > {rp_max:.2f})")

    if not reasons:
        status = "PASS"
    elif pearson_r is not None and (not math.isfinite(float(pearson_r)) or float(pearson_r) < float(r_min)):
        status = "UNRESOLVED"
    else:
        status = "WARN"
    return PanelAudit(
        name=name,
        status=status,
        pearson_r=None if pearson_r is None else float(pearson_r),
        pendry_rp=None if pendry_rp is None else float(pendry_rp),
        reasons=tuple(reasons),
    )


def render_curves_all(
    ax: Any,
    x: Sequence[float],
    curves: Mapping[str, Tuple[Sequence[float], Dict[str, Any]]],
) -> List[str]:
    """Plot every curve in ``curves`` without ``if/elif`` branches that can drop references."""
    x_arr = np.asarray(x, dtype=np.float64)
    plotted: List[str] = []
    for label, (y_vals, style) in curves.items():
        if y_vals is None:
            continue
        y_arr = np.array([np.nan if v is None else float(v) for v in y_vals], dtype=np.float64)
        ax.plot(x_arr, y_arr, label=label, **dict(style))
        plotted.append(label)
    return plotted


__all__ = [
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
]
