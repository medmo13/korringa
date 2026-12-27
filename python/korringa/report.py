"""Structured 5-Card Physics Ledger (``KorringaReport``) for ``korringa v0.5.0``.

Every simulation run produces a human-readable, machine-parseable 5-card ledger
covering:
  1. Geometry & Symmetry (point group G, orbits, +-R bond compression, |cos theta| dedup)
  2. Atomic Scattering (bundled Taris v0.2.0 prototypes, V_0, IMFP, Wiscombe l_eff, audit)
  3. Propagation & Solver (all 19 solvers, rho, B_vram mode, 1e-15 reciprocity audit, residual)
  4. Error Certificate (additive Krylov + l_max truncation + FMM multipole bound)
  5. Telemetry & Exports (per-stage timings, peak host RSS & GPU VRAM, ML/HDF5/NOMAD outputs)

Strict zero-extra-dependency module (standard library only).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class GeometrySymmetryCard:
    """Card 1: Cluster geometry, point-group reduction, and +-R deduplication."""

    n_atoms: int = 0
    n_dof: int = 0
    point_group: str = "C1"
    group_order: int = 1
    n_orbits: int = 0
    n_edges: int = 0
    n_unique_r: int = 0
    n_unique_theta: int = 0
    n_unique_abs_theta: int = 0
    n_undirected_shells: int = 0
    shell_gblock_mib: float = 0.0
    dof_compression_ratio: float = 1.0


@dataclass
class AtomicScatteringCard:
    """Card 2: Atomic potential, optical self-energy, and Taris self-audit."""

    potential_backend: str = "builtin"
    xc_model: str = "HedinLundqvist"
    imfp_model: str = "TPP2M"
    n_prototypes: int = 0
    v0_ev: float | None = None
    imfp_angstrom: float | None = None
    l_eff_max: int = 0
    chebyshev_interp: bool = False
    chebyshev_nodes: int | None = None
    optical_theorem_max_violation: float | None = None
    wronskian_max_error: float | None = None


@dataclass
class PropagationSolverCard:
    """Card 3: Solver selection (full 19-solver roster), symmetry audit, and convergence."""

    requested_method: str = "Auto"
    method_used: str = "Auto"
    formulation: str = "Auto"
    propagator: str = "Auto"
    device: str = "CPU"
    precision: str = "MixedFP32_FP64"
    b_vram_mode: str = "auto"
    estimated_rho: float | None = None
    reciprocity_asymmetry: float | None = None
    ramsauer_decoupled_channels: int = 0
    ritz_recycle_k: int = 0
    iterations: int = 0
    final_rel_residual: float = 0.0
    fallback_reason: str = ""


@dataclass
class ErrorCertificateCard:
    """Card 4: Rigorous additive error bound certificate."""

    krylov_rel_residual: float = 0.0
    lmax_truncation_bound: float = 0.0
    fmm_multipole_bound: float = 0.0
    total_estimated_bound: float = 0.0
    lmax_min_used: int = 0
    lmax_max_used: int = 0


@dataclass
class TelemetryExportsCard:
    """Card 5: Performance telemetry, memory footprint, and captured ML/FAIR outputs."""

    potential_ms: float = 0.0
    propagator_build_ms: float = 0.0
    preconditioner_ms: float = 0.0
    solve_ms: float = 0.0
    post_ms: float = 0.0
    total_ms: float = 0.0
    host_rss_mib: float = 0.0
    gpu_peak_vram_mib: float = 0.0
    simd_isa: str = ""
    captured_arrays: dict[str, str] = field(default_factory=dict)
    exported_files: dict[str, str] = field(default_factory=dict)


@dataclass
class KorringaReport:
    """Complete 5-Card Physics Ledger returned alongside simulation results."""

    korringa_version: str = "0.5.0"
    geometry: GeometrySymmetryCard = field(default_factory=GeometrySymmetryCard)
    scattering: AtomicScatteringCard = field(default_factory=AtomicScatteringCard)
    solver: PropagationSolverCard = field(default_factory=PropagationSolverCard)
    certificate: ErrorCertificateCard = field(default_factory=ErrorCertificateCard)
    telemetry: TelemetryExportsCard = field(default_factory=TelemetryExportsCard)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable nested dictionary of all 5 cards."""
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """Serialize the 5-card ledger as formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent)

    def format_cards(self) -> str:
        """Render the 5-card ledger as crisp ASCII terminal cards."""
        g, s, p, c, t = self.geometry, self.scattering, self.solver, self.certificate, self.telemetry
        rec_str = f"{p.reciprocity_asymmetry:.2e}" if p.reciprocity_asymmetry is not None else "n/a"
        rho_str = f"{p.estimated_rho:.3f}" if p.estimated_rho is not None else "n/a"
        opt_str = (
            f"{s.optical_theorem_max_violation:.2e}" if s.optical_theorem_max_violation is not None else "n/a"
        )
        v0_str = f"{s.v0_ev:.3f} eV" if s.v0_ev is not None else "n/a"
        imfp_str = f"{s.imfp_angstrom:.3f} A" if s.imfp_angstrom is not None else "n/a"
        lines = [
            f"=== Korringa v{self.korringa_version} Physics Ledger (5 Cards) ===",
            "",
            "[1/5] GEOMETRY & SYMMETRY",
            f"  Atoms / DOF       : {g.n_atoms} atoms  |  {g.n_dof} DOF  (compression {g.dof_compression_ratio:.2f}x)",
            f"  Point Group       : {g.point_group} (|G|={g.group_order})  |  orbits={g.n_orbits}",
            f"  Deduplication     : unique_r={g.n_unique_r}  unique_|cos(theta)|={g.n_unique_abs_theta}/{g.n_unique_theta}  +-R shells={g.n_undirected_shells} ({g.shell_gblock_mib:.2f} MiB)",
            "",
            "[2/5] ATOMIC SCATTERING (Taris / Builtin)",
            f"  Backend / Models  : {s.potential_backend}  |  XC={s.xc_model}  |  IMFP={s.imfp_model} ({imfp_str})",
            f"  Prototypes / V0   : {s.n_prototypes}/{g.n_atoms}  |  V0={v0_str}  |  l_eff_max={s.l_eff_max}",
            f"  Chebyshev / Audit : interp={s.chebyshev_interp} (nodes={s.chebyshev_nodes})  |  optical_viol={opt_str}",
            "",
            "[3/5] PROPAGATION & SOLVER",
            f"  Solver / Prop     : {p.method_used} (req={p.requested_method})  |  {p.propagator}  |  {p.formulation}",
            f"  Hardware / Prec   : {p.device}  |  {p.precision}  |  B_vram={p.b_vram_mode}",
            f"  Convergence       : rho={rho_str}  |  iters={p.iterations}  |  res={p.final_rel_residual:.2e}  |  reciprocity={rec_str}",
            f"  Guards            : Ramsauer_decoupled={p.ramsauer_decoupled_channels}  |  Ritz_recycle_k={p.ritz_recycle_k}"
            + (f"  |  fallback={p.fallback_reason}" if p.fallback_reason else ""),
            "",
            "[4/5] ERROR CERTIFICATE",
            f"  Bound Breakdown   : krylov={c.krylov_rel_residual:.2e} + lmax={c.lmax_truncation_bound:.2e} + fmm={c.fmm_multipole_bound:.2e}",
            f"  Total Bound       : {c.total_estimated_bound:.2e}  (l_max in [{c.lmax_min_used}, {c.lmax_max_used}])",
            "",
            "[5/5] TELEMETRY & EXPORTS",
            f"  Timings (ms)      : pot={t.potential_ms:.1f}  build={t.propagator_build_ms:.1f}  pre={t.preconditioner_ms:.1f}  solve={t.solve_ms:.1f}  post={t.post_ms:.1f}  total={t.total_ms:.1f}",
            f"  Memory / ISA      : RSS={t.host_rss_mib:.1f} MiB  |  VRAM={t.gpu_peak_vram_mib:.1f} MiB  |  ISA={t.simd_isa or 'generic'}",
        ]
        if t.captured_arrays:
            lines.append(
                "  Captured Arrays   : " + ", ".join(f"{k}:{v}" for k, v in t.captured_arrays.items())
            )
        if t.exported_files:
            lines.append(
                "  Exported Files    : " + ", ".join(f"{k}={v}" for k, v in t.exported_files.items())
            )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.format_cards()
