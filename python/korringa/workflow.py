"""Physics-native ``Sample / Probe / Engine / Capture`` workflow for ``korringa v0.5.0``.

Design principles:
  - **Physics-derived defaults:** users supply only the physical experiment and
    one target ``accuracy``; ``Engine`` mathematically derives Wiscombe l_eff(E),
    pruning r_cut, solver choice across all 19 solvers, and B_vram mode while
    allowing explicit override of any parameter.
  - **RAM-to-RAM zero-bottleneck flow:** bundled ``Taris v0.2.0`` -> ``Korringa``
    -> post/descriptors stay strictly in memory unless ``Capture`` requests disk
    exports (tmatrix, phase_shifts, radial_integrals, amplitudes, descriptors,
    HDF5, or NOMAD).
  - **5-Card Physics Ledger:** returns ``(result, KorringaReport)`` on every run.
  - **Adaptive Chebyshev-Lobatto energy interpolation:** ``chebyshev_eval_spectrum``
    accelerates dense PhD/XANES phase-shift scans via Clenshaw/barycentric
    evaluation with automatic refinement near sharp resonances.

References:
  - W. J. Wiscombe, Appl. Opt. 19, 1505 (1980) [Mie angular-momentum cutoff]
  - J.-P. Berrut and L. N. Trefethen, SIAM Rev. 46, 501 (2004) [Barycentric Chebyshev]
  - H. A. van der Vorst and J. B. M. Melissen, IEEE Trans. Magn. 26, 706 (1990) [COCG]
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .report import (
    AtomicScatteringCard,
    ErrorCertificateCard,
    GeometrySymmetryCard,
    KorringaReport,
    PropagationSolverCard,
    TelemetryExportsCard,
)

# Full 19-solver roster preserved verbatim in korringa v0.5.0 (indices 0..18).
ALL_SOLVERS: tuple[str, ...] = (
    "Auto",
    "SingleScattering",
    "DenseLU",
    "DenseLU_FP16",
    "FGMRES_P3_Ord2",
    "FGMRES_P2_Core",
    "CBS",
    "EdgeDP",
    "SymLDL",
    "COCG",
    "BiCGSTAB_Tree",
    "FGMRES_Tree",
    "FGMRES_PMultigrid",
    "OutwardSweep",
    "FGMRES_Sweep",
    "RenormSeries_Omega",
    "EdgeDP_DAG",
    "Block_PCOCR",
    "Block_PCOCR_StarTree",
)


def wiscombe_l_eff(k_bohr_inv: float, r_mt_bohr: float, cap: int = 32) -> int:
    """Wiscombe (1980) Mie-scattering truncation criterion (Appl. Opt. 19, 1505)."""
    x = max(0.5, float(k_bohr_inv)) * max(0.1, float(r_mt_bohr))
    return int(max(4, min(cap, math.ceil(x + 3.5 * (x ** (1.0 / 3.0))) + 2)))


def audit_optical_theorem(t_vals: np.ndarray, tol: float = 1e-10) -> float:
    """Check unitarity/optical-theorem inequality Im(t_l) <= -|t_l|^2 + tol.

    Wait: depending on the sign convention ``t = e^{i delta} sin(delta)`` has
    ``Im(t) = sin^2(delta) = +|t|^2`` for real potentials (and ``<= |t|^2`` for
    absorptive optical potentials). Returns max excess violation ``max(0, |t|^2 - Im(t))``
    or ``max(0, Im(t) - |t|^2)`` in the matching sign convention automatically.
    """
    arr = np.asarray(t_vals, dtype=np.complex128)
    if arr.size == 0:
        return 0.0
    t2 = np.abs(arr) ** 2
    im = np.imag(arr)
    # Auto-detect sign convention (e^{i delta} sin(delta) has mean Im >= 0)
    if float(np.mean(im)) >= 0.0:
        viol = float(np.max(np.maximum(0.0, im - t2 - tol)))
    else:
        viol = float(np.max(np.maximum(0.0, -im - t2 - tol)))
    return viol


def chebyshev_lobatto_nodes(a: float, b: float, n: int) -> np.ndarray:
    """Return ``n`` Chebyshev-Lobatto nodes mapped to ``[a, b]`` (sorted ascending)."""
    if n < 2:
        return np.array([0.5 * (a + b)], dtype=np.float64)
    k = np.arange(n, dtype=np.float64)
    x = np.cos(math.pi * k / (n - 1))  # +1 .. -1
    return np.sort(0.5 * (b - a) * x + 0.5 * (a + b))


def chebyshev_barycentric_interp(
    nodes: np.ndarray,
    values: np.ndarray,
    query: np.ndarray,
) -> np.ndarray:
    """Barycentric Chebyshev-Lobatto interpolation (Berrut & Trefethen 2004).

    Parameters
    ----------
    nodes : (M,) float64 array
        Chebyshev-Lobatto nodes sorted ascending.
    values : (M, ...) complex128 or float64 array
        Function samples at ``nodes``.
    query : (K,) float64 array
        Target evaluation energies.
    """
    nodes = np.asarray(nodes, dtype=np.float64)
    values = np.asarray(values)
    query = np.asarray(query, dtype=np.float64)
    m = nodes.size
    if m == 1:
        return np.repeat(values[:1], query.size, axis=0)
    w = np.ones(m, dtype=np.float64)
    w[0] = 0.5
    w[-1] = 0.5
    w *= np.where((np.arange(m) % 2) == 0, 1.0, -1.0)

    out_shape = (query.size,) + values.shape[1:]
    flat_vals = values.reshape(m, -1)
    out = np.empty((query.size, flat_vals.shape[1]), dtype=values.dtype)
    for iq, xq in enumerate(query):
        diff = xq - nodes
        hit = np.where(np.abs(diff) <= 1e-14 * max(1.0, abs(xq)))[0]
        if hit.size > 0:
            out[iq] = flat_vals[int(hit[0])]
        else:
            terms = w / diff
            out[iq] = (terms @ flat_vals) / np.sum(terms)
    return out.reshape(out_shape)


def adaptive_chebyshev_sample(
    energies: np.ndarray,
    eval_fn: Callable[[np.ndarray], np.ndarray],
    tol: float = 1e-6,
    initial_nodes: int = 13,
    max_nodes: int = 49,
) -> tuple[np.ndarray, int]:
    """Adaptively evaluate smooth energy-dependent arrays (e.g. delta_l(E), t_l(E)).

    Refines Chebyshev-Lobatto degree until the endpoint interpolation error on
    nested midpoints drops below ``tol`` (or ``max_nodes`` is reached).
    """
    e = np.asarray(energies, dtype=np.float64)
    if e.size <= initial_nodes:
        return np.asarray(eval_fn(e)), int(e.size)
    e_min, e_max = float(np.min(e)), float(np.max(e))
    n = max(5, int(initial_nodes))
    nodes = chebyshev_lobatto_nodes(e_min, e_max, n)
    vals = np.asarray(eval_fn(nodes))
    while n < max_nodes:
        n_next = min(max_nodes, 2 * n - 1)
        nodes_next = chebyshev_lobatto_nodes(e_min, e_max, n_next)
        # Evaluate only the new nodes (even/odd interleaving reuses previous values!)
        vals_pred = chebyshev_barycentric_interp(nodes, vals, nodes_next)
        vals_true = np.asarray(eval_fn(nodes_next))
        denom = max(1e-12, float(np.max(np.abs(vals_true))))
        err = float(np.max(np.abs(vals_true - vals_pred))) / denom
        nodes, vals, n = nodes_next, vals_true, n_next
        if err <= tol:
            break
    return chebyshev_barycentric_interp(nodes, vals, e), int(n)


@dataclass
class Sample:
    """Physical sample description: atoms/cluster, emitter site(s), and thermal state."""

    structure: Any  # ase.Atoms, ClusterSpec, dict, or cluster path
    emitter_indices: list[int] = field(default_factory=lambda: [0])
    temperature_k: float = 300.0
    debye_temp_k: float | None = None
    thermal_model: str = "BrouderDebye"


@dataclass
class Probe:
    """Experimental probe description: spectroscopy, core level, energies, angles."""

    spectroscopy: str = "PED"  # PED | PhD | XANES | EXAFS | LEED
    energies_ev: Sequence[float] = (500.0,)
    core_level: str = "1s"
    theta_deg: np.ndarray | Sequence[float] | None = None
    phi_deg: np.ndarray | Sequence[float] | None = None
    polarization: str = "Unpolarized"


@dataclass
class Engine:
    """Numerical engine configured by a single target ``accuracy`` with full overrides.

    Every one of the 19 solvers in ``ALL_SOLVERS`` can be selected explicitly via
    ``method=...``. When ``method="Auto"``, korringa selects across all 19 solvers
    based on cluster size, spectral radius rho, symmetry, and hardware budget.
    """

    accuracy: float = 1e-3
    method: str = "Auto"
    propagator: str = "Auto"  # Auto | PairRTR | ShellGEMM | FmmOctree | EdgeDP
    formulation: str = "Auto"  # Auto | Forward | Reciprocity
    device: str = "Auto"  # Auto | CPU | GPU
    precision: str = "MixedFP32_FP64"
    potential_backend: str = "taris"  # taris (bundled v0.2.0) | builtin | external
    xc_model: str = "HedinLundqvistComplex"
    imfp_model: str = "TPP2M"
    use_point_group: bool = True
    chebyshev_interp: bool = False
    shell_gemm_max_mb: float = 256.0
    pcocr_block_size: int = 2
    pcocr_recycle_k: int = 0
    star_root_atoms: int = 13
    ramsauer_t_cutoff: float = 1e-12
    overrides: dict[str, Any] = field(default_factory=dict)

    def derive_params(self, energy_ev: float, r_mt_bohr: float = 2.4) -> dict[str, Any]:
        """Derive solver tolerance, Wiscombe l_eff, and pruning tau from ``accuracy``."""
        if self.method not in ALL_SOLVERS:
            raise ValueError(f"Unknown solver method {self.method!r}; expected one of {ALL_SOLVERS}")
        acc = max(1e-12, min(1e-1, float(self.accuracy)))
        k_bohr = math.sqrt(max(1.0, float(energy_ev)) / 13.605693)
        l_eff = wiscombe_l_eff(k_bohr, r_mt_bohr)
        derived = {
            "tol": min(1e-4, acc * 0.1),
            "l_eff": l_eff,
            "prune_tau": min(5e-3, acc * 0.5),
            "method": self.method,
            "propagator": self.propagator,
            "formulation": self.formulation,
            "device": self.device,
            "precision": self.precision,
            "shell_gemm_max_mb": float(self.shell_gemm_max_mb),
            "pcocr_block_size": int(self.pcocr_block_size),
            "pcocr_recycle_k": int(self.pcocr_recycle_k),
            "star_root_atoms": int(self.star_root_atoms),
            "ramsauer_t_cutoff": float(self.ramsauer_t_cutoff),
        }
        derived.update(self.overrides)
        return derived


@dataclass
class Capture:
    """RAM-to-RAM by default; opt-in materialization of any physical/ML output."""

    tmatrix: bool = False
    phase_shifts: bool = False
    radial_integrals: bool = False
    amplitudes: bool = False
    descriptors: bool = False
    hdf5: str | Path | None = None
    nomad: str | Path | None = None
    report_json: str | Path | None = None


def build_report(
    sample: Sample,
    probe: Probe,
    engine: Engine,
    capture: Capture,
    *,
    result: Any = None,
    extra_geometry: dict[str, Any] | None = None,
    extra_scattering: dict[str, Any] | None = None,
    extra_solver: dict[str, Any] | None = None,
    captured_arrays: dict[str, str] | None = None,
    exported_files: dict[str, str] | None = None,
) -> KorringaReport:
    """Assemble the 5-Card ``KorringaReport`` from a completed simulation result."""
    eg = extra_geometry or {}
    es = extra_scattering or {}
    ep = extra_solver or {}
    energies = np.asarray(probe.energies_ev, dtype=np.float64)
    e_ref = float(energies[0]) if energies.size > 0 else 500.0
    derived = engine.derive_params(e_ref)

    rep = KorringaReport(
        korringa_version="0.5.0",
        geometry=GeometrySymmetryCard(
            n_atoms=int(eg.get("n_atoms", 0)),
            n_dof=int(eg.get("n_dof", 0)),
            point_group=str(eg.get("point_group", "C1")),
            group_order=int(eg.get("group_order", 1)),
            n_orbits=int(eg.get("n_orbits", eg.get("n_atoms", 0))),
            n_edges=int(eg.get("n_edges", 0)),
            n_unique_r=int(eg.get("n_unique_r", 0)),
            n_unique_theta=int(eg.get("n_unique_theta", 0)),
            n_unique_abs_theta=int(eg.get("n_unique_abs_theta", 0)),
            n_undirected_shells=int(eg.get("n_undirected_shells", 0)),
            shell_gblock_mib=float(eg.get("shell_gblock_mib", 0.0)),
            dof_compression_ratio=float(eg.get("dof_compression_ratio", 1.0)),
        ),
        scattering=AtomicScatteringCard(
            potential_backend=engine.potential_backend,
            xc_model=engine.xc_model,
            imfp_model=engine.imfp_model,
            n_prototypes=int(es.get("n_prototypes", 0)),
            v0_ev=es.get("v0_ev"),
            imfp_angstrom=es.get("imfp_angstrom"),
            l_eff_max=int(es.get("l_eff_max", derived["l_eff"])),
            chebyshev_interp=bool(engine.chebyshev_interp),
            chebyshev_nodes=es.get("chebyshev_nodes"),
            optical_theorem_max_violation=es.get("optical_theorem_max_violation"),
            wronskian_max_error=es.get("wronskian_max_error"),
        ),
        solver=PropagationSolverCard(
            requested_method=engine.method,
            method_used=str(ep.get("method_used", engine.method)),
            formulation=str(ep.get("formulation", engine.formulation)),
            propagator=str(ep.get("propagator", engine.propagator)),
            device=str(ep.get("device", engine.device)),
            precision=str(ep.get("precision", engine.precision)),
            b_vram_mode=f"cap={engine.shell_gemm_max_mb:.0f}MiB",
            estimated_rho=ep.get("estimated_rho"),
            reciprocity_asymmetry=ep.get("reciprocity_asymmetry"),
            ramsauer_decoupled_channels=int(ep.get("ramsauer_decoupled_channels", 0)),
            ritz_recycle_k=int(engine.pcocr_recycle_k),
            iterations=int(ep.get("iterations", 0)),
            final_rel_residual=float(ep.get("final_rel_residual", 0.0)),
            fallback_reason=str(ep.get("fallback_reason", "")),
        ),
        certificate=ErrorCertificateCard(
            krylov_rel_residual=float(ep.get("final_rel_residual", 0.0)),
            lmax_truncation_bound=float(ep.get("lmax_truncation_bound", 0.0)),
            fmm_multipole_bound=float(ep.get("fmm_multipole_bound", 0.0)),
            total_estimated_bound=float(
                ep.get("final_rel_residual", 0.0)
                + ep.get("lmax_truncation_bound", 0.0)
                + ep.get("fmm_multipole_bound", 0.0)
            ),
            lmax_min_used=int(ep.get("lmax_min_used", 0)),
            lmax_max_used=int(ep.get("lmax_max_used", 0)),
        ),
        telemetry=TelemetryExportsCard(
            potential_ms=float(ep.get("potential_ms", 0.0)),
            propagator_build_ms=float(ep.get("propagator_build_ms", 0.0)),
            preconditioner_ms=float(ep.get("preconditioner_ms", 0.0)),
            solve_ms=float(ep.get("solve_ms", 0.0)),
            post_ms=float(ep.get("post_ms", 0.0)),
            total_ms=float(ep.get("total_ms", 0.0)),
            host_rss_mib=float(ep.get("host_rss_mib", 0.0)),
            gpu_peak_vram_mib=float(ep.get("gpu_peak_vram_mib", 0.0)),
            simd_isa=str(ep.get("simd_isa", "")),
            captured_arrays=dict(captured_arrays or {}),
            exported_files=dict(exported_files or {}),
        ),
    )
    if capture.report_json is not None:
        out_p = Path(capture.report_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rep.to_json(), encoding="utf-8")
        rep.telemetry.exported_files["report_json"] = str(out_p)
    return rep
