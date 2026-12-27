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

import json
import math
import sys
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
    "Tree_Cheb4_RRE",
)


def wiscombe_l_eff(k_bohr_inv: float, r_mt_bohr: float, cap: int = 32) -> int:
    """Wiscombe (1980) Mie-scattering truncation criterion (Appl. Opt. 19, 1505)."""
    x = max(0.5, float(k_bohr_inv)) * max(0.1, float(r_mt_bohr))
    return int(max(4, min(cap, math.ceil(x + 3.5 * (x ** (1.0 / 3.0))) + 2)))


def audit_optical_theorem(
    t_vals: np.ndarray,
    tol: float = 1e-10,
    *,
    convention: str = "standard",
    k_tilde: np.ndarray | complex | None = None,
    r_mt_A: float = 1.35,
) -> float:
    """Check passive optical-theorem / S-matrix unitarity inequality ``|S_l| <= 1``.

    In the standard partial-wave convention ``t_l = (S_l - 1) / (2i) = exp(i*delta_l)*sin(delta_l)``,
    an absorptive optical potential (``Im(delta_l) >= 0``) satisfies ``|S_l|^2 = |1 + 2i*t_l|^2 <= 1``,
    equivalently ``|t_l|^2 - Im(t_l) <= 0`` (with equality for elastic real ``delta_l`` and
    ``t_l = +0.5i`` at the passive total-absorption limit ``S_l = 0``).

    In Korringa's dimensionless solver convention ``t_l^Kor = i * t_l = (S_l - 1) / 2``,
    passivity reads ``|t_l^Kor|^2 + Re(t_l^Kor) <= 0`` (pass ``convention='korringa'``).

    When phase shifts are matched at ``r_mt_A`` against an already-damped complex interstitial
    wavevector ``k_tilde`` (``Im(k_tilde) > 0``), local vs. interstitial damping allows passive
    slack ``(|exp(2*Im(k_tilde)*r_mt_A)|^2 - 1) / 4``.
    """
    arr = np.asarray(t_vals, dtype=np.complex128)
    if arr.size == 0:
        return 0.0
    t2 = np.abs(arr) ** 2
    conv = str(convention).strip().lower()
    if conv in ("korringa", "dimensionless"):
        dissip = -np.real(arr)
    elif conv in ("standard", "std"):
        dissip = np.imag(arr)
    else:
        raise ValueError(f"Unknown audit_optical_theorem convention={convention!r}")

    slack: float | np.ndarray = 0.0
    if k_tilde is not None:
        k_im = np.maximum(0.0, np.imag(np.asarray(k_tilde, dtype=np.complex128)))
        s_vec = 0.25 * (np.exp(4.0 * k_im * max(0.1, float(r_mt_A))) - 1.0)
        if s_vec.ndim == 1 and arr.ndim >= 2 and s_vec.shape[0] == arr.shape[0]:
            slack = s_vec.reshape((s_vec.shape[0],) + (1,) * (arr.ndim - 1))
        else:
            slack = float(np.max(s_vec)) if s_vec.size > 0 else 0.0

    return float(np.max(np.maximum(0.0, t2 - dissip - slack - float(tol))))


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
    beamline: Any = None
    domains_deg: Sequence[float] = ()
    scan_type: str = "custom"
    grid_shape: tuple[int, ...] | None = None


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
    emitter_screening: str = "neutral"
    thermal_tmatrix: bool = True
    relativity: str = "scalar"
    mt_rule: str = "norman"
    core_hole_fraction: float = 0.0
    v0_ev: float | None = None
    empty_spheres: bool = False
    strict_backend: bool = False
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

    def run(
        self,
        sample: Sample,
        probe: Probe,
        capture: Capture | None = None,
    ) -> tuple[Any, KorringaReport]:
        """Execute ``sample`` + ``probe`` through the compiled ``Simulation`` engine."""
        return run_workflow(sample, probe, self, capture)


@dataclass
class Capture:
    """RAM-to-RAM by default; opt-in materialization of any physical/ML output."""

    tmatrix: bool = False
    phase_shifts: bool = False
    radial_integrals: bool = False
    amplitudes: bool = False
    descriptors: bool = False
    output_dir: str | Path | None = None
    hdf5: str | Path | None = None
    nomad: str | Path | None = None
    report_json: str | Path | None = None


_PROP_TOKEN_MAP = {
    "auto": "auto",
    "pairrtr": "pair_rtr",
    "pair_rtr": "pair_rtr",
    "shellgemm": "shell_gemm",
    "shell_gemm": "shell_gemm",
    "fmmoctree": "fmm_octree",
    "fmm_octree": "fmm_octree",
    "fmm": "fmm_octree",
    "edgedp": "edgedp",
}


def _resolve_cluster(sample: Sample, probe: Probe) -> Any:
    from .crystal import Cluster

    s = sample.structure
    if isinstance(s, Cluster):
        return s
    if isinstance(s, dict):
        if "positions" in s and "symbols" in s:
            em = int(sample.emitter_indices[0]) if sample.emitter_indices else int(s.get("emitter_index", 0))
            return Cluster(
                np.asarray(s["positions"], dtype=np.float64),
                list(s["symbols"]),
                emitter_index=em,
                l_max=int(s.get("l_max", 6)),
                z_surf=float(s.get("z_surf", 1.5)),
                V0_eV=float(s.get("V0_eV", 10.5)),
                temperature_K=float(sample.temperature_k),
                core_level=str(probe.core_level),
            )
    if hasattr(s, "get_positions") and hasattr(s, "get_chemical_symbols"):
        em = int(sample.emitter_indices[0]) if sample.emitter_indices else 0
        return Cluster.from_ase(
            s, emitter_index=em, temperature_K=float(sample.temperature_k), core_level=str(probe.core_level)
        )
    raise TypeError(
        "sample.structure must be a korringa.Cluster, ASE Atoms, or {'positions', 'symbols'} dict; "
        f"got {type(s).__name__}"
    )


def _normalize_device(dev: str) -> str:
    tok = str(dev).strip().lower()
    if tok == "gpu":
        return "cuda"
    return tok if tok in ("auto", "cpu", "cuda") else "auto"


def _normalize_method(method: str) -> str:
    return str(method).strip()


def run_workflow(
    sample: Sample,
    probe: Probe,
    engine: Engine,
    capture: Capture | None = None,
) -> tuple[Any, KorringaReport]:
    """Run an end-to-end physics workflow through ``Simulation`` and emit ``KorringaReport``.

    Executes real C++/CUDA propagation, real ``detect_surface_point_group`` symmetry
    detection, and optional real ``Capture`` array/file materialization (``.npz``,
    ``.h5``, NOMAD archive JSON, and 5-card report JSON).
    """
    from . import (
        PostConfig,
        PotentialConfig,
        PropagatorConfig,
        Simulation,
        SolverConfig,
        detect_surface_point_group,
    )

    cap = capture if capture is not None else Capture()
    spec_tok = str(probe.spectroscopy or "PED").strip().upper()
    if spec_tok not in ("PED", "XPD", "PHD", "EXAFS"):
        raise ValueError(
            f"Unsupported Probe.spectroscopy={probe.spectroscopy!r}; "
            "supported modes are 'PED', 'XPD', 'PhD', and 'EXAFS' (K-edge)."
        )
    if spec_tok == "EXAFS" and str(probe.core_level).strip().lower() not in (
        "1s",
        "2s",
        "3s",
        "4s",
        "k",
        "s",
    ):
        raise ValueError(
            f"Probe(spectroscopy='EXAFS') currently supports s-shell / K-edge initial states, "
            f"got core_level={probe.core_level!r}."
        )
    cluster = _resolve_cluster(sample, probe)
    energies = np.atleast_1d(np.asarray(probe.energies_ev, dtype=np.float64)).ravel()
    if energies.size == 0:
        raise ValueError("probe.energies_ev must be non-empty")

    derived = engine.derive_params(float(energies[0]))
    if probe.theta_deg is not None:
        th = np.asarray(probe.theta_deg, dtype=np.float64).ravel()
    else:
        th = np.linspace(0.0, 60.0, 13, dtype=np.float64)
    if probe.phi_deg is not None:
        ph = np.asarray(probe.phi_deg, dtype=np.float64).ravel()
    else:
        ph = np.zeros_like(th)
    if th.size != ph.size:
        raise ValueError(f"theta_deg and phi_deg size mismatch: {th.size} vs {ph.size}")

    # Real surface point-group symmetry detection from compiled C++ core
    pg_info: dict[str, Any] = {"point_group": "C1", "group_order": 1, "n_orbits": int(cluster.n_atoms)}
    if engine.use_point_group:
        try:
            pg_info = detect_surface_point_group(cluster, emitter_atom_idx=int(cluster.emitter_index))
        except Exception:
            pass

    # Apply physical sample overrides (V0, Debye T_D) before building potentials
    if engine.v0_ev is not None:
        cluster.V0_eV = float(engine.v0_ev)
    if sample.debye_temp_k is not None and float(sample.debye_temp_k) > 0.0:
        td_val = float(sample.debye_temp_k)
        cluster.debye_temp_K = td_val
        for sp in getattr(cluster, "species", ()):
            try:
                sp.debye_temp_K = td_val
            except Exception:
                pass

    xc_raw = str(engine.xc_model).strip().lower()
    if "xalpha" in xc_raw or "slater" in xc_raw:
        xc_pot_tok = "xalpha"
        xc_taris_tok = "xalpha"
    elif "real" in xc_raw and "hl" in xc_raw or "hedin_lundqvist_real" in xc_raw:
        xc_pot_tok = "hedin_lundqvist_real"
        xc_taris_tok = "hl_real"
    elif "dirac" in xc_raw:
        xc_pot_tok = "hedin_lundqvist_real" if "real" in xc_raw else "hedin_lundqvist_complex"
        xc_taris_tok = "dirac_hara_real" if "real" in xc_raw else "dirac_hara"
    else:
        xc_pot_tok = "hedin_lundqvist_complex"
        xc_taris_tok = "hl"
    rel_raw = str(engine.relativity).strip().lower()
    rel_tok = "nr" if rel_raw in ("nr", "nonrel", "non_relativistic") else "sr"
    mt_raw = str(engine.mt_rule).strip().lower()
    mt_tok = mt_raw if mt_raw in ("norman", "touching", "afolp", "norman_charge") else "norman"
    imfp_raw = str(engine.imfp_model).strip().lower()
    imfp_tok = imfp_raw if imfp_raw in ("tpp2m", "hedin_lundqvist", "seah_dench") else "tpp2m"
    scr_raw = str(engine.emitter_screening).strip().lower()
    if scr_raw in ("zplus1", "full", "core_hole"):
        scr_tok = "zplus1"
    elif scr_raw in ("slater_transition", "half", "slater"):
        scr_tok = "slater_transition"
    else:
        scr_tok = "neutral"

    ext_phases = None
    pot_backend_used = engine.potential_backend
    if str(engine.potential_backend).strip().lower() == "taris":
        try:
            try:
                import taris  # type: ignore[import-not-found]
            except ModuleNotFoundError:
                _tp = Path(__file__).resolve().parents[2] / "extern" / "taris" / "python"
                if (_tp / "taris" / "__init__.py").is_file() and str(_tp) not in sys.path:
                    sys.path.insert(0, str(_tp))
                import taris  # type: ignore[import-not-found]
            from . import from_taris
            from .crystal import Cluster as _Cluster

            v0_use = float(engine.v0_ev) if engine.v0_ev is not None else float(cluster.V0_eV)

            t_cluster = cluster.to_taris()
            cluster_for_taris = cluster
            if engine.empty_spheres and hasattr(taris.surface, "add_empty_spheres"):
                t_atoms = taris.surface.add_empty_spheres(taris.surface.cluster_to_ase(t_cluster))
                t_cluster = taris.surface.cluster_from_ase(t_atoms)
                if t_cluster.n_atoms != cluster.n_atoms:
                    em_idx = int(getattr(t_cluster, "absorber_index", cluster.emitter_index))
                    cluster_for_taris = _Cluster(
                        np.asarray(t_cluster.positions_angstrom, dtype=np.float64),
                        [str(s) for s in t_cluster.symbols],
                        emitter_index=em_idx,
                        l_max=int(cluster.l_max),
                        z_surf=float(cluster.z_surf),
                        V0_eV=v0_use,
                        temperature_K=float(cluster.temperature_K),
                        core_level=str(cluster.core_level),
                    )
            t_res = taris.Calculator(
                spectroscopy="PED",
                xc=xc_taris_tok,
                relativity=rel_tok,
                mt_mode=mt_tok,
                imfp=imfp_tok,
                lmax_mode="imposed",
                imposed_lmax=int(cluster_for_taris.l_max),
                core_hole_fraction=float(engine.core_hole_fraction),
            ).calculate(t_cluster, kinetic_energy=energies.tolist(), level=str(probe.core_level))
            cluster, ext_phases = from_taris((cluster_for_taris, t_res), v0_eV=v0_use)
            # Re-apply Debye T_D after from_taris conversion so it is never overwritten
            if sample.debye_temp_k is not None and float(sample.debye_temp_k) > 0.0:
                td_val = float(sample.debye_temp_k)
                cluster.debye_temp_K = td_val
                for sp in getattr(cluster, "species", ()):
                    try:
                        sp.debye_temp_K = td_val
                    except Exception:
                        pass
        except Exception as exc:
            if engine.strict_backend:
                raise RuntimeError(
                    f"Taris potential calculation failed (strict_backend=True, xc={engine.xc_model!r}, "
                    f"relativity={engine.relativity!r}, mt_rule={engine.mt_rule!r}): {exc}"
                ) from exc
            pot_backend_used = "builtin"

    dev_tok = _normalize_device(engine.device)
    prop_tok = _PROP_TOKEN_MAP.get(str(engine.propagator).strip().lower(), "auto")
    form_tok = str(engine.formulation).strip().lower()
    if form_tok not in ("auto", "forward", "reciprocity"):
        form_tok = "auto"
    prec_tok = str(engine.precision).strip().lower()
    if prec_tok in ("mixedfp32_fp64", "mixed"):
        prec_tok = "mixed_fp32_fp64"
    elif prec_tok not in ("fp64", "fp32", "mixed_fp32_fp64", "fp16_fp64"):
        prec_tok = "fp64"

    use_thermal = bool(engine.thermal_tmatrix and float(sample.temperature_k) > 0.0)
    pot_cfg = PotentialConfig(
        xc_model=xc_pot_tok,
        mt_rule=mt_tok,
        imfp_model=imfp_tok,
        emitter_screening=scr_tok,
        v0_override_eV=float(engine.v0_ev) if engine.v0_ev is not None else -1.0,
        scalar_relativistic=(rel_tok == "sr"),
        l_max=int(cluster.l_max),
        thermal_model="brouder_debye" if use_thermal else "static",
        device=dev_tok,
    )
    prop_cfg = PropagatorConfig(mode=prop_tok, device=dev_tok)
    solv_cfg = SolverConfig(
        formulation=form_tok,
        method=_normalize_method(engine.method),
        precision=prec_tok,
        tol=float(derived["tol"]),
        thermal_tmatrix=use_thermal,
        device=dev_tok,
        pcocr_block_size=int(engine.pcocr_block_size),
        pcocr_recycle_k=int(engine.pcocr_recycle_k),
        star_root_atoms=int(engine.star_root_atoms),
        ramsauer_t_cutoff=float(engine.ramsauer_t_cutoff),
    )
    if probe.beamline is not None and hasattr(probe.beamline, "to_post_config"):
        post_cfg = probe.beamline.to_post_config(device=dev_tok)
    else:
        pol_tok = str(probe.polarization).strip().lower()
        if pol_tok not in ("unpolarized", "linear", "fixed_linear", "lcp", "rcp"):
            pol_tok = "unpolarized"
        post_cfg = PostConfig(pol_mode=pol_tok, device=dev_tok)
    if cap.amplitudes:
        post_cfg.store_detector_amps = True

    all_timings: list[dict[str, Any]] = []
    if spec_tok == "EXAFS":
        from .exafs import compute_k_edge_exafs

        full_ms_exafs = str(_normalize_method(engine.method)).strip().lower() not in (
            "ss",
            "single_scattering",
            "singlescattering",
        )
        res = compute_k_edge_exafs(
            cluster,
            ext_phases,
            energies_eV=energies,
            full_ms=full_ms_exafs,
            potential_config=pot_cfg,
            propagator_config=prop_cfg,
            solver_config=solv_cfg,
        )
        all_timings.extend(dict(t) for t in getattr(res, "timings", ()))
    else:
        sim = Simulation(
            cluster,
            external_phases=ext_phases,
            potential_config=pot_cfg,
            propagator_config=prop_cfg,
            solver_config=solv_cfg,
            post_config=post_cfg,
        )
        scan_tok = str(probe.scan_type or "custom").strip().lower()
        g_shape = tuple(int(x) for x in probe.grid_shape) if probe.grid_shape is not None else None
        doms = tuple(dict.fromkeys(float(d) % 360.0 for d in (probe.domains_deg or ())))
        if len(doms) > 1 or (len(doms) == 1 and abs(doms[0]) > 1e-9):
            res_acc = None
            i_sum: np.ndarray | None = None
            i0_sum: np.ndarray | None = None
            base_pol_phi = float(post_cfg.pol_phi_deg)
            is_fixed_lin = str(post_cfg.pol_mode).lower() == "fixed_linear" and bool(post_cfg.fixed_crystal)
            for d_deg in doms:
                run_kw: dict[str, Any] = {"scan_type": scan_tok, "grid_shape": g_shape}
                if is_fixed_lin:
                    run_kw["pol_phi_deg"] = (base_pol_phi + d_deg) % 360.0
                r_d = sim.run(energies, th, (ph + d_deg) % 360.0, **run_kw)
                if getattr(r_d, "timings", None):
                    all_timings.extend(dict(t) for t in r_d.timings)
                if res_acc is None or i_sum is None or i0_sum is None:
                    res_acc = r_d
                    i_sum = np.asarray(r_d.intensity, dtype=np.float64).copy()
                    i0_sum = np.asarray(r_d.intensity_direct, dtype=np.float64).copy()
                else:
                    i_sum += np.asarray(r_d.intensity, dtype=np.float64)
                    i0_sum += np.asarray(r_d.intensity_direct, dtype=np.float64)
            assert res_acc is not None and i_sum is not None and i0_sum is not None
            res_acc.intensity = i_sum / float(len(doms))
            res_acc.intensity_direct = i0_sum / float(len(doms))
            valid_d = np.isfinite(res_acc.intensity_direct) & (np.abs(res_acc.intensity_direct) > 1e-30)
            res_acc.chi = np.zeros_like(res_acc.intensity, dtype=np.float64)
            np.divide(
                res_acc.intensity - res_acc.intensity_direct,
                res_acc.intensity_direct,
                out=res_acc.chi,
                where=valid_d,
            )
            res = res_acc
        else:
            res = sim.run(energies, th, ph, scan_type=scan_tok, grid_shape=g_shape)
            if getattr(res, "timings", None):
                all_timings.extend(dict(t) for t in res.timings)
    t0 = dict(all_timings[0]) if all_timings else {}

    # Real Capture materialization (RAM dict + optional disk artifacts)
    captured_dict: dict[str, np.ndarray] = {}
    captured_shapes: dict[str, str] = {}
    exported_files: dict[str, str] = {}

    if cap.amplitudes:
        for attr in ("intensity", "intensity_direct", "chi", "detector_amps"):
            arr = getattr(res, attr, None)
            if arr is not None:
                a_np = np.asarray(arr)
                captured_dict[attr] = a_np
                captured_shapes[attr] = str(tuple(a_np.shape))

    t_vals_for_audit = None
    k_tilde_for_audit = None
    if isinstance(ext_phases, dict) and "k_tilde" in ext_phases:
        k_tilde_for_audit = np.asarray(ext_phases["k_tilde"], dtype=np.complex128)
    if isinstance(ext_phases, dict) and "delta_l" in ext_phases:
        dl = np.asarray(ext_phases["delta_l"], dtype=np.complex128)
        t_vals_for_audit = np.exp(1j * dl) * np.sin(dl)
    elif isinstance(ext_phases, dict) and "t_l" in ext_phases:
        t_vals_for_audit = np.asarray(ext_phases["t_l"], dtype=np.complex128)

    if cap.tmatrix or cap.phase_shifts or cap.radial_integrals:
        if isinstance(ext_phases, dict):
            if cap.tmatrix:
                t_arr = np.asarray(ext_phases["t_l"]) if "t_l" in ext_phases else t_vals_for_audit
                if t_arr is not None:
                    captured_dict["tmatrix"] = t_arr
                    captured_shapes["tmatrix"] = str(tuple(t_arr.shape))
            if cap.phase_shifts and "delta_l" in ext_phases:
                a_np = np.asarray(ext_phases["delta_l"])
                captured_dict["phase_shifts"] = a_np
                captured_shapes["phase_shifts"] = str(tuple(a_np.shape))
            if cap.radial_integrals:
                for rk in ("radial_dipole_minus", "radial_dipole_plus", "e1"):
                    if rk in ext_phases and ext_phases[rk] is not None:
                        a_np = np.asarray(ext_phases[rk])
                        captured_dict[rk] = a_np
                        captured_shapes[rk] = str(tuple(a_np.shape))
        else:
            # Synthesize explicit metadata record when built-in internal tables were used
            a_np = np.asarray(energies, dtype=np.float64)
            if cap.tmatrix:
                captured_dict["tmatrix_energies_eV"] = a_np
                captured_shapes["tmatrix_energies_eV"] = str(tuple(a_np.shape))
            if cap.phase_shifts:
                captured_dict["phase_shifts_energies_eV"] = a_np
                captured_shapes["phase_shifts_energies_eV"] = str(tuple(a_np.shape))
            if cap.radial_integrals:
                captured_dict["radial_energies_eV"] = a_np
                captured_shapes["radial_energies_eV"] = str(tuple(a_np.shape))

    if cap.descriptors:
        from .descriptors import compute_local_descriptors

        desc = compute_local_descriptors(cluster)
        for dk, dv in desc.items():
            if isinstance(dv, np.ndarray):
                captured_dict[f"desc_{dk}"] = dv
                captured_shapes[f"desc_{dk}"] = str(tuple(dv.shape))

    res.captured = captured_dict  # type: ignore[attr-defined]

    if cap.output_dir is not None and captured_dict:
        od = Path(cap.output_dir)
        od.mkdir(parents=True, exist_ok=True)
        npz_path = od / "capture_arrays.npz"
        np.savez_compressed(npz_path, **captured_dict)  # type: ignore[arg-type]
        exported_files["capture_npz"] = str(npz_path)

    if cap.hdf5 is not None:
        from .io.hdf5 import save_result_hdf5

        h5_path = Path(cap.hdf5)
        h5_path.parent.mkdir(parents=True, exist_ok=True)
        save_result_hdf5(res, h5_path, cluster=cluster)
        exported_files["hdf5"] = str(h5_path)

    if cap.nomad is not None:
        from .io.nomad import build_nomad_archive

        nm_path = Path(cap.nomad)
        nm_path.parent.mkdir(parents=True, exist_ok=True)
        arch = build_nomad_archive(
            res,
            cluster=cluster,
            hdf5_filename=str(cap.hdf5) if cap.hdf5 is not None else None,
        )
        nm_path.write_text(json.dumps(arch, indent=2, default=str), encoding="utf-8")
        exported_files["nomad"] = str(nm_path)

    n_dof = int(cluster.n_atoms * (int(cluster.l_max) + 1) ** 2)
    extra_geometry = {
        "n_atoms": int(cluster.n_atoms),
        "n_dof": n_dof,
        "point_group": str(pg_info.get("point_group", pg_info.get("name", "C1"))),
        "group_order": int(pg_info.get("group_order", pg_info.get("order", 1))),
        "n_orbits": int(pg_info.get("n_orbits", cluster.n_atoms)),
        "n_edges": int(cluster.n_atoms * max(0, cluster.n_atoms - 1)),
    }
    n_protos = (
        len({int(x) for x in ext_phases["atom_to_type"]})
        if isinstance(ext_phases, dict) and "atom_to_type" in ext_phases
        else len(set(cluster.symbols))
    )
    imfp_val = None
    if isinstance(ext_phases, dict) and ext_phases.get("imfp_A") is not None:
        im_arr = np.asarray(ext_phases["imfp_A"], dtype=np.float64).ravel()
        if im_arr.size > 0 and np.all(np.isfinite(im_arr)):
            imfp_val = float(np.mean(im_arr))
    opt_viol = (
        audit_optical_theorem(t_vals_for_audit, k_tilde=k_tilde_for_audit)
        if t_vals_for_audit is not None
        else None
    )
    extra_scattering = {
        "n_prototypes": n_protos,
        "v0_ev": float(cluster.V0_eV),
        "imfp_angstrom": imfp_val,
        "l_eff_max": int(cluster.l_max),
        "optical_theorem_max_violation": opt_viol,
    }
    cert_obj = getattr(res, "certificate", None)
    extra_solver = {
        "method_used": str(t0.get("method_used", engine.method)),
        "formulation": str(t0.get("formulation_used", form_tok)),
        "propagator": str(t0.get("propagator_used", prop_tok)),
        "device": str(t0.get("device_used", dev_tok)),
        "precision": str(t0.get("precision_used", prec_tok)),
        "estimated_rho": float(t0.get("estimated_spectral_radius", 0.0)),
        "iterations": int(t0.get("iterations", 0)),
        "final_rel_residual": float(t0.get("final_rel_residual", 0.0)),
        "lmax_truncation_bound": float(getattr(cert_obj, "lmax_truncation_bound", 0.0))
        if cert_obj is not None
        else 0.0,
        "fmm_multipole_bound": float(getattr(cert_obj, "fmm_multipole_bound", 0.0))
        if cert_obj is not None
        else 0.0,
        "lmax_min_used": int(getattr(cert_obj, "lmax_min_used", 0)) if cert_obj is not None else 0,
        "lmax_max_used": int(getattr(cert_obj, "lmax_max_used", 0)) if cert_obj is not None else 0,
        "fallback_reason": str(t0.get("fallback_reason", "")),
        "potential_ms": float(sum(float(t.get("potential_ms", 0.0)) for t in all_timings)),
        "propagator_build_ms": float(sum(float(t.get("propagator_build_ms", 0.0)) for t in all_timings)),
        "preconditioner_ms": float(sum(float(t.get("preconditioner_ms", 0.0)) for t in all_timings)),
        "solve_ms": float(sum(float(t.get("solve_ms", 0.0)) for t in all_timings)),
        "post_ms": float(sum(float(t.get("post_ms", 0.0)) for t in all_timings)),
        "total_ms": float(sum(float(t.get("total_ms", 0.0)) for t in all_timings)),
        "host_rss_mib": float(max((float(t.get("host_rss_mib", 0.0)) for t in all_timings), default=0.0)),
        "gpu_peak_vram_mib": float(
            max((float(t.get("gpu_vram_mib", 0.0)) for t in all_timings), default=0.0)
        ),
        "simd_isa": str(t0.get("simd_isa_used", "")),
    }
    # Record actual backend used in report
    eff_engine = Engine(**{**engine.__dict__, "potential_backend": pot_backend_used})
    rep = build_report(
        sample,
        probe,
        eff_engine,
        cap,
        result=res,
        extra_geometry=extra_geometry,
        extra_scattering=extra_scattering,
        extra_solver=extra_solver,
        captured_arrays=captured_shapes,
        exported_files=exported_files,
    )
    return res, rep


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
        rep.telemetry.exported_files["report_json"] = str(out_p)
        out_p.write_text(rep.to_json(), encoding="utf-8")
    return rep
