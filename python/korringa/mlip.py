"""Native universal MLIP (Machine Learning Interatomic Potential) physics priors for `korringa`.

Provides a unified, zero-top-level-overhead wrapper around foundation MLIPs
(MACE-MP-0 + D3BJ, CHGNet, MatterSim, SevenNet, ORB) as well as generic ASE
calculators and lightweight Python callables so Bayesian / hybrid photoelectron
diffraction optimization (`korringa.fit`) can be constrained directly by
interatomic energies and forces.

Strict Runtime Dependency Rule:
    Top-level imports use strictly Python >=3.11 stdlib and NumPy. Optional
    packages (`ase`, `torch`, `mace`, `chgnet`, `mattersim`, `sevenn`,
    `orb_models`) are imported lazily only inside calculator loader/relax
    methods.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


_VALID_BACKENDS = frozenset(
    {
        "mace_mp",
        "chgnet",
        "mattersim",
        "sevennet",
        "orb",
        "ase",
        "callable",
    }
)


@dataclass
class MLIPConfig:
    """Configuration for a universal MLIP physical prior."""

    backend: str = "mace_mp"
    model: str = "medium"
    device: str = "auto"
    dispersion: bool = True
    default_dtype: str = "float32"
    energy_weight: float = 0.25
    force_weight: float = 0.0
    energy_scale_eV: float = 0.10
    core_radius_A: Optional[float] = None
    adsorbate_symbols: Optional[Tuple[str, ...]] = None
    pbc: Tuple[bool, bool, bool] = (False, False, False)
    cell: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        tok = str(self.backend).strip().lower()
        if tok not in _VALID_BACKENDS:
            raise ValueError(
                f"Unsupported MLIP backend={self.backend!r}; expected one of {sorted(_VALID_BACKENDS)}"
            )
        self.backend = tok
        self.model = str(self.model).strip() or "medium"
        self.device = str(self.device).strip().lower() or "auto"
        self.dispersion = bool(self.dispersion)
        self.default_dtype = str(self.default_dtype).strip().lower() or "float32"
        self.energy_weight = float(self.energy_weight)
        self.force_weight = float(self.force_weight)
        self.energy_scale_eV = float(self.energy_scale_eV)
        if not math.isfinite(self.energy_weight) or self.energy_weight < 0.0:
            raise ValueError(f"energy_weight must be finite and >= 0, got {self.energy_weight!r}")
        if not math.isfinite(self.force_weight) or self.force_weight < 0.0:
            raise ValueError(f"force_weight must be finite and >= 0, got {self.force_weight!r}")
        if not math.isfinite(self.energy_scale_eV) or self.energy_scale_eV <= 0.0:
            raise ValueError(f"energy_scale_eV must be finite and > 0, got {self.energy_scale_eV!r}")
        if self.core_radius_A is not None:
            r_c = float(self.core_radius_A)
            if not math.isfinite(r_c) or r_c <= 0.0:
                raise ValueError(f"core_radius_A must be finite and > 0, got {self.core_radius_A!r}")
            self.core_radius_A = r_c
        if self.adsorbate_symbols is not None:
            self.adsorbate_symbols = tuple(str(s).strip() for s in self.adsorbate_symbols if str(s).strip())
        if len(self.pbc) != 3:
            raise ValueError(f"pbc must be a 3-tuple of bools, got {self.pbc!r}")
        self.pbc = (bool(self.pbc[0]), bool(self.pbc[1]), bool(self.pbc[2]))
        if self.cell is not None:
            arr = np.asarray(self.cell, dtype=np.float64)
            if arr.shape != (3, 3) and arr.shape != (3,):
                raise ValueError(f"cell must have shape (3, 3) or (3,), got {arr.shape}")
            self.cell = arr.copy()


@dataclass
class MLIPEval:
    """Single MLIP energy/force evaluation summary."""

    energy_eV: float
    energy_per_atom_eV: float
    delta_energy_eV: float
    fmax_eV_A: float
    frms_eV_A: float
    penalty: float
    wall_s: float
    backend: str
    n_atoms: int
    n_core: int

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _resolve_device(device: str) -> str:
    dev = str(device).strip().lower()
    if dev != "auto":
        return dev
    try:
        import torch  # type: ignore[import-not-found]

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _extract_structure(obj: Any) -> Tuple[np.ndarray, List[str], int]:
    """Extract real-atom ``(positions, symbols, emitter_index)`` from Cluster, Atoms, or dict."""
    if isinstance(obj, Mapping):
        pos = np.asarray(obj["positions"], dtype=np.float64)
        syms = [str(s).strip() for s in obj["symbols"]]
        z_arr = np.asarray(obj["z_atomic"], dtype=np.int32) if "z_atomic" in obj else None
        em_idx = int(obj.get("emitter_index", 0))
    elif hasattr(obj, "get_positions") and hasattr(obj, "get_chemical_symbols"):
        pos = np.asarray(obj.get_positions(), dtype=np.float64)
        syms = [str(s).strip() for s in obj.get_chemical_symbols()]
        z_arr = (
            np.asarray(obj.get_atomic_numbers(), dtype=np.int32)
            if hasattr(obj, "get_atomic_numbers")
            else None
        )
        em_idx = int(getattr(obj, "emitter_index", 0))
    elif hasattr(obj, "positions") and hasattr(obj, "symbols"):
        pos = np.asarray(obj.positions, dtype=np.float64)
        syms = [str(s).strip() for s in obj.symbols]
        z_arr = np.asarray(obj.z_atomic, dtype=np.int32) if hasattr(obj, "z_atomic") else None
        em_idx = int(getattr(obj, "emitter_index", 0))
    else:
        raise TypeError(f"Expected korringa.Cluster, ase.Atoms, or dict; got {type(obj).__name__}")

    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"positions must have shape (N, 3), got {pos.shape}")
    if len(syms) != pos.shape[0]:
        raise ValueError(f"symbols length ({len(syms)}) != positions count ({pos.shape[0]})")

    # Drop empty spheres (Z=0 / X / ES / EMPTY)
    keep: List[int] = []
    for i, sym in enumerate(syms):
        is_empty = sym.upper() in ("X", "ES", "EMPTY") or (z_arr is not None and int(z_arr[i]) == 0)
        if not is_empty:
            keep.append(i)
    if len(keep) == pos.shape[0]:
        em_clamped = max(0, min(pos.shape[0] - 1, em_idx)) if pos.shape[0] else 0
        return pos, syms, em_clamped
    if not keep:
        return np.zeros((0, 3), dtype=np.float64), [], 0
    em_new = keep.index(em_idx) if em_idx in keep else 0
    return pos[keep], [syms[i] for i in keep], em_new


def _to_ase_atoms(cluster_or_atoms: Any, config: MLIPConfig) -> Tuple[Any, int]:
    """Convert cluster/dict/Atoms into a detached ``ase.Atoms`` copy plus emitter index."""
    try:
        from ase import Atoms  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "ase is required for ASE/MLIP calculator evaluation; install with `pip install ase`."
        ) from exc

    is_atoms = (
        hasattr(cluster_or_atoms, "copy")
        and hasattr(cluster_or_atoms, "get_chemical_symbols")
        and hasattr(cluster_or_atoms, "set_cell")
    )
    if is_atoms:
        atoms = cluster_or_atoms.copy()
        em_idx = int(getattr(cluster_or_atoms, "emitter_index", 0))
    else:
        pos, syms, em_idx = _extract_structure(cluster_or_atoms)
        atoms = Atoms(symbols=syms, positions=pos)

    if any(config.pbc):
        atoms.set_pbc(config.pbc)
    if config.cell is not None:
        atoms.set_cell(config.cell)
    return atoms, max(0, min(len(atoms) - 1, em_idx)) if len(atoms) else 0


def load_mlip_calculator(config: MLIPConfig, calculator: Any = None) -> Any:
    """Lazy-load a universal MLIP calculator matching ``config.backend``."""
    backend = config.backend
    if backend == "callable":
        if not callable(calculator):
            raise ValueError(
                "backend='callable' requires passing a callable(positions, symbols) -> (energy, forces)"
            )
        return calculator
    if backend == "ase":
        if calculator is None:
            raise ValueError("backend='ase' requires passing an ASE Calculator instance via `calculator=`")
        return calculator
    if calculator is not None:
        return calculator

    dev = _resolve_device(config.device)
    if backend == "mace_mp":
        try:
            from mace.calculators import mace_mp  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "mace-torch is required for backend='mace_mp'; install with `pip install 'korringa[mlip]'` or `pip install mace-torch torch-dftd`."
            ) from exc
        return mace_mp(
            model=config.model,
            dispersion=config.dispersion,
            default_dtype=config.default_dtype,
            device=dev,
        )
    if backend == "chgnet":
        try:
            from chgnet.model.dynamics import CHGNetCalculator  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "chgnet is required for backend='chgnet'; install with `pip install chgnet`."
            ) from exc
        return CHGNetCalculator(use_device=dev)
    if backend == "mattersim":
        try:
            from mattersim.forcefield import MatterSimCalculator  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "mattersim is required for backend='mattersim'; install with `pip install mattersim`."
            ) from exc
        return MatterSimCalculator(device=dev)
    if backend == "sevennet":
        try:
            from sevenn.calculator import SevenNetCalculator  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "sevenn is required for backend='sevennet'; install with `pip install sevenn`."
            ) from exc
        return SevenNetCalculator(model=config.model, device=dev)
    if backend == "orb":
        try:
            from orb_models.forcefield import pretrained  # type: ignore[import-not-found]
            from orb_models.forcefield.calculator import ORBCalculator  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "orb-models is required for backend='orb'; install with `pip install orb-models`."
            ) from exc
        loader = getattr(pretrained, config.model, None)
        if loader is None:
            loader = pretrained.orb_v2
        return ORBCalculator(loader(device=dev), device=dev)
    raise ValueError(f"Unsupported MLIP backend={backend!r}")


def pareto_frontier(
    records: Sequence[Mapping[str, Any]],
    exp_key: str = "r_exp",
    energy_key: str = "energy_per_atom_eV",
) -> List[int]:
    """Return sorted indices of non-dominated points minimizing ``(exp_key, energy_key)``."""
    valid: List[Tuple[int, float, float]] = []
    for idx, rec in enumerate(records):
        if exp_key not in rec or energy_key not in rec:
            continue
        r_v = float(rec[exp_key])
        e_v = float(rec[energy_key])
        if math.isfinite(r_v) and math.isfinite(e_v):
            valid.append((idx, r_v, e_v))
    if not valid:
        return []

    frontier: List[int] = []
    for i_idx, ri, ei in valid:
        dominated = False
        for j_idx, rj, ej in valid:
            if j_idx == i_idx:
                continue
            if (rj <= ri and ej <= ei) and (rj < ri or ej < ei):
                dominated = True
                break
        if not dominated:
            frontier.append(i_idx)
    frontier.sort(key=lambda idx: (float(records[idx][exp_key]), float(records[idx][energy_key])))
    return frontier


class MLIPPrior:
    """Physics-informed interatomic energy/force prior compatible with `korringa.fit`."""

    def __init__(
        self,
        config: Optional[MLIPConfig] = None,
        calculator: Any = None,
        e_ref_eV: Optional[float] = None,
    ) -> None:
        self.config = MLIPConfig() if config is None else config
        self._calculator = calculator
        self.e_ref_eV: Optional[float] = None if e_ref_eV is None else float(e_ref_eV)
        self.history: List[Dict[str, Any]] = []

    @property
    def calculator(self) -> Any:
        if self._calculator is None:
            self._calculator = load_mlip_calculator(self.config)
        return self._calculator

    def evaluate(
        self,
        cluster_or_atoms: Any,
        *,
        e_ref_eV: Optional[float] = None,
    ) -> MLIPEval:
        """Evaluate total energy, normalized energy, and interior-masked forces."""
        t0 = time.perf_counter()
        calc = self.calculator

        if self.config.backend == "callable":
            pos, syms, em_idx = _extract_structure(cluster_or_atoms)
            n_atoms = pos.shape[0]
            out = calc(pos, syms)
            if isinstance(out, tuple) and len(out) == 2:
                e_tot = float(np.asarray(out[0], dtype=np.float64).item())
                f_raw = out[1]
            else:
                e_tot = float(np.asarray(out, dtype=np.float64).item())
                f_raw = None
            forces = None if f_raw is None else np.asarray(f_raw, dtype=np.float64)
        else:
            atoms, em_idx = _to_ase_atoms(cluster_or_atoms, self.config)
            pos = np.asarray(atoms.get_positions(), dtype=np.float64)
            syms = list(atoms.get_chemical_symbols())
            n_atoms = len(atoms)
            atoms.calc = calc
            e_tot = float(atoms.get_potential_energy())
            try:
                forces = np.asarray(atoms.get_forces(), dtype=np.float64)
            except Exception:
                forces = None

        dt = time.perf_counter() - t0
        if self.config.adsorbate_symbols:
            ads_set = set(self.config.adsorbate_symbols)
            n_norm = sum(1 for s in syms if s in ads_set)
            if n_norm <= 0:
                n_norm = max(n_atoms, 1)
        else:
            n_norm = max(n_atoms, 1)
        e_per = e_tot / float(n_norm)

        ref = self.e_ref_eV if e_ref_eV is None else float(e_ref_eV)
        if ref is None:
            ref = e_per
            self.e_ref_eV = ref
        delta_e = e_per - ref

        if forces is not None and forces.shape == (n_atoms, 3) and n_atoms > 0:
            if self.config.core_radius_A is not None:
                center = pos[em_idx]
                dists = np.linalg.norm(pos - center[None, :], axis=1)
                mask = dists <= float(self.config.core_radius_A)
                if not bool(np.any(mask)):
                    mask = np.ones(n_atoms, dtype=bool)
            else:
                mask = np.ones(n_atoms, dtype=bool)
            f_core = forces[mask]
            f_norms = np.linalg.norm(f_core, axis=1)
            n_core = int(np.sum(mask))
            fmax = float(np.max(f_norms)) if f_norms.size else 0.0
            frms = float(np.sqrt(np.mean(f_norms**2))) if f_norms.size else 0.0
        else:
            n_core = n_atoms
            fmax = 0.0
            frms = 0.0

        pen = (
            self.config.energy_weight * max(0.0, delta_e) / self.config.energy_scale_eV
            + self.config.force_weight * frms
        )
        return MLIPEval(
            energy_eV=e_tot,
            energy_per_atom_eV=e_per,
            delta_energy_eV=delta_e,
            fmax_eV_A=fmax,
            frms_eV_A=frms,
            penalty=float(pen),
            wall_s=float(dt),
            backend=self.config.backend,
            n_atoms=n_atoms,
            n_core=n_core,
        )

    def penalty(self, cluster_or_atoms: Any) -> Tuple[float, MLIPEval]:
        """Compute scalar prior penalty and record evaluation in ``self.history``."""
        ev = self.evaluate(cluster_or_atoms)
        self.history.append(ev.as_dict())
        return ev.penalty, ev

    def relax(
        self,
        cluster_or_atoms: Any,
        *,
        fmax: float = 0.05,
        steps: int = 40,
        fix_symbols: Optional[Sequence[str]] = None,
    ) -> Tuple[Any, MLIPEval]:
        """Relax atomic positions with ASE ``LBFGS`` under the configured MLIP."""
        if self.config.backend == "callable":
            raise ValueError("relax() requires an ASE-compatible calculator backend, not 'callable'")
        try:
            from ase.constraints import FixAtoms  # type: ignore[import-not-found]
            from ase.optimize import LBFGS  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "ase is required for MLIPPrior.relax(); install with `pip install ase`."
            ) from exc

        atoms, _ = _to_ase_atoms(cluster_or_atoms, self.config)
        if fix_symbols:
            fs = {str(s).strip() for s in fix_symbols}
            idx_fix = [i for i, sym in enumerate(atoms.get_chemical_symbols()) if sym in fs]
            if idx_fix:
                atoms.set_constraint(FixAtoms(indices=idx_fix))
        atoms.calc = self.calculator
        opt = LBFGS(atoms, logfile=None)  # type: ignore[arg-type]
        opt.run(fmax=float(fmax), steps=int(steps))
        ev = self.evaluate(atoms)
        return atoms, ev

    def summary(self, records: Optional[Sequence[Mapping[str, Any]]] = None) -> Dict[str, Any]:
        """Return JSON-serializable summary including Pareto indices if ``r_exp`` is present."""
        src = self.history if records is None else records
        return {
            "backend": self.config.backend,
            "model": self.config.model,
            "dispersion": self.config.dispersion,
            "energy_weight": self.config.energy_weight,
            "force_weight": self.config.force_weight,
            "energy_scale_eV": self.config.energy_scale_eV,
            "e_ref_eV": self.e_ref_eV,
            "n_evals": len(src),
            "pareto_indices": pareto_frontier(src, exp_key="r_exp", energy_key="energy_per_atom_eV"),
            "history": [dict(r) for r in src],
        }


__all__ = [
    "MLIPConfig",
    "MLIPEval",
    "MLIPPrior",
    "load_mlip_calculator",
    "pareto_frontier",
]
