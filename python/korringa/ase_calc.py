"""ASE-compatible calculator interface for `korringa` (strictly NumPy + stdlib at import time).

`ase` is NEVER imported at module load time. Calling `.as_ase_calculator()` or
`.to_ase_calculator()` lazily imports `ase.calculators.calculator.Calculator` so
`atoms.calc = calc.as_ase_calculator()` works natively with `ase.Atoms` and ASE
optimizers (`BFGS`, `FIRE`, etc.) while keeping `import korringa` zero-dependency.
"""

from __future__ import annotations

from dataclasses import asdict
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from .config import (
    FmmConfig,
    PostConfig,
    PotentialConfig,
    PropagatorConfig,
    SolverConfig,
)
from .crystal import (
    Cluster,
    DIRTY_ALL,
    DIRTY_NONE,
    DIRTY_POSITIONS,
    DIRTY_PROPAGATOR,
)


def _extract_atoms_state(
    atoms: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Extract (positions, atomic_numbers, cell, pbc, symbols) from ASE Atoms or korringa Structure/Cluster."""
    if hasattr(atoms, "get_positions"):
        pos = np.asarray(atoms.get_positions(), dtype=np.float64)
    else:
        pos = np.asarray(atoms.positions, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"Expected positions shape (N, 3), got {pos.shape}")
    if not np.all(np.isfinite(pos)):
        raise ValueError("Atomic positions contain non-finite values (NaN or Inf)")

    if hasattr(atoms, "get_atomic_numbers"):
        nums = np.asarray(atoms.get_atomic_numbers(), dtype=np.int32).ravel()
    else:
        nums = np.asarray(atoms.z_atomic, dtype=np.int32).ravel()

    if hasattr(atoms, "get_chemical_symbols"):
        syms = [str(s) for s in atoms.get_chemical_symbols()]
    else:
        syms = [str(s) for s in atoms.symbols]

    if hasattr(atoms, "get_cell"):
        cell = np.asarray(atoms.get_cell(), dtype=np.float64).reshape(3, 3)
    else:
        raw_cell = getattr(atoms, "cell", None)
        cell = np.zeros((3, 3), dtype=np.float64) if raw_cell is None else np.asarray(raw_cell, dtype=np.float64).reshape(3, 3)

    if hasattr(atoms, "get_pbc"):
        pbc = np.asarray(atoms.get_pbc(), dtype=bool).ravel()
    else:
        raw_pbc = getattr(atoms, "pbc", (False, False, False))
        pbc = np.asarray(raw_pbc, dtype=bool).ravel()
    if pbc.size != 3:
        pbc = np.resize(pbc, 3).astype(bool)

    return (
        np.ascontiguousarray(pos, dtype=np.float64),
        np.ascontiguousarray(nums, dtype=np.int32),
        np.ascontiguousarray(cell, dtype=np.float64),
        np.ascontiguousarray(pbc, dtype=bool),
        syms,
    )


class KorringaASECalculator:
    """Zero-dependency ASE-compatible PED calculator with dirty-flag tracking and adjoint forces."""

    implemented_properties: List[str] = ["intensity", "energy", "forces"]
    default_parameters: Dict[str, Any] = {
        "ke_eV": 150.0,
        "theta_deg": (0.0, 15.0, 30.0, 45.0, 60.0),
        "phi_deg": 0.0,
        "emitter_index": 0,
        "core_level": "3p",
        "l_max": 10,
        "V0_eV": 10.0,
        "temperature_K": 300.0,
    }

    def __init__(
        self,
        cluster_template: Optional[Cluster] = None,
        ke_eV: float = 150.0,
        theta_deg: Sequence[float] = (0.0, 15.0, 30.0, 45.0, 60.0),
        phi_deg: Union[float, Sequence[float]] = 0.0,
        potential_config: Optional[PotentialConfig] = None,
        solver_config: Optional[SolverConfig] = None,
        post_config: Optional[PostConfig] = None,
        propagator_config: Optional[PropagatorConfig] = None,
        fmm_config: Optional[FmmConfig] = None,
        external_phases: Optional[Any] = None,
        dft_grid: Optional[Any] = None,
        target_intensity: Optional[Sequence[float]] = None,
        weights: Optional[Sequence[float]] = None,
        **kwargs: Any,
    ) -> None:
        ke_val = float(ke_eV)
        if not math.isfinite(ke_val) or ke_val <= 0.0:
            raise ValueError(f"ke_eV must be finite and > 0, got {ke_eV!r}")

        th_arr = np.atleast_1d(np.asarray(theta_deg, dtype=np.float64)).ravel()
        if th_arr.size == 0 or not np.all(np.isfinite(th_arr)):
            raise ValueError("theta_deg must be non-empty and finite")
        if isinstance(phi_deg, (int, float, np.integer, np.floating)) and not isinstance(phi_deg, bool):
            ph_arr = np.full_like(th_arr, float(phi_deg))
        else:
            ph_arr = np.atleast_1d(np.asarray(phi_deg, dtype=np.float64)).ravel()
        if ph_arr.shape != th_arr.shape or not np.all(np.isfinite(ph_arr)):
            raise ValueError(
                f"phi_deg shape {ph_arr.shape} must match theta_deg shape {th_arr.shape} and be finite"
            )

        self.cluster_template: Optional[Cluster] = (
            None if cluster_template is None else cluster_template.copy()
        )
        self.ke_eV: float = ke_val
        self.theta_deg: np.ndarray = np.ascontiguousarray(th_arr, dtype=np.float64)
        self.phi_deg: np.ndarray = np.ascontiguousarray(ph_arr, dtype=np.float64)

        default_lmax = (
            int(self.cluster_template.l_max)
            if self.cluster_template is not None
            else int(kwargs.get("l_max", self.default_parameters["l_max"]))
        )
        self.potential_config: PotentialConfig = (
            PotentialConfig(l_max=default_lmax)
            if potential_config is None
            else PotentialConfig(**asdict(potential_config))
        )
        self.propagator_config: PropagatorConfig = (
            PropagatorConfig()
            if propagator_config is None
            else PropagatorConfig(**asdict(propagator_config))
        )
        self.fmm_config: FmmConfig = (
            FmmConfig() if fmm_config is None else FmmConfig(**asdict(fmm_config))
        )
        self.solver_config: SolverConfig = (
            SolverConfig()
            if solver_config is None
            else SolverConfig(**asdict(solver_config))
        )
        self.post_config: PostConfig = (
            PostConfig() if post_config is None else PostConfig(**asdict(post_config))
        )

        # Apply convenient keyword overrides without mutating caller configs.
        if "device" in kwargs and kwargs["device"] is not None:
            dev = str(kwargs["device"])
            for cfg in (
                self.potential_config,
                self.propagator_config,
                self.fmm_config,
                self.solver_config,
                self.post_config,
            ):
                cfg.device = dev
        if "method" in kwargs and kwargs["method"] is not None:
            self.solver_config.method = str(kwargs["method"])
        if "formulation" in kwargs and kwargs["formulation"] is not None:
            self.solver_config.formulation = str(kwargs["formulation"])
        if "tol" in kwargs and kwargs["tol"] is not None:
            self.solver_config.tol = float(kwargs["tol"])
        if "precision" in kwargs and kwargs["precision"] is not None:
            prec = str(kwargs["precision"])
            self.propagator_config.precision = prec
            self.fmm_config.precision = prec
            self.solver_config.precision = prec
        if "propagator" in kwargs and kwargs["propagator"] is not None:
            self.propagator_config.mode = str(kwargs["propagator"])

        self.external_phases = external_phases
        self.dft_grid = dft_grid
        self.target_intensity: Optional[np.ndarray] = (
            None
            if target_intensity is None
            else np.ascontiguousarray(target_intensity, dtype=np.float64).ravel()
        )
        self.weights: Optional[np.ndarray] = (
            None
            if weights is None
            else np.ascontiguousarray(weights, dtype=np.float64).ravel()
        )
        if self.target_intensity is not None and self.target_intensity.size != self.theta_deg.size:
            raise ValueError(
                f"target_intensity length {self.target_intensity.size} != theta_deg length {self.theta_deg.size}"
            )
        if self.weights is not None and self.weights.size != self.theta_deg.size:
            raise ValueError(
                f"weights length {self.weights.size} != theta_deg length {self.theta_deg.size}"
            )

        self.parameters: Dict[str, Any] = {
            "ke_eV": self.ke_eV,
            "theta_deg": self.theta_deg.tolist(),
            "phi_deg": self.phi_deg.tolist(),
            "emitter_index": int(
                kwargs.get(
                    "emitter_index",
                    self.cluster_template.emitter_index
                    if self.cluster_template is not None
                    else self.default_parameters["emitter_index"],
                )
            ),
            "core_level": str(
                kwargs.get(
                    "core_level",
                    self.cluster_template.emitter.core_level
                    if self.cluster_template is not None
                    else self.default_parameters["core_level"],
                )
            ),
            "l_max": int(default_lmax),
            "V0_eV": float(
                kwargs.get(
                    "V0_eV",
                    self.cluster_template.V0_eV
                    if self.cluster_template is not None
                    else self.default_parameters["V0_eV"],
                )
            ),
            "temperature_K": float(
                kwargs.get(
                    "temperature_K",
                    self.cluster_template.temperature_K
                    if self.cluster_template is not None
                    else self.default_parameters["temperature_K"],
                )
            ),
        }
        for k, v in kwargs.items():
            if k not in self.parameters:
                self.parameters[k] = v

        self.name: str = "korringa"
        self.results: Dict[str, Any] = {}
        self.atoms: Optional[Any] = None
        self._cached_state: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None
        self._active_cluster: Optional[Cluster] = None
        self._dirty_mask: int = DIRTY_ALL

    @property
    def dirty_mask(self) -> int:
        return int(self._dirty_mask)

    @dirty_mask.setter
    def dirty_mask(self, value: int) -> None:
        self._dirty_mask = int(value)

    def reset(self) -> None:
        """Clear cached results and reset dirty flags."""
        self.results.clear()
        self.atoms = None
        self._cached_state = None
        self._active_cluster = None
        self._dirty_mask = DIRTY_ALL

    def set(self, **kwargs: Any) -> Dict[str, Any]:
        """Update calculator parameters (ASE ``Calculator.set`` contract)."""
        changed: Dict[str, Any] = {}
        for k, v in kwargs.items():
            if k not in self.parameters or self.parameters[k] != v:
                changed[k] = v
                self.parameters[k] = v
        if "ke_eV" in changed:
            self.ke_eV = float(changed["ke_eV"])
        if "theta_deg" in changed:
            self.theta_deg = np.atleast_1d(np.asarray(changed["theta_deg"], dtype=np.float64)).ravel()
        if "phi_deg" in changed:
            ph = changed["phi_deg"]
            self.phi_deg = (
                np.full_like(self.theta_deg, float(ph))
                if np.ndim(ph) == 0
                else np.atleast_1d(np.asarray(ph, dtype=np.float64)).ravel()
            )
        if changed:
            self._dirty_mask = DIRTY_ALL
            self.results.clear()
        return changed

    def todict(self, skip_default: bool = True) -> Dict[str, Any]:  # noqa: ARG002
        return dict(self.parameters)

    def check_state(self, atoms: Any, tol: float = 1e-12) -> List[str]:
        """Compare ``atoms`` against cached state, returning ASE change keys and updating ``dirty_mask``."""
        if self._cached_state is None:
            self._dirty_mask = DIRTY_ALL
            return ["positions", "numbers", "cell", "pbc"]

        pos, nums, cell, pbc, _ = _extract_atoms_state(atoms)
        prev_pos, prev_nums, prev_cell, prev_pbc = self._cached_state

        changes: List[str] = []
        if nums.shape != prev_nums.shape or bool(np.any(nums != prev_nums)):
            changes.append("numbers")
            self._dirty_mask = DIRTY_ALL

        pos_drifted = pos.shape != prev_pos.shape or (
            pos.size > 0 and float(np.max(np.abs(pos - prev_pos))) > float(tol)
        )
        if pos_drifted:
            changes.append("positions")
            if "numbers" not in changes:
                self._dirty_mask |= DIRTY_POSITIONS | DIRTY_PROPAGATOR

        if cell.shape != prev_cell.shape or float(np.max(np.abs(cell - prev_cell))) > float(tol):
            changes.append("cell")
            self._dirty_mask |= DIRTY_PROPAGATOR

        if pbc.shape != prev_pbc.shape or bool(np.any(pbc != prev_pbc)):
            changes.append("pbc")
            self._dirty_mask |= DIRTY_PROPAGATOR

        return changes

    def calculation_required(self, atoms: Any, properties: Sequence[str]) -> bool:
        changes = self.check_state(atoms)
        return (
            bool(changes)
            or (self._dirty_mask != DIRTY_NONE)
            or any(p not in self.results for p in properties)
        )

    def _build_or_update_cluster(
        self,
        atoms: Any,
        pos: np.ndarray,
        nums: np.ndarray,
        syms: List[str],
    ) -> Cluster:
        info = getattr(atoms, "info", None)
        info_z = info.get("z_surf") if isinstance(info, dict) else None
        z_surf_val: Optional[float] = None if info_z is None else float(info_z)

        if (
            self._active_cluster is not None
            and self._active_cluster.n_atoms == nums.size
            and np.array_equal(self._active_cluster.z_atomic, nums)
        ):
            self._active_cluster.update_positions(pos, z_surf=z_surf_val)
            return self._active_cluster

        if (
            self.cluster_template is not None
            and self.cluster_template.n_atoms == nums.size
            and np.array_equal(self.cluster_template.z_atomic, nums)
        ):
            cl = self.cluster_template.copy()
            cl.update_positions(pos, z_surf=z_surf_val)
            self._active_cluster = cl
            return cl

        info_em = info.get("emitter_index") if isinstance(info, dict) else None
        em_idx = int(
            info_em
            if info_em is not None
            else self.parameters.get("emitter_index", 0)
        )
        if not (0 <= em_idx < nums.size):
            em_idx = 0
        cl = Cluster(
            positions=pos,
            symbols=syms,
            emitter_index=em_idx,
            l_max=int(self.parameters.get("l_max", self.potential_config.l_max)),
            z_surf=z_surf_val,
            V0_eV=float(self.parameters.get("V0_eV", 10.0)),
            temperature_K=float(self.parameters.get("temperature_K", 300.0)),
            core_level=str(self.parameters.get("core_level", "3p")),
        )
        self._active_cluster = cl
        return cl

    def _compute_loss_from_intensity(self, intensity: np.ndarray) -> float:
        inten_f = np.asarray(intensity, dtype=np.float64).ravel()
        if self.target_intensity is None:
            return float(np.sum(inten_f))
        diff = inten_f - self.target_intensity
        if self.weights is None:
            return float(0.5 * np.sum(diff * diff))
        return float(0.5 * np.sum(self.weights * diff * diff))

    def calculate(
        self,
        atoms: Optional[Any] = None,
        properties: Sequence[str] = ("intensity",),
        system_changes: Optional[Sequence[str]] = None,  # noqa: ARG002
    ) -> None:
        """Execute Korringa forward simulation (and adjoint gradients if ``'forces'`` requested)."""
        import korringa as _kp  # Lazy import avoids circular startup import

        target_atoms = self.atoms if atoms is None else atoms
        if target_atoms is None:
            raise ValueError("No atoms provided and no atoms cached on calculator")

        pos, nums, cell, pbc, syms = _extract_atoms_state(target_atoms)
        cluster = self._build_or_update_cluster(target_atoms, pos, nums, syms)
        props = tuple(properties)

        if "forces" in props:
            solv_cfg = SolverConfig(**asdict(self.solver_config))
            if solv_cfg.tol > 1e-8:
                solv_cfg.tol = 1e-8
            grad_res = _kp.compute_adjoint_gradients(
                cluster,
                [self.ke_eV],
                self.theta_deg,
                self.phi_deg,
                potential_config=self.potential_config,
                propagator_config=self.propagator_config,
                solver_config=solv_cfg,
                post_config=self.post_config,
                target_intensity=self.target_intensity,
                weights=self.weights,
                external_phases=self.external_phases,
                dft_grid=self.dft_grid,
            )
            inten = np.asarray(grad_res["intensity"], dtype=np.float64).ravel()
            self.results = {
                "intensity": inten,
                "intensity_direct": np.asarray(grad_res["intensity_direct"], dtype=np.float64).ravel(),
                "chi": np.asarray(grad_res["chi"], dtype=np.float64).ravel(),
                "energy": float(grad_res["loss"]),
                "forces": -np.asarray(grad_res["grad_R"], dtype=np.float64),
            }
        else:
            sim_res = _kp.simulate(
                cluster,
                [self.ke_eV],
                self.theta_deg,
                self.phi_deg,
                potential_config=self.potential_config,
                propagator_config=self.propagator_config,
                fmm_config=self.fmm_config,
                solver_config=self.solver_config,
                post_config=self.post_config,
                external_phases=self.external_phases,
                dft_grid=self.dft_grid,
            )
            inten = np.asarray(sim_res.intensity, dtype=np.float64).ravel()
            self.results = {
                "intensity": inten,
                "intensity_direct": np.asarray(sim_res.intensity_direct, dtype=np.float64).ravel(),
                "chi": np.asarray(sim_res.chi, dtype=np.float64).ravel(),
                "energy": self._compute_loss_from_intensity(inten),
                "simulation_result": sim_res,
            }

        self._cached_state = (pos.copy(), nums.copy(), cell.copy(), pbc.copy())
        self.atoms = target_atoms.copy() if hasattr(target_atoms, "copy") else target_atoms
        cluster.clear_dirty(DIRTY_ALL)
        self._dirty_mask = DIRTY_NONE

    def get_property(
        self,
        name: str,
        atoms: Optional[Any] = None,
        allow_calculation: bool = True,
    ) -> Any:
        if name not in self.implemented_properties:
            raise NotImplementedError(
                f"Property {name!r} is not implemented by {self.__class__.__name__}"
            )
        target_atoms = self.atoms if atoms is None else atoms
        if target_atoms is None:
            raise ValueError("No atoms provided and no atoms cached on calculator")

        changes = self.check_state(target_atoms)
        need_calc = (
            bool(changes)
            or (self._dirty_mask != DIRTY_NONE)
            or (name not in self.results)
        )
        if need_calc:
            if not allow_calculation:
                return None
            req_props = ["intensity", "energy", "forces"] if name == "forces" else ["intensity", "energy"]
            self.calculate(target_atoms, properties=req_props, system_changes=changes)

        val = self.results[name]
        return val.copy() if isinstance(val, np.ndarray) else val

    def get_potential_energy(
        self,
        atoms: Optional[Any] = None,
        force_consistent: bool = False,  # noqa: ARG002
    ) -> float:
        return float(self.get_property("energy", atoms=atoms))

    def get_forces(self, atoms: Optional[Any] = None) -> np.ndarray:
        return np.asarray(self.get_property("forces", atoms=atoms), dtype=np.float64)

    def get_intensity(self, atoms: Optional[Any] = None) -> np.ndarray:
        return np.asarray(self.get_property("intensity", atoms=atoms), dtype=np.float64)

    def get_stress(self, atoms: Optional[Any] = None) -> np.ndarray:  # noqa: ARG002
        raise NotImplementedError("Stress tensor is not implemented for finite PED clusters")

    def get_spin_polarized(self) -> bool:
        return False

    def as_ase_calculator(self) -> Any:
        """Return a real ``ase.calculators.calculator.Calculator`` subclass wrapping ``self``."""
        try:
            from ase.calculators.calculator import (  # type: ignore[import-not-found]
                Calculator as _ASECalculator,
                PropertyNotImplementedError as _ASEPropertyNotImplementedError,
                all_changes as _all_changes,
            )
        except ImportError as exc:
            raise ImportError(
                "KorringaASECalculator.as_ase_calculator() requires `ase` (`pip install ase`)."
            ) from exc

        inner = self

        class _KorringaASEAdapter(_ASECalculator):
            implemented_properties = list(inner.implemented_properties)
            default_parameters = dict(inner.default_parameters)
            name = "korringa"  # type: ignore[assignment]

            def __init__(self) -> None:
                super().__init__(**inner.parameters)
                self._inner = inner
                self.results = inner.results

            @property
            def dirty_mask(self) -> int:
                return self._inner.dirty_mask

            def check_state(self, atoms: Any, tol: float = 1e-12) -> List[str]:
                return self._inner.check_state(atoms, tol=tol)

            def calculation_required(self, atoms: Any, properties: Sequence[str]) -> bool:
                return self._inner.calculation_required(atoms, properties)

            def calculate(
                self,
                atoms: Optional[Any] = None,
                properties: Optional[Sequence[str]] = None,
                system_changes: Optional[Sequence[str]] = None,
            ) -> None:
                self._inner.calculate(
                    atoms=atoms,
                    properties=("energy",) if properties is None else properties,
                    system_changes=_all_changes if system_changes is None else system_changes,
                )
                self.results = self._inner.results
                self.atoms = self._inner.atoms

            def get_property(
                self,
                name: str,
                atoms: Optional[Any] = None,
                allow_calculation: bool = True,
            ) -> Any:
                if name not in self.implemented_properties:
                    raise _ASEPropertyNotImplementedError(
                        f"{name} property not implemented"
                    )
                res = self._inner.get_property(
                    name, atoms=atoms, allow_calculation=allow_calculation
                )
                self.results = self._inner.results
                self.atoms = self._inner.atoms
                return res

            def get_intensity(self, atoms: Optional[Any] = None) -> np.ndarray:
                return np.asarray(self.get_property("intensity", atoms=atoms), dtype=np.float64)

            def reset(self) -> None:
                self._inner.reset()
                self.results = self._inner.results
                self.atoms = None

            def todict(self, skip_default: bool = True) -> Dict[str, Any]:
                return self._inner.todict(skip_default=skip_default)

        return _KorringaASEAdapter()

    def to_ase_calculator(self) -> Any:
        """Alias for :meth:`as_ase_calculator`."""
        return self.as_ase_calculator()


__all__ = ["KorringaASECalculator"]
