"""Unified Python-first ``Job`` DSL and 1-to-1 YAML/JSON twin for ``korringa`` + ``Taris``.

Combines:
  - ``StructureSpec``: presets, arbitrary files, or ``taris.tui.builder.BuilderSpec`` +
    stackable ``ModOp`` transforms (adsorbates, vacancies, substitutionals, relaxations,
    Voronoi empty spheres), certified via :func:`korringa.verify.verify_cluster`.
  - ``PotentialSpec``: unified ``Taris v0.2.0`` or built-in muffin-tin potential settings
    (XC functional, relativity, MT radius rule, V0, Debye T, core-hole screening, IMFP).
  - ``ProbeSpec``: scan specifications (``stereographic``, ``polar``, ``azimuthal``,
    ``energy``) carrying a typed :class:`korringa.verify.Beamline`.
  - ``Job``: single immutable-feeling runnable object unifying Python scripts,
    ``korringa run job.yaml``, the unified ``Korringa Studio`` TUI, and ``CitationSet``
    BibTeX export.

Runtime dependencies: strictly Python stdlib + NumPy at import time.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple, Union

import numpy as np

from .citations import CitationSet
from .verify import (
    AttenuationOwner,
    Beamline,
    CircularBeam,
    FixedLinearPol,
    GoniometerLinearPol,
    UnpolarizedBeam,
    VerifiedCluster,
    verify_cluster,
)
from .workflow import Capture, Engine, Probe, Sample, run_workflow

JOB_SCHEMA_VERSION = "korringa.job/v1"

# Extra BibTeX entries for Taris muffin-tin / XC / relativity options
_TARIS_BIBTEX: dict[str, str] = {
    "taris_norman": (
        "@article{Norman1974,\n"
        "  author={Norman, J. G.},\n"
        "  title={Non-empirical versus empirical choices for overlapping-sphere radii ratios in SCF-X$\\alpha$-SW calculations},\n"
        "  journal={J. Chem. Phys.},\n"
        "  volume={61},\n"
        "  pages={4630--4635},\n"
        "  year={1974}\n"
        "}"
    ),
    "taris_mattheiss": (
        "@article{Mattheiss1964,\n"
        "  author={Mattheiss, L. F.},\n"
        "  title={Energy bands for solid argon},\n"
        "  journal={Phys. Rev.},\n"
        "  volume={133},\n"
        "  pages={A1399--A1403},\n"
        "  year={1964}\n"
        "}"
    ),
    "taris_koelling": (
        "@article{KoellingHarmon1977,\n"
        "  author={Koelling, D. D. and Harmon, B. N.},\n"
        "  title={A technique for relativistic spin-polarised calculations},\n"
        "  journal={J. Phys. C},\n"
        "  volume={10},\n"
        "  pages={3107--3114},\n"
        "  year={1977}\n"
        "}"
    ),
    "taris_slater": (
        "@article{Slater1972,\n"
        "  author={Slater, J. C.},\n"
        "  title={Statistical exchange-correlation in the self-consistent field},\n"
        "  journal={Adv. Quantum Chem.},\n"
        "  volume={6},\n"
        "  pages={1--92},\n"
        "  year={1972}\n"
        "}"
    ),
    "taris_vwn": (
        "@article{VoskoWilkNusair1980,\n"
        "  author={Vosko, S. H. and Wilk, L. and Nusair, M.},\n"
        "  title={Accurate spin-dependent electron liquid correlation energies for local spin density calculations},\n"
        "  journal={Can. J. Phys.},\n"
        "  volume={58},\n"
        "  pages={1200--1211},\n"
        "  year={1980}\n"
        "}"
    ),
}


def _beamline_to_dict(b: Beamline) -> dict[str, Any]:
    if isinstance(b, UnpolarizedBeam):
        return {
            "kind": "unpolarized",
            "light_theta_deg": float(b.light_theta_deg),
            "light_phi_deg": float(b.light_phi_deg),
            "fixed_crystal": bool(b.fixed_crystal),
        }
    if isinstance(b, FixedLinearPol):
        return {
            "kind": "fixed_linear",
            "pol_theta_deg": float(b.pol_theta_deg),
            "pol_phi_deg": float(b.pol_phi_deg),
            "fixed_crystal": bool(b.fixed_crystal),
        }
    if isinstance(b, GoniometerLinearPol):
        return {
            "kind": "goniometer_linear",
            "light_theta_deg": float(b.light_theta_deg),
            "light_phi_deg": float(b.light_phi_deg),
        }
    if isinstance(b, CircularBeam):
        return {
            "kind": "circular",
            "helicity": int(b.helicity),
            "light_theta_deg": float(b.light_theta_deg),
            "light_phi_deg": float(b.light_phi_deg),
            "fixed_crystal": bool(b.fixed_crystal),
        }
    raise TypeError(f"Unsupported beamline type: {type(b).__name__}")


def _beamline_from_dict(d: Mapping[str, Any]) -> Beamline:
    kind = str(d.get("kind", "fixed_linear")).lower()
    if kind == "unpolarized":
        return UnpolarizedBeam(
            light_theta_deg=float(d.get("light_theta_deg", -55.0)),
            light_phi_deg=float(d.get("light_phi_deg", 0.0)),
            fixed_crystal=bool(d.get("fixed_crystal", False)),
        )
    if kind == "fixed_linear":
        return FixedLinearPol(
            pol_theta_deg=float(d.get("pol_theta_deg", 90.0)),
            pol_phi_deg=float(d.get("pol_phi_deg", 0.0)),
            fixed_crystal=bool(d.get("fixed_crystal", True)),
        )
    if kind == "goniometer_linear":
        return GoniometerLinearPol(
            light_theta_deg=float(d.get("light_theta_deg", 70.0)),
            light_phi_deg=float(d.get("light_phi_deg", 0.0)),
        )
    if kind == "circular":
        return CircularBeam(
            helicity=int(d.get("helicity", 1)),
            light_theta_deg=float(d.get("light_theta_deg", 55.0)),
            light_phi_deg=float(d.get("light_phi_deg", 0.0)),
            fixed_crystal=bool(d.get("fixed_crystal", False)),
        )
    raise ValueError(f"Unknown beamline kind: {kind!r}")


def _beamline_to_python(b: Beamline) -> str:
    if isinstance(b, UnpolarizedBeam):
        return (
            f"kg.UnpolarizedBeam(light_theta_deg={b.light_theta_deg:.2f}, "
            f"light_phi_deg={b.light_phi_deg:.2f}, fixed_crystal={b.fixed_crystal!r})"
        )
    if isinstance(b, FixedLinearPol):
        return (
            f"kg.FixedLinearPol(pol_theta_deg={b.pol_theta_deg:.2f}, "
            f"pol_phi_deg={b.pol_phi_deg:.2f}, fixed_crystal={b.fixed_crystal!r})"
        )
    if isinstance(b, GoniometerLinearPol):
        return (
            f"kg.GoniometerLinearPol(light_theta_deg={b.light_theta_deg:.2f}, "
            f"light_phi_deg={b.light_phi_deg:.2f})"
        )
    return (
        f"kg.CircularBeam(helicity={b.helicity}, light_theta_deg={b.light_theta_deg:.2f}, "
        f"light_phi_deg={b.light_phi_deg:.2f}, fixed_crystal={b.fixed_crystal!r})"
    )


def _normalize_xc_for_engine(xc: str) -> str:
    low = str(xc).strip().lower()
    if low in ("hedin_lundqvist", "hedin_lundqvist_complex", "hl", "hl_complex"):
        return "hedin_lundqvist_complex"
    if low in ("hedin_lundqvist_real", "hl_real"):
        return "hedin_lundqvist_real"
    if low in ("xalpha", "slater", "x_alpha"):
        return "xalpha"
    return low


@dataclass
class PotentialSpec:
    """Unified ``Taris`` / built-in muffin-tin potential configuration."""

    backend: str = "taris"           # "taris" | "builtin"
    xc: str = "hedin_lundqvist_complex"
    relativity: str = "scalar"       # "scalar" | "nonrel"
    mt_rule: str = "norman"          # "norman" | "mattheiss" | "touching"
    imfp_model: str = "tpp2m"        # "tpp2m" | "hedin_lundqvist" | "seah_dench"
    core_hole: str = "neutral"       # "neutral" | "zplus1" | "slater_transition"
    v0_ev: float = 10.5
    debye_k: float = 300.0
    empty_spheres: bool = False
    thermal_tmatrix: bool = True

    @classmethod
    def taris(
        cls,
        *,
        xc: str = "hedin_lundqvist_complex",
        relativity: str = "scalar",
        mt_rule: str = "norman",
        imfp_model: str = "tpp2m",
        core_hole: str = "neutral",
        v0_ev: float = 10.5,
        debye_k: float = 300.0,
        empty_spheres: bool = False,
        thermal_tmatrix: bool = True,
    ) -> "PotentialSpec":
        """Create a ``Taris v0.2.0`` muffin-tin potential configuration."""
        return cls(
            backend="taris",
            xc=xc,
            relativity=relativity,
            mt_rule=mt_rule,
            imfp_model=imfp_model,
            core_hole=core_hole,
            v0_ev=float(v0_ev),
            debye_k=float(debye_k),
            empty_spheres=bool(empty_spheres),
            thermal_tmatrix=bool(thermal_tmatrix),
        )

    @classmethod
    def builtin(
        cls,
        *,
        xc: str = "hedin_lundqvist_complex",
        imfp_model: str = "tpp2m",
        core_hole: str = "neutral",
        v0_ev: float = 10.5,
        debye_k: float = 300.0,
        thermal_tmatrix: bool = True,
    ) -> "PotentialSpec":
        """Create a built-in ``korringa`` potential configuration."""
        return cls(
            backend="builtin",
            xc=xc,
            relativity="nonrel",
            mt_rule="norman",
            imfp_model=imfp_model,
            core_hole=core_hole,
            v0_ev=float(v0_ev),
            debye_k=float(debye_k),
            empty_spheres=False,
            thermal_tmatrix=bool(thermal_tmatrix),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "xc": self.xc,
            "relativity": self.relativity,
            "mt_rule": self.mt_rule,
            "imfp_model": self.imfp_model,
            "core_hole": self.core_hole,
            "v0_ev": float(self.v0_ev),
            "debye_k": float(self.debye_k),
            "empty_spheres": bool(self.empty_spheres),
            "thermal_tmatrix": bool(self.thermal_tmatrix),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PotentialSpec":
        return cls(
            backend=str(d.get("backend", "taris")),
            xc=str(d.get("xc", "hedin_lundqvist_complex")),
            relativity=str(d.get("relativity", "scalar")),
            mt_rule=str(d.get("mt_rule", "norman")),
            imfp_model=str(d.get("imfp_model", "tpp2m")),
            core_hole=str(d.get("core_hole", "neutral")),
            v0_ev=float(d.get("v0_ev", 10.5)),
            debye_k=float(d.get("debye_k", 300.0)),
            empty_spheres=bool(d.get("empty_spheres", False)),
            thermal_tmatrix=bool(d.get("thermal_tmatrix", True)),
        )


@dataclass
class StructureSpec:
    """Unified structure / slab / file / ``Taris`` ``BuilderSpec`` + ``ModOp`` stack."""

    mode: str = "preset"  # "preset" | "taris_builder" | "file"
    name: str = "Cu(111)"
    path: str = ""
    shape: str = "hemisphere"
    radius_A: float = 5.5
    depth_A: float | None = 4.5
    core_level: str = "3p"
    emitter_depth_layers: int = 1
    emitter_symbol: str = "O"
    l_max: int = 6
    v0_ev: float = 10.5
    temperature_K: float = 300.0
    # Taris BuilderSpec fields (used when mode == "taris_builder")
    source_mode: str = "crystal_surface"
    formula: str = "Cu"
    crystalstructure: str = "fcc"
    a_ang: float | None = None
    c_ang: float | None = None
    facet: Tuple[int, int, int] = (1, 1, 1)
    layers: int = 4
    vacuum_ang: float = 12.0
    absorber: str = "surface"
    mod_ops: list[dict[str, Any]] = field(default_factory=list)
    # Verification policy
    expected_cn: int | None = None
    min_pair_ratio: float = 0.72
    domains_deg: Tuple[float, ...] = ()
    allow_above_surface: bool = True

    @classmethod
    def preset(
        cls,
        name: str = "Cu(111)",
        *,
        radius_A: float = 5.5,
        depth_A: float | None = 4.5,
        shape: str = "hemisphere",
        core_level: str = "3p",
        emitter_depth_layers: int = 1,
        emitter_symbol: str = "O",
        l_max: int = 6,
        v0_ev: float = 10.5,
        temperature_K: float = 300.0,
        expected_cn: int | None = None,
    ) -> "StructureSpec":
        """Create a built-in surface preset (``Cu(111)``, ``Ag(111)``, ``Cu(001)``, ``MgO(001)``)."""
        return cls(
            mode="preset",
            name=name,
            shape=shape,
            radius_A=float(radius_A),
            depth_A=None if depth_A is None else float(depth_A),
            core_level=core_level,
            emitter_depth_layers=int(emitter_depth_layers),
            emitter_symbol=emitter_symbol,
            l_max=int(l_max),
            v0_ev=float(v0_ev),
            temperature_K=float(temperature_K),
            expected_cn=expected_cn,
        )

    @classmethod
    def slab(
        cls,
        formula: str,
        *,
        facet: Tuple[int, int, int] = (1, 1, 1),
        layers: int = 4,
        radius_A: float = 5.5,
        depth_A: float | None = 4.5,
        shape: str = "hemisphere",
        crystalstructure: str = "auto",
        a_ang: float | None = None,
        c_ang: float | None = None,
        absorber: str = "surface",
        core_level: str = "2p",
        l_max: int = 6,
        v0_ev: float = 10.5,
        temperature_K: float = 300.0,
    ) -> "StructureSpec":
        """Create a ``Taris`` ASE-backed ``(hkl)`` surface slab cluster specification."""
        return cls(
            mode="taris_builder",
            name=f"{formula}({facet[0]}{facet[1]}{facet[2]})",
            source_mode="crystal_surface",
            formula=formula,
            crystalstructure=crystalstructure,
            a_ang=a_ang,
            c_ang=c_ang,
            facet=tuple(int(x) for x in facet),  # type: ignore[assignment]
            layers=int(layers),
            shape=shape,
            radius_A=float(radius_A),
            depth_A=None if depth_A is None else float(depth_A),
            absorber=absorber,
            core_level=core_level,
            l_max=int(l_max),
            v0_ev=float(v0_ev),
            temperature_K=float(temperature_K),
        )

    @classmethod
    def from_taris_builder(
        cls,
        builder_spec: Any,
        ops: Sequence[Any] = (),
        *,
        core_level: str | None = None,
        l_max: int = 6,
        v0_ev: float = 10.5,
        temperature_K: float = 300.0,
    ) -> "StructureSpec":
        """Bridge an existing ``taris.tui.builder.BuilderSpec`` + ``ModOp`` list."""
        mod_list = []
        for op in ops:
            if isinstance(op, dict):
                mod_list.append({"kind": str(op["kind"]), "params": dict(op.get("params", {}))})
            else:
                mod_list.append({"kind": str(op.kind), "params": dict(op.params)})
        cl_eff = core_level if core_level else str(getattr(builder_spec, "core_hole", "2p"))
        return cls(
            mode="taris_builder",
            name=str(getattr(builder_spec, "formula_or_path", "custom")),
            source_mode=str(getattr(builder_spec, "source_mode", "crystal_surface")),
            formula=str(getattr(builder_spec, "formula_or_path", "Cu")),
            crystalstructure=str(getattr(builder_spec, "crystalstructure", "auto")),
            a_ang=getattr(builder_spec, "a_ang", None),
            c_ang=getattr(builder_spec, "c_ang", None),
            facet=tuple(int(x) for x in getattr(builder_spec, "facet", (1, 1, 1))),  # type: ignore[assignment]
            layers=int(getattr(builder_spec, "layers", 4)),
            vacuum_ang=float(getattr(builder_spec, "vacuum_ang", 12.0)),
            shape=str(getattr(builder_spec, "shape", "hemisphere")),
            radius_A=float(getattr(builder_spec, "radius_ang", 5.5)),
            depth_A=getattr(builder_spec, "depth_ang", None),
            absorber=str(getattr(builder_spec, "absorber", "surface")),
            core_level=cl_eff,
            l_max=int(l_max),
            v0_ev=float(v0_ev),
            temperature_K=float(temperature_K),
            mod_ops=mod_list,
        )

    @classmethod
    def from_file(
        cls,
        path: Union[str, Path],
        *,
        core_level: str = "1s",
        l_max: int = 6,
        v0_ev: float = 10.5,
        temperature_K: float = 300.0,
    ) -> "StructureSpec":
        """Load a cluster from ``.json``, ``.xyz``, ``.cif``, or ``POSCAR``."""
        p = Path(path)
        return cls(
            mode="file",
            name=p.stem,
            path=str(p),
            core_level=core_level,
            l_max=int(l_max),
            v0_ev=float(v0_ev),
            temperature_K=float(temperature_K),
        )

    def add_op(self, kind: str, **params: Any) -> "StructureSpec":
        """Append a ``Taris`` ``ModOp`` transform (fluent)."""
        self.mod_ops.append({"kind": str(kind), "params": dict(params)})
        return self

    def add_adsorbate(
        self,
        adsorbate: str = "O",
        *,
        site: str = "ontop",
        height_angstrom: float = 1.9,
        absorber_on_adsorbate: bool = True,
        on_slab: bool = True,
    ) -> "StructureSpec":
        """Append an adsorbate ``ModOp``."""
        return self.add_op(
            "adsorbate",
            adsorbate=adsorbate,
            site=site,
            height_angstrom=float(height_angstrom),
            absorber_on_adsorbate=bool(absorber_on_adsorbate),
            on_slab=bool(on_slab),
        )

    def add_vacancy(self, *, target: str = "nearest_neighbor", shell: int = 1) -> "StructureSpec":
        """Append a vacancy ``ModOp``."""
        return self.add_op("vacancy", target=target, shell=int(shell))

    def relax_layer(self, *, layer: int = 1, dz_angstrom: float = -0.05, dr_radial_angstrom: float = 0.0) -> "StructureSpec":
        """Append a surface-layer relaxation ``ModOp``."""
        return self.add_op(
            "relax_layer",
            layer=int(layer),
            dz_angstrom=float(dz_angstrom),
            dr_radial_angstrom=float(dr_radial_angstrom),
        )

    def build(self) -> Any:
        """Build a ``korringa.Cluster`` using presets, file loader, or ``Taris`` builder.

        Applies ``self.mod_ops`` cleanly across *all* modes (slabs, presets, and files).
        """
        from . import crystal as _cr

        if self.mode == "taris_builder":
            try:
                from taris.tui.builder import BuilderSpec, ModOp, build_structure
            except ImportError as exc:
                raise ImportError(
                    "Taris builder requires 'taris' (extern/taris/python) and ASE."
                ) from exc
            bs = BuilderSpec(
                source_mode=self.source_mode,
                formula_or_path=self.formula,
                crystalstructure=self.crystalstructure,
                a_ang=self.a_ang,
                c_ang=self.c_ang,
                facet=tuple(int(x) for x in self.facet),  # type: ignore[arg-type]
                layers=max(1, int(self.layers)),
                vacuum_ang=float(self.vacuum_ang),
                shape=self.shape,
                radius_ang=float(self.radius_A),
                depth_ang=self.depth_A,
                absorber=self.absorber,
                core_hole=self.core_level,
            )
            ops = [ModOp(kind=str(o["kind"]), params=dict(o.get("params", {}))) for o in self.mod_ops]
            _, t_cl = build_structure(bs, ops)
            pos = np.asarray(t_cl.positions_angstrom, dtype=np.float64)
            syms = [str(s) for s in t_cl.symbols]
            em_idx = int(getattr(t_cl, "absorber_index", getattr(t_cl, "emitter_index", 0)))
            z_surf = float(np.max(pos[:, 2]) + 0.5) if pos.size else 1.5
            return _cr.Cluster(
                pos,
                syms,
                emitter_index=em_idx,
                l_max=int(self.l_max),
                z_surf=z_surf,
                V0_eV=float(self.v0_ev),
                temperature_K=float(self.temperature_K),
                core_level=self.core_level,
            )

        if self.mode == "file":
            from .tui.builder import load_cluster_file

            cl = load_cluster_file(self.path)
            cl.core_level = self.core_level
            cl.l_max = int(self.l_max)
            cl.V0_eV = float(self.v0_ev)
            cl.temperature_K = float(self.temperature_K)
        else:
            key = self.name.strip().lower().replace("(", "_").replace(")", "").strip("_")
            if key == "cu_111":
                cl = _cr.cu_111(
                    radius=self.radius_A,
                    core_level=self.core_level,
                    emitter_depth_layers=self.emitter_depth_layers,
                    shape=self.shape,
                    depth=self.depth_A,
                    l_max=self.l_max,
                    V0_eV=self.v0_ev,
                    temperature_K=self.temperature_K,
                )
            elif key == "ag_111":
                cl = _cr.ag_111(
                    radius=self.radius_A,
                    core_level=self.core_level,
                    emitter_depth_layers=self.emitter_depth_layers,
                    shape=self.shape,
                    depth=self.depth_A,
                    l_max=self.l_max,
                    V0_eV=self.v0_ev,
                    temperature_K=self.temperature_K,
                )
            elif key == "cu_001":
                cl = _cr.cu_001(
                    radius=self.radius_A,
                    core_level=self.core_level,
                    emitter_depth_layers=self.emitter_depth_layers,
                    shape=self.shape,
                    depth=self.depth_A,
                    l_max=self.l_max,
                    V0_eV=self.v0_ev,
                    temperature_K=self.temperature_K,
                )
            elif key == "w_110":
                cl = _cr.w_110(
                    radius=self.radius_A,
                    core_level=self.core_level,
                    emitter_depth_layers=self.emitter_depth_layers,
                    shape=self.shape,
                    depth=self.depth_A,
                    l_max=self.l_max,
                    V0_eV=self.v0_ev,
                    temperature_K=self.temperature_K,
                )
            elif key == "si_001":
                cl = _cr.si_001(
                    radius=self.radius_A,
                    core_level=self.core_level,
                    emitter_depth_layers=self.emitter_depth_layers,
                    shape=self.shape,
                    depth=self.depth_A,
                    l_max=self.l_max,
                    V0_eV=self.v0_ev,
                    temperature_K=self.temperature_K,
                )
            elif key == "mgo_001":
                cl = _cr.mgo_001(
                    radius=self.radius_A,
                    emitter_symbol=self.emitter_symbol,
                    core_level=self.core_level,
                    emitter_depth_layers=self.emitter_depth_layers,
                    shape=self.shape,
                    depth=self.depth_A,
                    l_max=self.l_max,
                    V0_eV=self.v0_ev,
                    temperature_K=self.temperature_K,
                )
            else:
                raise ValueError(f"Unknown structure preset {self.name!r}")

        if self.mod_ops:
            from taris.tui.builder import ModOp, _apply_op

            atoms = cl.to_ase()
            for o in self.mod_ops:
                params = dict(o.get("params", {}))
                if o.get("kind") == "adsorbate":
                    # Non-periodic preset clusters must use cluster-mode placement
                    params["on_slab"] = False
                atoms = _apply_op(atoms, ModOp(kind=str(o["kind"]), params=params))
            em_idx = int(getattr(cl, "emitter_index", 0))
            if "taris_absorber_index" in atoms.info:
                em_idx = int(atoms.info["taris_absorber_index"])
            elif "absorber_index" in atoms.info:
                em_idx = int(atoms.info["absorber_index"])
            elif "absorber" in atoms.arrays:
                hits = np.where(np.asarray(atoms.arrays["absorber"], dtype=bool))[0]
                if hits.size > 0:
                    em_idx = int(hits[0])
            pos = np.asarray(atoms.get_positions(), dtype=np.float64)
            em_idx = max(0, min(pos.shape[0] - 1, em_idx))
            z_surf = max(float(cl.z_surf), float(np.max(pos[:, 2]) + 0.3)) if pos.size else float(cl.z_surf)
            cl = _cr.Cluster(
                pos,
                list(atoms.get_chemical_symbols()),
                emitter_index=em_idx,
                l_max=int(self.l_max),
                z_surf=z_surf,
                V0_eV=float(self.v0_ev),
                temperature_K=float(self.temperature_K),
                core_level=self.core_level,
            )
        return cl

    def verify(self, **kwargs: Any) -> VerifiedCluster:
        """Build and certify this structure as a :class:`VerifiedCluster`."""
        cl = self.build()
        return verify_cluster(
            cl,
            expected_cn=kwargs.pop("expected_cn", self.expected_cn),
            min_bond_factor=kwargs.pop("min_bond_factor", self.min_pair_ratio),
            allow_above_surface=kwargs.pop("allow_above_surface", self.allow_above_surface),
            domains_deg=kwargs.pop("domains_deg", self.domains_deg) or (0.0,),
            attenuation_owner=kwargs.pop("attenuation_owner", AttenuationOwner.ENGINE_INTERNAL),
            **kwargs,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "name": self.name,
            "path": self.path,
            "shape": self.shape,
            "radius_A": float(self.radius_A),
            "depth_A": None if self.depth_A is None else float(self.depth_A),
            "core_level": self.core_level,
            "emitter_depth_layers": int(self.emitter_depth_layers),
            "emitter_symbol": self.emitter_symbol,
            "l_max": int(self.l_max),
            "v0_ev": float(self.v0_ev),
            "temperature_K": float(self.temperature_K),
            "source_mode": self.source_mode,
            "formula": self.formula,
            "crystalstructure": self.crystalstructure,
            "a_ang": self.a_ang,
            "c_ang": self.c_ang,
            "facet": [int(x) for x in self.facet],
            "layers": int(self.layers),
            "vacuum_ang": float(self.vacuum_ang),
            "absorber": self.absorber,
            "mod_ops": [dict(o) for o in self.mod_ops],
            "expected_cn": self.expected_cn,
            "min_pair_ratio": float(self.min_pair_ratio),
            "domains_deg": [float(d) for d in self.domains_deg],
            "allow_above_surface": bool(self.allow_above_surface),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "StructureSpec":
        facet_raw = d.get("facet", (1, 1, 1))
        return cls(
            mode=str(d.get("mode", "preset")),
            name=str(d.get("name", "Cu(111)")),
            path=str(d.get("path", "")),
            shape=str(d.get("shape", "hemisphere")),
            radius_A=float(d.get("radius_A", 5.5)),
            depth_A=None if d.get("depth_A") is None else float(d["depth_A"]),
            core_level=str(d.get("core_level", "3p")),
            emitter_depth_layers=int(d.get("emitter_depth_layers", 1)),
            emitter_symbol=str(d.get("emitter_symbol", "O")),
            l_max=int(d.get("l_max", 6)),
            v0_ev=float(d.get("v0_ev", 10.5)),
            temperature_K=float(d.get("temperature_K", 300.0)),
            source_mode=str(d.get("source_mode", "crystal_surface")),
            formula=str(d.get("formula", "Cu")),
            crystalstructure=str(d.get("crystalstructure", "fcc")),
            a_ang=None if d.get("a_ang") is None else float(d["a_ang"]),
            c_ang=None if d.get("c_ang") is None else float(d["c_ang"]),
            facet=(int(facet_raw[0]), int(facet_raw[1]), int(facet_raw[2])),
            layers=int(d.get("layers", 4)),
            vacuum_ang=float(d.get("vacuum_ang", 12.0)),
            absorber=str(d.get("absorber", "surface")),
            mod_ops=[dict(o) for o in d.get("mod_ops", [])],
            expected_cn=None if d.get("expected_cn") is None else int(d["expected_cn"]),
            min_pair_ratio=float(d.get("min_pair_ratio", 0.72)),
            domains_deg=tuple(float(x) for x in d.get("domains_deg", ())),
            allow_above_surface=bool(d.get("allow_above_surface", True)),
        )


@dataclass
class ProbeSpec:
    """Unified spectroscopy scan and typed :class:`Beamline` configuration."""

    scan_type: str = "polar"  # "polar" | "azimuthal" | "stereographic" | "energy"
    core_level: str = "3p"
    energy_eV: float = 150.0
    e_min_eV: float = 80.0
    e_max_eV: float = 280.0
    e_step_eV: float = 20.0
    theta_min_deg: float = 0.0
    theta_max_deg: float = 70.0
    theta_step_deg: float = 5.0
    phi_deg: float = 0.0
    phi_min_deg: float = 0.0
    phi_max_deg: float = 355.0
    phi_step_deg: float = 5.0
    n_theta: int = 12
    n_phi: int = 24
    beamline: Beamline = field(default_factory=lambda: FixedLinearPol(pol_theta_deg=90.0, pol_phi_deg=0.0))

    @classmethod
    def polar(
        cls,
        *,
        core_level: str = "3p",
        energy_eV: float = 150.0,
        theta: Tuple[float, float, float] = (0.0, 70.0, 5.0),
        phi_deg: float = 0.0,
        beamline: Beamline | None = None,
    ) -> "ProbeSpec":
        return cls(
            scan_type="polar",
            core_level=core_level,
            energy_eV=float(energy_eV),
            theta_min_deg=float(theta[0]),
            theta_max_deg=float(theta[1]),
            theta_step_deg=float(theta[2]),
            phi_deg=float(phi_deg),
            beamline=beamline or FixedLinearPol(pol_theta_deg=90.0, pol_phi_deg=0.0),
        )

    @classmethod
    def azimuthal(
        cls,
        *,
        core_level: str = "3p",
        energy_eV: float = 150.0,
        theta_deg: float = 45.0,
        phi: Tuple[float, float, float] = (0.0, 355.0, 5.0),
        beamline: Beamline | None = None,
    ) -> "ProbeSpec":
        return cls(
            scan_type="azimuthal",
            core_level=core_level,
            energy_eV=float(energy_eV),
            theta_max_deg=float(theta_deg),
            phi_min_deg=float(phi[0]),
            phi_max_deg=float(phi[1]),
            phi_step_deg=float(phi[2]),
            beamline=beamline or FixedLinearPol(pol_theta_deg=90.0, pol_phi_deg=0.0),
        )

    @classmethod
    def stereographic(
        cls,
        *,
        core_level: str = "3p",
        energy_eV: float = 150.0,
        theta_max_deg: float = 70.0,
        n_theta: int = 12,
        n_phi: int = 24,
        phi_max_deg: float = 355.0,
        beamline: Beamline | None = None,
    ) -> "ProbeSpec":
        return cls(
            scan_type="stereographic",
            core_level=core_level,
            energy_eV=float(energy_eV),
            theta_max_deg=float(theta_max_deg),
            n_theta=int(n_theta),
            n_phi=int(n_phi),
            phi_max_deg=float(phi_max_deg),
            beamline=beamline or GoniometerLinearPol.from_edac_beta(70.0),
        )

    @classmethod
    def energy(
        cls,
        *,
        core_level: str = "3p",
        energies: Tuple[float, float, float] = (80.0, 280.0, 20.0),
        theta_deg: float = 0.0,
        phi_deg: float = 0.0,
        beamline: Beamline | None = None,
    ) -> "ProbeSpec":
        return cls(
            scan_type="energy",
            core_level=core_level,
            e_min_eV=float(energies[0]),
            e_max_eV=float(energies[1]),
            e_step_eV=float(energies[2]),
            theta_min_deg=float(theta_deg),
            phi_deg=float(phi_deg),
            beamline=beamline or FixedLinearPol(pol_theta_deg=90.0, pol_phi_deg=0.0),
        )

    def to_workflow_probe(self, *, domains_deg: Sequence[float] = ()) -> Probe:
        sc = self.scan_type.strip().lower()
        if sc == "energy":
            step = max(1e-3, float(self.e_step_eV))
            e_hi = max(float(self.e_min_eV) + step, float(self.e_max_eV))
            n_e = max(2, int(round((e_hi - float(self.e_min_eV)) / step)) + 1)
            energies = np.linspace(float(self.e_min_eV), e_hi, n_e).tolist()
            th = [float(self.theta_min_deg)]
            ph = [float(self.phi_deg)]
            spec = "PHD"
            scan_out = "energy"
            g_shape: tuple[int, ...] = (len(energies),)
        elif sc == "azimuthal":
            step = max(1e-3, float(self.phi_step_deg))
            n_p = max(2, int(round((float(self.phi_max_deg) - float(self.phi_min_deg)) / step)) + 1)
            energies = [float(self.energy_eV)]
            ph_arr = np.linspace(float(self.phi_min_deg), float(self.phi_max_deg), n_p)
            th = np.full_like(ph_arr, float(self.theta_max_deg)).tolist()
            ph = ph_arr.tolist()
            spec = "PED"
            scan_out = "azimuthal"
            g_shape = (int(n_p),)
        elif sc == "stereographic":
            energies = [float(self.energy_eV)]
            n_th = max(3, int(self.n_theta))
            n_ph = max(4, int(self.n_phi))
            th_1d = np.linspace(0.0, max(5.0, min(89.5, float(self.theta_max_deg))), n_th)
            ph_1d = np.linspace(0.0, float(self.phi_max_deg), n_ph)
            tt, pp = np.meshgrid(th_1d, ph_1d, indexing="ij")
            th = tt.ravel().tolist()
            ph = pp.ravel().tolist()
            spec = "XPD"
            scan_out = "stereographic"
            g_shape = (n_th, n_ph)
        else:
            step = max(1e-3, float(self.theta_step_deg))
            n_t = max(2, int(round((float(self.theta_max_deg) - float(self.theta_min_deg)) / step)) + 1)
            energies = [float(self.energy_eV)]
            th_arr = np.linspace(float(self.theta_min_deg), float(self.theta_max_deg), n_t)
            th = th_arr.tolist()
            ph = np.full_like(th_arr, float(self.phi_deg)).tolist()
            spec = "PED"
            scan_out = "polar"
            g_shape = (int(n_t),)
        return Probe(
            spectroscopy=spec,
            energies_ev=energies,
            core_level=self.core_level,
            theta_deg=th,
            phi_deg=ph,
            beamline=self.beamline,
            domains_deg=tuple(float(d) for d in domains_deg),
            scan_type=scan_out,
            grid_shape=g_shape,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "scan_type": self.scan_type,
            "core_level": self.core_level,
            "energy_eV": float(self.energy_eV),
            "e_min_eV": float(self.e_min_eV),
            "e_max_eV": float(self.e_max_eV),
            "e_step_eV": float(self.e_step_eV),
            "theta_min_deg": float(self.theta_min_deg),
            "theta_max_deg": float(self.theta_max_deg),
            "theta_step_deg": float(self.theta_step_deg),
            "phi_deg": float(self.phi_deg),
            "phi_min_deg": float(self.phi_min_deg),
            "phi_max_deg": float(self.phi_max_deg),
            "phi_step_deg": float(self.phi_step_deg),
            "n_theta": int(self.n_theta),
            "n_phi": int(self.n_phi),
            "beamline": _beamline_to_dict(self.beamline),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ProbeSpec":
        return cls(
            scan_type=str(d.get("scan_type", "polar")),
            core_level=str(d.get("core_level", "3p")),
            energy_eV=float(d.get("energy_eV", 150.0)),
            e_min_eV=float(d.get("e_min_eV", 80.0)),
            e_max_eV=float(d.get("e_max_eV", 280.0)),
            e_step_eV=float(d.get("e_step_eV", 20.0)),
            theta_min_deg=float(d.get("theta_min_deg", 0.0)),
            theta_max_deg=float(d.get("theta_max_deg", 70.0)),
            theta_step_deg=float(d.get("theta_step_deg", 5.0)),
            phi_deg=float(d.get("phi_deg", 0.0)),
            phi_min_deg=float(d.get("phi_min_deg", 0.0)),
            phi_max_deg=float(d.get("phi_max_deg", 355.0)),
            phi_step_deg=float(d.get("phi_step_deg", 5.0)),
            n_theta=int(d.get("n_theta", 12)),
            n_phi=int(d.get("n_phi", 24)),
            beamline=_beamline_from_dict(d.get("beamline", {})),
        )


def _engine_to_dict(eng: Engine) -> dict[str, Any]:
    return {
        "accuracy": float(eng.accuracy),
        "method": eng.method,
        "propagator": eng.propagator,
        "formulation": eng.formulation,
        "device": eng.device,
        "precision": eng.precision,
        "potential_backend": eng.potential_backend,
        "xc_model": eng.xc_model,
        "imfp_model": eng.imfp_model,
        "use_point_group": bool(eng.use_point_group),
        "chebyshev_interp": bool(eng.chebyshev_interp),
        "shell_gemm_max_mb": float(eng.shell_gemm_max_mb),
        "pcocr_block_size": int(eng.pcocr_block_size),
        "pcocr_recycle_k": int(eng.pcocr_recycle_k),
        "star_root_atoms": int(eng.star_root_atoms),
        "ramsauer_t_cutoff": float(eng.ramsauer_t_cutoff),
        "strict_backend": bool(eng.strict_backend),
        "overrides": dict(eng.overrides),
    }


def _capture_to_dict(cap: Capture) -> dict[str, Any]:
    return {
        "tmatrix": bool(cap.tmatrix),
        "phase_shifts": bool(cap.phase_shifts),
        "radial_integrals": bool(cap.radial_integrals),
        "amplitudes": bool(cap.amplitudes),
        "descriptors": bool(cap.descriptors),
        "output_dir": str(cap.output_dir) if cap.output_dir is not None else None,
        "hdf5": str(cap.hdf5) if cap.hdf5 is not None else None,
        "nomad": str(cap.nomad) if cap.nomad is not None else None,
        "report_json": str(cap.report_json) if cap.report_json is not None else None,
    }


@dataclass
class Job:
    """Unified runnable ``Korringa`` + ``Taris`` job (Python DSL <-> YAML/JSON <-> TUI)."""

    name: str = "korringa_job"
    sample: StructureSpec = field(default_factory=StructureSpec.preset)
    potential: PotentialSpec = field(default_factory=PotentialSpec.taris)
    probe: ProbeSpec = field(default_factory=ProbeSpec.polar)
    engine: Engine = field(default_factory=Engine)
    capture: Capture = field(default_factory=Capture)
    preview_path: str | None = None
    bibtex_path: str | None = None

    def build_verified_cluster(self) -> VerifiedCluster:
        return self.sample.verify()

    def citations_bibtex(self) -> str:
        """Emit accurate combined ``Korringa`` + ``Taris`` BibTeX entries for this job."""
        cs = CitationSet(["korringa1947", "kohn1954", "pendry1976", "barton1985", "risbo1996", "wiscombe1980"])
        xc_low = str(self.potential.xc).lower()
        if "hedin" in xc_low or xc_low.startswith("hl"):
            cs.add("hedin1971")
        elif "dirac" in xc_low or "hara" in xc_low:
            cs.add("dirachara1967")
        imfp_low = str(self.potential.imfp_model).lower()
        if "seah" in imfp_low:
            cs.add("seahdench1979")
        elif "hedin" in imfp_low:
            cs.add("hedin1971")
        else:
            cs.add("tanuma1994")
        if self.potential.thermal_tmatrix and float(self.sample.temperature_K) > 0.0:
            cs.add("brouder1988")
        m_low = str(self.engine.method).lower()
        p_low = str(self.engine.propagator).lower()
        if "fgmres" in m_low or "gmres" in m_low:
            cs.add("saad1993")
        if "pcocr" in m_low or "cocr" in m_low:
            cs.add("sogabe2007")
        if "cocg" in m_low:
            cs.add("vandervorst1990")
        if "bicgstab" in m_low:
            cs.add("vandervorst1992")
        if "cbs" in m_low:
            cs.add("osnabrugge2016")
        if "fmm" in p_low or "fmm" in m_low:
            cs.add("greengard2002")
        if "edgedp" in p_low or "edgedp" in m_low:
            cs.add("rehr1990")
        chunks = [cs.to_bibtex().strip()]
        # Taris-specific potential / relativity / MT-radius references (no phantom refs!)
        if str(self.potential.backend).lower() == "taris":
            mt = str(self.potential.mt_rule).lower()
            if mt in ("norman", "norman_charge", "afolp"):
                chunks.append(_TARIS_BIBTEX["taris_norman"])
            rel = str(self.potential.relativity).lower()
            if rel in ("sr", "scalar", "scalar_relativistic"):
                chunks.append(_TARIS_BIBTEX["taris_koelling"])
            if "xalpha" in xc_low or "slater" in xc_low:
                chunks.append(_TARIS_BIBTEX["taris_slater"])
        return "\n\n".join(c for c in chunks if c) + "\n"

    @classmethod
    def from_experiment_spec(
        cls,
        spec: Any,
        sample: StructureSpec,
        probe: ProbeSpec,
        *,
        potential: PotentialSpec | None = None,
        engine: Engine | None = None,
        capture: Capture | None = None,
    ) -> "Job":
        """Build a runnable ``Job`` directly from a verified ``ExperimentSpec``."""
        s_copy = StructureSpec.from_dict(sample.to_dict())
        s_copy.core_level = str(spec.core_level)
        s_copy.v0_ev = float(spec.V0_eV)
        s_copy.temperature_K = float(spec.temperature_K)
        if getattr(spec, "expected_cn", None) is not None:
            s_copy.expected_cn = int(spec.expected_cn)
        if getattr(spec, "domains_deg", ()):
            s_copy.domains_deg = tuple(float(d) for d in spec.domains_deg)

        p_copy = ProbeSpec.from_dict(probe.to_dict())
        p_copy.core_level = str(spec.core_level)
        p_copy.beamline = spec.beamline

        # Derive Debye T_D from spec.debye_overrides (NEVER conflate with sample temperature_K!)
        debye_ov = getattr(spec, "debye_overrides", ()) or ()
        if debye_ov:
            td_eff = float(np.mean([float(v) for _, v in debye_ov]))
        else:
            td_eff = 343.0
        pot = potential or PotentialSpec.taris(
            v0_ev=float(spec.V0_eV),
            debye_k=td_eff,
        )
        return cls(
            name=str(spec.name),
            sample=s_copy,
            potential=pot,
            probe=p_copy,
            engine=engine or Engine(),
            capture=capture or Capture(),
        )

    def run(self) -> Tuple[Any, Any]:
        """Execute RAM-to-RAM through ``run_workflow`` and materialize optional exports."""
        vc = self.build_verified_cluster()
        sample_wf = Sample(
            structure=vc.cluster,
            emitter_indices=[int(vc.cluster.emitter_index)],
            temperature_k=float(self.sample.temperature_K),
            debye_temp_k=float(self.potential.debye_k) if self.potential.debye_k else None,
        )
        probe_wf = self.probe.to_workflow_probe(domains_deg=self.sample.domains_deg)
        ch_low = str(self.potential.core_hole).strip().lower()
        if ch_low in ("zplus1", "full", "core_hole"):
            ch_frac = 1.0
        elif "slater" in ch_low or "half" in ch_low:
            ch_frac = 0.5
        else:
            ch_frac = 0.0
        is_taris = str(self.potential.backend).strip().lower() == "taris"
        eng = Engine(
            accuracy=float(self.engine.accuracy),
            method=self.engine.method,
            propagator=self.engine.propagator,
            formulation=self.engine.formulation,
            device=self.engine.device,
            precision=self.engine.precision,
            potential_backend=self.potential.backend,
            xc_model=_normalize_xc_for_engine(self.potential.xc),
            imfp_model=self.potential.imfp_model,
            emitter_screening=self.potential.core_hole,
            thermal_tmatrix=bool(self.potential.thermal_tmatrix),
            relativity=self.potential.relativity,
            mt_rule=self.potential.mt_rule,
            core_hole_fraction=ch_frac,
            v0_ev=float(self.potential.v0_ev),
            empty_spheres=bool(self.potential.empty_spheres),
            strict_backend=bool(self.engine.strict_backend or is_taris),
            use_point_group=bool(self.engine.use_point_group),
            chebyshev_interp=bool(self.engine.chebyshev_interp),
            shell_gemm_max_mb=float(self.engine.shell_gemm_max_mb),
            pcocr_block_size=int(self.engine.pcocr_block_size),
            pcocr_recycle_k=int(self.engine.pcocr_recycle_k),
            star_root_atoms=int(self.engine.star_root_atoms),
            ramsauer_t_cutoff=float(self.engine.ramsauer_t_cutoff),
            overrides=dict(self.engine.overrides),
        )
        res, report = run_workflow(sample_wf, probe_wf, eng, self.capture)
        if self.preview_path:
            vc.render_preview(
                self.preview_path,
                title=f"{self.name} — Verified Cluster Preview",
                backend="studio",
            )
        if self.bibtex_path:
            bp = Path(self.bibtex_path)
            bp.parent.mkdir(parents=True, exist_ok=True)
            bp.write_text(self.citations_bibtex(), encoding="utf-8")
        return res, report

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": JOB_SCHEMA_VERSION,
            "name": self.name,
            "sample": self.sample.to_dict(),
            "potential": self.potential.to_dict(),
            "probe": self.probe.to_dict(),
            "engine": _engine_to_dict(self.engine),
            "capture": _capture_to_dict(self.capture),
            "preview_path": self.preview_path,
            "bibtex_path": self.bibtex_path,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Job":
        eng_d = dict(d.get("engine", {}))
        cap_d = dict(d.get("capture", {}))
        return cls(
            name=str(d.get("name", "korringa_job")),
            sample=StructureSpec.from_dict(d.get("sample", {})),
            potential=PotentialSpec.from_dict(d.get("potential", {})),
            probe=ProbeSpec.from_dict(d.get("probe", {})),
            engine=Engine(
                accuracy=float(eng_d.get("accuracy", 1e-3)),
                method=str(eng_d.get("method", "Auto")),
                propagator=str(eng_d.get("propagator", "Auto")),
                formulation=str(eng_d.get("formulation", "Auto")),
                device=str(eng_d.get("device", "Auto")),
                precision=str(eng_d.get("precision", "MixedFP32_FP64")),
                potential_backend=str(eng_d.get("potential_backend", "taris")),
                xc_model=str(eng_d.get("xc_model", "HedinLundqvistComplex")),
                imfp_model=str(eng_d.get("imfp_model", "TPP2M")),
                use_point_group=bool(eng_d.get("use_point_group", True)),
                chebyshev_interp=bool(eng_d.get("chebyshev_interp", False)),
                shell_gemm_max_mb=float(eng_d.get("shell_gemm_max_mb", 256.0)),
                pcocr_block_size=int(eng_d.get("pcocr_block_size", 2)),
                pcocr_recycle_k=int(eng_d.get("pcocr_recycle_k", 0)),
                star_root_atoms=int(eng_d.get("star_root_atoms", 13)),
                ramsauer_t_cutoff=float(eng_d.get("ramsauer_t_cutoff", 1e-12)),
                strict_backend=bool(eng_d.get("strict_backend", False)),
                overrides=dict(eng_d.get("overrides", {})),
            ),
            capture=Capture(
                tmatrix=bool(cap_d.get("tmatrix", False)),
                phase_shifts=bool(cap_d.get("phase_shifts", False)),
                radial_integrals=bool(cap_d.get("radial_integrals", False)),
                amplitudes=bool(cap_d.get("amplitudes", False)),
                descriptors=bool(cap_d.get("descriptors", False)),
                output_dir=cap_d.get("output_dir"),
                hdf5=cap_d.get("hdf5"),
                nomad=cap_d.get("nomad"),
                report_json=cap_d.get("report_json"),
            ),
            preview_path=d.get("preview_path"),
            bibtex_path=d.get("bibtex_path"),
        )

    def to_yaml(self) -> str:
        """Serialize to YAML (uses PyYAML when installed, else JSON-compatible YAML 1.2)."""
        data = self.to_dict()
        try:
            import yaml

            return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
        except ImportError:
            return json.dumps(data, indent=2) + "\n"

    @classmethod
    def from_yaml(cls, text: str) -> "Job":
        """Parse a YAML or JSON job specification."""
        try:
            import yaml

            data = yaml.safe_load(text)
        except ImportError:
            data = json.loads(text)
        if not isinstance(data, Mapping):
            raise ValueError("Job YAML/JSON document must be a mapping at top level.")
        return cls.from_dict(data)

    def save_yaml(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_yaml(), encoding="utf-8")
        return p

    def save_json(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Job":
        p = Path(path)
        raw = p.read_text(encoding="utf-8")
        if p.suffix.lower() == ".json":
            return cls.from_dict(json.loads(raw))
        return cls.from_yaml(raw)

    def to_python(self) -> str:
        """Generate an executable, self-contained unified ``korringa`` + ``Taris`` script."""
        s = self.sample
        p = self.potential
        pr = self.probe
        e = self.engine
        c = self.capture

        lines = [
            '"""Auto-generated unified Korringa v0.5.0 + Taris v0.2.0 reproducible job script."""',
            "from pathlib import Path",
            "import korringa as kg",
            "",
            'OUT_DIR = Path("korringa_out")',
            "OUT_DIR.mkdir(parents=True, exist_ok=True)",
            "",
        ]
        # Sample block
        if s.mode == "taris_builder":
            sample_expr = [
                "sample = kg.StructureSpec(",
                "    mode='taris_builder',",
                f"    name={s.name!r},",
                f"    source_mode={s.source_mode!r},",
                f"    formula={s.formula!r},",
                f"    crystalstructure={s.crystalstructure!r},",
                f"    a_ang={s.a_ang!r},",
                f"    c_ang={s.c_ang!r},",
                f"    facet={tuple(int(x) for x in s.facet)!r},",
                f"    layers={int(s.layers)},",
                f"    vacuum_ang={float(s.vacuum_ang):.3f},",
                f"    shape={s.shape!r},",
                f"    radius_A={float(s.radius_A):.3f},",
                f"    depth_A={s.depth_A!r},",
                f"    absorber={s.absorber!r},",
                f"    core_level={s.core_level!r},",
                f"    l_max={int(s.l_max)},",
                f"    v0_ev={float(s.v0_ev):.3f},",
                f"    temperature_K={float(s.temperature_K):.2f},",
                f"    allow_above_surface={bool(s.allow_above_surface)!r},",
                ")",
            ]
            for op in s.mod_ops:
                sample_expr.append(f"sample.add_op({op['kind']!r}, **{op.get('params', {})!r})")
        elif s.mode == "file":
            sample_expr = [
                f"sample = kg.StructureSpec.from_file({s.path!r}, core_level={s.core_level!r}, l_max={int(s.l_max)}, v0_ev={float(s.v0_ev):.3f}, temperature_K={float(s.temperature_K):.2f})"
            ]
            for op in s.mod_ops:
                sample_expr.append(f"sample.add_op({op['kind']!r}, **{op.get('params', {})!r})")
        else:
            sample_expr = [
                "sample = kg.StructureSpec.preset(",
                f"    {s.name!r},",
                f"    radius_A={float(s.radius_A):.3f},",
                f"    depth_A={s.depth_A!r},",
                f"    shape={s.shape!r},",
                f"    core_level={s.core_level!r},",
                f"    emitter_depth_layers={int(s.emitter_depth_layers)},",
                f"    emitter_symbol={s.emitter_symbol!r},",
                f"    l_max={int(s.l_max)},",
                f"    v0_ev={float(s.v0_ev):.3f},",
                f"    temperature_K={float(s.temperature_K):.2f},",
                ")",
            ]
            for op in s.mod_ops:
                sample_expr.append(f"sample.add_op({op['kind']!r}, **{op.get('params', {})!r})")
        if s.domains_deg:
            sample_expr.append(f"sample.domains_deg = {tuple(float(d) for d in s.domains_deg)!r}")
        if s.expected_cn is not None:
            sample_expr.append(f"sample.expected_cn = {int(s.expected_cn)}")
        lines += sample_expr + [""]

        # Potential block
        pot_fn = "taris" if str(p.backend).lower() == "taris" else "builtin"
        if pot_fn == "taris":
            lines += [
                "potential = kg.PotentialSpec.taris(",
                f"    xc={p.xc!r},",
                f"    relativity={p.relativity!r},",
                f"    mt_rule={p.mt_rule!r},",
                f"    imfp_model={p.imfp_model!r},",
                f"    core_hole={p.core_hole!r},",
                f"    v0_ev={float(p.v0_ev):.3f},",
                f"    debye_k={float(p.debye_k):.2f},",
                f"    empty_spheres={bool(p.empty_spheres)!r},",
                f"    thermal_tmatrix={bool(p.thermal_tmatrix)!r},",
                ")",
            ]
        else:
            lines += [
                "potential = kg.PotentialSpec.builtin(",
                f"    xc={p.xc!r},",
                f"    imfp_model={p.imfp_model!r},",
                f"    core_hole={p.core_hole!r},",
                f"    v0_ev={float(p.v0_ev):.3f},",
                f"    debye_k={float(p.debye_k):.2f},",
                f"    thermal_tmatrix={bool(p.thermal_tmatrix)!r},",
                ")",
            ]
        lines.append("")

        # Probe block
        bl_code = _beamline_to_python(pr.beamline)
        sc = pr.scan_type.strip().lower()
        if sc == "stereographic":
            lines += [
                "probe = kg.ProbeSpec.stereographic(",
                f"    core_level={pr.core_level!r},",
                f"    energy_eV={float(pr.energy_eV):.3f},",
                f"    theta_max_deg={float(pr.theta_max_deg):.2f},",
                f"    n_theta={int(pr.n_theta)},",
                f"    n_phi={int(pr.n_phi)},",
                f"    phi_max_deg={float(pr.phi_max_deg):.2f},",
                f"    beamline={bl_code},",
                ")",
            ]
        elif sc == "azimuthal":
            lines += [
                "probe = kg.ProbeSpec.azimuthal(",
                f"    core_level={pr.core_level!r},",
                f"    energy_eV={float(pr.energy_eV):.3f},",
                f"    theta_deg={float(pr.theta_max_deg):.2f},",
                f"    phi=({float(pr.phi_min_deg):.2f}, {float(pr.phi_max_deg):.2f}, {float(pr.phi_step_deg):.2f}),",
                f"    beamline={bl_code},",
                ")",
            ]
        elif sc == "energy":
            lines += [
                "probe = kg.ProbeSpec.energy(",
                f"    core_level={pr.core_level!r},",
                f"    energies=({float(pr.e_min_eV):.2f}, {float(pr.e_max_eV):.2f}, {float(pr.e_step_eV):.2f}),",
                f"    theta_deg={float(pr.theta_min_deg):.2f},",
                f"    phi_deg={float(pr.phi_deg):.2f},",
                f"    beamline={bl_code},",
                ")",
            ]
        else:
            lines += [
                "probe = kg.ProbeSpec.polar(",
                f"    core_level={pr.core_level!r},",
                f"    energy_eV={float(pr.energy_eV):.3f},",
                f"    theta=({float(pr.theta_min_deg):.2f}, {float(pr.theta_max_deg):.2f}, {float(pr.theta_step_deg):.2f}),",
                f"    phi_deg={float(pr.phi_deg):.2f},",
                f"    beamline={bl_code},",
                ")",
            ]

        lines += [
            "",
            "job = kg.Job(",
            f"    name={self.name!r},",
            "    sample=sample,",
            "    potential=potential,",
            "    probe=probe,",
            "    engine=kg.Engine(",
            f"        accuracy={float(e.accuracy):.2e},",
            f"        method={e.method!r},",
            f"        propagator={e.propagator!r},",
            f"        formulation={e.formulation!r},",
            f"        device={e.device!r},",
            f"        precision={e.precision!r},",
            f"        use_point_group={bool(e.use_point_group)!r},",
            f"        chebyshev_interp={bool(e.chebyshev_interp)!r},",
            f"        shell_gemm_max_mb={float(e.shell_gemm_max_mb):.1f},",
            f"        pcocr_block_size={int(e.pcocr_block_size)},",
            f"        pcocr_recycle_k={int(e.pcocr_recycle_k)},",
            f"        star_root_atoms={int(e.star_root_atoms)},",
            f"        ramsauer_t_cutoff={float(e.ramsauer_t_cutoff):.2e},",
            f"        overrides={dict(e.overrides)!r},",
            "    ),",
            "    capture=kg.Capture(",
            f"        tmatrix={bool(c.tmatrix)!r},",
            f"        phase_shifts={bool(c.phase_shifts)!r},",
            f"        radial_integrals={bool(c.radial_integrals)!r},",
            f"        amplitudes={bool(c.amplitudes)!r},",
            f"        descriptors={bool(c.descriptors)!r},",
            f"        hdf5={str(c.hdf5) if c.hdf5 is not None else None!r},",
            f"        nomad={str(c.nomad) if c.nomad is not None else None!r},",
            f"        report_json={str(c.report_json) if c.report_json is not None else None!r},",
            f"        output_dir={str(c.output_dir) if c.output_dir is not None else None!r} or OUT_DIR,",
            "    ),",
            f"    preview_path={self.preview_path!r},",
            f"    bibtex_path={self.bibtex_path!r},",
            ")",
            "",
            'if __name__ == "__main__":',
            "    result, report = job.run()",
            "    print(report.format_cards())",
            '    job.save_yaml(OUT_DIR / "job.yaml")',
            "",
        ]
        return "\n".join(lines)


__all__ = [
    "JOB_SCHEMA_VERSION",
    "Job",
    "PotentialSpec",
    "ProbeSpec",
    "StructureSpec",
]
