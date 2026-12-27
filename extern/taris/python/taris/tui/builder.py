"""General structure, surface, carving, adsorbate, defect & relaxation builder for Taris TUI.

Pure-Python module (zero Textual dependency) wrapping ``taris.surface`` and
``ase`` so any crystal or arbitrary atomic file (``.cif``, ``POSCAR``/``.vasp``,
``.extxyz``, ``.xyz``, ``.pdb``, ``.json``) can be cleaved along any ``(h,k,l)``
surface, carved into any shape, decorated with adsorbates/defects/relaxations/
Voronoi empty spheres, and exported as an exact reproducible Python script.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import pathlib
import re
from typing import Any, Sequence

import numpy as np

import taris
from taris.muffintin import Cluster

SOURCE_MODES = (
    ("Crystal Surface Slab (hkl)", "crystal_surface"),
    ("Crystal Bulk", "crystal_bulk"),
    ("Atomic File → Cleave (hkl)", "file_cleave"),
    ("Atomic File → Bulk Carve", "file_bulk"),
    ("Atomic File → Raw Cluster", "file_raw"),
)

CRYSTAL_STRUCTURES = (
    "auto",
    "fcc",
    "bcc",
    "hcp",
    "diamond",
    "zincblende",
    "rocksalt",
    "sc",
    "wurtzite",
)

CARVE_SHAPES = (
    "hemisphere",
    "lower_hemisphere",
    "sphere",
    "cylinder",
    "cone",
)

ADSORBATE_SITES = (
    "ontop",
    "bridge",
    "hollow",
    "fcc",
    "hcp",
)

DEFECT_KINDS = (
    ("Vacancy", "vacancy"),
    ("Substitutional", "substitutional"),
    ("Interstitial", "interstitial"),
)


@dataclass
class BuilderSpec:
    """Declarative specification for any Taris cluster build."""

    source_mode: str = "crystal_bulk"
    formula_or_path: str = "Si"
    crystalstructure: str = "diamond"
    a_ang: float | None = 5.431
    c_ang: float | None = None
    facet: tuple[int, int, int] = (1, 1, 1)
    layers: int = 5
    vacuum_ang: float = 12.0
    shape: str = "sphere"
    radius_ang: float = 4.8
    depth_ang: float | None = None
    cone_half_angle_deg: float = 60.0
    absorber: str = "bulk"
    absorber_symbol: str | None = None
    core_hole: str = "2p"
    core_hole_fraction: float = 1.0


@dataclass
class ModOp:
    """Single stackable structure modification applied after base build/carve."""

    kind: str
    params: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        p = self.params
        if self.kind == "adsorbate":
            stage = "slab" if p.get("on_slab", True) else "cluster"
            extra = " [abs]" if p.get("absorber_on_adsorbate") else ""
            return f"Ads {p.get('adsorbate', 'O')} @ {p.get('site', 'ontop')} h={float(p.get('height_angstrom', 2.0)):.2f}Å ({stage}){extra}"
        if self.kind == "move_adsorbate":
            dxy = p.get("dxy", (0.0, 0.0))
            return f"Move ads ({float(dxy[0]):+.2f}, {float(dxy[1]):+.2f}, {float(p.get('dz', 0.0)):+.2f})Å"
        if self.kind == "vacancy":
            return f"Vacancy @ {p.get('target', 'nearest_neighbor')} (shell {p.get('shell', 1)})"
        if self.kind == "substitutional":
            return f"Sub → {p.get('dopant', 'Ag')} @ {p.get('target', 'nearest_neighbor')} (shell {p.get('shell', 1)})"
        if self.kind == "interstitial":
            pos = p.get("position")
            ptxt = "auto void" if pos is None else f"({pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f})"
            return f"Interstitial {p.get('symbol', 'H')} @ {ptxt}"
        if self.kind == "relax_layer":
            return f"Relax L{p.get('layer', 1)} dz={float(p.get('dz_angstrom', 0.0)):+.2f}Å dr={float(p.get('dr_radial_angstrom', 0.0)):+.2f}Å"
        if self.kind == "voronoi_es":
            return f"Voronoi Z=0 ES r_min={float(p.get('r_min', 0.55)):.2f}Å (max {p.get('max_empty_spheres', 16)})"
        return f"{self.kind}({p})"


PRESET_SPECS: dict[str, tuple[BuilderSpec, list[ModOp]]] = {
    "Diamond Si": (
        BuilderSpec(
            source_mode="crystal_bulk",
            formula_or_path="Si",
            crystalstructure="diamond",
            a_ang=5.431,
            shape="sphere",
            radius_ang=4.8,
            absorber="bulk",
            core_hole="2p",
        ),
        [],
    ),
    "Cu(111)+O Hemisphere": (
        BuilderSpec(
            source_mode="crystal_surface",
            formula_or_path="Cu",
            crystalstructure="fcc",
            a_ang=3.615,
            facet=(1, 1, 1),
            layers=5,
            vacuum_ang=12.0,
            shape="hemisphere",
            radius_ang=4.9,
            absorber="subsurface",
            core_hole="2p",
        ),
        [
            ModOp(
                "adsorbate",
                {
                    "adsorbate": "O",
                    "site": "fcc",
                    "height_angstrom": 1.85,
                    "tilt_deg": 0.0,
                    "azimuth_deg": 0.0,
                    "absorber_on_adsorbate": False,
                    "on_slab": True,
                },
            )
        ],
    ),
    "Cu(001) fcc": (
        BuilderSpec(
            source_mode="crystal_surface",
            formula_or_path="Cu",
            crystalstructure="fcc",
            a_ang=3.615,
            facet=(0, 0, 1),
            layers=5,
            vacuum_ang=12.0,
            shape="hemisphere",
            radius_ang=4.6,
            absorber="surface",
            core_hole="2p",
        ),
        [],
    ),
    "Zincblende GaAs": (
        BuilderSpec(
            source_mode="crystal_bulk",
            formula_or_path="GaAs",
            crystalstructure="zincblende",
            a_ang=5.653,
            shape="sphere",
            radius_ang=5.0,
            absorber="bulk",
            absorber_symbol="Ga",
            core_hole="3d",
        ),
        [],
    ),
    "MgO(001)": (
        BuilderSpec(
            source_mode="crystal_surface",
            formula_or_path="MgO",
            crystalstructure="rocksalt",
            a_ang=4.212,
            facet=(0, 0, 1),
            layers=5,
            vacuum_ang=12.0,
            shape="hemisphere",
            radius_ang=4.8,
            absorber="surface",
            absorber_symbol="O",
            core_hole="1s",
        ),
        [],
    ),
}

PRESET_NAMES = tuple(PRESET_SPECS.keys())


def parse_facet(text: str) -> tuple[int, int, int]:
    """Parse Miller indices from ``'1,1,1'``, ``'1 1 1'``, ``'(1,0,0)'``, or ``'111'``."""
    cleaned = text.strip().strip("()[]")
    if not cleaned:
        raise ValueError("Miller indices cannot be empty (e.g. 1,1,1).")
    if re.fullmatch(r"[+-]?\d[+-]?\d[+-]?\d", cleaned) and len(cleaned) == 3 and cleaned.isdigit():
        h, k, l = int(cleaned[0]), int(cleaned[1]), int(cleaned[2])
        if (h, k, l) == (0, 0, 0):
            raise ValueError("Miller indices cannot be (0, 0, 0).")
        return (h, k, l)
    toks = [t for t in re.split(r"[\s,;]+", cleaned) if t]
    if len(toks) != 3:
        raise ValueError(f"Expected 3 Miller indices (h,k,l), got {text!r}.")
    h, k, l = int(toks[0]), int(toks[1]), int(toks[2])
    if (h, k, l) == (0, 0, 0):
        raise ValueError("Miller indices cannot be (0, 0, 0).")
    return (h, k, l)


def parse_vec3(text: str) -> tuple[float, float, float]:
    """Parse a 3-vector from ``'0.0, 0.0, 0.1'`` or ``'0 0 0.1'``."""
    cleaned = text.strip().strip("()[]")
    toks = [t for t in re.split(r"[\s,;]+", cleaned) if t]
    if len(toks) != 3:
        raise ValueError(f"Expected 3 numbers (x,y,z), got {text!r}.")
    return (float(toks[0]), float(toks[1]), float(toks[2]))


def _parse_site_selector(text: str, default: str) -> str | int | tuple[float, float, float]:
    s = text.strip()
    if not s:
        return default
    if re.fullmatch(r"\d+", s):
        return int(s)
    if any(ch in s for ch in (",", " ")) and not s.lower().startswith("layer:"):
        toks = [t for t in re.split(r"[\s,;]+", s.strip("()[]")) if t]
        if len(toks) == 3:
            try:
                return (float(toks[0]), float(toks[1]), float(toks[2]))
            except ValueError:
                pass
    return s.lower()


def parse_absorber(text: str) -> str | int | tuple[float, float, float]:
    """Parse absorber selector: keyword, ``layer:<n>``, int index, or ``x,y,z``."""
    return _parse_site_selector(text, "surface")


def parse_target(text: str) -> str | int | tuple[float, float, float]:
    """Parse defect target selector: ``nearest_neighbor``, int index, or ``x,y,z``."""
    return _parse_site_selector(text, "nearest_neighbor")


def _repeat_for_radius(atoms: Any, radius_ang: float) -> tuple[int, int, int]:
    lengths = np.asarray(atoms.cell.lengths(), dtype=np.float64)
    target = 2.0 * max(2.5, float(radius_ang)) + 3.0
    reps: list[int] = []
    for i in range(3):
        L = float(lengths[i])
        if L < 1e-3:
            reps.append(1)
        else:
            reps.append(int(max(1, min(5, math.ceil(target / L)))))
    return (reps[0], reps[1], reps[2])


def _build_bulk_ase(spec: BuilderSpec) -> Any:
    try:
        from ase import build as ase_build
    except ImportError as exc:
        raise ImportError(
            'General crystal builder requires ASE. Install with: pip install "taris[ase]"'
        ) from exc

    kw: dict[str, Any] = {}
    if spec.crystalstructure and spec.crystalstructure != "auto":
        kw["crystalstructure"] = spec.crystalstructure
    if spec.a_ang is not None:
        kw["a"] = float(spec.a_ang)
    if spec.c_ang is not None:
        kw["c"] = float(spec.c_ang)

    # Prefer conventional cubic cell when supported (diamond/zincblende/rocksalt/fcc/bcc)
    if kw.get("crystalstructure") not in ("hcp", "wurtzite", "rhombohedral"):
        try:
            return ase_build.bulk(spec.formula_or_path, cubic=True, **kw)
        except TypeError:
            pass
    return ase_build.bulk(spec.formula_or_path, **kw)


def _apply_op(atoms: Any, op: ModOp, *, default_symbol: str | None = None) -> Any:
    surf = taris.surface
    p = op.params
    if op.kind == "adsorbate":
        return surf.place_adsorbate(
            atoms,
            p.get("adsorbate", "O"),
            site=str(p.get("site", "ontop")),
            height_angstrom=float(p.get("height_angstrom", 2.0)),
            tilt_deg=float(p.get("tilt_deg", 0.0)),
            azimuth_deg=float(p.get("azimuth_deg", 0.0)),
            absorber_on_adsorbate=bool(p.get("absorber_on_adsorbate", False)),
        )
    if op.kind == "move_adsorbate":
        dxy = p.get("dxy", (0.0, 0.0))
        return surf.move_adsorbate(atoms, dz=float(p.get("dz", 0.0)), dxy=(float(dxy[0]), float(dxy[1])))
    if op.kind == "vacancy":
        return surf.add_vacancy(
            atoms,
            target=parse_target(str(p.get("target", "nearest_neighbor"))),
            shell=int(p.get("shell", 1)),
            symbol=p.get("symbol") or default_symbol,
        )
    if op.kind == "substitutional":
        return surf.add_substitutional(
            atoms,
            str(p.get("dopant", "Ag")),
            target=parse_target(str(p.get("target", "nearest_neighbor"))),
            shell=int(p.get("shell", 1)),
            symbol=p.get("symbol") or default_symbol,
        )
    if op.kind == "interstitial":
        pos = p.get("position")
        return surf.add_interstitial(atoms, str(p.get("symbol", "H")), position=pos)
    if op.kind == "relax_layer":
        return surf.relax_layer(
            atoms,
            layer=int(p.get("layer", 1)),
            dz_angstrom=float(p.get("dz_angstrom", 0.0)),
            dr_radial_angstrom=float(p.get("dr_radial_angstrom", 0.0)),
        )
    if op.kind == "voronoi_es":
        return surf.add_empty_spheres(
            atoms,
            r_min=float(p.get("r_min", 0.55)),
            es_overlap=float(p.get("es_overlap", 0.0)),
            at_overlap=float(p.get("at_overlap", 0.0)),
            max_empty_spheres=int(p.get("max_empty_spheres", 16)),
        )
    raise ValueError(f"Unknown modification op: {op.kind!r}")


def build_structure(spec: BuilderSpec, ops: Sequence[ModOp] = ()) -> tuple[Any, Cluster]:
    """Execute a ``BuilderSpec`` + ordered ``ModOp`` stack and return ``(ase_atoms, Cluster)``."""
    surf = taris.surface
    mode = spec.source_mode
    core_hole = spec.core_hole.strip() or None
    abs_sym = spec.absorber_symbol.strip() if spec.absorber_symbol else None

    if mode == "file_raw":
        path = pathlib.Path(spec.formula_or_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Structure file not found: {path}")
        cl = Cluster.from_file(path, core_hole_label=core_hole)
        atoms = surf.cluster_to_ase(cl)
        for op in ops:
            atoms = _apply_op(atoms, op)
        final_cl = surf.cluster_from_ase(
            atoms,
            core_hole=core_hole,
            core_hole_fraction=float(spec.core_hole_fraction),
        )
        return atoms, final_cl

    is_slab = mode in ("crystal_surface", "file_cleave")
    if mode == "crystal_surface":
        cs = None if spec.crystalstructure == "auto" else spec.crystalstructure
        base = surf.make_surface_slab(
            spec.formula_or_path.strip(),
            facet=tuple(int(x) for x in spec.facet),
            layers=max(1, int(spec.layers)),
            a=spec.a_ang,
            c=spec.c_ang,
            vacuum=float(spec.vacuum_ang),
            crystalstructure=cs,
        )
    elif mode == "crystal_bulk":
        raw_bulk = _build_bulk_ase(spec)
        reps = _repeat_for_radius(raw_bulk, spec.radius_ang)
        base = raw_bulk.repeat(reps)
    elif mode in ("file_cleave", "file_bulk"):
        try:
            import ase.io as ase_io
        except ImportError as exc:
            raise ImportError(
                'Loading atomic files requires ASE. Install with: pip install "taris[ase]"'
            ) from exc
        path = pathlib.Path(spec.formula_or_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Structure file not found: {path}")
        raw = ase_io.read(str(path))
        if mode == "file_cleave":
            base = surf.make_surface_slab(
                raw,
                facet=tuple(int(x) for x in spec.facet),
                layers=max(1, int(spec.layers)),
                vacuum=float(spec.vacuum_ang),
            )
        else:
            reps = _repeat_for_radius(raw, spec.radius_ang)
            base = raw.repeat(reps) if any(r > 1 for r in reps) else raw
    else:
        raise ValueError(f"Unknown source_mode: {mode!r}")

    # Apply periodic slab adsorbates before carving so overlayers tile naturally
    pre_ops: list[ModOp] = []
    post_ops: list[ModOp] = []
    for op in ops:
        if is_slab and op.kind == "adsorbate" and op.params.get("on_slab", True):
            pre_ops.append(op)
        else:
            post_ops.append(op)

    for op in pre_ops:
        base = _apply_op(base, op)

    atoms = surf.carve_surface_cluster(
        base,
        radius=float(spec.radius_ang),
        shape=spec.shape,
        depth=spec.depth_ang,
        cone_half_angle_deg=float(spec.cone_half_angle_deg),
        absorber=parse_absorber(spec.absorber),
        absorber_symbol=abs_sym,
        core_hole=core_hole,
        core_hole_fraction=float(spec.core_hole_fraction),
        as_cluster=False,
    )

    for op in post_ops:
        atoms = _apply_op(atoms, op)

    final_cl = surf.cluster_from_ase(
        atoms,
        core_hole=core_hole,
        core_hole_fraction=float(spec.core_hole_fraction),
    )
    return atoms, final_cl


def _format_op_call(op: ModOp, var_name: str) -> str:
    p = op.params
    if op.kind == "adsorbate":
        return (
            f"{var_name} = taris.surface.place_adsorbate({var_name}, {p.get('adsorbate', 'O')!r}, "
            f"site={str(p.get('site', 'ontop'))!r}, height_angstrom={float(p.get('height_angstrom', 2.0)):.3f}, "
            f"tilt_deg={float(p.get('tilt_deg', 0.0)):.1f}, azimuth_deg={float(p.get('azimuth_deg', 0.0)):.1f}, "
            f"absorber_on_adsorbate={bool(p.get('absorber_on_adsorbate', False))!r})"
        )
    if op.kind == "move_adsorbate":
        dxy = p.get("dxy", (0.0, 0.0))
        return f"{var_name} = taris.surface.move_adsorbate({var_name}, dz={float(p.get('dz', 0.0)):.3f}, dxy=({float(dxy[0]):.3f}, {float(dxy[1]):.3f}))"
    if op.kind == "vacancy":
        sym_arg = f", symbol={p.get('symbol')!r}" if p.get("symbol") else ""
        return f"{var_name} = taris.surface.add_vacancy({var_name}, target={parse_target(str(p.get('target', 'nearest_neighbor')))!r}, shell={int(p.get('shell', 1))}{sym_arg})"
    if op.kind == "substitutional":
        sym_arg = f", symbol={p.get('symbol')!r}" if p.get("symbol") else ""
        return f"{var_name} = taris.surface.add_substitutional({var_name}, {str(p.get('dopant', 'Ag'))!r}, target={parse_target(str(p.get('target', 'nearest_neighbor')))!r}, shell={int(p.get('shell', 1))}{sym_arg})"
    if op.kind == "interstitial":
        return f"{var_name} = taris.surface.add_interstitial({var_name}, {str(p.get('symbol', 'H'))!r}, position={p.get('position')!r})"
    if op.kind == "relax_layer":
        return f"{var_name} = taris.surface.relax_layer({var_name}, layer={int(p.get('layer', 1))}, dz_angstrom={float(p.get('dz_angstrom', 0.0)):.3f}, dr_radial_angstrom={float(p.get('dr_radial_angstrom', 0.0)):.3f})"
    if op.kind == "voronoi_es":
        return (
            f"{var_name} = taris.surface.add_empty_spheres({var_name}, "
            f"r_min={float(p.get('r_min', 0.55)):.3f}, "
            f"es_overlap={float(p.get('es_overlap', 0.0)):.3f}, "
            f"at_overlap={float(p.get('at_overlap', 0.0)):.3f}, "
            f"max_empty_spheres={int(p.get('max_empty_spheres', 16))})"
        )
    return f"# unsupported op: {op.kind}"


def generate_builder_script_lines(spec: BuilderSpec, ops: Sequence[ModOp]) -> list[str]:
    """Emit exact, runnable Python lines reproducing ``build_structure(spec, ops)``."""
    lines: list[str] = []
    mode = spec.source_mode
    core_hole = spec.core_hole.strip() or None
    abs_sym = spec.absorber_symbol.strip() if spec.absorber_symbol else None

    if mode == "file_raw":
        lines.append(
            f"raw_cl = taris.Cluster.from_file({spec.formula_or_path!r}, core_hole_label={core_hole!r})"
        )
        lines.append("atoms = taris.surface.cluster_to_ase(raw_cl)")
        for op in ops:
            lines.append(_format_op_call(op, "atoms"))
        lines.append(
            f"cluster = taris.surface.cluster_from_ase(atoms, core_hole={core_hole!r}, core_hole_fraction={float(spec.core_hole_fraction):.3f})"
        )
        return lines

    is_slab = mode in ("crystal_surface", "file_cleave")
    if mode == "crystal_surface":
        cs_arg = None if spec.crystalstructure == "auto" else spec.crystalstructure
        parts = [
            repr(spec.formula_or_path.strip()),
            f"facet={tuple(int(x) for x in spec.facet)!r}",
            f"layers={max(1, int(spec.layers))}",
            f"vacuum={float(spec.vacuum_ang):.2f}",
        ]
        if spec.a_ang is not None:
            parts.append(f"a={float(spec.a_ang):.4f}")
        if spec.c_ang is not None:
            parts.append(f"c={float(spec.c_ang):.4f}")
        if cs_arg is not None:
            parts.append(f"crystalstructure={cs_arg!r}")
        lines.append(f"base = taris.surface.make_surface_slab({', '.join(parts)})")
    elif mode == "crystal_bulk":
        lines.append("from ase.build import bulk")
        kw = []
        if spec.crystalstructure and spec.crystalstructure != "auto":
            kw.append(f"crystalstructure={spec.crystalstructure!r}")
        if spec.a_ang is not None:
            kw.append(f"a={float(spec.a_ang):.4f}")
        if spec.c_ang is not None:
            kw.append(f"c={float(spec.c_ang):.4f}")
        if spec.crystalstructure not in ("hcp", "wurtzite", "rhombohedral"):
            kw.append("cubic=True")
        kw_s = (", " + ", ".join(kw)) if kw else ""
        lines.append(f"raw_bulk = bulk({spec.formula_or_path.strip()!r}{kw_s})")
        lines.append("base = raw_bulk.repeat((3, 3, 3))")
    elif mode == "file_cleave":
        lines.append("import ase.io")
        lines.append(f"raw = ase.io.read({spec.formula_or_path!r})")
        lines.append(
            f"base = taris.surface.make_surface_slab(raw, facet={tuple(int(x) for x in spec.facet)!r}, "
            f"layers={max(1, int(spec.layers))}, vacuum={float(spec.vacuum_ang):.2f})"
        )
    elif mode == "file_bulk":
        lines.append("import ase.io")
        lines.append(f"raw = ase.io.read({spec.formula_or_path!r})")
        lines.append("base = raw.repeat((3, 3, 3))")

    pre_ops = [op for op in ops if is_slab and op.kind == "adsorbate" and op.params.get("on_slab", True)]
    post_ops = [op for op in ops if op not in pre_ops]

    for op in pre_ops:
        lines.append(_format_op_call(op, "base"))

    carve_parts = [
        "base",
        f"radius={float(spec.radius_ang):.2f}",
        f"shape={spec.shape!r}",
        f"absorber={parse_absorber(spec.absorber)!r}",
        f"core_hole={core_hole!r}",
        f"core_hole_fraction={float(spec.core_hole_fraction):.3f}",
        "as_cluster=False",
    ]
    if spec.depth_ang is not None:
        carve_parts.append(f"depth={float(spec.depth_ang):.2f}")
    if spec.shape == "cone":
        carve_parts.append(f"cone_half_angle_deg={float(spec.cone_half_angle_deg):.1f}")
    if abs_sym is not None:
        carve_parts.append(f"absorber_symbol={abs_sym!r}")
    lines.append(f"atoms = taris.surface.carve_surface_cluster({', '.join(carve_parts)})")

    for op in post_ops:
        lines.append(_format_op_call(op, "atoms"))

    lines.append(
        f"cluster = taris.surface.cluster_from_ase(atoms, core_hole={core_hole!r}, core_hole_fraction={float(spec.core_hole_fraction):.3f})"
    )
    return lines
