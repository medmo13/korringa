"""ASE-native surface slab, hemispherical cluster carver, defect, and adsorbate toolkit for Taris."""

from __future__ import annotations

import itertools
from typing import Any, Sequence

import numpy as np

from .muffintin import Cluster


def _require_ase():
    try:
        import ase
        import ase.build

        return ase, ase.build
    except ImportError as exc:
        raise ImportError("taris.surface requires ASE (`pip install ase`).") from exc


def cluster_to_ase(cluster: Cluster):
    """Convert a `taris.Cluster` to an `ase.Atoms` storing Taris site metadata in `info`/`arrays`."""
    ase, _ = _require_ase()
    atoms = ase.Atoms(
        symbols=list(cluster.symbols),
        positions=np.asarray(cluster.positions_angstrom, dtype=np.float64),
        pbc=False,
    )
    atoms.info["taris_absorber_index"] = int(cluster.absorber_index)
    if cluster.core_hole_labels is not None:
        abs_hole = cluster.core_hole_labels[cluster.absorber_index]
        if abs_hole is not None:
            atoms.info["taris_core_hole"] = abs_hole
    if cluster.charge_relaxation is not None:
        atoms.arrays["taris_charge_relaxation"] = np.asarray(cluster.charge_relaxation, dtype=np.int32)
        atoms.info["taris_charge_relaxation"] = bool(cluster.charge_relaxation[cluster.absorber_index])
    if cluster.ionicity is not None:
        atoms.arrays["taris_ionicity"] = np.asarray(cluster.ionicity, dtype=np.float64)
    if cluster.r_mt_angstrom is not None:
        atoms.arrays["taris_r_mt_angstrom"] = np.asarray(cluster.r_mt_angstrom, dtype=np.float64)
    if cluster.core_hole_fraction is not None:
        atoms.arrays["taris_core_hole_fraction"] = np.asarray(cluster.core_hole_fraction, dtype=np.float64)
        atoms.info["taris_core_hole_fraction"] = float(cluster.core_hole_fraction[cluster.absorber_index])
    if cluster.overlap_override is not None:
        atoms.arrays["taris_overlap_override"] = np.asarray(cluster.overlap_override, dtype=np.float64)
    if cluster.z_surf_angstrom is not None:
        atoms.info["taris_z_surf_angstrom"] = float(cluster.z_surf_angstrom)
    if cluster.temperature_K is not None:
        atoms.info["taris_temperature_K"] = float(cluster.temperature_K)
    if cluster.debye_temp_K is not None:
        atoms.info["taris_debye_temp_K"] = float(cluster.debye_temp_K)
    if cluster.metadata:
        import json

        atoms.info["taris_metadata"] = json.dumps(cluster.metadata, sort_keys=True)
    return atoms


def cluster_from_ase(
    atoms,
    *,
    absorber_index: int | None = None,
    core_hole: str | None = None,
    core_hole_fraction: float | None = None,
    charge_relaxation: bool | None = None,
) -> Cluster:
    """Convert an `ase.Atoms` (reading `atoms.info` / `atoms.arrays`) into a `taris.Cluster`."""
    return Cluster.from_ase(
        atoms,
        absorber_index=absorber_index,
        core_hole_label=core_hole,
        charge_relaxation=charge_relaxation,
        core_hole_fraction=core_hole_fraction,
    )


def _tag_layers_by_z(atoms, tol: float = 0.25) -> np.ndarray:
    """Assign 1-based layer indices from topmost z downward (substrate only if tagged)."""
    z = np.asarray(atoms.get_positions(), dtype=np.float64)[:, 2]
    is_ads = atoms.arrays.get("taris_is_adsorbate")
    sub_mask = np.ones(len(atoms), dtype=bool) if is_ads is None else (np.asarray(is_ads) == 0)
    z_sub = z[sub_mask]
    layers = np.zeros(len(atoms), dtype=np.int32)
    if z_sub.size == 0:
        atoms.arrays["taris_layer"] = layers
        return layers
    order = np.argsort(-z_sub)
    layer_id = 1
    ref_z = z_sub[order[0]]
    sub_layers = np.zeros(z_sub.size, dtype=np.int32)
    for idx in order:
        if abs(z_sub[idx] - ref_z) > tol:
            layer_id += 1
            ref_z = z_sub[idx]
        sub_layers[idx] = layer_id
    layers[sub_mask] = sub_layers
    atoms.arrays["taris_layer"] = layers
    return layers


def make_surface_slab(
    element_or_bulk: Any,
    facet: tuple[int, int, int] = (1, 1, 1),
    layers: int = 6,
    *,
    a: float | None = None,
    c: float | None = None,
    vacuum: float = 12.0,
    crystalstructure: str | None = None,
    repeat: tuple[int, int, int] = (1, 1, 1),
) -> Any:
    """Build a periodic ASE `(hkl)` surface slab with layer tags (`taris_layer`, 1 = topmost).

    Parameters
    ----------
    element_or_bulk : str | ase.Atoms
        Element symbol (e.g. ``"Cu"``, ``"W"``, ``"Si"``, ``"Ru"``) or a bulk `ase.Atoms` cell.
    facet : tuple[int, int, int]
        Miller indices `(h, k, l)`.
    layers : int
        Number of atomic layers parallel to the surface.
    """
    ase, ase_build = _require_ase()
    if isinstance(element_or_bulk, str):
        kw: dict[str, Any] = {}
        if crystalstructure is not None:
            kw["crystalstructure"] = crystalstructure
        if a is not None:
            kw["a"] = float(a)
        if c is not None:
            kw["c"] = float(c)
        bulk = ase_build.bulk(element_or_bulk, **kw)
    elif hasattr(element_or_bulk, "get_positions") and hasattr(element_or_bulk, "get_cell"):
        bulk = element_or_bulk.copy()
    else:
        raise TypeError("element_or_bulk must be a chemical symbol string or an ASE Atoms bulk cell.")

    slab = ase_build.surface(
        bulk, indices=tuple(int(x) for x in facet), layers=int(layers), vacuum=float(vacuum), periodic=True
    )
    if tuple(repeat) != (1, 1, 1):
        slab = slab.repeat(tuple(int(x) for x in repeat))
    slab.arrays["taris_is_adsorbate"] = np.zeros(len(slab), dtype=np.int32)
    _tag_layers_by_z(slab)
    slab.info["taris_facet"] = tuple(int(x) for x in facet)
    return slab


def _resolve_absorber_index(
    atoms,
    absorber: str | int | Sequence[float],
    absorber_symbol: str | None = None,
) -> int:
    pos = np.asarray(atoms.get_positions(), dtype=np.float64)
    syms = np.array(atoms.get_chemical_symbols())
    n = len(syms)
    if n == 0:
        raise ValueError("Empty structure has no absorber site.")

    if isinstance(absorber, (int, np.integer)):
        idx = int(absorber)
        if not (0 <= idx < n):
            raise ValueError(f"absorber index {idx} out of range [0, {n})")
        return idx

    if isinstance(absorber, (tuple, list, np.ndarray)):
        target = np.asarray(absorber, dtype=np.float64)
        mask = np.ones(n, dtype=bool) if absorber_symbol is None else (syms == absorber_symbol)
        cand = np.where(mask)[0]
        if cand.size == 0:
            raise ValueError(f"No atoms matching absorber_symbol={absorber_symbol!r}.")
        d2 = np.sum((pos[cand] - target[None, :]) ** 2, axis=1)
        return int(cand[int(np.argmin(d2))])

    key = str(absorber).strip().lower()
    layers = atoms.arrays.get("taris_layer")
    if layers is None:
        layers = _tag_layers_by_z(atoms)
    is_ads = atoms.arrays.get("taris_is_adsorbate", np.zeros(n, dtype=np.int32))
    center_xy = np.mean(pos[:, :2], axis=0)

    def _pick_closest_xy(cand_indices: np.ndarray) -> int:
        if cand_indices.size == 0:
            raise ValueError(
                f"No candidate atoms found for absorber={absorber!r}, symbol={absorber_symbol!r}."
            )
        d2_xy = np.sum((pos[cand_indices, :2] - center_xy[None, :]) ** 2, axis=1)
        # Prefer highest z among equal lateral radius
        order = np.lexsort((-pos[cand_indices, 2], np.round(d2_xy, 5)))
        return int(cand_indices[int(order[0])])

    mask = np.ones(n, dtype=bool) if absorber_symbol is None else (syms == absorber_symbol)
    if key == "adsorbate":
        ads_cand = np.where(mask & (is_ads > 0))[0]
        if ads_cand.size == 0:
            ads_cand = np.where(mask)[0]
            max_z = np.max(pos[ads_cand, 2])
            ads_cand = ads_cand[pos[ads_cand, 2] >= max_z - 0.15]
        return _pick_closest_xy(ads_cand)
    if key == "surface":
        surf_cand = np.where(mask & (layers == 1))[0]
        if surf_cand.size == 0:
            cand = np.where(mask)[0]
            max_z = np.max(pos[cand, 2])
            surf_cand = cand[pos[cand, 2] >= max_z - 0.25]
        return _pick_closest_xy(surf_cand)
    if key == "subsurface":
        sub_cand = np.where(mask & (layers == 2))[0]
        return _pick_closest_xy(sub_cand)
    if key.startswith("layer:"):
        lay_num = int(key.split(":", 1)[1])
        lay_cand = np.where(mask & (layers == lay_num))[0]
        return _pick_closest_xy(lay_cand)
    if key == "bulk":
        cand = np.where(mask)[0]
        mid = np.median(pos[cand], axis=0)
        d2 = np.sum((pos[cand] - mid[None, :]) ** 2, axis=1)
        return int(cand[int(np.argmin(d2))])
    raise ValueError(
        f"Unknown absorber selector {absorber!r}. Use int, xyz, 'surface', 'subsurface', 'adsorbate', 'layer:<n>', or 'bulk'."
    )


def carve_surface_cluster(
    slab,
    *,
    radius: float = 8.0,
    shape: str = "hemisphere",
    depth: float | None = None,
    cone_half_angle_deg: float = 60.0,
    absorber: str | int | Sequence[float] = "surface",
    absorber_symbol: str | None = None,
    core_hole: str | None = "2p",
    core_hole_fraction: float = 1.0,
    charge_relaxation: bool = True,
    z_surf_angstrom: float | None = None,
    temperature_K: float | None = None,
    debye_temp_K: float | None = None,
    as_cluster: bool = False,
):
    """Carve a periodic-image-tiled surface cluster around the chosen absorber atom.

    Shapes
    ------
    - ``"hemisphere"``: surface-terminated cut keeping all atoms with `|r - r_abs| <= radius`
      (and `z >= z_abs - depth` if `depth` is given). Preserves overlayers/adsorbates above
      subsurface absorbers so forward-focusing chains remain intact.
    - ``"lower_hemisphere"``: strictly `|r - r_abs| <= radius` and `z <= z_abs + 1e-3`.
    - ``"sphere"``: full 3D sphere `|r - r_abs| <= radius`.
    - ``"cylinder"``: `rho_xy <= radius` and `z >= z_abs - (depth or radius)`.
    - ``"cone"``: atoms inside `|r - r_abs| <= radius` within `cone_half_angle_deg` of `+z` (upward forward cone) or `-z` if `cone_half_angle_deg < 0`.

    Returns `ase.Atoms` (with absorber shifted to `(0, 0, 0)` at index `0` and metadata stored
    in `atoms.info`/`atoms.arrays`), or a `taris.Cluster` when ``as_cluster=True``.
    """
    ase, _ = _require_ase()
    R = float(radius)
    if R <= 0.0:
        raise ValueError(f"radius must be positive, got {radius}")

    abs_idx_slab = _resolve_absorber_index(slab, absorber, absorber_symbol=absorber_symbol)
    pos0 = np.asarray(slab.get_positions(), dtype=np.float64)
    r_abs = pos0[abs_idx_slab].copy()
    syms0 = slab.get_chemical_symbols()
    n0 = len(syms0)

    cell = np.asarray(slab.get_cell(), dtype=np.float64)
    pbc = np.asarray(slab.get_pbc(), dtype=bool)
    active_axes = [ax for ax in range(3) if pbc[ax] and np.linalg.norm(cell[ax]) > 1e-6]
    rec_lens = {}
    if active_axes:
        sub_cell = cell[active_axes]
        pinv_t = np.linalg.pinv(sub_cell.T)
        for col_i, ax in enumerate(active_axes):
            rec_lens[ax] = float(np.linalg.norm(pinv_t[col_i]))
    ranges = []
    for ax in range(3):
        if ax in rec_lens:
            # Find conservative integer tile range from active periodic sub-basis reciprocal projection
            k_rep = int(np.ceil((R + (depth or R)) * rec_lens[ax])) + 1
            ranges.append(range(-k_rep, k_rep + 1))
        else:
            ranges.append(range(0, 1))

    # Preserve custom site arrays during replication
    ion0 = slab.arrays.get("taris_ionicity")
    rmt0 = slab.arrays.get("taris_r_mt_angstrom")
    ov0 = slab.arrays.get("taris_overlap_override")
    crelax0 = slab.arrays.get("taris_charge_relaxation")
    chf0 = slab.arrays.get("taris_core_hole_fraction")
    ads0 = slab.arrays.get("taris_is_adsorbate")
    lay0 = slab.arrays.get("taris_layer")

    pts: list[np.ndarray] = []
    out_syms: list[str] = []
    out_meta: list[
        tuple[float, int, float | None, float | None, float | None, int | None, int, int, float | None]
    ] = []
    seen: set[tuple[int, int, int]] = set()

    sh = shape.strip().lower()
    for n1, n2, n3 in itertools.product(*ranges):
        shift = n1 * cell[0] + n2 * cell[1] + n3 * cell[2]
        for i in range(n0):
            rel = (pos0[i] + shift) - r_abs
            dist = float(np.linalg.norm(rel))
            keep = False
            if sh in ("hemisphere", "sphere"):
                keep = dist <= R + 1e-7
                if keep and depth is not None:
                    keep = rel[2] >= -(float(depth) + 1e-7)
            elif sh == "lower_hemisphere":
                keep = (dist <= R + 1e-7) and (rel[2] <= 1e-4)
                if keep and depth is not None:
                    keep = rel[2] >= -(float(depth) + 1e-7)
            elif sh == "cylinder":
                rho_xy = float(np.hypot(rel[0], rel[1]))
                dlim = float(depth) if depth is not None else R
                keep = (rho_xy <= R + 1e-7) and (rel[2] >= -(dlim + 1e-7))
            elif sh == "cone":
                if dist < 1e-8:
                    keep = True
                elif dist <= R + 1e-7:
                    cos_t = rel[2] / dist
                    if cone_half_angle_deg >= 0.0:
                        keep = cos_t >= np.cos(np.deg2rad(cone_half_angle_deg)) - 1e-9
                    else:
                        keep = cos_t <= -np.cos(np.deg2rad(abs(cone_half_angle_deg))) + 1e-9
            else:
                raise ValueError(f"Unknown cluster shape: {shape!r}")

            if not keep:
                continue

            key = (int(round(rel[0] * 1e4)), int(round(rel[1] * 1e4)), int(round(rel[2] * 1e4)))
            if key in seen:
                continue
            seen.add(key)

            is_self = 1 if (n1 == 0 and n2 == 0 and n3 == 0 and i == abs_idx_slab) else 0
            pts.append(rel)
            out_syms.append(syms0[i])
            out_meta.append(
                (
                    dist,
                    is_self,
                    None if ion0 is None else float(ion0[i]),
                    None if rmt0 is None else float(rmt0[i]),
                    None if ov0 is None else float(ov0[i]),
                    None if crelax0 is None else int(crelax0[i]),
                    0 if ads0 is None else int(ads0[i]),
                    0 if lay0 is None else int(lay0[i]),
                    None if chf0 is None else float(chf0[i]),
                )
            )

    if not pts:
        raise RuntimeError("No atoms matched the carving specification.")

    # Sort with absorber first, then increasing radial distance
    order = sorted(range(len(pts)), key=lambda idx: (0 if out_meta[idx][1] == 1 else 1, out_meta[idx][0]))
    sorted_pos = np.array([pts[k] for k in order], dtype=np.float64)
    sorted_syms = [out_syms[k] for k in order]

    atoms = ase.Atoms(symbols=sorted_syms, positions=sorted_pos, pbc=False)
    atoms.info["taris_absorber_index"] = 0
    if core_hole is not None:
        atoms.info["taris_core_hole"] = str(core_hole)
    atoms.info["taris_core_hole_fraction"] = float(core_hole_fraction)
    atoms.info["taris_charge_relaxation"] = bool(charge_relaxation)
    atoms.info["taris_cut_shape"] = sh
    atoms.info["taris_cut_radius_angstrom"] = R
    if z_surf_angstrom is not None:
        z_surf = float(z_surf_angstrom)
    elif "taris_z_surf_angstrom" in slab.info:
        z_surf = float(slab.info["taris_z_surf_angstrom"]) - float(r_abs[2])
    else:
        sub_mask = (
            (np.asarray(ads0) == 0)
            if (ads0 is not None and np.any(np.asarray(ads0) == 0))
            else np.ones(n0, dtype=bool)
        )
        z_surf = float(np.max(pos0[sub_mask, 2]) - r_abs[2])
    atoms.info["taris_z_surf_angstrom"] = z_surf
    temp_k = temperature_K if temperature_K is not None else slab.info.get("taris_temperature_K")
    debye_k = debye_temp_K if debye_temp_K is not None else slab.info.get("taris_debye_temp_K")
    if temp_k is not None:
        atoms.info["taris_temperature_K"] = float(temp_k)
    if debye_k is not None:
        atoms.info["taris_debye_temp_K"] = float(debye_k)

    if ion0 is not None:
        atoms.arrays["taris_ionicity"] = np.array([out_meta[k][2] for k in order], dtype=np.float64)
    if rmt0 is not None:
        atoms.arrays["taris_r_mt_angstrom"] = np.array([out_meta[k][3] for k in order], dtype=np.float64)
    if ov0 is not None:
        atoms.arrays["taris_overlap_override"] = np.array([out_meta[k][4] for k in order], dtype=np.float64)
    if crelax0 is not None:
        atoms.arrays["taris_charge_relaxation"] = np.array([out_meta[k][5] for k in order], dtype=np.int32)
    else:
        cr = np.ones(len(order), dtype=np.int32)
        cr[0] = 1 if charge_relaxation else 0
        atoms.arrays["taris_charge_relaxation"] = cr
    if chf0 is not None:
        atoms.arrays["taris_core_hole_fraction"] = np.array([out_meta[k][8] for k in order], dtype=np.float64)
    else:
        chf_arr = np.ones(len(order), dtype=np.float64)
        chf_arr[0] = float(core_hole_fraction)
        atoms.arrays["taris_core_hole_fraction"] = chf_arr
    if ads0 is not None:
        atoms.arrays["taris_is_adsorbate"] = np.array([out_meta[k][6] for k in order], dtype=np.int32)
    if lay0 is not None:
        atoms.arrays["taris_layer"] = np.array([out_meta[k][7] for k in order], dtype=np.int32)

    if as_cluster:
        return Cluster.from_ase(atoms)
    return atoms


def _pick_target_site(
    atoms, target: str | int | Sequence[float], *, shell: int = 1, symbol: str | None = None
) -> int:
    pos = np.asarray(atoms.get_positions(), dtype=np.float64)
    syms = np.array(atoms.get_chemical_symbols())
    n = len(syms)
    abs_idx = int(atoms.info.get("taris_absorber_index", 0))
    if isinstance(target, (int, np.integer)):
        idx = int(target)
        if not (0 <= idx < n):
            raise ValueError(f"target index {idx} out of range [0, {n})")
        return idx
    if isinstance(target, (tuple, list, np.ndarray)):
        t = np.asarray(target, dtype=np.float64)
        mask = np.ones(n, dtype=bool) if symbol is None else (syms == symbol)
        cand = np.where(mask)[0]
        if cand.size == 0:
            raise ValueError(f"No site matches symbol={symbol!r}.")
        return int(cand[int(np.argmin(np.sum((pos[cand] - t[None, :]) ** 2, axis=1)))])

    key = str(target).strip().lower()
    if key in ("nearest_neighbor", "nn"):
        d = np.linalg.norm(pos - pos[abs_idx], axis=1)
        mask = np.arange(n) != abs_idx
        if symbol is not None:
            mask &= syms == symbol
        cand = np.where(mask)[0]
        if cand.size == 0:
            raise ValueError(f"No neighbor site matches symbol={symbol!r}.")
        # Group into shells separated by > 0.25 A
        order = cand[np.argsort(d[cand])]
        shells: list[list[int]] = []
        for idx in order:
            if not shells or abs(d[idx] - d[shells[-1][0]]) > 0.25:
                shells.append([int(idx)])
            else:
                shells[-1].append(int(idx))
        s_idx = max(0, min(int(shell) - 1, len(shells) - 1))
        # Prefer highest z neighbor in the chosen shell
        best = max(shells[s_idx], key=lambda k: pos[k, 2])
        return int(best)
    raise ValueError(f"Unsupported target specification: {target!r}")


def add_vacancy(
    atoms_or_cluster,
    target: str | int | Sequence[float] = "nearest_neighbor",
    *,
    shell: int = 1,
    symbol: str | None = None,
):
    """Remove the target site (default: 1st nearest neighbor of absorber) and preserve metadata."""
    is_cl = isinstance(atoms_or_cluster, Cluster)
    atoms = cluster_to_ase(atoms_or_cluster) if is_cl else atoms_or_cluster.copy()
    abs_idx = int(atoms.info.get("taris_absorber_index", 0))
    idx = _pick_target_site(atoms, target, shell=shell, symbol=symbol)
    if idx == abs_idx:
        raise ValueError("Refusing to delete the absorber atom itself.")
    del atoms[idx]
    if idx < abs_idx:
        atoms.info["taris_absorber_index"] = abs_idx - 1
    return Cluster.from_ase(atoms) if is_cl else atoms


def add_substitutional(
    atoms_or_cluster,
    dopant: str,
    target: str | int | Sequence[float] = "nearest_neighbor",
    *,
    shell: int = 1,
    symbol: str | None = None,
):
    """Substitute the chemical identity at `target` with `dopant`."""
    is_cl = isinstance(atoms_or_cluster, Cluster)
    atoms = cluster_to_ase(atoms_or_cluster) if is_cl else atoms_or_cluster.copy()
    idx = _pick_target_site(atoms, target, shell=shell, symbol=symbol)
    syms = list(atoms.get_chemical_symbols())
    syms[idx] = str(dopant)
    atoms.set_chemical_symbols(syms)
    return Cluster.from_ase(atoms) if is_cl else atoms


def add_interstitial(
    atoms_or_cluster,
    symbol: str,
    position: Sequence[float] | None = None,
):
    """Insert an interstitial `symbol` atom at `position` (or automatic tetrahedral/octahedral void near absorber)."""
    ase, _ = _require_ase()
    is_cl = isinstance(atoms_or_cluster, Cluster)
    atoms = cluster_to_ase(atoms_or_cluster) if is_cl else atoms_or_cluster.copy()
    pos = np.asarray(atoms.get_positions(), dtype=np.float64)
    abs_idx = int(atoms.info.get("taris_absorber_index", 0))
    if position is None:
        # Automatic void near absorber: centroid of 3 nearest neighbors in a non-collinear pocket
        if len(pos) < 2:
            coord = pos[abs_idx] + np.array([1.5, 0.0, 0.0], dtype=np.float64)
        else:
            d = np.linalg.norm(pos - pos[abs_idx], axis=1)
            order = np.argsort(d)
            nbrs = pos[order[1 : min(4, len(order))]]
            coord = np.mean(np.vstack([pos[abs_idx], nbrs]), axis=0)
    else:
        coord = np.asarray(position, dtype=np.float64)
    saved_arrays = {k: v.copy() for k, v in atoms.arrays.items() if k not in ("numbers", "positions")}
    saved_info = dict(atoms.info)
    atoms.append(ase.Atom(str(symbol), position=coord))
    for k, arr in saved_arrays.items():
        pad_val = 0 if np.issubdtype(arr.dtype, np.integer) else 0.0
        if k == "taris_overlap_override":
            pad_val = -1.0
        elif k == "taris_core_hole_fraction":
            pad_val = 1.0
        elif k == "taris_charge_relaxation":
            pad_val = 1
        atoms.arrays[k] = np.append(arr, np.array([pad_val], dtype=arr.dtype))
    atoms.info.update(saved_info)
    return Cluster.from_ase(atoms) if is_cl else atoms


def relax_layer(
    atoms_or_cluster,
    layer: int = 1,
    *,
    dz_angstrom: float = 0.0,
    dr_radial_angstrom: float = 0.0,
):
    """Shift surface `layer` vertically by `dz_angstrom` and/or radially breathe around absorber."""
    is_cl = isinstance(atoms_or_cluster, Cluster)
    atoms = cluster_to_ase(atoms_or_cluster) if is_cl else atoms_or_cluster.copy()
    pos = np.asarray(atoms.get_positions(), dtype=np.float64)
    layers = atoms.arrays.get("taris_layer")
    if layers is None:
        layers = _tag_layers_by_z(atoms)
    mask = layers == int(layer)
    if dz_angstrom != 0.0:
        pos[mask, 2] += float(dz_angstrom)
    if dr_radial_angstrom != 0.0:
        abs_idx = int(atoms.info.get("taris_absorber_index", 0))
        r_abs = pos[abs_idx].copy()
        for i in np.where(mask)[0]:
            if i == abs_idx:
                continue
            v = pos[i] - r_abs
            dist = float(np.linalg.norm(v))
            if dist > 1e-8:
                pos[i] += float(dr_radial_angstrom) * (v / dist)
    atoms.set_positions(pos)
    return Cluster.from_ase(atoms) if is_cl else atoms


def _build_adsorbate_atoms(adsorbate: Any):
    ase, ase_build = _require_ase()
    if hasattr(adsorbate, "get_positions"):
        return adsorbate.copy()
    if isinstance(adsorbate, str):
        if (
            len(adsorbate) <= 2
            and adsorbate.isalpha()
            and adsorbate[0].isupper()
            and (len(adsorbate) == 1 or adsorbate[1].islower())
        ):
            return ase.Atoms(adsorbate, positions=[(0.0, 0.0, 0.0)])
        try:
            mol = ase_build.molecule(adsorbate)
            # Align anchor atom (index 0) at origin with COM along +z
            pos = mol.get_positions() - mol.get_positions()[0]
            mol.set_positions(pos)
            return mol
        except Exception:
            if adsorbate.upper() in ("CO", "NO", "CN"):
                a, b = adsorbate[0], adsorbate[1]
                return ase.Atoms([a, b], positions=[(0.0, 0.0, 0.0), (0.0, 0.0, 1.15)])
            raise
    raise TypeError(f"Unsupported adsorbate type: {type(adsorbate)!r}")


def place_adsorbate(
    slab_or_cluster,
    adsorbate: Any,
    *,
    site: str = "ontop",
    height_angstrom: float = 2.0,
    tilt_deg: float = 0.0,
    azimuth_deg: float = 0.0,
    anchor_index: int | None = None,
    absorber_on_adsorbate: bool = False,
):
    """Place an atom or molecule (`'O'`, `'CO'`, or `ase.Atoms`) on `'ontop'`, `'bridge'`, `'hollow'`, `'fcc'`, or `'hcp'`."""
    ase, _ = _require_ase()
    is_cl = isinstance(slab_or_cluster, Cluster)
    atoms = cluster_to_ase(slab_or_cluster) if is_cl else slab_or_cluster.copy()
    pos = np.asarray(atoms.get_positions(), dtype=np.float64)
    layers = atoms.arrays.get("taris_layer")
    if layers is None:
        layers = _tag_layers_by_z(atoms)

    top_idx = np.where(layers == 1)[0]
    if top_idx.size == 0:
        top_idx = np.arange(len(atoms))

    if anchor_index is None:
        center_xy = np.mean(pos[top_idx, :2], axis=0)
        anchor_idx = int(
            top_idx[int(np.argmin(np.sum((pos[top_idx, :2] - center_xy[None, :]) ** 2, axis=1)))]
        )
    else:
        anchor_idx = int(anchor_index)

    r_anchor = pos[anchor_idx].copy()
    others = [int(i) for i in top_idx if int(i) != anchor_idx]
    others.sort(key=lambda k: float(np.linalg.norm(pos[k] - r_anchor)))

    s_key = site.strip().lower()
    if s_key == "ontop" or len(others) == 0:
        site_xy = r_anchor[:2]
        z_ref = float(r_anchor[2])
    elif s_key == "bridge" or len(others) < 2:
        p1 = pos[others[0]]
        site_xy = 0.5 * (r_anchor[:2] + p1[:2])
        z_ref = 0.5 * float(r_anchor[2] + p1[2])
    elif s_key in ("hollow", "fcc", "hcp"):
        # Find pairs (j, k) among nearest surface neighbors forming the smallest triangle
        best_perim = np.inf
        sub_idx = np.where(layers == 2)[0]
        candidates: list[tuple[np.ndarray, float]] = []
        pool = others[: min(6, len(others))]
        for a_i, b_i in itertools.combinations(pool, 2):
            p1, p2 = pos[a_i], pos[b_i]
            perim = float(
                np.linalg.norm(r_anchor - p1) + np.linalg.norm(p1 - p2) + np.linalg.norm(p2 - r_anchor)
            )
            if perim < best_perim + 0.35:
                if perim < best_perim:
                    best_perim = perim
                cxy = (r_anchor[:2] + p1[:2] + p2[:2]) / 3.0
                cz = float(r_anchor[2] + p1[2] + p2[2]) / 3.0
                min_sub_d = (
                    float(np.min(np.linalg.norm(pos[sub_idx, :2] - cxy[None, :], axis=1)))
                    if sub_idx.size
                    else 1.0
                )
                candidates.append((np.array([cxy[0], cxy[1], cz]), min_sub_d))
        if s_key == "hcp":
            chosen = min(candidates, key=lambda item: item[1])[0]
        elif s_key == "fcc":
            chosen = max(candidates, key=lambda item: item[1])[0]
        else:
            chosen = candidates[0][0]
        site_xy = chosen[:2]
        z_ref = float(chosen[2])
    else:
        raise ValueError(
            f"Unknown adsorption site {site!r}. Use 'ontop', 'bridge', 'hollow', 'fcc', or 'hcp'."
        )

    ads = _build_adsorbate_atoms(adsorbate)
    ads_pos = np.asarray(ads.get_positions(), dtype=np.float64)
    # Orient lowest atom (anchor atom) at origin and molecular axis along +z if multi-atom
    anchor_local_idx = int(np.argmin(ads_pos[:, 2]))
    ads_pos = ads_pos - ads_pos[anchor_local_idx]
    if abs(tilt_deg) > 1e-9 or abs(azimuth_deg) > 1e-9:
        th = np.deg2rad(tilt_deg)
        ph = np.deg2rad(azimuth_deg)
        # Tilt around y then rotate around z
        ry = np.array([[np.cos(th), 0.0, np.sin(th)], [0.0, 1.0, 0.0], [-np.sin(th), 0.0, np.cos(th)]])
        rz = np.array([[np.cos(ph), -np.sin(ph), 0.0], [np.sin(ph), np.cos(ph), 0.0], [0.0, 0.0, 1.0]])
        ads_pos = (rz @ (ry @ ads_pos.T)).T

    target_origin = np.array([site_xy[0], site_xy[1], z_ref + float(height_angstrom)], dtype=np.float64)
    ads_pos = ads_pos + target_origin[None, :]
    ads.set_positions(ads_pos)

    start_idx = len(atoms)
    saved_info = dict(atoms.info)
    saved_arrays = {k: v.copy() for k, v in atoms.arrays.items() if k not in ("numbers", "positions")}
    atoms.extend(ads)
    m = len(ads)
    for k, arr in saved_arrays.items():
        if k == "taris_is_adsorbate":
            ext = np.ones(m, dtype=np.int32)
        elif k == "taris_overlap_override":
            ext = np.full(m, -1.0, dtype=np.float64)
        elif k == "taris_core_hole_fraction":
            ext = np.ones(m, dtype=np.float64)
        elif k == "taris_charge_relaxation":
            ext = np.ones(m, dtype=np.int32)
        else:
            ext = np.zeros(m, dtype=arr.dtype)
        atoms.arrays[k] = np.concatenate([arr, ext])
    if "taris_is_adsorbate" not in atoms.arrays:
        tag = np.zeros(len(atoms), dtype=np.int32)
        tag[start_idx:] = 1
        atoms.arrays["taris_is_adsorbate"] = tag
    atoms.info.update(saved_info)
    if absorber_on_adsorbate:
        atoms.info["taris_absorber_index"] = start_idx + anchor_local_idx
    return Cluster.from_ase(atoms) if is_cl else atoms


def move_adsorbate(
    atoms_or_cluster,
    *,
    dz: float = 0.0,
    dxy: tuple[float, float] = (0.0, 0.0),
):
    """Translate tagged adsorbate atoms (`taris_is_adsorbate == 1`) cleanly by `(dxy[0], dxy[1], dz)`."""
    is_cl = isinstance(atoms_or_cluster, Cluster)
    atoms = cluster_to_ase(atoms_or_cluster) if is_cl else atoms_or_cluster.copy()
    mask = atoms.arrays.get("taris_is_adsorbate")
    if mask is None or not np.any(mask > 0):
        raise ValueError("No tagged adsorbate atoms (`taris_is_adsorbate`) found on structure.")
    pos = np.asarray(atoms.get_positions(), dtype=np.float64)
    idx = np.asarray(mask) > 0
    pos[idx, 0] += float(dxy[0])
    pos[idx, 1] += float(dxy[1])
    pos[idx, 2] += float(dz)
    atoms.set_positions(pos)
    return Cluster.from_ase(atoms) if is_cl else atoms


def _real_atom_nn_radii_angstrom(
    symbols: Sequence[str],
    positions_angstrom: np.ndarray,
    *,
    at_overlap: float = 0.0,
    hydrogen_radius_angstrom: float = 0.9,
) -> np.ndarray:
    """Compute Pass-1 touching/overlapped atomic MT radii using only real atoms (Z > 0)."""
    from .atomic import atomic_z_from_symbol

    n = len(symbols)
    z_arr = np.array([atomic_z_from_symbol(s) for s in symbols], dtype=np.int32)
    real_idx = np.where(z_arr > 0)[0]
    radii = np.full(n, 1.32, dtype=np.float64)
    if real_idx.size <= 1:
        return radii
    r_real = positions_angstrom[real_idx]
    diff = r_real[:, None, :] - r_real[None, :, :]
    dmat = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dmat, np.inf)
    nn_real = np.min(dmat, axis=1)
    for k, i in enumerate(real_idx):
        rt = 0.5 * float(nn_real[k])
        if z_arr[i] == 1 and hydrogen_radius_angstrom > 0.0:
            rt = min(rt, float(hydrogen_radius_angstrom))
        radii[i] = rt * (1.0 + float(at_overlap))
    return radii


def find_void_candidates(
    atoms_or_cluster,
    *,
    at_overlap: float = 0.0,
    hydrogen_radius_angstrom: float = 0.9,
    merge_tol_angstrom: float = 0.18,
    include_surface_vacuum: bool = False,
    z_vac_max: float = 2.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Discover exact interstitial void centers & touching clearance radii via 3D Delaunay/Voronoi geometry.

    Returns ``(centers_angstrom [K, 3], clearance_radii_angstrom [K])`` sorted by descending radius.
    """
    from scipy.spatial import Delaunay
    from .atomic import atomic_z_from_symbol

    is_cl = isinstance(atoms_or_cluster, Cluster)
    if is_cl:
        symbols = list(atoms_or_cluster.symbols)
        pos_all = np.asarray(atoms_or_cluster.positions_angstrom, dtype=np.float64)
        abs_idx = int(atoms_or_cluster.absorber_index)
    else:
        symbols = list(atoms_or_cluster.get_chemical_symbols())
        pos_all = np.asarray(atoms_or_cluster.get_positions(), dtype=np.float64)
        abs_idx = int(getattr(atoms_or_cluster, "info", {}).get("taris_absorber_index", 0))

    z_all = np.array([atomic_z_from_symbol(s) for s in symbols], dtype=np.int32)
    real_mask = z_all > 0
    pos = pos_all[real_mask]
    syms_real = [symbols[i] for i in np.where(real_mask)[0]]
    n_real = pos.shape[0]
    if n_real < 4:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64)

    r_at = _real_atom_nn_radii_angstrom(
        syms_real,
        pos,
        at_overlap=at_overlap,
        hydrogen_radius_angstrom=hydrogen_radius_angstrom,
    )
    center_geom = np.mean(pos, axis=0)
    r_env = float(np.max(np.linalg.norm(pos - center_geom[None, :], axis=1)))
    nn_scale = float(np.median(r_at)) * 2.0

    from scipy.spatial import QhullError

    try:
        tri = Delaunay(pos)
    except QhullError:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64)
    simplices = pos[tri.simplices]  # (M, 4, 3)
    p0 = simplices[:, 0, :]
    a = simplices[:, 1, :] - p0
    b = simplices[:, 2, :] - p0
    c = simplices[:, 3, :] - p0
    M = np.stack([a, b, c], axis=1)  # (M, 3, 3)
    dets = np.linalg.det(M)
    edge_max = np.max(np.linalg.norm(M, axis=2), axis=1)
    good = (np.abs(dets) > 1e-3 * (nn_scale**3)) & (edge_max < 3.2 * max(1.0, nn_scale))

    cand_pts: list[np.ndarray] = []
    if np.any(good):
        Mg = M[good]
        p0g = p0[good]
        rhs = 0.5 * np.sum(Mg * Mg, axis=2)
        offsets = np.linalg.solve(Mg, rhs[..., None])[..., 0]
        centers = p0g + offsets
        inside = (tri.find_simplex(centers) >= 0) & (
            np.linalg.norm(centers - center_geom[None, :], axis=1) <= 0.96 * r_env
        )
        if np.any(inside):
            cand_pts.extend(centers[inside])

    if include_surface_vacuum and n_real >= 6:
        z_top = float(np.max(pos[:, 2]))
        top_mask = pos[:, 2] >= (z_top - 0.85)
        if int(np.sum(top_mask)) >= 3:
            xy_top = pos[top_mask, :2]
            z_mean_top = float(np.mean(pos[top_mask, 2]))
            try:
                tri2 = Delaunay(xy_top)
            except QhullError:
                tri2 = None
            if tri2 is None:
                s2 = np.zeros((0, 3, 2), dtype=np.float64)
            else:
                s2 = xy_top[tri2.simplices]
            t0 = s2[:, 0, :]
            ea = s2[:, 1, :] - t0
            eb = s2[:, 2, :] - t0
            M2 = np.stack([ea, eb], axis=1)
            det2 = M2[:, 0, 0] * M2[:, 1, 1] - M2[:, 0, 1] * M2[:, 1, 0]
            e2max = np.max(np.linalg.norm(M2, axis=2), axis=1)
            g2 = (np.abs(det2) > 1e-3 * (nn_scale**2)) & (e2max < 2.8 * max(1.0, nn_scale))
            if np.any(g2):
                M2g = M2[g2]
                rhs2 = 0.5 * np.sum(M2g * M2g, axis=2)
                cxy = t0[g2] + np.linalg.solve(M2g, rhs2[..., None])[..., 0]
                in2 = tri2.find_simplex(cxy) >= 0
                for pt2 in cxy[in2]:
                    for z_off in np.linspace(0.65, float(z_vac_max), 2):
                        cand_pts.append(np.array([pt2[0], pt2[1], z_mean_top + z_off], dtype=np.float64))

    if not cand_pts:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64)

    raw = np.asarray(cand_pts, dtype=np.float64)
    # Compute clearance radius against every Pass-1 real-atom sphere
    d_raw = np.linalg.norm(raw[:, None, :] - pos[None, :, :], axis=2)
    r_clear_raw = np.min(d_raw - r_at[None, :], axis=1)
    valid = r_clear_raw > 0.15
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64)
    raw = raw[valid]
    r_clear_raw = r_clear_raw[valid]

    # Cluster nearby Voronoi vertices (e.g. octahedral shared Delaunay diagonals) to preserve exact symmetry
    order = np.argsort(-r_clear_raw)
    merged_pts: list[np.ndarray] = []
    used = np.zeros(raw.shape[0], dtype=bool)
    tol2 = float(merge_tol_angstrom) ** 2
    for idx in order:
        if used[idx]:
            continue
        p = raw[idx]
        d2 = np.sum((raw - p[None, :]) ** 2, axis=1)
        grp = (~used) & (d2 <= tol2)
        used[grp] = True
        merged_pts.append(np.mean(raw[grp], axis=0))

    c_arr = np.asarray(merged_pts, dtype=np.float64)
    d_final = np.linalg.norm(c_arr[:, None, :] - pos[None, :, :], axis=2)
    r_clear = np.min(d_final - r_at[None, :], axis=1)

    # Sort descending by clearance radius, tie-breaking by distance to absorber
    r_abs = pos_all[abs_idx]
    d_abs = np.linalg.norm(c_arr - r_abs[None, :], axis=1)
    sort_idx = np.lexsort((np.round(d_abs, 4), -np.round(r_clear, 5)))
    return c_arr[sort_idx], r_clear[sort_idx]


def add_empty_spheres(
    atoms_or_cluster,
    *,
    r_min: float = 0.55,
    es_overlap: float = 0.0,
    at_overlap: float = 0.0,
    max_empty_spheres: int = 24,
    min_es_sep_scale: float = 0.85,
    include_surface_vacuum: bool = False,
    z_vac_max: float = 2.2,
    candidates: tuple[np.ndarray, np.ndarray] | None = None,
):
    """Automatically place ``Z=0`` (``"X"``) empty spheres into Voronoi interstitial voids.

    Parameters
    ----------
    r_min : float
        Minimum touching clearance radius (Angstrom) required to keep a void candidate.
    es_overlap, at_overlap : float
        Per-site overlap factors written to ``overlap_override`` for empty spheres (``"X"``)
        and real atoms (``Z > 0``) respectively.
    max_empty_spheres : int
        Hard budget on inserted empty spheres to keep downstream MS cost bounded.
    candidates : tuple[np.ndarray, np.ndarray] | None
        Optional precomputed ``find_void_candidates(...)`` output for fast BO loops.
    """
    from .atomic import atomic_z_from_symbol

    is_cl = isinstance(atoms_or_cluster, Cluster)
    if is_cl:
        cl_in = atoms_or_cluster
        real_mask = cl_in.atomic_numbers > 0
        real_indices = np.where(real_mask)[0]
        abs_old = int(cl_in.absorber_index)
        if not real_mask[abs_old]:
            raise ValueError("Absorber atom cannot be an empty sphere.")
        abs_new = int(np.where(real_indices == abs_old)[0][0])
        base_syms = [cl_in.symbols[i] for i in real_indices]
        base_pos = cl_in.positions_angstrom[real_indices].copy()
        base_ion = None if cl_in.ionicity is None else cl_in.ionicity[real_indices].copy()
        base_crelax = (
            None if cl_in.charge_relaxation is None else cl_in.charge_relaxation[real_indices].copy()
        )
        base_holes = (
            None if cl_in.core_hole_labels is None else [cl_in.core_hole_labels[i] for i in real_indices]
        )
        base_rmt = None if cl_in.r_mt_angstrom is None else cl_in.r_mt_angstrom[real_indices].copy()
        base_chf = None if cl_in.core_hole_fraction is None else cl_in.core_hole_fraction[real_indices].copy()
    else:
        ase, _ = _require_ase()
        atoms_in = atoms_or_cluster.copy()
        syms0 = atoms_in.get_chemical_symbols()
        keep = [i for i, s in enumerate(syms0) if atomic_z_from_symbol(s) > 0]
        abs_old = int(atoms_in.info.get("taris_absorber_index", 0))
        if abs_old not in keep:
            raise ValueError("Absorber atom cannot be an empty sphere.")
        abs_remapped = keep.index(abs_old)
        atoms_real = atoms_in[keep]
        atoms_real.info["taris_absorber_index"] = abs_remapped
        cl_in = Cluster.from_ase(atoms_real)
        base_syms = cl_in.symbols
        base_pos = cl_in.positions_angstrom
        abs_new = cl_in.absorber_index
        base_ion = cl_in.ionicity
        base_crelax = cl_in.charge_relaxation
        base_holes = cl_in.core_hole_labels
        base_rmt = cl_in.r_mt_angstrom
        base_chf = cl_in.core_hole_fraction

    if candidates is None:
        base_cl_for_cand = Cluster(symbols=base_syms, positions_angstrom=base_pos, absorber_index=abs_new)
        c_pts, c_rad = find_void_candidates(
            base_cl_for_cand,
            at_overlap=at_overlap,
            include_surface_vacuum=include_surface_vacuum,
            z_vac_max=z_vac_max,
        )
    else:
        c_pts, c_rad = candidates
        # Recompute exact clearance and re-sort descending if at_overlap differs from 0.0
        if abs(at_overlap) > 1e-12 and c_pts.size > 0:
            r_at = _real_atom_nn_radii_angstrom(base_syms, base_pos, at_overlap=at_overlap)
            d_mat = np.linalg.norm(c_pts[:, None, :] - base_pos[None, :, :], axis=2)
            c_rad = np.min(d_mat - r_at[None, :], axis=1)
            order_c = np.argsort(c_rad)[::-1]
            c_pts = c_pts[order_c]
            c_rad = c_rad[order_c]

    selected_pts: list[np.ndarray] = []
    selected_rad: list[float] = []
    for pt, rad in zip(c_pts, c_rad):
        if len(selected_pts) >= int(max_empty_spheres):
            break
        if rad < float(r_min):
            continue
        ok = True
        for sp, sr in zip(selected_pts, selected_rad):
            if float(np.linalg.norm(pt - sp)) < float(min_es_sep_scale) * (rad + sr):
                ok = False
                break
        if ok:
            selected_pts.append(pt)
            selected_rad.append(float(rad))

    n_real = len(base_syms)
    m_es = len(selected_pts)
    if m_es > 0:
        all_syms = list(base_syms) + ["X"] * m_es
        all_pos = np.vstack([base_pos, np.asarray(selected_pts, dtype=np.float64)])
    else:
        all_syms = list(base_syms)
        all_pos = base_pos.copy()

    n_tot = n_real + m_es
    ov_arr = np.empty(n_tot, dtype=np.float64)
    ov_arr[:n_real] = float(at_overlap)
    if m_es > 0:
        ov_arr[n_real:] = float(es_overlap)

    aug_cl = Cluster(
        symbols=all_syms,
        positions_angstrom=all_pos,
        absorber_index=abs_new,
        ionicity=np.concatenate([base_ion, np.zeros(m_es)])
        if (base_ion is not None and m_es > 0)
        else base_ion,
        charge_relaxation=np.concatenate([base_crelax, np.ones(m_es, dtype=np.int32)])
        if (base_crelax is not None and m_es > 0)
        else base_crelax,
        core_hole_labels=(list(base_holes) + [None] * m_es)
        if (base_holes is not None and m_es > 0)
        else base_holes,
        r_mt_angstrom=np.concatenate([base_rmt, np.zeros(m_es)])
        if (base_rmt is not None and m_es > 0)
        else base_rmt,
        core_hole_fraction=np.concatenate([base_chf, np.ones(m_es)])
        if (base_chf is not None and m_es > 0)
        else base_chf,
        overlap_override=ov_arr,
        z_surf_angstrom=cl_in.z_surf_angstrom,
        temperature_K=cl_in.temperature_K,
        debye_temp_K=cl_in.debye_temp_K,
        metadata=dict(cl_in.metadata),
    )
    if is_cl:
        return aug_cl
    atoms_out = cluster_to_ase(aug_cl)
    is_es_arr = np.zeros(n_tot, dtype=np.int32)
    is_es_arr[n_real:] = 1
    atoms_out.arrays["taris_is_empty_sphere"] = is_es_arr
    return atoms_out
