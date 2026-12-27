"""ASE-native surface slab, adsorbate, defect, strain, and hemisphere builder for `korringa`.

Designed for seamless PED/XPD/PhD workflows and zero-friction round-trips with
:class:`korringa.crystal.Cluster` and ``taris.Cluster`` metadata conventions.

Runtime dependencies: strictly Python >=3.11 stdlib + NumPy at import time.
``ase`` is imported lazily inside the functions that construct or inspect ASE objects.
"""

from __future__ import annotations

import itertools
import json
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .batch import BatchJob
from .crystal import Cluster, Emitter, Species, element_info


def _require_ase() -> Tuple[Any, Any]:
    try:
        import ase  # type: ignore[import-not-found]
        import ase.build  # type: ignore[import-not-found]

        return ase, ase.build
    except ImportError as exc:
        raise ImportError("This korringa.surface function requires ASE (`pip install ase`).") from exc


def _parse_facet(facet: Union[str, Sequence[int]]) -> Tuple[int, int, int]:
    """Parse facet labels like ``'111'``, ``'(1,1,1)'``, or ``(1, 1, 1)`` into ``(h, k, l)``."""
    if isinstance(facet, str):
        s = facet.strip().strip("()[] ")
        if "," in s:
            parts = [p.strip() for p in s.split(",") if p.strip()]
        elif " " in s:
            parts = s.split()
        elif len(s) == 3 and s.isdigit():
            parts = list(s)
        else:
            raise ValueError(f"Cannot parse facet string {facet!r}; expected e.g. '111' or (1, 1, 1).")
        if len(parts) != 3:
            raise ValueError(f"Facet must have 3 Miller indices, got {facet!r}.")
        return int(parts[0]), int(parts[1]), int(parts[2])
    vals = tuple(int(x) for x in facet)
    if len(vals) != 3:
        raise ValueError(f"Facet must have 3 Miller indices, got {facet!r}.")
    return vals


def _tag_layers_by_z(
    positions: np.ndarray,
    is_adsorbate: Optional[Union[Sequence[int], np.ndarray]] = None,
    tol: float = 0.25,
) -> np.ndarray:
    """Assign 1-based layer indices from topmost substrate z downward (adsorbates get 0)."""
    n = int(positions.shape[0])
    layers = np.zeros(n, dtype=np.int32)
    if n == 0:
        return layers
    if is_adsorbate is None:
        sub_mask = np.ones(n, dtype=bool)
    else:
        sub_mask = np.asarray(is_adsorbate, dtype=np.int32) == 0
    sub_idx = np.where(sub_mask)[0]
    if sub_idx.size == 0:
        return layers
    z_sub = positions[sub_idx, 2]
    order = np.argsort(-z_sub)
    layer_id = 1
    ref_z = float(z_sub[order[0]])
    for pos_i in order:
        z_cur = float(z_sub[pos_i])
        if abs(z_cur - ref_z) > tol:
            layer_id += 1
            ref_z = z_cur
        layers[sub_idx[pos_i]] = layer_id
    return layers


def _get_is_adsorbate_array(cluster: Cluster) -> np.ndarray:
    raw = cluster.metadata.get("is_adsorbate")
    if raw is not None:
        arr = np.asarray(raw, dtype=np.int32).ravel()
        if arr.size == cluster.n_atoms:
            return arr.copy()
    return np.zeros(cluster.n_atoms, dtype=np.int32)


def _get_layer_array(cluster: Cluster, is_ads: Optional[np.ndarray] = None, tol: float = 0.25) -> np.ndarray:
    raw = cluster.metadata.get("layer")
    if raw is not None:
        arr = np.asarray(raw, dtype=np.int32).ravel()
        if arr.size == cluster.n_atoms:
            return arr.copy()
    if is_ads is None:
        is_ads = _get_is_adsorbate_array(cluster)
    return _tag_layers_by_z(cluster.positions, is_ads, tol=tol)


def _pick_central_index(positions: np.ndarray, candidates: np.ndarray) -> int:
    if candidates.size == 0:
        raise ValueError("No candidate atoms available for site selection.")
    center_xy = np.mean(positions[:, :2], axis=0)
    d2_xy = np.sum((positions[candidates, :2] - center_xy[None, :]) ** 2, axis=1)
    order = np.lexsort((-positions[candidates, 2], np.round(d2_xy, 5)))
    return int(candidates[int(order[0])])


def _build_adsorbate_atoms(adsorbate: Any) -> Any:
    ase, ase_build = _require_ase()
    if hasattr(adsorbate, "get_positions") and hasattr(adsorbate, "get_chemical_symbols"):
        return adsorbate.copy()
    if isinstance(adsorbate, str):
        tok = adsorbate.strip()
        if len(tok) <= 2 and tok.isalpha() and tok[0].isupper() and (len(tok) == 1 or tok[1].islower()):
            return ase.Atoms(tok, positions=[(0.0, 0.0, 0.0)])
        try:
            mol = ase_build.molecule(tok)
            pos = np.asarray(mol.get_positions(), dtype=np.float64)
            anchor_idx = int(np.argmin(pos[:, 2]))
            mol.set_positions(pos - pos[anchor_idx])
            return mol
        except Exception:
            up = tok.upper()
            if up in ("CO", "NO", "CN"):
                return ase.Atoms([up[0], up[1]], positions=[(0.0, 0.0, 0.0), (0.0, 0.0, 1.15)])
            raise
    raise TypeError(f"Unsupported adsorbate type: {type(adsorbate)!r}")


def build_ase_slab(
    symbol: Any,
    facet: Union[str, Sequence[int]] = "111",
    size: Tuple[int, int, int] = (3, 3, 4),
    vacuum: float = 10.0,
    a: Optional[float] = None,
    **kwargs: Any,
) -> Cluster:
    """Build a surface slab via ASE and return a :class:`Cluster` with auto-populated ``z_surf_A`` metadata.

    Parameters
    ----------
    symbol : str or ase.Atoms
        Element symbol (e.g. ``"Cu"``, ``"Pt"``, ``"W"``) or a bulk ``ase.Atoms`` unit cell.
    facet : str or (int, int, int)
        Miller indices, e.g. ``"111"`` or ``(1, 1, 1)``.
    size : (int, int, int)
        ``(nx, ny, n_layers)`` in-plane repeat and number of atomic layers.
    vacuum : float
        Vacuum thickness [Angstrom] on each side of the slab.
    a : float, optional
        Lattice constant override [Angstrom].
    """
    _, ase_build = _require_ase()
    hkl = _parse_facet(facet)
    nx, ny, n_layers = int(size[0]), int(size[1]), int(size[2])
    if nx < 1 or ny < 1 or n_layers < 1:
        raise ValueError(f"size entries must be >= 1, got {size!r}")

    if isinstance(symbol, str):
        bulk_kw: Dict[str, Any] = {}
        if "crystalstructure" in kwargs and kwargs["crystalstructure"] is not None:
            bulk_kw["crystalstructure"] = kwargs.pop("crystalstructure")
        if a is not None:
            bulk_kw["a"] = float(a)
        if "c" in kwargs and kwargs["c"] is not None:
            bulk_kw["c"] = float(kwargs.pop("c"))
        bulk = ase_build.bulk(symbol, **bulk_kw)
        slab_label = str(symbol)
    elif hasattr(symbol, "get_positions") and hasattr(symbol, "get_cell"):
        bulk = symbol.copy()
        slab_label = str(bulk.get_chemical_formula())
    else:
        raise TypeError("symbol must be a chemical element string or an ASE Atoms bulk cell.")

    l_max = int(kwargs.pop("l_max", 10))
    V0_eV = float(kwargs.pop("V0_eV", 10.0))
    temperature_K = float(kwargs.pop("temperature_K", 300.0))
    debye_temp_K = kwargs.pop("debye_temp_K", None)
    core_level = str(kwargs.pop("core_level", "3p"))
    emitter_index = kwargs.pop("emitter_index", None)
    periodic = bool(kwargs.pop("periodic", True))

    if kwargs:
        raise TypeError(f"Unexpected keyword argument(s): {sorted(kwargs)}")

    slab = ase_build.surface(
        bulk,
        indices=hkl,
        layers=n_layers,
        vacuum=float(vacuum),
        periodic=periodic,
    )
    if (nx, ny) != (1, 1):
        slab = slab.repeat((nx, ny, 1))

    pos = np.ascontiguousarray(slab.get_positions(), dtype=np.float64)
    syms = list(slab.get_chemical_symbols())
    cell = np.asarray(slab.get_cell(), dtype=np.float64)
    pbc = tuple(bool(x) for x in slab.get_pbc())
    is_ads = np.zeros(len(syms), dtype=np.int32)
    layers = _tag_layers_by_z(pos, is_ads)

    if emitter_index is None:
        top_cand = np.where(layers == 1)[0]
        em_idx = _pick_central_index(pos, top_cand if top_cand.size else np.arange(len(syms)))
    else:
        em_idx = int(emitter_index)

    z_surf = float(np.max(pos[:, 2]))
    em_sym = syms[em_idx]
    debye_val = float(debye_temp_K) if debye_temp_K is not None else float(element_info(em_sym)[3])

    meta: Dict[str, Any] = {
        "source": "korringa.surface.build_ase_slab",
        "slab_symbol": slab_label,
        "facet": list(hkl),
        "size": [nx, ny, n_layers],
        "vacuum_A": float(vacuum),
        "z_surf_A": z_surf,
        "cell": cell.tolist(),
        "pbc": list(pbc),
        "is_adsorbate": is_ads.tolist(),
        "layer": layers.tolist(),
    }

    return Cluster(
        positions=pos,
        symbols=syms,
        emitter_index=em_idx,
        l_max=l_max,
        z_surf=z_surf,
        V0_eV=V0_eV,
        temperature_K=temperature_K,
        core_level=core_level,
        debye_temp_K=debye_val,
        metadata=meta,
    )


def add_adsorbate_cluster(
    slab: Any,
    adsorbate: Any,
    *,
    site: str = "fcc",
    height_A: float = 1.8,
    tilt_deg: float = 0.0,
    azimuth_deg: float = 0.0,
    emitter_index: Optional[Union[int, str]] = None,
) -> Cluster:
    """Attach an atom or molecule adsorbate onto a slab :class:`Cluster` or ``ase.Atoms``.

    Supports ``"O"``, ``"C"``, ``"CO"``, ``"N"``, ``"S"``, element symbols, ASE molecule
    names, or custom ``ase.Atoms``. Updates ``z_surf`` and ``metadata["z_surf_A"]`` to
    lie above the adsorbate. Pass ``emitter_index="adsorbate"`` to emit from the
    lowest-z (anchor) adsorbate atom.
    """
    if isinstance(slab, Cluster):
        cl = slab.copy()
        pos = cl.positions.copy()
        syms = list(cl.symbols)
        is_ads = _get_is_adsorbate_array(cl)
        layers = _get_layer_array(cl, is_ads)
        base_em_idx = cl.emitter_index
        base_meta = dict(cl.metadata)
        l_max = cl.l_max
        V0_eV = cl.V0_eV
        temperature_K = cl.temperature_K
        debye_temp_K = cl.debye_temp_K
        core_level = cl.emitter.core_level
        atom_l_max = None if cl.atom_l_max is None else cl.atom_l_max.copy()
        atom_u2 = None if cl.atom_u2_3d_A2 is None else cl.atom_u2_3d_A2.copy()
        atom_rmt = None if cl.atom_r_mt_A is None else cl.atom_r_mt_A.copy()
    elif hasattr(slab, "get_positions") and hasattr(slab, "get_chemical_symbols"):
        pos = np.ascontiguousarray(slab.get_positions(), dtype=np.float64)
        syms = list(slab.get_chemical_symbols())
        is_ads_raw = getattr(slab, "arrays", {}).get("taris_is_adsorbate")
        is_ads = (
            np.zeros(len(syms), dtype=np.int32)
            if is_ads_raw is None
            else np.asarray(is_ads_raw, dtype=np.int32).copy()
        )
        lay_raw = getattr(slab, "arrays", {}).get("taris_layer")
        layers = (
            _tag_layers_by_z(pos, is_ads) if lay_raw is None else np.asarray(lay_raw, dtype=np.int32).copy()
        )
        info = dict(getattr(slab, "info", {}) or {})
        base_em_idx = int(info.get("taris_absorber_index", info.get("emitter_index", 0)))
        if not (0 <= base_em_idx < len(syms)):
            base_em_idx = 0
        base_meta = {
            "cell": np.asarray(slab.get_cell(), dtype=np.float64).tolist(),
            "pbc": [bool(x) for x in slab.get_pbc()],
        }
        l_max = int(info.get("l_max", 10))
        V0_eV = float(info.get("V0_eV", 10.0))
        temperature_K = float(info.get("taris_temperature_K", info.get("temperature_K", 300.0)))
        debye_raw = info.get("taris_debye_temp_K", info.get("debye_temp_K"))
        debye_temp_K = None if debye_raw is None else float(debye_raw)
        core_level = str(info.get("taris_core_hole", info.get("core_level", "3p")))
        atom_l_max = None
        atom_u2 = None
        atom_rmt = None
    else:
        raise TypeError("slab must be a korringa.Cluster or an ASE Atoms object.")

    top_idx = np.where(layers == 1)[0]
    if top_idx.size == 0:
        sub_idx_all = np.where(is_ads == 0)[0]
        top_idx = sub_idx_all if sub_idx_all.size else np.arange(len(syms))

    anchor_idx = _pick_central_index(pos, top_idx)
    r_anchor = pos[anchor_idx]
    others = [int(i) for i in top_idx if int(i) != anchor_idx]
    others.sort(key=lambda k: float(np.linalg.norm(pos[k] - r_anchor)))

    s_key = str(site).strip().lower()
    if s_key == "ontop" or len(others) == 0:
        site_xy = r_anchor[:2].copy()
        z_ref = float(r_anchor[2])
    elif s_key == "bridge" or len(others) < 2:
        p1 = pos[others[0]]
        site_xy = 0.5 * (r_anchor[:2] + p1[:2])
        z_ref = 0.5 * float(r_anchor[2] + p1[2])
    elif s_key in ("hollow", "fcc", "hcp"):
        sub_idx = np.where(layers == 2)[0]
        pool = others[: min(6, len(others))]
        best_perim = np.inf
        candidates: List[Tuple[np.ndarray, float]] = []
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
                candidates.append((np.array([cxy[0], cxy[1], cz], dtype=np.float64), min_sub_d))
        if s_key == "hcp":
            chosen = min(candidates, key=lambda item: item[1])[0]
        elif s_key == "fcc":
            chosen = max(candidates, key=lambda item: item[1])[0]
        else:
            chosen = candidates[0][0]
        site_xy = chosen[:2].copy()
        z_ref = float(chosen[2])
    else:
        raise ValueError(
            f"Unknown adsorption site {site!r}; expected 'ontop', 'bridge', 'hollow', 'fcc', or 'hcp'."
        )

    ads_atoms = _build_adsorbate_atoms(adsorbate)
    ads_pos = np.asarray(ads_atoms.get_positions(), dtype=np.float64).copy()
    ads_syms = list(ads_atoms.get_chemical_symbols())
    anchor_local = int(np.argmin(ads_pos[:, 2]))
    ads_pos -= ads_pos[anchor_local]

    if abs(float(tilt_deg)) > 1e-12 or abs(float(azimuth_deg)) > 1e-12:
        th = math.radians(float(tilt_deg))
        ph = math.radians(float(azimuth_deg))
        ry = np.array(
            [
                [math.cos(th), 0.0, math.sin(th)],
                [0.0, 1.0, 0.0],
                [-math.sin(th), 0.0, math.cos(th)],
            ],
            dtype=np.float64,
        )
        rz = np.array(
            [
                [math.cos(ph), -math.sin(ph), 0.0],
                [math.sin(ph), math.cos(ph), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        ads_pos = (rz @ (ry @ ads_pos.T)).T

    target_origin = np.array([site_xy[0], site_xy[1], z_ref + float(height_A)], dtype=np.float64)
    ads_pos = ads_pos + target_origin[None, :]

    start_idx = pos.shape[0]
    m = len(ads_syms)
    new_pos = np.ascontiguousarray(np.vstack([pos, ads_pos]), dtype=np.float64)
    new_syms = syms + ads_syms
    new_is_ads = np.concatenate([is_ads, np.ones(m, dtype=np.int32)])
    new_layers = np.concatenate([layers, np.zeros(m, dtype=np.int32)])

    if atom_l_max is not None:
        atom_l_max = np.concatenate([atom_l_max, np.full(m, l_max, dtype=np.int32)])
    if atom_u2 is not None:
        atom_u2 = np.concatenate([atom_u2, np.full(m, -1.0, dtype=np.float64)])
    if atom_rmt is not None:
        atom_rmt = np.concatenate([atom_rmt, np.full(m, -1.0, dtype=np.float64)])

    if emitter_index is None:
        new_em_idx = base_em_idx
    elif isinstance(emitter_index, str) and emitter_index.strip().lower() == "adsorbate":
        new_em_idx = start_idx + anchor_local
    else:
        new_em_idx = int(emitter_index)
        if not (0 <= new_em_idx < len(new_syms)):
            raise IndexError(f"emitter_index={new_em_idx} out of range for N_at={len(new_syms)}")

    z_surf_new = float(np.max(new_pos[:, 2]))
    base_meta["z_surf_A"] = z_surf_new
    base_meta["is_adsorbate"] = new_is_ads.tolist()
    base_meta["layer"] = new_layers.tolist()
    base_meta["adsorbate"] = {
        "site": s_key,
        "height_A": float(height_A),
        "tilt_deg": float(tilt_deg),
        "azimuth_deg": float(azimuth_deg),
        "indices": list(range(start_idx, start_idx + m)),
        "anchor_index": int(start_idx + anchor_local),
        "symbols": ads_syms,
    }

    return Cluster(
        positions=new_pos,
        symbols=new_syms,
        emitter_index=new_em_idx,
        l_max=l_max,
        z_surf=z_surf_new,
        V0_eV=V0_eV,
        temperature_K=temperature_K,
        core_level=core_level,
        atom_l_max=atom_l_max,
        atom_u2_3d_A2=atom_u2,
        atom_r_mt_A=atom_rmt,
        debye_temp_K=debye_temp_K,
        metadata=base_meta,
    )


def apply_vacancy(cluster: Cluster, indices: Union[int, Iterable[int]]) -> Cluster:
    """Return a copy of ``cluster`` with the specified atom index/indices deleted.

    Raises :class:`ValueError` if attempting to delete ``cluster.emitter_index``.
    Remaps ``emitter_index``, ``emitter.emitter_indices``, and per-atom metadata arrays.
    """
    n = cluster.n_atoms
    if isinstance(indices, (int, np.integer)):
        raw_list = [int(indices)]
    else:
        raw_list = [int(i) for i in indices]

    drop_set: set[int] = set()
    for idx in raw_list:
        if idx < 0:
            idx += n
        if not (0 <= idx < n):
            raise IndexError(f"Vacancy index {idx} out of range for N_at={n}")
        if idx == cluster.emitter_index:
            raise ValueError(f"Refusing to delete emitter atom at index {cluster.emitter_index}.")
        drop_set.add(idx)

    if not drop_set:
        return cluster.copy()

    keep_idx = [i for i in range(n) if i not in drop_set]
    if not keep_idx:
        raise ValueError("Cannot delete all atoms from a Cluster.")

    old_to_new = {old: new for new, old in enumerate(keep_idx)}
    new_em_idx = old_to_new[cluster.emitter_index]
    keep_arr = np.asarray(keep_idx, dtype=np.int64)

    new_pos = np.ascontiguousarray(cluster.positions[keep_arr], dtype=np.float64)
    new_syms = [cluster.symbols[i] for i in keep_idx]

    # Preserve existing species definitions for surviving species
    old_sp_by_sym = {sp.symbol: Species(**sp.to_c_dict()) for sp in cluster.species}
    new_sp_list: List[Species] = []
    sym_to_sid: Dict[str, int] = {}
    new_sids: List[int] = []
    for s in new_syms:
        if s not in sym_to_sid:
            sym_to_sid[s] = len(new_sp_list)
            new_sp_list.append(old_sp_by_sym.get(s, Species(s)))
        new_sids.append(sym_to_sid[s])

    new_em_indices: Optional[List[int]] = None
    new_em_weights: Optional[List[float]] = None
    if cluster.emitter.emitter_indices is not None:
        kept_pairs: List[Tuple[int, float]] = []
        raw_w = cluster.emitter.emitter_weights or [1.0] * len(cluster.emitter.emitter_indices)
        for old_i, w in zip(cluster.emitter.emitter_indices, raw_w):
            if old_i in old_to_new:
                kept_pairs.append((old_to_new[old_i], float(w)))
        if kept_pairs:
            new_em_indices = [p[0] for p in kept_pairs]
            w_sum = sum(p[1] for p in kept_pairs)
            new_em_weights = [p[1] / w_sum for p in kept_pairs] if w_sum > 0 else None

    new_emitter = Emitter(
        atom_index=new_em_idx,
        n_core=cluster.emitter.n_core,
        l_core=cluster.emitter.l_core,
        j_core=cluster.emitter.j_core,
        screening=cluster.emitter.screening,
        emitter_indices=new_em_indices,
        emitter_weights=new_em_weights,
    )

    new_meta = dict(cluster.metadata)
    for key in ("is_adsorbate", "layer"):
        raw = new_meta.get(key)
        if raw is not None and len(raw) == n:
            new_meta[key] = [raw[i] for i in keep_idx]
    prev_vac = list(new_meta.get("vacancies_removed", []))
    prev_vac.extend(sorted(drop_set))
    new_meta["vacancies_removed"] = prev_vac

    return Cluster(
        positions=new_pos,
        symbols=new_syms,
        emitter_index=new_em_idx,
        l_max=cluster.l_max,
        z_surf=cluster.z_surf,
        V0_eV=cluster.V0_eV,
        temperature_K=cluster.temperature_K,
        species=new_sp_list,
        species_ids=new_sids,
        emitter=new_emitter,
        atom_l_max=None if cluster.atom_l_max is None else cluster.atom_l_max[keep_arr].copy(),
        atom_u2_3d_A2=None if cluster.atom_u2_3d_A2 is None else cluster.atom_u2_3d_A2[keep_arr].copy(),
        atom_r_mt_A=None if cluster.atom_r_mt_A is None else cluster.atom_r_mt_A[keep_arr].copy(),
        debye_temp_K=cluster.debye_temp_K,
        metadata=new_meta,
    )


def apply_substitution(
    cluster: Cluster,
    index_to_species: Mapping[int, Union[str, int]],
) -> Cluster:
    """Return a copy of ``cluster`` with selected atom indices substituted by new species."""
    n = cluster.n_atoms
    new_syms = list(cluster.symbols)
    applied: Dict[str, str] = {}
    for raw_idx, sp_val in index_to_species.items():
        idx = int(raw_idx)
        if idx < 0:
            idx += n
        if not (0 <= idx < n):
            raise IndexError(f"Substitution index {raw_idx} out of range for N_at={n}")
        _, sym_clean, *_ = element_info(sp_val)
        new_syms[idx] = sym_clean
        applied[str(idx)] = sym_clean

    old_sp_by_sym = {sp.symbol: Species(**sp.to_c_dict()) for sp in cluster.species}
    new_sp_list: List[Species] = []
    sym_to_sid: Dict[str, int] = {}
    new_sids: List[int] = []
    for s in new_syms:
        if s not in sym_to_sid:
            sym_to_sid[s] = len(new_sp_list)
            new_sp_list.append(old_sp_by_sym.get(s, Species(s)))
        new_sids.append(sym_to_sid[s])

    new_meta = dict(cluster.metadata)
    subs = dict(new_meta.get("substitutions", {}))
    subs.update(applied)
    new_meta["substitutions"] = subs

    return Cluster(
        positions=cluster.positions.copy(),
        symbols=new_syms,
        emitter_index=cluster.emitter_index,
        l_max=cluster.l_max,
        z_surf=cluster.z_surf,
        V0_eV=cluster.V0_eV,
        temperature_K=cluster.temperature_K,
        species=new_sp_list,
        species_ids=new_sids,
        emitter=Emitter(
            atom_index=cluster.emitter.atom_index,
            n_core=cluster.emitter.n_core,
            l_core=cluster.emitter.l_core,
            j_core=cluster.emitter.j_core,
            screening=cluster.emitter.screening,
            emitter_indices=(
                None if cluster.emitter.emitter_indices is None else list(cluster.emitter.emitter_indices)
            ),
            emitter_weights=(
                None if cluster.emitter.emitter_weights is None else list(cluster.emitter.emitter_weights)
            ),
        ),
        atom_l_max=None if cluster.atom_l_max is None else cluster.atom_l_max.copy(),
        atom_u2_3d_A2=None if cluster.atom_u2_3d_A2 is None else cluster.atom_u2_3d_A2.copy(),
        atom_r_mt_A=None if cluster.atom_r_mt_A is None else cluster.atom_r_mt_A.copy(),
        debye_temp_K=cluster.debye_temp_K,
        metadata=new_meta,
    )


def apply_strain_and_buckling(
    cluster: Cluster,
    *,
    biaxial_strain: float = 0.0,
    top_layer_shift_A: float = 0.0,
    buckling_A: float = 0.0,
) -> Cluster:
    """Apply in-plane biaxial strain, top-layer vertical shift, and alternating top-layer buckling."""
    eps = float(biaxial_strain)
    if 1.0 + eps <= 0.0:
        raise ValueError(f"biaxial_strain must satisfy 1 + strain > 0, got {biaxial_strain!r}")

    cl = cluster.copy()
    pos = cl.positions.copy()
    old_max_z = float(np.max(pos[:, 2]))

    # 1. Biaxial in-plane strain about cluster XY centroid
    if abs(eps) > 1e-15:
        center_xy = np.mean(pos[:, :2], axis=0)
        pos[:, :2] = center_xy[None, :] + (1.0 + eps) * (pos[:, :2] - center_xy[None, :])
        if "cell" in cl.metadata:
            try:
                cell = np.asarray(cl.metadata["cell"], dtype=np.float64)
                if cell.shape == (3, 3):
                    cell[:2, :2] *= 1.0 + eps
                    cl.metadata["cell"] = cell.tolist()
            except Exception:
                pass

    is_ads = _get_is_adsorbate_array(cl)
    layers = _get_layer_array(cl, is_ads)
    top_idx = np.where(layers == 1)[0]
    if top_idx.size == 0:
        sub_idx = np.where(is_ads == 0)[0]
        top_idx = sub_idx if sub_idx.size else np.arange(cl.n_atoms)

    # 2. Top-layer vertical relaxation shift
    dz_top = float(top_layer_shift_A)
    if abs(dz_top) > 1e-15:
        pos[top_idx, 2] += dz_top

    # 3. Alternating top-layer buckling (+b/2, -b/2, ...)
    buck = float(buckling_A)
    if abs(buck) > 1e-15:
        order = sorted(
            [int(i) for i in top_idx],
            key=lambda i: (round(float(pos[i, 0]), 4), round(float(pos[i, 1]), 4)),
        )
        for rank, atom_i in enumerate(order):
            sign = 1.0 if (rank % 2 == 0) else -1.0
            pos[atom_i, 2] += 0.5 * sign * buck

    new_max_z = float(np.max(pos[:, 2]))
    new_z_surf = float(cl.z_surf + (new_max_z - old_max_z))
    cl.positions = np.ascontiguousarray(pos, dtype=np.float64)
    cl.z_surf = new_z_surf
    cl.metadata["z_surf_A"] = new_z_surf
    cl.metadata["strain_and_buckling"] = {
        "biaxial_strain": eps,
        "top_layer_shift_A": dz_top,
        "buckling_A": buck,
    }
    return cl


def carve_hemisphere_from_ase(
    atoms: Any,
    emitter_index: int,
    *,
    radius_A: float = 8.0,
    depth_A: Optional[float] = None,
    z_surf_A: Optional[float] = None,
    debye_temp_K: Optional[float] = None,
    temperature_K: float = 0.0,
) -> Cluster:
    """Carve a periodic-image-tiled hemispherical cluster from an ``ase.Atoms`` slab.

    Shifts the emitter atom to ``(0, 0, 0)`` at index ``0`` and auto-populates
    ``z_surf``, ``temperature_K``, ``debye_temp_K``, and ``metadata`` for seamless
    ``taris.Cluster`` round-trips.
    """
    _require_ase()
    R = float(radius_A)
    if R <= 0.0:
        raise ValueError(f"radius_A must be > 0, got {radius_A!r}")

    pos0 = np.asarray(atoms.get_positions(), dtype=np.float64)
    syms0 = list(atoms.get_chemical_symbols())
    n0 = len(syms0)
    if n0 == 0:
        raise ValueError("Cannot carve hemisphere from empty ASE Atoms.")

    em_idx = int(emitter_index)
    if em_idx < 0:
        em_idx += n0
    if not (0 <= em_idx < n0):
        raise IndexError(f"emitter_index={emitter_index} out of range for N_at={n0}")

    r_em = pos0[em_idx].copy()
    cell = np.asarray(atoms.get_cell(), dtype=np.float64).reshape(3, 3)
    pbc = np.asarray(atoms.get_pbc(), dtype=bool).ravel()

    active_axes = [ax for ax in range(3) if pbc[ax] and float(np.linalg.norm(cell[ax])) > 1e-6]
    rec_lens: Dict[int, float] = {}
    if active_axes:
        sub_cell = cell[active_axes]
        pinv_t = np.linalg.pinv(sub_cell.T)
        for col_i, ax in enumerate(active_axes):
            rec_lens[ax] = float(np.linalg.norm(pinv_t[col_i]))

    depth_eff = R if depth_A is None else float(depth_A)
    ranges = []
    for ax in range(3):
        if ax in rec_lens:
            k_rep = int(math.ceil((R + abs(depth_eff)) * rec_lens[ax])) + 1
            ranges.append(range(-k_rep, k_rep + 1))
        else:
            ranges.append(range(0, 1))

    arrays = dict(getattr(atoms, "arrays", {}) or {})
    info = dict(getattr(atoms, "info", {}) or {})
    ads0 = arrays.get("taris_is_adsorbate")
    lay0 = arrays.get("taris_layer")

    pts: List[np.ndarray] = []
    out_syms: List[str] = []
    out_meta: List[Tuple[float, int, int, int]] = []
    seen: set[Tuple[int, int, int]] = set()

    for n1, n2, n3 in itertools.product(*ranges):
        shift = n1 * cell[0] + n2 * cell[1] + n3 * cell[2]
        for i in range(n0):
            rel = (pos0[i] + shift) - r_em
            dist = float(np.linalg.norm(rel))
            if dist > R + 1e-7:
                continue
            if depth_A is not None and rel[2] < -(float(depth_A) + 1e-7):
                continue
            key = (int(round(rel[0] * 1e4)), int(round(rel[1] * 1e4)), int(round(rel[2] * 1e4)))
            if key in seen:
                continue
            seen.add(key)
            is_self = 1 if (n1 == 0 and n2 == 0 and n3 == 0 and i == em_idx) else 0
            pts.append(rel)
            out_syms.append(syms0[i])
            out_meta.append(
                (
                    dist,
                    is_self,
                    0 if ads0 is None else int(ads0[i]),
                    0 if lay0 is None else int(lay0[i]),
                )
            )

    if not pts:
        raise RuntimeError("No atoms matched the hemisphere carving specification.")

    order = sorted(
        range(len(pts)),
        key=lambda k: (0 if out_meta[k][1] == 1 else 1, out_meta[k][0]),
    )
    sorted_pos = np.ascontiguousarray(np.array([pts[k] for k in order], dtype=np.float64))
    sorted_syms = [out_syms[k] for k in order]
    sorted_ads = np.array([out_meta[k][2] for k in order], dtype=np.int32)
    sorted_lay = np.array([out_meta[k][3] for k in order], dtype=np.int32)

    if z_surf_A is not None:
        z_surf = float(z_surf_A)
    elif "taris_z_surf_angstrom" in info:
        z_surf = float(info["taris_z_surf_angstrom"]) - float(r_em[2])
    elif "z_surf_A" in info:
        z_surf = float(info["z_surf_A"]) - float(r_em[2])
    else:
        sub_mask = (
            (np.asarray(ads0) == 0)
            if (ads0 is not None and np.any(np.asarray(ads0) == 0))
            else np.ones(n0, dtype=bool)
        )
        z_surf = float(np.max(pos0[sub_mask, 2]) - float(r_em[2]))

    temp_val = float(temperature_K)
    if temp_val == 0.0 and "taris_temperature_K" in info:
        temp_val = float(info["taris_temperature_K"])
    elif temp_val == 0.0 and "temperature_K" in info:
        temp_val = float(info["temperature_K"])

    if debye_temp_K is not None:
        debye_val = float(debye_temp_K)
    elif info.get("taris_debye_temp_K") is not None:
        debye_val = float(info["taris_debye_temp_K"])
    elif info.get("debye_temp_K") is not None:
        debye_val = float(info["debye_temp_K"])
    else:
        debye_val = float(element_info(sorted_syms[0])[3])

    merged_meta: Dict[str, Any] = {}
    raw_taris_meta = info.get("taris_metadata")
    if isinstance(raw_taris_meta, str):
        try:
            parsed = json.loads(raw_taris_meta)
            if isinstance(parsed, dict):
                merged_meta.update(parsed)
        except Exception:
            pass
    elif isinstance(raw_taris_meta, Mapping):
        merged_meta.update(raw_taris_meta)

    merged_meta.update(
        {
            "source": "korringa.surface.carve_hemisphere_from_ase",
            "cut_shape": "hemisphere",
            "cut_radius_A": R,
            "depth_A": None if depth_A is None else float(depth_A),
            "source_emitter_index": em_idx,
            "z_surf_A": z_surf,
            "is_adsorbate": sorted_ads.tolist(),
            "layer": sorted_lay.tolist(),
        }
    )

    core_level = str(info.get("taris_core_hole", info.get("core_level", "3p")))
    l_max = int(info.get("l_max", 10))
    V0_eV = float(info.get("V0_eV", 10.0))

    return Cluster(
        positions=sorted_pos,
        symbols=sorted_syms,
        emitter_index=0,
        l_max=l_max,
        z_surf=z_surf,
        V0_eV=V0_eV,
        temperature_K=temp_val,
        core_level=core_level,
        debye_temp_K=debye_val,
        metadata=merged_meta,
    )


def generate_height_sweep_jobs(
    base_cluster: Cluster,
    heights_A: Sequence[float],
    energies_eV: Sequence[float],
    theta_deg: Sequence[float],
    phi_deg: Sequence[float],
    *,
    emitter_index: Optional[int] = None,
    **kwargs: Any,
) -> List[BatchJob]:
    """Generate a list of :class:`BatchJob` instances sweeping adsorbate height above the slab."""
    ads_indices_kw = kwargs.pop("adsorbate_indices", None)
    prefix = str(kwargs.pop("job_id_prefix", "height"))
    config = kwargs.pop("config", None)
    external_phases = kwargs.pop("external_phases", None)
    extra_meta = dict(kwargs.pop("metadata", None) or {})
    if kwargs:
        raise TypeError(f"Unexpected keyword argument(s): {sorted(kwargs)}")

    if ads_indices_kw is not None:
        ads_mask = np.zeros(base_cluster.n_atoms, dtype=bool)
        for idx in ads_indices_kw:
            ii = int(idx)
            if ii < 0:
                ii += base_cluster.n_atoms
            if not (0 <= ii < base_cluster.n_atoms):
                raise IndexError(f"adsorbate index {idx} out of range for N_at={base_cluster.n_atoms}")
            ads_mask[ii] = True
    else:
        ads_arr = _get_is_adsorbate_array(base_cluster)
        ads_mask = ads_arr > 0

    if not np.any(ads_mask):
        raise ValueError(
            "No adsorbate atoms found on base_cluster (metadata['is_adsorbate']); "
            "use add_adsorbate_cluster(...) or pass adsorbate_indices=[...]."
        )
    if np.all(ads_mask):
        raise ValueError("Cannot compute substrate height reference when all atoms are marked as adsorbate.")

    z_sub_max = float(np.max(base_cluster.positions[~ads_mask, 2]))
    z_ads_min = float(np.min(base_cluster.positions[ads_mask, 2]))

    jobs: List[BatchJob] = []
    for h_raw in heights_A:
        h = float(h_raw)
        cl = base_cluster.copy()
        pos = cl.positions.copy()
        dz = (z_sub_max + h) - z_ads_min
        pos[ads_mask, 2] += dz
        cl.positions = np.ascontiguousarray(pos, dtype=np.float64)
        z_surf_new = float(np.max(pos[:, 2]))
        cl.z_surf = z_surf_new
        cl.metadata["z_surf_A"] = z_surf_new
        cl.metadata["adsorbate_height_A"] = h
        if "adsorbate" in cl.metadata and isinstance(cl.metadata["adsorbate"], dict):
            ads_meta = dict(cl.metadata["adsorbate"])
            ads_meta["height_A"] = h
            cl.metadata["adsorbate"] = ads_meta
        if emitter_index is not None:
            cl = cl.with_emitter(int(emitter_index))

        h_tag = f"{h:.4f}".replace("-", "m").replace(".", "p")
        job_meta = dict(extra_meta)
        job_meta["height_A"] = h
        jobs.append(
            BatchJob(
                job_id=f"{prefix}_h{h_tag}",
                cluster=cl,
                energies_eV=list(energies_eV),
                theta_deg=list(theta_deg),
                phi_deg=list(phi_deg),
                config=config,
                external_phases=external_phases,
                metadata=job_meta,
            )
        )
    return jobs


__all__ = [
    "add_adsorbate_cluster",
    "apply_strain_and_buckling",
    "apply_substitution",
    "apply_vacancy",
    "build_ase_slab",
    "carve_hemisphere_from_ase",
    "generate_height_sweep_jobs",
]
