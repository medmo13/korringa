"""Three-level RAM and compressed disk cache for Taris SCF, Muffin-Tin, and T-matrix workflows."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import pathlib
from typing import Any

import numpy as np

from .config import CacheConfig


def _canonical_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class TarisCache:
    """Hierarchical L1 (SCF RAM) + L2 (Muffin-Tin LRU RAM) + L3 (compressed `.npz` disk) cache."""

    def __init__(self, config: CacheConfig | None = None) -> None:
        self.config = config or CacheConfig()
        self._l1_scf: dict[tuple[Any, ...], Any] = {}
        self._l2_mt: OrderedDict[str, tuple[Any, int]] = OrderedDict()
        self._l2_bytes: int = 0

        self.hits_l1 = 0
        self.misses_l1 = 0
        self.hits_l2 = 0
        self.misses_l2 = 0
        self.hits_l3 = 0
        self.misses_l3 = 0

    def _l2_limit_bytes(self) -> int:
        return int(self.config.mt_cache_mb) * 1024 * 1024

    def _l3_limit_bytes(self) -> int:
        return int(self.config.disk_max_mb) * 1024 * 1024

    # ------------------------------------------------------------------ L1 SCF
    def get_atom(self, key: tuple[Any, ...]) -> Any | None:
        if not self.config.scf_cache:
            return None
        val = self._l1_scf.get(key)
        if val is not None:
            self.hits_l1 += 1
        else:
            self.misses_l1 += 1
        return val

    def put_atom(self, key: tuple[Any, ...], atom_result: Any) -> None:
        if not self.config.scf_cache:
            return
        self._l1_scf[key] = atom_result

    # ----------------------------------------------------------- L2 Muffin-Tin
    @staticmethod
    def make_mt_key(cluster: Any, pot_params: dict[str, Any]) -> str:
        """Deterministic SHA-256 key covering cluster geometry, holes, overlaps, and XC/MT settings."""
        payload = {
            "symbols": list(cluster.symbols),
            "pos": np.round(np.asarray(cluster.positions_angstrom, dtype=np.float64), 8).tolist(),
            "abs": int(cluster.absorber_index),
            "ion": None if cluster.ionicity is None else np.round(cluster.ionicity, 6).tolist(),
            "rel": None
            if cluster.charge_relaxation is None
            else np.asarray(cluster.charge_relaxation, dtype=int).tolist(),
            "holes": cluster.core_hole_labels,
            "frac": None
            if getattr(cluster, "core_hole_fraction", None) is None
            else np.round(cluster.core_hole_fraction, 6).tolist(),
            "rmt": None if cluster.r_mt_angstrom is None else np.round(cluster.r_mt_angstrom, 6).tolist(),
            "ov": None
            if getattr(cluster, "overlap_override", None) is None
            else np.round(cluster.overlap_override, 6).tolist(),
            "pot": pot_params,
        }
        return _canonical_hash(payload)

    @staticmethod
    def _estimate_mt_bytes(mt: Any) -> int:
        total = 4096
        for p in getattr(mt, "prototypes", ()):
            for arr_name in ("r_bohr", "rho_rad", "v_coul_ry"):
                arr = getattr(p, arr_name, None)
                if arr is not None:
                    total += int(arr.nbytes)
        return total

    def get_mt(self, key: str) -> Any | None:
        if self._l2_limit_bytes() <= 0:
            return None
        entry = self._l2_mt.get(key)
        if entry is not None:
            self._l2_mt.move_to_end(key)
            self.hits_l2 += 1
            return entry[0]
        self.misses_l2 += 1
        return None

    def put_mt(self, key: str, mt_result: Any) -> None:
        limit = self._l2_limit_bytes()
        if limit <= 0:
            return
        nbytes = self._estimate_mt_bytes(mt_result)
        if nbytes > limit:
            return
        if key in self._l2_mt:
            _, old_b = self._l2_mt.pop(key)
            self._l2_bytes -= old_b
        while self._l2_bytes + nbytes > limit and self._l2_mt:
            _, (_, ev_b) = self._l2_mt.popitem(last=False)
            self._l2_bytes -= ev_b
        self._l2_mt[key] = (mt_result, nbytes)
        self._l2_bytes += nbytes

    # --------------------------------------------------------- L3 Disk (.npz)
    @staticmethod
    def make_result_key(
        mt_key: str,
        energies_ev: np.ndarray,
        calc_params: dict[str, Any],
    ) -> str:
        payload = {
            "mt_key": mt_key,
            "energies_ev": np.round(np.asarray(energies_ev, dtype=np.float64), 8).tolist(),
            "calc": calc_params,
        }
        return _canonical_hash(payload)

    def _disk_path(self, key: str) -> pathlib.Path | None:
        if not self.config.disk_dir:
            return None
        return pathlib.Path(self.config.disk_dir) / f"taris_{key}.npz"

    def get_disk(self, key: str) -> dict[str, np.ndarray] | None:
        p = self._disk_path(key)
        if p is None or not p.is_file():
            if self.config.disk_dir:
                self.misses_l3 += 1
            return None
        try:
            with np.load(p, allow_pickle=False) as zf:
                out = {k: zf[k] for k in zf.files}
            p.touch()
            self.hits_l3 += 1
            return out
        except Exception:
            self.misses_l3 += 1
            return None

    def put_disk(self, key: str, arrays: dict[str, np.ndarray]) -> None:
        p = self._disk_path(key)
        if p is None or self._l3_limit_bytes() <= 0:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(p)
        self._enforce_disk_budget(p.parent)

    def _enforce_disk_budget(self, folder: pathlib.Path) -> None:
        limit = self._l3_limit_bytes()
        files = sorted(
            (fp for fp in folder.glob("taris_*.npz") if not fp.name.endswith(".tmp.npz")),
            key=lambda fp: fp.stat().st_mtime,
        )
        total = sum(fp.stat().st_size for fp in files)
        for fp in files:
            if total <= limit:
                break
            sz = fp.stat().st_size
            fp.unlink(missing_ok=True)
            total -= sz

    def clear(self) -> None:
        self._l1_scf.clear()
        self._l2_mt.clear()
        self._l2_bytes = 0
        if self.config.disk_dir:
            d = pathlib.Path(self.config.disk_dir)
            if d.is_dir():
                for fp in d.glob("taris_*.npz"):
                    if not fp.name.endswith(".tmp.npz"):
                        fp.unlink(missing_ok=True)

    def stats(self) -> dict[str, int | float]:
        l3_entries = 0
        l3_bytes = 0
        if self.config.disk_dir:
            d = pathlib.Path(self.config.disk_dir)
            if d.is_dir():
                files = [fp for fp in d.glob("taris_*.npz") if not fp.name.endswith(".tmp.npz")]
                l3_entries = len(files)
                l3_bytes = sum(fp.stat().st_size for fp in files)
        return {
            "hits_l1": self.hits_l1,
            "misses_l1": self.misses_l1,
            "hits_l2": self.hits_l2,
            "misses_l2": self.misses_l2,
            "hits_l3": self.hits_l3,
            "misses_l3": self.misses_l3,
            "l1_entries": len(self._l1_scf),
            "l2_entries": len(self._l2_mt),
            "l2_mb": round(self._l2_bytes / (1024.0 * 1024.0), 4),
            "l3_entries": l3_entries,
            "l3_mb": round(l3_bytes / (1024.0 * 1024.0), 4),
        }
