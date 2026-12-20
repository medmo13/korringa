"""Read-only loader for optional local reference cache (MsSpec, EDAC, MSCD, PHAGEN).

Paths default to `korringa/benchmarks/data/ref_cache` and can be overridden via
environment variables `KORRINGA_REF_CACHE_DIR`, `KORRINGA_REF_DATA_DIR`, and
`KORRINGA_TIER1_PHASE_DIR`. Zero imports from external solver repositories.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np


KORRINGA_BENCH_DIR = Path(__file__).resolve().parent
KORRINGA_DIR = KORRINGA_BENCH_DIR.parent
REF_CACHE_DIR = Path(
    os.environ.get("KORRINGA_REF_CACHE_DIR", str(KORRINGA_BENCH_DIR / "data" / "ref_cache"))
)
REF_DATA_DIR = Path(
    os.environ.get("KORRINGA_REF_DATA_DIR", str(REF_CACHE_DIR / "data"))
)
REF_PHASE_DIR = Path(
    os.environ.get("KORRINGA_TIER1_PHASE_DIR", str(REF_CACHE_DIR / "tier1_phases"))
)

REF_POSTOPT_JSON = REF_DATA_DIR / "ref_baseline.json"
REF_LEGACY_JSON = REF_DATA_DIR / "legacy_results.json"


def edac_snell_jacobian(
    theta_ext_deg: np.ndarray,
    energies_eV: np.ndarray,
    v0_eV: float,
) -> np.ndarray:
    """Multiply EDAC fixed-cluster intensity by cos(theta_int) / cos(theta_ext)."""
    th = np.radians(np.asarray(theta_ext_deg, dtype=np.float64))
    ek = np.asarray(energies_eV, dtype=np.float64)
    cos_ext = np.cos(th)
    s_int = np.sqrt(np.maximum(ek, 1e-6) / np.maximum(ek + float(v0_eV), 1e-6)) * np.sin(th)
    valid = (cos_ext > 1e-12) & (np.abs(s_int) < 1.0 - 1e-12)
    cos_int = np.where(valid, np.sqrt(np.maximum(1.0 - s_int * s_int, 0.0)), 0.0)
    return np.where(valid, cos_int / np.maximum(cos_ext, 1e-12), 0.0)


def load_ref_baseline() -> Dict[str, Any]:
    if REF_POSTOPT_JSON.exists():
        return json.loads(REF_POSTOPT_JSON.read_text())
    return {"cases": {}}


def load_legacy_results() -> Dict[str, Any]:
    if REF_LEGACY_JSON.exists():
        return json.loads(REF_LEGACY_JSON.read_text())
    return {"cases": {}}


def load_ref_array(rec: Optional[Dict[str, Any]]) -> Optional[Dict[str, np.ndarray]]:
    if not rec or rec.get("status") != "ok" or not rec.get("array_file"):
        return None
    p = Path(rec["array_file"])
    if not p.is_absolute():
        p = REF_CACHE_DIR / p
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


def load_tier1_phase_archive(mat_key: str, size_tag: str, scan: str) -> Dict[str, Any]:
    """Load cached PHAGEN Tier-1 phase shifts (.npz) + path to tmatrix.tl/tmatrix.rad."""
    suffix = "arpefs" if scan == "energy" else "ke150"
    sub = REF_PHASE_DIR / f"{mat_key}_{size_tag}_{suffix}"
    npz_path = sub / "phases.npz"
    tl_path = sub / "tmatrix.tl"
    rad_path = sub / "tmatrix.rad"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Cached Tier-1 archive missing: {npz_path} "
            "(set KORRINGA_TIER1_PHASE_DIR to override)"
        )
    z = np.load(npz_path, allow_pickle=False)
    out: Dict[str, Any] = {k: z[k] for k in z.files}
    out["npz_path"] = str(npz_path)
    out["tl_path"] = str(tl_path) if tl_path.exists() else ""
    out["rad_path"] = str(rad_path) if rad_path.exists() else ""
    return out


def get_cached_reference(
    legacy_db: Dict[str, Any],
    ref_db: Dict[str, Any],
    mat_key: str,
    size_tag: str,
    scan: str,
) -> Dict[str, Tuple[Optional[Dict[str, Any]], Optional[Dict[str, np.ndarray]]]]:
    """Return dict of reference entries (edac_exact, edac_rec, msspec_mi, mscd)."""
    del ref_db  # Reserved for optional local baseline archives
    lc = legacy_db.get("cases", {})
    out: Dict[str, Tuple[Optional[Dict[str, Any]], Optional[Dict[str, np.ndarray]]]] = {}
    keys = {
        "edac_exact_t1": (lc, f"edac_exact__tier1__{size_tag}__{mat_key}__{scan}"),
        "edac_exact_t2": (lc, f"edac_exact__tier2__{size_tag}__{mat_key}__{scan}"),
        "edac_rec_t1": (lc, f"edac_rec__tier1__{size_tag}__{mat_key}__{scan}"),
        "edac_rec_t2": (lc, f"edac_rec__tier2__{size_tag}__{mat_key}__{scan}"),
        "msspec_mi_t2": (lc, f"msspec_mi__tier2__{size_tag}__{mat_key}__{scan}"),
        "mscd_t1": (lc, f"mscd__tier1__{size_tag}__{mat_key}__{scan}"),
        "mscd_t2": (lc, f"mscd__tier2__{size_tag}__{mat_key}__{scan}"),
    }
    for alias, (src, cid) in keys.items():
        rec = src.get(cid)
        out[alias] = (rec, load_ref_array(rec))
    return out
