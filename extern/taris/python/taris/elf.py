"""Optical Energy-Loss Function (ELF) loaders, file parsers, and canonical solid presets.

Supports loading real optical ELF tables from:
- FEFF10 ``loss.dat`` (2-column: ``omega_ev  Im[-1/eps(omega)]``)
- FEFF10 ``opconsKK.dat`` (8-column with ``epsinv`` in column 8)
- ``exciting`` ``LOSS_*.OUT`` (2-column) or ``EPSILON_*.OUT`` (``omega, Re eps, Im eps``)
- Generic whitespace- or comma-separated tables (``fmt="elf"`` or ``fmt="eps12"``)

All energies are exposed in eV; densities in g/cm^3; Wigner-Seitz radii in Bohr.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import pathlib
from typing import Any

import numpy as np

from .imfp import TPP2M_MATERIALS
from .mpse import ElfFitMethod, PoleSet

_ALPHA_RS = (4.0 / (9.0 * math.pi)) ** (1.0 / 3.0)
_EV_PER_RY = 13.605693122994


def _wp_ev_from_tpp2m(rho_g_cm3: float, n_valence: float, molar_mass: float) -> float:
    return 28.816 * math.sqrt(n_valence * rho_g_cm3 / molar_mass)


def _wp_ev_to_rs_bohr(wp_ev: float) -> float:
    wp_ry = wp_ev / _EV_PER_RY
    return (12.0 / (wp_ry * wp_ry)) ** (1.0 / 3.0)


@dataclass(frozen=True)
class OpticalElfData:
    """Tabulated optical Energy-Loss Function ``Im[-1/eps(omega)]`` and material metadata."""

    name: str
    omega_ev: np.ndarray
    elf: np.ndarray
    omega_p_ref_ev: float
    rs_ref_bohr: float
    gap_ev: float = 0.0
    rho_g_cm3: float | None = None
    n_valence: float | None = None
    molar_mass: float | None = None
    source: str = ""

    def fit_poles(
        self,
        *,
        n_poles: int = 16,
        method: str | int | ElfFitMethod = "kas_equal_area",
        broaden_poles: bool = False,
        min_gamma_ev: float = 0.25,
        enforce_fsum: bool = True,
        gap_ev: float | None = None,
        omega_p_ref_ev: float | None = None,
    ) -> PoleSet:
        """Fit this optical ELF into a passive `PoleSet`."""
        return PoleSet.from_elf(
            self.omega_ev,
            self.elf,
            omega_p_ref_ev=0.0 if omega_p_ref_ev is None else float(omega_p_ref_ev),
            gap_ev=self.gap_ev if gap_ev is None else float(gap_ev),
            n_poles=n_poles,
            method=method,
            broaden_poles=broaden_poles,
            min_gamma_ev=min_gamma_ev,
            enforce_fsum=enforce_fsum,
        )


def _parse_numeric_table(path: pathlib.Path) -> np.ndarray:
    rows: list[list[float]] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line[0] in "#!*;%":
            continue
        if line.lower().startswith(("omega", "energy", "freq", "title")):
            continue
        cleaned = line.replace(",", " ").replace("D", "E").replace("d", "e")
        toks = cleaned.split()
        if len(toks) < 2:
            continue
        try:
            vals = [float(t) for t in toks]
        except ValueError:
            continue
        rows.append(vals)
    if len(rows) < 2:
        raise ValueError(f"Could not parse at least 2 numeric rows from ELF file: {path}")
    # Ensure consistent minimum column count
    min_cols = min(len(r) for r in rows)
    return np.asarray([r[:min_cols] for r in rows], dtype=np.float64)


def load_elf_file(
    path: str | pathlib.Path,
    *,
    fmt: str = "auto",
    omega_p_ref_ev: float = 0.0,
    gap_ev: float = 0.0,
    name: str | None = None,
    eps_unit: str = "ev",
) -> OpticalElfData:
    """Load an optical ELF or dielectric table from disk.

    Parameters
    ----------
    path : str | Path
        Path to ``loss.dat``, ``opconsKK.dat``, ``LOSS_*.OUT``, ``EPSILON_*.OUT``, or CSV/TXT table.
    fmt : {"auto", "elf", "loss", "opconskk", "eps12"}
        Column interpretation mode. ``"auto"`` inspects filename and column count.
    omega_p_ref_ev : float
        Reference valence plasmon energy in eV (``0.0`` lets the C++ fitter infer it).
    gap_ev : float
        Optical band gap in eV (``> 0`` zeroes ELF below ``gap_ev``).
    eps_unit : {"ev", "ha", "ry"}
        Energy column unit (default ``"ev"``).
    """
    p = pathlib.Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"ELF file not found: {p}")

    arr = _parse_numeric_table(p)
    unit_key = eps_unit.strip().lower()
    scale_ev = {"ev": 1.0, "ry": _EV_PER_RY, "ha": 2.0 * _EV_PER_RY, "hartree": 2.0 * _EV_PER_RY}.get(unit_key)
    if scale_ev is None:
        raise ValueError(f"Unknown eps_unit: {eps_unit!r}")

    fmt_key = fmt.strip().lower()
    fname_l = p.name.lower()
    if fmt_key == "auto":
        if "opconskk" in fname_l and arr.shape[1] >= 8:
            fmt_key = "opconskk"
        elif "epsilon" in fname_l and arr.shape[1] >= 3:
            fmt_key = "eps12"
        elif arr.shape[1] >= 8:
            fmt_key = "opconskk"
        else:
            fmt_key = "elf"

    omega = arr[:, 0] * scale_ev
    if fmt_key in ("elf", "loss"):
        elf = arr[:, 1]
    elif fmt_key == "opconskk":
        if arr.shape[1] < 8:
            raise ValueError(f"opconsKK format expects >= 8 columns, got {arr.shape[1]}")
        elf = arr[:, 7]
    elif fmt_key == "eps12":
        if arr.shape[1] < 3:
            raise ValueError(f"eps12 format expects >= 3 columns (omega, eps1, eps2), got {arr.shape[1]}")
        e1, e2 = arr[:, 1], arr[:, 2]
        denom = e1 * e1 + e2 * e2
        elf = np.where(denom > 1e-30, e2 / np.maximum(denom, 1e-30), 0.0)
    else:
        raise ValueError(f"Unknown ELF format: {fmt!r}")

    mask = np.isfinite(omega) & np.isfinite(elf) & (omega > 0.0)
    omega = omega[mask]
    elf = np.maximum(0.0, elf[mask])
    order = np.argsort(omega)
    omega = omega[order]
    elf = elf[order]

    # Drop duplicate frequencies to keep quadrature monotonic
    _, uniq_idx = np.unique(omega, return_index=True)
    omega = omega[uniq_idx]
    elf = elf[uniq_idx]

    if gap_ev > 0.0:
        elf = np.where(omega < float(gap_ev), 0.0, elf)

    if omega.size < 2 or float(np.max(elf)) <= 0.0:
        raise ValueError(f"Loaded ELF file has insufficient positive data: {p}")

    wp_ref = float(omega_p_ref_ev)
    rs_ref = _wp_ev_to_rs_bohr(wp_ref) if wp_ref > 0.0 else 0.0
    return OpticalElfData(
        name=name or p.stem,
        omega_ev=np.ascontiguousarray(omega, dtype=np.float64),
        elf=np.ascontiguousarray(elf, dtype=np.float64),
        omega_p_ref_ev=wp_ref,
        rs_ref_bohr=rs_ref,
        gap_ev=float(gap_ev),
        source=str(p),
    )


def load_poles_from_elf_file(
    path: str | pathlib.Path,
    *,
    fmt: str = "auto",
    omega_p_ref_ev: float = 0.0,
    gap_ev: float = 0.0,
    n_poles: int = 16,
    method: str | int | ElfFitMethod = "kas_equal_area",
    broaden_poles: bool = False,
    min_gamma_ev: float = 0.25,
    enforce_fsum: bool = True,
    eps_unit: str = "ev",
) -> PoleSet:
    """Load an optical ELF file and fit it directly into a passive `PoleSet`."""
    data = load_elf_file(
        path,
        fmt=fmt,
        omega_p_ref_ev=omega_p_ref_ev,
        gap_ev=gap_ev,
        eps_unit=eps_unit,
    )
    return data.fit_poles(
        n_poles=n_poles,
        method=method,
        broaden_poles=broaden_poles,
        min_gamma_ev=min_gamma_ev,
        enforce_fsum=enforce_fsum,
    )


# ---------------------------------------------------------------------------
# Curated multi-oscillator optical ELF presets for 6 canonical solids
# Parameters: list of (omega_k_eV, gamma_k_eV, g_k) in the exact optical
# dielectric form:
#   ELF(w) = sum_k g_k * omega_k^2 * gamma_k * w / ((w^2 - omega_k^2)^2 + (gamma_k * w)^2)
# with sum_k g_k = M_-1 = 1 - 1/eps0 (Palik / Shinotsuka / FEFF10 loss.dat),
# including measured high-energy semicore continuum tails.
# ---------------------------------------------------------------------------
OPTICAL_ELF_PRESETS: dict[str, dict[str, Any]] = {
    "Al": {
        "tpp2m": (2.70, 3.0, 26.98154, 0.0),
        "oscillators": [
            (15.0, 0.65, 0.945),  # sharp free-electron bulk plasmon
            (30.5, 10.0, 0.035),  # double-plasmon shoulder
            (82.0, 35.0, 0.020),  # Al L2,3 semicore continuum
        ],
        "source": "Multi-oscillator Drude-Lorentz optical ELF for Al (Palik / TPP-2M)",
    },
    "Cu": {
        "tpp2m": (8.96, 11.0, 63.546, 0.0),
        "oscillators": [
            (4.5, 2.5, 0.060),    # 3d -> EF interband edge
            (10.5, 3.8, 0.140),   # low-energy Cu loss peak (matches FEFF10 loss.dat)
            (19.8, 6.0, 0.270),   # main valence plasmon
            (28.5, 11.0, 0.300),  # 3d collective band
            (80.0, 38.0, 0.180),  # Cu 3p M2,3 semicore
            (190.0, 120.0, 0.045),# high-energy 3d/3p continuum tail (FEFF10 loss.dat)
        ],
        "source": "Multi-oscillator Drude-Lorentz optical ELF for Cu (Palik / FEFF10)",
    },
    "Au": {
        "tpp2m": (19.32, 11.0, 196.96657, 0.0),
        "oscillators": [
            (3.1, 1.8, 0.050),    # 5d interband onset
            (7.0, 3.0, 0.100),    # low-energy interband
            (16.0, 5.5, 0.170),   # screened plasmon
            (24.5, 8.0, 0.220),   # main 5d+6s loss peak
            (36.0, 14.0, 0.180),  # upper collective band
            (72.0, 32.0, 0.170),  # Au 5p O2,3 semicore
            (185.0, 120.0, 0.110),# high-energy 5d/5p continuum tail
        ],
        "source": "Multi-oscillator Drude-Lorentz optical ELF for Au (Palik / Shinotsuka)",
    },
    "Si": {
        "tpp2m": (2.33, 4.0, 28.0855, 1.12),
        "oscillators": [
            (16.7, 3.3, 0.860),   # Si bulk valence plasmon (1 - 1/eps0 ~ 0.916)
            (34.0, 14.0, 0.040),  # plasmon tail
            (115.0, 45.0, 0.016), # Si L2,3 semicore edge
        ],
        "source": "Multi-oscillator Drude-Lorentz optical ELF for diamond Si (Palik / TPP)",
    },
    "MgO": {
        "tpp2m": (3.58, 8.0, 40.304, 7.8),
        "oscillators": [
            (13.5, 2.5, 0.140),   # exciton / O 2p -> Mg 3s
            (17.5, 3.5, 0.180),   # interband loss peak
            (22.3, 5.0, 0.250),   # MgO bulk valence plasmon (1 - 1/eps0 ~ 0.66)
            (58.0, 26.0, 0.090),  # Mg 2p / O 2s semicore
            (145.0, 90.0, 0.040), # semicore continuum tail
        ],
        "source": "Multi-oscillator Drude-Lorentz optical ELF for MgO (Eg=7.8 eV, Palik / TPP)",
    },
    "Diamond": {
        "tpp2m": (3.515, 4.0, 12.011, 5.47),
        "oscillators": [
            (22.0, 5.5, 0.140),   # sp3 interband shoulder
            (33.5, 8.5, 0.560),   # main diamond bulk plasmon
            (60.0, 30.0, 0.040),  # upper valence continuum tail
        ],
        "source": "Multi-oscillator Drude-Lorentz optical ELF for diamond C (Eg=5.47 eV, Palik / Tanuma)",
    },
}

_PRESET_ALIASES: dict[str, str] = {k.lower(): k for k in OPTICAL_ELF_PRESETS}


def _eval_drude_lorentz_elf(
    omega_ev: np.ndarray,
    oscillators: list[tuple[float, float, float]],
    gap_ev: float,
) -> np.ndarray:
    elf = np.zeros_like(omega_ev, dtype=np.float64)
    w2 = omega_ev * omega_ev
    for wc, gc, gk in oscillators:
        # Exact optical dielectric form:
        #   (2/pi) int [ELF(w)/w] dw = sum(gk) = 1 - 1/eps0
        #   (2/pi) int [w*ELF(w)] dw = sum(gk * wc^2)
        denom = (w2 - wc * wc) ** 2 + (gc * omega_ev) ** 2
        elf += gk * (wc * wc) * (gc * omega_ev) / np.maximum(denom, 1e-30)
    if gap_ev > 0.0:
        elf = np.where(omega_ev < gap_ev, 0.0, elf)
    return np.maximum(0.0, elf)


def get_optical_elf(material: str, *, n_grid: int = 1000, omega_max_ev: float = 1500.0) -> OpticalElfData:
    """Return a tabulated multi-oscillator optical ELF preset (``Al``, ``Cu``, ``Au``, ``Si``, ``MgO``, ``Diamond``)."""
    key = _PRESET_ALIASES.get(material.strip().lower())
    if key is None:
        raise ValueError(
            f"Unknown optical ELF preset {material!r}. Available: {sorted(OPTICAL_ELF_PRESETS)}"
        )
    meta = OPTICAL_ELF_PRESETS[key]
    rho, nv, mw, gap_ev = meta["tpp2m"] if "tpp2m" in meta else TPP2M_MATERIALS[key]
    wp_ev = _wp_ev_from_tpp2m(rho, nv, mw)
    rs_ref_bohr = _wp_ev_to_rs_bohr(wp_ev)
    w_min = 0.5
    omega_ev = np.geomspace(w_min, float(omega_max_ev), int(n_grid))
    elf = _eval_drude_lorentz_elf(omega_ev, meta["oscillators"], gap_ev)
    return OpticalElfData(
        name=key,
        omega_ev=np.ascontiguousarray(omega_ev, dtype=np.float64),
        elf=np.ascontiguousarray(elf, dtype=np.float64),
        omega_p_ref_ev=float(wp_ev),
        rs_ref_bohr=float(rs_ref_bohr),
        gap_ev=float(gap_ev),
        rho_g_cm3=float(rho),
        n_valence=float(nv),
        molar_mass=float(mw),
        source=str(meta["source"]),
    )


def get_optical_poles(
    material: str,
    *,
    n_poles: int = 16,
    method: str | int | ElfFitMethod = "kas_equal_area",
    broaden_poles: bool = False,
    min_gamma_ev: float = 0.25,
    enforce_fsum: bool = True,
) -> PoleSet:
    """Fit a built-in optical ELF preset directly into a passive `PoleSet`."""
    data = get_optical_elf(material)
    return data.fit_poles(
        n_poles=n_poles,
        method=method,
        broaden_poles=broaden_poles,
        min_gamma_ev=min_gamma_ev,
        enforce_fsum=enforce_fsum,
    )


__all__ = [
    "OPTICAL_ELF_PRESETS",
    "OpticalElfData",
    "load_elf_file",
    "load_poles_from_elf_file",
    "get_optical_elf",
    "get_optical_poles",
]
