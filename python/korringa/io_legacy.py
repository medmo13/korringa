"""Deck generators, phase-shift converters, and output parsers for MsSpec, EDAC, and MSCD.

Supports bidirectional migration between legacy PED/XPD packages and `korringa`:
  1. MsSpec (PHAGEN v1.1 / v2+, `phd_mi`, `phd_se`):
       D. Sebilleau et al., Comput. Phys. Commun. 182, 2567 (2011).
     Note PHAGEN stores CONJG(k), CONJG(t_msspec), and CONJG(RHOR) in Fortran files.
  2. EDAC (`scatterer` phase shifts, `rmat` radial dipole elements, `.ms` command decks, `scan pd`):
       F. J. Garcia de Abajo, M. A. Van Hove, and C. S. Fadley, Phys. Rev. B 63, 075404 (2001).
  3. MSCD (`711` phase shifts, `721` rmat, `741` deck, `211`/`112`/`311` outputs):
       Y. Chen, F. J. Garcia de Abajo, A. Chasse, et al., Phys. Rev. B 58, 13121 (1998).

Runtime dependencies: strictly Python >=3.11 stdlib + NumPy (zero scratch files required).
"""

from __future__ import annotations

import cmath
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import warnings
import numpy as np

from .crystal import Cluster
from .slab import tpp2m_imfp_A

# CODATA 2018 fundamental constants (Single Source of Truth matching taris.h / types.hpp)
BOHR_A = 0.529177210903
RYDBERG_EV = 13.605693122994
HARTREE_EV = 27.211386245988
HBAR2_2ME = RYDBERG_EV * BOHR_A * BOHR_A  # 3.809982116140719 eV * A^2
ALPHA_FS = 7.2973525693e-3

# TMatrixSymmetry POD codes matching include/korringa/types.hpp
TMATRIX_SYMMETRY_AUTO = -1
TMATRIX_SYMMETRY_NONE = 0
TMATRIX_SYMMETRY_RECIPROCAL_ORBITAL = 1
TMATRIX_SYMMETRY_RECIPROCAL_KRAMERS = 2

_FLOAT_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?")
_PURE_NUMERIC_LINE_RE = re.compile(r"[\s0-9+\-.eEdD]+")


def _parse_floats(line: str) -> List[float]:
    """Extract float tokens from a line, handling Fortran D exponents & tight negative numbers."""
    return [float(tok.replace("D", "E").replace("d", "e")) for tok in _FLOAT_RE.findall(line)]


def _normalize_tmatrix_symmetry(val: Any, default: int = TMATRIX_SYMMETRY_AUTO) -> int:
    """Normalize a ``tmatrix_symmetry`` value into ``{-1, 0, 1, 2}``."""
    if val is None:
        return int(default)
    if isinstance(val, bool):
        raise ValueError(f"tmatrix_symmetry cannot be bool ({val!r})")
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        if iv not in (-1, 0, 1, 2):
            raise ValueError(f"tmatrix_symmetry must be in {{-1, 0, 1, 2}}, got {iv}")
        return iv
    if isinstance(val, str):
        key = val.strip().lower().replace("-", "_").replace(" ", "_")
        mapping = {
            "auto": TMATRIX_SYMMETRY_AUTO,
            "-1": TMATRIX_SYMMETRY_AUTO,
            "none": TMATRIX_SYMMETRY_NONE,
            "general": TMATRIX_SYMMETRY_NONE,
            "0": TMATRIX_SYMMETRY_NONE,
            "reciprocal_orbital": TMATRIX_SYMMETRY_RECIPROCAL_ORBITAL,
            "orbital": TMATRIX_SYMMETRY_RECIPROCAL_ORBITAL,
            "1": TMATRIX_SYMMETRY_RECIPROCAL_ORBITAL,
            "reciprocal_kramers": TMATRIX_SYMMETRY_RECIPROCAL_KRAMERS,
            "kramers": TMATRIX_SYMMETRY_RECIPROCAL_KRAMERS,
            "2": TMATRIX_SYMMETRY_RECIPROCAL_KRAMERS,
        }
        if key in mapping:
            return mapping[key]
        raise ValueError(
            f"Unknown tmatrix_symmetry={val!r}; expected -1/0/1/2 or "
            "'auto'/'none'/'reciprocal_orbital'/'reciprocal_kramers'"
        )
    if hasattr(val, "value"):
        return _normalize_tmatrix_symmetry(val.value, default=default)
    raise ValueError(f"Unsupported tmatrix_symmetry type {type(val).__name__} ({val!r})")


def _read_text(path_or_str: Union[str, Path]) -> str:
    if isinstance(path_or_str, Path):
        return path_or_str.read_text()
    if "\n" not in path_or_str and len(path_or_str) < 512 and Path(path_or_str).is_file():
        return Path(path_or_str).read_text()
    return str(path_or_str)


def _write_optional(text: str, path: Optional[Union[str, Path]]) -> str:
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return text


def _species_imfp_A(cluster: Cluster, energy_eV: float) -> float:
    em_sp = cluster.species[int(cluster.species_ids[cluster.emitter_index])]
    mat = em_sp.symbol if em_sp.density_g_cm3 <= 0.0 else ""
    return tpp2m_imfp_A(
        energy_eV,
        rho_g_cm3=em_sp.density_g_cm3 if em_sp.density_g_cm3 > 0.0 else None,
        molar_mass=em_sp.mass_amu,
        n_valence=em_sp.n_valence,
        band_gap_eV=em_sp.bandgap_eV,
        material=mat or em_sp.symbol,
    )


# =============================================================================
# 1. MsSpec (PHAGEN, phd_mi, phd_se) Deck Generators & Parsers
# =============================================================================


def generate_phagen_input(
    cluster: Cluster,
    energies_eV: Sequence[float],
    xc: str = "hedin_lundqvist_complex",
    scalar_relativistic: bool = False,
    mt_rule: str = "norman",
    l_max: Optional[int] = None,
    v0_eV: Optional[float] = None,
    path: Optional[Union[str, Path]] = None,
) -> str:
    """Generate a clean MsSpec PHAGEN input deck (cluster geometry + MT/XC namelist)."""
    e_arr = np.asarray(energies_eV, dtype=np.float64).ravel()
    lm = int(cluster.l_max if l_max is None else l_max)
    v0 = float(cluster.V0_eV if v0_eV is None else v0_eV)
    em = cluster.emitter
    xc_map = {
        "hedin_lundqvist_complex": 1,
        "hedin_lundqvist_real": 0,
        "xalpha": 2,
        "slater_lda": 3,
    }
    xc_code = xc_map.get(xc.lower(), 1)
    lines = [
        "&PHAGEN_INPUT",
        f"  NAT = {cluster.n_atoms},",
        f"  IABS = {cluster.emitter_index + 1},",
        f"  NLMAX = {lm},",
        "  LMAX_MODE = 'imposed',",
        f"  NCORE = {em.n_core},",
        f"  LCORE = {em.l_core},",
        f"  XC_MODEL = '{xc}',",
        f"  IXC = {xc_code},",
        f"  MT_RULE = '{mt_rule}',",
        f"  RELATIVISTIC = {'.TRUE.' if scalar_relativistic else '.FALSE.'},",
        f"  V0_EV = {v0:.6f},",
        f"  N_ENERGIES = {e_arr.size},",
        "/",
        "# ENERGIES_EV",
        " ".join(f"{float(e):.6f}" for e in e_arr),
        "# CLUSTER_ATOMS (index, symbol, Z, x_A, y_A, z_A)",
    ]
    for i in range(cluster.n_atoms):
        x, y, z = cluster.positions[i]
        lines.append(
            f"{i + 1:5d} {cluster.symbols[i]:3s} {int(cluster.z_atomic[i]):3d} {x:14.8f} {y:14.8f} {z:14.8f}"
        )
    return _write_optional("\n".join(lines) + "\n", path)


def generate_msspec_spec_input(
    cluster: Cluster,
    scan: str = "polar",
    ke_eV: float = 150.0,
    energies_eV: Optional[Sequence[float]] = None,
    theta_deg: Optional[Sequence[float]] = None,
    phi_deg: Union[float, Sequence[float]] = 0.0,
    algorithm: str = "phd_mi",
    ms_order: int = 4,
    ra_order: int = 2,
    imfp_A: Optional[float] = None,
    pol_mode: str = "linear_qOz",
    light_theta_deg: float = 0.0,
    light_phi_deg: float = 0.0,
    path: Optional[Union[str, Path]] = None,
) -> str:
    """Generate a Fortran MsSpec `phd_mi` or `phd_se` control parameter deck."""
    alg = algorithm.lower().strip()
    is_se = alg in ("phd_se", "expansion", "se")
    lm = int(cluster.l_max)
    em_sp = cluster.species[int(cluster.species_ids[cluster.emitter_index])]
    e_list = [float(ke_eV)] if energies_eV is None else [float(x) for x in energies_eV]
    th_arr = np.asarray([0.0] if theta_deg is None else theta_deg, dtype=np.float64)
    ph_arr = np.asarray([phi_deg] if np.ndim(phi_deg) == 0 else phi_deg, dtype=np.float64)

    lines = [
        f"# MsSpec {'phd_se' if is_se else 'phd_mi'} input deck (generated by korringa)",
        "&SPEC_CONTROL",
        "  SPECTROSCOPY = 'PED',",
        f"  ALGORITHM = '{'expansion' if is_se else 'inversion'}',",
        f"  SCAN_MODE = '{scan}',",
        f"  NAT = {cluster.n_atoms},",
        f"  IABS = {cluster.emitter_index + 1},",
        f"  CORE_LEVEL = '{cluster.emitter.core_level}',",
        f"  LMAX = {lm},",
        f"  V0_EV = {cluster.V0_eV:.6f},",
        f"  TEMPERATURE_K = {cluster.temperature_K:.2f},",
        f"  DEBYE_K = {em_sp.debye_temp_K:.2f},",
        f"  IMFP_A = {(-1.0 if imfp_A is None else float(imfp_A)):.6f},",
        f"  POLARIZATION = '{pol_mode}',",
        f"  LIGHT_THETA_DEG = {float(light_theta_deg):.4f},",
        f"  LIGHT_PHI_DEG = {float(light_phi_deg):.4f},",
    ]
    if is_se:
        lines.extend(
            [
                f"  SCATTERING_ORDER = {int(ms_order)},",
                f"  RA_CUTOFF = {int(ra_order)},",
            ]
        )
    lines.extend(
        [
            f"  N_ENERGIES = {len(e_list)},",
            f"  N_THETA = {th_arr.size},",
            f"  N_PHI = {ph_arr.size},",
            "/",
            "# THETA_DEG: " + " ".join(f"{float(v):.4f}" for v in th_arr),
            "# PHI_DEG: " + " ".join(f"{float(v):.4f}" for v in ph_arr),
            "# ENERGIES_EV: " + " ".join(f"{float(v):.4f}" for v in e_list),
        ]
    )
    return _write_optional("\n".join(lines) + "\n", path)


def generate_msspec_script(
    cluster: Cluster,
    scan: str = "polar",
    ke_eV: float = 150.0,
    energies_eV: Optional[Sequence[float]] = None,
    theta_deg: Optional[Sequence[float]] = None,
    phi_deg: Union[float, Sequence[float]] = 0.0,
    algorithm: str = "inversion",
    ms_order: int = 4,
    ra_order: int = 2,
    imfp_override_A: Optional[float] = None,
    polarization: Optional[str] = "linear_qOz",
    folder: str = "/tmp/msspec_run",
    path: Optional[Union[str, Path]] = None,
) -> str:
    """Generate a runnable MsSpec Python driver script (for phd_mi or phd_se)."""
    em_sp = cluster.species[int(cluster.species_ids[cluster.emitter_index])]
    th_list = [0.0] if theta_deg is None else [float(x) for x in theta_deg]
    ph_val: Union[float, List[float]] = (
        [float(x) for x in phi_deg]
        if isinstance(phi_deg, (Sequence, np.ndarray)) and np.ndim(phi_deg) > 0
        else float(np.asarray(phi_deg, dtype=np.float64).ravel()[0])
    )
    e_list = [float(ke_eV)] if energies_eV is None else [float(x) for x in energies_eV]

    lines = [
        "from ase import Atoms",
        "import numpy as np",
        "from msspec.calculator import MSSPEC",
        "",
        f"positions = {cluster.positions.tolist()!r}",
        f"symbols = {cluster.symbols!r}",
        "cluster = Atoms(symbols=symbols, positions=positions, pbc=False)",
        f"cluster.absorber = {cluster.emitter_index}",
        "",
        f"calc = MSSPEC(spectroscopy='PED', algorithm={algorithm!r}, polarization={polarization!r}, folder={folder!r})",
        "calc.set_atoms(cluster)",
        f"calc.muffintin_parameters.set_parameter('interstitial_potential', {cluster.V0_eV})",
        "calc.tmatrix_parameters.set_parameter('exchange_correlation', 'hedin_lundqvist_complex')",
        "calc.tmatrix_parameters.set_parameter('lmax_mode', 'imposed')",
        f"calc.tmatrix_parameters.set_parameter('lmaxt', {cluster.l_max})",
    ]
    if cluster.temperature_K > 0.0:
        lines.extend(
            [
                "calc.calculation_parameters.set_parameter('vibrational_damping', 'debye_waller')",
                "calc.calculation_parameters.set_parameter('use_debye_model', True)",
                f"calc.calculation_parameters.set_parameter('debye_temperature', {em_sp.debye_temp_K})",
                f"calc.calculation_parameters.set_parameter('temperature', {cluster.temperature_K})",
            ]
        )
    else:
        lines.append("calc.calculation_parameters.set_parameter('vibrational_damping', None)")

    if imfp_override_A is not None:
        lines.append(f"calc.calculation_parameters.set_parameter('mean_free_path', {float(imfp_override_A)})")
    else:
        lines.append("calc.calculation_parameters.set_parameter('mean_free_path', 'SeahDench')")

    if algorithm == "expansion":
        lines.append(f"calc.calculation_parameters.set_parameter('scattering_order', {int(ms_order)})")
        lines.append(f"calc.calculation_parameters.set_parameter('RA_cutoff', {int(ra_order)})")

    if scan == "polar":
        lines.append(
            f"data = calc.get_theta_scan(level={cluster.emitter.core_level!r}, "
            f"theta=np.array({th_list!r}), phi={float(ph_val if not isinstance(ph_val, list) else ph_val[0])}, "
            f"kinetic_energy={float(ke_eV)})"
        )
    elif scan == "stereo":
        lines.append(
            f"data = calc.get_theta_phi_scan(level={cluster.emitter.core_level!r}, "
            f"theta=np.array({th_list!r}), phi=np.array({ph_val!r}), kinetic_energy={float(ke_eV)})"
        )
    elif scan == "energy":
        lines.append(
            f"data = calc.get_energy_scan(level={cluster.emitter.core_level!r}, "
            f"theta={float(th_list[0])}, phi={float(ph_val if not isinstance(ph_val, list) else ph_val[0])}, "
            f"kinetic_energy=np.array({e_list!r}))"
        )
    else:
        raise ValueError(f"Unsupported scan {scan!r}")

    lines.append("ds = data.get_last_dset()")
    lines.append("print('N_pts=', len(ds.cross_section))")
    return _write_optional("\n".join(lines) + "\n", path)


def parse_phagen_tl(
    tl_path_or_str: Union[str, Path],
    n_atoms: Optional[int] = None,
    rad_path_or_str: Optional[Union[str, Path]] = None,
    energies_ext_eV: Optional[Sequence[float]] = None,
    v0_eV: float = 10.0,
) -> Dict[str, Any]:
    """Parse MsSpec PHAGEN `tmatrix.tl` (and optional `tmatrix.rad`) into korringa PhaseShiftTable dict.

    PHAGEN writes CONJG(k) and CONJG(t_msspec) where t_msspec = sin(delta)*exp(i*delta),
    plus CONJG(RHOR) in tmatrix.rad. Unconjugates and maps to KKR convention:
        t_kkr = i * t_msspec = 0.5 * (exp(2i*delta) - 1)
        delta_l = -0.5i * log(1 + 2i * t_msspec)
    """
    raw_lines = [
        ln.strip()
        for ln in _read_text(tl_path_or_str).splitlines()
        if ln.strip() and not ln.strip().startswith(("#", "!"))
    ]
    if not raw_lines:
        raise ValueError("Empty PHAGEN tmatrix.tl input")

    def _is_energy_banner(ln: str) -> bool:
        up = ln.upper()
        if "KINETIC ENERGY" in up or up.startswith("ENERGY"):
            return True
        toks = ln.split()
        if len(toks) == 2 and "." in toks[1] and toks[0].lstrip("+-").isdigit():
            return True
        return False

    idx = 0
    first_toks = raw_lines[0].split()
    n_e_hdr: Optional[int] = None
    if len(first_toks) == 5 and all(t.lstrip("+-").isdigit() for t in first_toks):
        n_atoms_eff = int(first_toks[0]) if n_atoms is None else int(n_atoms)
        n_e_hdr = int(first_toks[1])
        idx = 1
    elif n_atoms is None:
        hdr_ints: List[int] = []
        scan_idx = 0
        while scan_idx < len(raw_lines) and _is_energy_banner(raw_lines[scan_idx]):
            scan_idx += 1
        while scan_idx < len(raw_lines):
            ln = raw_lines[scan_idx]
            if "ATOM" in ln.upper() or "---" in ln or _is_energy_banner(ln):
                break
            toks = ln.split()
            if toks and all(t.lstrip("+-").isdigit() for t in toks):
                hdr_ints.extend(int(t) for t in toks)
                scan_idx += 1
            else:
                break
        if hdr_ints:
            n_atoms_eff = len(hdr_ints)
        else:
            raise ValueError("Could not infer n_atoms from tmatrix.tl; pass n_atoms explicitly")
    else:
        n_atoms_eff = int(n_atoms)

    if n_atoms_eff <= 0:
        raise ValueError(f"n_atoms must be >= 1, got {n_atoms_eff}")

    n_hdr_lines = (n_atoms_eff + 3) // 4
    k_tilde_list: List[complex] = []
    delta_blocks: List[List[np.ndarray]] = []
    lmax_global = 0

    while idx < len(raw_lines):
        if n_e_hdr is not None and len(k_tilde_list) >= n_e_hdr:
            break
        while idx < len(raw_lines) and _is_energy_banner(raw_lines[idx]):
            idx += 1
        if idx >= len(raw_lines):
            break
        lmax_list: List[int] = []
        for _ in range(n_hdr_lines):
            while idx < len(raw_lines) and _is_energy_banner(raw_lines[idx]):
                idx += 1
            if idx >= len(raw_lines):
                break
            toks = raw_lines[idx].split()
            if not toks or not all(t.lstrip("+-").isdigit() for t in toks):
                break
            lmax_list.extend(int(x) for x in toks)
            idx += 1
        if len(lmax_list) < n_atoms_eff:
            break
        lmax_list = lmax_list[:n_atoms_eff]
        lmax_global = max(lmax_global, max(lmax_list))

        e_atoms: List[np.ndarray] = []
        e_k: Optional[complex] = None
        for ia in range(n_atoms_eff):
            while idx < len(raw_lines) and ("ATOM" in raw_lines[idx].upper() or "---" in raw_lines[idx]):
                idx += 1
            lm = lmax_list[ia]
            arr = np.zeros(lm + 1, dtype=np.complex128)
            for l in range(lm + 1):
                if idx >= len(raw_lines):
                    raise ValueError(f"Unexpected EOF in PHAGEN tmatrix.tl at atom={ia}, l={l}")
                parts = _parse_floats(raw_lines[idx])
                idx += 1
                if len(parts) < 4:
                    raise ValueError(
                        f"Expected >= 4 numeric fields on PHAGEN data line, got {len(parts)}: {raw_lines[idx - 1]!r}"
                    )
                kr = parts[0]
                ki = -parts[1]  # unconjugate CONJG(k)
                tl_star = complex(parts[2], parts[3])
                t_msspec = tl_star.conjugate()
                if e_k is None:
                    e_k = complex(kr, ki)
                s_val = 1.0 + 2.0j * t_msspec
                if abs(s_val) > 1e-15:
                    arr[l] = -0.5j * cmath.log(s_val)
            e_atoms.append(arr)
        k_tilde_list.append(0.0j if e_k is None else e_k)
        delta_blocks.append(e_atoms)

    if not k_tilde_list:
        raise ValueError("No energy blocks parsed from PHAGEN tmatrix.tl")

    n_e = len(k_tilde_list)
    delta_arr = np.zeros((n_e, n_atoms_eff, lmax_global + 1), dtype=np.complex128)
    for ie, e_atoms in enumerate(delta_blocks):
        for ia, arr in enumerate(e_atoms):
            delta_arr[ie, ia, : arr.size] = arr

    k_arr = np.asarray(k_tilde_list, dtype=np.complex128)
    imfp_arr = np.where(np.abs(k_arr.imag) > 1e-15, 1.0 / (2.0 * k_arr.imag), 1e30)
    if energies_ext_eV is not None:
        e_ext = np.asarray(energies_ext_eV, dtype=np.float64)
    else:
        e_ext = HBAR2_2ME * (k_arr.real**2) - float(v0_eV)

    has_radial = False
    rad_minus = np.zeros(n_e, dtype=np.complex128)
    rad_plus = np.ones(n_e, dtype=np.complex128)
    if rad_path_or_str is not None:
        rlines = _read_text(rad_path_or_str).splitlines()
        data_lines = [
            ln
            for ln in rlines[7:]
            if ln.strip()
            and "+++" not in ln
            and "off-diagonal" not in ln
            and "l_E1" not in ln
            and "irregular" not in ln.lower()
        ]
        n_rad_parsed = 0
        for ie in range(min(n_e, len(data_lines))):
            toks = _parse_floats(data_lines[ie])
            if len(toks) >= 4:
                rad_minus[ie] = complex(toks[0], -toks[1])
                rad_plus[ie] = complex(toks[2], -toks[3])
                n_rad_parsed += 1
        has_radial = n_rad_parsed > 0

    return {
        "energies_ext_eV": np.ascontiguousarray(e_ext, dtype=np.float64),
        "v0_per_energy_eV": np.full(n_e, float(v0_eV), dtype=np.float64),
        "k_tilde": np.ascontiguousarray(k_arr, dtype=np.complex128),
        "imfp_A": np.ascontiguousarray(imfp_arr, dtype=np.float64),
        "delta_l": np.ascontiguousarray(delta_arr, dtype=np.complex128),
        "radial_dipole_minus": np.ascontiguousarray(rad_minus, dtype=np.complex128),
        "radial_dipole_plus": np.ascontiguousarray(rad_plus, dtype=np.complex128),
        "v_mt0_eV": 0.0,
        "v0_eV": float(v0_eV),
        "atom_to_type": np.arange(n_atoms_eff, dtype=np.int32),
        "l_max": lmax_global,
        "has_radial": bool(has_radial),
    }


def parse_msspec_output(path_or_str: Union[str, Path]) -> Dict[str, Any]:
    """Parse MsSpec (phd_mi / phd_se) ASCII scan output table."""
    lines = _read_text(path_or_str).splitlines()
    headers: List[str] = []
    rows: List[List[float]] = []
    col_names: List[str] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith("#") or s.startswith("!"):
            headers.append(s)
            cleaned = s.lstrip("#!").strip()
            if any(k in cleaned.lower() for k in ("theta", "energy", "cross", "intensity")):
                col_names = cleaned.replace(",", " ").split()
            continue
        toks = s.split()
        try:
            vals = [float(t) for t in toks]
            rows.append(vals)
        except ValueError:
            headers.append(s)
    if not rows:
        raise ValueError("No numeric data rows found in MsSpec output")
    arr = np.asarray(rows, dtype=np.float64)
    out: Dict[str, Any] = {"data": arr, "columns": col_names, "headers": headers}
    if arr.shape[1] == 2:
        label0 = col_names[0].lower() if col_names else ""
        if "en" in label0 or "ek" in label0:
            out["energy_eV"] = arr[:, 0]
        else:
            out["theta_deg"] = arr[:, 0]
        out["intensity"] = arr[:, 1]
    elif arr.shape[1] >= 3:
        out["theta_deg"] = arr[:, 0]
        out["phi_deg"] = arr[:, 1]
        out["intensity"] = arr[:, 2]
        if arr.shape[1] >= 4:
            out["intensity_direct"] = arr[:, 3]
        if arr.shape[1] >= 5:
            out["chi"] = arr[:, 4]
    return out


# =============================================================================
# 2. EDAC Deck Generators & Parsers
# =============================================================================


def format_edac_phase_file(
    energies_or_k: Sequence[float],
    delta_l: np.ndarray,
    l_max: Optional[int] = None,
    units: str = "E(eV)",
    kind: str = "regular",
    comp: str = "complex",
) -> str:
    """Format an EDAC `scatterer` phase-shift file string."""
    grid = np.asarray(energies_or_k, dtype=np.float64).ravel()
    dl = np.asarray(delta_l, dtype=np.complex128)
    if dl.ndim == 1:
        dl = dl[None, :]
    lm = (dl.shape[-1] - 1) if l_max is None else int(l_max)
    n_k = grid.size
    header = f"{n_k} {lm} {kind} {comp}" if n_k == 1 else f"{n_k} {units} {lm} {kind} {comp}"
    lines = [header]
    for ik in range(n_k):
        row = [] if n_k == 1 else [f"{float(grid[ik]):.6f}"]
        for l in range(lm + 1):
            d = complex(dl[ik, l])
            if comp == "real":
                row.append(f"{d.real:.10e}")
            elif comp == "tl":
                t_edac = cmath.sin(d) * cmath.exp(1.0j * d)
                row.append(f"{t_edac.real:.10e} {t_edac.imag:.10e}")
            else:
                row.append(f"{d.real:.10e} {d.imag:.10e}")
        lines.append(" ".join(row))
    return "\n".join(lines) + "\n"


def write_edac_phase_file(
    path: Union[str, Path],
    energies_or_k: Sequence[float],
    delta_l: np.ndarray,
    l_max: Optional[int] = None,
    units: str = "E(eV)",
    kind: str = "regular",
    comp: str = "complex",
) -> str:
    """Write an EDAC `scatterer` phase-shift file."""
    return _write_optional(
        format_edac_phase_file(energies_or_k, delta_l, l_max=l_max, units=units, kind=kind, comp=comp),
        path,
    )


def format_edac_rmat_file(
    energies_or_k: Sequence[float],
    l_core: int,
    rad_plus: Sequence[complex],
    rad_minus: Optional[Sequence[complex]] = None,
    units: str = "E(eV)",
) -> str:
    """Format an EDAC `rmat` dipole matrix element file."""
    grid = np.asarray(energies_or_k, dtype=np.float64).ravel()
    rp = np.asarray(rad_plus, dtype=np.complex128).ravel()
    rm = np.zeros_like(rp) if rad_minus is None else np.asarray(rad_minus, dtype=np.complex128).ravel()
    lines = [f"{grid.size} {units} regular2 {int(l_core)}"]
    for ik in range(grid.size):
        lines.append(
            f"{float(grid[ik]):.6f} {rp[ik].real:.10e} {rp[ik].imag:.10e} "
            f"{rm[ik].real:.10e} {rm[ik].imag:.10e}"
        )
    return "\n".join(lines) + "\n"


def write_edac_rmat_file(
    path: Union[str, Path],
    energies_or_k: Sequence[float],
    l_core: int,
    rad_plus: Sequence[complex],
    rad_minus: Optional[Sequence[complex]] = None,
    units: str = "E(eV)",
) -> str:
    """Write an EDAC `rmat` dipole matrix element file."""
    return _write_optional(
        format_edac_rmat_file(energies_or_k, l_core, rad_plus, rad_minus=rad_minus, units=units),
        path,
    )


def _edac_unit_to_eV(val: float, units: str) -> float:
    u = units.lower()
    if u == "e(ev)":
        return val
    if u == "e(ry)":
        return val * (0.5 * HARTREE_EV)
    if u == "e(au)":
        return val * HARTREE_EV
    if u == "k(a)":
        return HBAR2_2ME * val * val
    if u == "k(au)":
        k_a = val / BOHR_A
        return HBAR2_2ME * k_a * k_a
    raise ValueError(f"Unknown EDAC phase file unit {units!r}")


def parse_edac_phase_file(path_or_str: Union[str, Path]) -> Dict[str, Any]:
    """Parse an EDAC `scatterer` phase-shift file (E(eV/Ry/au), k(A/au); real/complex/tl)."""
    lines = [
        ln.strip()
        for ln in _read_text(path_or_str).splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if not lines:
        raise ValueError("Empty EDAC phase file")
    hdr = lines[0].split()
    n_k = int(hdr[0])
    if n_k == 1 and len(hdr) == 4:
        units = "E(eV)"
        l_max = int(hdr[1])
        kind = hdr[2].lower()
        comp = hdr[3].lower()
    elif len(hdr) >= 5:
        units = hdr[1]
        l_max = int(hdr[2])
        kind = hdr[3].lower()
        comp = hdr[4].lower()
    else:
        raise ValueError(f"Unrecognized EDAC phase header: {lines[0]!r}")

    n_channels = 1 if kind == "regular" else 2
    vals_per_l = 1 if comp == "real" else 2
    tokens: List[float] = []
    for ln in lines[1:]:
        tokens.extend(float(x) for x in ln.split())

    energies_eV = np.zeros(n_k, dtype=np.float64)
    delta_l = np.zeros((n_k, n_channels, l_max + 1), dtype=np.complex128)
    pos = 0
    for ik in range(n_k):
        if n_k > 1 or len(hdr) >= 5:
            energies_eV[ik] = _edac_unit_to_eV(tokens[pos], units)
            pos += 1
        for ic in range(n_channels):
            for l in range(l_max + 1):
                if vals_per_l == 1:
                    delta_l[ik, ic, l] = complex(tokens[pos], 0.0)
                    pos += 1
                else:
                    re_v = tokens[pos]
                    im_v = tokens[pos + 1]
                    pos += 2
                    if comp in ("tl", "tmatrix"):
                        t_edac = complex(re_v, im_v)
                        s_val = 1.0 + 2.0j * t_edac
                        delta_l[ik, ic, l] = -0.5j * cmath.log(s_val) if abs(s_val) > 1e-15 else 0.0j
                    else:
                        delta_l[ik, ic, l] = complex(re_v, im_v)

    return {
        "energies_ext_eV": energies_eV,
        "delta_l": delta_l,
        "l_max": l_max,
        "kind": kind,
        "units": units,
        "comp": comp,
    }


def parse_edac_rmat_file(path_or_str: Union[str, Path]) -> Dict[str, Any]:
    """Parse an EDAC `rmat` dipole radial matrix file."""
    lines = [
        ln.strip()
        for ln in _read_text(path_or_str).splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    hdr = lines[0].split()
    n_k = int(hdr[0])
    single_no_k = n_k == 1 and len(hdr) == 3
    units = hdr[1] if len(hdr) >= 4 else "E(eV)"
    l_core = int(hdr[-1])
    energies_eV = np.zeros(n_k, dtype=np.float64)
    rad_plus = np.zeros(n_k, dtype=np.complex128)
    rad_minus = np.zeros(n_k, dtype=np.complex128)
    for ik in range(n_k):
        toks = [float(x) for x in lines[1 + ik].split()]
        if single_no_k:
            energies_eV[ik] = 0.0
            rad_plus[ik] = complex(toks[0], toks[1])
            if len(toks) >= 4:
                rad_minus[ik] = complex(toks[2], toks[3])
        else:
            energies_eV[ik] = _edac_unit_to_eV(toks[0], units)
            rad_plus[ik] = complex(toks[1], toks[2])
            if len(toks) >= 5:
                rad_minus[ik] = complex(toks[3], toks[4])
    return {
        "energies_ext_eV": energies_eV,
        "l_core": l_core,
        "radial_dipole_plus": rad_plus,
        "radial_dipole_minus": rad_minus,
    }


def generate_edac_deck(
    cluster: Cluster,
    scan: str = "polar",
    ke_eV: float = 150.0,
    energies_eV: Optional[Sequence[float]] = None,
    theta_deg: Optional[Sequence[float]] = None,
    phi_deg: float = 0.0,
    theta_1d_deg: Optional[Sequence[float]] = None,
    phi_1d_deg: Optional[Sequence[float]] = None,
    mode: str = "exact",
    ms_orders: int = 8,
    imfp_A: Optional[float] = None,
    pol_mode: str = "fixed",
    pol_theta_deg: float = 0.0,
    pol_phi_deg: float = 0.0,
    scatterer_files: Optional[Sequence[str]] = None,
    rmat_file: Optional[str] = None,
    out_file: str = "edac.out",
    path: Optional[Union[str, Path]] = None,
) -> str:
    """Generate a complete EDAC `.ms` input command deck from a `Cluster`."""
    em_sid = int(cluster.species_ids[cluster.emitter_index])
    em_sp = cluster.species[em_sid]
    lines = [
        "verbose off",
        "cluster surface off",
        "cluster reference-point l(A) 0 0 0",
    ]
    for i in range(cluster.n_atoms):
        x, y, z = cluster.positions[i]
        lines.append(f"add cluster atom {cluster.symbols[i]} l(A) {x:.8f} {y:.8f} {z:.8f}")

    ex, ey, ez = cluster.positions[cluster.emitter_index]
    lines.extend(
        [
            "emitters 1 l(A)",
            f"  {ex:.8f} {ey:.8f} {ez:.8f} {em_sid}",
            f"cluster surface l(A) {cluster.z_surf:.8f}",
            f"initial state {cluster.emitter.core_level}",
            f"V0 E(eV) {cluster.V0_eV:.6f}",
            f"lmax {cluster.l_max}",
            f"temperature {cluster.temperature_K:.2f} {em_sp.debye_temp_K:.2f}",
        ]
    )

    if imfp_A is not None:
        lines.append(f"imfp inline 1 l(A) {float(imfp_A):.6f}")
    elif scan == "energy" and energies_eV is not None:
        e_arr = np.asarray(energies_eV, dtype=np.float64)
        lines.append(f"imfp inline {e_arr.size} E(eV)")
        for e in e_arr:
            lam = _species_imfp_A(cluster, float(e))
            lines.append(f"  {float(e):.4f} {lam:.6f}")
    else:
        lam = _species_imfp_A(cluster, ke_eV)
        lines.append(f"imfp inline 1 l(A) {lam:.6f}")

    if scatterer_files:
        for fn in scatterer_files:
            lines.append(f"scatterer {fn}")
        if rmat_file:
            lines.append(f"rmat {rmat_file}")
    else:
        lines.append("muffin-tin")

    if scan == "energy" and energies_eV is not None:
        e_arr = np.asarray(energies_eV, dtype=np.float64)
        lines.append(f"emission energy E(eV) {float(e_arr[0]):.4f} {float(e_arr[-1]):.4f} {e_arr.size}")
    else:
        lines.append(f"emission energy E(eV) {float(ke_eV):.4f} {float(ke_eV):.4f} 1")

    if scan == "polar":
        th = np.asarray([0.0] if theta_deg is None else theta_deg, dtype=np.float64)
        lines.append(f"emission angle theta {float(th[0]):.4f} {float(th[-1]):.4f} {th.size}")
        lines.append(f"emission angle phi {float(phi_deg):.4f} {float(phi_deg):.4f} 1")
    elif scan == "stereo":
        th = np.asarray(theta_1d_deg, dtype=np.float64)
        ph = np.asarray(phi_1d_deg, dtype=np.float64)
        lines.append(f"emission angle theta {float(th[0]):.4f} {float(th[-1]):.4f} {th.size}")
        lines.append(f"emission angle phi {float(ph[0]):.4f} {float(ph[-1]):.4f} {ph.size}")
    elif scan == "energy":
        th0 = float(theta_deg[0]) if theta_deg is not None else 0.0
        lines.append(f"emission angle theta {th0:.4f} {th0:.4f} 1")
        lines.append(f"emission angle phi {float(phi_deg):.4f} {float(phi_deg):.4f} 1")
    else:
        raise ValueError(f"Unsupported scan {scan!r}")

    if mode == "exact":
        lines.append("iteration exact")
    else:
        lines.append("iteration recursion")
        lines.append(f"orders 1 {int(ms_orders)}")

    if pol_mode == "fixed":
        lines.append("fixed cluster")
        lines.append(f"polarization direction {float(pol_theta_deg):.4f} {float(pol_phi_deg):.4f}")
    else:
        lines.append("movable cluster")
        lines.append("polarization LPx")

    lines.extend([f"scan pd {out_file}", "end"])
    return _write_optional("\n".join(lines) + "\n", path)


def parse_edac_deck(path_or_str: Union[str, Path]) -> Dict[str, Any]:
    """Parse an EDAC `.ms` command deck into a `Cluster` + scan config dict."""
    lines = [
        ln.strip()
        for ln in _read_text(path_or_str).splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    positions: List[List[float]] = []
    symbols: List[str] = []
    emitter_pos: Optional[List[float]] = None
    core_level = "3p"
    v0_eV = 10.0
    l_max = 10
    temp_K = 300.0
    z_surf: Optional[float] = None
    meta: Dict[str, Any] = {}

    i = 0
    while i < len(lines):
        ln = lines[i]
        toks = ln.split()
        low = ln.lower()
        if low.startswith("add cluster atom "):
            sym = toks[3]
            x, y, z = float(toks[-3]), float(toks[-2]), float(toks[-1])
            symbols.append(sym)
            positions.append([x, y, z])
        elif low.startswith("emitters "):
            n_em = int(toks[1])
            if n_em >= 1 and i + 1 < len(lines):
                etoks = lines[i + 1].split()
                emitter_pos = [float(etoks[0]), float(etoks[1]), float(etoks[2])]
                i += n_em
        elif low.startswith("cluster surface l("):
            z_surf = float(toks[-1])
        elif low.startswith("initial state "):
            core_level = toks[-1]
        elif low.startswith("v0 "):
            v0_eV = float(toks[-1])
        elif low.startswith("lmax "):
            l_max = int(toks[1])
        elif low.startswith("temperature "):
            temp_K = float(toks[1])
        elif low.startswith("emission energy "):
            meta["energy_range"] = (float(toks[-3]), float(toks[-2]), int(toks[-1]))
        elif low.startswith("emission angle theta "):
            meta["theta_range"] = (float(toks[-3]), float(toks[-2]), int(toks[-1]))
        elif low.startswith("emission angle phi "):
            meta["phi_range"] = (float(toks[-3]), float(toks[-2]), int(toks[-1]))
        i += 1

    pos_arr = np.asarray(positions, dtype=np.float64)
    em_idx = 0
    if emitter_pos is not None and pos_arr.size > 0:
        d2 = np.linalg.norm(pos_arr - np.asarray(emitter_pos)[None, :], axis=1)
        em_idx = int(np.argmin(d2))

    cluster = Cluster(
        positions=pos_arr,
        symbols=symbols,
        emitter_index=em_idx,
        l_max=l_max,
        z_surf=z_surf,
        V0_eV=v0_eV,
        temperature_K=temp_K,
        core_level=core_level,
    )
    return {"cluster": cluster, **meta}


def parse_edac_output(path_or_str: Union[str, Path]) -> Dict[str, Any]:
    """Parse an EDAC `scan pd` output file."""
    lines = _read_text(path_or_str).splitlines()
    in_pd = False
    rows: List[List[float]] = []
    for ln in lines:
        if "--- scan PD" in ln:
            in_pd = True
            continue
        if not in_pd:
            continue
        toks = ln.split()
        if not toks:
            continue
        try:
            rows.append([float(t) for t in toks])
        except ValueError:
            pass
    if not rows:
        raise ValueError("No scan PD rows found in EDAC output")
    arr = np.asarray(rows, dtype=np.float64)
    if arr.shape[1] >= 3:
        return {"theta_deg": arr[:, 0], "phi_deg": arr[:, 1], "intensity": arr[:, 2]}
    return {"coord": arr[:, 0], "intensity": arr[:, 1]}


# =============================================================================
# 3. MSCD Deck Generators & Parsers
# =============================================================================


def format_mscd_phase_file(
    k_int_A: Sequence[float],
    delta_l: np.ndarray,
    l_max: Optional[int] = None,
    symbol: str = "Cu",
) -> str:
    """Format an MSCD 711 phase-shift file (`ps*.txt`)."""
    k_arr = np.asarray(k_int_A, dtype=np.float64).ravel()
    dl = np.asarray(delta_l, dtype=np.complex128)
    if dl.ndim == 1:
        dl = dl[None, :]
    n_k = k_arr.size
    n_l = min(dl.shape[-1] if l_max is None else int(l_max) + 1, 60)
    lines = [
        f"   711    10{n_k:6d}     datakind beginning-row linenumbers",
        "----------------------------------------------------------------",
        "MSCD 711 phase shift file generated by korringa",
        "----------------------------------------------------------------",
        f"        {symbol:12s}    Phase shift data",
        "",
        "   parameters: number of wave vectors and quantum momenta",
        f"   columns: k (1/angstrom)   phase (l = 0 - {n_l - 1}) (radian)",
        f"{n_k:9d}{n_l:9d}",
    ]
    for ik in range(n_k):
        row = [f"{float(k_arr[ik]):9.4f}"]
        for l in range(n_l):
            row.append(f"{float(np.real(dl[ik, l])):14.6e}")
        lines.append(" ".join(row))
    return "\n".join(lines) + "\n"


def write_mscd_phase_file(
    path: Union[str, Path],
    k_int_A: Sequence[float],
    delta_l: np.ndarray,
    l_max: Optional[int] = None,
    symbol: str = "Cu",
) -> str:
    """Write an MSCD 711 phase-shift file."""
    return _write_optional(format_mscd_phase_file(k_int_A, delta_l, l_max=l_max, symbol=symbol), path)


def parse_mscd_phase_file(path_or_str: Union[str, Path]) -> Dict[str, Any]:
    """Parse an MSCD 711 phase-shift file (`ps*.txt`)."""
    lines = [ln.strip() for ln in _read_text(path_or_str).splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Empty MSCD phase file")
    start_scan = 1 if (lines[0].split()[0] == "711" and "datakind" in lines[0].lower()) else 0
    count_idx = -1
    for i in range(start_scan, len(lines)):
        toks = lines[i].split()
        if len(toks) == 2 and toks[0].isdigit() and toks[1].isdigit():
            count_idx = i
            break
    if count_idx < 0:
        raise ValueError("Could not find (n_k, n_l) count line in MSCD phase file")
    n_k, n_l = [int(x) for x in lines[count_idx].split()]
    if n_k <= 0 or n_l <= 0:
        raise ValueError(f"MSCD phase file (n_k, n_l) must be positive, got ({n_k}, {n_l})")
    vals: List[float] = []
    for ln in lines[count_idx + 1 :]:
        if _PURE_NUMERIC_LINE_RE.fullmatch(ln):
            vals.extend(_parse_floats(ln))
    expected = n_k * (1 + n_l)
    if len(vals) < expected:
        raise ValueError(f"MSCD phase file truncated: expected {expected} numbers, got {len(vals)}")
    mat = np.asarray(vals[:expected], dtype=np.float64).reshape(n_k, 1 + n_l)
    k_int = mat[:, 0]
    delta_l = mat[:, 1:].astype(np.complex128)
    return {
        "k_int_A": k_int,
        "energies_int_eV": HBAR2_2ME * (k_int**2),
        "delta_l": delta_l,
        "l_max": n_l - 1,
        "has_radial": False,
    }


def format_mscd_rmat_file(
    k_int_A: Sequence[float],
    rad_plus: Sequence[complex],
    rad_minus: Sequence[complex],
    e_bind_eV: float = 75.0,
    symbol: str = "Cu",
    core_level: str = "3p",
) -> str:
    """Format an MSCD 721 radial matrix file (`rm*.txt`)."""
    k_arr = np.asarray(k_int_A, dtype=np.float64).ravel()
    rp = np.asarray(rad_plus, dtype=np.complex128).ravel()
    rm = np.asarray(rad_minus, dtype=np.complex128).ravel()
    n_k = k_arr.size
    lines = [
        f"   721    10{n_k:6d}     datakind beginning-row linenumbers",
        "----------------------------------------------------------------",
        "MSCD 721 radial matrix file generated by korringa",
        "----------------------------------------------------------------",
        f"        {symbol} {core_level}         Radial matrix data",
        "",
        f"        binding energy = {float(e_bind_eV):8.3f} eV",
        "",
        "            k     R(li+1)    phase(li+1)     R(li-1)    phase(li-1)",
    ]
    for ik in range(n_k):
        lines.append(
            f"{float(k_arr[ik]):13.4f} {abs(rp[ik]):12.5e} {math.atan2(rp[ik].imag, rp[ik].real):11.4f} "
            f"{abs(rm[ik]):12.5e} {math.atan2(rm[ik].imag, rm[ik].real):11.4f}"
        )
    return "\n".join(lines) + "\n"


def write_mscd_rmat_file(
    path: Union[str, Path],
    k_int_A: Sequence[float],
    rad_plus: Sequence[complex],
    rad_minus: Sequence[complex],
    e_bind_eV: float = 75.0,
    symbol: str = "Cu",
    core_level: str = "3p",
) -> str:
    """Write an MSCD 721 radial matrix file."""
    return _write_optional(
        format_mscd_rmat_file(
            k_int_A, rad_plus, rad_minus, e_bind_eV=e_bind_eV, symbol=symbol, core_level=core_level
        ),
        path,
    )


def parse_mscd_rmat_file(path_or_str: Union[str, Path]) -> Dict[str, Any]:
    """Parse an MSCD 721 radial matrix file (`rm*.txt`) for l_c >= 0 (3 or 5 numeric columns)."""
    lines = [ln.strip() for ln in _read_text(path_or_str).splitlines() if ln.strip()]
    e_bind = 0.0
    k_vals: List[float] = []
    rp_vals: List[complex] = []
    rm_vals: List[complex] = []
    seen_header_col = False
    for idx_ln, ln in enumerate(lines):
        low = ln.lower()
        if "binding energy" in low:
            m = re.search(r"=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?)", ln)
            if m:
                e_bind = float(m.group(1).replace("D", "E").replace("d", "e"))
            continue
        if "r(li" in low or "phase(li" in low:
            seen_header_col = True
            continue
        if idx_ln == 0 and (low.startswith("721 ") or low.startswith("721\t") or "datakind" in low):
            continue
        if not _PURE_NUMERIC_LINE_RE.fullmatch(ln):
            continue
        vals = _parse_floats(ln)
        if len(vals) in (3, 5) and (seen_header_col or "datakind" not in low):
            k_vals.append(vals[0])
            rp_vals.append(vals[1] * cmath.exp(1.0j * vals[2]))
            if len(vals) == 5:
                rm_vals.append(vals[3] * cmath.exp(1.0j * vals[4]))
            else:
                rm_vals.append(0.0j)
    return {
        "k_int_A": np.asarray(k_vals, dtype=np.float64),
        "radial_dipole_plus": np.asarray(rp_vals, dtype=np.complex128),
        "radial_dipole_minus": np.asarray(rm_vals, dtype=np.complex128),
        "e_bind_eV": e_bind,
        "has_radial": bool(len(k_vals) > 0),
    }


def generate_mscd_deck(
    cluster: Cluster,
    scan: str = "polar",
    ke_eV: float = 150.0,
    energies_eV: Optional[Sequence[float]] = None,
    theta_deg: Optional[Sequence[float]] = None,
    phi_deg: float = 0.0,
    theta_1d_deg: Optional[Sequence[float]] = None,
    phi_1d_deg: Optional[Sequence[float]] = None,
    ms_order: int = 8,
    ra_order: int = 2,
    imfp_A: Optional[float] = None,
    pol_theta_deg: float = 0.0,
    pol_phi_deg: float = 0.0,
    phase_files: Optional[Sequence[str]] = None,
    rmat_file: Optional[str] = None,
    out_file: str = "mscd_out.txt",
    lattice_A: Optional[float] = None,
    path: Optional[Union[str, Path]] = None,
) -> str:
    """Generate an MSCD v1.37 `741` input deck encoding the exact atomic positions."""
    em_sid = int(cluster.species_ids[cluster.emitter_index])
    em_sp = cluster.species[em_sid]
    k_coef = 0.512331

    if scan == "energy" and energies_eV is not None:
        e_arr = np.asarray(energies_eV, dtype=np.float64)
        k_min = k_coef * math.sqrt(max(float(e_arr[0]), 1.0))
        k_max = k_coef * math.sqrt(max(float(e_arr[-1]), 1.0))
        k_step = (k_max - k_min) / max(e_arr.size - 1, 1)
    else:
        k_min = k_coef * math.sqrt(max(float(ke_eV), 1.0))
        k_max, k_step = k_min, 0.0

    if scan == "polar":
        th = np.asarray([0.0] if theta_deg is None else theta_deg, dtype=np.float64)
        scanmode = 112
        dtmin, dtmax = float(th[0]), float(th[-1])
        dtstep = float(th[1] - th[0]) if th.size > 1 else 0.0
        dpmin, dpmax, dpstep = float(phi_deg), float(phi_deg), 0.0
    elif scan == "stereo":
        th = np.asarray(theta_1d_deg, dtype=np.float64)
        ph = np.asarray(phi_1d_deg, dtype=np.float64)
        scanmode = 112
        dtmin, dtmax, dtstep = float(th[0]), float(th[-1]), float(th[1] - th[0])
        dpmin, dpmax, dpstep = float(ph[0]), float(ph[-1]), float(ph[1] - ph[0])
    elif scan == "energy":
        scanmode = 111
        dtmin = float(theta_deg[0]) if theta_deg is not None else 0.0
        dtmax, dtstep = dtmin, 0.0
        dpmin, dpmax, dpstep = float(phi_deg), float(phi_deg), 0.0
    else:
        raise ValueError(f"Unsupported scan {scan!r}")

    ps_names = list(phase_files) if phase_files else [f"ps{sp.symbol.lower()}.txt" for sp in cluster.species]
    rm_name = rmat_file or f"rm{em_sp.symbol.lower()}{cluster.emitter.core_level}.txt"
    if imfp_A is not None:
        val_m, bg_m, dens_m, mw_m = 0.0001, float(imfp_A), 1.0, 1.0
    else:
        val_m, bg_m, dens_m, mw_m = em_sp.n_valence, em_sp.bandgap_eV, em_sp.density_g_cm3, em_sp.mass_amu

    lat_ref = float(cluster.metadata.get("a_A", 3.62) if lattice_A is None else lattice_A)
    if lat_ref <= 1.01:
        lat_ref = 3.62

    order = np.argsort(-cluster.positions[:, 2])
    lines = [
        "    741    10    91     datakind begining-row linenumbers",
        "----------------------------------------------------------------",
        "MSCD input file generated by korringa",
        "----------------------------------------------------------------",
        "",
        f"     {em_sp.symbol}    korringa cluster",
        "",
        'un      "korringa"    user name',
        f"sn      {em_sp.symbol}    system name",
    ]
    for i, fn in enumerate(ps_names):
        lines.append(f"ps{i + 1:02d}    {fn}    phase shift file")
    if cluster.emitter.l_core > 0:
        lines.append(f"rm      {rm_name}    radial matrix file")
    lines.extend(
        [
            f"pe      {out_file}    output file",
            "",
            f"{scanmode}    0       0.0     scanmode,dispmode,ftolerance",
            "",
            f"{cluster.emitter.l_core}   {cluster.l_max}   {int(ms_order)}   {int(ra_order)}   linitial,lnum,msorder,raorder",
            f"{cluster.n_atoms}   0   0   0   layers,finals,fitmath,trymax",
            f"{k_min:.4f}   {k_max:.4f}   {k_step:.5f}   kmin,kmax,kstep",
            f"{dtmin:.3f}   {dtmax:.3f}   {dtstep:.4f}   dthetamin,dthetamax,dthetastep",
            f"{dpmin:.3f}   {dpmax:.3f}   {dpstep:.4f}   dphimin,dphimax,dphistep",
            f"{float(pol_theta_deg):.2f}   {float(pol_phi_deg):.2f}   1   ltheta,lphi,beampol",
            "0.0   0.0   0.0   mtheta,mphi,acceptang",
            f"0.0000   49.0000   {lat_ref:.4f}   radius,depth,lattice",
            f"{val_m:.5f}   {bg_m:.4f}   {dens_m:.4f}   {mw_m:.3f}   valence,bandgap,density,mweight",
            " ".join(f"{sp.mass_amu:.3f}" for sp in cluster.species[:4]) + "   effective weights",
            " ".join("0.0" for _ in cluster.species[:4]) + "   magnetization",
            f"{cluster.V0_eV:.3f}   {em_sp.debye_temp_K:.2f}   {cluster.temperature_K:.2f}   0.01   vinner,tdebye,tsample,pathcut",
            "0.0   0.0   0.0   fit try",
            "",
        ]
    )

    prev_z = cluster.z_surf
    for idx_l, atom_i in enumerate(order):
        x, y, z = cluster.positions[atom_i]
        kind = int(cluster.species_ids[atom_i]) + 1
        is_em = 1 if int(atom_i) == cluster.emitter_index else 0
        rho = math.hypot(x, y) / lat_ref
        ang = math.degrees(math.atan2(y, x)) % 360.0
        dz = max(0.0, (prev_z - z) / lat_ref)
        prev_z = z
        lines.extend(
            [
                f"{idx_l + 1}   {kind}   {is_em}   0   layer,kind,emitter,lineatom",
                "0   0   0   0   latoms",
                "1.0   0.0   unita",
                "1.0   90.0  unitb",
                f"{rho:.7f}   {ang:.4f}   origin",
                f"{dz:.7f}   spacing",
                "0.0   0.0   0.0   fit",
                "",
            ]
        )

    return _write_optional("\n".join(lines) + "\n", path)


def parse_mscd_deck(path_or_str: Union[str, Path]) -> Dict[str, Any]:
    """Parse an MSCD `741` input deck into structured metadata & layer parameters."""
    lines = _read_text(path_or_str).splitlines()
    hdr_toks = lines[0].split()
    datakind = int(hdr_toks[0])
    parsed: Dict[str, Any] = {"datakind": datakind, "phase_files": []}
    for ln in lines:
        toks = ln.split()
        if not toks:
            continue
        key = toks[0].lower()
        if key.startswith("ps") and len(toks) >= 2:
            parsed["phase_files"].append(toks[1])
        elif key == "rm" and len(toks) >= 2:
            parsed["rmat_file"] = toks[1]
        elif key == "pe" and len(toks) >= 2:
            parsed["out_file"] = toks[1]
        elif "scanmode" in ln:
            parsed["scanmode"] = int(toks[0])
        elif "linitial" in ln:
            parsed["linitial"] = int(toks[0])
            parsed["lnum"] = int(toks[1])
            parsed["msorder"] = int(toks[2])
            parsed["raorder"] = int(toks[3])
        elif "layers," in ln:
            parsed["layers"] = int(toks[0])
        elif "kmin," in ln:
            parsed["kmin"], parsed["kmax"], parsed["kstep"] = float(toks[0]), float(toks[1]), float(toks[2])
        elif "dthetamin" in ln:
            parsed["dthetamin"], parsed["dthetamax"], parsed["dthetastep"] = (
                float(toks[0]),
                float(toks[1]),
                float(toks[2]),
            )
        elif "dphimin" in ln:
            parsed["dphimin"], parsed["dphimax"], parsed["dphistep"] = (
                float(toks[0]),
                float(toks[1]),
                float(toks[2]),
            )
        elif "ltheta" in ln:
            parsed["ltheta"], parsed["lphi"], parsed["beampol"] = (
                float(toks[0]),
                float(toks[1]),
                int(float(toks[2])),
            )
        elif "radius,depth" in ln:
            parsed["radius"], parsed["depth"], parsed["lattice"] = (
                float(toks[0]),
                float(toks[1]),
                float(toks[2]),
            )
        elif "fit try" in ln.lower():
            continue
        elif "vinner" in ln and "pathcut" in ln:
            parsed["vinner"], parsed["tdebye"], parsed["tsample"], parsed["pathcut"] = (
                float(toks[0]),
                float(toks[1]),
                float(toks[2]),
                float(toks[3]),
            )
    return parsed


def parse_mscd_output(path_or_str: Union[str, Path]) -> Dict[str, Any]:
    """Parse an MSCD photoemission output (`pe*.txt`, `mscd_out.txt`) or experimental (`ex*.txt`) file."""
    lines = _read_text(path_or_str).splitlines()
    datakind = int(lines[0].split()[0]) if lines and lines[0].split() else 0
    curves: List[Dict[str, Any]] = []
    current_meta: Dict[str, Any] = {}
    current_rows: List[List[float]] = []
    r_a: Optional[float] = None
    r_b: Optional[float] = None

    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if "r-factora" in s.lower():
            m_a = re.search(r"r-factora\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", s, re.I)
            m_b = re.search(r"r-factorb\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", s, re.I)
            if m_a:
                r_a = float(m_a.group(1))
            if m_b:
                r_b = float(m_b.group(1))
            continue
        if "----" in s and len(s.split()) >= 6:
            if current_rows:
                arr = np.asarray(current_rows, dtype=np.float64)
                curves.append({**current_meta, "data": arr})
                current_rows = []
            toks = s.split()
            try:
                current_meta = {
                    "curve": int(toks[0]),
                    "npoint": int(toks[1]),
                    "theta_deg": float(toks[2]),
                    "phi_deg": float(toks[3]),
                }
            except ValueError:
                current_meta = {}
            continue
        if "----" in s or "ncurve" in s.lower():
            continue
        toks = s.split()
        if len(toks) in (4, 5):
            try:
                vals = [float(t) for t in toks]
                current_rows.append(vals)
            except ValueError:
                pass

    if current_rows:
        curves.append({**current_meta, "data": np.asarray(current_rows, dtype=np.float64)})

    if not curves:
        raise ValueError("No numeric scan curves found in MSCD output")

    all_arr = np.vstack([c["data"] for c in curves])
    out: Dict[str, Any] = {
        "datakind": datakind,
        "coord": all_arr[:, 0],
        "intensity": all_arr[:, 1],
        "background": all_arr[:, 2],
        "chi": all_arr[:, 3],
        "curves": curves,
        "r_factor_a": r_a,
        "r_factor_b": r_b,
    }
    if all_arr.shape[1] >= 5:
        out["chi_exp"] = all_arr[:, 4]
    return out


# =============================================================================
# 4. External Phase-Shift & T-Matrix Bridge -> korringa::PhaseShiftTable C-API Dict
# =============================================================================


def tmatrix_to_delta_l(t_l: Any, convention: str = "kkr") -> np.ndarray:
    """Convert dimensionless partial-wave t-matrices into complex phase shifts delta_l.

    Conventions:
      - ``"kkr"`` / ``"korringa"``: ``t_l = 0.5 * (exp(2i*delta_l) - 1)``
      - ``"edac"`` / ``"msspec"``: ``t_l = sin(delta_l) * exp(i*delta_l) = -i * t_l^KKR``
      - ``"phagen"`` / ``"phagen_conj"``: ``t_l = conj(t_l^MsSpec)``
    """
    conv = str(convention).strip().lower().replace("-", "_")
    t_arr = np.asarray(t_l, dtype=np.complex128)
    if not np.all(np.isfinite(t_arr)):
        raise ValueError("t_matrix contains non-finite (NaN/Inf) entries")
    if conv in ("kkr", "korringa"):
        s_mat = 1.0 + 2.0 * t_arr
    elif conv in ("edac", "msspec"):
        s_mat = 1.0 + 2.0j * t_arr
    elif conv in ("phagen", "phagen_conj"):
        s_mat = 1.0 + 2.0j * np.conj(t_arr)
    else:
        raise ValueError(
            f"Unknown t-matrix convention {convention!r}; expected 'kkr', 'edac', 'msspec', or 'phagen'"
        )

    if not np.all(np.isfinite(s_mat)):
        raise ValueError("S-matrix contains non-finite (NaN/Inf) entries")
    valid = np.abs(s_mat) > 1e-15
    delta = np.zeros_like(t_arr, dtype=np.complex128)
    delta[valid] = -0.5j * np.log(s_mat[valid])
    return delta


def delta_l_to_tmatrix(delta_l: Any, convention: str = "kkr") -> np.ndarray:
    """Convert complex phase shifts delta_l into dimensionless partial-wave t-matrices."""
    conv = str(convention).strip().lower().replace("-", "_")
    dl = np.asarray(delta_l, dtype=np.complex128)
    t_kkr = 0.5 * (np.exp(2.0j * dl) - 1.0)
    if conv in ("kkr", "korringa"):
        return t_kkr
    if conv in ("edac", "msspec"):
        return -1.0j * t_kkr
    if conv in ("phagen", "phagen_conj"):
        return np.conj(-1.0j * t_kkr)
    raise ValueError(
        f"Unknown t-matrix convention {convention!r}; expected 'kkr', 'edac', 'msspec', or 'phagen'"
    )


def _interp_delta_l_on_k(
    k_src: np.ndarray,
    delta_l: np.ndarray,
    k_dst: np.ndarray,
) -> np.ndarray:
    """Interpolate ``delta_l`` (shape ``(n_e, ...)``) along ``k_src`` onto ``k_dst``."""
    ks = np.asarray(k_src, dtype=np.float64).ravel()
    kd = np.asarray(k_dst, dtype=np.float64).ravel()
    dl = np.asarray(delta_l, dtype=np.complex128)
    if ks.size == 0 or kd.size == 0:
        return np.zeros((kd.size,) + dl.shape[1:], dtype=np.complex128)
    if ks.size == 1:
        if kd.size == 1 and math.isclose(float(ks[0]), float(kd[0]), rel_tol=1e-9, abs_tol=1e-8):
            return dl.copy()
        raise ValueError(
            f"Cannot interpolate single-energy phase-shift table (k_src={ks[0]:.6g} A^-1) "
            f"onto non-matching target wavevector grid (n_dst={kd.size}, first={kd[0]:.6g} A^-1)."
        )
    if ks.size == kd.size and np.allclose(ks, kd, atol=1e-10, rtol=1e-9):
        return dl.copy()

    order = np.argsort(ks)
    ks_s = ks[order]
    dl_s = dl[order]
    re_unwrapped = 0.5 * np.unwrap(2.0 * np.real(dl_s), axis=0)
    im_raw = np.imag(dl_s)

    flat_re = re_unwrapped.reshape(ks_s.size, -1)
    flat_im = im_raw.reshape(ks_s.size, -1)
    n_cols = flat_re.shape[1]
    out_flat = np.empty((kd.size, n_cols), dtype=np.complex128)
    for j in range(n_cols):
        rj = np.interp(kd, ks_s, flat_re[:, j])
        ij = np.interp(kd, ks_s, flat_im[:, j])
        out_flat[:, j] = rj + 1.0j * ij
    return out_flat.reshape((kd.size,) + dl.shape[1:])


def _interp_rmat_on_k(
    k_src: np.ndarray,
    rad_arr: np.ndarray,
    k_dst: np.ndarray,
) -> np.ndarray:
    """Interpolate complex radial dipole integrals ``R(k)`` in magnitude & unwrapped phase."""
    ks = np.asarray(k_src, dtype=np.float64).ravel()
    kd = np.asarray(k_dst, dtype=np.float64).ravel()
    ra = np.asarray(rad_arr, dtype=np.complex128).ravel()
    if ks.size == 0 or ra.size == 0 or kd.size == 0:
        return np.zeros(kd.size, dtype=np.complex128)
    if ra.size == 1 or ks.size == 1:
        return np.full(kd.size, ra[0], dtype=np.complex128)
    if ks.size == kd.size and np.allclose(ks, kd, atol=1e-10, rtol=1e-9):
        return ra.copy()

    order = np.argsort(ks)
    ks_s = ks[order]
    ra_s = ra[order[: ks.size]]
    if np.all(np.abs(ra_s) <= 1e-30):
        return np.zeros(kd.size, dtype=np.complex128)
    amp = np.abs(ra_s)
    phase = np.unwrap(np.angle(ra_s))
    amp_d = np.interp(kd, ks_s, amp)
    ph_d = np.interp(kd, ks_s, phase)
    return amp_d * np.exp(1.0j * ph_d)


def to_korringa_phase_table(
    parsed: Dict[str, Any],
    cluster: Optional[Cluster] = None,
    rmat: Optional[Dict[str, Any]] = None,
    v0_eV: Optional[float] = None,
    imfp_A: Optional[Union[float, Sequence[float], np.ndarray]] = None,
    v_mt0_eV: float = 0.0,
    target_energies_ext_eV: Optional[Union[Sequence[float], np.ndarray]] = None,
    l_max: Optional[int] = None,
    tmatrix_symmetry: Optional[Union[int, str]] = None,
) -> Dict[str, Any]:
    """Normalize parsed PHAGEN / EDAC / MSCD phase shifts into `korringa::PhaseShiftTable` dict."""
    v0 = float(
        cluster.V0_eV if (v0_eV is None and cluster is not None) else (10.0 if v0_eV is None else v0_eV)
    )
    if "energies_ext_eV" in parsed:
        e_ext_src = np.asarray(parsed["energies_ext_eV"], dtype=np.float64).ravel()
    elif "energies_int_eV" in parsed:
        e_ext_src = np.asarray(parsed["energies_int_eV"], dtype=np.float64).ravel() - v0
    elif "energies_eV" in parsed:
        e_ext_src = np.asarray(parsed["energies_eV"], dtype=np.float64).ravel()
    elif "k_int_A" in parsed:
        k_tmp = np.asarray(parsed["k_int_A"], dtype=np.float64).ravel()
        e_ext_src = HBAR2_2ME * (k_tmp**2) - v0
    else:
        raise ValueError("Parsed phase dictionary has neither 'energies_ext_eV' nor 'energies_int_eV'")

    dl = np.asarray(parsed["delta_l"], dtype=np.complex128)
    n_atoms = cluster.n_atoms if cluster is not None else (dl.shape[1] if dl.ndim == 3 else 1)
    explicit_a2t = parsed.get("atom_to_type")
    if explicit_a2t is not None:
        atom_to_type = np.asarray(explicit_a2t, dtype=np.int32).ravel()
        if dl.ndim == 2:
            dl = dl[:, None, :].copy()
    elif dl.ndim == 2:
        # Single-species table (n_e, l_max+1) -> keep compact (n_e, 1, n_l)
        dl = dl[:, None, :].copy()
        atom_to_type = np.zeros(n_atoms, dtype=np.int32)
    elif dl.ndim == 3:
        if dl.shape[1] == 1:
            atom_to_type = np.zeros(n_atoms, dtype=np.int32)
        elif dl.shape[1] == 2 and parsed.get("kind") == "regular2":
            # EDAC regular2 stores [bulk_channel, emitter_channel] -> assign channel 1 to emitter
            em_idx = cluster.emitter_index if cluster is not None else 0
            atom_to_type = np.zeros(n_atoms, dtype=np.int32)
            atom_to_type[em_idx] = 1
        elif (
            cluster is not None
            and dl.shape[1] == len(cluster.species)
            and (
                dl.shape[1] != n_atoms
                or all(
                    np.allclose(dl[:, a, :], dl[:, cluster.species_ids[a], :], atol=1e-12, rtol=1e-12)
                    for a in range(n_atoms)
                )
            )
        ):
            atom_to_type = np.asarray(cluster.species_ids, dtype=np.int32)
        elif dl.shape[1] == n_atoms:
            # Per-atom delta_l table (e.g. heterogeneous same-element dimer): assign per-atom type ids
            atom_to_type = np.arange(n_atoms, dtype=np.int32)
        else:
            atom_to_type = np.arange(n_atoms, dtype=np.int32) % dl.shape[1]
    else:
        raise ValueError(f"Expected 2D or 3D delta_l, got shape {dl.shape}")

    if "k_int_A" in parsed:
        k_src = np.asarray(parsed["k_int_A"], dtype=np.float64).ravel()
    elif "k_tilde" in parsed:
        k_src = np.real(np.asarray(parsed["k_tilde"], dtype=np.complex128).ravel())
    else:
        k_src = np.sqrt(np.maximum(e_ext_src + v0, 1e-4) / HBAR2_2ME)

    has_radial = bool(parsed.get("has_radial", True))
    if rmat is not None:
        if "has_radial" in rmat:
            has_radial = bool(rmat["has_radial"])
        elif "radial_dipole_plus" in rmat or "radial_dipole_minus" in rmat:
            has_radial = True

    exact_slice_idx: Optional[List[int]] = None
    if target_energies_ext_eV is not None:
        e_tgt = np.asarray(target_energies_ext_eV, dtype=np.float64).ravel()
        if e_ext_src.size > 0 and e_tgt.size > 0:
            matched: List[int] = []
            for ev in e_tgt:
                diffs = np.abs(e_ext_src - ev)
                j = int(np.argmin(diffs))
                if diffs[j] <= 1e-8 * max(1.0, abs(float(ev))):
                    matched.append(j)
                else:
                    matched = []
                    break
            if len(matched) == e_tgt.size:
                exact_slice_idx = matched
            elif e_ext_src.size == 1:
                raise ValueError(
                    f"Single-energy phase-shift table (E={e_ext_src[0]:.6g} eV) does not match "
                    f"requested target_energies_ext_eV={e_tgt.tolist()}."
                )

    if exact_slice_idx is not None:
        e_ext = e_ext_src[exact_slice_idx]
        k_dst = k_src[exact_slice_idx]
        dl = dl[exact_slice_idx]
    elif target_energies_ext_eV is not None:
        e_ext = np.asarray(target_energies_ext_eV, dtype=np.float64).ravel()
        k_dst = np.sqrt(np.maximum(e_ext + v0, 1e-4) / HBAR2_2ME)
        dl = _interp_delta_l_on_k(k_src, dl, k_dst)
    else:
        e_ext = e_ext_src
        k_dst = k_src

    if l_max is not None:
        n_l_target = int(l_max) + 1
        if n_l_target <= 0:
            raise ValueError(f"l_max must be >= 0, got {l_max}")
        n_l_cur = dl.shape[-1]
        if n_l_cur > n_l_target:
            dl = dl[..., :n_l_target].copy()
        elif n_l_cur < n_l_target:
            pad_w = ((0, 0), (0, 0), (0, n_l_target - n_l_cur))
            dl = np.pad(dl, pad_w, mode="constant")

    n_e = e_ext.size
    if v0_eV is None and "v0_per_energy_eV" in parsed:
        v0_src = np.asarray(parsed["v0_per_energy_eV"], dtype=np.float64).ravel()
        if exact_slice_idx is not None and v0_src.size > max(exact_slice_idx):
            v0_per_energy = v0_src[exact_slice_idx]
        elif target_energies_ext_eV is None and v0_src.size == n_e:
            v0_per_energy = v0_src
        elif v0_src.size == 1:
            v0_per_energy = np.full(n_e, float(v0_src[0]), dtype=np.float64)
        elif v0_src.size == k_src.size and k_src.size > 1:
            ord_k = np.argsort(k_src)
            v0_per_energy = np.interp(k_dst, k_src[ord_k], v0_src[ord_k])
        else:
            raise ValueError(f"v0_per_energy_eV length {v0_src.size} does not match energies length {n_e}")
        v0_out = float(v0_per_energy[0]) if v0_per_energy.size > 0 else v0
    else:
        v0_per_energy = np.full(n_e, v0, dtype=np.float64)
        v0_out = v0

    if (
        "imfp_A" in parsed
        and imfp_A is None
        and (target_energies_ext_eV is None or exact_slice_idx is not None)
    ):
        imfp_src = np.asarray(parsed["imfp_A"], dtype=np.float64).ravel()
        imfp_arr = imfp_src[exact_slice_idx] if exact_slice_idx is not None else imfp_src
    elif imfp_A is None:
        if "imfp_A" in parsed and np.asarray(parsed["imfp_A"]).size == k_src.size and k_src.size > 1:
            imfp_src = np.asarray(parsed["imfp_A"], dtype=np.float64).ravel()
            imfp_arr = np.interp(k_dst, np.sort(k_src), imfp_src[np.argsort(k_src)])
        elif cluster is not None:
            imfp_arr = np.asarray(
                [_species_imfp_A(cluster, float(max(e, 10.0))) for e in e_ext], dtype=np.float64
            )
        else:
            imfp_arr = np.asarray([tpp2m_imfp_A(float(max(e, 10.0))) for e in e_ext], dtype=np.float64)
    else:
        imfp_arr = np.broadcast_to(np.asarray(imfp_A, dtype=np.float64), (n_e,)).copy()

    if (
        "k_tilde" in parsed
        and (target_energies_ext_eV is None or exact_slice_idx is not None)
        and imfp_A is None
        and v0_eV is None
    ):
        kt_src = np.asarray(parsed["k_tilde"], dtype=np.complex128).ravel()
        k_tilde = kt_src[exact_slice_idx] if exact_slice_idx is not None else kt_src
    elif v0_eV is not None:
        # Caller explicitly overrode v0_eV: keep Re(k_tilde) locked to E_ext + v0_eV.
        k_re_eff = np.sqrt(np.maximum(e_ext + v0, 1e-4) / HBAR2_2ME)
        if (
            "k_tilde" in parsed
            and (target_energies_ext_eV is None or exact_slice_idx is not None)
            and imfp_A is None
        ):
            kt_src = np.asarray(parsed["k_tilde"], dtype=np.complex128).ravel()
            kt_sel = kt_src[exact_slice_idx] if exact_slice_idx is not None else kt_src
            k_tilde = k_re_eff + 1.0j * np.imag(kt_sel)
        else:
            k_tilde = k_re_eff + 1.0j / (2.0 * np.maximum(imfp_arr, 1e-6))
    else:
        k_tilde = k_dst + 1.0j / (2.0 * np.maximum(imfp_arr, 1e-6))

    rm_src = rmat if rmat is not None else parsed
    default_plus = np.ones(n_e, dtype=np.complex128) if has_radial else np.zeros(n_e, dtype=np.complex128)
    rad_minus_raw = np.asarray(
        rm_src.get("radial_dipole_minus", np.zeros(n_e, dtype=np.complex128)),
        dtype=np.complex128,
    ).ravel()
    rad_plus_raw = np.asarray(
        rm_src.get("radial_dipole_plus", default_plus),
        dtype=np.complex128,
    ).ravel()
    if exact_slice_idx is not None:
        if rad_minus_raw.size == e_ext_src.size:
            rad_minus_raw = rad_minus_raw[exact_slice_idx]
        if rad_plus_raw.size == e_ext_src.size:
            rad_plus_raw = rad_plus_raw[exact_slice_idx]

    k_rm: Optional[np.ndarray] = None
    if exact_slice_idx is None:
        if "k_int_A" in rm_src:
            k_rm = np.asarray(rm_src["k_int_A"], dtype=np.float64).ravel()
        elif "energies_int_eV" in rm_src:
            k_rm = np.sqrt(
                np.maximum(np.asarray(rm_src["energies_int_eV"], dtype=np.float64).ravel(), 1e-4) / HBAR2_2ME
            )
        elif "energies_ext_eV" in rm_src:
            k_rm = np.sqrt(
                np.maximum(np.asarray(rm_src["energies_ext_eV"], dtype=np.float64).ravel() + v0_out, 1e-4)
                / HBAR2_2ME
            )

    if k_rm is not None and k_rm.size >= 1 and (rad_plus_raw.size == k_rm.size or rad_plus_raw.size == 1):
        rad_plus = _interp_rmat_on_k(k_rm, rad_plus_raw, k_dst)
        rad_minus = _interp_rmat_on_k(k_rm, rad_minus_raw, k_dst)
    else:
        rad_minus = (
            rad_minus_raw
            if rad_minus_raw.size == n_e
            else np.broadcast_to(rad_minus_raw[:1] if rad_minus_raw.size else np.zeros(1), (n_e,)).copy()
        )
        rad_plus = (
            rad_plus_raw
            if rad_plus_raw.size == n_e
            else np.broadcast_to(rad_plus_raw[:1] if rad_plus_raw.size else default_plus[:1], (n_e,)).copy()
        )

    meta_dict = (
        dict(parsed["metadata"]) if ("metadata" in parsed and isinstance(parsed["metadata"], dict)) else {}
    )
    sym_raw = (
        tmatrix_symmetry
        if tmatrix_symmetry is not None
        else parsed.get("tmatrix_symmetry", meta_dict.get("tmatrix_symmetry"))
    )
    eff_tmat_sym = _normalize_tmatrix_symmetry(sym_raw, default=TMATRIX_SYMMETRY_AUTO)

    out_table: Dict[str, Any] = {
        "energies_ext_eV": np.ascontiguousarray(e_ext, dtype=np.float64),
        "v0_per_energy_eV": np.ascontiguousarray(v0_per_energy, dtype=np.float64),
        "k_tilde": np.ascontiguousarray(k_tilde, dtype=np.complex128),
        "imfp_A": np.ascontiguousarray(imfp_arr, dtype=np.float64),
        "delta_l": np.ascontiguousarray(dl, dtype=np.complex128),
        "radial_dipole_minus": np.ascontiguousarray(rad_minus, dtype=np.complex128),
        "radial_dipole_plus": np.ascontiguousarray(rad_plus, dtype=np.complex128),
        "v_mt0_eV": float(parsed.get("v_mt0_eV", v_mt0_eV)),
        "v0_eV": v0_out,
        "atom_to_type": np.ascontiguousarray(atom_to_type, dtype=np.int32),
        "l_max": int(dl.shape[-1] - 1),
        "has_radial": bool(has_radial),
        "tmatrix_symmetry": int(eff_tmat_sym),
    }
    if "metadata" in parsed and isinstance(parsed["metadata"], dict):
        out_table["metadata"] = meta_dict
    return out_table


def build_phase_table_from_tmatrix(
    t_l: Any,
    energies_ext_eV: Sequence[float],
    cluster: Optional[Cluster] = None,
    convention: str = "kkr",
    rad_plus: Optional[Any] = None,
    rad_minus: Optional[Any] = None,
    v0_eV: Optional[float] = None,
    imfp_A: Optional[Union[float, Sequence[float]]] = None,
    atom_to_type: Optional[Sequence[int]] = None,
    l_max: Optional[int] = None,
    v_mt0_eV: float = 0.0,
) -> Dict[str, Any]:
    """Build a `korringa` PhaseShiftTable directly from complex partial-wave t-matrices."""
    e_ext = np.asarray(energies_ext_eV, dtype=np.float64).ravel()
    dl = tmatrix_to_delta_l(t_l, convention=convention)
    if dl.ndim == 1:
        dl = np.repeat(dl[None, None, :], e_ext.size, axis=0)
    elif dl.ndim == 2:
        dl = dl[:, None, :]
    elif dl.ndim != 3:
        raise ValueError(f"Expected 1D, 2D, or 3D t_l array, got shape {dl.shape}")

    parsed: Dict[str, Any] = {
        "energies_ext_eV": e_ext,
        "delta_l": dl,
        "v_mt0_eV": float(v_mt0_eV),
    }
    if atom_to_type is not None:
        parsed["atom_to_type"] = np.asarray(atom_to_type, dtype=np.int32).ravel()
    if rad_plus is not None:
        parsed["radial_dipole_plus"] = np.asarray(rad_plus, dtype=np.complex128).ravel()
    if rad_minus is not None:
        parsed["radial_dipole_minus"] = np.asarray(rad_minus, dtype=np.complex128).ravel()
    return to_korringa_phase_table(
        parsed, cluster=cluster, v0_eV=v0_eV, imfp_A=imfp_A, v_mt0_eV=v_mt0_eV, l_max=l_max
    )


def _resolve_species_file_list(
    phase_files: Union[str, Path, Sequence[Union[str, Path]], Dict[Union[str, int], Union[str, Path]]],
    cluster: Optional[Cluster],
) -> List[Union[str, Path]]:
    """Resolve single path, species-keyed dict, or ordered sequence into an ordered list."""
    if isinstance(phase_files, (str, Path)):
        return [phase_files]
    if isinstance(phase_files, dict):
        if cluster is None:
            return list(phase_files.values())
        resolved: List[Union[str, Path]] = []
        for sp in cluster.species:
            if sp.symbol in phase_files:
                resolved.append(phase_files[sp.symbol])
            elif sp.z_atomic in phase_files:
                resolved.append(phase_files[sp.z_atomic])
            elif sp.symbol.lower() in phase_files:
                resolved.append(phase_files[sp.symbol.lower()])
            else:
                raise KeyError(f"No phase file provided for species {sp.symbol} (Z={sp.z_atomic})")
        return resolved
    return list(phase_files)


def load_mscd_scattering_inputs(
    phase_files: Union[str, Path, Sequence[Union[str, Path]], Dict[Union[str, int], Union[str, Path]]],
    rmat_file: Optional[Union[str, Path]] = None,
    energies_ext_eV: Optional[Sequence[float]] = None,
    cluster: Optional[Cluster] = None,
    v0_eV: Optional[float] = None,
    imfp_A: Optional[Union[float, Sequence[float]]] = None,
    l_max: Optional[int] = None,
    tmatrix_symmetry: Optional[Union[int, str]] = None,
) -> Dict[str, Any]:
    """Load MSCD 711 phase files + optional 721 rmat file into a `korringa` PhaseShiftTable."""
    v0 = float(
        cluster.V0_eV if (v0_eV is None and cluster is not None) else (10.0 if v0_eV is None else v0_eV)
    )
    paths = _resolve_species_file_list(phase_files, cluster)
    parsed_list = [parse_mscd_phase_file(p) for p in paths]
    if not parsed_list:
        raise ValueError("No MSCD phase files supplied")

    if energies_ext_eV is not None:
        e_ext = np.asarray(energies_ext_eV, dtype=np.float64).ravel()
        k_dst = np.sqrt(np.maximum(e_ext + v0, 1e-4) / HBAR2_2ME)
    else:
        k_dst = np.asarray(parsed_list[0]["k_int_A"], dtype=np.float64).ravel()
        e_ext = HBAR2_2ME * (k_dst**2) - v0

    max_l = max(int(p["l_max"]) for p in parsed_list)
    n_l = max_l + 1
    dl_stack = np.zeros((k_dst.size, len(parsed_list), n_l), dtype=np.complex128)
    for sid, p in enumerate(parsed_list):
        dl_s = _interp_delta_l_on_k(p["k_int_A"], p["delta_l"], k_dst)
        dl_stack[:, sid, : dl_s.shape[-1]] = dl_s

    rm_parsed = parse_mscd_rmat_file(rmat_file) if rmat_file is not None else None
    eff_sym = _normalize_tmatrix_symmetry(tmatrix_symmetry, default=TMATRIX_SYMMETRY_RECIPROCAL_ORBITAL)
    merged = {
        "energies_ext_eV": e_ext,
        "k_int_A": k_dst,
        "delta_l": dl_stack,
        "l_max": max_l,
        "has_radial": bool(rm_parsed is not None and rm_parsed.get("has_radial", False)),
        "tmatrix_symmetry": eff_sym,
    }
    return to_korringa_phase_table(
        merged,
        cluster=cluster,
        rmat=rm_parsed,
        v0_eV=v0,
        imfp_A=imfp_A,
        l_max=l_max,
        tmatrix_symmetry=eff_sym,
    )


def load_edac_scattering_inputs(
    phase_files: Union[str, Path, Sequence[Union[str, Path]], Dict[Union[str, int], Union[str, Path]]],
    rmat_file: Optional[Union[str, Path]] = None,
    rad_plus: Optional[Any] = None,
    rad_minus: Optional[Any] = None,
    energies_ext_eV: Optional[Union[Sequence[float], np.ndarray]] = None,
    cluster: Optional[Cluster] = None,
    v0_eV: Optional[float] = None,
    imfp_A: Optional[Union[float, Sequence[float], np.ndarray]] = None,
    l_max: Optional[int] = None,
    energies_are_internal: bool = True,
    tmatrix_symmetry: Optional[Union[int, str]] = None,
) -> Dict[str, Any]:
    """Load EDAC `scatterer` phase files + optional `rmat` into a `korringa` PhaseShiftTable."""
    v0 = float(
        cluster.V0_eV if (v0_eV is None and cluster is not None) else (10.0 if v0_eV is None else v0_eV)
    )
    paths = _resolve_species_file_list(phase_files, cluster)
    parsed_list = [parse_edac_phase_file(p) for p in paths]
    if not parsed_list:
        raise ValueError("No EDAC phase files supplied")

    def _p_e_ext(p_dict: Dict[str, Any]) -> np.ndarray:
        vals = np.asarray(p_dict["energies_ext_eV"], dtype=np.float64).ravel()
        return (vals - v0) if energies_are_internal else vals

    e_src0 = _p_e_ext(parsed_list[0])
    if energies_ext_eV is not None:
        e_ext = np.asarray(energies_ext_eV, dtype=np.float64).ravel()
    else:
        e_ext = e_src0
    k_dst = np.sqrt(np.maximum(e_ext + v0, 1e-4) / HBAR2_2ME)

    # EDAC multi-channel spin-orbit/magnetic phases average over channels unless regular2 is passed
    single_reg2 = len(parsed_list) == 1 and parsed_list[0].get("kind") == "regular2"
    max_l = max(int(p["l_max"]) for p in parsed_list)
    n_l = max_l + 1

    if single_reg2:
        p0 = parsed_list[0]
        k_src0 = np.sqrt(np.maximum(_p_e_ext(p0) + v0, 1e-4) / HBAR2_2ME)
        dl_stack = _interp_delta_l_on_k(k_src0, p0["delta_l"], k_dst)
        merged: Dict[str, Any] = {
            "energies_ext_eV": e_ext,
            "k_int_A": k_dst,
            "delta_l": dl_stack,
            "kind": "regular2",
            "l_max": max_l,
        }
    else:
        dl_stack = np.zeros((k_dst.size, len(parsed_list), n_l), dtype=np.complex128)
        for sid, p in enumerate(parsed_list):
            k_src = np.sqrt(np.maximum(_p_e_ext(p) + v0, 1e-4) / HBAR2_2ME)
            dl_ch0 = np.asarray(p["delta_l"], dtype=np.complex128)[:, 0, :]
            dl_s = _interp_delta_l_on_k(k_src, dl_ch0, k_dst)
            dl_stack[:, sid, : dl_s.shape[-1]] = dl_s
        merged = {
            "energies_ext_eV": e_ext,
            "k_int_A": k_dst,
            "delta_l": dl_stack,
            "l_max": max_l,
        }

    rm_parsed: Optional[Dict[str, Any]] = None
    if rmat_file is not None:
        rm_raw = parse_edac_rmat_file(rmat_file)
        rm_e_vals = np.asarray(rm_raw["energies_ext_eV"], dtype=np.float64).ravel()
        rm_e_ext = (rm_e_vals - v0) if energies_are_internal else rm_e_vals
        rm_parsed = {
            "energies_ext_eV": rm_e_ext,
            "k_int_A": np.sqrt(np.maximum(rm_e_ext + v0, 1e-4) / HBAR2_2ME),
            "radial_dipole_plus": rm_raw["radial_dipole_plus"],
            "radial_dipole_minus": rm_raw["radial_dipole_minus"],
            "has_radial": True,
        }
    elif rad_plus is not None or rad_minus is not None:
        rm_parsed = {
            "energies_ext_eV": e_ext,
            "k_int_A": k_dst,
            "has_radial": True,
        }
        if rad_plus is not None:
            rm_parsed["radial_dipole_plus"] = np.asarray(rad_plus, dtype=np.complex128).ravel()
        if rad_minus is not None:
            rm_parsed["radial_dipole_minus"] = np.asarray(rad_minus, dtype=np.complex128).ravel()

    merged["has_radial"] = rm_parsed is not None
    default_sym = (
        TMATRIX_SYMMETRY_RECIPROCAL_ORBITAL
        if all(p.get("kind", "regular") in ("regular", "regular2") for p in parsed_list)
        else TMATRIX_SYMMETRY_AUTO
    )
    eff_sym = _normalize_tmatrix_symmetry(tmatrix_symmetry, default=default_sym)
    merged["tmatrix_symmetry"] = eff_sym

    return to_korringa_phase_table(
        merged,
        cluster=cluster,
        rmat=rm_parsed,
        v0_eV=v0,
        imfp_A=imfp_A,
        l_max=l_max,
        tmatrix_symmetry=eff_sym,
    )


def load_phagen_scattering_inputs(
    tl_path: Union[str, Path],
    rad_path: Optional[Union[str, Path]] = None,
    energies_ext_eV: Optional[Union[Sequence[float], np.ndarray]] = None,
    cluster: Optional[Cluster] = None,
    v0_eV: Optional[float] = None,
    imfp_A: Optional[Union[float, Sequence[float], np.ndarray]] = None,
    l_max: Optional[int] = None,
    per_atom: bool = True,
    l_core: Optional[int] = None,
    include_emitter_tmat: bool = True,
    preserve_phagen_k_tilde: bool = True,
    tmatrix_symmetry: Optional[Union[int, str]] = None,
) -> Dict[str, Any]:
    """Load MsSpec PHAGEN ``tmatrix.tl`` + ``tmatrix.rad`` into a ``korringa`` PhaseShiftTable.

    In MsSpec (``axb_mat_ms_la.f:243`` and ``phddif_mi.f:708-720``), ``tmatrix.rad`` stores
    the bare regular radial integrals ``RHOR`` while both the direct wave and multiple-scattering
    RHS multiply by the emitter partial-wave matrix element
    ``t_l^em = sin(delta_l^em) * exp(i * delta_l^em)``. When ``include_emitter_tmat=True``
    and ``l_core`` (or ``cluster.emitter.l_core``) is available, those emitter ``t_l`` factors
    are folded into ``radial_dipole_plus`` and ``radial_dipole_minus`` for direct parity with
    MsSpec.
    """
    v0 = float(
        cluster.V0_eV if (v0_eV is None and cluster is not None) else (10.0 if v0_eV is None else v0_eV)
    )
    n_at_hint = cluster.n_atoms if cluster is not None else None
    parsed = parse_phagen_tl(
        tl_path,
        n_atoms=n_at_hint,
        rad_path_or_str=rad_path,
        energies_ext_eV=None,
        v0_eV=v0,
    )

    # Fold emitter t_l^{MsSpec} = sin(delta_l) * exp(i*delta_l) into bare PHAGEN RHOR integrals
    # (MsSpec axb_mat_ms_la.f:243 & phddif_mi.f:708-720) before any per-species delta_l reduction.
    if include_emitter_tmat and rad_path is not None:
        em_idx = int(cluster.emitter_index) if cluster is not None else 0
        l_c = int(cluster.emitter.l_core) if (l_core is None and cluster is not None) else l_core
        if l_c is not None and 0 <= em_idx < parsed["delta_l"].shape[1]:
            t_em = delta_l_to_tmatrix(parsed["delta_l"][:, em_idx, :], convention="msspec")
            if l_c + 1 < t_em.shape[-1]:
                parsed["radial_dipole_plus"] = parsed["radial_dipole_plus"] * t_em[:, l_c + 1]
            if l_c >= 1 and (l_c - 1) < t_em.shape[-1]:
                parsed["radial_dipole_minus"] = parsed["radial_dipole_minus"] * t_em[:, l_c - 1]

    phagen_k_tilde = np.asarray(parsed["k_tilde"], dtype=np.complex128).copy()
    if energies_ext_eV is not None and len(parsed["energies_ext_eV"]) == len(energies_ext_eV):
        parsed["energies_ext_eV"] = np.asarray(energies_ext_eV, dtype=np.float64).ravel()
        tgt_e: Optional[Union[Sequence[float], np.ndarray]] = None
    else:
        tgt_e = energies_ext_eV

    if not per_atom and cluster is not None:
        rep_indices = []
        for sid in range(len(cluster.species)):
            matches = np.nonzero(cluster.species_ids == sid)[0]
            rep_indices.append(int(matches[0]) if matches.size else 0)
        parsed["delta_l"] = parsed["delta_l"][:, rep_indices, :]
        parsed["atom_to_type"] = np.asarray(cluster.species_ids, dtype=np.int32)

    eff_sym = _normalize_tmatrix_symmetry(tmatrix_symmetry, default=TMATRIX_SYMMETRY_RECIPROCAL_ORBITAL)
    parsed["tmatrix_symmetry"] = eff_sym

    pt = to_korringa_phase_table(
        parsed,
        cluster=cluster,
        v0_eV=v0,
        imfp_A=imfp_A,
        target_energies_ext_eV=tgt_e,
        l_max=l_max,
        tmatrix_symmetry=eff_sym,
    )
    if preserve_phagen_k_tilde and tgt_e is None and phagen_k_tilde.size == pt["k_tilde"].size:
        # Preserve PHAGEN's exact complex k_tilde (HL self-energy damping) in the propagator
        # while retaining explicit imfp_A in pt["imfp_A"] for surface escape-depth attenuation.
        pt["k_tilde"] = np.ascontiguousarray(phagen_k_tilde, dtype=np.complex128)
    return pt


# =============================================================================
# 5. Native Taris Interoperability (In-Memory TarisResult & Exported Folders)
# =============================================================================

_TARIS_BUNDLE_SCHEMA = "taris.korringa_bundle/v1"
_TARIS_WAVE_CONVENTION = "exp(+i*k*r)"
_TARIS_K_TILDE_MIN_ABS = 1e-12


def is_taris_result(obj: Any) -> bool:
    """Return True if ``obj`` is a duck-typed ``taris.TarisResult`` (not a dict)."""
    return (
        obj is not None
        and not isinstance(obj, dict)
        and hasattr(obj, "tmatrix")
        and hasattr(obj, "muffintin")
    )


def taris_cluster_to_korringa(taris_cluster: Any, **kwargs: Any) -> Cluster:
    """Convert a ``taris.Cluster`` into a ``korringa.Cluster`` (duck-typed)."""
    return Cluster.from_taris(taris_cluster, **kwargs)


def korringa_cluster_to_taris(cluster: Cluster, **kwargs: Any) -> Any:
    """Convert a ``korringa.Cluster`` into a ``taris.Cluster`` (lazy ``taris`` import)."""
    return cluster.to_taris(**kwargs)


def _taris_tmatrix_to_korringa(
    t_arr: Any,
    t_convention: str,
    *,
    t_units: Optional[str] = None,
    k_tilde_angstrom: Optional[Any] = None,
) -> np.ndarray:
    """Convert a Taris partial-wave t-matrix to canonical dimensionless korringa form.

    Canonical korringa convention (wave convention ``exp(+i*k*r)``):
        t_l^{korr} = i * exp(i * delta_l) * sin(delta_l) = 0.5 * (exp(2i * delta_l) - 1)

    Convention guard (resolves Taris vs korringa ``"kkr"`` clash):
      - ``"korringa"``: identity (dimensionless).
      - ``"edac"``: ``1j * t`` (dimensionless ``exp(i*delta)*sin(delta)``).
      - ``"taris_kkr"``: ``-1j * k_tilde_angstrom * t`` (units Angstrom, ``|k_tilde| > 1e-12``).
      - ``"kkr"``: accepted ONLY when ``t_units == "Angstrom"`` (Taris scattering-amplitude
        form ``-exp(i*delta)*sin(delta)/k_tilde``). Bare/ambiguous ``"kkr"`` raises ``ValueError``.
    """
    conv = str(t_convention).strip().lower().replace("-", "_")
    units_norm = None if t_units is None else str(t_units).strip().lower()
    t_c = np.asarray(t_arr, dtype=np.complex128)

    if conv == "korringa":
        if units_norm is not None and units_norm not in ("dimensionless", "dimless", "1", ""):
            raise ValueError(
                f"Inconsistent t_units={t_units!r} for t_convention='korringa'; expected 'dimensionless'."
            )
        return t_c.copy()

    if conv == "edac":
        if units_norm is not None and units_norm not in ("dimensionless", "dimless", "1", ""):
            raise ValueError(
                f"Inconsistent t_units={t_units!r} for t_convention='edac'; expected 'dimensionless'."
            )
        return 1.0j * t_c

    is_taris_kkr = conv == "taris_kkr" or (conv == "kkr" and units_norm == "angstrom")
    if is_taris_kkr:
        if units_norm is not None and units_norm != "angstrom":
            raise ValueError(
                f"Inconsistent t_units={t_units!r} for t_convention={t_convention!r}; expected 'Angstrom'."
            )
        if k_tilde_angstrom is None:
            raise ValueError(
                f"t_convention={t_convention!r} requires k_tilde_angstrom to convert Angstrom -> dimensionless."
            )
        k_arr = np.asarray(k_tilde_angstrom, dtype=np.complex128).ravel()
        if k_arr.size == 0 or not np.all(np.isfinite(k_arr)):
            raise ValueError("k_tilde_angstrom must be non-empty and finite for Taris KKR conversion.")
        if np.any(np.abs(k_arr) <= _TARIS_K_TILDE_MIN_ABS):
            min_abs = float(np.min(np.abs(k_arr)))
            raise ValueError(
                f"Cannot convert Taris KKR scattering amplitude with |k_tilde_angstrom| <= "
                f"{_TARIS_K_TILDE_MIN_ABS:.1e} (min={min_abs:.3e} A^-1)."
            )
        if t_c.ndim == 3 and k_arr.size == t_c.shape[0]:
            k_bcast = k_arr[:, None, None]
        elif t_c.ndim == 2 and k_arr.size == t_c.shape[0]:
            k_bcast = k_arr[:, None]
        elif k_arr.size == 1:
            k_bcast = k_arr[0]
        elif k_arr.shape == t_c.shape:
            k_bcast = k_arr
        else:
            raise ValueError(f"Cannot broadcast k_tilde_angstrom shape {k_arr.shape} to t shape {t_c.shape}.")
        return -1.0j * k_bcast * t_c

    if conv == "kkr":
        raise ValueError(
            "Ambiguous bare t_convention='kkr' rejected: Taris defines 'kkr' as "
            "-exp(i*delta)*sin(delta)/k_tilde [Angstrom], whereas korringa uses dimensionless "
            "i*exp(i*delta)*sin(delta). Pass delta/delta_minus, t_convention='korringa', "
            "'edac', 'taris_kkr', or t_units='Angstrom'."
        )

    raise ValueError(
        f"Unsupported Taris t_convention={t_convention!r}; expected 'korringa', 'edac', "
        "'taris_kkr', or 'kkr' with t_units='Angstrom'."
    )


def _validate_taris_so_rel_mode(rel_mode_raw: Any, spin_ch: str) -> None:
    """Warn if spin_channel='minus' is requested on a non-SO Taris calculation."""
    if spin_ch != "minus" or rel_mode_raw is None:
        return
    if hasattr(rel_mode_raw, "name") and hasattr(rel_mode_raw, "value"):
        is_so = str(rel_mode_raw.name).upper() == "SO" or int(rel_mode_raw.value) == 2
    elif isinstance(rel_mode_raw, (int, np.integer)):
        is_so = int(rel_mode_raw) == 2
    else:
        key = str(rel_mode_raw).strip().lower().replace("-", "_")
        is_so = key in ("so", "spin_orbit", "dirac")
    if not is_so:
        warnings.warn(
            f"spin_channel='minus' requested for non-SO Taris relativity mode {rel_mode_raw!r}; "
            "treating as scalar non-spin-flip fallback.",
            UserWarning,
            stacklevel=3,
        )


def _apply_so_l0_fallback(
    dl_minus: np.ndarray,
    dl_plus: np.ndarray,
    t_minus: Optional[np.ndarray] = None,
    t_plus: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Apply s-wave (l=0) fallback for Taris scalar SO spin_channel='minus'.

    Taris sets delta_minus[0] == t_minus[0] == 0 for s_{1/2} (continuum.cpp:1503-1505).
    Copy the l=0 channel from j = l + 1/2 so s-wave scattering does not vanish.
    """
    dl_out = np.asarray(dl_minus, dtype=np.complex128).copy()
    dl_p = np.asarray(dl_plus, dtype=np.complex128)
    if dl_out.ndim == 3 and dl_out.shape[-1] > 0 and dl_p.shape[-1] > 0:
        dl_out[:, :, 0] = dl_p[:, :, 0]
    t_out: Optional[np.ndarray] = None
    if t_minus is not None and t_plus is not None:
        t_out = np.asarray(t_minus, dtype=np.complex128).copy()
        t_p = np.asarray(t_plus, dtype=np.complex128)
        if t_out.ndim == 3 and t_out.shape[-1] > 0 and t_p.shape[-1] > 0:
            t_out[:, :, 0] = t_p[:, :, 0]
    return dl_out, t_out


def _match_taris_exact_energies(
    e_ext: np.ndarray,
    target_energies_ext_eV: Union[Sequence[float], np.ndarray],
) -> Tuple[Optional[List[int]], Optional[Union[Sequence[float], np.ndarray]]]:
    """Match target energies against Taris energies_ev (tol=1e-8).

    Raises ValueError on miss when n_e == 1 instead of silently repeating a single energy.
    """
    e_src = np.asarray(e_ext, dtype=np.float64).ravel()
    tgt_arr = np.asarray(target_energies_ext_eV, dtype=np.float64).ravel()
    if e_src.size == 0 or tgt_arr.size == 0:
        return None, target_energies_ext_eV
    matched: List[int] = []
    for ev in tgt_arr:
        diffs = np.abs(e_src - ev)
        j = int(np.argmin(diffs))
        if diffs[j] <= 1e-8 * max(1.0, abs(float(ev))):
            matched.append(j)
        else:
            matched = []
            break
    if len(matched) == tgt_arr.size:
        return matched, None
    if e_src.size == 1:
        raise ValueError(
            f"Single-energy Taris table (E={e_src[0]:.6g} eV) does not match requested "
            f"target_energies_ext_eV={tgt_arr.tolist()}."
        )
    return None, target_energies_ext_eV


def _extract_taris_radial(
    rad_obj: Any,
    *,
    spin_ch: str,
    orig_n_e: int,
    exact_idx: Optional[List[int]],
    has_radial_flag: Optional[bool] = None,
    rad_l0: Optional[int] = None,
) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
    """Extract (has_radial, rad_minus, rad_plus) from Taris radial object or bundle dict."""
    if rad_obj is None:
        return False, None, None

    if isinstance(rad_obj, dict):
        e1_raw = rad_obj.get("e1")
        e1_so_raw = rad_obj.get("e1_so")
        if rad_l0 is None and "radial_l0" in rad_obj:
            rad_l0 = int(rad_obj["radial_l0"])
    else:
        e1_raw = getattr(rad_obj, "e1", None)
        e1_so_raw = getattr(rad_obj, "e1_so", None)
        if rad_l0 is None:
            l0_attr = getattr(rad_obj, "l0", None)
            rad_l0 = None if l0_attr is None else int(l0_attr)

    has_rad = bool(has_radial_flag) if has_radial_flag is not None else (e1_raw is not None)
    if not has_rad:
        return False, None, None

    if e1_raw is None:
        return False, None, None
    e1_arr = np.asarray(e1_raw, dtype=np.complex128)
    if e1_arr.size == 0 or (e1_arr.ndim == 2 and e1_arr.shape[1] == 0):
        return False, None, None

    if spin_ch == "minus" and e1_so_raw is not None:
        e1_so_arr = np.asarray(e1_so_raw, dtype=np.complex128)
        if e1_so_arr.ndim != 2 or e1_so_arr.shape != (orig_n_e, 2):
            raise ValueError(
                f"Expected Taris e1_so shape ({orig_n_e}, 2) for spin_channel='minus', got {e1_so_arr.shape}."
            )
        if rad_l0 == 1 and np.allclose(e1_so_arr[:, 0], 0.0, atol=1e-30):
            warnings.warn(
                "Taris sets e1_so[:, 0] == 0 for 2p -> s (l0=1; radial_integrals.cpp:241); "
                "spin_channel='minus' drops the 2p -> s dipole channel.",
                UserWarning,
                stacklevel=3,
            )
        e1_sel = e1_so_arr
    else:
        if e1_arr.ndim != 2 or e1_arr.shape[1] < 2:
            raise ValueError(f"Expected Taris e1 shape ({orig_n_e}, >=2), got {e1_arr.shape}.")
        e1_sel = e1_arr

    if exact_idx is not None and e1_sel.shape[0] > max(exact_idx):
        e1_sel = e1_sel[exact_idx]
    # Taris stores e1[:, 0] = l0 -> l0 - 1 and e1[:, 1] = l0 -> l0 + 1 (units: Bohr^{5/2}).
    return True, np.asarray(e1_sel[:, 0], dtype=np.complex128), np.asarray(e1_sel[:, 1], dtype=np.complex128)


def load_taris_bundle(
    path: Union[str, Path],
    cluster: Optional[Cluster] = None,
    v0_eV: Optional[float] = None,
    imfp_A: Optional[Union[float, Sequence[float], np.ndarray]] = None,
    target_energies_ext_eV: Optional[Union[Sequence[float], np.ndarray]] = None,
    l_max: Optional[int] = None,
    spin_channel: str = "plus",
    preserve_taris_k_tilde: bool = True,
    t_convention: Optional[str] = None,
    t_units: Optional[str] = None,
    prefer_delta: bool = True,
    atom_to_type: Optional[Union[Sequence[int], np.ndarray]] = None,
    tmatrix_symmetry: Optional[Union[int, str]] = None,
) -> Dict[str, Any]:
    """Strictly load and validate a ``taris.korringa_bundle/v1`` ``.npz`` archive.

    Loads with ``allow_pickle=False``, validates ``schema_version``, ``wave_convention``,
    array shapes, scalar finiteness (allowing ``NaN`` only for optional ``None`` scalars
    and rejecting ``+/-inf``), T-matrix convention (rejecting bare ``"kkr"`` unless
    ``t_units == "Angstrom"``), preserves ``k_tilde_angstrom`` (SR/SO exact) and
    ``v0_snell_ev`` (with ``v_mt0_eV = 0.0`` and raw value in ``metadata``), propagates
    ``has_radial``, and applies scalar SO ``l=0`` fallback when ``spin_channel="minus"``.
    """
    bundle_path = Path(path)
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Taris bundle not found: {bundle_path}")

    spin_ch = str(spin_channel).strip().lower()
    if spin_ch not in ("plus", "minus"):
        raise ValueError(f"spin_channel must be 'plus' or 'minus', got {spin_channel!r}")

    str_keys = {
        "schema_version",
        "taris_version",
        "spectroscopy",
        "relativity",
        "xc",
        "level",
        "v0_snell_note",
        "t_convention",
        "t_units",
        "t_formula",
        "wave_convention",
        "e1_units",
        "e2_units",
        "e1_phase_note",
        "metadata_json",
    }
    bool_keys = {"has_radial", "e1_includes_phase_factor"}
    int_keys = {"radial_n0", "radial_l0", "radial_proto_idx", "absorber_index", "tmatrix_symmetry"}
    req_float_keys = {"v_mt0_ev", "ef_tr_ev", "radial_s02"}
    opt_float_keys = {"z_surf_angstrom", "temperature_K", "debye_temp_K"}

    raw: Dict[str, Any] = {}
    with np.load(str(bundle_path), allow_pickle=False) as data:
        for key in data.files:
            val = data[key]
            if key in str_keys:
                if val.ndim != 0:
                    raise ValueError(
                        f"Bundle string field {key!r} must be scalar (ndim==0), got shape {val.shape}"
                    )
                raw[key] = str(val.item())
            elif key in bool_keys:
                if val.ndim != 0:
                    raise ValueError(
                        f"Bundle bool field {key!r} must be scalar (ndim==0), got shape {val.shape}"
                    )
                raw[key] = bool(val.item())
            elif key in int_keys:
                if val.ndim != 0:
                    raise ValueError(
                        f"Bundle int field {key!r} must be scalar (ndim==0), got shape {val.shape}"
                    )
                raw[key] = int(val.item())
            elif key in req_float_keys:
                if val.ndim != 0:
                    raise ValueError(
                        f"Bundle float field {key!r} must be scalar (ndim==0), got shape {val.shape}"
                    )
                fv = float(val.item())
                if not math.isfinite(fv):
                    raise ValueError(f"Required bundle scalar {key!r} must be finite, got {fv!r}")
                raw[key] = fv
            elif key in opt_float_keys:
                if val.ndim != 0:
                    raise ValueError(
                        f"Bundle optional float {key!r} must be scalar (ndim==0), got shape {val.shape}"
                    )
                fv = float(val.item())
                if math.isinf(fv):
                    raise ValueError(
                        f"Optional bundle scalar {key!r} must be finite or NaN (None), got {fv!r}"
                    )
                raw[key] = None if math.isnan(fv) else fv
            elif key == "symbols":
                raw[key] = [str(s) for s in val.tolist()]
            else:
                raw[key] = np.asarray(val)

    schema = raw.get("schema_version")
    if schema != _TARIS_BUNDLE_SCHEMA:
        raise ValueError(
            f"Unsupported Taris bundle schema_version={schema!r}; expected {_TARIS_BUNDLE_SCHEMA!r}."
        )
    wave_conv = raw.get("wave_convention")
    if wave_conv != _TARIS_WAVE_CONVENTION:
        raise ValueError(
            f"Unsupported Taris bundle wave_convention={wave_conv!r}; expected {_TARIS_WAVE_CONVENTION!r}."
        )

    for req_key in ("energies_ext_ev", "k_tilde_angstrom", "lmax_used", "atom_to_proto"):
        if req_key not in raw:
            raise ValueError(f"Taris bundle missing required array {req_key!r}.")

    e_ext_all = np.asarray(raw["energies_ext_ev"], dtype=np.float64)
    k_tilde_all = np.asarray(raw["k_tilde_angstrom"], dtype=np.complex128)
    lmax_arr = np.asarray(raw["lmax_used"])
    a2p_arr = np.asarray(raw["atom_to_proto"])

    if e_ext_all.ndim != 1 or e_ext_all.size == 0 or not np.all(np.isfinite(e_ext_all)):
        raise ValueError(
            f"Bundle energies_ext_ev must be non-empty finite 1D array, got shape {e_ext_all.shape}."
        )
    orig_n_e = int(e_ext_all.size)
    if k_tilde_all.shape != (orig_n_e,) or not np.all(np.isfinite(k_tilde_all)):
        raise ValueError(
            f"Bundle k_tilde_angstrom must be finite shape ({orig_n_e},), got {k_tilde_all.shape}."
        )
    if lmax_arr.ndim != 2 or lmax_arr.shape[0] != orig_n_e or not np.issubdtype(lmax_arr.dtype, np.integer):
        raise ValueError(
            f"Bundle lmax_used must be integer shape ({orig_n_e}, n_p), got {lmax_arr.shape} ({lmax_arr.dtype})."
        )
    n_p = int(lmax_arr.shape[1])
    if a2p_arr.ndim != 1 or not np.issubdtype(a2p_arr.dtype, np.integer):
        raise ValueError(
            f"Bundle atom_to_proto must be 1D integer array, got {a2p_arr.shape} ({a2p_arr.dtype})."
        )
    a2p_i32 = a2p_arr.astype(np.int32)
    if a2p_i32.size > 0 and n_p > 0 and (np.any(a2p_i32 < 0) or np.any(a2p_i32 >= n_p)):
        raise ValueError(f"Bundle atom_to_proto contains out-of-range prototype indices for n_p={n_p}.")

    has_t = "t" in raw
    has_d = "delta" in raw
    if not has_t and not has_d:
        raise ValueError("Taris bundle must contain 't' and/or 'delta' arrays.")

    t_arr = np.asarray(raw["t"], dtype=np.complex128) if has_t else None
    d_arr = np.asarray(raw["delta"], dtype=np.complex128) if has_d else None
    ref_shape = t_arr.shape if t_arr is not None else d_arr.shape  # type: ignore[union-attr]
    if len(ref_shape) != 3 or ref_shape[0] != orig_n_e or ref_shape[1] != n_p:
        raise ValueError(f"Bundle t/delta must have shape ({orig_n_e}, {n_p}, stride), got {ref_shape}.")
    stride = int(ref_shape[2])
    if t_arr is not None and d_arr is not None and t_arr.shape != d_arr.shape:
        raise ValueError(f"Bundle t shape {t_arr.shape} != delta shape {d_arr.shape}.")
    if lmax_arr.size > 0 and stride > 0 and (np.any(lmax_arr < 0) or np.any(lmax_arr >= stride)):
        raise ValueError(f"Bundle lmax_used entries must lie in [0, {stride - 1}].")

    tm_arr = np.asarray(raw["t_minus"], dtype=np.complex128) if "t_minus" in raw else None
    dm_arr = np.asarray(raw["delta_minus"], dtype=np.complex128) if "delta_minus" in raw else None
    if tm_arr is not None and tm_arr.shape != ref_shape:
        raise ValueError(f"Bundle t_minus shape {tm_arr.shape} != expected {ref_shape}.")
    if dm_arr is not None and dm_arr.shape != ref_shape:
        raise ValueError(f"Bundle delta_minus shape {dm_arr.shape} != expected {ref_shape}.")

    meta_json = raw.get("metadata_json")
    if meta_json is not None:
        parsed_meta = json.loads(meta_json)
        if not isinstance(parsed_meta, dict):
            raise ValueError(
                f"Bundle metadata_json must decode to a JSON object/dict, got {type(parsed_meta).__name__}."
            )
        metadata: Dict[str, Any] = dict(parsed_meta)
    else:
        metadata = {}

    eff_conv = raw.get("t_convention") if t_convention is None else str(t_convention)
    eff_units = raw.get("t_units") if t_units is None else str(t_units)
    if eff_conv is None:
        raise ValueError("Taris bundle missing required 't_convention' field.")
    # Always validate (t_convention, t_units) and |k_tilde| > 1e-12 for Taris KKR bundles.
    conv_norm = str(eff_conv).strip().lower().replace("-", "_")
    units_norm = None if eff_units is None else str(eff_units).strip().lower()
    if conv_norm == "kkr" and units_norm != "angstrom":
        raise ValueError(
            "Ambiguous bare t_convention='kkr' rejected in Taris bundle: "
            "t_units='Angstrom' is required to confirm scattering-amplitude convention."
        )
    if conv_norm == "taris_kkr" or (conv_norm == "kkr" and units_norm == "angstrom"):
        if np.any(np.abs(k_tilde_all) <= _TARIS_K_TILDE_MIN_ABS):
            raise ValueError(
                f"Taris bundle has |k_tilde_angstrom| <= {_TARIS_K_TILDE_MIN_ABS:.1e}; "
                "cannot validate Taris KKR scattering-amplitude conversion."
            )
    elif conv_norm not in ("korringa", "edac"):
        raise ValueError(
            f"Unsupported Taris bundle t_convention={eff_conv!r}; expected 'korringa', "
            "'edac', 'taris_kkr', or 'kkr' with t_units='Angstrom'."
        )

    _validate_taris_so_rel_mode(raw.get("relativity"), spin_ch)

    if cluster is not None and atom_to_type is None and a2p_i32.size != cluster.n_atoms:
        raise ValueError(
            f"Taris bundle atom_to_proto length {a2p_i32.size} does not match cluster.n_atoms={cluster.n_atoms}"
        )
    a2t_out = (
        np.ascontiguousarray(atom_to_type, dtype=np.int32).ravel() if atom_to_type is not None else a2p_i32
    )

    exact_idx: Optional[List[int]] = None
    tgt_list: Optional[Union[Sequence[float], np.ndarray]] = target_energies_ext_eV
    if target_energies_ext_eV is not None:
        exact_idx, tgt_list = _match_taris_exact_energies(e_ext_all, target_energies_ext_eV)

    if exact_idx is not None:
        e_ext_sel = e_ext_all[exact_idx]
        k_tilde_sel = k_tilde_all[exact_idx]
        t_sel = t_arr[exact_idx] if t_arr is not None else None
        d_sel = d_arr[exact_idx] if d_arr is not None else None
        tm_sel = tm_arr[exact_idx] if tm_arr is not None else None
        dm_sel = dm_arr[exact_idx] if dm_arr is not None else None
    else:
        e_ext_sel = e_ext_all
        k_tilde_sel = k_tilde_all
        t_sel = t_arr
        d_sel = d_arr
        tm_sel = tm_arr
        dm_sel = dm_arr

    # Prefer delta / delta_minus directly (avoids log branch cuts); convert t only as fallback.
    t_korr_plus: Optional[np.ndarray] = None
    t_korr_minus: Optional[np.ndarray] = None
    if prefer_delta and d_sel is not None:
        dl_plus = d_sel.copy()
    elif t_sel is not None:
        t_korr_plus = _taris_tmatrix_to_korringa(
            t_sel, eff_conv, t_units=eff_units, k_tilde_angstrom=k_tilde_sel
        )
        dl_plus = tmatrix_to_delta_l(t_korr_plus, convention="korringa")
    else:
        assert d_sel is not None
        dl_plus = d_sel.copy()

    so_l0_fallback_applied = False
    if spin_ch == "minus":
        if prefer_delta and dm_sel is not None:
            dl_minus = dm_sel.copy()
        elif tm_sel is not None:
            t_korr_minus = _taris_tmatrix_to_korringa(
                tm_sel, eff_conv, t_units=eff_units, k_tilde_angstrom=k_tilde_sel
            )
            dl_minus = tmatrix_to_delta_l(t_korr_minus, convention="korringa")
        else:
            dl_minus = dl_plus.copy()
        dl_use, t_korr_minus = _apply_so_l0_fallback(
            dl_minus, dl_plus, t_minus=t_korr_minus, t_plus=t_korr_plus
        )
        so_l0_fallback_applied = True
    else:
        dl_use = dl_plus

    has_rad, rad_minus, rad_plus = _extract_taris_radial(
        raw,
        spin_ch=spin_ch,
        orig_n_e=orig_n_e,
        exact_idx=exact_idx,
        has_radial_flag=raw.get("has_radial"),
        rad_l0=raw.get("radial_l0"),
    )

    if "v_mt0_ev" in raw:
        metadata["v_mt0_ev_raw"] = float(raw["v_mt0_ev"])

    parsed: Dict[str, Any] = {
        "energies_ext_eV": e_ext_sel,
        "k_tilde": k_tilde_sel,
        "delta_l": dl_use,
        "atom_to_type": a2t_out,
        "v_mt0_eV": 0.0,
        "has_radial": has_rad,
        "metadata": metadata,
    }

    if imfp_A is None and "imfp_angstrom" in raw:
        imfp_raw = np.asarray(raw["imfp_angstrom"], dtype=np.float64).ravel()
        if imfp_raw.shape != (orig_n_e,):
            raise ValueError(f"Bundle imfp_angstrom shape {imfp_raw.shape} != ({orig_n_e},).")
        imfp_sel = imfp_raw[exact_idx] if exact_idx is not None else imfp_raw
        parsed["imfp_A"] = np.where(np.isfinite(imfp_sel) & (imfp_sel > 0.0), imfp_sel, 1e30)

    v0_snell_used = False
    if "v0_snell_ev" in raw:
        v0_snell_raw = np.asarray(raw["v0_snell_ev"], dtype=np.float64).ravel()
        if v0_snell_raw.shape != (orig_n_e,) or not np.all(np.isfinite(v0_snell_raw)):
            raise ValueError(
                f"Bundle v0_snell_ev must be finite shape ({orig_n_e},), got {v0_snell_raw.shape}."
            )
        if v0_eV is None:
            parsed["v0_per_energy_eV"] = v0_snell_raw[exact_idx] if exact_idx is not None else v0_snell_raw
            parsed["v_mt0_eV"] = 0.0
            v0_snell_used = True

    if has_rad and rad_minus is not None and rad_plus is not None:
        parsed["radial_dipole_minus"] = rad_minus
        parsed["radial_dipole_plus"] = rad_plus

    v0_pass: Optional[float]
    if v0_eV is not None:
        v0_pass = float(v0_eV)
    elif v0_snell_used:
        v0_pass = None
    else:
        v0_pass = float(cluster.V0_eV if cluster is not None else 10.0)

    eff_sym = _normalize_tmatrix_symmetry(
        tmatrix_symmetry
        if tmatrix_symmetry is not None
        else raw.get("tmatrix_symmetry", metadata.get("tmatrix_symmetry")),
        default=TMATRIX_SYMMETRY_AUTO,
    )

    pt = to_korringa_phase_table(
        parsed,
        cluster=cluster,
        v0_eV=v0_pass,
        imfp_A=imfp_A,
        v_mt0_eV=0.0,
        target_energies_ext_eV=tgt_list,
        l_max=l_max,
        tmatrix_symmetry=eff_sym,
    )
    if (
        preserve_taris_k_tilde
        and tgt_list is None
        and imfp_A is None
        and v0_eV is None
        and k_tilde_sel.size == pt["k_tilde"].size
    ):
        pt["k_tilde"] = np.ascontiguousarray(k_tilde_sel, dtype=np.complex128)
    pt["has_radial"] = bool(has_rad)
    pt["schema_version"] = schema
    pt["wave_convention"] = wave_conv
    pt["t_convention"] = str(eff_conv)
    pt["t_units"] = eff_units
    pt["spin_channel"] = spin_ch
    if so_l0_fallback_applied:
        pt["so_l0_fallback_applied"] = True
    if "positions_angstrom" in raw:
        pos_arr = np.ascontiguousarray(raw["positions_angstrom"], dtype=np.float64)
        if pos_arr.ndim != 2 or pos_arr.shape[1] != 3 or not np.all(np.isfinite(pos_arr)):
            raise ValueError(f"Bundle positions_angstrom must be finite shape (N, 3), got {pos_arr.shape}.")
        pt["positions_angstrom"] = pos_arr
    if "symbols" in raw:
        syms = [str(s) for s in raw["symbols"]]
        if "positions_angstrom" in pt and len(syms) != pt["positions_angstrom"].shape[0]:
            raise ValueError(
                f"Bundle symbols length {len(syms)} != positions_angstrom rows {pt['positions_angstrom'].shape[0]}."
            )
        pt["symbols"] = syms
    if "atomic_numbers" in raw:
        pt["atomic_numbers"] = np.ascontiguousarray(raw["atomic_numbers"], dtype=np.int32)
    for meta_key in (
        "taris_version",
        "spectroscopy",
        "relativity",
        "xc",
        "level",
        "e1_units",
        "e2_units",
        "radial_n0",
        "radial_l0",
        "radial_proto_idx",
        "radial_s02",
        "ef_tr_ev",
        "absorber_index",
        "z_surf_angstrom",
        "temperature_K",
        "debye_temp_K",
    ):
        if meta_key in raw:
            pt[meta_key] = raw[meta_key]
    pt["metadata"] = metadata
    return pt


def _coerce_device_ptr(val: Any, name: str, *, required: bool = False) -> int:
    """Validate and coerce a CUDA device pointer integer (or ctypes pointer) to int."""
    if val is None:
        if required:
            raise RuntimeError(f"Taris device pointer {name!r} is missing or null")
        return 0
    if isinstance(val, bool):
        raise ValueError(f"Taris device pointer {name!r} cannot be bool")
    if hasattr(val, "value") and not isinstance(val, (int, np.integer)):
        val = 0 if val.value is None else val.value
    iv = int(val)
    if iv < 0:
        raise ValueError(f"Taris device pointer {name!r} must be non-negative, got {iv}")
    if required and iv == 0:
        raise RuntimeError(f"Taris device pointer {name!r} is null (0)")
    return iv


def _validate_device_id_value(val: Any) -> int:
    """Validate a CUDA device_id integer (rejecting None and bool)."""
    if val is None or isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"Taris device_ptrs['device_id'] must be an int, got {val!r}")
    return int(val)


def _extract_raw_device_ptrs(obj: Any) -> Optional[Dict[str, Any]]:
    """Extract raw Taris GPU pointer dict from a phase table, ptrs dict, or TarisResult."""
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        if "taris_device_ptrs" in obj:
            raw = obj["taris_device_ptrs"]
            return (
                None if raw is None or not isinstance(raw, Mapping) else {str(k): v for k, v in raw.items()}
            )
        if "d_k_eff" in obj or "d_t_plus" in obj:
            return {str(k): v for k, v in obj.items()}
        return None
    dev_fn = getattr(obj, "device_ptrs", None)
    if callable(dev_fn):
        raw = dev_fn()
        return None if raw is None or not isinstance(raw, Mapping) else {str(k): v for k, v in raw.items()}
    tm = getattr(obj, "tmatrix", None)
    if tm is not None:
        tm_fn = getattr(tm, "device_ptrs", None)
        if callable(tm_fn):
            raw = tm_fn()
            return (
                None if raw is None or not isinstance(raw, Mapping) else {str(k): v for k, v in raw.items()}
            )
    return None


def extract_taris_device_view(
    obj: Any,
    *,
    expected_device_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Validate and extract a normalized Taris GPU device-pointer view dictionary.

    Accepts a phase-shift table dict (from ``load_taris_scattering_inputs(..., keep_device_ptrs=True)``),
    a raw ``device_ptrs()`` dict, or a live ``TarisResult`` / ``TMatrixResult`` object.
    Raises ``RuntimeError`` if device pointers are missing/null or on ``device_id`` mismatch
    (``"device_id mismatch (status=92)"``).
    """
    raw_ptrs = _extract_raw_device_ptrs(obj)
    if raw_ptrs is None:
        raise RuntimeError("No live Taris GPU device pointers available on object")

    ptr_dev = _validate_device_id_value(raw_ptrs.get("device_id"))
    if expected_device_id is not None and ptr_dev != int(expected_device_id):
        raise RuntimeError(
            f"Taris GPU device_id mismatch (status=92): got device_id={ptr_dev}, "
            f"expected {int(expected_device_id)}"
        )

    d_k_eff = _coerce_device_ptr(raw_ptrs.get("d_k_eff"), "d_k_eff", required=True)
    d_t_plus = _coerce_device_ptr(raw_ptrs.get("d_t_plus"), "d_t_plus", required=True)
    d_t_minus = _coerce_device_ptr(raw_ptrs.get("d_t_minus"), "d_t_minus", required=False) or d_t_plus
    d_lmax_used = _coerce_device_ptr(raw_ptrs.get("d_lmax_used"), "d_lmax_used", required=False)
    d_atom_to_proto = _coerce_device_ptr(raw_ptrs.get("d_atom_to_proto"), "d_atom_to_proto", required=False)

    view: Dict[str, Any] = {
        "device_id": ptr_dev,
        "n_energies": int(raw_ptrs.get("n_energies", 0)),
        "n_proto": int(raw_ptrs.get("n_proto", raw_ptrs.get("n_prototypes", 0))),
        "n_lmax_stride": int(raw_ptrs.get("n_lmax_stride", raw_ptrs.get("stride", 0))),
        "d_k_eff": d_k_eff,
        "d_t_plus": d_t_plus,
        "d_t_minus": d_t_minus,
        "d_lmax_used": d_lmax_used,
        "d_atom_to_proto": d_atom_to_proto,
    }
    if isinstance(obj, Mapping):
        if "imfp_A" in obj:
            imfp_vals = np.asarray(obj["imfp_A"], dtype=np.float64).ravel()
            if imfp_vals.size > 0:
                view["imfp_A"] = float(imfp_vals[0])
        if "v0_eV" in obj:
            view["v0_eV"] = float(obj["v0_eV"])
    for opt_k in ("imfp_A", "v0_eV"):
        if opt_k not in view and opt_k in raw_ptrs and raw_ptrs[opt_k] is not None:
            view[opt_k] = float(raw_ptrs[opt_k])
    return view


def load_taris_scattering_inputs(
    taris_source: Any,
    cluster: Optional[Cluster] = None,
    v0_eV: Optional[float] = None,
    imfp_A: Optional[Union[float, Sequence[float], np.ndarray]] = None,
    target_energies_ext_eV: Optional[Union[Sequence[float], np.ndarray]] = None,
    l_max: Optional[int] = None,
    spin_channel: str = "plus",
    preserve_taris_k_tilde: bool = True,
    v_mt0_eV: float = 0.0,
    atom_to_type: Optional[Union[Sequence[int], np.ndarray]] = None,
    tmatrix_symmetry: Optional[Union[int, str]] = None,
    keep_device_ptrs: bool = False,
    require_device_ptrs: bool = False,
) -> Dict[str, Any]:
    """Convert a ``TarisResult``, ``.npz`` bundle, or exported Taris folder into a ``korringa`` PhaseShiftTable.

    In-memory conversion prefers Taris v0.1.7 bulk properties (``delta_all``, ``delta_minus_all``,
    ``t_all``, ``t_minus_all``, ``k_tilde_angstrom``, ``v0_snell_ev``, ``v_mt0_ev``, ``lmax_used``)
    and falls back to ``.table[ie][ip]`` for legacy duck-typed objects. Preserves relativistic
    ``k_tilde_angstrom``, ``v0_snell_ev`` (setting ``v_mt0_eV = 0.0`` and recording raw ``v_mt0_ev``
    in ``metadata``), Taris HL ``imfp_A``, and ``has_radial``.

    When ``keep_device_ptrs=True``, extracts live CUDA device pointers from ``source.device_ptrs()``
    (or ``source.tmatrix.device_ptrs()``) into ``pt["taris_device_ptrs"]`` (or ``None`` for
    CPU-only results unless ``require_device_ptrs=True``).
    """
    keep_ptrs = bool(keep_device_ptrs or require_device_ptrs)
    if isinstance(taris_source, (str, Path)):
        if require_device_ptrs:
            raise RuntimeError(
                "require_device_ptrs=True requires a live in-memory Taris GPU result with "
                ".device_ptrs(), got a filesystem path"
            )
        src_path = Path(taris_source)
        if src_path.is_file() and src_path.suffix.lower() == ".npz":
            pt = load_taris_bundle(
                src_path,
                cluster=cluster,
                v0_eV=v0_eV,
                imfp_A=imfp_A,
                target_energies_ext_eV=target_energies_ext_eV,
                l_max=l_max,
                spin_channel=spin_channel,
                preserve_taris_k_tilde=preserve_taris_k_tilde,
                atom_to_type=atom_to_type,
                tmatrix_symmetry=tmatrix_symmetry,
            )
            if keep_ptrs:
                pt["taris_device_ptrs"] = None
            return pt
        src_dir = src_path
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Taris export directory not found: {src_dir}")

        def _proto_sort_key(p: Path) -> Tuple[int, str]:
            m = re.search(r"phases_proto_(\d+)_", p.name)
            return (int(m.group(1)) if m else 0, p.name)

        phase_files = sorted(src_dir.glob("phases_proto_*.dat"), key=_proto_sort_key)
        if phase_files:
            rmat_files = sorted(src_dir.glob("rmat_*.dat"))
            pt = load_edac_scattering_inputs(
                phase_files,
                rmat_file=rmat_files[0] if rmat_files else None,
                energies_ext_eV=target_energies_ext_eV,
                cluster=cluster,
                v0_eV=v0_eV,
                imfp_A=imfp_A,
                l_max=l_max,
                energies_are_internal=True,
                tmatrix_symmetry=tmatrix_symmetry,
            )
            if atom_to_type is not None:
                pt["atom_to_type"] = np.ascontiguousarray(atom_to_type, dtype=np.int32).ravel()
            if keep_ptrs:
                pt["taris_device_ptrs"] = None
            return pt
        tl_path = src_dir / "tmatrix.tl"
        if not tl_path.is_file():
            tl_path = src_dir / "fort.35"
        rad_path = src_dir / "tmatrix.rad"
        if not rad_path.is_file():
            rad_path = src_dir / "fort.55"
        if tl_path.is_file():
            pt = load_phagen_scattering_inputs(
                tl_path,
                rad_path=rad_path if rad_path.is_file() else None,
                energies_ext_eV=target_energies_ext_eV,
                cluster=cluster,
                v0_eV=v0_eV,
                imfp_A=imfp_A,
                l_max=l_max,
                tmatrix_symmetry=tmatrix_symmetry,
            )
            if keep_ptrs:
                pt["taris_device_ptrs"] = None
            return pt
        raise ValueError(f"No recognized Taris export files (phases_proto_*.dat or tmatrix.tl) in {src_dir}")

    if not is_taris_result(taris_source):
        raise TypeError(
            "taris_source must be a TarisResult object or path to a Taris export folder / .npz bundle"
        )

    tm = taris_source.tmatrix
    mt = taris_source.muffintin
    rad = getattr(taris_source, "radial", None)

    e_ext_all = np.asarray(tm.energies_ev, dtype=np.float64).ravel()
    orig_n_e = int(e_ext_all.size)
    # Always preserve SR/SO complex k_tilde_angstrom from Taris; never recompute NR k from v0_snell_ev.
    if hasattr(tm, "k_tilde_angstrom") and tm.k_tilde_angstrom is not None:
        k_tilde_all = np.asarray(tm.k_tilde_angstrom, dtype=np.complex128).ravel()
    else:
        k_tilde_all = np.asarray(tm.k_eff, dtype=np.complex128).ravel() / BOHR_A

    spin_ch = str(spin_channel).strip().lower()
    if spin_ch not in ("plus", "minus"):
        raise ValueError(f"spin_channel must be 'plus' or 'minus', got {spin_channel!r}")
    _validate_taris_so_rel_mode(getattr(tm, "rel_mode", None), spin_ch)

    # Validate explicit T-matrix convention if declared on tm (rejects bare ambiguous "kkr").
    tm_conv = getattr(tm, "t_convention", None)
    tm_units = getattr(tm, "t_units", None)
    eff_tm_conv = "edac" if tm_conv is None else str(tm_conv)
    if tm_conv is not None:
        _conv_n = eff_tm_conv.strip().lower().replace("-", "_")
        _units_n = None if tm_units is None else str(tm_units).strip().lower()
        if _conv_n == "kkr" and _units_n != "angstrom":
            raise ValueError(
                "Ambiguous bare t_convention='kkr' rejected on TarisResult.tmatrix: "
                "t_units='Angstrom' is required to confirm scattering-amplitude convention."
            )

    tgt_list: Optional[Union[Sequence[float], np.ndarray]] = target_energies_ext_eV
    exact_idx: Optional[List[int]] = None
    if target_energies_ext_eV is not None and orig_n_e > 0:
        exact_idx, tgt_list = _match_taris_exact_energies(e_ext_all, target_energies_ext_eV)

    e_ext = e_ext_all[exact_idx] if exact_idx is not None else e_ext_all
    k_tilde_taris = k_tilde_all[exact_idx] if exact_idx is not None else k_tilde_all
    n_e = int(e_ext.size)

    # Bulk array fast path for Taris v0.1.7+ TMatrixResult (avoids Python per-atom/per-energy loops).
    has_bulk = getattr(tm, "delta_all", None) is not None or getattr(tm, "t_all", None) is not None
    so_l0_fallback_applied = False
    if has_bulk:
        delta_all = getattr(tm, "delta_all", None)
        t_all = getattr(tm, "t_all", None)
        if delta_all is not None:
            d_plus_all = np.asarray(delta_all, dtype=np.complex128)
            dl_plus = d_plus_all[exact_idx] if exact_idx is not None else d_plus_all.copy()
        else:
            t_plus_all = np.asarray(t_all, dtype=np.complex128)
            t_plus_sel = t_plus_all[exact_idx] if exact_idx is not None else t_plus_all
            t_korr_plus = _taris_tmatrix_to_korringa(
                t_plus_sel, eff_tm_conv, t_units=tm_units, k_tilde_angstrom=k_tilde_taris
            )
            dl_plus = tmatrix_to_delta_l(t_korr_plus, convention="korringa")

        if spin_ch == "minus":
            dm_all = getattr(tm, "delta_minus_all", None)
            tm_all = getattr(tm, "t_minus_all", None)
            if dm_all is not None:
                dm_arr = np.asarray(dm_all, dtype=np.complex128)
                dl_minus = dm_arr[exact_idx] if exact_idx is not None else dm_arr.copy()
            elif tm_all is not None:
                tm_arr = np.asarray(tm_all, dtype=np.complex128)
                tm_sel = tm_arr[exact_idx] if exact_idx is not None else tm_arr
                t_korr_minus = _taris_tmatrix_to_korringa(
                    tm_sel, eff_tm_conv, t_units=tm_units, k_tilde_angstrom=k_tilde_taris
                )
                dl_minus = tmatrix_to_delta_l(t_korr_minus, convention="korringa")
            else:
                dl_minus = dl_plus.copy()
            dl, _ = _apply_so_l0_fallback(dl_minus, dl_plus)
            so_l0_fallback_applied = True
        else:
            dl = dl_plus
    else:
        n_p = int(getattr(tm, "n_prototypes", len(tm.table[0]) if orig_n_e > 0 else 0))
        max_l_tm = int(
            getattr(
                tm,
                "max_l_global",
                max((int(ent.lmax_used) for row in tm.table for ent in row), default=0),
            )
        )
        row_indices = exact_idx if exact_idx is not None else list(range(orig_n_e))
        dl_plus = np.zeros((n_e, n_p, max_l_tm + 1), dtype=np.complex128)
        dl_minus = np.zeros((n_e, n_p, max_l_tm + 1), dtype=np.complex128)
        for out_ie, src_ie in enumerate(row_indices):
            for ip in range(n_p):
                ent = tm.table[src_ie][ip]
                lu = min(int(ent.lmax_used) + 1, max_l_tm + 1)
                if hasattr(ent, "delta") and ent.delta is not None:
                    dl_plus[out_ie, ip, :lu] = np.asarray(ent.delta, dtype=np.complex128).ravel()[:lu]
                else:
                    t_korr_p = _taris_tmatrix_to_korringa(
                        np.asarray(ent.t, dtype=np.complex128).ravel()[:lu],
                        eff_tm_conv,
                        t_units=tm_units,
                        k_tilde_angstrom=k_tilde_taris[out_ie : out_ie + 1],
                    )
                    dl_plus[out_ie, ip, :lu] = tmatrix_to_delta_l(t_korr_p, convention="korringa")
                if spin_ch == "minus":
                    if hasattr(ent, "delta_minus") and ent.delta_minus is not None:
                        dl_minus[out_ie, ip, :lu] = np.asarray(ent.delta_minus, dtype=np.complex128).ravel()[
                            :lu
                        ]
                    elif hasattr(ent, "t_minus") and ent.t_minus is not None:
                        t_korr_m = _taris_tmatrix_to_korringa(
                            np.asarray(ent.t_minus, dtype=np.complex128).ravel()[:lu],
                            eff_tm_conv,
                            t_units=tm_units,
                            k_tilde_angstrom=k_tilde_taris[out_ie : out_ie + 1],
                        )
                        dl_minus[out_ie, ip, :lu] = tmatrix_to_delta_l(t_korr_m, convention="korringa")
                    else:
                        dl_minus[out_ie, ip, :lu] = dl_plus[out_ie, ip, :lu]
        if spin_ch == "minus":
            dl, _ = _apply_so_l0_fallback(dl_minus, dl_plus)
            so_l0_fallback_applied = True
        else:
            dl = dl_plus

    a2t = (
        np.ascontiguousarray(atom_to_type, dtype=np.int32).ravel()
        if atom_to_type is not None
        else np.asarray(mt.atom_to_proto, dtype=np.int32).ravel()
    )
    if cluster is not None and a2t.size != cluster.n_atoms:
        raise ValueError(
            f"Taris atom_to_proto length {a2t.size} does not match cluster.n_atoms={cluster.n_atoms}"
        )

    metadata: Dict[str, Any] = {}
    raw_v_mt0 = getattr(tm, "v_mt0_ev", None)
    if raw_v_mt0 is not None:
        metadata["v_mt0_ev_raw"] = float(raw_v_mt0)

    has_rad, rad_minus, rad_plus = _extract_taris_radial(
        rad, spin_ch=spin_ch, orig_n_e=orig_n_e, exact_idx=exact_idx
    )

    parsed: Dict[str, Any] = {
        "energies_ext_eV": e_ext,
        "k_tilde": k_tilde_taris,
        "delta_l": dl,
        "atom_to_type": a2t,
        "v_mt0_eV": float(v_mt0_eV),
        "has_radial": has_rad,
        "metadata": metadata,
    }

    if imfp_A is None:
        imfp_raw = np.asarray(getattr(tm, "imfp_angstrom", np.full(orig_n_e, 1e30)), dtype=np.float64).ravel()
        imfp_sel = imfp_raw[exact_idx] if exact_idx is not None else imfp_raw
        parsed["imfp_A"] = np.where(np.isfinite(imfp_sel) & (imfp_sel > 0.0), imfp_sel, 1e30)

    v0_snell_raw = getattr(tm, "v0_snell_ev", None)
    v0_snell_used = False
    if v0_snell_raw is not None and v0_eV is None:
        v0_snell_arr = np.asarray(v0_snell_raw, dtype=np.float64).ravel()
        if v0_snell_arr.size == orig_n_e and np.all(np.isfinite(v0_snell_arr)):
            parsed["v0_per_energy_eV"] = v0_snell_arr[exact_idx] if exact_idx is not None else v0_snell_arr
            # v0_snell_ev already references E_int = E_ext + v0_snell_ev; avoid double-subtracting v_mt0_eV.
            parsed["v_mt0_eV"] = 0.0
            v0_snell_used = True

    if has_rad and rad_minus is not None and rad_plus is not None:
        parsed["radial_dipole_minus"] = rad_minus
        parsed["radial_dipole_plus"] = rad_plus

    v0_pass: Optional[float]
    if v0_eV is not None:
        v0_pass = float(v0_eV)
    elif v0_snell_used:
        v0_pass = None
    else:
        v0_pass = float(cluster.V0_eV if cluster is not None else 10.0)

    eff_sym = _normalize_tmatrix_symmetry(
        tmatrix_symmetry
        if tmatrix_symmetry is not None
        else getattr(tm, "tmatrix_symmetry", getattr(taris_source, "tmatrix_symmetry", None)),
        default=TMATRIX_SYMMETRY_AUTO,
    )

    pt = to_korringa_phase_table(
        parsed,
        cluster=cluster,
        v0_eV=v0_pass,
        imfp_A=imfp_A,
        v_mt0_eV=0.0 if v0_snell_used else float(v_mt0_eV),
        target_energies_ext_eV=tgt_list,
        l_max=l_max,
        tmatrix_symmetry=eff_sym,
    )
    if (
        preserve_taris_k_tilde
        and tgt_list is None
        and imfp_A is None
        and v0_eV is None
        and k_tilde_taris.size == pt["k_tilde"].size
    ):
        pt["k_tilde"] = np.ascontiguousarray(k_tilde_taris, dtype=np.complex128)
    pt["has_radial"] = bool(has_rad)
    pt["spin_channel"] = spin_ch
    if so_l0_fallback_applied:
        pt["so_l0_fallback_applied"] = True
    if metadata:
        pt["metadata"] = metadata
    if keep_ptrs:
        raw_ptrs = _extract_raw_device_ptrs(taris_source)
        has_populated = (
            raw_ptrs is not None
            and int(raw_ptrs.get("d_k_eff") or 0) != 0
            and int(raw_ptrs.get("d_t_plus") or 0) != 0
        )
        if has_populated and raw_ptrs is not None:
            _validate_device_id_value(raw_ptrs.get("device_id"))
            _coerce_device_ptr(raw_ptrs.get("d_k_eff"), "d_k_eff", required=True)
            _coerce_device_ptr(raw_ptrs.get("d_t_plus"), "d_t_plus", required=True)
            if raw_ptrs.get("d_t_minus") is not None:
                _coerce_device_ptr(raw_ptrs.get("d_t_minus"), "d_t_minus", required=False)
            pt["taris_device_ptrs"] = dict(raw_ptrs)
        else:
            if require_device_ptrs:
                raise RuntimeError(
                    "TarisResult does not expose populated CUDA device pointers "
                    "(CPU-only result or missing .device_ptrs())"
                )
            pt["taris_device_ptrs"] = None
    return pt


def parse_feff_phase_file(path_or_str: Union[str, Path]) -> Dict[str, Any]:
    """Parse a FEFF6L / FEFF8 / FEFF10 ``phaseXX.dat`` file into complex phase shifts.

    Returns a dictionary containing:
      - ``ipot`` (int): unique potential index (0 = absorber, >=1 = scatterer).
      - ``l_max_file`` (int): maximum angular momentum in the file.
      - ``ne`` (int): number of energy points.
      - ``vint_eV`` (float | None): interstitial potential in eV (if present in header).
      - ``mu_eV`` (float | None): Fermi level Mu in eV (if present in header).
      - ``energies_eV`` (ndarray, shape (ne,)): energy relative to Mu (converted from Rydberg).
      - ``e_above_vint_eV`` (ndarray, shape (ne,)): energy above Vint = E + (Mu - Vint).
      - ``k_re_A_inv`` (ndarray, shape (ne,)): Re(p) converted from Bohr^-1 to A^-1.
      - ``k_im_A_inv`` (ndarray, shape (ne,)): Im(p) converted from Bohr^-1 to A^-1.
      - ``delta_l`` (ndarray, shape (ne, l_max_file + 1), complex128): complex phase shifts [rad].
    """
    _RYDBERG_EV = 13.605693122994
    _BOHR_A = 0.529177210903

    p = Path(path_or_str) if not isinstance(path_or_str, Path) else path_or_str
    text = (
        p.read_text(encoding="utf-8", errors="replace")
        if (isinstance(path_or_str, Path) or "\n" not in str(path_or_str))
        else str(path_or_str)
    )
    lines = text.splitlines()

    vint_ev: Optional[float] = None
    mu_ev: Optional[float] = None
    for ln in lines[:12]:
        if "Vint=" in ln or "Mu=" in ln:
            toks = ln.replace("=", " ").split()
            for j, tk in enumerate(toks[:-1]):
                if tk == "Vint":
                    try:
                        vint_ev = float(toks[j + 1])
                    except ValueError:
                        pass
                elif tk == "Mu":
                    try:
                        mu_ev = float(toks[j + 1])
                    except ValueError:
                        pass

    hdr_idx: Optional[int] = None
    for idx, ln in enumerate(lines):
        if "unique pot" in ln:
            hdr_idx = idx
            break
    if hdr_idx is None:
        raise ValueError("Invalid FEFF phase file: missing 'unique pot, lmax, ne' header.")

    hdr_toks = lines[hdr_idx].split()
    ipot = int(hdr_toks[0])
    ne = int(hdr_toks[2])

    energies_ev: List[float] = []
    re_p: List[float] = []
    im_p: List[float] = []
    deltas_all: List[List[complex]] = []

    cur = hdr_idx + 1
    while cur < len(lines) and len(energies_ev) < ne:
        if "energy" in lines[cur] and "eref" in lines[cur]:
            cur += 1
            if cur >= len(lines):
                break
            vals = lines[cur].split()
            energies_ev.append(float(vals[1]) * _RYDBERG_EV)
            re_p.append(float(vals[4]) / _BOHR_A)
            im_p.append(float(vals[5]) / _BOHR_A)
            cur += 1
            ph_floats: List[float] = []
            while cur < len(lines) and "energy" not in lines[cur]:
                s = lines[cur].strip()
                if s:
                    ph_floats.extend(float(x) for x in s.split())
                cur += 1
            n_l_row = len(ph_floats) // 2
            ph_c = [complex(ph_floats[2 * ell], ph_floats[2 * ell + 1]) for ell in range(n_l_row)]
            deltas_all.append(ph_c)
        else:
            cur += 1

    if not deltas_all:
        raise ValueError("Invalid FEFF phase file: no energy blocks parsed.")

    n_l_max = max(len(row) for row in deltas_all)
    delta_arr = np.zeros((len(deltas_all), n_l_max), dtype=np.complex128)
    for ie, row in enumerate(deltas_all):
        delta_arr[ie, : len(row)] = row

    e_arr = np.asarray(energies_ev, dtype=np.float64)
    offset_ev = float(mu_ev or 0.0) - float(vint_ev or 0.0)
    return {
        "ipot": ipot,
        "l_max_file": int(n_l_max - 1),
        "ne": len(deltas_all),
        "vint_eV": vint_ev,
        "mu_eV": mu_ev,
        "energies_eV": e_arr,
        "e_above_vint_eV": e_arr + offset_ev,
        "k_re_A_inv": np.asarray(re_p, dtype=np.float64),
        "k_im_A_inv": np.asarray(im_p, dtype=np.float64),
        "delta_l": delta_arr,
    }


def load_feff_scattering_inputs(
    phase_files: Union[Sequence[Union[str, Path]], Dict[Union[int, str], Union[str, Path]]],
    *,
    energies_ext_eV: Sequence[float],
    cluster: Cluster,
    v0_eV: Optional[float] = None,
    imfp_A: Optional[Union[float, Sequence[float]]] = None,
    l_max: Optional[int] = None,
    interp_mode: str = "k_re",
    atom_to_type: Optional[Sequence[int]] = None,
    radial_source: Optional[Dict[str, Any]] = None,
    tmatrix_symmetry: Optional[Union[int, str]] = None,
) -> Dict[str, Any]:
    """Load FEFF ``phaseXX.dat`` files into a ``korringa`` PhaseShiftTable.

    Parameters
    ----------
    phase_files : sequence or dict
        Either ``[emitter_phase_path, scatterer_phase_path]`` (e.g.
        ``["phase00.dat", "phase01.dat"]``) or a dict mapping species symbol
        or integer ``ipot`` to file path.
    interp_mode : {"k_re", "e_above_vint"}
        ``"k_re"`` (default) interpolates by matching real wavevector ``k_Re``
        computed from ``E_int = E_k + V0`` (unit-independent). ``"e_above_vint"``
        interpolates against ``E + (Mu - Vint)``.
    radial_source : dict, optional
        Another ``PhaseShiftTable`` (e.g. from Taris, EDAC, or Phagen) whose
        ``radial_dipole_minus`` / ``radial_dipole_plus`` are attached to the
        returned table. When omitted, unit radial matrix elements are used
        (``has_radial=False``; exact for normalized ``1s`` scans).
    """
    _HARTREE_EV = 27.211386245988
    _BOHR_A = 0.529177210903

    e_ext = np.asarray(energies_ext_eV, dtype=np.float64).ravel()
    if e_ext.size == 0:
        raise ValueError("energies_ext_eV must be non-empty.")
    v0 = float(cluster.V0_eV if v0_eV is None else v0_eV)
    lm = int(cluster.l_max if l_max is None else l_max)
    n_e = e_ext.size
    n_atoms = int(cluster.n_atoms)
    em_idx = int(cluster.emitter_index)

    if imfp_A is None:
        from korringa.slab import tpp2m_imfp_A

        imfp_arr = np.asarray(
            [float(tpp2m_imfp_A(float(e), material=cluster.symbols[em_idx])) for e in e_ext], dtype=np.float64
        )
    elif isinstance(imfp_A, (int, float, np.integer, np.floating)) and not isinstance(imfp_A, bool):
        imfp_arr = np.full(n_e, float(imfp_A), dtype=np.float64)
    else:
        imfp_arr = np.asarray(imfp_A, dtype=np.float64).ravel()
        if imfp_arr.size != n_e:
            raise ValueError(f"imfp_A length {imfp_arr.size} != energies_ext_eV length {n_e}")

    k_re_arr = np.sqrt(np.maximum(e_ext + v0, 1e-6) / (_HARTREE_EV * 0.5)) / _BOHR_A
    k_im_arr = 1.0 / (2.0 * np.maximum(imfp_arr, 1e-9))
    k_tilde = k_re_arr + 1j * k_im_arr

    parsed_list: List[Dict[str, Any]] = []
    if isinstance(phase_files, dict):
        key_to_type: Dict[Any, int] = {}
        for k, path in phase_files.items():
            key_to_type[k] = len(parsed_list)
            parsed_list.append(parse_feff_phase_file(path))
        if atom_to_type is not None:
            a2t = np.asarray(atom_to_type, dtype=np.int32).ravel()
        else:
            a2t = np.zeros(n_atoms, dtype=np.int32)
            for i in range(n_atoms):
                if i == em_idx and 0 in key_to_type:
                    a2t[i] = key_to_type[0]
                elif cluster.symbols[i] in key_to_type:
                    a2t[i] = key_to_type[cluster.symbols[i]]
                elif 1 in key_to_type:
                    a2t[i] = key_to_type[1]
                else:
                    a2t[i] = 0
    else:
        seq = list(phase_files)
        if not seq:
            raise ValueError("phase_files must be non-empty.")
        parsed_list = [parse_feff_phase_file(path) for path in seq]
        if atom_to_type is not None:
            a2t = np.asarray(atom_to_type, dtype=np.int32).ravel()
        elif len(parsed_list) >= 2:
            a2t = np.ones(n_atoms, dtype=np.int32)
            a2t[em_idx] = 0
        else:
            a2t = np.zeros(n_atoms, dtype=np.int32)

    if a2t.size != n_atoms:
        raise ValueError(f"atom_to_type length {a2t.size} != cluster.n_atoms {n_atoms}")

    n_types = len(parsed_list)
    delta_out = np.zeros((n_e, n_types, lm + 1), dtype=np.complex128)
    for tid, pd in enumerate(parsed_list):
        if interp_mode == "k_re":
            x_grid = pd["k_re_A_inv"]
            x_q = k_re_arr
        elif interp_mode == "e_above_vint":
            x_grid = pd["e_above_vint_eV"]
            x_q = e_ext + v0
        else:
            raise ValueError(f"Unknown interp_mode={interp_mode!r}; expected 'k_re' or 'e_above_vint'")
        order = np.argsort(x_grid)
        xg = x_grid[order]
        dg = pd["delta_l"][order]
        n_copy = min(lm + 1, dg.shape[1])
        for ell in range(n_copy):
            # FEFF wraps Re(delta_l) modulo pi (atan branch cut): unwrap with period=pi before interpolating.
            re_unwrapped = np.unwrap(dg[:, ell].real, period=np.pi)
            delta_out[:, tid, ell] = np.interp(x_q, xg, re_unwrapped) + 1j * np.interp(
                x_q, xg, dg[:, ell].imag
            )

    rad_minus = np.ones(n_e, dtype=np.complex128)
    rad_plus = np.ones(n_e, dtype=np.complex128)
    has_radial = False
    if radial_source is not None:
        rad_minus = np.asarray(radial_source["radial_dipole_minus"], dtype=np.complex128).copy()
        rad_plus = np.asarray(radial_source["radial_dipole_plus"], dtype=np.complex128).copy()
        has_radial = bool(radial_source.get("has_radial", True))

    out: Dict[str, Any] = {
        "energies_ext_eV": np.ascontiguousarray(e_ext, dtype=np.float64),
        "v0_per_energy_eV": np.full(n_e, v0, dtype=np.float64),
        "k_tilde": np.ascontiguousarray(k_tilde, dtype=np.complex128),
        "imfp_A": np.ascontiguousarray(imfp_arr, dtype=np.float64),
        "delta_l": np.ascontiguousarray(delta_out, dtype=np.complex128),
        "radial_dipole_minus": np.ascontiguousarray(rad_minus, dtype=np.complex128),
        "radial_dipole_plus": np.ascontiguousarray(rad_plus, dtype=np.complex128),
        "v_mt0_eV": 0.0,
        "v0_eV": v0,
        "atom_to_type": np.ascontiguousarray(a2t, dtype=np.int32),
        "l_max": lm,
        "has_radial": has_radial,
    }
    if tmatrix_symmetry is not None:
        out["tmatrix_symmetry"] = tmatrix_symmetry
    return out


def mix_scattering_inputs(
    base_pt: Dict[str, Any],
    *,
    tmatrix_from: Optional[Dict[str, Any]] = None,
    radial_from: Optional[Dict[str, Any]] = None,
    k_from: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return a copy of ``base_pt`` with selected components swapped from other PhaseShiftTables.

    Allows exact component-by-component ablation inside ``korringa``:
      - ``tmatrix_from``: replaces ``delta_l``, ``atom_to_type``, and ``l_max``.
      - ``radial_from``: replaces ``radial_dipole_minus``, ``radial_dipole_plus``, and ``has_radial``.
      - ``k_from``: replaces ``k_tilde``, ``v0_per_energy_eV``, ``v0_eV``, and ``imfp_A``.
    """
    out: Dict[str, Any] = {}
    for k, v in base_pt.items():
        if isinstance(v, np.ndarray):
            out[k] = v.copy()
        else:
            out[k] = v

    if tmatrix_from is not None:
        out["delta_l"] = np.asarray(tmatrix_from["delta_l"], dtype=np.complex128).copy()
        if "atom_to_type" in tmatrix_from:
            out["atom_to_type"] = np.asarray(tmatrix_from["atom_to_type"], dtype=np.int32).copy()
        if "l_max" in tmatrix_from:
            out["l_max"] = int(tmatrix_from["l_max"])
        if "tmatrix_symmetry" in tmatrix_from:
            out["tmatrix_symmetry"] = tmatrix_from["tmatrix_symmetry"]

    if radial_from is not None:
        out["radial_dipole_minus"] = np.asarray(
            radial_from["radial_dipole_minus"], dtype=np.complex128
        ).copy()
        out["radial_dipole_plus"] = np.asarray(radial_from["radial_dipole_plus"], dtype=np.complex128).copy()
        out["has_radial"] = bool(radial_from.get("has_radial", True))

    if k_from is not None:
        out["k_tilde"] = np.asarray(k_from["k_tilde"], dtype=np.complex128).copy()
        if "v0_per_energy_eV" in k_from:
            out["v0_per_energy_eV"] = np.asarray(k_from["v0_per_energy_eV"], dtype=np.float64).copy()
        if "v0_eV" in k_from:
            out["v0_eV"] = float(k_from["v0_eV"])
        if "imfp_A" in k_from:
            out["imfp_A"] = np.asarray(k_from["imfp_A"], dtype=np.float64).copy()

    return out


def normalize_external_phases(
    external_phases: Any,
    cluster: Optional[Cluster] = None,
) -> Optional[Dict[str, Any]]:
    """Normalize ``external_phases``: pass dict unchanged or convert a duck-typed ``TarisResult``."""
    if external_phases is None:
        return None
    if isinstance(external_phases, dict):
        return external_phases
    if is_taris_result(external_phases):
        return load_taris_scattering_inputs(external_phases, cluster=cluster)
    raise TypeError(
        "external_phases must be a korringa PhaseShiftTable dict or a duck-typed TarisResult object"
    )


__all__ = [
    "TMATRIX_SYMMETRY_AUTO",
    "TMATRIX_SYMMETRY_NONE",
    "TMATRIX_SYMMETRY_RECIPROCAL_ORBITAL",
    "TMATRIX_SYMMETRY_RECIPROCAL_KRAMERS",
    "generate_phagen_input",
    "generate_msspec_spec_input",
    "generate_msspec_script",
    "parse_phagen_tl",
    "parse_msspec_output",
    "format_edac_phase_file",
    "write_edac_phase_file",
    "format_edac_rmat_file",
    "write_edac_rmat_file",
    "parse_edac_phase_file",
    "parse_edac_rmat_file",
    "generate_edac_deck",
    "parse_edac_deck",
    "parse_edac_output",
    "format_mscd_phase_file",
    "write_mscd_phase_file",
    "parse_mscd_phase_file",
    "format_mscd_rmat_file",
    "write_mscd_rmat_file",
    "parse_mscd_rmat_file",
    "generate_mscd_deck",
    "parse_mscd_deck",
    "parse_mscd_output",
    "tmatrix_to_delta_l",
    "delta_l_to_tmatrix",
    "to_korringa_phase_table",
    "build_phase_table_from_tmatrix",
    "load_mscd_scattering_inputs",
    "load_edac_scattering_inputs",
    "load_phagen_scattering_inputs",
    "parse_feff_phase_file",
    "load_feff_scattering_inputs",
    "mix_scattering_inputs",
    "is_taris_result",
    "taris_cluster_to_korringa",
    "korringa_cluster_to_taris",
    "load_taris_bundle",
    "load_taris_scattering_inputs",
    "extract_taris_device_view",
    "normalize_external_phases",
]
