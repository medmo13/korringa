#!/usr/bin/env python3
"""Single-source declarative ExperimentSpecs and verified cluster builders.

Eliminates copy-paste parameter drift across benchmark scripts. Every grounded
solid/2D benchmark imports its immutable ``ExperimentSpec`` (DOI, provenance file,
typed ``Beamline``, ``V0``, ``T_D``, domains, expected coordination, and bond-length
window) and certified cluster builder from this module.
"""

from __future__ import annotations

import os as _os
_EXT = _os.environ.get("KORRINGA_EXT_ROOT", str(__import__("pathlib").Path(__file__).resolve().parent / "data")) + "/"
_ART = _os.environ.get("KORRINGA_ART_DIR", str(__import__("pathlib").Path(__file__).resolve().parent / "final_v050"))

import math
from pathlib import Path
import sys
from typing import Callable, Dict, List, Tuple
import zipfile

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_PY_DIR = _REPO_ROOT / "python"
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import korringa as kp
from korringa.verify import (
    AttenuationOwner,
    ExperimentSpec,
    FixedLinearPol,
    GoniometerLinearPol,
    UnpolarizedBeam,
    VerifiedCluster,
    verify_cluster,
)

_HBNNI_ZIP = Path(_EXT + "hbnni-data.zip")


# ---------------------------------------------------------------------------
# Single-Source Immutable Experiment Specifications
# ---------------------------------------------------------------------------

SPECS: Dict[str, ExperimentSpec] = {
    "co_ni100": ExperimentSpec(
        name="co_ni100",
        doi="10.1016/S0039-6028(03)00523-3",
        source_file="DATA_CONI_CSV (Hoeft 2003)",
        reference_code="EDAC MT",
        core_level="1s",
        V0_eV=10.5,
        temperature_K=300.0,
        beamline=FixedLinearPol(pol_theta_deg=30.0, pol_phi_deg=0.0, fixed_crystal=True),
        debye_overrides=(("C", 450.0), ("O", 450.0), ("Ni", 450.0)),
        expected_cn=2,
        expected_nn_range_A=(1.10, 1.85),
        attenuation_owner=AttenuationOwner.ENGINE_INTERNAL,
        notes="c(2x2)-CO/Ni(100), d_Ni-C=1.80 A, d_C-O=1.13 A, R=6.8 A (N=56).",
    ),
    "hbn_ni111": ExperimentSpec(
        name="hbn_ni111",
        doi="10.1103/PhysRevB.64.245420",
        source_file="hbnni-data.zip:export/hbnni0027xpd399.xyz",
        reference_code="EDAC MT",
        core_level="1s",
        V0_eV=10.5,
        temperature_K=300.0,
        beamline=FixedLinearPol(pol_theta_deg=30.0, pol_phi_deg=0.0, fixed_crystal=True),
        debye_overrides=(("N", 450.0), ("B", 450.0), ("Ni", 450.0)),
        expected_cn=4,
        expected_nn_range_A=(1.40, 2.30),
        attenuation_owner=AttenuationOwner.ENGINE_INTERNAL,
        notes="Published Muntwiler/Osterwalder hbnni0027xpd399.xyz cluster (N=50).",
    ),
    "hbn_ni111_osterwalder": ExperimentSpec(
        name="hbn_ni111_osterwalder",
        doi="10.1016/0039-6028(95)00249-X",
        source_file="hbnni-data.zip:export/hbnni0027xpd399.xyz",
        reference_code="EDAC (Taris ph) + Ref MT",
        core_level="1s",
        V0_eV=10.5,
        temperature_K=300.0,
        beamline=FixedLinearPol(pol_theta_deg=30.0, pol_phi_deg=0.0, fixed_crystal=True),
        debye_overrides=(("N", 450.0), ("B", 450.0), ("Ni", 450.0)),
        expected_cn=4,
        expected_nn_range_A=(1.40, 2.30),
        attenuation_owner=AttenuationOwner.ENGINE_INTERNAL,
        notes="Exact hbnni0027xpd399.xyz; padded E_k avoids dv0 clamping; NaN gap at 107 eV.",
    ),
    "blg_sic0001": ExperimentSpec(
        name="blg_sic0001",
        doi="10.1038/s41598-018-28402-0",
        source_file="blg_ab_bot_azl_R8/calc/input/spec.dat",
        reference_code="EDAC MT",
        core_level="1s",
        V0_eV=16.5,
        temperature_K=300.0,
        beamline=UnpolarizedBeam(light_theta_deg=-55.0, light_phi_deg=0.0, fixed_crystal=False),
        debye_overrides=(("C", 450.0),),
        domains_deg=(0.0, 60.0),
        expected_cn=3,
        expected_nn_range_A=(1.40, 1.45),
        attenuation_owner=AttenuationOwner.ENGINE_INTERNAL,
        notes="Unpolarized Mg Ka (IPOL=0, THLUM=-55 deg), AB+BA 60 deg twin, z_surf=+3.48 A on bot layer.",
    ),
    "mos2_au111_bana2018": ExperimentSpec(
        name="mos2_au111_bana2018",
        doi="10.1021/acsnano.8b02424",
        source_file="mos2_bana2018_chi.npz",
        reference_code="EDAC MT",
        core_level="3d",
        V0_eV=6.0,
        temperature_K=300.0,
        beamline=GoniometerLinearPol(light_theta_deg=70.0, light_phi_deg=0.0),
        debye_overrides=(("Mo", 450.0), ("S", 500.0)),
        domains_deg=(0.0, 120.0, 240.0),
        expected_cn=6,
        expected_nn_range_A=(2.35, 2.48),
        attenuation_owner=AttenuationOwner.ENGINE_INTERNAL,
        notes="1H-MoS2 monolayer (a=3.170 A, z_S=1.585 A, R=10.0 A, l_max=14, theta_cut=48 deg).",
    ),
    "ws2_au111_bignardi2019": ExperimentSpec(
        name="ws2_au111_bignardi2019",
        doi="10.1088/2053-1583/ab2e7b",
        source_file="ws2_exp_luma.npz (chi_orange only)",
        reference_code="EDAC MT",
        core_level="4f",
        V0_eV=8.0,
        temperature_K=300.0,
        beamline=GoniometerLinearPol.from_edac_beta(70.0),
        debye_overrides=(("W", 400.0), ("S", 500.0)),
        domains_deg=(0.0, 120.0, 240.0),
        expected_cn=6,
        expected_nn_range_A=(2.35, 2.45),
        attenuation_owner=AttenuationOwner.ENGINE_INTERNAL,
        notes="1H-WS2 monolayer (a=3.153 A, z_S=1.571 A, R=8.0 A, l_max=12, theta_cut=48 deg).",
    ),
    "beta12_borophene_ag111": ExperimentSpec(
        name="beta12_borophene_ag111",
        doi="10.1016/j.surfin.2024.104791",
        source_file="surfin_2024_borophene_fulltext.txt",
        reference_code="EDAC_14P (shared Taris atom_to_type phases)",
        core_level="1s",
        V0_eV=10.0,
        temperature_K=0.0,
        beamline=FixedLinearPol(pol_theta_deg=0.0, pol_phi_deg=0.0, fixed_crystal=True),
        domains_deg=(0.0, 120.0, 240.0),
        expected_cn=6,
        expected_nn_range_A=(1.68, 1.72),
        attenuation_owner=AttenuationOwner.ENGINE_INTERNAL,
        notes="beta12 (1xsqrt(3)) cell (a=2.948 A, b=5.106 A, B-B=1.702 A, d_B-Ag=2.35 A).",
    ),
}


# ---------------------------------------------------------------------------
# Certified Cluster Builders
# ---------------------------------------------------------------------------

def build_co_ni100(radius_A: float = 6.8, d_nc: float = 1.80, l_max: int = 7) -> VerifiedCluster:
    sp = SPECS["co_ni100"]
    a = 3.524
    h = a / 2.0
    c_pos = np.array([0.0, 0.0, d_nc])
    o_pos = c_pos + np.array([0.0, 0.0, 1.13])
    pos, sym = [c_pos, o_pos], ["C", "O"]
    for dx, dy in ((a, 0.0), (-a, 0.0), (0.0, a), (0.0, -a)):
        pos.append(c_pos + [dx, dy, 0.0]); sym.append("C")
        pos.append(o_pos + [dx, dy, 0.0]); sym.append("O")
    n = int(radius_A / h) + 2
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            for k in range(-2 * n, 1):
                if (i + j + k) % 2:
                    continue
                p = np.array([i * h, j * h, k * h])
                if np.linalg.norm(p - c_pos) <= radius_A:
                    pos.append(p); sym.append("Ni")
    cl = kp.Cluster(np.asarray(pos) - c_pos, sym, emitter_index=0, l_max=l_max, z_surf=1.13, V0_eV=sp.V0_eV, temperature_K=sp.temperature_K, core_level=sp.core_level)
    return verify_cluster(cl, expected_cn=sp.expected_cn, expected_nn_range_A=sp.expected_nn_range_A, nn_cutoff_A=2.0, attenuation_owner=sp.attenuation_owner, domains_deg=sp.domains_deg)


def build_hbn_ni111(l_max: int = 6) -> VerifiedCluster:
    sp = SPECS["hbn_ni111"]
    if not _HBNNI_ZIP.exists():
        raise FileNotFoundError(f"Missing required reference zip: {_HBNNI_ZIP}")
    with zipfile.ZipFile(_HBNNI_ZIP, "r") as zf:
        xyz = zf.read("export/hbnni0027xpd399.xyz").decode().splitlines()[2:]
        syms, coords = zip(*[(p[0], [float(p[1]), float(p[2]), float(p[3])]) for ln in xyz if len(p := ln.split()) >= 4])
    pos = np.asarray(coords, dtype=np.float64)
    em_idx = int(np.argmin(np.linalg.norm(pos, axis=1)))
    cl = kp.Cluster(pos, list(syms), emitter_index=em_idx, l_max=l_max, z_surf=0.0, V0_eV=sp.V0_eV, temperature_K=sp.temperature_K, core_level=sp.core_level)
    return verify_cluster(cl, expected_cn=sp.expected_cn, expected_nn_range_A=sp.expected_nn_range_A, nn_cutoff_A=2.4, attenuation_owner=sp.attenuation_owner, domains_deg=sp.domains_deg)


def build_blg_sic0001(emitter_layer: str = "bot", sublattice: str = "A", radius_A: float = 8.0, l_max: int = 9) -> VerifiedCluster:
    sp = SPECS["blg_sic0001"]
    a, d_layer = 2.46, 3.48
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0])
    b_shift = (a1 + a2) / 3.0
    pts = []
    for n1 in range(-6, 7):
        for n2 in range(-6, 7):
            rc = n1 * a1 + n2 * a2
            pts.append(rc)
            pts.append(rc + b_shift)
            pts.append(rc + np.array([0.0, 0.0, -d_layer]))
            pts.append(rc - b_shift + np.array([0.0, 0.0, -d_layer]))
    z_t = 0.0 if emitter_layer == "top" else -d_layer
    em_o = np.array([0.0, 0.0, z_t])
    if sublattice == "B":
        em_o += b_shift if emitter_layer == "top" else -b_shift
    kept = []
    em_idx, best_d = 0, 1e9
    for p in pts:
        rel = p - em_o
        d = float(np.linalg.norm(rel))
        if d <= radius_A:
            if d < best_d:
                best_d, em_idx = d, len(kept)
            kept.append(rel)
    z_surf_rel = 0.0 if emitter_layer == "top" else d_layer
    cl = kp.Cluster(np.asarray(kept, dtype=np.float64), ["C"] * len(kept), emitter_index=em_idx, l_max=l_max, z_surf=z_surf_rel, V0_eV=sp.V0_eV, temperature_K=sp.temperature_K, core_level=sp.core_level)
    return verify_cluster(cl, expected_cn=sp.expected_cn, expected_nn_range_A=sp.expected_nn_range_A, nn_cutoff_A=2.0, attenuation_owner=sp.attenuation_owner, domains_deg=sp.domains_deg)


def build_tmd(spec_key: str, metal: str, a_A: float, z_s: float, radius_A: float, l_max: int) -> VerifiedCluster:
    sp = SPECS[spec_key]
    a1 = np.array([a_A, 0.0, 0.0])
    a2 = np.array([0.5 * a_A, 0.5 * math.sqrt(3.0) * a_A, 0.0])
    s_shift = (a1 + a2) / 3.0
    pos, sym = [], []
    n_rng = int(math.ceil(radius_A / a_A)) + 2
    for n1 in range(-n_rng, n_rng + 1):
        for n2 in range(-n_rng, n_rng + 1):
            rc = n1 * a1 + n2 * a2
            for p, s in (
                (rc, metal),
                (rc + s_shift + np.array([0.0, 0.0, z_s]), "S"),
                (rc + s_shift + np.array([0.0, 0.0, -z_s]), "S"),
            ):
                if np.linalg.norm(p) <= radius_A:
                    pos.append(p); sym.append(s)
    pos_arr = np.asarray(pos, dtype=np.float64)
    em_idx = int(np.argmin(np.linalg.norm(pos_arr, axis=1)))
    cl = kp.Cluster(pos_arr, sym, emitter_index=em_idx, l_max=l_max, z_surf=z_s, V0_eV=sp.V0_eV, temperature_K=sp.temperature_K, core_level=sp.core_level)
    return verify_cluster(cl, expected_cn=sp.expected_cn, expected_nn_range_A=sp.expected_nn_range_A, nn_cutoff_A=2.7, attenuation_owner=sp.attenuation_owner, domains_deg=sp.domains_deg)


def build_beta12_borophene(site_cn: int = 6, radius_A: float = 6.2, buckling_A: float = 0.0, l_max: int = 8) -> VerifiedCluster:
    sp = SPECS["beta12_borophene_ag111"]
    a = 2.948
    b = math.sqrt(3.0) * a
    d_ag = a * math.sqrt(2.0 / 3.0)
    d_b_ag = 2.35
    b_sites = [
        (0.5, 1.0 / 6.0, 4),
        (0.0, 1.0 / 3.0, 5),
        (0.5, 0.5,       6),
        (0.0, 2.0 / 3.0, 5),
        (0.5, 5.0 / 6.0, 4),
    ]
    z_off = {6: -0.5 * buckling_A, 5: 0.0, 4: +0.5 * buckling_A}
    em_u, em_v, _ = next(s for s in b_sites if s[2] == site_cn)
    em_xy = np.array([em_u * a, em_v * b])
    em_z = d_b_ag + z_off[site_cn]
    pos: List[List[float]] = []
    sym: List[str] = []
    for ix in range(-3, 4):
        for iy in range(-2, 3):
            for u, v, cn in b_sites:
                p = np.array([(ix + u) * a - em_xy[0], (iy + v) * b - em_xy[1], d_b_ag + z_off[cn] - em_z])
                if float(np.linalg.norm(p)) <= radius_A + 1e-6:
                    pos.append(p.tolist()); sym.append("B")
    a1 = np.array([a, 0.0])
    a2 = np.array([0.5 * a, 0.5 * math.sqrt(3.0) * a])
    for il in range(2):
        z = -il * d_ag - em_z
        sh = (il % 3) * (a1 + a2) / 3.0
        for i in range(-4, 5):
            for j in range(-4, 5):
                xy = i * a1 + j * a2 + sh - em_xy
                p = np.array([xy[0], xy[1], z])
                if float(np.linalg.norm(p)) <= radius_A + 1e-6:
                    pos.append(p.tolist()); sym.append("Ag")
    pos_arr = np.asarray(pos, dtype=np.float64)
    em_idx = int(np.argmin(np.linalg.norm(pos_arr, axis=1)))
    z_surf = max(float(np.max(pos_arr[:, 2])) + 0.3, 0.3)
    cl = kp.Cluster(pos_arr, sym, emitter_index=em_idx, l_max=l_max, z_surf=z_surf, V0_eV=sp.V0_eV, temperature_K=sp.temperature_K, core_level=sp.core_level)
    return verify_cluster(cl, expected_cn=site_cn, expected_nn_range_A=sp.expected_nn_range_A, nn_cutoff_A=1.95, attenuation_owner=sp.attenuation_owner, domains_deg=sp.domains_deg)


def certify_all_specs() -> Dict[str, VerifiedCluster]:
    """Build and verify every canonical grounded solid/2D cluster specification."""
    builders: List[Tuple[str, Callable[[], VerifiedCluster]]] = [
        ("co_ni100", lambda: build_co_ni100()),
        ("hbn_ni111", lambda: build_hbn_ni111()),
        ("hbn_ni111_osterwalder", lambda: build_hbn_ni111()),
        ("blg_sic0001", lambda: build_blg_sic0001(emitter_layer="bot", sublattice="A")),
        ("mos2_au111_bana2018", lambda: build_tmd("mos2_au111_bana2018", "Mo", 3.170, 1.585, 10.0, 14)),
        ("ws2_au111_bignardi2019", lambda: build_tmd("ws2_au111_bignardi2019", "W", 3.153, 1.571, 8.0, 12)),
        ("beta12_borophene_ag111", lambda: build_beta12_borophene(site_cn=6)),
    ]
    certs: Dict[str, VerifiedCluster] = {}
    for key, fn in builders:
        if key.startswith("hbn_ni111") and not _HBNNI_ZIP.exists():
            continue
        vc = fn()
        certs[key] = vc
        print(f"  [PASS] {key:24s} hash={SPECS[key].content_hash()} | {vc.summary()}")
    return certs


if __name__ == "__main__":
    print(f"Certifying {len(SPECS)} single-source benchmark specifications...")
    out = certify_all_specs()
    print(f"CERTIFIED: {len(out)}/{len(SPECS)} specifications passed all invariants.")
