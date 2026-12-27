"""Decoupled pure-Python state, VRAM estimator, runner, and code generator for ``korringa`` TUI.

Strictly free of ``textual`` and ``matplotlib`` imports so every preset, cluster
builder, memory estimate, simulation pipeline, result loader, and reproducible script
generator can run headless and be unit-tested cleanly.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Optional, Tuple, Union

import numpy as np

import korringa
from korringa.crystal import Cluster

DEFAULT_VRAM_TOTAL_MIB = 3772.75  # RTX A500 reference budget

PRESET_NAMES: tuple[str, ...] = (
    "Cu(111)",
    "Ag(111)",
    "MgO(001)",
    "Cu(001)",
    "Taris Slab (hkl)",
    "File → Cleave (hkl)",
    "Custom JSON/Cluster",
)

TARIS_CRYSTALS: tuple[str, ...] = (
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
POTENTIAL_BACKENDS: tuple[str, ...] = ("taris", "builtin")
RELATIVITY_MODES: tuple[str, ...] = ("scalar", "nonrel")
MT_RULES: tuple[str, ...] = ("norman", "touching", "afolp", "norman_charge")
MOD_OP_KINDS: tuple[str, ...] = (
    "adsorbate",
    "vacancy",
    "substitutional",
    "relax_layer",
    "interstitial",
    "voronoi_es",
)
ADSORBATE_SITES: tuple[str, ...] = ("ontop", "bridge", "hollow", "fcc", "hcp")
BEAMLINE_KINDS: tuple[str, ...] = ("fixed_linear", "goniometer_linear", "unpolarized", "circular")

SCAN_TYPES: tuple[str, ...] = (
    "polar",
    "azimuthal",
    "stereographic",
    "energy",
)

CLUSTER_SHAPES: tuple[str, ...] = (
    "hemisphere",
    "cylinder",
    "paraboloid",
    "sphere",
)

SOLVER_METHODS: tuple[str, ...] = (
    "auto",
    "single_scattering",
    "dense_lu",
    "dense_lu_fp16",
    "fgmres_p3_ord2",
    "fgmres_p2_core",
    "cbs",
    "edgedp",
    "sym_ldl",
    "cocg",
    "bicgstab_tree",
    "fgmres_tree",
    "fgmres_pmultigrid",
    "outward_sweep",
    "fgmres_sweep",
    "renorm_series_omega",
    "edgedp_dag",
    "block_pcocr",
    "block_pcocr_startree",
)

DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda")
PRECISIONS: tuple[str, ...] = ("mixed", "fp64", "fp32")
FORMULATIONS: tuple[str, ...] = ("auto", "forward", "reciprocity")
PROPAGATORS: tuple[str, ...] = ("auto", "pair_rtr", "shell_gemm", "fmm", "edgedp")
XC_MODELS: tuple[str, ...] = ("hedin_lundqvist_complex", "hedin_lundqvist_real", "xalpha")
IMFP_MODELS: tuple[str, ...] = ("tpp2m", "hedin_lundqvist", "seah_dench")
SCREENING_MODELS: tuple[str, ...] = ("neutral", "zplus1", "slater_transition")
MPSE_ELF_PRESETS: tuple[str, ...] = ("Cu", "Al", "Au", "Si", "MgO", "Diamond")

BOHR_TO_ANGSTROM = 0.529177210903
RY_TO_EV = 13.605693122994


@dataclass
class TUIState:
    """Declarative snapshot of all workbench configuration parameters."""

    # Cluster / structure
    preset: str = "Cu(111)"
    custom_path: str = ""
    radius_A: float = 5.5
    depth_A: float = 4.5
    shape: str = "hemisphere"
    core_level: str = "3p"
    emitter_depth_layers: int = 1
    emitter_symbol: str = "O"
    l_max: int = 6
    temperature_K: float = 300.0
    V0_eV: float = 10.5

    # Solver / physics / hardware
    scan_type: str = "polar"
    formulation: str = "auto"
    solver_method: str = "auto"
    propagator: str = "auto"
    device: str = "auto"
    precision: str = "mixed"
    xc_model: str = "hedin_lundqvist_complex"
    imfp_model: str = "tpp2m"
    emitter_screening: str = "neutral"
    tol: float = 1e-4
    thermal_tmatrix: bool = True

    # Scan grid parameters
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
    phi_step_deg: float = 10.0
    n_theta: int = 13
    n_phi: int = 24

    # Unified Taris Slab / ModOp builder fields
    taris_formula: str = "Cu"
    taris_crystal: str = "fcc"
    taris_facet: str = "1,1,1"
    taris_layers: int = 4
    mod_ops: list[dict[str, Any]] = field(default_factory=list)

    # Unified Taris potential fields (Debye T_D kept distinct from sample temperature T!)
    potential_backend: str = "taris"
    relativity: str = "scalar"
    mt_rule: str = "norman"
    debye_K: float = 343.0
    domains_deg: str = ""
    empty_spheres: bool = False

    # Taris diagnostics (BO empty spheres & MPSE/GW optical poles)
    bo_max_es: int = 8
    bo_n_init: int = 3
    bo_n_iter: int = 4
    mpse_preset: str = "Cu"
    mpse_n_poles: int = 12

    # Typed beamline fields
    beamline_kind: str = "fixed_linear"
    pol_theta_deg: float = 90.0
    pol_phi_deg: float = 0.0
    beta_deg: float = 70.0
    helicity: int = 1

    # Export
    export_dir: str = "./korringa_tui_out"


def load_cluster_file(path: Union[str, Path]) -> Cluster:
    """Load a custom ``Cluster`` from JSON, XYZ, CIF, or POSCAR/VASP file."""
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"Cluster file not found: {p}")
    suf = p.suffix.lower()
    if suf == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {p}, got {type(data).__name__}")
        return Cluster.from_dict(data)
    if suf in (".xyz", ".extxyz"):
        return Cluster.from_xyz(p)
    if suf == ".cif":
        return Cluster.from_cif(p)
    if suf in (".vasp", ".poscar") or p.name.upper() in ("POSCAR", "CONTCAR"):
        return Cluster.from_poscar(p)
    raise ValueError(
        f"Unsupported cluster file format {suf!r}; use .json, .xyz, .extxyz, .cif, or POSCAR/.vasp"
    )


def build_cluster(state: TUIState) -> Cluster:
    """Build a ``korringa.Cluster`` from the current ``TUIState`` (including any ``mod_ops``)."""
    return state_to_job(state).sample.build()


def _parse_facet_tuple(raw: str) -> tuple[int, int, int]:
    parts = [
        p.strip()
        for p in str(raw).replace("(", "").replace(")", "").replace(" ", ",").split(",")
        if p.strip()
    ]
    if len(parts) == 1 and len(parts[0]) == 3 and parts[0].lstrip("-").isdigit():
        return (int(parts[0][0]), int(parts[0][1]), int(parts[0][2]))
    if len(parts) != 3:
        return (1, 1, 1)
    return (int(parts[0]), int(parts[1]), int(parts[2]))


def _parse_domains_tuple(raw: str) -> tuple[float, ...]:
    txt = str(raw or "").strip()
    if not txt:
        return ()
    out = []
    for part in txt.replace(";", ",").split(","):
        p = part.strip()
        if p:
            out.append(float(p))
    return tuple(out)


def _build_beamline(state: TUIState) -> Any:
    from korringa.verify import CircularBeam, FixedLinearPol, GoniometerLinearPol, UnpolarizedBeam

    kind = str(state.beamline_kind).strip().lower()
    if kind == "unpolarized":
        return UnpolarizedBeam(
            light_theta_deg=float(state.pol_theta_deg),
            light_phi_deg=float(state.pol_phi_deg),
            fixed_crystal=False,
        )
    if kind == "goniometer_linear":
        return GoniometerLinearPol(
            light_theta_deg=-float(state.beta_deg), light_phi_deg=float(state.pol_phi_deg)
        )
    if kind == "circular":
        hel = -1 if int(state.helicity) < 0 else 1
        return CircularBeam(
            helicity=hel, light_theta_deg=float(state.pol_theta_deg), light_phi_deg=float(state.pol_phi_deg)
        )
    return FixedLinearPol(
        pol_theta_deg=float(state.pol_theta_deg), pol_phi_deg=float(state.pol_phi_deg), fixed_crystal=True
    )


def state_to_job(state: TUIState) -> Any:
    """Convert ``TUIState`` into a unified ``korringa.dsl.Job`` (Korringa + Taris)."""
    from korringa.dsl import Job, PotentialSpec, ProbeSpec, StructureSpec
    from korringa.workflow import Capture, Engine

    preset = state.preset.strip()
    depth = float(state.depth_A) if state.depth_A and state.depth_A > 0 else None
    if preset == "Taris Slab (hkl)":
        sample = StructureSpec.slab(
            state.taris_formula.strip() or "Cu",
            facet=_parse_facet_tuple(state.taris_facet),
            layers=max(1, int(state.taris_layers)),
            radius_A=max(2.5, float(state.radius_A)),
            depth_A=depth,
            shape=state.shape if state.shape in CLUSTER_SHAPES else "hemisphere",
            crystalstructure=state.taris_crystal,
            core_level=state.core_level.strip() or "2p",
            l_max=max(1, min(20, int(state.l_max))),
            v0_ev=float(state.V0_eV),
            temperature_K=max(0.0, float(state.temperature_K)),
        )
        sample.mod_ops = [dict(o) for o in state.mod_ops]
    elif preset == "File → Cleave (hkl)":
        sample = StructureSpec(
            mode="taris_builder",
            name=Path(state.custom_path).stem or "cleaved",
            source_mode="file_cleave",
            formula=state.custom_path.strip(),
            facet=_parse_facet_tuple(state.taris_facet),
            layers=max(1, int(state.taris_layers)),
            radius_A=max(2.5, float(state.radius_A)),
            depth_A=depth,
            shape=state.shape if state.shape in CLUSTER_SHAPES else "hemisphere",
            core_level=state.core_level.strip() or "1s",
            l_max=max(1, min(20, int(state.l_max))),
            v0_ev=float(state.V0_eV),
            temperature_K=max(0.0, float(state.temperature_K)),
            mod_ops=[dict(o) for o in state.mod_ops],
        )
    elif preset == "Custom JSON/Cluster":
        sample = StructureSpec.from_file(
            state.custom_path.strip(),
            core_level=state.core_level.strip() or "1s",
            l_max=max(1, min(20, int(state.l_max))),
            v0_ev=float(state.V0_eV),
            temperature_K=max(0.0, float(state.temperature_K)),
        )
        sample.mod_ops = [dict(o) for o in state.mod_ops]
    else:
        sample = StructureSpec.preset(
            preset,
            radius_A=max(2.5, float(state.radius_A)),
            depth_A=depth,
            shape=state.shape if state.shape in CLUSTER_SHAPES else "hemisphere",
            core_level=state.core_level.strip() or "3p",
            emitter_depth_layers=max(1, int(state.emitter_depth_layers)),
            emitter_symbol=state.emitter_symbol.strip() or "O",
            l_max=max(1, min(20, int(state.l_max))),
            v0_ev=float(state.V0_eV),
            temperature_K=max(0.0, float(state.temperature_K)),
        )
        sample.mod_ops = [dict(o) for o in state.mod_ops]
    sample.domains_deg = _parse_domains_tuple(state.domains_deg)

    if state.potential_backend == "taris":
        potential = PotentialSpec.taris(
            xc=state.xc_model,
            relativity=state.relativity,
            mt_rule=state.mt_rule,
            imfp_model=state.imfp_model,
            core_hole=state.emitter_screening,
            v0_ev=float(state.V0_eV),
            debye_k=float(state.debye_K),
            empty_spheres=bool(state.empty_spheres),
            thermal_tmatrix=bool(state.thermal_tmatrix),
        )
    else:
        potential = PotentialSpec.builtin(
            xc=state.xc_model,
            imfp_model=state.imfp_model,
            core_hole=state.emitter_screening,
            v0_ev=float(state.V0_eV),
            debye_k=float(state.debye_K),
            thermal_tmatrix=bool(state.thermal_tmatrix),
        )

    bl = _build_beamline(state)
    sc = state.scan_type.strip().lower()
    if sc == "stereographic":
        probe = ProbeSpec.stereographic(
            core_level=state.core_level.strip() or "3p",
            energy_eV=float(state.energy_eV),
            theta_max_deg=max(5.0, min(85.0, float(state.theta_max_deg))),
            n_theta=max(3, int(state.n_theta)),
            n_phi=max(4, int(state.n_phi)),
            phi_max_deg=float(state.phi_max_deg),
            beamline=bl,
        )
    elif sc == "azimuthal":
        probe = ProbeSpec.azimuthal(
            core_level=state.core_level.strip() or "3p",
            energy_eV=float(state.energy_eV),
            theta_deg=float(state.theta_max_deg if state.theta_max_deg > 0 else 45.0),
            phi=(float(state.phi_min_deg), float(state.phi_max_deg), max(0.5, float(state.phi_step_deg))),
            beamline=bl,
        )
    elif sc == "energy":
        probe = ProbeSpec.energy(
            core_level=state.core_level.strip() or "3p",
            energies=(
                max(5.0, float(state.e_min_eV)),
                max(float(state.e_min_eV) + 5.0, float(state.e_max_eV)),
                max(1.0, float(state.e_step_eV)),
            ),
            theta_deg=float(state.theta_min_deg),
            phi_deg=float(state.phi_deg),
            beamline=bl,
        )
    else:
        probe = ProbeSpec.polar(
            core_level=state.core_level.strip() or "3p",
            energy_eV=float(state.energy_eV),
            theta=(
                float(state.theta_min_deg),
                float(state.theta_max_deg),
                max(0.5, float(state.theta_step_deg)),
            ),
            phi_deg=float(state.phi_deg),
            beamline=bl,
        )

    method_map = {
        "auto": "Auto",
        "single_scattering": "SingleScattering",
        "dense_lu": "DenseLU",
        "dense_lu_fp16": "DenseLU_FP16",
        "fgmres_p3_ord2": "FGMRES_P3_Ord2",
        "fgmres_p2_core": "FGMRES_P2_Core",
        "cbs": "CBS",
        "edgedp": "EdgeDP",
        "sym_ldl": "SymLDL",
        "cocg": "COCG",
        "bicgstab_tree": "BiCGSTAB_Tree",
        "fgmres_tree": "FGMRES_Tree",
        "fgmres_pmultigrid": "FGMRES_PMultigrid",
        "outward_sweep": "OutwardSweep",
        "fgmres_sweep": "FGMRES_Sweep",
        "renorm_series_omega": "RenormSeries_Omega",
        "edgedp_dag": "EdgeDP_DAG",
        "block_pcocr": "Block_PCOCR",
        "block_pcocr_startree": "Block_PCOCR_StarTree",
    }
    prop_map = {
        "auto": "Auto",
        "pair_rtr": "PairRTR",
        "shell_gemm": "ShellGEMM",
        "fmm": "FmmOctree",
        "edgedp": "EdgeDP",
    }
    form_map = {"auto": "Auto", "forward": "Forward", "reciprocity": "Reciprocity"}
    dev_map = {"auto": "Auto", "cpu": "CPU", "cuda": "GPU"}
    prec_map = {"mixed": "MixedFP32_FP64", "fp64": "FP64", "fp32": "FP32"}

    engine = Engine(
        accuracy=max(1e-10, float(state.tol)),
        method=method_map.get(state.solver_method, "Auto"),
        propagator=prop_map.get(state.propagator, "Auto"),
        formulation=form_map.get(state.formulation, "Auto"),
        device=dev_map.get(state.device, "Auto"),
        precision=prec_map.get(state.precision, "MixedFP32_FP64"),
        potential_backend=state.potential_backend,
        xc_model=state.xc_model,
        imfp_model=state.imfp_model,
    )
    name = sample.name.lower().replace("(", "_").replace(")", "").replace(" ", "_")
    return Job(
        name=name,
        sample=sample,
        potential=potential,
        probe=probe,
        engine=engine,
        capture=Capture(output_dir=state.export_dir),
    )


def verify_state_cluster(state: TUIState, cluster: Optional[Cluster] = None) -> Any:
    """Verify the current cluster (returns ``VerifiedCluster``)."""
    from korringa.verify import AttenuationOwner, verify_cluster

    cl = cluster if cluster is not None else build_cluster(state)
    return verify_cluster(
        cl,
        allow_above_surface=True,
        attenuation_owner=AttenuationOwner.ENGINE_INTERNAL,
    )


def _taris_xc_rel_tokens(state: TUIState) -> tuple[str, str]:
    """Map ``TUIState`` XC and relativity strings to Taris tokens."""
    xc_low = str(state.xc_model).lower()
    if "xalpha" in xc_low or "slater" in xc_low:
        xc_tok = "xalpha"
    elif "real" in xc_low:
        xc_tok = "hl_real"
    else:
        xc_tok = "hl"
    rel_tok = "sr" if str(state.relativity).lower().startswith("s") else "nr"
    return xc_tok, rel_tok


def compute_taris_phase_preview(
    state: TUIState,
    cluster: Optional[Cluster] = None,
    *,
    e_min_ev: float = 20.0,
    e_max_ev: float = 400.0,
    n_e: int = 24,
) -> dict[str, Any]:
    """Compute emitter phase shifts ``delta_l(E)``, ``Re V_MT(r)`` profiles, and prototype table."""
    cl = cluster if cluster is not None else build_cluster(state)
    energies = np.linspace(float(e_min_ev), float(e_max_ev), max(6, int(n_e)))
    em_z = int(cl.z_atomic[cl.emitter_index]) if cl.n_atoms else 29
    em_sym = cl.symbols[cl.emitter_index] if cl.n_atoms else "Cu"
    proto_rows: list[dict[str, Any]] = []
    v_mt_curves: list[tuple[str, np.ndarray, np.ndarray]] = []
    v_cons_ev = float("nan")
    rs_int = float("nan")
    try:
        import taris

        t_cl = taris.Cluster(
            [str(s) for s in cl.symbols],
            np.asarray(cl.positions, dtype=np.float64),
            absorber_index=int(cl.emitter_index),
        )
        xc_tok, rel_tok = _taris_xc_rel_tokens(state)
        mt_tok = state.mt_rule if state.mt_rule in MT_RULES else "norman"
        mt = taris.build_muffintin(t_cl, xc=xc_tok, mt_mode=mt_tok)
        res = taris.compute_tmatrix(mt, energies, relativity=rel_tok, lmax_mode="imposed", imposed_lmax=3)
        deltas = np.asarray(res.delta_all, dtype=np.complex128)
        proto_id = 0
        a2p = getattr(mt, "atom_to_proto", getattr(mt, "atom_to_type", None))
        counts: dict[int, int] = {}
        if a2p is not None:
            a2t = np.asarray(a2p).ravel()
            if a2t.size > 0:
                proto_id = int(a2t[int(cl.emitter_index) % a2t.size])
                for p in a2t:
                    counts[int(p)] = counts.get(int(p), 0) + 1
        if deltas.ndim == 3:
            if deltas.shape[0] == energies.size:
                deltas = deltas[:, proto_id % deltas.shape[1], :]
            else:
                deltas = deltas[proto_id % deltas.shape[0], :, :]
        if deltas.ndim == 1:
            deltas = deltas[:, None]
        deltas = np.unwrap(np.real(deltas[:, : min(4, deltas.shape[1])]), period=np.pi, axis=0)
        protos = getattr(mt, "prototypes", ()) or ()
        n_proto = len(protos) if protos else int(getattr(mt, "n_prototypes", 1))
        v_cons_ev = float(np.real(getattr(mt, "v_cons_ry", 0.0))) * RY_TO_EV
        rs_int = float(getattr(mt, "rs_int", 0.0))
        r_a_all: list[float] = []
        for idx, pr in enumerate(protos):
            p_idx = int(getattr(pr, "proto_index", idx))
            p_z = int(getattr(pr, "z", 0))
            p_sym = str(getattr(pr, "symbol", "X"))
            r_mt_a = float(getattr(pr, "r_mt_bohr", 0.0)) * BOHR_TO_ANGSTROM
            r_a_all.append(r_mt_a)
            proto_rows.append(
                {
                    "proto_index": p_idx,
                    "z": p_z,
                    "symbol": p_sym,
                    "r_mt_A": r_mt_a,
                    "count": int(counts.get(p_idx, 0)),
                    "v_cons_ev": v_cons_ev,
                    "rs_int": rs_int,
                }
            )
            if len(v_mt_curves) < 4 and hasattr(pr, "r_bohr") and hasattr(pr, "v_coul_ry"):
                rr = np.asarray(pr.r_bohr, dtype=np.float64) * BOHR_TO_ANGSTROM
                vv = np.asarray(pr.v_coul_ry, dtype=np.float64) * RY_TO_EV
                vv_clip = np.clip(vv, -140.0, 20.0)
                ok = np.isfinite(rr) & np.isfinite(vv_clip) & (rr > 0.05) & (rr <= r_mt_a * 1.05)
                if np.any(ok):
                    v_mt_curves.append((f"p{p_idx}:{p_sym}(Z={p_z})", rr[ok], vv_clip[ok]))
        rmt_txt = ""
        if r_a_all:
            rmt_txt = f" | R_MT=[{min(r_a_all):.2f}, {max(r_a_all):.2f}] Å ({n_proto} proto)"
        mt_summary = f"Taris MT ({xc_tok}/{mt_tok}/{rel_tok}){rmt_txt}"
        source = f"Taris v{taris.version()} · {xc_tok}/{mt_tok}/{rel_tok}"
    except Exception as exc:
        # Lightweight analytic Born-screened preview fallback so TUI stays responsive
        k = np.sqrt(np.maximum(energies, 1.0) / RY_TO_EV)
        z_eff = max(1.0, float(em_z)) ** 0.45
        deltas = np.column_stack(
            [np.arctan2(z_eff / (1.0 + 0.35 * (l + 1) * k), 1.0 + 0.15 * l * k) for l in range(4)]
        )
        mt_summary = f"analytic fallback ({type(exc).__name__})"
        source = f"analytic preview (Z={em_z})"
    return {
        "energies_eV": energies,
        "deltas_rad": deltas,
        "emitter_symbol": em_sym,
        "emitter_z": em_z,
        "source": source,
        "mt_summary": mt_summary,
        "prototypes": proto_rows,
        "v_mt_curves": v_mt_curves,
        "v_cons_ev": v_cons_ev,
        "rs_int": rs_int,
    }


def run_bo_empty_spheres(
    state: TUIState,
    cluster: Optional[Cluster] = None,
    *,
    max_es: Optional[int] = None,
    n_init: Optional[int] = None,
    n_iter: Optional[int] = None,
) -> tuple[Cluster, dict[str, Any]]:
    """Run Taris Bayesian empty-sphere optimization and return ``(new_cluster, summary)``."""
    import taris

    cl = cluster if cluster is not None else build_cluster(state)
    xc_tok, rel_tok = _taris_xc_rel_tokens(state)
    use_max = max(1, int(max_es if max_es is not None else state.bo_max_es))
    use_init = max(1, int(n_init if n_init is not None else state.bo_n_init))
    use_iter = max(1, int(n_iter if n_iter is not None else state.bo_n_iter))

    t_cl = taris.Cluster(
        [str(s) for s in cl.symbols],
        np.asarray(cl.positions, dtype=np.float64),
        absorber_index=int(cl.emitter_index),
    )
    bo = taris.optimize_empty_spheres(
        t_cl,
        level=state.core_level.strip() or "2p",
        xc=xc_tok,
        relativity=rel_tok,
        max_empty_spheres=use_max,
        n_init=use_init,
        n_iter=use_iter,
    )
    best_t = bo.best_cluster
    best_syms = ["X" if int(z) == 0 else str(sym) for sym, z in zip(best_t.symbols, best_t.atomic_numbers)]
    n_es = sum(1 for z in best_t.atomic_numbers if int(z) == 0)
    prev_meta = dict(getattr(cl, "metadata", None) or {})
    base_name = str(prev_meta.get("name") or state.preset).split("+BO(")[0]
    prev_meta["name"] = f"{base_name}+BO({n_es}ES)"
    prev_meta["bo_n_es"] = int(n_es)
    core_lvl = str(
        getattr(getattr(cl, "emitter", None), "core_level", None) or state.core_level.strip() or "3p"
    )
    new_cl = Cluster(
        positions=np.asarray(best_t.positions_angstrom, dtype=np.float64),
        symbols=best_syms,
        emitter_index=int(best_t.absorber_index),
        core_level=core_lvl,
        l_max=int(cl.l_max),
        V0_eV=float(cl.V0_eV),
        temperature_K=float(cl.temperature_K),
        z_surf=cl.z_surf,
        debye_temp_K=getattr(cl, "debye_temp_K", None),
        metadata=prev_meta,
    )

    bm = bo.baseline_metrics or {}
    om = bo.best_metrics or {}
    emt_b = bm.get("interstitial_std_ev")
    emt_o = om.get("interstitial_std_ev")
    has_emt = (
        emt_b is not None and emt_o is not None and np.isfinite(float(emt_b)) and np.isfinite(float(emt_o))
    )
    emt_b_f = float(emt_b) if (has_emt and emt_b is not None) else float("nan")
    emt_o_f = float(emt_o) if (has_emt and emt_o is not None) else float("nan")
    metric_key = "interstitial_std_ev" if has_emt else "loss"
    metric_label = "E_MT (eV)" if has_emt else "Loss"
    base_val = emt_b_f if has_emt else float(bo.baseline_loss)

    history = list(getattr(bo, "history", ()) or ())
    trial_vals = np.asarray(
        [float(h.get(metric_key, h.get("loss", np.nan))) for h in history],
        dtype=np.float64,
    )
    evals = np.arange(1, trial_vals.size + 1, dtype=np.float64)
    if trial_vals.size > 0 and np.any(np.isfinite(trial_vals)):
        best_so_far = np.minimum.accumulate(np.where(np.isfinite(trial_vals), trial_vals, np.inf))
    else:
        best_so_far = np.array([], dtype=np.float64)

    summary = {
        "n_es": int(n_es),
        "baseline_loss": float(bo.baseline_loss),
        "best_loss": float(bo.best_loss),
        "void_before": 100.0 * float(bm.get("interstitial_frac", 0.0)),
        "void_after": 100.0 * float(om.get("interstitial_frac", 0.0)),
        "emt_before": emt_b_f,
        "emt_after": emt_o_f,
        "best_params": dict(bo.best_params or {}),
        "evals": evals,
        "trial_vals": trial_vals,
        "best_so_far": best_so_far,
        "base_val": base_val,
        "metric_label": metric_label,
    }
    return new_cl, summary


def compute_mpse_pole_diagnostics(
    state: TUIState,
    *,
    preset: Optional[str] = None,
    n_poles: Optional[int] = None,
    rs_bohr: Optional[float] = None,
) -> dict[str, Any]:
    """Compute Taris MPSE/GW optical ELF poles and self-energy ``Σ(E)`` diagnostics."""
    import taris

    mat = str(preset or state.mpse_preset or "Cu")
    np_cnt = max(1, min(64, int(n_poles if n_poles is not None else (state.mpse_n_poles or 12))))
    elf = taris.get_optical_elf(mat, n_grid=300, omega_max_ev=120.0)
    with taris.get_optical_poles(mat, n_poles=np_cnt) as poles:
        diag = poles.diagnostics
        rs_ref = float(getattr(diag, "rs_ref_bohr", 2.67) or 2.67)
        rs_use = float(rs_bohr if rs_bohr is not None else rs_ref)
        if not np.isfinite(rs_use) or rs_use <= 0.0:
            rs_use = 2.67
        se_e = np.linspace(15.0, 260.0, 40)
        se = poles.eval_self_energy(se_e, rs_bohr=rs_use)
        return {
            "material": mat,
            "n_poles": int(poles.n_poles),
            "omega_ev": np.asarray(poles.omega_ev, dtype=np.float64),
            "weight": np.asarray(poles.weight, dtype=np.float64),
            "gamma_ev": np.asarray(poles.gamma_ev, dtype=np.float64),
            "elf_omega_ev": np.asarray(elf.omega_ev, dtype=np.float64),
            "elf_values": np.asarray(elf.elf, dtype=np.float64),
            "se_energies_ev": np.asarray(se.energies_ev, dtype=np.float64),
            "re_sigma_ev": np.asarray(se.re_sigma_ev, dtype=np.float64),
            "im_sigma_mag_ev": np.asarray(se.im_sigma_mag_ev, dtype=np.float64),
            "imfp_angstrom": np.asarray(se.imfp_angstrom, dtype=np.float64),
            "f_sum_ratio": float(getattr(diag, "f_sum_ratio", 0.0)),
            "kk_ps_sum": float(getattr(diag, "kk_ps_sum", 0.0)),
            "bethe_mean_exc_ev": float(getattr(diag, "bethe_mean_exc_ev", 0.0)),
            "omega_p_ref_ev": float(getattr(diag, "omega_p_ref_ev", 0.0)),
            "rs_bohr": rs_use,
        }


def generate_reproducible_yaml(state: TUIState) -> str:
    """Emit a 1-to-1 YAML job spec consumable by ``korringa run job.yaml``."""
    return state_to_job(state).to_yaml()


def generate_bibtex(state: TUIState) -> str:
    """Emit combined ``Korringa`` + ``Taris`` BibTeX citations for ``state``."""
    return state_to_job(state).citations_bibtex()


def _safe_gpu_info() -> dict[str, Any]:
    """Query CUDA VRAM telemetry safely with RTX A500 reference fallback."""
    try:
        info = dict(korringa.gpu_info())
    except Exception:
        info = {}
    total = float(info.get("vram_total_mib", 0.0) or 0.0)
    if total <= 0.0:
        total = DEFAULT_VRAM_TOTAL_MIB
    used = float(info.get("vram_used_mib", 0.0) or 0.0)
    free = float(info.get("vram_free_mib", max(0.0, total - used)) or 0.0)
    return {
        "cuda_compiled": bool(info.get("cuda_compiled", False)),
        "cuda_available": bool(info.get("cuda_available", False)),
        "vram_total_mib": total,
        "vram_used_mib": used,
        "vram_free_mib": free,
    }


def estimate_vram_and_memory(
    cluster: Optional[Cluster],
    state: TUIState,
) -> dict[str, Any]:
    """Estimate solver VRAM & host RAM against the active GPU (ref. RTX A500 3772.75 MiB)."""
    gpu = _safe_gpu_info()
    if cluster is not None:
        n_atoms = int(cluster.n_atoms)
        l_max = int(state.l_max if state.l_max > 0 else cluster.l_max)
    else:
        # Rough geometric estimate when cluster is not built yet
        r = max(2.5, float(state.radius_A))
        vol = (2.0 / 3.0 if state.shape == "hemisphere" else 4.0 / 3.0) * np.pi * r**3
        n_atoms = max(2, int(round(vol * 0.085)))
        l_max = max(1, int(state.l_max))

    block_dim = (l_max + 1) ** 2
    n_unknowns = n_atoms * block_dim
    bytes_per_c = 16.0 if state.precision == "fp64" else 8.0
    mib = 1024.0 * 1024.0

    dense_mib = (n_unknowns * n_unknowns * bytes_per_c) / mib
    # Krylov/iterative basis (~10 vectors) + pair propagator + T-matrix workspace
    tmat_mib = (n_atoms * block_dim * block_dim * 16.0) / mib
    iterative_mib = (12.0 * n_unknowns * bytes_per_c) / mib + tmat_mib + min(dense_mib * 0.12, 192.0)

    method = state.solver_method.strip().lower()
    if method == "single_scattering":
        est_mib = max(4.0, tmat_mib + (2.0 * n_unknowns * bytes_per_c) / mib)
    elif method in ("dense_lu", "dense_lu_fp16", "sym_ldl"):
        factor = 0.55 if method == "dense_lu_fp16" else 1.15
        est_mib = max(8.0, dense_mib * factor + tmat_mib)
    elif method in ("cbs", "edgedp", "outward_sweep"):
        est_mib = max(8.0, (6.0 * n_unknowns * bytes_per_c) / mib + tmat_mib)
    else:
        est_mib = max(
            8.0, iterative_mib if n_unknowns > 2500 else min(dense_mib * 1.15 + tmat_mib, iterative_mib * 1.6)
        )

    vram_total = gpu["vram_total_mib"]
    vram_free = gpu["vram_free_mib"]
    budget_mib = vram_free if gpu["cuda_available"] and vram_free > 128.0 else vram_total * 0.80
    use_gpu = state.device in ("cuda", "gpu") or (state.device == "auto" and gpu["cuda_available"])
    est_vram_mib = est_mib if use_gpu else 0.0
    est_host_mib = max(32.0, est_mib * 1.15 + 48.0)

    ratio = est_mib / max(budget_mib, 1.0)
    if ratio <= 0.65:
        status = "ok"
        warning = ""
        recommendation = "Fits comfortably in memory."
    elif ratio <= 0.95:
        status = "warning"
        warning = (
            f"Near memory limit ({est_mib:.1f} MiB vs {budget_mib:.1f} MiB usable of {vram_total:.2f} MiB)."
        )
        recommendation = "Consider precision='mixed', method='fgmres_p3_ord2', or lower l_max."
    else:
        status = "exceeds"
        warning = f"Estimated {est_mib:.1f} MiB exceeds usable VRAM {budget_mib:.1f} MiB (total {vram_total:.2f} MiB)."
        recommendation = "Switch to method='cbs'/'single_scattering', propagator='fmm', device='cpu', or smaller radius/l_max."

    return {
        "n_atoms": n_atoms,
        "l_max": l_max,
        "block_dim": block_dim,
        "n_unknowns": n_unknowns,
        "dense_matrix_mib": float(dense_mib),
        "iterative_mib": float(iterative_mib),
        "estimated_vram_mib": float(est_vram_mib),
        "estimated_host_mib": float(est_host_mib),
        "vram_total_mib": float(vram_total),
        "vram_free_mib": float(vram_free),
        "vram_used_mib": float(gpu["vram_used_mib"]),
        "cuda_available": bool(gpu["cuda_available"]),
        "fits_vram": bool(ratio <= 0.95),
        "status": status,
        "warning": warning,
        "recommendation": recommendation,
    }


def run_simulation(
    state: TUIState,
    cluster: Optional[Cluster] = None,
) -> Tuple[Cluster, korringa.SimulationResult, float]:
    """Execute the configured scan once via the single unified ``kg.Job`` execution path."""
    job = state_to_job(state)
    t0 = time.perf_counter()
    if (
        cluster is not None
        and not state.mod_ops
        and state.preset not in ("Taris Slab (hkl)", "File → Cleave (hkl)")
    ):
        from korringa.verify import verify_cluster, AttenuationOwner
        from korringa.workflow import Sample, Engine, run_workflow

        vc = verify_cluster(
            cluster, allow_above_surface=True, attenuation_owner=AttenuationOwner.ENGINE_INTERNAL
        )
        sample_wf = Sample(
            structure=vc.cluster,
            emitter_indices=[int(vc.cluster.emitter_index)],
            temperature_k=float(job.sample.temperature_K),
            debye_temp_k=float(job.potential.debye_k) if job.potential.debye_k else None,
        )
        probe_wf = job.probe.to_workflow_probe(domains_deg=job.sample.domains_deg)
        ch_low = str(job.potential.core_hole).strip().lower()
        ch_frac = 1.0 if ch_low in ("zplus1", "full", "core_hole") else (0.5 if "slater" in ch_low else 0.0)
        is_taris = str(job.potential.backend).strip().lower() == "taris"
        eng = Engine(
            accuracy=float(job.engine.accuracy),
            method=job.engine.method,
            propagator=job.engine.propagator,
            formulation=job.engine.formulation,
            device=job.engine.device,
            precision=job.engine.precision,
            potential_backend=job.potential.backend,
            xc_model=job.potential.xc,
            imfp_model=job.potential.imfp_model,
            emitter_screening=job.potential.core_hole,
            thermal_tmatrix=bool(job.potential.thermal_tmatrix),
            relativity=job.potential.relativity,
            mt_rule=job.potential.mt_rule,
            core_hole_fraction=ch_frac,
            v0_ev=float(job.potential.v0_ev),
            empty_spheres=bool(job.potential.empty_spheres),
            strict_backend=is_taris,
        )
        res, _ = run_workflow(sample_wf, probe_wf, eng, job.capture)
        cl = vc.cluster
    else:
        vc = job.build_verified_cluster()
        cl = vc.cluster
        # Execute once using the pre-built verified cluster (no double build!)
        from korringa.workflow import Sample, Engine, run_workflow

        sample_wf = Sample(
            structure=cl,
            emitter_indices=[int(cl.emitter_index)],
            temperature_k=float(job.sample.temperature_K),
            debye_temp_k=float(job.potential.debye_k) if job.potential.debye_k else None,
        )
        probe_wf = job.probe.to_workflow_probe(domains_deg=job.sample.domains_deg)
        ch_low = str(job.potential.core_hole).strip().lower()
        ch_frac = 1.0 if ch_low in ("zplus1", "full", "core_hole") else (0.5 if "slater" in ch_low else 0.0)
        is_taris = str(job.potential.backend).strip().lower() == "taris"
        eng = Engine(
            accuracy=float(job.engine.accuracy),
            method=job.engine.method,
            propagator=job.engine.propagator,
            formulation=job.engine.formulation,
            device=job.engine.device,
            precision=job.engine.precision,
            potential_backend=job.potential.backend,
            xc_model=job.potential.xc,
            imfp_model=job.potential.imfp_model,
            emitter_screening=job.potential.core_hole,
            thermal_tmatrix=bool(job.potential.thermal_tmatrix),
            relativity=job.potential.relativity,
            mt_rule=job.potential.mt_rule,
            core_hole_fraction=ch_frac,
            v0_ev=float(job.potential.v0_ev),
            empty_spheres=bool(job.potential.empty_spheres),
            strict_backend=is_taris,
        )
        res, _ = run_workflow(sample_wf, probe_wf, eng, job.capture)
    wall_s = time.perf_counter() - t0
    return cl, res, float(wall_s)


def load_result_file(path: Union[str, Path]) -> dict[str, Any]:
    """Load a saved ``korringa`` result file (``.json``, ``.npz``, or ``.csv``)."""
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"Result file not found: {p}")
    suf = p.suffix.lower()

    if suf == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        return {
            "scan_type": str(raw.get("scan_type", "custom")),
            "energies_eV": np.asarray(raw.get("energies_eV", []), dtype=np.float64),
            "theta_deg": np.asarray(raw.get("theta_deg", []), dtype=np.float64),
            "phi_deg": np.asarray(raw.get("phi_deg", []), dtype=np.float64),
            "intensity": np.asarray(raw.get("intensity", []), dtype=np.float64),
            "intensity_direct": np.asarray(raw.get("intensity_direct", []), dtype=np.float64),
            "chi": np.asarray(raw.get("chi", []), dtype=np.float64),
            "timings": list(raw.get("timings", [])),
            "method_used": str(raw.get("method_used", "loaded")),
            "device_used": str(raw.get("device_used", "loaded")),
            "precision_used": str(raw.get("precision_used", "loaded")),
            "total_ms": float(sum(float(t.get("total_ms", 0.0)) for t in raw.get("timings", []))),
            "metadata": dict(raw.get("metadata", {})),
        }

    if suf == ".npz":
        with np.load(p, allow_pickle=False) as z:
            return {
                "scan_type": str(z["scan_type"].item()) if "scan_type" in z else "custom",
                "energies_eV": np.asarray(z["energies_eV"], dtype=np.float64)
                if "energies_eV" in z
                else np.array([]),
                "theta_deg": np.asarray(z["theta_deg"], dtype=np.float64)
                if "theta_deg" in z
                else np.array([]),
                "phi_deg": np.asarray(z["phi_deg"], dtype=np.float64) if "phi_deg" in z else np.array([]),
                "intensity": np.asarray(z["intensity"], dtype=np.float64)
                if "intensity" in z
                else np.array([]),
                "intensity_direct": np.asarray(z["intensity_direct"], dtype=np.float64)
                if "intensity_direct" in z
                else np.array([]),
                "chi": np.asarray(z["chi"], dtype=np.float64) if "chi" in z else np.array([]),
                "timings": [],
                "method_used": "loaded_npz",
                "device_used": "file",
                "precision_used": "file",
                "total_ms": 0.0,
                "metadata": {"source": str(p)},
            }

    if suf == ".csv":
        e_list: list[float] = []
        th_list: list[float] = []
        ph_list: list[float] = []
        i_list: list[float] = []
        i0_list: list[float] = []
        chi_list: list[float] = []
        with p.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                e_list.append(float(row.get("energy_eV", 0.0)))
                th_list.append(float(row.get("theta_deg", 0.0)))
                ph_list.append(float(row.get("phi_deg", 0.0)))
                i_list.append(float(row.get("intensity", 0.0)))
                i0_list.append(float(row.get("intensity_direct", 0.0)))
                chi_list.append(float(row.get("chi", 0.0)))
        energies = np.unique(np.asarray(e_list, dtype=np.float64))
        scan_type = "energy" if energies.size > 1 else "polar"
        return {
            "scan_type": scan_type,
            "energies_eV": np.asarray(e_list, dtype=np.float64) if scan_type == "energy" else energies,
            "theta_deg": np.asarray(th_list, dtype=np.float64),
            "phi_deg": np.asarray(ph_list, dtype=np.float64),
            "intensity": np.asarray(i_list, dtype=np.float64),
            "intensity_direct": np.asarray(i0_list, dtype=np.float64),
            "chi": np.asarray(chi_list, dtype=np.float64),
            "timings": [],
            "method_used": "loaded_csv",
            "device_used": "file",
            "precision_used": "file",
            "total_ms": 0.0,
            "metadata": {"source": str(p)},
        }

    raise ValueError(f"Unsupported result file extension {suf!r}; use .json, .npz, or .csv")


def generate_reproducible_script(state: TUIState) -> str:
    """Emit an executable unified ``Korringa v0.5.0 + Taris v0.2.0`` ``kg.Job`` Python script."""
    return state_to_job(state).to_python()


def _legacy_generate_reproducible_script_unused(state: TUIState) -> str:
    """Emit a standalone, runnable Python script reproducing the exact ``TUIState`` run."""
    preset = state.preset.strip()
    radius = max(2.5, float(state.radius_A))
    depth_repr = f"{float(state.depth_A):.3f}" if state.depth_A and state.depth_A > 0 else "None"
    l_max = max(1, min(20, int(state.l_max)))
    temp = max(0.0, float(state.temperature_K))
    v0 = float(state.V0_eV)
    em_layer = max(1, int(state.emitter_depth_layers))
    shape = state.shape if state.shape in CLUSTER_SHAPES else "hemisphere"

    lines = [
        '"""Reproducible korringa simulation script exported from Korringa TUI."""',
        "from pathlib import Path",
        "import numpy as np",
        "import korringa",
        "from korringa.config import PotentialConfig, PropagatorConfig, SolverConfig",
        "from korringa.viz import render_cluster_rgb, render_stereographic_rgb, save_png",
        "",
        f"OUT_DIR = Path({state.export_dir!r})",
        "OUT_DIR.mkdir(parents=True, exist_ok=True)",
        "",
        "# 1. Build atomic cluster",
    ]

    if preset == "Cu(111)":
        lines.append(
            f"cluster = korringa.cu_111(radius={radius:.3f}, core_level={state.core_level!r}, "
            f"emitter_depth_layers={em_layer}, shape={shape!r}, depth={depth_repr}, "
            f"l_max={l_max}, V0_eV={v0:.3f}, temperature_K={temp:.2f})"
        )
    elif preset == "Ag(111)":
        lines.append(
            f"cluster = korringa.ag_111(radius={radius:.3f}, core_level={state.core_level!r}, "
            f"emitter_depth_layers={em_layer}, shape={shape!r}, depth={depth_repr}, "
            f"l_max={l_max}, V0_eV={v0:.3f}, temperature_K={temp:.2f})"
        )
    elif preset == "MgO(001)":
        core_arg = repr(state.core_level.strip() or None)
        lines.append(
            f"cluster = korringa.mgo_001(radius={radius:.3f}, emitter_symbol={state.emitter_symbol!r}, "
            f"core_level={core_arg}, emitter_depth_layers={em_layer}, shape={shape!r}, "
            f"depth={depth_repr}, l_max={l_max}, V0_eV={v0:.3f}, temperature_K={temp:.2f})"
        )
    elif preset == "Cu(001)":
        lines.append(
            f"cluster = korringa.cu_001(radius={radius:.3f}, core_level={state.core_level!r}, "
            f"emitter_depth_layers={em_layer}, shape={shape!r}, depth={depth_repr}, "
            f"l_max={l_max}, V0_eV={v0:.3f}, temperature_K={temp:.2f})"
        )
    else:
        lines.append("from korringa.tui.builder import load_cluster_file")
        lines.append(f"cluster = load_cluster_file({state.custom_path!r})")

    lines += [
        "",
        "# 2. Configure potential, propagator, and solver",
        "pot_cfg = PotentialConfig(",
        f"    xc_model={state.xc_model!r},",
        f"    imfp_model={state.imfp_model!r},",
        f"    emitter_screening={state.emitter_screening!r},",
        f"    l_max={l_max},",
        ")",
        "prop_cfg = PropagatorConfig(",
        f"    mode={state.propagator!r},",
        f"    precision={state.precision!r},",
        f"    device={state.device!r},",
        ")",
        "sol_cfg = SolverConfig(",
        f"    formulation={state.formulation!r},",
        f"    method={state.solver_method!r},",
        f"    device={state.device!r},",
        f"    precision={state.precision!r},",
        f"    thermal_tmatrix={bool(state.thermal_tmatrix)!r},",
        f"    tol={float(state.tol):.3e},",
        ")",
        "",
        "sim = korringa.Simulation(",
        "    cluster,",
        "    potential_config=pot_cfg,",
        "    propagator_config=prop_cfg,",
        "    solver_config=sol_cfg,",
        ")",
        "",
        "# 3. Execute scan",
    ]

    scan = state.scan_type.strip().lower()
    if scan == "polar":
        lines.append(
            f"result = sim.polar_scan(energy_eV={float(state.energy_eV):.3f}, "
            f"theta_min_deg={float(state.theta_min_deg):.2f}, "
            f"theta_max_deg={float(state.theta_max_deg):.2f}, "
            f"step_deg={max(0.5, float(state.theta_step_deg)):.2f}, "
            f"phi_deg={float(state.phi_deg):.2f})"
        )
    elif scan == "azimuthal":
        step = max(0.5, float(state.phi_step_deg))
        n_pts = max(2, int(round((float(state.phi_max_deg) - float(state.phi_min_deg)) / step)) + 1)
        th_fixed = float(state.theta_max_deg if state.theta_max_deg > 0 else 45.0)
        lines += [
            f"phi_deg = np.linspace({float(state.phi_min_deg):.2f}, {float(state.phi_max_deg):.2f}, {n_pts})",
            f"theta_deg = np.full_like(phi_deg, {th_fixed:.2f})",
            f"result = sim.run([{float(state.energy_eV):.3f}], theta_deg, phi_deg, scan_type='azimuthal', grid_shape=(phi_deg.size,))",
        ]
    elif scan == "stereographic":
        lines.append(
            f"result = sim.stereographic_scan(energy_eV={float(state.energy_eV):.3f}, "
            f"n_theta={max(3, int(state.n_theta))}, "
            f"theta_max_deg={max(5.0, min(85.0, float(state.theta_max_deg))):.2f}, "
            f"n_phi={max(4, int(state.n_phi))}, "
            f"phi_max_deg={float(state.phi_max_deg):.2f})"
        )
    else:
        lines.append(
            f"result = sim.energy_scan(theta_deg={float(state.theta_min_deg):.2f}, "
            f"phi_deg={float(state.phi_deg):.2f}, "
            f"e_min_eV={max(5.0, float(state.e_min_eV)):.2f}, "
            f"e_max_eV={max(float(state.e_min_eV) + 5.0, float(state.e_max_eV)):.2f}, "
            f"step_eV={max(1.0, float(state.e_step_eV)):.2f})"
        )

    lines += [
        "",
        "# 4. Report telemetry and save artifacts",
        'print(f"Scan: {result.scan_type} | method={result.method_used} | device={result.device_used} | precision={result.precision_used} | time={result.total_ms:.2f} ms")',
        'result.save(OUT_DIR / "result.json")',
        'save_png(render_cluster_rgb(cluster), OUT_DIR / "cluster_3d.png")',
    ]
    if scan == "stereographic":
        lines.append(
            'save_png(render_stereographic_rgb(result.theta_deg, result.phi_deg, result.intensity), OUT_DIR / "stereographic.png")'
        )
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "ADSORBATE_SITES",
    "BEAMLINE_KINDS",
    "CLUSTER_SHAPES",
    "DEFAULT_VRAM_TOTAL_MIB",
    "DEVICES",
    "FORMULATIONS",
    "IMFP_MODELS",
    "MOD_OP_KINDS",
    "MPSE_ELF_PRESETS",
    "MT_RULES",
    "POTENTIAL_BACKENDS",
    "PRECISIONS",
    "PRESET_NAMES",
    "PROPAGATORS",
    "RELATIVITY_MODES",
    "SCAN_TYPES",
    "SCREENING_MODELS",
    "SOLVER_METHODS",
    "TARIS_CRYSTALS",
    "TUIState",
    "XC_MODELS",
    "build_cluster",
    "compute_mpse_pole_diagnostics",
    "compute_taris_phase_preview",
    "estimate_vram_and_memory",
    "generate_bibtex",
    "generate_reproducible_script",
    "generate_reproducible_yaml",
    "load_cluster_file",
    "load_result_file",
    "run_bo_empty_spheres",
    "run_simulation",
    "state_to_job",
    "verify_state_cluster",
]
