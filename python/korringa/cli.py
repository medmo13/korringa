"""Command-line interface for korringa (`python3 -m korringa run config.json`)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any, Dict, Mapping, Optional, Sequence, Union
import numpy as np

from . import (
    Cluster,
    DftGrid,
    Emitter,
    FmmConfig,
    KorringaConfig,
    MolecularOrbital,
    PostConfig,
    PotentialConfig,
    PropagatorConfig,
    Simulation,
    SimulationResult,
    SolverConfig,
    Structure,
    ag_111,
    backend_info,
    build_surface_cluster,
    build_synthetic_dft_slab,
    carve_slab,
    cu_001,
    cu_111,
    is_compiled,
    mgo_001,
    parse_edac,
    parse_phagen,
    read_cube,
    read_vasp_locpot,
    run_workflow,
    Sample,
    Probe,
    Engine,
    Capture,
    KorringaReport,
    selftest,
    si_001,
    version as korringa_version,
    w_110,
)
from .config import decode_pol_vec_element
from . import io_legacy

_BUILDERS = {
    "cu_111": cu_111,
    "cu111": cu_111,
    "cu_001": cu_001,
    "cu001": cu_001,
    "ag_111": ag_111,
    "ag111": ag_111,
    "w_110": w_110,
    "w110": w_110,
    "si_001": si_001,
    "si001": si_001,
    "mgo_001": mgo_001,
    "mgo001": mgo_001,
}


def build_cluster_from_config(cfg: Dict[str, Any]) -> Cluster:
    """Construct a `Cluster` (and optional multi-depth emitters) from a declarative config dict."""
    cl_cfg = dict(cfg.get("cluster", {}))

    if "slab" in cl_cfg:
        s_cfg = dict(cl_cfg["slab"])
        source = s_cfg.pop("source")
        return carve_slab(source=source, **s_cfg)

    builder_name = cl_cfg.get("builder", cfg.get("material", None))
    common_keys = ("core_level", "l_max", "V0_eV", "temperature_K")
    if builder_name is not None:
        key = str(builder_name).lower().replace("(", "_").replace(")", "").strip("_")
        if key not in _BUILDERS:
            raise ValueError(f"Unknown cluster builder {builder_name!r}; available: {sorted(_BUILDERS)}")
        fn = _BUILDERS[key]
        kwargs: Dict[str, Any] = {}
        for k in (
            "radius",
            "depth",
            "shape",
            "paraboloid_curvature",
            "emitter_depth_layers",
            "emitter_symbol",
            "a",
            *common_keys,
        ):
            if k in cl_cfg and cl_cfg[k] is not None:
                kwargs[k] = cl_cfg[k]
        return fn(**kwargs)

    if "structure" in cl_cfg:
        return build_surface_cluster(
            structure_type=cl_cfg["structure"],
            species=cl_cfg["species"],
            hkl=tuple(cl_cfg.get("hkl", (1, 1, 1))),
            a=cl_cfg.get("a"),
            radius=float(cl_cfg.get("radius", 6.5)),
            depth=cl_cfg.get("depth"),
            shape=cl_cfg.get("shape", "hemisphere"),
            paraboloid_curvature=float(cl_cfg.get("paraboloid_curvature", 1.0)),
            emitter_symbol=cl_cfg.get("emitter_symbol"),
            emitter_depth_layers=int(cl_cfg.get("emitter_depth_layers", 1)),
            core_level=cl_cfg.get("core_level", "3p"),
            l_max=int(cl_cfg.get("l_max", 10)),
            V0_eV=float(cl_cfg.get("V0_eV", 10.0)),
            temperature_K=float(cl_cfg.get("temperature_K", 300.0)),
        )

    for key, reader in (
        ("xyz", Structure.from_xyz),
        ("poscar", Structure.from_poscar),
        ("cif", Structure.from_cif),
    ):
        if key in cl_cfg:
            st = reader(cl_cfg[key])
            if cl_cfg.get("carve", False):
                return st.carve_cluster(
                    emitter_index=cl_cfg.get("emitter_index"),
                    emitter_symbol=cl_cfg.get("emitter_symbol"),
                    emitter_depth_layers=int(cl_cfg.get("emitter_depth_layers", 1)),
                    shape=cl_cfg.get("shape", "hemisphere"),
                    radius=float(cl_cfg.get("radius", 6.5)),
                    depth=cl_cfg.get("depth"),
                    paraboloid_curvature=float(cl_cfg.get("paraboloid_curvature", 1.0)),
                    core_level=cl_cfg.get("core_level", "3p"),
                    l_max=int(cl_cfg.get("l_max", 10)),
                    V0_eV=cl_cfg.get("V0_eV"),
                    temperature_K=float(cl_cfg.get("temperature_K", 300.0)),
                )
            return st.to_cluster(
                emitter_index=cl_cfg.get("emitter_index"),
                emitter_symbol=cl_cfg.get("emitter_symbol"),
                emitter_depth_layers=int(cl_cfg.get("emitter_depth_layers", 0)),
                core_level=cl_cfg.get("core_level", "3p"),
                l_max=int(cl_cfg.get("l_max", 10)),
                V0_eV=cl_cfg.get("V0_eV", 10.0),
                temperature_K=float(cl_cfg.get("temperature_K", 300.0)),
            )

    if "positions" in cl_cfg and "symbols" in cl_cfg:
        em_obj = None
        if "emitter" in cl_cfg and isinstance(cl_cfg["emitter"], dict):
            em_d = cl_cfg["emitter"]
            em_obj = Emitter(
                atom_index=int(cl_cfg.get("emitter_index", em_d.get("atom_index", 0))),
                n_core=int(em_d.get("n_core", 3)),
                l_core=int(em_d.get("l_core", 1)),
                j_core=float(em_d.get("j_core", 0.0)),
                screening=str(em_d.get("screening", "neutral")),
                emitter_indices=em_d.get("emitter_indices"),
                emitter_weights=em_d.get("emitter_weights"),
            )
        return Cluster(
            positions=np.asarray(cl_cfg["positions"], dtype=np.float64),
            symbols=list(cl_cfg["symbols"]),
            emitter_index=int(cl_cfg.get("emitter_index", 0)),
            l_max=int(cl_cfg.get("l_max", 10)),
            z_surf=cl_cfg.get("z_surf"),
            V0_eV=float(cl_cfg.get("V0_eV", 10.0)),
            temperature_K=float(cl_cfg.get("temperature_K", 300.0)),
            emitter=em_obj,
            core_level=cl_cfg.get("core_level", "3p"),
        )

    raise ValueError(
        "Config 'cluster' must specify builder, slab, structure, xyz, poscar, cif, or positions+symbols"
    )


def _build_initial_state(cfg: Dict[str, Any]) -> Optional[MolecularOrbital]:
    orb_cfg = cfg.get("orbital")
    if not orb_cfg:
        return None
    kind = str(orb_cfg.get("type", "lcao")).lower().strip()
    if kind == "sigma_dimer":
        bonding = orb_cfg.get("bonding")
        if bonding is None:
            bonding = str(orb_cfg.get("parity", "g")).lower().strip() != "u"
        return MolecularOrbital.sigma_dimer(
            atom_a=int(orb_cfg.get("atom_a", orb_cfg.get("atom0", 0))),
            atom_b=int(orb_cfg.get("atom_b", orb_cfg.get("atom1", 1))),
            bonding=bool(bonding),
            core_level=str(orb_cfg.get("core_level", "1s")),
            screening=str(orb_cfg.get("screening", "neutral")),
        )
    if kind == "pi_orbital":
        return MolecularOrbital.pi_orbital(
            atom_indices=orb_cfg.get("atom_indices", orb_cfg.get("atoms", (0, 1))),
            coeffs=orb_cfg.get("coeffs"),
            core_level=str(orb_cfg.get("core_level", "2p")),
            axis=str(orb_cfg.get("axis", "z")),
            screening=str(orb_cfg.get("screening", "neutral")),
        )
    return MolecularOrbital.from_lcao(
        atom_indices=orb_cfg["atom_indices"],
        coeffs=orb_cfg["coeffs"],
        core_level=str(orb_cfg.get("core_level", "1s")),
        m_core=int(orb_cfg.get("m_core", 0)),
        include_all_m=bool(orb_cfg.get("include_all_m", False)),
        screening=str(orb_cfg.get("screening", "neutral")),
    )


def _load_dft_grid(cfg: Dict[str, Any], cluster: Cluster) -> Optional[DftGrid]:
    d_cfg = cfg.get("dft_grid")
    if not d_cfg:
        return None
    if "cube" in d_cfg:
        return read_cube(d_cfg["cube"], rho_cube=d_cfg.get("rho_cube"))
    if "locpot" in d_cfg:
        return read_vasp_locpot(d_cfg["locpot"], chgcar_path=d_cfg.get("chgcar"))
    if d_cfg.get("synthetic", False):
        return build_synthetic_dft_slab(
            cluster,
            nx=int(d_cfg.get("nx", 24)),
            ny=int(d_cfg.get("ny", 24)),
            nz=int(d_cfg.get("nz", 48)),
            v0_eV=float(d_cfg.get("v0_eV", cluster.V0_eV)),
        )
    return None


def _load_external_phases(cfg: Dict[str, Any], cluster: Cluster) -> Optional[Dict[str, Any]]:
    ep_cfg = cfg.get("external_phases")
    if not ep_cfg:
        return None
    if "phagen_tl" in ep_cfg:
        if ep_cfg.get("use_c_parser", False) and is_compiled():
            return parse_phagen(ep_cfg["phagen_tl"], int(ep_cfg.get("l_max", -1)))
        parsed = io_legacy.parse_phagen_tl(
            ep_cfg["phagen_tl"],
            n_atoms=ep_cfg.get("n_atoms", cluster.n_atoms),
            rad_path_or_str=ep_cfg.get("phagen_rad"),
            v0_eV=float(ep_cfg.get("v0_eV", cluster.V0_eV)),
        )
        return io_legacy.to_korringa_phase_table(parsed, cluster=cluster, v0_eV=ep_cfg.get("v0_eV"))
    if "edac_phase" in ep_cfg:
        if ep_cfg.get("use_c_parser", False) and is_compiled():
            return parse_edac(ep_cfg["edac_phase"], int(ep_cfg.get("l_max", -1)))
        parsed = io_legacy.parse_edac_phase_file(ep_cfg["edac_phase"])
        rmat = io_legacy.parse_edac_rmat_file(ep_cfg["edac_rmat"]) if "edac_rmat" in ep_cfg else None
        return io_legacy.to_korringa_phase_table(
            parsed, cluster=cluster, rmat=rmat, v0_eV=ep_cfg.get("v0_eV")
        )
    if "mscd_phase" in ep_cfg:
        parsed = io_legacy.parse_mscd_phase_file(ep_cfg["mscd_phase"])
        rmat = io_legacy.parse_mscd_rmat_file(ep_cfg["mscd_rmat"]) if "mscd_rmat" in ep_cfg else None
        return io_legacy.to_korringa_phase_table(
            parsed, cluster=cluster, rmat=rmat, v0_eV=ep_cfg.get("v0_eV")
        )
    if "taris_dir" in ep_cfg:
        return io_legacy.load_taris_scattering_inputs(
            ep_cfg["taris_dir"], cluster=cluster, v0_eV=ep_cfg.get("v0_eV")
        )
    return None


def run_config(
    config: Union[KorringaConfig, Mapping[str, Any]],
    device_override: Optional[str] = None,
    formulation_override: Optional[str] = None,
    method_override: Optional[str] = None,
    propagator_override: Optional[str] = None,
    output_override: Optional[str] = None,
) -> SimulationResult:
    """Execute a simulation from a ``KorringaConfig`` or loaded JSON configuration mapping."""
    if isinstance(config, KorringaConfig):
        config.validate()
        cfg_dict: Dict[str, Any] = {
            "cluster": dict(config.cluster or {}),
            "scan": dict(config.scan or {}),
            "domains": None if config.domains is None else dict(config.domains),
            "output": config.metadata.get("output"),
        }
        cluster = build_cluster_from_config(cfg_dict)
        init_state = None
        dft_grid = None
        ext_phases = None
        pot_cfg = PotentialConfig(**asdict(config.potential))
        prop_cfg = PropagatorConfig(**asdict(config.propagator))
        fmm_cfg = FmmConfig(**asdict(config.fmm))
        solv_cfg = SolverConfig(**asdict(config.solver))
        post_cfg = PostConfig(**asdict(config.post))
    elif isinstance(config, Mapping):
        cfg_dict = dict(config)
        is_schema_cfg = "schema_version" in cfg_dict or cfg_dict.get("@class") == "KorringaConfig"
        if is_schema_cfg:
            cli_extra_keys = {"output", "orbital", "dft_grid", "external_phases"}
            kc = KorringaConfig.from_dict({k: v for k, v in cfg_dict.items() if k not in cli_extra_keys})
            cluster = build_cluster_from_config(cfg_dict)
            init_state = _build_initial_state(cfg_dict)
            dft_grid = _load_dft_grid(cfg_dict, cluster)
            ext_phases = _load_external_phases(cfg_dict, cluster)
            pot_cfg = PotentialConfig(**asdict(kc.potential))
            if cfg_dict.get("potential") is None:
                pot_cfg.l_max = cluster.l_max
            prop_cfg = PropagatorConfig(**asdict(kc.propagator))
            fmm_cfg = FmmConfig(**asdict(kc.fmm))
            solv_cfg = SolverConfig(**asdict(kc.solver))
            post_cfg = PostConfig(**asdict(kc.post))
            if "output" not in cfg_dict and kc.metadata.get("output") is not None:
                cfg_dict["output"] = kc.metadata["output"]
        else:
            cluster = build_cluster_from_config(cfg_dict)
            init_state = _build_initial_state(cfg_dict)
            dft_grid = _load_dft_grid(cfg_dict, cluster)
            ext_phases = _load_external_phases(cfg_dict, cluster)

            pot_raw: Dict[str, Any] = dict(cfg_dict.get("potential") or {"l_max": cluster.l_max})
            pot_cfg = PotentialConfig(**pot_raw)
            prop_cfg = PropagatorConfig(**dict(cfg_dict.get("propagator") or {}))
            fmm_cfg = FmmConfig(**dict(cfg_dict.get("fmm") or {}))
            solv_cfg = SolverConfig(**dict(cfg_dict.get("solver") or {}))

            post_dict = dict(cfg_dict.get("post") or {})
            if "pol_vec" in post_dict and post_dict["pol_vec"] is not None:
                post_dict["pol_vec"] = tuple(decode_pol_vec_element(x) for x in post_dict["pol_vec"])
            post_cfg = PostConfig(**post_dict)
    else:
        raise TypeError(f"config must be KorringaConfig or mapping, got {type(config).__name__}")

    dom_spec = cfg_dict.get("domains")
    dom_rots: Optional[Union[str, np.ndarray]] = None
    rots_deg = (0.0,)
    mirs_deg = ()
    if isinstance(dom_spec, str):
        dom_rots = dom_spec
    elif isinstance(dom_spec, list):
        dom_rots = np.asarray(dom_spec, dtype=np.float64)
    elif isinstance(dom_spec, dict):
        raw_mats = dom_spec.get("matrices", dom_spec.get("symmetry"))
        if isinstance(raw_mats, str) or isinstance(raw_mats, np.ndarray) or raw_mats is None:
            dom_rots = raw_mats
        else:
            dom_rots = np.asarray(raw_mats, dtype=np.float64)
        rots_deg = tuple(dom_spec.get("rotations_deg", (0.0,)))
        mirs_deg = tuple(dom_spec.get("mirrors_deg", ()))

    sim = Simulation(
        cluster=cluster,
        initial_state=init_state,
        potential_config=pot_cfg,
        propagator_config=prop_cfg,
        fmm_config=fmm_cfg,
        solver_config=solv_cfg,
        post_config=post_cfg,
        dft_grid=dft_grid,
        external_phases=ext_phases,
        domain_rotations=dom_rots,
        rotations_deg=rots_deg,
        mirrors_deg=mirs_deg,
    )

    scan_cfg = dict(cfg_dict.get("scan") or {})
    scan_type = str(scan_cfg.get("type", "polar")).lower().strip()
    run_kw: Dict[str, Any] = {}
    if device_override is not None:
        run_kw["device"] = device_override
    if formulation_override is not None:
        run_kw["formulation"] = formulation_override
    if method_override is not None:
        run_kw["method"] = method_override
    if propagator_override is not None:
        run_kw["propagator"] = propagator_override

    if scan_type == "polar":
        res = sim.polar_scan(
            ke_eV=float(scan_cfg.get("energy_eV", scan_cfg.get("ke_eV", 150.0))),
            theta_deg=scan_cfg.get("theta_deg"),
            phi_deg=float(scan_cfg.get("phi_deg", 0.0)),
            theta_min_deg=float(scan_cfg.get("theta_min_deg", 0.0)),
            theta_max_deg=float(scan_cfg.get("theta_max_deg", 80.0)),
            step_deg=float(scan_cfg.get("theta_step_deg", 1.0)),
            **run_kw,
        )
    elif scan_type in ("stereographic", "stereo"):
        res = sim.stereographic_scan(
            ke_eV=float(scan_cfg.get("energy_eV", scan_cfg.get("ke_eV", 500.0))),
            theta_deg=scan_cfg.get("theta_deg"),
            phi_deg=scan_cfg.get("phi_deg"),
            theta_1d_deg=scan_cfg.get("theta_1d_deg"),
            phi_1d_deg=scan_cfg.get("phi_1d_deg"),
            n_theta=int(scan_cfg.get("n_theta", 41)),
            theta_max_deg=float(scan_cfg.get("theta_max_deg", 80.0)),
            n_phi=int(scan_cfg.get("n_phi", 72)),
            phi_max_deg=float(scan_cfg.get("phi_max_deg", 355.0)),
            osterwalder=bool(scan_cfg.get("osterwalder", False)),
            **run_kw,
        )
    elif scan_type == "energy":
        res = sim.energy_scan(
            energies_eV=scan_cfg.get("energies_eV"),
            theta_deg=float(scan_cfg.get("theta_deg", 0.0)),
            phi_deg=float(scan_cfg.get("phi_deg", 0.0)),
            e_min_eV=float(scan_cfg.get("e_min_eV", 50.0)),
            e_max_eV=float(scan_cfg.get("e_max_eV", 400.0)),
            step_eV=float(scan_cfg.get("e_step_eV", 5.0)),
            **run_kw,
        )
    else:
        raise ValueError(f"Unsupported scan.type {scan_type!r}; expected polar, stereographic, or energy")

    outputs = output_override if output_override is not None else cfg_dict.get("output")
    if outputs:
        out_list = [outputs] if isinstance(outputs, (str, Path)) else list(outputs)
        for out_p in out_list:
            res.save(out_p)

    return res


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="korringa",
        description="Korringa KKR multiple-scattering photoelectron diffraction (PED) CLI",
    )
    parser.add_argument("-V", "--version", action="version", version=f"korringa {korringa_version()}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run a PED simulation from a JSON config file")
    p_run.add_argument("config", help="Path to JSON configuration file")
    p_run.add_argument("--device", choices=("auto", "cpu", "gpu"), default=None)
    p_run.add_argument("--formulation", choices=("auto", "forward", "reciprocity"), default=None)
    p_run.add_argument(
        "--propagator", choices=("auto", "pair_rtr", "shell_gemm", "fmm", "edgedp"), default=None
    )
    p_run.add_argument(
        "--method", default=None, help="Override solver method (e.g. auto, dense_lu, fgmres_p3, cbs)"
    )
    p_run.add_argument("-o", "--output", default=None, help="Override output file (.json, .csv, or .npz)")
    p_run.add_argument("-q", "--quiet", action="store_true", help="Suppress summary printout")

    p_ver = sub.add_parser("version", help="Print korringa version")
    p_ver.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    p_info = sub.add_parser(
        "info", help="Display compiled extension, SIMD ISA, CPU threads, and CUDA VRAM status"
    )
    p_info.add_argument("--json", action="store_true", help="Emit machine-readable JSON (default)")
    p_info.add_argument("--text", action="store_true", help="Emit human-readable summary instead of JSON")

    sub.add_parser("selftest", help="Run built-in C++/CUDA special-functions self-test")

    p_doc = sub.add_parser(
        "doctor",
        help="Run full health check (C++/CUDA, Taris, optical theorem, reciprocity, BOSS, smoke test)",
    )
    p_doc.add_argument("--json", action="store_true", help="Emit machine-readable JSON report")

    p_tpl = sub.add_parser("template", help="Print or write an example config.json or Job YAML")
    p_tpl.add_argument("-o", "--output", default=None)
    p_tpl.add_argument(
        "--yaml",
        "--job",
        action="store_true",
        dest="yaml_job",
        help="Emit a unified korringa.job/v1 YAML template",
    )

    # nomad subcommand group
    p_nomad = sub.add_parser("nomad", help="NOMAD Metainfo schema, archive parsing, bundling, and upload")
    nomad_sub = p_nomad.add_subparsers(dest="nomad_command", required=True)

    p_nomad_schema = nomad_sub.add_parser("schema", help="Emit korringa.schema.archive.yaml")
    p_nomad_schema.add_argument("--out", default=None, help="Output YAML path (prints to stdout if omitted)")

    p_nomad_parse = nomad_sub.add_parser(
        "parse", help="Parse a .h5, .npz, or .json korringa output into NOMAD archive JSON"
    )
    p_nomad_parse.add_argument("input", help="Path to korringa .h5, .hdf5, .npz, or .json output")
    p_nomad_parse.add_argument(
        "--out", default=None, help="Output archive JSON path (prints to stdout if omitted)"
    )

    p_nomad_bundle = nomad_sub.add_parser(
        "bundle", help="Package one or more runs into a reproducible NOMAD .zip bundle"
    )
    p_nomad_bundle.add_argument("inputs", nargs="+", help="Input result files (.h5, .npz, .json)")
    p_nomad_bundle.add_argument("--out", required=True, help="Output .zip bundle path")
    p_nomad_bundle.add_argument(
        "--no-schema", action="store_true", help="Omit korringa.schema.archive.yaml from bundle"
    )

    p_nomad_upload = nomad_sub.add_parser("upload", help="Upload a NOMAD .zip bundle via REST API v1")
    p_nomad_upload.add_argument("zip", help="Path to NOMAD .zip bundle")
    p_nomad_upload.add_argument("--api-url", default=None, help="Override NOMAD REST API base URL")
    p_nomad_upload.add_argument(
        "--publish", action="store_true", help="Publish upload immediately after processing"
    )
    p_nomad_upload.add_argument(
        "--dry-run", action="store_true", help="Validate and preview upload without network I/O"
    )

    # batch subcommand
    p_batch = sub.add_parser("batch", help="Run a VRAM-admitted, resume-capable batch sweep from a JSON spec")
    p_batch.add_argument("spec", help="Path to batch JSON spec (jobs list, run list, or single run config)")
    p_batch.add_argument(
        "--out-dir", default=None, help="Output directory for atomic .npz artifacts, manifest, and progress"
    )
    p_batch.add_argument("--workers", type=int, default=None, help="Maximum parallel worker processes")
    p_batch.add_argument(
        "--device", choices=("auto", "cpu", "gpu"), default="auto", help="Execution device preference"
    )
    p_batch.add_argument("--no-resume", action="store_true", help="Disable resume-from-disk cache lookup")

    # descriptors subcommand
    p_desc = sub.add_parser(
        "descriptors", help="Compute SO(3)-invariant local (and optional diffraction) ML descriptors"
    )
    p_desc.add_argument(
        "input", help="Path to structure/config/result file (.json, .xyz, .poscar, .cif, .npz, .h5)"
    )
    p_desc.add_argument(
        "--out", default=None, help="Output path (.npz or .json; prints JSON to stdout if omitted)"
    )
    p_desc.add_argument(
        "--r-cut",
        type=float,
        default=8.0,
        help="Cutoff radius in Angstrom for local descriptors (default: 8.0)",
    )

    # tui subcommand
    p_tui = sub.add_parser("tui", help="Launch the optional interactive Textual TUI workbench")
    p_tui.add_argument(
        "--preset", default=None, help="Initial cluster preset (e.g. 'Cu(111)', 'Ag(111)', 'MgO(001)')"
    )
    p_tui.add_argument("--cluster", default=None, help="Path to custom cluster/structure file")
    p_tui.add_argument(
        "--result", default=None, help="Optional saved result file (.json, .npz, .csv) to preload"
    )

    # workflow subcommand (5-card KorringaReport ledger)
    p_wf = sub.add_parser(
        "workflow", help="Run Sample/Probe/Engine/Capture workflow and emit 5-card KorringaReport"
    )
    p_wf.add_argument("config", help="Path to JSON configuration file")
    p_wf.add_argument("--report-json", default=None, help="Write 5-card KorringaReport JSON to path")
    p_wf.add_argument("--out-dir", default=None, help="Directory for captured arrays (.npz)")
    p_wf.add_argument("--method", default="Auto", help="Solver method (default: Auto)")
    p_wf.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    p_wf.add_argument(
        "--capture-all",
        action="store_true",
        help="Capture amplitudes, descriptors, and available scattering metadata",
    )
    return parser


def _expand_batch_scan(scan_cfg: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scan_type = str(scan_cfg.get("type", "polar")).lower().strip()
    if scan_type == "polar":
        e = np.atleast_1d(
            np.asarray(
                scan_cfg.get("energies_eV", scan_cfg.get("energy_eV", scan_cfg.get("ke_eV", 150.0))),
                dtype=np.float64,
            )
        )
        if scan_cfg.get("theta_deg") is not None:
            th = np.asarray(scan_cfg["theta_deg"], dtype=np.float64).ravel()
        else:
            t0 = float(scan_cfg.get("theta_min_deg", 0.0))
            t1 = float(scan_cfg.get("theta_max_deg", 80.0))
            dt = float(scan_cfg.get("theta_step_deg", 2.0))
            th = np.arange(t0, t1 + 0.5 * dt, dt, dtype=np.float64)
        ph = np.full(th.shape, float(scan_cfg.get("phi_deg", 0.0)), dtype=np.float64)
        return e, th, ph
    if scan_type == "energy":
        if scan_cfg.get("energies_eV") is not None:
            e = np.asarray(scan_cfg["energies_eV"], dtype=np.float64).ravel()
        else:
            e0 = float(scan_cfg.get("e_min_eV", 50.0))
            e1 = float(scan_cfg.get("e_max_eV", 400.0))
            de = float(scan_cfg.get("e_step_eV", 5.0))
            e = np.arange(e0, e1 + 0.5 * de, de, dtype=np.float64)
        th = np.array([float(scan_cfg.get("theta_deg", 0.0))], dtype=np.float64)
        ph = np.array([float(scan_cfg.get("phi_deg", 0.0))], dtype=np.float64)
        return e, th, ph
    if scan_type in ("stereographic", "stereo"):
        e = np.atleast_1d(
            np.asarray(
                scan_cfg.get("energies_eV", scan_cfg.get("energy_eV", scan_cfg.get("ke_eV", 500.0))),
                dtype=np.float64,
            )
        )
        if scan_cfg.get("theta_1d_deg") is not None and scan_cfg.get("phi_1d_deg") is not None:
            th = np.asarray(scan_cfg["theta_1d_deg"], dtype=np.float64).ravel()
            ph = np.asarray(scan_cfg["phi_1d_deg"], dtype=np.float64).ravel()
            return e, th, ph
        n_th = int(scan_cfg.get("n_theta", 41))
        n_ph = int(scan_cfg.get("n_phi", 72))
        th_1d = np.linspace(0.0, float(scan_cfg.get("theta_max_deg", 80.0)), n_th)
        ph_1d = np.linspace(0.0, float(scan_cfg.get("phi_max_deg", 355.0)), n_ph)
        th_g, ph_g = np.meshgrid(th_1d, ph_1d, indexing="ij")
        return e, th_g.ravel(), ph_g.ravel()
    raise ValueError(f"Unsupported scan.type {scan_type!r}; expected polar, stereographic, or energy")


def _json_dumps_safe(obj: Any) -> str:
    def _default(x: Any) -> Any:
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.integer):
            return int(x)
        if isinstance(x, np.floating):
            return float(x)
        if isinstance(x, Path):
            return str(x)
        if hasattr(x, "to_dict") and callable(x.to_dict):
            return x.to_dict()
        raise TypeError(f"Object of type {type(x).__name__} is not JSON serializable")

    return json.dumps(obj, indent=2, default=_default) + "\n"


def _cmd_nomad(args: argparse.Namespace) -> int:
    from .io.nomad import (
        NOMAD_PROD_API,
        KorringaNomadParser,
        bundle_nomad_zip,
        generate_nomad_schema_yaml,
        upload_nomad_bundle,
    )

    if args.nomad_command == "schema":
        yaml_text = generate_nomad_schema_yaml(path=args.out)
        if args.out is None:
            sys.stdout.write(yaml_text)
        return 0

    if args.nomad_command == "parse":
        parsed = KorringaNomadParser().parse(args.input)
        text = _json_dumps_safe(parsed)
        if args.out is not None:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
        return 0

    if args.nomad_command == "bundle":
        out_zip = bundle_nomad_zip(
            args.inputs,
            args.out,
            include_schema=not args.no_schema,
        )
        print(
            json.dumps(
                {"bundle": str(out_zip), "inputs": list(args.inputs), "include_schema": not args.no_schema},
                indent=2,
            )
        )
        return 0

    if args.nomad_command == "upload":
        api_url = args.api_url if args.api_url else NOMAD_PROD_API
        resp = upload_nomad_bundle(
            args.zip,
            api_url=api_url,
            publish=bool(args.publish),
            dry_run=bool(args.dry_run),
        )
        sys.stdout.write(_json_dumps_safe(resp))
        return 0

    return 1


def _cmd_batch(args: argparse.Namespace) -> int:
    from .batch import BatchJob, run_batch

    spec_path = Path(args.spec)
    raw = json.loads(spec_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        job_specs = raw
    elif isinstance(raw, Mapping) and isinstance(raw.get("jobs"), list):
        job_specs = list(raw["jobs"])
    elif isinstance(raw, Mapping):
        job_specs = [dict(raw)]
    else:
        raise ValueError(
            "Batch spec JSON must be an object, a {'jobs': [...]} mapping, or a list of job objects"
        )

    jobs = []
    for idx, spec in enumerate(job_specs):
        if not isinstance(spec, Mapping):
            raise ValueError(f"Batch job entry {idx} must be a JSON object")
        job_id = str(spec.get("job_id") or f"{spec_path.stem}_{idx:04d}")
        cl_raw = spec.get("cluster")
        if isinstance(cl_raw, Mapping):
            cluster = build_cluster_from_config({"cluster": dict(cl_raw)})
        else:
            raise ValueError(f"Batch job {job_id!r} must define a 'cluster' object")

        if "energies_eV" in spec and "theta_deg" in spec and "phi_deg" in spec:
            e_arr = np.atleast_1d(np.asarray(spec["energies_eV"], dtype=np.float64))
            th_arr = np.atleast_1d(np.asarray(spec["theta_deg"], dtype=np.float64))
            ph_arr = np.atleast_1d(np.asarray(spec["phi_deg"], dtype=np.float64))
        else:
            e_arr, th_arr, ph_arr = _expand_batch_scan(dict(spec.get("scan") or {}))

        cfg_val = spec.get("config")
        if cfg_val is None:
            sub_cfg = {k: spec[k] for k in ("potential", "propagator", "fmm", "solver", "post") if k in spec}
            cfg_val = sub_cfg or None
        jobs.append(
            BatchJob(
                job_id=job_id,
                cluster=cluster,
                energies_eV=e_arr.tolist(),
                theta_deg=th_arr.tolist(),
                phi_deg=ph_arr.tolist(),
                config=cfg_val,
                external_phases=spec.get("external_phases"),
                metadata=dict(spec["metadata"]) if isinstance(spec.get("metadata"), Mapping) else None,
            )
        )

    summary = run_batch(
        jobs,
        output_dir=args.out_dir,
        max_workers=args.workers,
        device=args.device,
        resume=not args.no_resume,
    )
    printable = {k: v for k, v in summary.items() if k not in ("in_memory_results",)}
    printable["results"] = [r.to_dict() if hasattr(r, "to_dict") else r for r in summary.get("results", [])]
    sys.stdout.write(_json_dumps_safe(printable))
    return 0 if int(summary.get("n_error", 0)) == 0 else 1


def _load_descriptors_payload(path: Path, r_cut: float) -> Dict[str, Any]:
    from .descriptors import compute_diffraction_descriptors, compute_local_descriptors

    suf = path.suffix.lower()
    out: Dict[str, Any] = {"source": str(path), "r_cut_A": float(r_cut)}

    if suf in (".xyz", ".cif") or suf == ".poscar" or path.name.upper().startswith("POSCAR"):
        if suf == ".xyz":
            st = Structure.from_xyz(path)
        elif suf == ".cif":
            st = Structure.from_cif(path)
        else:
            st = Structure.from_poscar(path)
        cl = st.to_cluster()
        out["local"] = compute_local_descriptors(cl, r_cut_A=float(r_cut))
        return out

    if suf == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(obj, Mapping):
            raise ValueError(f"Expected JSON object in {path}")
        if "cluster" in obj and isinstance(obj["cluster"], Mapping):
            cl = build_cluster_from_config(dict(obj))
            out["local"] = compute_local_descriptors(cl, r_cut_A=float(r_cut))
        elif "positions" in obj and "symbols" in obj:
            cl = build_cluster_from_config({"cluster": dict(obj)})
            out["local"] = compute_local_descriptors(cl, r_cut_A=float(r_cut))
        if "intensity" in obj and "theta_deg" in obj:
            out["diffraction"] = compute_diffraction_descriptors(
                np.asarray(obj["intensity"], dtype=np.float64),
                np.asarray(obj["theta_deg"], dtype=np.float64),
                np.asarray(obj["phi_deg"], dtype=np.float64) if obj.get("phi_deg") is not None else None,
                chi=np.asarray(obj["chi"], dtype=np.float64) if obj.get("chi") is not None else None,
                energies_eV=np.asarray(obj["energies_eV"], dtype=np.float64)
                if obj.get("energies_eV") is not None
                else None,
            )
        if "local" not in out and "diffraction" not in out:
            raise ValueError(f"JSON input {path} has neither cluster geometry nor diffraction arrays")
        return out

    if suf == ".npz":
        with np.load(path, allow_pickle=False) as data:
            keys = set(data.files)
            if "intensity" in keys and "theta_deg" in keys:
                out["diffraction"] = compute_diffraction_descriptors(
                    np.asarray(data["intensity"], dtype=np.float64),
                    np.asarray(data["theta_deg"], dtype=np.float64),
                    np.asarray(data["phi_deg"], dtype=np.float64) if "phi_deg" in keys else None,
                    chi=np.asarray(data["chi"], dtype=np.float64) if "chi" in keys else None,
                    energies_eV=np.asarray(data["energies_eV"], dtype=np.float64)
                    if "energies_eV" in keys
                    else None,
                )
            if "positions" in keys and ("z_atomic" in keys or "atomic_numbers" in keys):
                z_key = "z_atomic" if "z_atomic" in keys else "atomic_numbers"

                class _ArrCluster:
                    positions = np.asarray(data["positions"], dtype=np.float64)
                    z_atomic = np.asarray(data[z_key], dtype=np.float64)
                    emitter_index = int(data["emitter_index"]) if "emitter_index" in keys else 0

                out["local"] = compute_local_descriptors(_ArrCluster(), r_cut_A=float(r_cut))
        if "local" not in out and "diffraction" not in out:
            raise ValueError(f"NPZ input {path} has neither cluster geometry nor diffraction arrays")
        return out

    if suf in (".h5", ".hdf5"):
        from .io.hdf5 import load_result_hdf5

        res = load_result_hdf5(path)
        cl_dict = res.get("cluster")
        if isinstance(cl_dict, Mapping) and "positions" in cl_dict and "symbols" in cl_dict:
            cl = build_cluster_from_config({"cluster": dict(cl_dict)})
            out["local"] = compute_local_descriptors(cl, r_cut_A=float(r_cut))
        if "intensity" in res and "theta_deg" in res:
            out["diffraction"] = compute_diffraction_descriptors(
                np.asarray(res["intensity"], dtype=np.float64),
                np.asarray(res["theta_deg"], dtype=np.float64),
                np.asarray(res["phi_deg"], dtype=np.float64) if res.get("phi_deg") is not None else None,
                chi=np.asarray(res["chi"], dtype=np.float64) if res.get("chi") is not None else None,
                energies_eV=np.asarray(res["energies_eV"], dtype=np.float64)
                if res.get("energies_eV") is not None
                else None,
            )
        if "local" not in out and "diffraction" not in out:
            raise ValueError(f"HDF5 input {path} has neither cluster geometry nor diffraction arrays")
        return out

    raise ValueError(
        f"Unsupported input extension {suf!r}; expected .json, .xyz, .poscar, .cif, .npz, .h5, or .hdf5"
    )


def _cmd_descriptors(args: argparse.Namespace) -> int:
    payload = _load_descriptors_payload(Path(args.input), float(args.r_cut))
    if args.out is not None:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if out_p.suffix.lower() == ".npz":
            arrays: Dict[str, np.ndarray] = {}
            for section in ("local", "diffraction"):
                sec_val = payload.get(section)
                if isinstance(sec_val, Mapping):
                    for k, v in sec_val.items():
                        if isinstance(v, (np.ndarray, list, tuple, int, float)):
                            arrays[f"{section}_{k}"] = np.asarray(v)
            arrays["metadata_json"] = np.array(
                json.dumps({"source": payload["source"], "r_cut_A": payload["r_cut_A"]})
            )
            np.savez_compressed(out_p, **arrays)  # type: ignore[arg-type]
        else:
            out_p.write_text(_json_dumps_safe(payload), encoding="utf-8")
        print(
            json.dumps(
                {"output": str(out_p), "sections": [k for k in ("local", "diffraction") if k in payload]},
                indent=2,
            )
        )
    else:
        sys.stdout.write(_json_dumps_safe(payload))
    return 0


def _cmd_tui(args: argparse.Namespace) -> int:
    if args.result is None:
        from .tui import launch_tui

        return int(launch_tui(preset=args.preset, structure_path=args.cluster))

    try:
        from .tui import KorringaTUIApp
    except ImportError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    from .tui.builder import load_result_file

    app = KorringaTUIApp(preset=args.preset, structure_path=args.cluster)
    app.last_result = load_result_file(args.result)
    app.run()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "version":
        ver = korringa_version()
        if args.json:
            print(json.dumps({"version": ver, "compiled": is_compiled()}, indent=2))
        else:
            print(f"korringa {ver}")
        return 0

    if args.command == "info":
        info: Dict[str, Any] = {"version": korringa_version(), "compiled": is_compiled()}
        if is_compiled():
            info.update(backend_info())
        if getattr(args, "text", False) and not getattr(args, "json", False):
            print(f"korringa {info['version']} (compiled={info['compiled']})")
            if info["compiled"]:
                for k in sorted(k for k in info if k not in ("version", "compiled")):
                    print(f"  {k}: {info[k]}")
        else:
            print(json.dumps(info, indent=2))
        return 0

    if args.command == "selftest":
        res = selftest()
        if isinstance(res, dict):
            print(json.dumps(res, indent=2))
            err = float(res.get("max_error", res.get("max_err", 0.0)))
            return 0 if (res.get("passed", True) and err < 1e-10) else 1
        print(f"math_special_selftest max_err = {float(res):.3e}")
        return 0 if float(res) < 1e-10 else 1

    if args.command == "template":
        if getattr(args, "yaml_job", False):
            from .dsl import Job

            txt = Job(name="cu111_example").to_yaml()
        else:
            tpl = {
                "cluster": {
                    "builder": "cu_111",
                    "radius": 6.5,
                    "shape": "paraboloid",
                    "core_level": "3p",
                    "emitter_depth_layers": 1,
                    "l_max": 10,
                    "V0_eV": 10.5,
                    "temperature_K": 300.0,
                },
                "scan": {
                    "type": "polar",
                    "energy_eV": 150.0,
                    "theta_min_deg": 0.0,
                    "theta_max_deg": 80.0,
                    "theta_step_deg": 2.0,
                    "phi_deg": 0.0,
                },
                "potential": {
                    "xc_model": "hedin_lundqvist_complex",
                    "imfp_model": "tpp2m",
                    "adaptive_lmax": False,
                },
                "propagator": {"mode": "auto", "enable_k3_dedup": True},
                "fmm": {"leaf_max_atoms": 16, "multipole_order": 12, "imfp_prune_tau": 1e-5},
                "solver": {"formulation": "auto", "method": "auto", "device": "auto", "tol": 1e-4},
                "post": {"pol_mode": "fixed_linear", "barrier_model": "sharp_snell"},
                "output": "korringa_result.json",
            }
            txt = json.dumps(tpl, indent=2) + "\n"
        if args.output:
            Path(args.output).write_text(txt, encoding="utf-8")
        else:
            sys.stdout.write(txt)
        return 0

    if args.command == "run":
        from .dsl import JOB_SCHEMA_VERSION, Job

        cfg_path = Path(args.config)
        raw_text = cfg_path.read_text(encoding="utf-8")
        if cfg_path.suffix.lower() in (".yaml", ".yml"):
            try:
                import yaml

                cfg = yaml.safe_load(raw_text)
            except ImportError:
                cfg = json.loads(raw_text)
        else:
            cfg = json.loads(raw_text)

        is_job = isinstance(cfg, dict) and (
            cfg.get("schema") == JOB_SCHEMA_VERSION or ("sample" in cfg and "probe" in cfg)
        )
        if is_job:
            from .workflow import ALL_SOLVERS

            job = Job.from_dict(cfg)
            if args.device:
                d_map = {"auto": "Auto", "cpu": "CPU", "gpu": "GPU", "cuda": "GPU"}
                job.engine.device = d_map.get(args.device.lower(), str(args.device))
            if args.formulation:
                f_map = {"auto": "Auto", "forward": "Forward", "reciprocity": "Reciprocity"}
                job.engine.formulation = f_map.get(args.formulation.lower(), str(args.formulation))
            if args.method:
                canon_map = {s.lower(): s for s in ALL_SOLVERS}
                norm_m = args.method.strip().lower().replace("-", "_")
                canon_map_flat = {s.lower().replace("_", ""): s for s in ALL_SOLVERS}
                job.engine.method = canon_map.get(
                    norm_m, canon_map_flat.get(norm_m.replace("_", ""), str(args.method))
                )
            if args.propagator:
                p_map = {
                    "auto": "Auto",
                    "pair_rtr": "PairRTR",
                    "shell_gemm": "ShellGEMM",
                    "fmm": "FmmOctree",
                    "edgedp": "EdgeDP",
                }
                job.engine.propagator = p_map.get(args.propagator.lower(), str(args.propagator))
            res, report = job.run()
            if args.output and hasattr(res, "save"):
                res.save(Path(args.output))
            if not args.quiet:
                print(report.format_cards())
            return 0

        res = run_config(
            cfg,
            device_override=args.device,
            formulation_override=args.formulation,
            method_override=args.method,
            propagator_override=args.propagator,
            output_override=args.output,
        )
        if not args.quiet:
            cert = res.certificate
            print(
                f"korringa [{res.scan_type}] form={res.formulation_used} prop={res.propagator_used} "
                f"method={res.method_used} isa={res.simd_isa_used} iters={res.iterations} "
                f"err_bound={cert.total_estimated_bound:.2e} rss={res.host_rss_mib:.1f} MiB "
                f"vram={res.gpu_vram_mib:.1f} MiB total={res.total_ms:.2f} ms"
            )
        return 0

    if args.command == "nomad":
        return _cmd_nomad(args)

    if args.command == "batch":
        return _cmd_batch(args)

    if args.command == "descriptors":
        return _cmd_descriptors(args)

    if args.command == "tui":
        return _cmd_tui(args)

    if args.command == "doctor":
        return _cmd_doctor(as_json=bool(args.json))

    if args.command == "workflow":
        from .dsl import JOB_SCHEMA_VERSION, Job

        wf_path = Path(args.config)
        raw_wf = wf_path.read_text(encoding="utf-8")
        if wf_path.suffix.lower() in (".yaml", ".yml"):
            import yaml

            cfg = yaml.safe_load(raw_wf)
        else:
            cfg = json.loads(raw_wf)
        if isinstance(cfg, dict) and (
            cfg.get("schema") == JOB_SCHEMA_VERSION or ("sample" in cfg and "probe" in cfg)
        ):
            job = Job.from_dict(cfg)
            if args.out_dir:
                job.capture.output_dir = args.out_dir
            if args.report_json:
                job.capture.report_json = args.report_json
            if args.capture_all:
                job.capture.amplitudes = True
                job.capture.descriptors = True
                job.capture.tmatrix = True
                job.capture.phase_shifts = True
                job.capture.radial_integrals = True
            _, ledger = job.run()
            print(ledger.format_cards())
            return 0
        cluster = build_cluster_from_config(cfg)
        scan_cfg = dict(cfg.get("scan", {}))
        energies, th, ph = _expand_batch_scan(scan_cfg)
        sample = Sample(
            structure=cluster,
            emitter_indices=[int(cluster.emitter_index)],
            temperature_k=float(cluster.temperature_K),
        )
        probe = Probe(
            spectroscopy="PED",
            energies_ev=energies.tolist(),
            core_level=str(cluster.core_level),
            theta_deg=th,
            phi_deg=ph,
            scan_type=str(scan_cfg.get("type", "polar")).lower(),
        )
        engine = Engine(
            method=args.method,
            device=args.device,
            potential_backend=str(cfg.get("potential_backend", "builtin")),
        )
        capture = Capture(
            amplitudes=bool(args.capture_all),
            descriptors=bool(args.capture_all),
            tmatrix=bool(args.capture_all),
            phase_shifts=bool(args.capture_all),
            radial_integrals=bool(args.capture_all),
            output_dir=args.out_dir,
            report_json=args.report_json,
        )
        _, ledger = run_workflow(sample, probe, engine, capture)
        assert isinstance(ledger, KorringaReport)
        print(ledger.format_cards())
        return 0

    return 1


def _cmd_doctor(*, as_json: bool = False) -> int:
    """Fast end-to-end health check for C++/CUDA, Taris, physics identities, optional extras, and Job smoke test."""
    import os
    import time as _time
    import korringa as kg
    from . import dsl, workflow

    checks: list[dict[str, Any]] = []

    def _rec(name: str, ok: bool, detail: str, *, required: bool = True) -> None:
        checks.append({"name": name, "ok": bool(ok), "required": bool(required), "detail": detail})

    # 1. Compiled extension & threads
    try:
        comp = bool(kg.is_compiled())
        isa = str(kg.cpu_info().get("simd_isa", "unknown")) if hasattr(kg, "cpu_info") else "compiled"
        _rec("cpp_extension", comp, f"version={kg.version()} isa={isa} nproc={os.cpu_count()}")
    except Exception as exc:
        _rec("cpp_extension", False, str(exc))

    # 2. CUDA telemetry
    try:
        gi = kg.gpu_info()
        cuda_ok = bool(gi.get("cuda_available", False))
        detail = f"compiled={gi.get('cuda_compiled')} avail={cuda_ok} free={gi.get('vram_free_mib', 0):.0f}/{gi.get('vram_total_mib', 0):.0f} MiB"
        _rec("cuda_gpu", cuda_ok, detail, required=False)
    except Exception as exc:
        _rec("cuda_gpu", False, str(exc), required=False)

    # 3. Taris bridge + MT/T-matrix + optical theorem
    try:
        try:
            import taris
        except ModuleNotFoundError:
            _tp = Path(__file__).resolve().parents[2] / "extern" / "taris" / "python"
            if (_tp / "taris" / "__init__.py").is_file() and str(_tp) not in sys.path:
                sys.path.insert(0, str(_tp))
            import taris
        cl_t = kg.cu_111(radius=4.0, depth=3.0, l_max=4)
        tc = taris.Cluster(
            [str(s) for s in cl_t.symbols],
            np.asarray(cl_t.positions, dtype=np.float64),
            absorber_index=int(cl_t.emitter_index),
        )
        mt = taris.build_muffintin(tc, xc="hl", mt_mode="norman")
        tm = taris.compute_tmatrix(
            mt, np.array([100.0, 150.0]), relativity="sr", lmax_mode="imposed", imposed_lmax=4
        )
        dl = np.asarray(tm.delta_all, dtype=np.complex128)
        t_vals = np.exp(1j * dl) * np.sin(dl)
        k_eff = getattr(tm, "k_eff", None)
        k_ang = (np.asarray(k_eff, dtype=np.complex128) / 0.529177210903) if k_eff is not None else None
        viol = float(workflow.audit_optical_theorem(t_vals, k_tilde=k_ang))
        _rec(
            "taris_bridge",
            viol < 0.1,
            f"taris={taris.version()} n_proto={len(mt.prototypes)} opt_thm_viol={viol:.2e}",
        )
    except Exception as exc:
        _rec("taris_bridge", False, str(exc), required=False)

    # 4. Exact Forward == Reciprocity identity on small Cu(111) cluster
    try:
        cl_r = kg.cu_111(radius=4.0, depth=3.0, l_max=4)
        th = np.array([0.0, 20.0, 40.0])
        ph = np.array([0.0, 0.0, 0.0])
        r_fwd = kg.Simulation(
            cl_r,
            solver_config=kg.SolverConfig(
                method="dense_lu", formulation="forward", device="cpu", precision="fp64"
            ),
        ).run([150.0], th, ph)
        r_rec = kg.Simulation(
            cl_r,
            solver_config=kg.SolverConfig(
                method="dense_lu", formulation="reciprocity", device="cpu", precision="fp64"
            ),
        ).run([150.0], th, ph)
        a_f = np.asarray(r_fwd.intensity, dtype=np.float64).ravel()
        a_r = np.asarray(r_rec.intensity, dtype=np.float64).ravel()
        rel = float(np.max(np.abs(a_f - a_r)) / max(float(np.max(np.abs(a_f))), 1e-30))
        _rec("reciprocity_identity", rel < 1e-8, f"rel_diff={rel:.2e}")
    except Exception as exc:
        _rec("reciprocity_identity", False, str(exc))

    # 5. Optional integrations
    extras = []
    for mod in ("ase", "h5py", "textual", "matplotlib", "yaml", "boss", "torch"):
        try:
            m = __import__(mod)
            extras.append(f"{mod}={getattr(m, '__version__', 'ok')}")
        except ImportError:
            extras.append(f"{mod}=missing")
    _rec("optional_extras", True, ", ".join(extras), required=False)

    # 6. End-to-end kg.Job + ClusterCertificate smoke test
    try:
        t0 = _time.perf_counter()
        j = dsl.Job(
            name="doctor_smoke",
            sample=dsl.StructureSpec.preset("Cu(111)", radius_A=4.0, depth_A=3.0, l_max=4),
            potential=dsl.PotentialSpec.builtin(),
            probe=dsl.ProbeSpec.polar(core_level="3p", energy_eV=150.0, theta=(0.0, 40.0, 20.0)),
            engine=workflow.Engine(method="SingleScattering", device="CPU", precision="FP64"),
        )
        vc = j.build_verified_cluster()
        res, _ = j.run()
        dt_ms = (_time.perf_counter() - t0) * 1000.0
        _rec("job_smoke_test", res.intensity.size == 3, f"{vc.summary()} | {dt_ms:.1f} ms")
    except Exception as exc:
        _rec("job_smoke_test", False, str(exc))

    all_ok = all(c["ok"] for c in checks if c["required"])
    if as_json:
        sys.stdout.write(_json_dumps_safe({"ok": all_ok, "checks": checks}))
    else:
        print(f"korringa doctor (v{kg.version()})")
        for c in checks:
            mark = "PASS" if c["ok"] else ("WARN" if not c["required"] else "FAIL")
            print(f"  [{mark}] {c['name']:22s} {c['detail']}")
        print(f"Overall: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


__all__ = ["build_cluster_from_config", "run_config", "main"]
