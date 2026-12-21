"""Interactive Textual terminal user interface for Taris."""

from __future__ import annotations

from dataclasses import dataclass, replace
import pathlib
import time
from typing import Any

import numpy as np
from rich.syntax import Syntax
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, ScrollableContainer, Vertical
from textual.widgets import (
    Button,
    DataTable,
    Footer,
    Header,
    Input,
    Label,
    RichLog,
    Select,
    Static,
    Switch,
    TabbedContent,
    TabPane,
)

import taris
from taris.constants import BOHR_TO_ANGSTROM, RY_TO_EV
from taris.muffintin import Cluster
from taris.tui.builder import (
    ADSORBATE_SITES,
    CARVE_SHAPES,
    CRYSTAL_STRUCTURES,
    DEFECT_KINDS,
    PRESET_NAMES,
    PRESET_SPECS,
    SOURCE_MODES,
    BuilderSpec,
    ModOp,
    build_structure,
    generate_builder_script_lines,
    parse_facet,
    parse_vec3,
)
from taris.tui.renderers import braille_plot, rgb_to_halfblock

PRESET_STRUCTURES = PRESET_NAMES
_CURVE_COLORS = ("#38bdf8", "#f59e0b", "#34d399", "#f472b6", "#a78bfa")


@dataclass
class TUIState:
    """Snapshot of all user-configured controls for script generation & execution."""

    structure_preset: str = "Diamond Si"
    structure_path: str = ""
    radius_ang: float = 4.8
    spectroscopy: str = "PED"
    level: str = "2p"
    energy_spec: str = "100,200,300"
    xc: str = "hl"
    elf_preset: str = "auto"
    n_poles: int = 16
    imfp: str = "auto"
    relativity: str = "sr"
    mt_mode: str = "norman"
    overlap: float = 0.0
    core_hole_fraction: float = 1.0
    v0_shift_ev: float = 0.0
    s02: float = 1.0
    real_phases_only: bool = False
    backend: str = "cpu"
    precision: str = "fp64"
    use_cache: bool = True
    bo_max_es: int = 10
    bo_n_init: int = 4
    bo_n_iter: int = 6
    export_dir: str = "./taris_tui_out"


def parse_energy_spec(spec: str) -> list[float]:
    """Parse ``'300'``, ``'100,300,500'``, or ``'50:400:8'`` into sorted positive eV."""
    s = spec.strip()
    if not s:
        raise ValueError("Energy specification cannot be empty.")
    if ":" in s:
        parts = [p.strip() for p in s.split(":")]
        if len(parts) != 3:
            raise ValueError("Range format must be start:stop:count (e.g. 50:400:8).")
        lo, hi = float(parts[0]), float(parts[1])
        n = int(parts[2])
        if n < 1 or lo <= 0.0 or hi <= 0.0:
            raise ValueError("Energy range values must be positive with count >= 1.")
        vals = np.linspace(lo, hi, n).tolist()
    else:
        vals = [float(tok.strip()) for tok in s.split(",") if tok.strip()]
    if not vals or any((not np.isfinite(v)) or v <= 0.0 for v in vals):
        raise ValueError("All kinetic energies must be finite and > 0 eV.")
    return [float(v) for v in vals]


def build_preset_cluster(preset: str, radius_ang: float = 4.8) -> Cluster:
    """Construct a ready-to-run Cluster from one of the built-in presets."""
    if preset not in PRESET_SPECS:
        raise ValueError(f"Unknown structure preset: {preset!r}")
    spec, ops = PRESET_SPECS[preset]
    spec = replace(spec, radius_ang=max(2.8, float(radius_ang)))
    _atoms, cl = build_structure(spec, ops)
    return cl


def generate_reproducible_script(
    state: TUIState,
    *,
    builder_spec: BuilderSpec | None = None,
    mod_ops: list[ModOp] | tuple[ModOp, ...] = (),
    has_es: bool = False,
) -> str:
    """Emit a clean standalone Python script reproducing the current TUI state."""
    try:
        energies = parse_energy_spec(state.energy_spec)
    except ValueError:
        energies = [100.0, 200.0, 300.0]

    lines = [
        '"""Reproducible Taris script exported from taris tui."""',
        "import taris",
        "",
    ]
    if builder_spec is not None:
        lines.extend(generate_builder_script_lines(builder_spec, mod_ops))
    else:
        spec, ops = PRESET_SPECS.get(state.structure_preset, PRESET_SPECS["Diamond Si"])
        spec = replace(spec, radius_ang=state.radius_ang, core_hole=state.level)
        if state.structure_path.strip():
            spec = replace(spec, source_mode="file_raw", formula_or_path=state.structure_path.strip())
            ops = []
        lines.extend(generate_builder_script_lines(spec, ops))

    if has_es:
        lines += [
            "",
            f"bo = taris.optimize_empty_spheres(cluster, level={state.level!r}, xc={state.xc!r}, relativity={state.relativity!r}, max_empty_spheres={state.bo_max_es}, n_init={state.bo_n_init}, n_iter={state.bo_n_iter})",
            "cluster = bo.best_cluster",
        ]

    imfp_repr = "None" if state.imfp == "auto" else repr(state.imfp)
    use_preset_poles = state.xc in ("mpse", "mpse_real", "penn") and state.elf_preset != "auto"
    if use_preset_poles:
        lines += [
            "",
            f"with taris.get_optical_poles({state.elf_preset!r}, n_poles={int(state.n_poles)}) as poles:",
            "    calc = taris.Calculator(",
            f"        spectroscopy={state.spectroscopy!r},",
            f"        xc={state.xc!r},",
            f"        relativity={state.relativity!r},",
            f"        imfp={imfp_repr},",
            "        poles=poles,",
            f"        mt_mode={state.mt_mode!r},",
            f"        radius_overlapping={state.overlap:.4f},",
            f"        core_hole_fraction={state.core_hole_fraction:.3f},",
            f"        v0_shift_ev={state.v0_shift_ev:.3f},",
            f"        s02={state.s02:.3f},",
            f"        real_phases_only={state.real_phases_only!r},",
            f"        backend={state.backend!r},",
            f"        precision={state.precision!r},",
            f"        cache={state.use_cache!r},",
            "    )",
            f"    res = calc.calculate(cluster, {energies!r}, level={state.level!r})",
            f'print(f"V0={{res.tmatrix.v0_ry[0]*{RY_TO_EV:.6f}:.2f}} eV, l_max={{res.tmatrix.max_l_global}}")',
            "",
        ]
    else:
        lines += [
            "",
            "calc = taris.Calculator(",
            f"    spectroscopy={state.spectroscopy!r},",
            f"    xc={state.xc!r},",
            f"    relativity={state.relativity!r},",
            f"    imfp={imfp_repr},",
            f"    mt_mode={state.mt_mode!r},",
            f"    radius_overlapping={state.overlap:.4f},",
            f"    core_hole_fraction={state.core_hole_fraction:.3f},",
            f"    v0_shift_ev={state.v0_shift_ev:.3f},",
            f"    s02={state.s02:.3f},",
            f"    real_phases_only={state.real_phases_only!r},",
            f"    backend={state.backend!r},",
            f"    precision={state.precision!r},",
            f"    cache={state.use_cache!r},",
            ")",
            f"res = calc.calculate(cluster, {energies!r}, level={state.level!r})",
            f'print(f"V0={{res.tmatrix.v0_ry[0]*{RY_TO_EV:.6f}:.2f}} eV, l_max={{res.tmatrix.max_l_global}}")',
            "",
        ]
    return "\n".join(lines)


def _count_empty_spheres(cluster: Cluster) -> int:
    return sum(1 for s in cluster.symbols if s.strip().upper() in ("X", "ES", "EMPTY"))


def _cluster_summary_line(cluster: Cluster) -> str:
    n_tot = len(cluster.symbols)
    n_es = _count_empty_spheres(cluster)
    n_real = n_tot - n_es
    comp: dict[str, int] = {}
    for s in cluster.symbols:
        k = "Z=0 ES" if s.strip().upper() in ("X", "ES", "EMPTY") else s
        comp[k] = comp.get(k, 0) + 1
    comp_txt = ", ".join(f"{k}:{v}" for k, v in comp.items())
    pos = np.asarray(cluster.positions_angstrom, dtype=np.float64)
    abs_pos = pos[cluster.absorber_index]
    r_max = float(np.max(np.linalg.norm(pos - abs_pos, axis=1))) if len(pos) else 0.0
    return (
        f"[bold #38bdf8]Atoms:[/] {n_real}  |  "
        f"[bold #22d3ee]Z=0 ES:[/] {n_es}  |  "
        f"[bold #f59e0b]Abs:[/] #{cluster.absorber_index} ({cluster.symbols[cluster.absorber_index]})  |  "
        f"[bold]R_max:[/] {r_max:.2f} Å  |  {comp_txt}"
    )


class TarisTUI(App[None]):
    """Interactive Textual workbench for Taris."""

    TITLE = f"Taris v{taris.__version__} — Relativistic Scattering & Spectroscopy Workbench"
    SUB_TITLE = "General surface/defect builder, T-matrix, optical self-energy, BO empty spheres & 3D preview"

    CSS = """
    Screen {
        background: #0f172a;
        color: #e2e8f0;
    }
    Header {
        background: #0b1120;
        color: #38bdf8;
    }
    Footer {
        background: #0b1120;
        color: #94a3b8;
    }
    #main-split {
        height: 1fr;
    }
    #sidebar {
        width: 37;
        background: #111827;
        border-right: solid #334155;
        padding: 1 1;
        overflow-x: hidden;
    }
    .sec-title {
        color: #38bdf8;
        text-style: bold;
        margin-top: 1;
        margin-bottom: 0;
        border-bottom: solid #1e293b;
    }
    .sec-title-top {
        color: #38bdf8;
        text-style: bold;
        margin-bottom: 0;
        border-bottom: solid #1e293b;
    }
    .ctrl-label {
        color: #94a3b8;
        height: 1;
        margin-top: 0;
    }
    .row-2 {
        height: 4;
        margin-bottom: 0;
    }
    .row-2 > Vertical {
        width: 1fr;
        margin-right: 1;
    }
    .row-2 > Vertical:last-child {
        margin-right: 0;
    }
    .row-3 {
        height: 4;
        margin-bottom: 0;
    }
    .row-3 > Vertical {
        width: 1fr;
        margin-right: 1;
    }
    .row-3 > Vertical:last-child {
        margin-right: 0;
    }
    .row-4 {
        height: 4;
        margin-bottom: 0;
    }
    .row-4 > Vertical {
        width: 1fr;
        margin-right: 1;
    }
    .row-4 > Vertical:last-child {
        margin-right: 0;
    }
    .row-btn {
        height: 3;
        margin-top: 0;
        margin-bottom: 1;
        align: left middle;
    }
    .row-btn Button {
        margin-right: 1;
        min-width: 13;
    }
    .row-btn Label {
        color: #cbd5e1;
        height: 3;
        content-align: left middle;
        margin-left: 1;
        margin-right: 1;
    }
    Input {
        height: 3;
        background: #1e293b;
        border: tall #334155;
        color: #f1f5f9;
        margin-bottom: 0;
    }
    Input:focus {
        border: tall #38bdf8;
    }
    Select {
        height: 3;
        margin-bottom: 0;
    }
    .switch-row {
        height: 3;
        align: left middle;
    }
    .switch-row Label {
        width: 1fr;
        color: #cbd5e1;
        content-align: left middle;
        height: 3;
    }
    .action-btn {
        width: 100%;
        margin-top: 1;
    }
    .builder-card {
        background: #111827;
        border: round #334155;
        padding: 0 1;
        margin-bottom: 1;
        height: auto;
    }
    #ops-stack {
        background: #0b1120;
        border: round #1e293b;
        padding: 0 1;
        min-height: 3;
        height: auto;
        color: #cbd5e1;
        margin-bottom: 0;
    }
    #workspace {
        width: 1fr;
        height: 1fr;
        padding: 0 1;
    }
    TabbedContent {
        height: 1fr;
    }
    TabPane {
        padding: 1 1;
        background: #0f172a;
    }
    #builder-scroll {
        height: 1fr;
        overflow-x: hidden;
    }
    #cam-bar {
        height: 3;
        margin-bottom: 1;
        align: left middle;
    }
    #cam-bar Button {
        margin-right: 1;
        min-width: 11;
    }
    #cam-bar Label {
        margin-left: 1;
        margin-right: 1;
        color: #cbd5e1;
        height: 3;
        content-align: left middle;
    }
    .kpi-strip {
        height: auto;
        min-height: 3;
        background: #1e293b;
        border: round #334155;
        padding: 0 1;
        content-align: left middle;
        margin-bottom: 1;
    }
    #cluster-canvas {
        width: 100%;
        height: 1fr;
        background: #ffffff;
        color: #0f172a;
        border: round #38bdf8;
        content-align: center middle;
        overflow: hidden;
    }
    .plot-box {
        background: #0b1120;
        border: round #334155;
        padding: 0 1;
        height: auto;
        margin-bottom: 1;
    }
    DataTable {
        height: 9;
        background: #0b1120;
        border: round #334155;
        margin-bottom: 1;
    }
    #export-bar {
        height: 3;
        margin-bottom: 1;
    }
    #export-bar Button {
        margin-right: 1;
        min-width: 11;
    }
    #script-box {
        height: 1fr;
        background: #0b1120;
        border: round #334155;
        padding: 0 1;
        overflow-y: auto;
    }
    #log-panel {
        height: 6;
        background: #020617;
        border-top: solid #334155;
        padding: 0 1;
    }
    """

    BINDINGS = [
        Binding("r", "run_taris", "Run Taris"),
        Binding("b", "run_bo", "BO ES"),
        Binding("e", "focus_export", "Export"),
        Binding("1", "tab_1", "Builder"),
        Binding("2", "tab_2", "3D View"),
        Binding("3", "tab_3", "Pot/BO"),
        Binding("4", "tab_4", "T-Mat"),
        Binding("5", "tab_5", "Export"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(
        self,
        *,
        structure_path: str | pathlib.Path | None = None,
        spectroscopy_preset: str = "ped",
        initial_preset: str | None = None,
    ) -> None:
        super().__init__()
        self._startup_path = str(structure_path) if structure_path else ""
        self._startup_spec = spectroscopy_preset.upper() if spectroscopy_preset else "PED"
        if self._startup_spec not in ("PED", "XAS", "LEED", "AED"):
            self._startup_spec = "PED"
        self._startup_preset = initial_preset or "Diamond Si"
        if self._startup_preset not in PRESET_SPECS:
            self._startup_preset = "Diamond Si"

        if self._startup_path:
            ext = pathlib.Path(self._startup_path).suffix.lower()
            s_mode = "file_cleave" if ext in (".cif", ".vasp", ".poscar") else "file_raw"
            self.builder_spec = BuilderSpec(
                source_mode=s_mode,
                formula_or_path=self._startup_path,
                crystalstructure="auto",
                a_ang=None,
                facet=(1, 1, 1),
                layers=5,
                shape="hemisphere",
                radius_ang=4.8,
                absorber="surface",
                core_hole="2p",
            )
            self.mod_ops: list[ModOp] = []
        else:
            p_spec, p_ops = PRESET_SPECS[self._startup_preset]
            self.builder_spec = replace(p_spec)
            self.mod_ops = [ModOp(op.kind, dict(op.params)) for op in p_ops]

        self.cluster: Cluster | None = None
        self.atoms: Any | None = None
        self.last_result: Any | None = None
        self.last_bo_result: Any | None = None
        self.last_wall_s: float = 0.0
        self.cam_elev: float = 22.0
        self.cam_azim: float = 34.0
        self.show_es: bool = True
        self.show_poly: bool = True
        self.last_rgb: np.ndarray | None = None
        self._busy: bool = False
        self._syncing_widgets: bool = False

    def compose(self) -> ComposeResult:
        gpu_opts = [("CPU (OpenMP)", "cpu")]
        if taris.gpu_available():
            gpu_opts.append(("GPU (CUDA)", "gpu"))

        s = self.builder_spec
        facet_str = ",".join(str(x) for x in s.facet)
        a_str = "" if s.a_ang is None else f"{s.a_ang:g}"
        c_str = "" if s.c_ang is None else f"{s.c_ang:g}"
        depth_str = "" if s.depth_ang is None else f"{s.depth_ang:g}"

        yield Header(show_clock=True)
        with Horizontal(id="main-split"):
            with ScrollableContainer(id="sidebar"):
                yield Label("QUICK PRESET", classes="sec-title-top")
                yield Select(
                    [(p, p) for p in PRESET_NAMES],
                    value=self._startup_preset,
                    allow_blank=False,
                    id="sel-preset",
                )
                yield Button("Load Preset into Builder", id="btn-preset", variant="default", classes="action-btn")

                yield Label("PHYSICS & SELF-ENERGY", classes="sec-title")
                with Horizontal(classes="row-2"):
                    with Vertical():
                        yield Label("Spectroscopy", classes="ctrl-label")
                        yield Select(
                            [("PED", "PED"), ("XAS", "XAS"), ("LEED", "LEED"), ("AED", "AED")],
                            value=self._startup_spec,
                            allow_blank=False,
                            id="sel-spec",
                        )
                    with Vertical():
                        yield Label("Relativity", classes="ctrl-label")
                        yield Select(
                            [("SR", "sr"), ("SO", "so"), ("NR", "nr")],
                            value="sr",
                            allow_blank=False,
                            id="sel-rel",
                        )
                with Horizontal(classes="row-2"):
                    with Vertical():
                        yield Label("Core level", classes="ctrl-label")
                        yield Input(value=s.core_hole, id="inp-level")
                    with Vertical():
                        yield Label("Core hole q", classes="ctrl-label")
                        yield Input(value="1.0", id="inp-chf")
                yield Label("Energies eV (a | a,b | a:b:n)", classes="ctrl-label")
                yield Input(value="100,200,300", id="inp-energies")
                with Horizontal(classes="row-2"):
                    with Vertical():
                        yield Label("XC model", classes="ctrl-label")
                        yield Select(
                            [
                                ("HL", "hl"),
                                ("MPSE (GW)", "mpse"),
                                ("MPSE real", "mpse_real"),
                                ("Penn FPA", "penn"),
                                ("DH cmp", "dh_complex"),
                                ("DH real", "dh_real"),
                                ("HL real", "hl_real"),
                                ("Xα", "xalpha"),
                            ],
                            value="hl",
                            allow_blank=False,
                            id="sel-xc",
                        )
                    with Vertical():
                        yield Label("IMFP", classes="ctrl-label")
                        yield Select(
                            [("Auto (XC)", "auto"), ("TPP-2M", "tpp2m")],
                            value="auto",
                            allow_blank=False,
                            id="sel-imfp",
                        )
                with Horizontal(classes="row-2"):
                    with Vertical():
                        yield Label("ELF preset", classes="ctrl-label")
                        yield Select(
                            [
                                ("Auto (Voronoi)", "auto"),
                                ("Al", "Al"),
                                ("Cu", "Cu"),
                                ("Au", "Au"),
                                ("Si", "Si"),
                                ("MgO", "MgO"),
                                ("Diamond", "Diamond"),
                            ],
                            value="auto",
                            allow_blank=False,
                            id="sel-elf",
                        )
                    with Vertical():
                        yield Label("Poles N_p", classes="ctrl-label")
                        yield Input(value="16", id="inp-npoles")

                yield Label("MUFFIN-TIN & BACKEND", classes="sec-title")
                with Horizontal(classes="row-2"):
                    with Vertical():
                        yield Label("MT mode", classes="ctrl-label")
                        yield Select(
                            [
                                ("Norman", "norman"),
                                ("Norman Q", "norman_charge"),
                                ("Touching", "touching"),
                                ("AFOLP", "afolp"),
                            ],
                            value="norman",
                            allow_blank=False,
                            id="sel-mt",
                        )
                    with Vertical():
                        yield Label("Overlap", classes="ctrl-label")
                        yield Input(value="0.0", id="inp-overlap")
                with Horizontal(classes="row-2"):
                    with Vertical():
                        yield Label("ΔV0 (eV)", classes="ctrl-label")
                        yield Input(value="0.0", id="inp-v0shift")
                    with Vertical():
                        yield Label("S₀²", classes="ctrl-label")
                        yield Input(value="1.0", id="inp-s02")
                with Horizontal(classes="row-2"):
                    with Vertical():
                        yield Label("BO max ES", classes="ctrl-label")
                        yield Input(value="10", id="inp-bo-max")
                    with Vertical():
                        yield Label("Backend", classes="ctrl-label")
                        yield Select(gpu_opts, value="cpu", allow_blank=False, id="sel-backend")
                with Horizontal(classes="row-2"):
                    with Vertical():
                        yield Label("Precision", classes="ctrl-label")
                        yield Select(
                            [
                                ("FP64", "fp64"),
                                ("FP32", "fp32"),
                                ("TF32 mix", "mixed"),
                                ("FP16 TC", "tensor_fp16"),
                            ],
                            value="fp64",
                            allow_blank=False,
                            id="sel-prec",
                        )
                    with Vertical():
                        yield Label("real_phases", classes="ctrl-label")
                        yield Switch(value=False, id="sw-real")
                with Horizontal(classes="switch-row"):
                    yield Label("3-Level Cache")
                    yield Switch(value=True, id="sw-cache")

                yield Button("▶ Run Taris (r)", id="btn-run", variant="primary", classes="action-btn")
                yield Button("✦ BO Empty Spheres (b)", id="btn-bo", variant="warning", classes="action-btn")
                yield Button("↓ Export & Code (e)", id="btn-go-export", variant="success", classes="action-btn")

            with Vertical(id="workspace"):
                with TabbedContent(initial="tab-builder", id="tabs"):
                    with TabPane("1: Builder", id="tab-builder"):
                        with ScrollableContainer(id="builder-scroll"):
                            yield Static("Loading…", id="builder-meta", classes="kpi-strip")

                            with Vertical(classes="builder-card"):
                                yield Label("A. INPUT SOURCE & SURFACE ORIENTATION", classes="sec-title-top")
                                with Horizontal(classes="row-2"):
                                    with Vertical():
                                        yield Label("Source mode", classes="ctrl-label")
                                        yield Select(SOURCE_MODES, value=s.source_mode, allow_blank=False, id="b-mode")
                                    with Vertical():
                                        yield Label("Element / Formula / File path", classes="ctrl-label")
                                        yield Input(value=s.formula_or_path, placeholder="Cu, Si, GaAs, or /path/to.cif", id="b-src")
                                with Horizontal(classes="row-3"):
                                    with Vertical():
                                        yield Label("Crystal", classes="ctrl-label")
                                        yield Select([(cs, cs) for cs in CRYSTAL_STRUCTURES], value=s.crystalstructure, allow_blank=False, id="b-cs")
                                    with Vertical():
                                        yield Label("a (Å, optional)", classes="ctrl-label")
                                        yield Input(value=a_str, placeholder="auto", id="b-a")
                                    with Vertical():
                                        yield Label("c (Å, optional)", classes="ctrl-label")
                                        yield Input(value=c_str, placeholder="auto", id="b-c")
                                with Horizontal(classes="row-3"):
                                    with Vertical():
                                        yield Label("Miller (h,k,l)", classes="ctrl-label")
                                        yield Input(value=facet_str, id="b-facet")
                                    with Vertical():
                                        yield Label("Layers", classes="ctrl-label")
                                        yield Input(value=str(s.layers), id="b-layers")
                                    with Vertical():
                                        yield Label("Vacuum (Å)", classes="ctrl-label")
                                        yield Input(value=f"{s.vacuum_ang:g}", id="b-vac")

                            with Vertical(classes="builder-card"):
                                yield Label("B. CLUSTER SHAPE & ABSORBER", classes="sec-title-top")
                                with Horizontal(classes="row-4"):
                                    with Vertical():
                                        yield Label("Shape", classes="ctrl-label")
                                        yield Select([(sh, sh) for sh in CARVE_SHAPES], value=s.shape, allow_blank=False, id="b-shape")
                                    with Vertical():
                                        yield Label("Radius (Å)", classes="ctrl-label")
                                        yield Input(value=f"{s.radius_ang:g}", id="b-radius")
                                    with Vertical():
                                        yield Label("Depth (Å)", classes="ctrl-label")
                                        yield Input(value=depth_str, placeholder="auto", id="b-depth")
                                    with Vertical():
                                        yield Label("Cone (°)", classes="ctrl-label")
                                        yield Input(value=f"{s.cone_half_angle_deg:g}", id="b-cone")
                                with Horizontal(classes="row-2"):
                                    with Vertical():
                                        yield Label("Absorber (surface|sub|ads|bulk|layer:n|idx)", classes="ctrl-label")
                                        yield Input(value=s.absorber, id="b-abs")
                                    with Vertical():
                                        yield Label("Abs symbol filter (optional)", classes="ctrl-label")
                                        yield Input(value=s.absorber_symbol or "", placeholder="e.g. Ga, O", id="b-abs-sym")
                                with Horizontal(classes="row-btn"):
                                    yield Button("Build / Carve Cluster", id="btn-build", variant="primary")
                                    yield Button("Clear Ops", id="btn-clear-ops", variant="default")
                                    yield Button("Undo Last", id="btn-undo-op", variant="default")
                                    yield Button("View 3D →", id="btn-view-3d", variant="success")

                            with Vertical(classes="builder-card"):
                                yield Label("C. ADSORBATES, DEFECTS, RELAXATION & EMPTY SPHERES", classes="sec-title-top")
                                with Horizontal(classes="row-4"):
                                    with Vertical():
                                        yield Label("Ads species", classes="ctrl-label")
                                        yield Input(value="O", placeholder="O, CO, Au", id="op-ads-sp")
                                    with Vertical():
                                        yield Label("Site", classes="ctrl-label")
                                        yield Select([(st, st) for st in ADSORBATE_SITES], value="fcc", allow_blank=False, id="op-ads-site")
                                    with Vertical():
                                        yield Label("Height (Å)", classes="ctrl-label")
                                        yield Input(value="1.85", id="op-ads-h")
                                    with Vertical():
                                        yield Label("Tilt,Azim (°)", classes="ctrl-label")
                                        yield Input(value="0,0", id="op-ads-ang")
                                with Horizontal(classes="row-btn"):
                                    yield Button("+ Add Adsorbate", id="btn-add-ads", variant="default")
                                    yield Label("On slab")
                                    yield Switch(value=True, id="op-ads-slab")
                                    yield Label("Abs on ads")
                                    yield Switch(value=False, id="op-ads-abs")
                                with Horizontal(classes="row-4"):
                                    with Vertical():
                                        yield Label("Move dx,dy,dz", classes="ctrl-label")
                                        yield Input(value="0,0,0.1", id="op-mv-vec")
                                    with Vertical():
                                        yield Label("Defect type", classes="ctrl-label")
                                        yield Select(DEFECT_KINDS, value="vacancy", allow_blank=False, id="op-def-kind")
                                    with Vertical():
                                        yield Label("Species", classes="ctrl-label")
                                        yield Input(value="Ag", placeholder="Ag / H", id="op-def-sp")
                                    with Vertical():
                                        yield Label("Target (nn|idx|xyz)", classes="ctrl-label")
                                        yield Input(value="nearest_neighbor", id="op-def-tgt")
                                with Horizontal(classes="row-btn"):
                                    yield Button("Move Ads", id="btn-mv-ads", variant="default")
                                    yield Button("+ Add Defect", id="btn-add-def", variant="default")
                                    yield Label("Shell")
                                    yield Input(value="1", id="op-def-shell")
                                with Horizontal(classes="row-4"):
                                    with Vertical():
                                        yield Label("Relax layer", classes="ctrl-label")
                                        yield Input(value="1", id="op-rel-lay")
                                    with Vertical():
                                        yield Label("dz (Å)", classes="ctrl-label")
                                        yield Input(value="-0.05", id="op-rel-dz")
                                    with Vertical():
                                        yield Label("dr (Å)", classes="ctrl-label")
                                        yield Input(value="0.0", id="op-rel-dr")
                                    with Vertical():
                                        yield Label("Voronoi r_min", classes="ctrl-label")
                                        yield Input(value="0.55", id="op-es-rmin")
                                with Horizontal(classes="row-btn"):
                                    yield Button("+ Relax Layer", id="btn-add-rel", variant="default")
                                    yield Button("+ Voronoi Z=0 ES", id="btn-add-es", variant="warning")
                                yield Label("Applied modification pipeline:", classes="ctrl-label")
                                yield Static("(none)", id="ops-stack")

                    with TabPane("2: Cluster 3D", id="tab-cluster"):
                        with Horizontal(id="cam-bar"):
                            yield Button("Iso", id="cam-iso")
                            yield Button("Top [001]", id="cam-top")
                            yield Button("Side [110]", id="cam-side")
                            yield Button("Rot +30°", id="cam-rot")
                            yield Label("Z=0 Glass")
                            yield Switch(value=True, id="sw-es")
                            yield Label("Polyhedron")
                            yield Switch(value=True, id="sw-poly")
                        yield Static("Loading cluster…", id="cluster-meta", classes="kpi-strip")
                        yield Static("Rendering ray-traced 3D view…", id="cluster-canvas")

                    with TabPane("3: Potentials & BO", id="tab-potentials"):
                        yield Static(
                            "[dim]Run Taris (r) to populate prototype muffin-tin potentials, or press (b) for BO empty spheres.[/]",
                            id="bo-kpi",
                            classes="kpi-strip",
                        )
                        yield DataTable(id="tbl-protos")
                        yield Static("", id="plot-pot", classes="plot-box")
                        yield Static("", id="plot-bo", classes="plot-box")

                    with TabPane("4: T-Matrix & Telemetry", id="tab-tmatrix"):
                        yield Static(
                            "[dim]No calculation executed yet — press r to run Taris.[/]",
                            id="tm-kpi",
                            classes="kpi-strip",
                        )
                        yield Static("", id="plot-tm", classes="plot-box")
                        yield DataTable(id="tbl-radial")

                    with TabPane("5: Export & Code", id="tab-export"):
                        with Horizontal(classes="row-2"):
                            with Vertical():
                                yield Label("Output directory", classes="ctrl-label")
                                yield Input(value="./taris_tui_out", id="inp-outdir")
                        with Horizontal(id="export-bar"):
                            yield Button("Save .py", id="exp-py", variant="primary")
                            yield Button("Save HDF5", id="exp-h5")
                            yield Button("MsSpec", id="exp-msspec")
                            yield Button("EDAC", id="exp-edac")
                            yield Button("MSCD", id="exp-mscd")
                            yield Button(".extxyz", id="exp-xyz")
                            yield Button("3D PNG", id="exp-png")
                        yield ScrollableContainer(Static("", id="script-preview"), id="script-box")

                yield RichLog(id="log-panel", markup=True, wrap=True, highlight=False)
        yield Footer()

    def on_mount(self) -> None:
        tbl_p = self.query_one("#tbl-protos", DataTable)
        tbl_p.add_columns("Proto", "Z", "Elem", "r_MT (Å)", "Count", "V_cons (eV)", "r_s_int (a₀)")
        tbl_r = self.query_one("#tbl-radial", DataTable)
        tbl_r.add_columns("E (eV)", "l_max", "Re V0 (eV)", "Im V0 (eV)", "max|t_l|", "|E1| (Bohr)", "|E2| (Bohr²)")

        gpu_txt = f"CUDA GPU ({taris.gpu_device_info().get('name', 'GPU')})" if taris.gpu_available() else "CPU-only"
        self._log(f"[bold #38bdf8]Taris v{taris.__version__}[/] ready — {gpu_txt}.")
        self._refresh_ops_stack()
        self._refresh_script_preview()
        self._build_cluster_worker()

    def _log(self, msg: str) -> None:
        try:
            self.query_one("#log-panel", RichLog).write(msg)
        except Exception:
            pass

    def read_builder_spec(self) -> BuilderSpec:
        """Read all Tab 1 Builder controls into a clean ``BuilderSpec``."""
        def _opt_float(wid: str) -> float | None:
            raw = self.query_one(wid, Input).value.strip()
            return float(raw) if raw else None

        def _f(wid: str, default: float) -> float:
            raw = self.query_one(wid, Input).value.strip()
            return float(raw) if raw else default

        def _i(wid: str, default: int) -> int:
            raw = self.query_one(wid, Input).value.strip()
            return int(float(raw)) if raw else default

        facet = parse_facet(self.query_one("#b-facet", Input).value)
        abs_sym = self.query_one("#b-abs-sym", Input).value.strip() or None
        ch = self.query_one("#inp-level", Input).value.strip() or "2p"
        chf = float(np.clip(_f("#inp-chf", 1.0), 0.0, 1.0))

        return BuilderSpec(
            source_mode=str(self.query_one("#b-mode", Select).value),
            formula_or_path=self.query_one("#b-src", Input).value.strip(),
            crystalstructure=str(self.query_one("#b-cs", Select).value),
            a_ang=_opt_float("#b-a"),
            c_ang=_opt_float("#b-c"),
            facet=facet,
            layers=max(1, _i("#b-layers", 5)),
            vacuum_ang=max(4.0, _f("#b-vac", 12.0)),
            shape=str(self.query_one("#b-shape", Select).value),
            radius_ang=max(2.0, _f("#b-radius", 4.8)),
            depth_ang=_opt_float("#b-depth"),
            cone_half_angle_deg=_f("#b-cone", 60.0),
            absorber=self.query_one("#b-abs", Input).value.strip() or "surface",
            absorber_symbol=abs_sym,
            core_hole=ch,
            core_hole_fraction=chf,
        )

    def _apply_spec_to_widgets(self, spec: BuilderSpec) -> None:
        self._syncing_widgets = True
        try:
            self.query_one("#b-mode", Select).value = spec.source_mode
            self.query_one("#b-src", Input).value = spec.formula_or_path
            self.query_one("#b-cs", Select).value = spec.crystalstructure
            self.query_one("#b-a", Input).value = "" if spec.a_ang is None else f"{spec.a_ang:g}"
            self.query_one("#b-c", Input).value = "" if spec.c_ang is None else f"{spec.c_ang:g}"
            self.query_one("#b-facet", Input).value = ",".join(str(x) for x in spec.facet)
            self.query_one("#b-layers", Input).value = str(spec.layers)
            self.query_one("#b-vac", Input).value = f"{spec.vacuum_ang:g}"
            self.query_one("#b-shape", Select).value = spec.shape
            self.query_one("#b-radius", Input).value = f"{spec.radius_ang:g}"
            self.query_one("#b-depth", Input).value = "" if spec.depth_ang is None else f"{spec.depth_ang:g}"
            self.query_one("#b-cone", Input).value = f"{spec.cone_half_angle_deg:g}"
            self.query_one("#b-abs", Input).value = spec.absorber
            self.query_one("#b-abs-sym", Input).value = spec.absorber_symbol or ""
            self.query_one("#inp-level", Input).value = spec.core_hole
        finally:
            self._syncing_widgets = False

    def read_state(self) -> TUIState:
        """Read current physics/backend sidebar controls into a ``TUIState`` snapshot."""
        def _f(wid: str, default: float) -> float:
            try:
                return float(self.query_one(wid, Input).value.strip())
            except Exception:
                return default

        def _i(wid: str, default: int) -> int:
            try:
                return int(float(self.query_one(wid, Input).value.strip()))
            except Exception:
                return default

        return TUIState(
            structure_preset=str(self.query_one("#sel-preset", Select).value),
            structure_path=self.builder_spec.formula_or_path if self.builder_spec.source_mode.startswith("file_") else "",
            radius_ang=max(2.0, _f("#b-radius", 4.8)),
            spectroscopy=str(self.query_one("#sel-spec", Select).value),
            level=self.query_one("#inp-level", Input).value.strip() or "2p",
            energy_spec=self.query_one("#inp-energies", Input).value.strip() or "100,200,300",
            xc=str(self.query_one("#sel-xc", Select).value),
            elf_preset=str(self.query_one("#sel-elf", Select).value),
            n_poles=max(1, min(64, _i("#inp-npoles", 16))),
            imfp=str(self.query_one("#sel-imfp", Select).value),
            relativity=str(self.query_one("#sel-rel", Select).value),
            mt_mode=str(self.query_one("#sel-mt", Select).value),
            overlap=_f("#inp-overlap", 0.0),
            core_hole_fraction=float(np.clip(_f("#inp-chf", 1.0), 0.0, 1.0)),
            v0_shift_ev=_f("#inp-v0shift", 0.0),
            s02=max(0.0, _f("#inp-s02", 1.0)),
            real_phases_only=bool(self.query_one("#sw-real", Switch).value),
            backend=str(self.query_one("#sel-backend", Select).value),
            precision=str(self.query_one("#sel-prec", Select).value),
            use_cache=bool(self.query_one("#sw-cache", Switch).value),
            bo_max_es=max(1, min(32, _i("#inp-bo-max", 10))),
            bo_n_init=4,
            bo_n_iter=6,
            export_dir=self.query_one("#inp-outdir", Input).value.strip() or "./taris_tui_out",
        )

    def _refresh_ops_stack(self) -> None:
        widget = self.query_one("#ops-stack", Static)
        if not self.mod_ops:
            widget.update("[dim](none — add adsorbates, defects, layer relaxations, or Voronoi ES above)[/]")
            return
        lines = [f"[bold #38bdf8]{i + 1}.[/] {op.summary()}" for i, op in enumerate(self.mod_ops)]
        widget.update("\n".join(lines))

    def _refresh_script_preview(self) -> None:
        state = self.read_state()
        has_es = self.last_bo_result is not None
        code = generate_reproducible_script(
            state,
            builder_spec=self.builder_spec,
            mod_ops=self.mod_ops,
            has_es=has_es,
        )
        syn = Syntax(code, "python", theme="monokai", line_numbers=True)
        self.query_one("#script-preview", Static).update(syn)

    # ── Keyboard Actions ──────────────────────────────────────────────────────

    def action_tab_1(self) -> None:
        self.query_one("#tabs", TabbedContent).active = "tab-builder"

    def action_tab_2(self) -> None:
        self.query_one("#tabs", TabbedContent).active = "tab-cluster"

    def action_tab_3(self) -> None:
        self.query_one("#tabs", TabbedContent).active = "tab-potentials"

    def action_tab_4(self) -> None:
        self.query_one("#tabs", TabbedContent).active = "tab-tmatrix"

    def action_focus_export(self) -> None:
        self._refresh_script_preview()
        self.query_one("#tabs", TabbedContent).active = "tab-export"

    def action_tab_5(self) -> None:
        self.action_focus_export()

    def action_run_taris(self) -> None:
        if self._busy:
            self._log("[yellow]Busy — waiting for active task to finish.[/]")
            return
        self._run_taris_worker()

    def action_run_bo(self) -> None:
        if self._busy:
            self._log("[yellow]Busy — waiting for active task to finish.[/]")
            return
        self._run_bo_worker()

    # ── UI Event Handlers ─────────────────────────────────────────────────────

    def _load_preset(self, preset_name: str) -> None:
        if preset_name not in PRESET_SPECS:
            return
        p_spec, p_ops = PRESET_SPECS[preset_name]
        self.builder_spec = replace(p_spec)
        self.mod_ops = [ModOp(op.kind, dict(op.params)) for op in p_ops]
        self._apply_spec_to_widgets(self.builder_spec)
        self._refresh_ops_stack()
        self._refresh_script_preview()
        self._log(f"[cyan]Preset loaded:[/] {preset_name}")
        self._build_cluster_worker()

    def _push_mod_op(self, op: ModOp) -> None:
        self.mod_ops.append(op)
        self._refresh_ops_stack()
        self._refresh_script_preview()
        self._build_cluster_worker()

    @on(Button.Pressed)
    def _on_button(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "btn-preset":
            self._load_preset(str(self.query_one("#sel-preset", Select).value))
        elif bid == "btn-build":
            try:
                self.builder_spec = self.read_builder_spec()
            except Exception as exc:
                self._log(f"[bold red]Invalid builder input:[/] {exc}")
                return
            self._refresh_script_preview()
            self._build_cluster_worker()
        elif bid == "btn-clear-ops":
            self.mod_ops.clear()
            self._refresh_ops_stack()
            self._refresh_script_preview()
            self._build_cluster_worker()
        elif bid == "btn-undo-op":
            if self.mod_ops:
                popped = self.mod_ops.pop()
                self._log(f"[yellow]Undid:[/] {popped.summary()}")
                self._refresh_ops_stack()
                self._refresh_script_preview()
                self._build_cluster_worker()
            else:
                self._log("[dim]No modifications left to undo.[/]")
        elif bid == "btn-view-3d":
            self.action_tab_2()
        elif bid == "btn-add-ads":
            try:
                sp = self.query_one("#op-ads-sp", Input).value.strip() or "O"
                site = str(self.query_one("#op-ads-site", Select).value)
                h = float(self.query_one("#op-ads-h", Input).value.strip() or "1.85")
                ang_raw = self.query_one("#op-ads-ang", Input).value.strip() or "0,0"
                toks = [t.strip() for t in ang_raw.split(",")]
                tilt = float(toks[0]) if toks else 0.0
                azim = float(toks[1]) if len(toks) > 1 else 0.0
                on_slab = bool(self.query_one("#op-ads-slab", Switch).value)
                on_abs = bool(self.query_one("#op-ads-abs", Switch).value)
                self._push_mod_op(
                    ModOp(
                        "adsorbate",
                        {
                            "adsorbate": sp,
                            "site": site,
                            "height_angstrom": h,
                            "tilt_deg": tilt,
                            "azimuth_deg": azim,
                            "on_slab": on_slab,
                            "absorber_on_adsorbate": on_abs,
                        },
                    )
                )
            except Exception as exc:
                self._log(f"[bold red]Adsorbate error:[/] {exc}")
        elif bid == "btn-mv-ads":
            try:
                dx, dy, dz = parse_vec3(self.query_one("#op-mv-vec", Input).value)
                self._push_mod_op(ModOp("move_adsorbate", {"dxy": (dx, dy), "dz": dz}))
            except Exception as exc:
                self._log(f"[bold red]Move adsorbate error:[/] {exc}")
        elif bid == "btn-add-def":
            try:
                dk = str(self.query_one("#op-def-kind", Select).value)
                sp = self.query_one("#op-def-sp", Input).value.strip() or "Ag"
                tgt = self.query_one("#op-def-tgt", Input).value.strip() or "nearest_neighbor"
                sh = max(1, int(float(self.query_one("#op-def-shell", Input).value.strip() or "1")))
                if dk == "vacancy":
                    self._push_mod_op(ModOp("vacancy", {"target": tgt, "shell": sh}))
                elif dk == "substitutional":
                    self._push_mod_op(ModOp("substitutional", {"dopant": sp, "target": tgt, "shell": sh}))
                else:
                    pos = None
                    if tgt.lower() not in ("", "auto", "nearest_neighbor"):
                        pos = list(parse_vec3(tgt))
                    self._push_mod_op(ModOp("interstitial", {"symbol": sp, "position": pos}))
            except Exception as exc:
                self._log(f"[bold red]Defect error:[/] {exc}")
        elif bid == "btn-add-rel":
            try:
                lay = max(1, int(float(self.query_one("#op-rel-lay", Input).value.strip() or "1")))
                dz = float(self.query_one("#op-rel-dz", Input).value.strip() or "0.0")
                dr = float(self.query_one("#op-rel-dr", Input).value.strip() or "0.0")
                self._push_mod_op(ModOp("relax_layer", {"layer": lay, "dz_angstrom": dz, "dr_radial_angstrom": dr}))
            except Exception as exc:
                self._log(f"[bold red]Relax layer error:[/] {exc}")
        elif bid == "btn-add-es":
            try:
                rmin = float(self.query_one("#op-es-rmin", Input).value.strip() or "0.55")
                max_es = max(1, min(48, int(float(self.query_one("#inp-bo-max", Input).value.strip() or "10"))))
                self._push_mod_op(ModOp("voronoi_es", {"r_min": rmin, "max_empty_spheres": max_es}))
            except Exception as exc:
                self._log(f"[bold red]Voronoi ES error:[/] {exc}")
        elif bid == "btn-run":
            self.action_run_taris()
        elif bid == "btn-bo":
            self.action_run_bo()
        elif bid == "btn-go-export":
            self.action_focus_export()
        elif bid == "cam-iso":
            self.cam_elev, self.cam_azim = 22.0, 34.0
            self._render_cluster_worker()
        elif bid == "cam-top":
            self.cam_elev, self.cam_azim = 90.0, 0.0
            self._render_cluster_worker()
        elif bid == "cam-side":
            self.cam_elev, self.cam_azim = 0.0, 45.0
            self._render_cluster_worker()
        elif bid == "cam-rot":
            self.cam_azim = (self.cam_azim + 30.0) % 360.0
            self._render_cluster_worker()
        elif bid and bid.startswith("exp-"):
            self._handle_export(bid)

    @on(Switch.Changed)
    def _on_switch(self, event: Switch.Changed) -> None:
        sid = event.switch.id
        if sid == "sw-es":
            self.show_es = bool(event.value)
            self._render_cluster_worker()
        elif sid == "sw-poly":
            self.show_poly = bool(event.value)
            self._render_cluster_worker()
        elif sid in ("sw-real", "sw-cache"):
            self._refresh_script_preview()

    @on(Select.Changed)
    def _on_select(self, event: Select.Changed) -> None:
        if self._syncing_widgets:
            return
        if event.select.id in ("sel-spec", "sel-rel", "sel-xc", "sel-imfp", "sel-mt", "sel-backend", "sel-prec"):
            self._refresh_script_preview()

    # ── Background Thread Workers ─────────────────────────────────────────────

    @work(thread=True)
    def _build_cluster_worker(self) -> None:
        spec = self.builder_spec
        ops = list(self.mod_ops)
        try:
            atoms, cl = build_structure(spec, ops)
        except Exception as exc:
            self.call_from_thread(self._log, f"[bold red]Build error:[/] {exc}")
            return
        self.atoms = atoms
        self.cluster = cl
        self.last_bo_result = None
        self.call_from_thread(
            self._log,
            f"[green]Built[/] {spec.source_mode} ({spec.formula_or_path}, {spec.shape}, R={spec.radius_ang:.1f}Å) "
            f"→ {len(cl.symbols)} sites ({len(ops)} ops).",
        )
        self.call_from_thread(self._update_cluster_meta)
        self.call_from_thread(self._refresh_script_preview)
        self._render_cluster_sync()

    def _update_cluster_meta(self) -> None:
        if self.cluster is None:
            return
        line = _cluster_summary_line(self.cluster)
        self.query_one("#cluster-meta", Static).update(line)
        self.query_one("#builder-meta", Static).update(line)

    def _render_cluster_sync(self) -> None:
        if self.cluster is None:
            return
        try:
            import taris.viz as viz

            rgb = viz.render_cluster_image(
                self.cluster,
                view=None,
                elev=self.cam_elev,
                azim=self.cam_azim,
                size=320,
                ssaa=1,
                style="ball_and_stick",
                color_by="element",
                show_empty_spheres=self.show_es,
                show_polyhedron=self.show_poly,
                highlight_absorber=True,
                draw_triad=False,
                draw_scalebar=False,
            )
            self.last_rgb = rgb
            mask = np.any(rgb < 248, axis=2)
            if np.any(mask):
                ys, xs = np.nonzero(mask)
                pad = 8
                y0, y1 = max(0, int(ys.min()) - pad), min(rgb.shape[0], int(ys.max()) + pad + 1)
                x0, x1 = max(0, int(xs.min()) - pad), min(rgb.shape[1], int(xs.max()) + pad + 1)
                disp = rgb[y0:y1, x0:x1]
            else:
                disp = rgb
            def _read_canvas_size() -> tuple[int, int]:
                c = self.query_one("#cluster-canvas", Static)
                return (
                    max(48, min(88, (c.size.width or 82) - 4)),
                    max(18, min(30, (c.size.height or 24) - 2)),
                )

            w, h = self.call_from_thread(_read_canvas_size)
            asp = disp.shape[1] / max(1, disp.shape[0])
            cols = min(w, max(24, int(round(h * 2.0 * asp))))
            rows = max(10, min(h, int(round(cols / max(0.2, 2.0 * asp)))))
            txt = rgb_to_halfblock(disp, cols=cols, rows=rows)
            self.call_from_thread(lambda: self.query_one("#cluster-canvas", Static).update(txt))
        except Exception as exc:
            self.call_from_thread(self._log, f"[yellow]Render note:[/] {exc}")

    @work(thread=True)
    def _render_cluster_worker(self) -> None:
        self._render_cluster_sync()

    @work(thread=True)
    def _run_taris_worker(self) -> None:
        if self.cluster is None:
            self.call_from_thread(self._log, "[yellow]Build or load a cluster first.[/]")
            return
        self._busy = True
        state = self.call_from_thread(self.read_state)
        poles_obj = None
        try:
            energies = parse_energy_spec(state.energy_spec)
            imfp_arg = None if state.imfp == "auto" else state.imfp
            if state.xc in ("mpse", "mpse_real", "penn") and state.elf_preset != "auto":
                poles_obj = taris.get_optical_poles(state.elf_preset, n_poles=state.n_poles)
            calc = taris.Calculator(
                spectroscopy=state.spectroscopy,
                xc=state.xc,
                relativity=state.relativity,
                imfp=imfp_arg,
                poles=poles_obj,
                mt_mode=state.mt_mode,
                radius_overlapping=state.overlap,
                core_hole_fraction=state.core_hole_fraction,
                v0_shift_ev=state.v0_shift_ev,
                s02=state.s02,
                real_phases_only=state.real_phases_only,
                backend=state.backend,
                precision=state.precision,
                cache=state.use_cache,
            )
            self.call_from_thread(
                self._log,
                f"[cyan]Running[/] {state.spectroscopy} ({state.level}) on {len(self.cluster.symbols)} sites, "
                f"{len(energies)} E, {state.xc}/{state.relativity}, {state.backend}/{state.precision}…",
            )
            t0 = time.perf_counter()
            res = calc.calculate(self.cluster, energies, level=state.level)
            dt = time.perf_counter() - t0
            self.last_result = res
            self.last_wall_s = dt
            self.call_from_thread(self._populate_result_views)
            self.call_from_thread(
                self._log,
                f"[bold green]Done[/] in {dt:.3f} s — l_max={res.tmatrix.max_l_global}, "
                f"V0={float(np.real(res.tmatrix.v0_ry[0])) * RY_TO_EV:.2f} eV.",
            )
        except Exception as exc:
            self.call_from_thread(self._log, f"[bold red]Calculation error:[/] {exc}")
        finally:
            if poles_obj is not None:
                poles_obj.close()
            self._busy = False

    @work(thread=True)
    def _run_bo_worker(self, *, n_init: int | None = None, n_iter: int | None = None, max_es: int | None = None) -> None:
        if self.cluster is None:
            self.call_from_thread(self._log, "[yellow]Build or load a cluster first.[/]")
            return
        self._busy = True
        state = self.call_from_thread(self.read_state)
        use_init = n_init if n_init is not None else state.bo_n_init
        use_iter = n_iter if n_iter is not None else state.bo_n_iter
        use_max = max_es if max_es is not None else state.bo_max_es
        try:
            self.call_from_thread(
                self._log,
                f"[bold #f59e0b]BO empty-sphere search[/] (max_es={use_max}, init={use_init}, iter={use_iter})…",
            )
            t0 = time.perf_counter()
            bo = taris.optimize_empty_spheres(
                self.cluster,
                level=state.level,
                xc=state.xc,
                relativity=state.relativity,
                max_empty_spheres=use_max,
                n_init=use_init,
                n_iter=use_iter,
            )
            dt = time.perf_counter() - t0
            self.last_bo_result = bo
            self.cluster = bo.best_cluster
            n_es = _count_empty_spheres(self.cluster)
            self.call_from_thread(self._update_cluster_meta)
            self.call_from_thread(self._populate_bo_view)
            self.call_from_thread(self._refresh_script_preview)
            emt_b = bo.baseline_metrics.get("interstitial_std_ev")
            emt_o = bo.best_metrics.get("interstitial_std_ev")
            if emt_b is not None and emt_o is not None:
                metric_txt = f"E_MT {float(emt_b):.2f} → {float(emt_o):.2f} eV (loss {bo.baseline_loss:.2f} → {bo.best_loss:.2f})"
            else:
                metric_txt = f"loss {bo.baseline_loss:.2f} → {bo.best_loss:.2f}"
            self.call_from_thread(
                self._log,
                f"[bold green]BO finished[/] in {dt:.2f} s — placed {n_es} Z=0 ES, {metric_txt}.",
            )
            self._render_cluster_sync()
        except Exception as exc:
            self.call_from_thread(self._log, f"[bold red]BO error:[/] {exc}")
        finally:
            self._busy = False

    # ── Populate Result Views ─────────────────────────────────────────────────

    def _populate_result_views(self) -> None:
        res = self.last_result
        if res is None:
            return
        mt = res.muffintin
        tm = res.tmatrix
        rad = res.radial

        tbl_p = self.query_one("#tbl-protos", DataTable)
        tbl_p.clear()
        counts: dict[int, int] = {}
        for p in mt.atom_to_proto:
            counts[int(p)] = counts.get(int(p), 0) + 1
        v_cons_ev = float(np.real(mt.v_cons_ry)) * RY_TO_EV
        pot_series: list[tuple[str, np.ndarray, np.ndarray, str]] = []
        for idx, proto in enumerate(mt.prototypes):
            r_ang = proto.r_mt_bohr * BOHR_TO_ANGSTROM
            tbl_p.add_row(
                str(proto.proto_index),
                str(proto.z),
                proto.symbol,
                f"{r_ang:.3f}",
                str(counts.get(proto.proto_index, 0)),
                f"{v_cons_ev:.2f}",
                f"{mt.rs_int:.3f}",
            )
            if len(pot_series) < 4:
                rr = np.asarray(proto.r_bohr, dtype=np.float64) * BOHR_TO_ANGSTROM
                vv = np.asarray(proto.v_coul_ry, dtype=np.float64) * RY_TO_EV
                vv_clip = np.clip(vv, -140.0, 5.0)
                sub = (rr > 0.05) & (rr <= r_ang * 1.01)
                if np.any(sub):
                    lbl = f"p{proto.proto_index}:{proto.symbol}(Z={proto.z})"
                    pot_series.append((lbl, rr[sub], vv_clip[sub], _CURVE_COLORS[idx % len(_CURVE_COLORS)]))
        self.query_one("#plot-pot", Static).update(
            braille_plot(
                pot_series,
                cols=64,
                rows=11,
                title="Re V_MT(r) — Muffin-Tin Radial Coulomb Potentials (clipped ≥ -140 eV)",
                xlabel="Radius r (Å)",
                ylabel="V (eV)",
            )
        )

        tel = res.telemetry or {}
        v0_ev = tm.v0_ry[0] * RY_TO_EV
        all_entries = [
            cell
            for item in tm.table
            for cell in (item if isinstance(item, (list, tuple)) else (item,))
        ]
        passiv = max(
            (float(taris.unitarity_residual(e.t)) for e in all_entries[: min(16, len(all_entries))]),
            default=0.0,
        )
        vram = float(tel.get("vram_mb", tel.get("peak_vram_mb", 0.0)) or 0.0)
        prom = int(tel.get("promoted_l_count", 0) or 0)
        self.query_one("#tm-kpi", Static).update(
            f"[bold #38bdf8]Wall:[/] {self.last_wall_s:.3f}s  "
            f"[bold]Back:[/] {self.read_state().backend}/{self.read_state().precision}  "
            f"[bold]l_max:[/] {tm.max_l_global}  "
            f"[bold]V0:[/] {v0_ev.real:.2f}{v0_ev.imag:+.2f}i eV  "
            f"[bold]Unit:[/] {passiv:.1e}  "
            f"[bold]VRAM:[/] {vram:.1f}M (l>14:{prom})"
        )

        p0_rows = sorted(
            [row for row in all_entries if row.proto_idx == 0],
            key=lambda row: row.energy_idx,
        )
        tm_series: list[tuple[str, np.ndarray, np.ndarray, str]] = []
        if len(p0_rows) >= 2:
            es = np.asarray([tm.energies_ev[r.energy_idx] for r in p0_rows], dtype=np.float64)
            for l_i, l_val in enumerate((0, 1, 2, 4)):
                ys = np.asarray(
                    [abs(r.t[l_val]) if l_val < len(r.t) else np.nan for r in p0_rows],
                    dtype=np.float64,
                )
                if np.any(np.isfinite(ys)):
                    tm_series.append((f"l={l_val}", es, ys, _CURVE_COLORS[l_i % len(_CURVE_COLORS)]))
            xlabel = "Kinetic Energy E (eV)"
            title = "|t_l(E)| — Absorber Prototype 0 Scattering Magnitude"
        elif len(p0_rows) == 1:
            t_arr = np.abs(np.asarray(p0_rows[0].t, dtype=np.complex128))
            ls = np.arange(len(t_arr), dtype=np.float64)
            tm_series.append((f"E={tm.energies_ev[p0_rows[0].energy_idx]:.0f} eV", ls, t_arr, "#38bdf8"))
            xlabel = "Angular momentum l"
            title = "|t_l| Partial-Wave Spectrum (Absorber Prototype 0)"
        else:
            xlabel = ""
            title = "|t_l|"
        self.query_one("#plot-tm", Static).update(
            braille_plot(tm_series, cols=64, rows=12, title=title, xlabel=xlabel, ylabel="|t_l|")
        )

        tbl_r = self.query_one("#tbl-radial", DataTable)
        tbl_r.clear()
        e1 = np.asarray(rad.e1) if rad is not None and getattr(rad, "e1", None) is not None else None
        e2 = np.asarray(rad.e2) if rad is not None and getattr(rad, "e2", None) is not None else None
        for row in p0_rows:
            ie = row.energy_idx
            e_ev = float(tm.energies_ev[ie])
            v0e = tm.v0_ry[ie] * RY_TO_EV
            max_t = float(np.max(np.abs(row.t))) if len(row.t) else 0.0
            e1_mag = float(np.linalg.norm(e1[ie])) if e1 is not None and ie < len(e1) else 0.0
            e2_mag = float(np.linalg.norm(e2[ie])) if e2 is not None and ie < len(e2) else 0.0
            tbl_r.add_row(
                f"{e_ev:.1f}",
                str(row.lmax_used),
                f"{v0e.real:.2f}",
                f"{v0e.imag:.2f}",
                f"{max_t:.4f}",
                f"{e1_mag:.4f}",
                f"{e2_mag:.4f}",
            )

    def _populate_bo_view(self) -> None:
        bo = self.last_bo_result
        if bo is None:
            return
        bp = bo.best_params or {}
        void_b = 100.0 * float(bo.baseline_metrics.get("interstitial_frac", 0.0))
        void_o = 100.0 * float(bo.best_metrics.get("interstitial_frac", 0.0))
        n_es = _count_empty_spheres(bo.best_cluster)
        emt_b = bo.baseline_metrics.get("interstitial_std_ev")
        emt_o = bo.best_metrics.get("interstitial_std_ev")
        has_emt = (emt_b is not None) and (emt_o is not None)
        kpi_metric = (
            f"[bold]E_MT:[/] {float(emt_b):.2f} → {float(emt_o):.2f} eV"
            if has_emt
            else f"[bold]Loss:[/] {bo.baseline_loss:.2f} → {bo.best_loss:.2f}"
        )
        self.query_one("#bo-kpi", Static).update(
            f"[bold #f59e0b]BO ES:[/] {n_es}  |  "
            f"{kpi_metric}  |  "
            f"[bold]Void:[/] {void_b:.0f}% → {void_o:.0f}%  |  "
            f"r_min={bp.get('r_min', 0.0):.2f} Å, α_ES={bp.get('es_overlap', 0.0):.2f}"
        )
        metric_key = "interstitial_std_ev" if has_emt else "loss"
        vals = [float(h.get(metric_key, h.get("loss", np.nan))) for h in bo.history]
        evals = np.arange(1, len(vals) + 1, dtype=np.float64)
        best_so_far = np.minimum.accumulate(np.asarray(vals, dtype=np.float64))
        base_val = float(emt_b) if has_emt else float(bo.baseline_loss)
        base_line = np.full_like(evals, base_val)
        self.query_one("#plot-bo", Static).update(
            braille_plot(
                [
                    ("No-ES base", evals, base_line, "#94a3b8"),
                    ("Trial E_MT" if has_emt else "Trial loss", evals, np.asarray(vals, dtype=np.float64), "#f59e0b"),
                    ("Best E_MT" if has_emt else "Best loss", evals, best_so_far, "#38bdf8"),
                ],
                cols=64,
                rows=9,
                title="Bayesian Empty-Sphere Optimization Trace (Mode A: 3D L² E_MT)" if has_emt else "Bayesian Empty-Sphere Optimization Trace (Loss)",
                xlabel="BO Evaluation",
                ylabel="E_MT (eV)" if has_emt else "Loss",
            )
        )

    # ── Export Helpers ────────────────────────────────────────────────────────

    def export_artifact(self, kind: str, out_dir: str | pathlib.Path | None = None) -> pathlib.Path:
        """Export one artifact cleanly (also called directly by headless tests)."""
        state = self.read_state()
        target = pathlib.Path(out_dir if out_dir is not None else state.export_dir).expanduser()
        target.mkdir(parents=True, exist_ok=True)

        if kind == "py":
            p = target / "taris_reproducible.py"
            p.write_text(
                generate_reproducible_script(
                    state,
                    builder_spec=self.builder_spec,
                    mod_ops=self.mod_ops,
                    has_es=self.last_bo_result is not None,
                ),
                encoding="utf-8",
            )
            return p
        if kind == "xyz":
            if self.cluster is None:
                raise RuntimeError("No cluster loaded.")
            p = target / "cluster.extxyz"
            self.cluster.save(p)
            return p
        if kind == "png":
            if self.cluster is None:
                raise RuntimeError("No cluster loaded.")
            import taris.viz as viz
            from PIL import Image

            p = target / "cluster_raytraced.png"
            rgb = viz.render_cluster_image(
                self.cluster,
                elev=self.cam_elev,
                azim=self.cam_azim,
                size=640,
                ssaa=2,
                show_empty_spheres=self.show_es,
                show_polyhedron=self.show_poly,
            )
            Image.fromarray(rgb, mode="RGB").save(p)
            return p
        if self.last_result is None:
            raise RuntimeError("Run Taris (r) before exporting calculation results.")
        if kind == "h5":
            p = target / "taris_result.h5"
            self.last_result.to_hdf5(p)
            return p
        if kind == "msspec":
            sub = target / "msspec"
            self.last_result.export_msspec(sub)
            return sub
        if kind == "edac":
            sub = target / "edac"
            self.last_result.export_edac(sub)
            return sub
        if kind == "mscd":
            sub = target / "mscd"
            self.last_result.export_mscd(sub)
            return sub
        raise ValueError(f"Unknown export kind: {kind!r}")

    def _handle_export(self, button_id: str) -> None:
        kind = button_id.replace("exp-", "", 1)
        try:
            out = self.export_artifact(kind)
            self._log(f"[bold green]Exported[/] {kind.upper()} → {out}")
        except Exception as exc:
            self._log(f"[bold red]Export failed ({kind}):[/] {exc}")
