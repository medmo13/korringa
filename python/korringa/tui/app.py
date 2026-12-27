"""Interactive Textual terminal user interface for ``korringa``.

Provides a 5-tab HPC-friendly workbench (Setup, Cluster 3D, Run & Live VRAM/Telemetry,
Diffraction Plot, Script Export) backed by pure-Python ``korringa.tui.builder``,
``korringa.viz``, and ``korringa.tui.renderers``.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

import korringa
from korringa.crystal import Cluster
from korringa.tui.builder import (
    ADSORBATE_SITES,
    BEAMLINE_KINDS,
    CLUSTER_SHAPES,
    DEVICES,
    FORMULATIONS,
    IMFP_MODELS,
    MOD_OP_KINDS,
    MPSE_ELF_PRESETS,
    MT_RULES,
    POTENTIAL_BACKENDS,
    PRECISIONS,
    PRESET_NAMES,
    PROPAGATORS,
    RELATIVITY_MODES,
    SCAN_TYPES,
    SCREENING_MODELS,
    SOLVER_METHODS,
    TARIS_CRYSTALS,
    TUIState,
    build_cluster,
    compute_mpse_pole_diagnostics,
    compute_taris_phase_preview,
    estimate_vram_and_memory,
    generate_bibtex,
    generate_reproducible_script,
    generate_reproducible_yaml,
    load_result_file,
    run_bo_empty_spheres,
    run_simulation,
    verify_state_cluster,
)
from korringa.tui.renderers import braille_plot, plot_result_braille, rgb_to_halfblock
from korringa.viz import render_cluster_rgb, render_stereographic_rgb, save_png


def _assign_triple(obj: Any, attrs: tuple[str, str, str], vals: tuple[float, float, float]) -> None:
    for a, v in zip(attrs, vals):
        setattr(obj, a, float(v))


_MISSING_TEXTUAL_MSG = 'Optional TUI dependency missing. Install with: pip install "korringa[tui]"'

if TYPE_CHECKING:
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

    _TEXTUAL_AVAILABLE = True
else:
    try:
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

        _TEXTUAL_AVAILABLE = True
    except ImportError:
        _TEXTUAL_AVAILABLE = False


if _TEXTUAL_AVAILABLE:

    class KorringaTUIApp(App[None]):  # type: ignore[no-redef,misc]
        """Interactive 5-tab Textual workbench for ``korringa`` PED / XPD / PhD simulations."""

        TITLE = f"Korringa Studio v{korringa.version()} + Taris v0.2.0 — Unified PED / XPD / PhD Workbench"
        SUB_TITLE = "Structure & Taris ModOps · Verified 3D Cluster · Potential & Telemetry · Diffraction Plots · Job DSL / YAML / BibTeX"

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
        #workspace {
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
        .scroll-pane {
            height: 1fr;
            overflow-x: hidden;
        }
        .card {
            background: #111827;
            border: round #334155;
            padding: 0 1;
            margin-bottom: 1;
            height: auto;
        }
        .sec-title {
            color: #38bdf8;
            text-style: bold;
            margin-bottom: 0;
            border-bottom: solid #1e293b;
        }
        .ctrl-label {
            color: #94a3b8;
            height: 1;
        }
        .row-2, .row-3, .row-4 {
            height: 4;
            margin-bottom: 0;
        }
        .row-2 > Vertical, .row-3 > Vertical, .row-4 > Vertical {
            width: 1fr;
            margin-right: 1;
        }
        .row-2 > Vertical:last-child,
        .row-3 > Vertical:last-child,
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
            min-width: 12;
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
        }
        Input:focus {
            border: tall #38bdf8;
        }
        Select {
            height: 3;
        }
        .kpi-strip {
            height: auto;
            min-height: 3;
            background: #1e293b;
            border: round #334155;
            padding: 0 1;
            margin-bottom: 1;
        }
        .warn-strip {
            height: auto;
            min-height: 1;
            background: #1e293b;
            border: round #475569;
            padding: 0 1;
            margin-bottom: 1;
        }
        #error-banner {
            height: auto;
            min-height: 0;
            background: #7f1d1d;
            color: #fecaca;
            padding: 0 1;
            display: none;
        }
        #error-banner.visible {
            display: block;
        }
        #cluster-canvas {
            width: 100%;
            height: 1fr;
            background: #0f131c;
            border: round #38bdf8;
            content-align: center middle;
            overflow: hidden;
        }
        #stereo-canvas {
            width: 100%;
            height: auto;
            min-height: 10;
            background: #0f131c;
            border: round #f59e0b;
            content-align: center middle;
            margin-bottom: 1;
            display: none;
        }
        #stereo-canvas.visible {
            display: block;
        }
        .plot-box {
            background: #0b1120;
            border: round #334155;
            padding: 0 1;
            height: auto;
            margin-bottom: 1;
        }
        DataTable {
            height: 10;
            background: #0b1120;
            border: round #334155;
            margin-bottom: 1;
        }
        #tbl-protos {
            height: auto;
            min-height: 5;
            max-height: 9;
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
            Binding("1", "tab_1", "Structure"),
            Binding("2", "tab_2", "Cluster 3D"),
            Binding("3", "tab_3", "Potential/VRAM"),
            Binding("4", "tab_4", "Plot"),
            Binding("5", "tab_5", "Export"),
            Binding("r", "run_sim", "Run"),
            Binding("e", "export_script", "Export .py"),
            Binding("q", "quit", "Quit"),
        ]

        def __init__(
            self,
            *,
            initial_state: Optional[TUIState] = None,
            preset: Optional[str] = None,
            structure_path: Optional[str | Path] = None,
            export_dir: Optional[str | Path] = None,
        ) -> None:
            super().__init__()
            if initial_state is not None:
                self.state = replace(initial_state)
            else:
                self.state = TUIState()
            if preset and preset in PRESET_NAMES:
                self.state.preset = preset
            if structure_path:
                self.state.preset = "Custom JSON/Cluster"
                self.state.custom_path = str(structure_path)
            if export_dir:
                self.state.export_dir = str(export_dir)

            self.cluster: Optional[Cluster] = None
            self.last_result: Optional[Any] = None
            self.last_wall_s: float = 0.0
            self.last_cluster_rgb: Optional[np.ndarray] = None
            self.last_stereo_rgb: Optional[np.ndarray] = None
            self.cam_elev: float = 22.0
            self.cam_azim: float = 35.0
            self.show_emitter: bool = True
            self.show_bonds: bool = True
            self.plot_quantity: str = "intensity"
            self.plot_colormap: str = "inferno"
            self.export_view: str = "python"  # "python" | "yaml" | "bibtex"
            self.last_cert_summary: str = "pending"
            self._busy: bool = False

        def compose(self) -> ComposeResult:
            s = self.state
            yield Header(show_clock=True)
            with Vertical(id="workspace"):
                yield Static("", id="error-banner")
                with TabbedContent(initial="tab-setup", id="tabs"):
                    # Tab 1: Structure & Taris
                    with TabPane("1: Structure & Taris", id="tab-setup"):
                        yield Static(
                            "Initializing cluster, Certificate & VRAM budget…",
                            id="setup-kpi",
                            classes="kpi-strip",
                        )
                        with Horizontal(classes="row-btn"):
                            yield Button("Build Cluster", id="btn-build", variant="default")
                            yield Button("▶ Run Simulation (r)", id="btn-run", variant="primary")
                            yield Button("View 3D →", id="btn-go-3d", variant="success")
                            yield Button("Load Result", id="btn-load-result", variant="default")
                            yield Input(
                                value="", placeholder="Load result (.json/.npz/.csv)", id="inp-load-result"
                            )
                        with ScrollableContainer(classes="scroll-pane"):
                            with Vertical(classes="card"):
                                yield Label(
                                    "A. STRUCTURE SOURCE, VERIFIED PRESET & TARIS SLAB (hkl)",
                                    classes="sec-title",
                                )
                                with Horizontal(classes="row-2"):
                                    with Vertical():
                                        yield Label("Source / Preset", classes="ctrl-label")
                                        yield Select(
                                            [(p, p) for p in PRESET_NAMES],
                                            value=s.preset,
                                            allow_blank=False,
                                            id="sel-preset",
                                        )
                                    with Vertical():
                                        yield Label(
                                            "Custom file (.json/.xyz/.cif/POSCAR)", classes="ctrl-label"
                                        )
                                        yield Input(
                                            value=s.custom_path,
                                            placeholder="/path/to/cluster.json",
                                            id="inp-custom-path",
                                        )
                                with Horizontal(classes="row-4"):
                                    with Vertical():
                                        yield Label("Taris formula", classes="ctrl-label")
                                        yield Input(value=s.taris_formula, id="inp-taris-formula")
                                    with Vertical():
                                        yield Label("Crystal", classes="ctrl-label")
                                        yield Select(
                                            [(c, c) for c in TARIS_CRYSTALS],
                                            value=s.taris_crystal,
                                            allow_blank=False,
                                            id="sel-taris-crystal",
                                        )
                                    with Vertical():
                                        yield Label("Facet (h,k,l)", classes="ctrl-label")
                                        yield Input(value=s.taris_facet, id="inp-taris-facet")
                                    with Vertical():
                                        yield Label("Slab layers", classes="ctrl-label")
                                        yield Input(value=str(s.taris_layers), id="inp-taris-layers")
                                with Horizontal(classes="row-4"):
                                    with Vertical():
                                        yield Label("ModOp kind", classes="ctrl-label")
                                        yield Select(
                                            [(k, k) for k in MOD_OP_KINDS],
                                            value="adsorbate",
                                            allow_blank=False,
                                            id="sel-op-kind",
                                        )
                                    with Vertical():
                                        yield Label("Species / dopant", classes="ctrl-label")
                                        yield Input(value="O", id="inp-op-species")
                                    with Vertical():
                                        yield Label("Site", classes="ctrl-label")
                                        yield Select(
                                            [(si, si) for si in ADSORBATE_SITES],
                                            value="ontop",
                                            allow_blank=False,
                                            id="sel-op-site",
                                        )
                                    with Vertical():
                                        yield Label("Height / dz (Å)", classes="ctrl-label")
                                        yield Input(value="1.9", id="inp-op-val")
                                with Horizontal(classes="row-btn"):
                                    yield Button("+ Add Op", id="btn-op-add", variant="success")
                                    yield Button("Undo Op", id="btn-op-pop", variant="default")
                                    yield Button("Clear Ops", id="btn-op-clear", variant="warning")
                                    yield Label("Ops: none", id="lbl-modops")
                                with Horizontal(classes="row-4"):
                                    with Vertical():
                                        yield Label("Radius (Å)", classes="ctrl-label")
                                        yield Input(value=f"{s.radius_A:g}", id="inp-radius")
                                    with Vertical():
                                        yield Label("Depth (Å)", classes="ctrl-label")
                                        yield Input(value=f"{s.depth_A:g}", id="inp-depth")
                                    with Vertical():
                                        yield Label("Shape", classes="ctrl-label")
                                        yield Select(
                                            [(sh, sh) for sh in CLUSTER_SHAPES],
                                            value=s.shape,
                                            allow_blank=False,
                                            id="sel-shape",
                                        )
                                    with Vertical():
                                        yield Label("Core level", classes="ctrl-label")
                                        yield Input(value=s.core_level, id="inp-core")
                                with Horizontal(classes="row-4"):
                                    with Vertical():
                                        yield Label("l_max", classes="ctrl-label")
                                        yield Input(value=str(s.l_max), id="inp-lmax")
                                    with Vertical():
                                        yield Label("Temp (K)", classes="ctrl-label")
                                        yield Input(value=f"{s.temperature_K:g}", id="inp-temp")
                                    with Vertical():
                                        yield Label("Emitter layer", classes="ctrl-label")
                                        yield Input(value=str(s.emitter_depth_layers), id="inp-em-layer")
                                    with Vertical():
                                        yield Label("Emitter symbol (MgO)", classes="ctrl-label")
                                        yield Input(value=s.emitter_symbol, id="inp-em-sym")

                            with Vertical(classes="card"):
                                yield Label("B. SOLVER, DEVICE, PRECISION & FORMULATION", classes="sec-title")
                                with Horizontal(classes="row-4"):
                                    with Vertical():
                                        yield Label("Solver method", classes="ctrl-label")
                                        yield Select(
                                            [(m, m) for m in SOLVER_METHODS],
                                            value=s.solver_method,
                                            allow_blank=False,
                                            id="sel-method",
                                        )
                                    with Vertical():
                                        yield Label("Device", classes="ctrl-label")
                                        yield Select(
                                            [(d, d) for d in DEVICES],
                                            value=s.device,
                                            allow_blank=False,
                                            id="sel-device",
                                        )
                                    with Vertical():
                                        yield Label("Precision", classes="ctrl-label")
                                        yield Select(
                                            [(p, p) for p in PRECISIONS],
                                            value=s.precision,
                                            allow_blank=False,
                                            id="sel-precision",
                                        )
                                    with Vertical():
                                        yield Label("Formulation", classes="ctrl-label")
                                        yield Select(
                                            [(f, f) for f in FORMULATIONS],
                                            value=s.formulation,
                                            allow_blank=False,
                                            id="sel-formulation",
                                        )
                                with Horizontal(classes="row-2"):
                                    with Vertical():
                                        yield Label("Propagator", classes="ctrl-label")
                                        yield Select(
                                            [(p, p) for p in PROPAGATORS],
                                            value=s.propagator,
                                            allow_blank=False,
                                            id="sel-prop",
                                        )
                                    with Vertical():
                                        yield Label("Solver tol", classes="ctrl-label")
                                        yield Input(value=f"{s.tol:g}", id="inp-tol")

                            with Vertical(classes="card"):
                                yield Label("C. SCAN SETTINGS", classes="sec-title")
                                with Horizontal(classes="row-4"):
                                    with Vertical():
                                        yield Label("Scan type", classes="ctrl-label")
                                        yield Select(
                                            [(st, st) for st in SCAN_TYPES],
                                            value=s.scan_type,
                                            allow_blank=False,
                                            id="sel-scan",
                                        )
                                    with Vertical():
                                        yield Label("Energy (eV)", classes="ctrl-label")
                                        yield Input(value=f"{s.energy_eV:g}", id="inp-energy")
                                    with Vertical():
                                        yield Label("θ min / max (°)", classes="ctrl-label")
                                        yield Input(
                                            value=f"{s.theta_min_deg:g},{s.theta_max_deg:g}",
                                            id="inp-theta-range",
                                        )
                                    with Vertical():
                                        yield Label("θ step (°) / φ (°)", classes="ctrl-label")
                                        yield Input(
                                            value=f"{s.theta_step_deg:g},{s.phi_deg:g}",
                                            id="inp-theta-step-phi",
                                        )
                                with Horizontal(classes="row-3"):
                                    with Vertical():
                                        yield Label("E min,max,step (PhD)", classes="ctrl-label")
                                        yield Input(
                                            value=f"{s.e_min_eV:g},{s.e_max_eV:g},{s.e_step_eV:g}",
                                            id="inp-e-range",
                                        )
                                    with Vertical():
                                        yield Label("φ min,max,step (Azim)", classes="ctrl-label")
                                        yield Input(
                                            value=f"{s.phi_min_deg:g},{s.phi_max_deg:g},{s.phi_step_deg:g}",
                                            id="inp-phi-range",
                                        )
                                    with Vertical():
                                        yield Label("Stereo n_θ,n_φ", classes="ctrl-label")
                                        yield Input(value=f"{s.n_theta},{s.n_phi}", id="inp-stereo-grid")

                    # Tab 2: Cluster 3D
                    with TabPane("2: Cluster 3D", id="tab-cluster"):
                        with Horizontal(classes="row-btn"):
                            yield Button("Iso", id="cam-iso")
                            yield Button("Top [001]", id="cam-top")
                            yield Button("Side", id="cam-side")
                            yield Button("Rot +30°", id="cam-rot")
                            yield Button("Elev +15°", id="cam-up")
                            yield Label("Emitter")
                            yield Switch(value=True, id="sw-emitter")
                            yield Label("Bonds")
                            yield Switch(value=True, id="sw-bonds")
                            yield Button("Studio PNG", id="btn-studio-png", variant="success")
                        yield Static("Cluster not built yet.", id="cluster-meta", classes="kpi-strip")
                        yield Static("Rendering analytical 3D cluster…", id="cluster-canvas")

                    # Tab 3: Taris Potential & Live VRAM/Telemetry
                    with TabPane("3: Potential & VRAM", id="tab-telemetry"):
                        with ScrollableContainer(classes="scroll-pane"):
                            with Vertical(classes="card"):
                                yield Label(
                                    "TARIS v0.2.0 MUFFIN-TIN POTENTIAL & BEAMLINE", classes="sec-title"
                                )
                                with Horizontal(classes="row-4"):
                                    with Vertical():
                                        yield Label("Potential backend", classes="ctrl-label")
                                        yield Select(
                                            [(b, b) for b in POTENTIAL_BACKENDS],
                                            value=s.potential_backend,
                                            allow_blank=False,
                                            id="sel-pot-backend",
                                        )
                                    with Vertical():
                                        yield Label("Relativity", classes="ctrl-label")
                                        yield Select(
                                            [(r, r) for r in RELATIVITY_MODES],
                                            value=s.relativity,
                                            allow_blank=False,
                                            id="sel-relativity",
                                        )
                                    with Vertical():
                                        yield Label("MT radius rule", classes="ctrl-label")
                                        yield Select(
                                            [(m, m) for m in MT_RULES],
                                            value=s.mt_rule,
                                            allow_blank=False,
                                            id="sel-mt-rule",
                                        )
                                    with Vertical():
                                        yield Label("Beamline", classes="ctrl-label")
                                        yield Select(
                                            [(bk, bk) for bk in BEAMLINE_KINDS],
                                            value=s.beamline_kind,
                                            allow_blank=False,
                                            id="sel-beamline",
                                        )
                                with Horizontal(classes="row-4"):
                                    with Vertical():
                                        yield Label("XC model", classes="ctrl-label")
                                        yield Select(
                                            [
                                                ("HL Complex", "hedin_lundqvist_complex"),
                                                ("HL Real", "hedin_lundqvist_real"),
                                                ("Xα (Slater)", "xalpha"),
                                            ],
                                            value=s.xc_model,
                                            allow_blank=False,
                                            id="sel-xc",
                                        )
                                    with Vertical():
                                        yield Label("IMFP model", classes="ctrl-label")
                                        yield Select(
                                            [(m, m) for m in IMFP_MODELS],
                                            value=s.imfp_model,
                                            allow_blank=False,
                                            id="sel-imfp",
                                        )
                                    with Vertical():
                                        yield Label("Core-hole screening", classes="ctrl-label")
                                        yield Select(
                                            [(sc, sc) for sc in SCREENING_MODELS],
                                            value=s.emitter_screening,
                                            allow_blank=False,
                                            id="sel-screening",
                                        )
                                    with Vertical():
                                        yield Label("V₀ inner pot (eV)", classes="ctrl-label")
                                        yield Input(value=f"{s.V0_eV:g}", id="inp-v0")
                                with Horizontal(classes="row-4"):
                                    with Vertical():
                                        yield Label("θ_pol / θ_light (°)", classes="ctrl-label")
                                        yield Input(value=f"{s.pol_theta_deg:g}", id="inp-pol-theta")
                                    with Vertical():
                                        yield Label("φ_pol (°)", classes="ctrl-label")
                                        yield Input(value=f"{s.pol_phi_deg:g}", id="inp-pol-phi")
                                    with Vertical():
                                        yield Label("Debye T_D (K)", classes="ctrl-label")
                                        yield Input(value=f"{s.debye_K:g}", id="inp-debye")
                                    with Vertical():
                                        yield Label("Domains (° e.g. 0,120,240)", classes="ctrl-label")
                                        yield Input(
                                            value=s.domains_deg, placeholder="0,120,240", id="inp-domains"
                                        )
                                with Horizontal(classes="row-btn"):
                                    yield Button(
                                        "Compute δ_ℓ(E) + V_MT(r)", id="btn-phase-preview", variant="success"
                                    )
                                    yield Label("Empty Spheres")
                                    yield Switch(value=s.empty_spheres, id="sw-empty-spheres")
                                    yield Label("Thermal T_l")
                                    yield Switch(value=s.thermal_tmatrix, id="sw-thermal")
                                    yield Label("Helicity")
                                    yield Select(
                                        [("RCP (+1)", "1"), ("LCP (-1)", "-1")],
                                        value=str(s.helicity),
                                        allow_blank=False,
                                        id="sel-helicity",
                                    )
                                yield Label("MT: click Compute δ_ℓ(E) + V_MT(r)", id="lbl-mt-summary")
                                yield Static(
                                    "Click 'Compute δ_ℓ(E) + V_MT(r)' for live Taris emitter phase-shift preview.",
                                    id="phase-braille",
                                    classes="plot-box",
                                )
                                yield Static(
                                    "Click 'Compute δ_ℓ(E) + V_MT(r)' for Re V_MT(r) radial potential profiles.",
                                    id="plot-pot",
                                    classes="plot-box",
                                )
                                yield DataTable(id="tbl-protos")
                            with Vertical(classes="card"):
                                yield Label("TARIS BO EMPTY-SPHERE OPTIMIZATION", classes="sec-title")
                                with Horizontal(classes="row-3"):
                                    with Vertical():
                                        yield Label("Max empty spheres", classes="ctrl-label")
                                        yield Input(value=str(s.bo_max_es), id="inp-bo-max-es")
                                    with Vertical():
                                        yield Label("BO init,iter", classes="ctrl-label")
                                        yield Input(value=f"{s.bo_n_init},{s.bo_n_iter}", id="inp-bo-iters")
                                    with Vertical():
                                        yield Label("Action", classes="ctrl-label")
                                        yield Button(
                                            "Run BO Empty Spheres", id="btn-run-bo", variant="success"
                                        )
                                yield Static(
                                    "BO ES: idle — click 'Run BO Empty Spheres' to optimize interstitial empty spheres.",
                                    id="bo-kpi",
                                    classes="kpi-strip",
                                )
                                yield Static("(no BO trace yet)", id="plot-bo", classes="plot-box")
                            with Vertical(classes="card"):
                                yield Label(
                                    "TARIS MPSE / GW OPTICAL POLES & SELF-ENERGY Σ(E)", classes="sec-title"
                                )
                                with Horizontal(classes="row-3"):
                                    with Vertical():
                                        yield Label("ELF preset", classes="ctrl-label")
                                        yield Select(
                                            [(m, m) for m in MPSE_ELF_PRESETS],
                                            value=s.mpse_preset,
                                            allow_blank=False,
                                            id="sel-mpse-preset",
                                        )
                                    with Vertical():
                                        yield Label("N poles", classes="ctrl-label")
                                        yield Input(value=str(s.mpse_n_poles), id="inp-mpse-poles")
                                    with Vertical():
                                        yield Label("Action", classes="ctrl-label")
                                        yield Button(
                                            "Plot MPSE/GW Poles", id="btn-mpse-poles", variant="success"
                                        )
                                yield Static(
                                    "MPSE/GW: click 'Plot MPSE/GW Poles' to inspect optical ELF poles & Σ(E).",
                                    id="mpse-kpi",
                                    classes="kpi-strip",
                                )
                                yield Static("(no MPSE/GW plot yet)", id="plot-mpse", classes="plot-box")
                            yield Static("Checking VRAM budget…", id="vram-kpi", classes="kpi-strip")
                            yield Static("", id="vram-warn", classes="warn-strip")
                            yield Static(
                                "No simulation run yet — press r to run.", id="run-kpi", classes="kpi-strip"
                            )
                            with Horizontal(classes="row-btn"):
                                yield Button("▶ Run Now (r)", id="btn-run-tel", variant="primary")
                                yield Button("Refresh VRAM Check", id="btn-refresh-vram", variant="default")
                            yield DataTable(id="tbl-telemetry")

                    # Tab 4: Diffraction Plot
                    with TabPane("4: Diffraction Plot", id="tab-plot"):
                        with ScrollableContainer(classes="scroll-pane"):
                            with Horizontal(classes="row-btn"):
                                yield Label("Quantity")
                                yield Select(
                                    [
                                        ("Intensity I", "intensity"),
                                        ("Modulation χ", "chi"),
                                        ("Direct I₀", "direct"),
                                    ],
                                    value="intensity",
                                    allow_blank=False,
                                    id="sel-qty",
                                )
                                yield Label("Colormap")
                                yield Select(
                                    [
                                        ("inferno", "inferno"),
                                        ("viridis", "viridis"),
                                        ("plasma", "plasma"),
                                        ("magma", "magma"),
                                        ("coolwarm", "coolwarm"),
                                    ],
                                    value="inferno",
                                    allow_blank=False,
                                    id="sel-cmap",
                                )
                                yield Button("Refresh Plot", id="btn-refresh-plot", variant="default")
                            yield Static(
                                "Run a simulation or load a result file to plot diffraction curves.",
                                id="plot-kpi",
                                classes="kpi-strip",
                            )
                            yield Static("", id="stereo-canvas")
                            yield Static("(no plot yet)", id="plot-braille", classes="plot-box")

                    # Tab 5: Unified Script / YAML / BibTeX Export
                    with TabPane("5: Export & Spec", id="tab-export"):
                        with Horizontal(classes="row-2"):
                            with Vertical():
                                yield Label("Export directory", classes="ctrl-label")
                                yield Input(value=s.export_dir, id="inp-outdir")
                        with Horizontal(classes="row-btn"):
                            yield Button("View .py", id="view-py", variant="primary")
                            yield Button("View .yaml", id="view-yaml")
                            yield Button("View .bib", id="view-bib")
                            yield Button("Save .py (e)", id="exp-py", variant="primary")
                            yield Button("Save .yaml", id="exp-yaml", variant="success")
                            yield Button("Save .bib", id="exp-bib")
                            yield Button("Save HDF5", id="exp-hdf5", variant="success")
                            yield Button("Save NOMAD", id="exp-nomad")
                            yield Button("Studio PNG", id="exp-studio-png", variant="success")
                            yield Button("Stereo PNG", id="exp-stereo-png")
                        with Horizontal(classes="row-btn"):
                            yield Button("Save .json", id="exp-json")
                            yield Button("Save .csv", id="exp-csv")
                        yield ScrollableContainer(Static("", id="script-preview"), id="script-box")

                yield RichLog(id="log-panel", markup=True, wrap=True, highlight=False)
            yield Footer()

        def on_mount(self) -> None:
            tbl = self.query_one("#tbl-telemetry", DataTable)
            tbl.add_columns(
                "Energy (eV)",
                "Method",
                "Device",
                "Prec",
                "Iters",
                "Total (ms)",
                "Res",
                "VRAM (MiB)",
                "RSS (MiB)",
            )
            tbl_p = self.query_one("#tbl-protos", DataTable)
            tbl_p.add_columns("Proto", "Z #", "Sym", "R_MT (Å)", "Count", "V_cons (eV)", "r_s (a₀)")
            self._log(f"[bold #38bdf8]Korringa Studio v{korringa.version()} + Taris v0.2.0[/] ready.")
            self._refresh_script_preview()
            self._refresh_vram_display()
            self._build_cluster_worker()

        def _log(self, msg: str) -> None:
            try:
                self.query_one("#log-panel", RichLog).write(msg)
            except Exception:
                pass

        def _show_error(self, msg: str) -> None:
            self._log(f"[bold #f87171]Error:[/] {msg}")
            try:
                banner = self.query_one("#error-banner", Static)
                banner.update(f"⚠ {msg}")
                banner.add_class("visible")
            except Exception:
                pass
            try:
                self.notify(msg, severity="error", timeout=6)
            except Exception:
                pass

        def _clear_error(self) -> None:
            try:
                banner = self.query_one("#error-banner", Static)
                banner.update("")
                banner.remove_class("visible")
            except Exception:
                pass

        def _parse_pair(self, text: str, default: tuple[float, float]) -> tuple[float, float]:
            parts = [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]
            if len(parts) != 2:
                return default
            return float(parts[0]), float(parts[1])

        def _parse_triple(self, text: str, default: tuple[float, float, float]) -> tuple[float, float, float]:
            parts = [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]
            if len(parts) != 3:
                return default
            return float(parts[0]), float(parts[1]), float(parts[2])

        def _sync_state_from_widgets(self) -> TUIState:
            s = self.state
            bad: list[str] = []

            def _try(label: str, fn: Any) -> None:
                try:
                    fn()
                except ValueError as exc:
                    bad.append(f"{label}: {exc}")

            _try(
                "preset",
                lambda: (
                    setattr(s, "preset", v)
                    if isinstance((v := self.query_one("#sel-preset", Select).value), str)
                    else None
                ),
            )
            _try(
                "custom_path",
                lambda: setattr(s, "custom_path", self.query_one("#inp-custom-path", Input).value.strip()),
            )
            _try(
                "radius",
                lambda: setattr(
                    s, "radius_A", float(self.query_one("#inp-radius", Input).value or s.radius_A)
                ),
            )
            _try(
                "depth",
                lambda: setattr(s, "depth_A", float(self.query_one("#inp-depth", Input).value or s.depth_A)),
            )
            _try(
                "shape",
                lambda: (
                    setattr(s, "shape", v)
                    if isinstance((v := self.query_one("#sel-shape", Select).value), str)
                    else None
                ),
            )
            _try(
                "core_level",
                lambda: setattr(
                    s, "core_level", self.query_one("#inp-core", Input).value.strip() or s.core_level
                ),
            )
            _try(
                "l_max", lambda: setattr(s, "l_max", int(self.query_one("#inp-lmax", Input).value or s.l_max))
            )
            _try(
                "temperature_K",
                lambda: setattr(
                    s, "temperature_K", float(self.query_one("#inp-temp", Input).value or s.temperature_K)
                ),
            )
            _try(
                "em_layer",
                lambda: setattr(
                    s,
                    "emitter_depth_layers",
                    int(self.query_one("#inp-em-layer", Input).value or s.emitter_depth_layers),
                ),
            )
            _try(
                "em_sym",
                lambda: setattr(
                    s,
                    "emitter_symbol",
                    self.query_one("#inp-em-sym", Input).value.strip() or s.emitter_symbol,
                ),
            )

            for wid, attr in (
                ("#sel-method", "solver_method"),
                ("#sel-device", "device"),
                ("#sel-precision", "precision"),
                ("#sel-formulation", "formulation"),
                ("#sel-prop", "propagator"),
                ("#sel-xc", "xc_model"),
                ("#sel-imfp", "imfp_model"),
                ("#sel-screening", "emitter_screening"),
                ("#sel-scan", "scan_type"),
                ("#sel-pot-backend", "potential_backend"),
                ("#sel-relativity", "relativity"),
                ("#sel-mt-rule", "mt_rule"),
                ("#sel-beamline", "beamline_kind"),
                ("#sel-taris-crystal", "taris_crystal"),
            ):

                def _set_sel(w: str = wid, a: str = attr) -> None:
                    v = self.query_one(w, Select).value
                    if isinstance(v, str):
                        setattr(s, a, v)

                _try(attr, _set_sel)

            _try(
                "energy",
                lambda: setattr(
                    s, "energy_eV", float(self.query_one("#inp-energy", Input).value or s.energy_eV)
                ),
            )
            _try(
                "theta_range",
                lambda: setattr(
                    s,
                    "theta_min_deg",
                    self._parse_pair(
                        self.query_one("#inp-theta-range", Input).value, (s.theta_min_deg, s.theta_max_deg)
                    )[0],
                ),
            )
            _try(
                "theta_max",
                lambda: setattr(
                    s,
                    "theta_max_deg",
                    self._parse_pair(
                        self.query_one("#inp-theta-range", Input).value, (s.theta_min_deg, s.theta_max_deg)
                    )[1],
                ),
            )
            _try(
                "theta_step",
                lambda: setattr(
                    s,
                    "theta_step_deg",
                    self._parse_pair(
                        self.query_one("#inp-theta-step-phi", Input).value, (s.theta_step_deg, s.phi_deg)
                    )[0],
                ),
            )
            _try(
                "phi_deg",
                lambda: setattr(
                    s,
                    "phi_deg",
                    self._parse_pair(
                        self.query_one("#inp-theta-step-phi", Input).value, (s.theta_step_deg, s.phi_deg)
                    )[1],
                ),
            )
            _try(
                "e_range",
                lambda: _assign_triple(
                    s,
                    ("e_min_eV", "e_max_eV", "e_step_eV"),
                    self._parse_triple(
                        self.query_one("#inp-e-range", Input).value, (s.e_min_eV, s.e_max_eV, s.e_step_eV)
                    ),
                ),
            )
            _try(
                "phi_range",
                lambda: _assign_triple(
                    s,
                    ("phi_min_deg", "phi_max_deg", "phi_step_deg"),
                    self._parse_triple(
                        self.query_one("#inp-phi-range", Input).value,
                        (s.phi_min_deg, s.phi_max_deg, s.phi_step_deg),
                    ),
                ),
            )

            def _set_stereo() -> None:
                nth, nph = self._parse_pair(
                    self.query_one("#inp-stereo-grid", Input).value, (float(s.n_theta), float(s.n_phi))
                )
                s.n_theta = max(3, int(round(nth)))
                s.n_phi = max(4, int(round(nph)))

            _try("stereo_grid", _set_stereo)
            _try("tol", lambda: setattr(s, "tol", float(self.query_one("#inp-tol", Input).value or s.tol)))
            _try(
                "V0_eV", lambda: setattr(s, "V0_eV", float(self.query_one("#inp-v0", Input).value or s.V0_eV))
            )
            _try(
                "pol_theta",
                lambda: setattr(
                    s,
                    "pol_theta_deg",
                    float(self.query_one("#inp-pol-theta", Input).value or s.pol_theta_deg),
                ),
            )
            _try(
                "pol_phi",
                lambda: setattr(
                    s, "pol_phi_deg", float(self.query_one("#inp-pol-phi", Input).value or s.pol_phi_deg)
                ),
            )
            if s.beamline_kind == "goniometer_linear":
                s.beta_deg = s.pol_theta_deg
            _try(
                "helicity",
                lambda: setattr(s, "helicity", int(str(self.query_one("#sel-helicity", Select).value or 1))),
            )
            _try(
                "debye_K",
                lambda: setattr(s, "debye_K", float(self.query_one("#inp-debye", Input).value or s.debye_K)),
            )
            _try(
                "domains",
                lambda: setattr(s, "domains_deg", self.query_one("#inp-domains", Input).value.strip()),
            )
            _try(
                "empty_spheres",
                lambda: setattr(s, "empty_spheres", bool(self.query_one("#sw-empty-spheres", Switch).value)),
            )
            _try(
                "thermal_tmatrix",
                lambda: setattr(s, "thermal_tmatrix", bool(self.query_one("#sw-thermal", Switch).value)),
            )
            _try(
                "outdir",
                lambda: setattr(
                    s,
                    "export_dir",
                    self.query_one("#inp-outdir", Input).value.strip() or "./korringa_tui_out",
                ),
            )
            _try(
                "taris_formula",
                lambda: setattr(
                    s,
                    "taris_formula",
                    self.query_one("#inp-taris-formula", Input).value.strip() or s.taris_formula,
                ),
            )
            _try(
                "taris_facet",
                lambda: setattr(
                    s, "taris_facet", self.query_one("#inp-taris-facet", Input).value.strip() or s.taris_facet
                ),
            )
            _try(
                "taris_layers",
                lambda: setattr(
                    s,
                    "taris_layers",
                    max(1, int(self.query_one("#inp-taris-layers", Input).value or s.taris_layers)),
                ),
            )
            _try(
                "bo_max_es",
                lambda: setattr(
                    s, "bo_max_es", max(1, int(self.query_one("#inp-bo-max-es", Input).value or s.bo_max_es))
                ),
            )

            def _set_bo_iters() -> None:
                ni, nit = self._parse_pair(
                    self.query_one("#inp-bo-iters", Input).value, (float(s.bo_n_init), float(s.bo_n_iter))
                )
                s.bo_n_init = max(1, int(round(ni)))
                s.bo_n_iter = max(1, int(round(nit)))

            _try("bo_iters", _set_bo_iters)
            _try(
                "mpse_preset",
                lambda: (
                    setattr(s, "mpse_preset", v)
                    if isinstance((v := self.query_one("#sel-mpse-preset", Select).value), str)
                    else None
                ),
            )
            _try(
                "mpse_n_poles",
                lambda: setattr(
                    s,
                    "mpse_n_poles",
                    max(1, min(64, int(self.query_one("#inp-mpse-poles", Input).value or s.mpse_n_poles))),
                ),
            )
            if bad:
                self._show_error("Invalid input: " + "; ".join(bad[:2]))
            return s

        def _refresh_modops_label(self) -> None:
            try:
                ops = self.state.mod_ops
                if not ops:
                    txt = "Ops: none"
                else:
                    parts = []
                    for o in ops:
                        k = str(o.get("kind", "?"))
                        p = o.get("params", {})
                        if k == "adsorbate":
                            parts.append(
                                f"ads({p.get('adsorbate', 'O')}@{p.get('site', 'ontop')},h={p.get('height_angstrom', 1.9)})"
                            )
                        elif k == "vacancy":
                            parts.append(f"vac(sh={p.get('shell', 1)})")
                        elif k == "substitutional":
                            parts.append(f"sub({p.get('dopant', 'Ag')})")
                        elif k == "relax_layer":
                            parts.append(f"relax(L{p.get('layer', 1)},dz={p.get('dz_angstrom', -0.05)})")
                        elif k == "voronoi_es":
                            parts.append(f"es(r={p.get('r_min', 0.55)})")
                        else:
                            parts.append(k)
                    txt = "Ops: " + ", ".join(parts)
                self.query_one("#lbl-modops", Label).update(txt)
            except Exception:
                pass

        def _refresh_script_preview(self) -> None:
            mode = self.export_view
            if mode == "yaml":
                txt = generate_reproducible_yaml(self.state)
                lexer = "yaml"
            elif mode == "bibtex":
                txt = generate_bibtex(self.state)
                lexer = "latex"
            else:
                txt = generate_reproducible_script(self.state)
                lexer = "python"
            try:
                syn = Syntax(txt, lexer, theme="monokai", line_numbers=True)
                self.query_one("#script-preview", Static).update(syn)
            except Exception:
                pass

        def _refresh_vram_display(self) -> None:
            est = estimate_vram_and_memory(self.cluster, self.state)
            color = {"ok": "#34d399", "warning": "#fbbf24", "exceeds": "#f87171"}[est["status"]]
            cuda_txt = "CUDA ready" if est["cuda_available"] else "CPU fallback (ref. RTX A500)"
            summary = (
                f"[bold #38bdf8]VRAM Budget ({cuda_txt}):[/] "
                f"est [bold {color}]{est['estimated_vram_mib']:.1f} MiB[/] VRAM / {est['estimated_host_mib']:.1f} MiB host  |  "
                f"free [bold]{est['vram_free_mib']:.1f}[/] / total [bold]{est['vram_total_mib']:.2f} MiB[/]  |  "
                f"N={est['n_atoms']} l_max={est['l_max']} ({est['n_unknowns']} DOF)  |  "
                f"dense={est['dense_matrix_mib']:.1f} MiB"
            )
            try:
                self.query_one("#vram-kpi", Static).update(summary)
                warn_txt = est["warning"] or f"[#34d399]✓ {est['recommendation']}[/]"
                if est["warning"]:
                    warn_txt = f"[bold {color}]⚠ {est['warning']}[/] {est['recommendation']}"
                self.query_one("#vram-warn", Static).update(warn_txt)
                self.query_one("#setup-kpi", Static).update(
                    f"[bold #38bdf8]Preset:[/] {self.state.preset}  |  "
                    f"[bold]Atoms:[/] {est['n_atoms']}  |  "
                    f"[bold #34d399]Cert:[/] {self.last_cert_summary}  |  "
                    f"[bold]Potential:[/] {self.state.potential_backend}  |  "
                    f"[bold {color}]VRAM:[/] {est['estimated_vram_mib']:.1f}/{est['vram_total_mib']:.2f} MiB"
                )
            except Exception:
                pass

        def _render_cluster_panel(self) -> None:
            if self.cluster is None:
                return
            rgb = render_cluster_rgb(
                self.cluster,
                width=420,
                height=260,
                elev_deg=self.cam_elev,
                azim_deg=self.cam_azim,
                show_emitter=self.show_emitter,
                show_bonds=self.show_bonds,
            )
            self.last_cluster_rgb = rgb
            hb = rgb_to_halfblock(rgb, cols=74, rows=20, auto_crop=False)
            c = self.cluster
            em_sym = c.symbols[c.emitter_index] if c.n_atoms else "?"
            meta = (
                f"[bold #38bdf8]{self.state.preset}[/]  |  "
                f"[bold]N_atoms:[/] {c.n_atoms}  |  "
                f"[bold #facc15]Emitter:[/] #{c.emitter_index} ({em_sym})  |  "
                f"[bold #34d399]Cert:[/] {self.last_cert_summary}  |  "
                f"[bold]elev/azim:[/] {self.cam_elev:.0f}° / {self.cam_azim:.0f}°"
            )
            try:
                self.query_one("#cluster-meta", Static).update(meta)
                self.query_one("#cluster-canvas", Static).update(hb)
            except Exception:
                pass

        def _refresh_telemetry_panel(self) -> None:
            res = self.last_result
            if res is None:
                return
            if isinstance(res, dict):
                method = res.get("method_used", "loaded")
                dev = res.get("device_used", "file")
                prec = res.get("precision_used", "file")
                total_ms = float(res.get("total_ms", 0.0))
                scan_type = res.get("scan_type", "custom")
                timings = res.get("timings", [])
                energies = res.get("energies_eV", [])
                iters = 0
                res_err = 0.0
                vram_mib = 0.0
                rss_mib = 0.0
            else:
                method = res.method_used
                dev = res.device_used
                prec = res.precision_used
                total_ms = res.total_ms
                scan_type = res.scan_type
                timings = res.timings
                energies = res.energies_eV
                iters = res.iterations
                res_err = res.final_rel_residual
                vram_mib = res.gpu_vram_mib
                rss_mib = res.host_rss_mib

            kpi = (
                f"[bold #34d399]✓ Run complete[/]  |  "
                f"[bold]scan:[/] {scan_type}  |  "
                f"[bold]method:[/] {method}  |  "
                f"[bold]device/prec:[/] {dev}/{prec}  |  "
                f"[bold]wall:[/] {self.last_wall_s * 1000.0:.1f} ms (kernel {total_ms:.1f} ms)  |  "
                f"[bold]iters:[/] {iters}  |  "
                f"[bold]resid:[/] {res_err:.2e}  |  "
                f"[bold]VRAM/RSS:[/] {vram_mib:.1f}/{rss_mib:.1f} MiB"
            )
            try:
                self.query_one("#run-kpi", Static).update(kpi)
                tbl = self.query_one("#tbl-telemetry", DataTable)
                tbl.clear(columns=False)
                if timings:
                    for idx, t in enumerate(timings):
                        ev = float(energies[idx]) if idx < len(energies) else 0.0

                        def get(k: str, d: Any = 0, _t: Any = t) -> Any:
                            return _t.get(k, d) if isinstance(_t, dict) else getattr(_t, k, d)

                        tbl.add_row(
                            f"{ev:.1f}",
                            str(get("method_used", method)),
                            str(get("device_used", dev)),
                            str(get("precision_used", prec)),
                            str(get("iterations", 0)),
                            f"{float(get('total_ms', 0.0)):.2f}",
                            f"{float(get('final_rel_residual', 0.0)):.1e}",
                            f"{float(get('gpu_vram_mib', 0.0)):.1f}",
                            f"{float(get('host_rss_mib', 0.0)):.1f}",
                        )
                else:
                    tbl.add_row(
                        f"{float(energies[0]):.1f}" if len(energies) else "-",
                        str(method),
                        str(dev),
                        str(prec),
                        str(iters),
                        f"{total_ms:.2f}",
                        f"{res_err:.1e}",
                        f"{vram_mib:.1f}",
                        f"{rss_mib:.1f}",
                    )
            except Exception:
                pass

        def _refresh_plot_panel(self) -> None:
            res = self.last_result
            if res is None:
                return
            is_dict = isinstance(res, dict)
            scan_type = str(res["scan_type"] if is_dict else res.scan_type).lower()
            th = np.asarray(res["theta_deg"] if is_dict else res.theta_deg, dtype=np.float64)
            ph = np.asarray(res["phi_deg"] if is_dict else res.phi_deg, dtype=np.float64)
            q = self.plot_quantity
            if is_dict:
                vals = np.asarray(
                    res.get(q if q != "direct" else "intensity_direct", res["intensity"]), dtype=np.float64
                )
            else:
                vals = np.asarray(getattr(res, "intensity_direct" if q == "direct" else q), dtype=np.float64)

            vmin = float(np.nanmin(vals)) if vals.size and np.any(np.isfinite(vals)) else 0.0
            vmax = float(np.nanmax(vals)) if vals.size and np.any(np.isfinite(vals)) else 0.0
            try:
                self.query_one("#plot-kpi", Static).update(
                    f"[bold #38bdf8]Scan:[/] {scan_type}  |  "
                    f"[bold]Quantity:[/] {q}  |  "
                    f"[bold]Shape:[/] {vals.shape}  |  "
                    f"[bold]min/max:[/] {vmin:.3e} / {vmax:.3e}"
                )
                bp = plot_result_braille(res, quantity=q, cols=70, rows=12)
                self.query_one("#plot-braille", Static).update(bp)

                stereo_widget = self.query_one("#stereo-canvas", Static)
                if scan_type == "stereographic" and vals.size > 0:
                    srgb = render_stereographic_rgb(th, ph, vals, size=240, colormap=self.plot_colormap)
                    self.last_stereo_rgb = srgb
                    stereo_widget.update(rgb_to_halfblock(srgb, cols=44, rows=14))
                    stereo_widget.add_class("visible")
                else:
                    stereo_widget.remove_class("visible")
            except Exception:
                pass

        @work(thread=True)
        def _build_cluster_worker(self) -> None:
            try:
                cl = build_cluster(self.state)
                rgb = render_cluster_rgb(
                    cl,
                    width=420,
                    height=260,
                    elev_deg=self.cam_elev,
                    azim_deg=self.cam_azim,
                    show_emitter=self.show_emitter,
                    show_bonds=self.show_bonds,
                )

                def _apply() -> None:
                    self._clear_error()
                    self.cluster = cl
                    try:
                        vc = verify_state_cluster(self.state, cl)
                        c = vc.certificate
                        self.last_cert_summary = f"PASS CN={c.emitter_cn} C{c.rotational_order}"
                    except Exception:
                        self.last_cert_summary = "warn"
                    self.last_cluster_rgb = rgb
                    self._refresh_vram_display()
                    self._refresh_modops_label()
                    self._refresh_script_preview()
                    self._render_cluster_panel()
                    self._log(
                        f"[#34d399]Built & verified:[/] {self.state.preset} ({cl.n_atoms} atoms, {self.last_cert_summary})."
                    )

                self.call_from_thread(_apply)
            except Exception as exc:
                self.call_from_thread(self._show_error, f"Cluster build failed: {exc}")

        @work(thread=True)
        def _run_simulation_worker(self) -> None:
            if self._busy:
                return
            self._busy = True
            try:
                self.call_from_thread(self._log, f"[bold #f59e0b]Running {self.state.scan_type} scan…[/]")
                cl, res, wall_s = run_simulation(self.state, cluster=None)

                def _apply() -> None:
                    self._clear_error()
                    self.cluster = cl
                    self.last_result = res
                    self.last_wall_s = wall_s
                    self._refresh_vram_display()
                    self._refresh_telemetry_panel()
                    self._refresh_plot_panel()
                    self._refresh_script_preview()
                    self._render_cluster_panel()
                    self._log(
                        f"[bold #34d399]Done in {wall_s * 1000.0:.1f} ms[/] — "
                        f"{res.method_used} ({res.device_used}/{res.precision_used})."
                    )

                self.call_from_thread(_apply)
            except Exception as exc:
                self.call_from_thread(self._show_error, f"Simulation failed: {exc}")
            finally:
                self._busy = False

        def _export_script_to_disk(self) -> Optional[Path]:
            self._sync_state_from_widgets()
            out_dir = Path(self.state.export_dir).expanduser()
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / "run_korringa.py"
            out_path.write_text(generate_reproducible_script(self.state), encoding="utf-8")
            self._refresh_script_preview()
            self._log(f"[#34d399]Saved reproducible script:[/] {out_path}")
            return out_path

        # Keyboard actions
        def action_tab_1(self) -> None:
            self.query_one("#tabs", TabbedContent).active = "tab-setup"

        def action_tab_2(self) -> None:
            self.query_one("#tabs", TabbedContent).active = "tab-cluster"

        def action_tab_3(self) -> None:
            self.query_one("#tabs", TabbedContent).active = "tab-telemetry"
            self._refresh_vram_display()

        def action_tab_4(self) -> None:
            self.query_one("#tabs", TabbedContent).active = "tab-plot"
            self._refresh_plot_panel()

        def action_tab_5(self) -> None:
            self._sync_state_from_widgets()
            self._refresh_script_preview()
            self.query_one("#tabs", TabbedContent).active = "tab-export"

        def action_run_sim(self) -> None:
            self._sync_state_from_widgets()
            self._refresh_vram_display()
            self._run_simulation_worker()

        def action_export_script(self) -> None:
            try:
                self.query_one("#tabs", TabbedContent).active = "tab-export"
                self._export_script_to_disk()
            except Exception as exc:
                self._show_error(f"Export failed: {exc}")

        # Widget event handlers
        @on(Select.Changed)
        def _on_select_changed(self, event: Select.Changed) -> None:
            if event.control.id == "sel-qty" and isinstance(event.value, str):
                self.plot_quantity = event.value
                self._refresh_plot_panel()
                return
            if event.control.id == "sel-cmap" and isinstance(event.value, str):
                self.plot_colormap = event.value
                self._refresh_plot_panel()
                return
            self._sync_state_from_widgets()
            if event.control.id == "sel-preset" and isinstance(event.value, str):
                if (
                    event.value not in ("Custom JSON/Cluster", "File → Cleave (hkl)")
                    or self.state.custom_path.strip()
                ):
                    self._build_cluster_worker()
            self._refresh_vram_display()
            self._refresh_script_preview()

        @on(TabbedContent.TabActivated)
        def _on_tab_activated(self, event: TabbedContent.TabActivated) -> None:
            self._sync_state_from_widgets()
            tid = event.pane.id or ""
            if tid == "tab-telemetry":
                self._refresh_vram_display()
            elif tid == "tab-plot":
                self._refresh_plot_panel()
            elif tid == "tab-export":
                self._refresh_script_preview()

        @on(Switch.Changed)
        def _on_switch_changed(self, event: Switch.Changed) -> None:
            if event.control.id == "sw-emitter":
                self.show_emitter = bool(event.value)
                self._render_cluster_panel()
            elif event.control.id == "sw-bonds":
                self.show_bonds = bool(event.value)
                self._render_cluster_panel()
            elif event.control.id == "sw-empty-spheres":
                self.state.empty_spheres = bool(event.value)
                self._refresh_script_preview()
            elif event.control.id == "sw-thermal":
                self.state.thermal_tmatrix = bool(event.value)
                self._refresh_script_preview()

        def _export_studio_preview(self) -> None:
            if self.cluster is None:
                self._show_error("Build a cluster first.")
                return
            self._sync_state_from_widgets()
            out_p = Path(self.state.export_dir).expanduser() / "cluster_studio.png"
            out_p.parent.mkdir(parents=True, exist_ok=True)
            vc = verify_state_cluster(self.state, self.cluster)
            vc.render_preview(
                out_p,
                title=f"{self.state.preset} — Korringa Studio Preview",
                elev_deg=self.cam_elev,
                azim_deg=self.cam_azim,
                backend="studio",
            )
            self._log(f"[#34d399]Saved Studio 3-panel preview:[/] {out_p}")

        @work(thread=True)
        def _phase_preview_worker(self) -> None:
            try:
                data = compute_taris_phase_preview(self.state, self.cluster)
                energies = data["energies_eV"]
                deltas = data["deltas_rad"]
                colors = ("#38bdf8", "#f59e0b", "#34d399", "#f472b6")
                curves = [
                    (f"l={l}", energies, deltas[:, l], colors[l % len(colors)])
                    for l in range(deltas.shape[1])
                ]
                bp = braille_plot(
                    curves,
                    cols=68,
                    rows=8,
                    title=f"Emitter {data['emitter_symbol']} (Z={data['emitter_z']}) δ_ℓ(E) [{data['source']}]",
                    xlabel="E (eV)",
                    ylabel="rad",
                )
                v_curves_raw = data.get("v_mt_curves", ())
                pot_series = [
                    (lbl, rr, vv, colors[i % len(colors)]) for i, (lbl, rr, vv) in enumerate(v_curves_raw)
                ]
                pot_bp = braille_plot(
                    pot_series,
                    cols=68,
                    rows=9,
                    title="Re V_MT(r) — Muffin-Tin Radial Coulomb Potentials (clipped ≥ -140 eV)",
                    xlabel="r (Å)",
                    ylabel="V_MT (eV)",
                )
                proto_rows = list(data.get("prototypes", ()) or ())
                mt_txt = str(data.get("mt_summary", data["source"]))

                def _apply_mt() -> None:
                    self.query_one("#phase-braille", Static).update(bp)
                    self.query_one("#plot-pot", Static).update(pot_bp)
                    self.query_one("#lbl-mt-summary", Label).update(mt_txt)
                    tbl_p = self.query_one("#tbl-protos", DataTable)
                    tbl_p.clear(columns=False)
                    for pr in proto_rows:
                        tbl_p.add_row(
                            str(pr["proto_index"]),
                            str(pr["z"]),
                            str(pr["symbol"]),
                            f"{float(pr['r_mt_A']):.3f}",
                            str(pr["count"]),
                            f"{float(pr['v_cons_ev']):.2f}",
                            f"{float(pr['rs_int']):.3f}",
                        )

                self.call_from_thread(_apply_mt)
            except Exception as exc:
                self.call_from_thread(self._show_error, f"Phase preview failed: {exc}")

        @work(thread=True)
        def _run_bo_worker(self) -> None:
            try:
                self.call_from_thread(
                    self._log,
                    f"[bold #f59e0b]BO empty-sphere search[/] (max_es={self.state.bo_max_es}, init={self.state.bo_n_init}, iter={self.state.bo_n_iter})…",
                )
                new_cl, summary = run_bo_empty_spheres(self.state, cluster=self.cluster)
                rgb = render_cluster_rgb(
                    new_cl,
                    width=420,
                    height=260,
                    elev_deg=self.cam_elev,
                    azim_deg=self.cam_azim,
                    show_emitter=self.show_emitter,
                    show_bonds=self.show_bonds,
                )
                evals = summary["evals"]
                trial_vals = summary["trial_vals"]
                best_so_far = summary["best_so_far"]
                base_val = float(summary["base_val"])
                metric_lbl = str(summary["metric_label"])
                series = []
                if evals.size > 0:
                    series.append(("No-ES base", evals, np.full_like(evals, base_val), "#94a3b8"))
                    series.append((f"Trial {metric_lbl}", evals, trial_vals, "#f59e0b"))
                    series.append((f"Best {metric_lbl}", evals, best_so_far, "#38bdf8"))
                bo_bp = braille_plot(
                    series,
                    cols=68,
                    rows=8,
                    title=f"BO Empty-Sphere Optimization Trace ({metric_lbl})",
                    xlabel="Eval #",
                    ylabel=metric_lbl,
                )
                bp = summary["best_params"]
                kpi_txt = (
                    f"[bold #f59e0b]BO ES:[/] {summary['n_es']}  |  "
                    f"[bold]loss:[/] {summary['baseline_loss']:.2f} → {summary['best_loss']:.2f}  |  "
                    f"[bold]void:[/] {summary['void_before']:.0f}% → {summary['void_after']:.0f}%  |  "
                    f"r_min={float(bp.get('r_min', 0.0)):.2f} Å, α_ES={float(bp.get('es_overlap', 0.0)):.2f}"
                )

                def _apply_bo() -> None:
                    self._clear_error()
                    self.cluster = new_cl
                    try:
                        vc = verify_state_cluster(self.state, new_cl)
                        c = vc.certificate
                        self.last_cert_summary = f"PASS CN={c.emitter_cn} C{c.rotational_order}"
                    except Exception:
                        self.last_cert_summary = "warn"
                    self.last_cluster_rgb = rgb
                    self.query_one("#bo-kpi", Static).update(kpi_txt)
                    self.query_one("#plot-bo", Static).update(bo_bp)
                    self._refresh_vram_display()
                    self._render_cluster_panel()
                    self._log(
                        f"[#34d399]BO complete:[/] placed {summary['n_es']} Z=0 ES "
                        f"(loss {summary['baseline_loss']:.2f} → {summary['best_loss']:.2f})."
                    )

                self.call_from_thread(_apply_bo)
            except Exception as exc:
                self.call_from_thread(self._show_error, f"BO empty-sphere optimization failed: {exc}")

        @work(thread=True)
        def _run_mpse_worker(self) -> None:
            try:
                mp = compute_mpse_pole_diagnostics(self.state)
                e_se = mp["se_energies_ev"]
                re_s = mp["re_sigma_ev"]
                im_s = mp["im_sigma_mag_ev"]
                imfp = mp["imfp_angstrom"]
                idx_150 = int(np.argmin(np.abs(e_se - 150.0))) if e_se.size else 0
                lam_150 = float(imfp[idx_150]) if imfp.size else float("nan")

                # Summarize top optical poles (omega_j, weight g_j)
                om = mp["omega_ev"]
                wt = mp["weight"]
                top_order = np.argsort(-wt)[: min(4, wt.size)]
                top_txt = ", ".join(f"{float(om[i]):.1f}eV({float(wt[i]):.2f})" for i in top_order)

                mp_bp = braille_plot(
                    [
                        ("Re Σ(E)", e_se, re_s, "#38bdf8"),
                        ("|Im Σ(E)|", e_se, im_s, "#f59e0b"),
                    ],
                    cols=68,
                    rows=8,
                    title=f"MPSE/GW Self-Energy Σ(E) — {mp['material']} ({mp['n_poles']} poles, r_s={mp['rs_bohr']:.2f} a₀)",
                    xlabel="E (eV)",
                    ylabel="eV",
                )
                kpi_txt = (
                    f"[bold #38bdf8]{mp['material']}[/] ({mp['n_poles']} poles)  |  "
                    f"[bold]f-sum:[/] {mp['f_sum_ratio']:.3f}  |  "
                    f"[bold]KK:[/] {mp['kk_ps_sum']:.3f}  |  "
                    f"[bold]ω_p:[/] {mp['omega_p_ref_ev']:.1f} eV  |  "
                    f"[bold]I_Bethe:[/] {mp['bethe_mean_exc_ev']:.1f} eV  |  "
                    f"[bold]λ(150):[/] {lam_150:.1f} Å\n"
                    f"[dim]Top poles: {top_txt}[/]"
                )

                def _apply_mpse() -> None:
                    self._clear_error()
                    self.query_one("#mpse-kpi", Static).update(kpi_txt)
                    self.query_one("#plot-mpse", Static).update(mp_bp)
                    self._log(
                        f"[#34d399]MPSE/GW poles ready:[/] {mp['material']} ({mp['n_poles']} poles, f-sum={mp['f_sum_ratio']:.3f})."
                    )

                self.call_from_thread(_apply_mpse)
            except Exception as exc:
                self.call_from_thread(self._show_error, f"MPSE/GW pole diagnostics failed: {exc}")

        @on(Button.Pressed)
        def _on_button_pressed(self, event: Button.Pressed) -> None:
            bid = event.button.id or ""
            try:
                if bid == "btn-build":
                    self._sync_state_from_widgets()
                    self._build_cluster_worker()
                elif bid == "btn-op-add":
                    self._sync_state_from_widgets()
                    kind = str(self.query_one("#sel-op-kind", Select).value or "adsorbate")
                    species = self.query_one("#inp-op-species", Input).value.strip() or "O"
                    site = str(self.query_one("#sel-op-site", Select).value or "ontop")
                    raw_val = self.query_one("#inp-op-val", Input).value.strip()
                    val = (
                        float(raw_val)
                        if raw_val
                        else (
                            1.9
                            if kind == "adsorbate"
                            else (0.55 if kind == "voronoi_es" else (1.0 if kind == "vacancy" else -0.05))
                        )
                    )
                    if kind == "adsorbate":
                        self.state.mod_ops.append(
                            {
                                "kind": "adsorbate",
                                "params": {
                                    "adsorbate": species,
                                    "site": site,
                                    "height_angstrom": val,
                                    "absorber_on_adsorbate": True,
                                },
                            }
                        )
                    elif kind == "vacancy":
                        sh_n = 1 if abs(val - 1.9) < 1e-6 else max(1, int(round(val)))
                        self.state.mod_ops.append(
                            {"kind": "vacancy", "params": {"target": "nearest_neighbor", "shell": sh_n}}
                        )
                    elif kind == "substitutional":
                        self.state.mod_ops.append(
                            {
                                "kind": "substitutional",
                                "params": {"dopant": species, "target": "nearest_neighbor", "shell": 1},
                            }
                        )
                    elif kind == "interstitial":
                        self.state.mod_ops.append({"kind": "interstitial", "params": {"symbol": species}})
                    elif kind == "voronoi_es":
                        r_min = 0.55 if abs(val - 1.9) < 1e-6 else max(0.3, min(1.5, val))
                        self.state.mod_ops.append(
                            {"kind": "voronoi_es", "params": {"r_min": r_min, "max_empty_spheres": 16}}
                        )
                    else:
                        dz_v = -0.05 if abs(val - 1.9) < 1e-6 else val
                        self.state.mod_ops.append(
                            {
                                "kind": "relax_layer",
                                "params": {"layer": 1, "dz_angstrom": dz_v, "dr_radial_angstrom": 0.0},
                            }
                        )
                    self._refresh_modops_label()
                    self._refresh_script_preview()
                    self._build_cluster_worker()
                elif bid == "btn-op-pop":
                    if self.state.mod_ops:
                        self.state.mod_ops.pop()
                    self._refresh_modops_label()
                    self._refresh_script_preview()
                    self._build_cluster_worker()
                elif bid == "btn-op-clear":
                    self.state.mod_ops.clear()
                    self._refresh_modops_label()
                    self._refresh_script_preview()
                    self._build_cluster_worker()
                elif bid == "btn-phase-preview":
                    self._sync_state_from_widgets()
                    self._phase_preview_worker()
                elif bid == "btn-run-bo":
                    self._sync_state_from_widgets()
                    self._run_bo_worker()
                elif bid == "btn-mpse-poles":
                    self._sync_state_from_widgets()
                    self._run_mpse_worker()
                elif bid in ("btn-studio-png", "exp-studio-png"):
                    self._export_studio_preview()
                elif bid == "view-py":
                    self.export_view = "python"
                    self._refresh_script_preview()
                elif bid == "view-yaml":
                    self.export_view = "yaml"
                    self._refresh_script_preview()
                elif bid == "view-bib":
                    self.export_view = "bibtex"
                    self._refresh_script_preview()
                elif bid == "exp-yaml":
                    self._sync_state_from_widgets()
                    out_p = Path(self.state.export_dir).expanduser() / "job.yaml"
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_p.write_text(generate_reproducible_yaml(self.state), encoding="utf-8")
                    self.export_view = "yaml"
                    self._refresh_script_preview()
                    self._log(f"[#34d399]Saved YAML job spec:[/] {out_p}")
                elif bid == "exp-bib":
                    self._sync_state_from_widgets()
                    out_p = Path(self.state.export_dir).expanduser() / "refs.bib"
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_p.write_text(generate_bibtex(self.state), encoding="utf-8")
                    self.export_view = "bibtex"
                    self._refresh_script_preview()
                    self._log(f"[#34d399]Saved BibTeX references:[/] {out_p}")
                elif bid == "exp-hdf5":
                    if self.last_result is None or isinstance(self.last_result, dict):
                        self._show_error("Run a simulation first to export HDF5.")
                        return
                    from korringa.io.hdf5 import save_result_hdf5

                    self._sync_state_from_widgets()
                    out_p = Path(self.state.export_dir).expanduser() / "result.h5"
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    save_result_hdf5(self.last_result, out_p, cluster=self.cluster)
                    self._log(f"[#34d399]Saved HDF5 archive:[/] {out_p}")
                elif bid == "exp-nomad":
                    if self.last_result is None or isinstance(self.last_result, dict):
                        self._show_error("Run a simulation first to export NOMAD JSON.")
                        return
                    import json as _json
                    from korringa.io.nomad import build_nomad_archive

                    self._sync_state_from_widgets()
                    out_p = Path(self.state.export_dir).expanduser() / "nomad_archive.json"
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    arch = build_nomad_archive(self.last_result, cluster=self.cluster)
                    out_p.write_text(_json.dumps(arch, indent=2, default=str), encoding="utf-8")
                    self._log(f"[#34d399]Saved NOMAD archive:[/] {out_p}")
                elif bid in ("btn-run", "btn-run-tel"):
                    self.action_run_sim()
                elif bid == "btn-go-3d":
                    self.action_tab_2()
                    self._render_cluster_panel()
                elif bid == "btn-refresh-vram":
                    self._sync_state_from_widgets()
                    self._refresh_vram_display()
                elif bid == "btn-refresh-plot":
                    self._refresh_plot_panel()
                elif bid == "btn-load-result":
                    p = self.query_one("#inp-load-result", Input).value.strip()
                    if not p:
                        self._show_error("Enter a result file path (.json, .npz, or .csv) first.")
                        return
                    self.last_result = load_result_file(p)
                    self.last_wall_s = 0.0
                    self._clear_error()
                    self._refresh_telemetry_panel()
                    self._refresh_plot_panel()
                    self._log(f"[#34d399]Loaded result:[/] {p}")
                elif bid == "cam-iso":
                    self.cam_elev, self.cam_azim = 22.0, 35.0
                    self._render_cluster_panel()
                elif bid == "cam-top":
                    self.cam_elev, self.cam_azim = 89.0, 0.0
                    self._render_cluster_panel()
                elif bid == "cam-side":
                    self.cam_elev, self.cam_azim = 0.0, 0.0
                    self._render_cluster_panel()
                elif bid == "cam-rot":
                    self.cam_azim = (self.cam_azim + 30.0) % 360.0
                    self._render_cluster_panel()
                elif bid == "cam-up":
                    self.cam_elev = min(89.0, max(-89.0, self.cam_elev + 15.0))
                    self._render_cluster_panel()
                elif bid == "exp-py":
                    self._export_script_to_disk()
                elif bid in ("exp-json", "exp-csv"):
                    if self.last_result is None or isinstance(self.last_result, dict):
                        self._show_error("Run a simulation first to export result files.")
                        return
                    self._sync_state_from_widgets()
                    ext = bid.split("-")[1]
                    out_p = Path(self.state.export_dir).expanduser() / f"result.{ext}"
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    self.last_result.save(out_p)
                    self._log(f"[#34d399]Saved result:[/] {out_p}")
                elif bid == "exp-stereo-png":
                    if self.last_stereo_rgb is None:
                        self._show_error("Run a stereographic scan first to export stereo PNG.")
                        return
                    self._sync_state_from_widgets()
                    out_p = Path(self.state.export_dir).expanduser() / "stereographic.png"
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    save_png(self.last_stereo_rgb, out_p)
                    self._log(f"[#34d399]Saved stereographic PNG:[/] {out_p}")
            except Exception as exc:
                self._show_error(str(exc))

else:

    class KorringaTUIApp:  # type: ignore[no-redef]
        """Placeholder raised when optional ``textual`` dependency is not installed."""

        last_result: Optional[Any]

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(_MISSING_TEXTUAL_MSG)

        def run(self, *args: Any, **kwargs: Any) -> Any:
            raise ImportError(_MISSING_TEXTUAL_MSG)


def launch_tui(
    *,
    preset: Optional[str] = None,
    structure_path: Optional[str | Path] = None,
    export_dir: Optional[str | Path] = None,
    initial_state: Optional[TUIState] = None,
) -> int:
    """Launch ``KorringaTUIApp`` or print an actionable install message if ``textual`` is absent."""
    if not _TEXTUAL_AVAILABLE:
        print(_MISSING_TEXTUAL_MSG, file=sys.stderr)
        return 1

    app = KorringaTUIApp(
        initial_state=initial_state,
        preset=preset,
        structure_path=structure_path,
        export_dir=export_dir,
    )
    app.run()
    return 0


__all__ = ["KorringaTUIApp", "launch_tui"]
