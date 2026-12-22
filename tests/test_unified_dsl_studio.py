"""Tests for Matplotlib Studio preview, unified Job DSL/YAML/CLI, physics sensitivity, and unified TUI."""

from __future__ import annotations

import asyncio
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import korringa as kg
from korringa import verify, viz_studio
from korringa.tui import builder


def test_viz_studio_png_and_svg_no_leak(tmp_path: Path) -> None:
    cl = kg.cu_111(radius=4.5, depth=3.5, l_max=4)
    vc = verify.verify_cluster(cl, allow_above_surface=True)

    png = tmp_path / "studio.png"
    svg = tmp_path / "studio.svg"
    vc.render_preview(png, title="Cu(111) Studio Test", backend="studio", dpi=120)
    viz_studio.render_cluster_figure(vc, svg, title="Cu(111) SVG Test")

    assert png.exists() and png.stat().st_size > 15_000
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert svg.exists() and "<svg" in svg.read_text(encoding="utf-8")

    # Ensure importing korringa core does NOT leak matplotlib or textual
    code = (
        "import sys, korringa, korringa.viz, korringa.dsl, korringa.tui.builder; "
        "assert 'matplotlib' not in sys.modules; assert 'textual' not in sys.modules; "
        "print('ok')"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert proc.stdout.strip() == "ok"


def test_job_dsl_yaml_python_bibtex_and_run(tmp_path: Path) -> None:
    job = kg.Job(
        name="cu111_polar_dsl",
        sample=kg.StructureSpec.preset("Cu(111)", radius_A=4.2, depth_A=3.2, l_max=4),
        potential=kg.PotentialSpec.taris(xc="hedin_lundqvist_complex", relativity="scalar", mt_rule="norman"),
        probe=kg.ProbeSpec.polar(
            core_level="3p",
            energy_eV=150.0,
            theta=(0.0, 60.0, 15.0),
            beamline=kg.FixedLinearPol(pol_theta_deg=90.0, pol_phi_deg=0.0),
        ),
        engine=kg.Engine(method="SingleScattering", device="CPU", precision="FP64"),
        preview_path=str(tmp_path / "preview.png"),
        bibtex_path=str(tmp_path / "refs.bib"),
    )

    # YAML round-trip
    yaml_path = job.save_yaml(tmp_path / "job.yaml")
    loaded = kg.Job.load(yaml_path)
    assert loaded.name == job.name
    assert loaded.sample.name == "Cu(111)"
    assert loaded.potential.backend == "taris"
    assert loaded.probe.scan_type == "polar"

    # Executable Python script generation
    py_src = job.to_python()
    compile(py_src, "<job.py>", "exec")
    assert "kg.Job(" in py_src and "kg.PotentialSpec.taris(" in py_src

    # Combined Korringa + Taris BibTeX
    bib = job.citations_bibtex()
    assert "@article{Korringa1947" in bib
    assert "@article{Norman1974" in bib
    assert "@article{KoellingHarmon1977" in bib

    # Full RAM-to-RAM run + studio preview + BibTeX export
    res, report = job.run()
    assert res.intensity.size == 5
    assert np.all(np.isfinite(res.intensity))
    assert "Korringa" in report.format_cards() or len(report.format_cards()) > 20
    assert (tmp_path / "preview.png").exists()
    assert (tmp_path / "refs.bib").exists()

    # CLI execution on job.yaml
    out_json = tmp_path / "cli_out.json"
    proc = subprocess.run(
        [sys.executable, "-m", "korringa", "run", str(yaml_path), "--output", str(out_json), "--quiet"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_json.exists()


def test_job_physics_sensitivity_beamline_taris_domains_and_modops() -> None:
    """Every DSL knob must genuinely change the physical simulation output (no silent drops)."""
    base_sample = kg.StructureSpec.preset("Cu(111)", radius_A=4.2, depth_A=3.2, l_max=4)

    # 1. Beamline wiring: FixedLinearPol vs UnpolarizedBeam must differ
    j_lin = kg.Job(
        name="lin",
        sample=base_sample,
        potential=kg.PotentialSpec.taris(xc="hedin_lundqvist_complex", relativity="scalar", mt_rule="norman"),
        probe=kg.ProbeSpec.polar(
            core_level="3p", energy_eV=150.0, theta=(0.0, 60.0, 15.0),
            beamline=kg.FixedLinearPol(pol_theta_deg=90.0, pol_phi_deg=0.0),
        ),
        engine=kg.Engine(method="SingleScattering", device="CPU", precision="FP64"),
    )
    j_unp = kg.Job(
        name="unp",
        sample=base_sample,
        potential=kg.PotentialSpec.taris(xc="hedin_lundqvist_complex", relativity="scalar", mt_rule="norman"),
        probe=kg.ProbeSpec.polar(
            core_level="3p", energy_eV=150.0, theta=(0.0, 60.0, 15.0),
            beamline=kg.UnpolarizedBeam(light_theta_deg=-55.0),
        ),
        engine=kg.Engine(method="SingleScattering", device="CPU", precision="FP64"),
    )
    def _rel_diff(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(a))), 1e-30))

    r_lin, _ = j_lin.run()
    r_unp, _ = j_unp.run()
    assert _rel_diff(r_lin.intensity, r_unp.intensity) > 1e-2

    # 2. PotentialSpec wiring: (HL, sr) vs (XAlpha, nr) must differ
    j_xa = kg.Job(
        name="xa",
        sample=base_sample,
        potential=kg.PotentialSpec.taris(xc="xalpha", relativity="nonrel", mt_rule="touching"),
        probe=j_lin.probe,
        engine=j_lin.engine,
    )
    r_xa, _ = j_xa.run()
    assert _rel_diff(r_lin.intensity, r_xa.intensity) > 1e-2

    # 3. domains_deg averaging must differ from single domain on azimuthal scan
    s_1d = kg.StructureSpec.preset("Cu(111)", radius_A=4.2, depth_A=3.2, l_max=4)
    s_2d = kg.StructureSpec.preset("Cu(111)", radius_A=4.2, depth_A=3.2, l_max=4)
    s_2d.domains_deg = (0.0, 37.0)
    pr_az = kg.ProbeSpec.azimuthal(
        core_level="3p", energy_eV=150.0, theta_deg=45.0, phi=(0.0, 90.0, 15.0),
        beamline=kg.FixedLinearPol(pol_theta_deg=90.0, pol_phi_deg=0.0),
    )
    r_1dom, _ = kg.Job(name="d1", sample=s_1d, potential=j_lin.potential, probe=pr_az, engine=j_lin.engine).run()
    r_2dom, _ = kg.Job(name="d2", sample=s_2d, potential=j_lin.potential, probe=pr_az, engine=j_lin.engine).run()
    assert _rel_diff(r_1dom.intensity, r_2dom.intensity) > 1e-2

    # 4. ModOp works on presets too (not just Taris slabs)
    cl_base = kg.StructureSpec.preset("Cu(111)", radius_A=4.2, depth_A=3.2, l_max=4).build()
    cl_ads = (
        kg.StructureSpec.preset("Cu(111)", radius_A=4.2, depth_A=3.2, l_max=4)
        .add_adsorbate("O", site="ontop", height_angstrom=1.9, absorber_on_adsorbate=True)
        .build()
    )
    assert cl_ads.n_atoms == cl_base.n_atoms + 1
    assert "O" in cl_ads.symbols

    # 5. TUI run_simulation routes through Job & honors beamline_kind
    st_lin = builder.TUIState(
        preset="Cu(111)", radius_A=4.2, depth_A=3.2, l_max=4,
        scan_type="polar", solver_method="single_scattering", device="cpu", precision="fp64",
        theta_min_deg=0.0, theta_max_deg=60.0, theta_step_deg=15.0,
        beamline_kind="fixed_linear", potential_backend="builtin",
    )
    st_unp = builder.TUIState(
        preset="Cu(111)", radius_A=4.2, depth_A=3.2, l_max=4,
        scan_type="polar", solver_method="single_scattering", device="cpu", precision="fp64",
        theta_min_deg=0.0, theta_max_deg=60.0, theta_step_deg=15.0,
        beamline_kind="unpolarized", potential_backend="builtin",
    )
    _, tr_lin, _ = builder.run_simulation(st_lin)
    _, tr_unp, _ = builder.run_simulation(st_unp)
    assert _rel_diff(tr_lin.intensity, tr_unp.intensity) > 1e-2

    # 6. ExperimentSpec -> Job conversion helper
    from korringa.verify import ExperimentSpec

    es = ExperimentSpec(
        name="cu_exp",
        doi="10.0000/test",
        source_file="test",
        reference_code="EDAC",
        core_level="3p",
        V0_eV=11.0,
        temperature_K=300.0,
        beamline=kg.UnpolarizedBeam(light_theta_deg=-55.0),
        domains_deg=(0.0, 120.0, 240.0),
    )
    j_es = kg.Job.from_experiment_spec(es, base_sample, pr_az)
    assert j_es.name == "cu_exp"
    assert isinstance(j_es.probe.beamline, kg.UnpolarizedBeam)
    assert j_es.sample.domains_deg == (0.0, 120.0, 240.0)


def test_unified_tui_taris_modops_and_exports(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from korringa.tui.app import KorringaTUIApp

    init_state = builder.TUIState(
        preset="Cu(111)",
        radius_A=4.2,
        depth_A=3.2,
        l_max=4,
        scan_type="polar",
        solver_method="single_scattering",
        device="cpu",
        precision="fp64",
        export_dir=str(tmp_path),
    )

    async def _run() -> None:
        app = KorringaTUIApp(initial_state=init_state)
        async with app.run_test(size=(136, 42)) as pilot:
            for _ in range(50):
                if app.cluster is not None:
                    break
                await pilot.pause(0.05)
            assert app.cluster is not None
            assert "PASS" in app.last_cert_summary

            # Configurable Add Op / Undo / Clear on Tab 1
            app.query_one("#btn-op-add").press()
            await pilot.pause(0.15)
            assert len(app.state.mod_ops) == 1
            app.query_one("#btn-op-pop").press()
            await pilot.pause(0.15)
            assert len(app.state.mod_ops) == 0
            app.query_one("#btn-op-add").press()
            await pilot.pause(0.1)
            app.query_one("#btn-op-clear").press()
            await pilot.pause(0.1)
            assert len(app.state.mod_ops) == 0

            # Export YAML, BibTeX, and Studio PNG on Tab 5
            app.action_tab_5()
            await pilot.pause(0.15)
            app.query_one("#exp-yaml").press()
            app.query_one("#exp-bib").press()
            app.query_one("#exp-studio-png").press()
            await pilot.pause(0.6)

            assert (tmp_path / "job.yaml").exists()
            assert (tmp_path / "refs.bib").exists()
            assert (tmp_path / "cluster_studio.png").exists()
            assert kg.Job.load(tmp_path / "job.yaml").sample.name == "Cu(111)"
            await pilot.press("q")

    asyncio.run(_run())
