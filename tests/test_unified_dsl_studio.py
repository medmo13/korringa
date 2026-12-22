"""Tests for Matplotlib Studio preview, unified Job DSL/YAML/CLI, and unified TUI."""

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

            # Add & clear ModOps on Tab 1
            await pilot.click("#btn-op-ads")
            await pilot.pause(0.05)
            assert len(app.state.mod_ops) == 1
            await pilot.click("#btn-op-clear")
            await pilot.pause(0.05)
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
