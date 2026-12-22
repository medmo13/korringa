"""Tests for Matplotlib Studio preview, unified Job DSL/YAML/CLI, physics sensitivity, and unified TUI."""

from __future__ import annotations

import asyncio
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

import korringa as kg
from korringa import verify, viz_studio
from korringa.tui import builder


def _rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(a))), 1e-30))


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


def test_cli_binary_on_path() -> None:
    assert shutil.which("korringa") is not None
    proc = subprocess.run(["korringa", "version"], check=True, capture_output=True, text=True)
    assert "korringa" in proc.stdout.lower()


def test_job_scan_types_and_shapes_preserved() -> None:
    base = kg.StructureSpec.preset("Cu(111)", radius_A=4.0, depth_A=3.0, l_max=4)
    eng = kg.Engine(method="SingleScattering", device="CPU", precision="FP64")

    r_st, _ = kg.Job(
        name="st",
        sample=base,
        potential=kg.PotentialSpec.builtin(),
        probe=kg.ProbeSpec.stereographic(core_level="3p", energy_eV=150.0, theta_max_deg=60.0, n_theta=4, n_phi=6),
        engine=eng,
    ).run()
    assert r_st.scan_type == "stereographic"
    assert np.asarray(r_st.intensity).shape == (4, 6)

    r_en, _ = kg.Job(
        name="en",
        sample=base,
        potential=kg.PotentialSpec.builtin(),
        probe=kg.ProbeSpec.energy(core_level="3p", energies=(100.0, 140.0, 20.0), theta_deg=0.0, phi_deg=0.0),
        engine=eng,
    ).run()
    assert r_en.scan_type == "energy"
    assert np.asarray(r_en.intensity).shape == (3,)

    r_az, _ = kg.Job(
        name="az",
        sample=base,
        potential=kg.PotentialSpec.builtin(),
        probe=kg.ProbeSpec.azimuthal(core_level="3p", energy_eV=150.0, theta_deg=45.0, phi=(0.0, 90.0, 30.0)),
        engine=eng,
    ).run()
    assert r_az.scan_type == "azimuthal"
    assert np.asarray(r_az.intensity).shape == (4,)


def test_job_dsl_yaml_python_exec_and_cli(tmp_path: Path) -> None:
    sample = kg.StructureSpec.preset("Cu(111)", radius_A=4.2, depth_A=3.2, l_max=4)
    sample.domains_deg = (0.0, 120.0, 240.0)
    job = kg.Job(
        name="cu111_polar_dsl",
        sample=sample,
        potential=kg.PotentialSpec.taris(xc="hedin_lundqvist_complex", relativity="scalar", mt_rule="norman"),
        probe=kg.ProbeSpec.polar(
            core_level="3p",
            energy_eV=150.0,
            theta=(0.0, 60.0, 15.0),
            beamline=kg.FixedLinearPol(pol_theta_deg=90.0, pol_phi_deg=0.0),
        ),
        engine=kg.Engine(method="SingleScattering", device="CPU", precision="FP64"),
        capture=kg.Capture(hdf5=str(tmp_path / "cap.h5"), nomad=str(tmp_path / "cap_nomad.json")),
        preview_path=str(tmp_path / "preview.png"),
        bibtex_path=str(tmp_path / "refs.bib"),
    )

    # YAML round-trip
    yaml_path = job.save_yaml(tmp_path / "job.yaml")
    loaded = kg.Job.load(yaml_path)
    assert loaded.name == job.name
    assert loaded.sample.domains_deg == (0.0, 120.0, 240.0)
    assert loaded.potential.backend == "taris"

    # Executable Python script preserves domains_deg, hdf5, nomad, preview_path, bibtex_path AND RUNS!
    py_src = job.to_python()
    assert "domains_deg" in py_src and "hdf5=" in py_src and "nomad=" in py_src
    py_file = tmp_path / "run_generated.py"
    py_file.write_text(py_src, encoding="utf-8")
    proc_py = subprocess.run([sys.executable, str(py_file)], cwd=str(tmp_path), capture_output=True, text=True)
    assert proc_py.returncode == 0, proc_py.stderr
    assert (tmp_path / "preview.png").exists()
    assert (tmp_path / "refs.bib").exists()

    # Combined Korringa + Taris BibTeX
    bib = job.citations_bibtex()
    assert "@article{Korringa1947" in bib
    assert "@article{Norman1974" in bib
    assert "@article{KoellingHarmon1977" in bib

    # CLI execution directly via installed `korringa` binary
    out_json = tmp_path / "cli_out.json"
    proc = subprocess.run(
        ["korringa", "run", str(yaml_path), "--output", str(out_json), "--quiet"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_json.exists()


def test_job_physics_sensitivity_all_knobs() -> None:
    """Every DSL knob must genuinely change the physical simulation output (zero silent drops)."""
    base_sample = kg.StructureSpec.preset("Cu(111)", radius_A=4.2, depth_A=3.2, l_max=4)
    pr_pol = kg.ProbeSpec.polar(
        core_level="3p", energy_eV=150.0, theta=(0.0, 60.0, 15.0),
        beamline=kg.FixedLinearPol(pol_theta_deg=90.0, pol_phi_deg=0.0),
    )
    eng = kg.Engine(method="SingleScattering", device="CPU", precision="FP64")

    # 1. Beamline: FixedLinearPol vs UnpolarizedBeam
    r_lin, _ = kg.Job(name="lin", sample=base_sample, potential=kg.PotentialSpec.taris(), probe=pr_pol, engine=eng).run()
    r_unp, _ = kg.Job(
        name="unp", sample=base_sample, potential=kg.PotentialSpec.taris(),
        probe=kg.ProbeSpec.polar(core_level="3p", energy_eV=150.0, theta=(0.0, 60.0, 15.0), beamline=kg.UnpolarizedBeam(light_theta_deg=-55.0)),
        engine=eng,
    ).run()
    assert _rel_diff(r_lin.intensity, r_unp.intensity) > 1e-2

    # 2. Taris PotentialSpec: (HL, sr, norman) vs (XAlpha, nr, touching)
    r_xa, _ = kg.Job(
        name="xa", sample=base_sample,
        potential=kg.PotentialSpec.taris(xc="xalpha", relativity="nonrel", mt_rule="touching"),
        probe=pr_pol, engine=eng,
    ).run()
    assert _rel_diff(r_lin.intensity, r_xa.intensity) > 1e-2

    # 3. Builtin PotentialSpec knobs (previously diff = 0.0!)
    rb1, _ = kg.Job(
        name="b1", sample=base_sample,
        potential=kg.PotentialSpec.builtin(xc="hedin_lundqvist_complex", imfp_model="tpp2m", thermal_tmatrix=True, debye_k=200.0),
        probe=pr_pol, engine=eng,
    ).run()
    rb2, _ = kg.Job(
        name="b2", sample=base_sample,
        potential=kg.PotentialSpec.builtin(xc="xalpha", imfp_model="seah_dench", core_hole="zplus1", thermal_tmatrix=False, v0_ev=18.0, debye_k=800.0),
        probe=pr_pol, engine=eng,
    ).run()
    assert _rel_diff(rb1.intensity, rb2.intensity) > 1e-2

    # 4. Taris Debye T_D + thermal_tmatrix (previously diff = 0.0!)
    rt1, _ = kg.Job(name="t1", sample=base_sample, potential=kg.PotentialSpec.taris(debye_k=200.0, thermal_tmatrix=True), probe=pr_pol, engine=eng).run()
    rt2, _ = kg.Job(name="t2", sample=base_sample, potential=kg.PotentialSpec.taris(debye_k=800.0, thermal_tmatrix=False), probe=pr_pol, engine=eng).run()
    assert _rel_diff(rt1.intensity, rt2.intensity) > 1e-2

    # 5. domains_deg averaging
    s_1d = kg.StructureSpec.preset("Cu(111)", radius_A=4.2, depth_A=3.2, l_max=4)
    s_2d = kg.StructureSpec.preset("Cu(111)", radius_A=4.2, depth_A=3.2, l_max=4)
    s_2d.domains_deg = (0.0, 37.0)
    pr_az = kg.ProbeSpec.azimuthal(core_level="3p", energy_eV=150.0, theta_deg=45.0, phi=(0.0, 90.0, 15.0), beamline=kg.FixedLinearPol(pol_theta_deg=90.0))
    r_1dom, _ = kg.Job(name="d1", sample=s_1d, potential=kg.PotentialSpec.taris(), probe=pr_az, engine=eng).run()
    r_2dom, _ = kg.Job(name="d2", sample=s_2d, potential=kg.PotentialSpec.taris(), probe=pr_az, engine=eng).run()
    assert _rel_diff(r_1dom.intensity, r_2dom.intensity) > 1e-2

    # 6. ModOp adsorbate with absorber_on_adsorbate=True moves emitter to 'O' (previously stayed 'Cu'!)
    cl_ads = (
        kg.StructureSpec.preset("Cu(111)", radius_A=4.2, depth_A=3.2, l_max=4, core_level="1s")
        .add_adsorbate("O", site="ontop", height_angstrom=1.9, absorber_on_adsorbate=True)
        .build()
    )
    assert cl_ads.symbols[cl_ads.emitter_index] == "O"

    # 7. TUIState keeps debye_K distinct from temperature_K
    st = builder.TUIState(temperature_K=100.0, debye_K=450.0)
    assert builder.state_to_job(st).potential.debye_k == 450.0


def test_unified_tui_stereogram_modops_and_fair_exports(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from korringa.tui.app import KorringaTUIApp

    init_state = builder.TUIState(
        preset="Cu(111)",
        radius_A=4.0,
        depth_A=3.0,
        l_max=4,
        scan_type="stereographic",
        theta_max_deg=60.0,
        n_theta=4,
        n_phi=6,
        solver_method="single_scattering",
        device="cpu",
        precision="fp64",
        potential_backend="builtin",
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

            # Run real stereographic scan & confirm Tab 4 renders live stereo canvas!
            app.action_run_sim()
            for _ in range(80):
                if app.last_result is not None:
                    break
                await pilot.pause(0.05)
            assert app.last_result is not None
            assert app.last_result.scan_type == "stereographic"
            app.action_tab_4()
            await pilot.pause(0.2)
            assert app.query_one("#stereo-canvas").has_class("visible")

            # Export YAML, BibTeX, HDF5, NOMAD, and Studio PNG on Tab 5
            app.action_tab_5()
            await pilot.pause(0.15)
            for bid in ("#exp-yaml", "#exp-bib", "#exp-hdf5", "#exp-nomad", "#exp-studio-png"):
                app.query_one(bid).press()
            await pilot.pause(0.6)

            assert (tmp_path / "job.yaml").exists()
            assert (tmp_path / "refs.bib").exists()
            assert (tmp_path / "result.h5").exists()
            assert (tmp_path / "nomad_archive.json").exists()
            assert (tmp_path / "cluster_studio.png").exists()
            await pilot.press("q")

    asyncio.run(_run())
