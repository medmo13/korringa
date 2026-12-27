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
        probe=kg.ProbeSpec.stereographic(
            core_level="3p", energy_eV=150.0, theta_max_deg=60.0, n_theta=4, n_phi=6
        ),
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
    proc_py = subprocess.run(
        [sys.executable, str(py_file)], cwd=str(tmp_path), capture_output=True, text=True
    )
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
        core_level="3p",
        energy_eV=150.0,
        theta=(0.0, 60.0, 15.0),
        beamline=kg.FixedLinearPol(pol_theta_deg=90.0, pol_phi_deg=0.0),
    )
    eng = kg.Engine(method="SingleScattering", device="CPU", precision="FP64")

    # 1. Beamline: FixedLinearPol vs UnpolarizedBeam
    r_lin, _ = kg.Job(
        name="lin", sample=base_sample, potential=kg.PotentialSpec.taris(), probe=pr_pol, engine=eng
    ).run()
    r_unp, _ = kg.Job(
        name="unp",
        sample=base_sample,
        potential=kg.PotentialSpec.taris(),
        probe=kg.ProbeSpec.polar(
            core_level="3p",
            energy_eV=150.0,
            theta=(0.0, 60.0, 15.0),
            beamline=kg.UnpolarizedBeam(light_theta_deg=-55.0),
        ),
        engine=eng,
    ).run()
    assert _rel_diff(r_lin.intensity, r_unp.intensity) > 1e-2

    # 2. Taris PotentialSpec: (HL, sr, norman) vs (XAlpha, nr, touching)
    r_xa, _ = kg.Job(
        name="xa",
        sample=base_sample,
        potential=kg.PotentialSpec.taris(xc="xalpha", relativity="nonrel", mt_rule="touching"),
        probe=pr_pol,
        engine=eng,
    ).run()
    assert _rel_diff(r_lin.intensity, r_xa.intensity) > 1e-2

    # 3. Builtin PotentialSpec knobs (previously diff = 0.0!)
    rb1, _ = kg.Job(
        name="b1",
        sample=base_sample,
        potential=kg.PotentialSpec.builtin(
            xc="hedin_lundqvist_complex", imfp_model="tpp2m", thermal_tmatrix=True, debye_k=200.0
        ),
        probe=pr_pol,
        engine=eng,
    ).run()
    rb2, _ = kg.Job(
        name="b2",
        sample=base_sample,
        potential=kg.PotentialSpec.builtin(
            xc="xalpha",
            imfp_model="seah_dench",
            core_hole="zplus1",
            thermal_tmatrix=False,
            v0_ev=18.0,
            debye_k=800.0,
        ),
        probe=pr_pol,
        engine=eng,
    ).run()
    assert _rel_diff(rb1.intensity, rb2.intensity) > 1e-2

    # 4. Taris Debye T_D + thermal_tmatrix (previously diff = 0.0!)
    rt1, _ = kg.Job(
        name="t1",
        sample=base_sample,
        potential=kg.PotentialSpec.taris(debye_k=200.0, thermal_tmatrix=True),
        probe=pr_pol,
        engine=eng,
    ).run()
    rt2, _ = kg.Job(
        name="t2",
        sample=base_sample,
        potential=kg.PotentialSpec.taris(debye_k=800.0, thermal_tmatrix=False),
        probe=pr_pol,
        engine=eng,
    ).run()
    assert _rel_diff(rt1.intensity, rt2.intensity) > 1e-2

    # 5. domains_deg averaging
    s_1d = kg.StructureSpec.preset("Cu(111)", radius_A=4.2, depth_A=3.2, l_max=4)
    s_2d = kg.StructureSpec.preset("Cu(111)", radius_A=4.2, depth_A=3.2, l_max=4)
    s_2d.domains_deg = (0.0, 37.0)
    pr_az = kg.ProbeSpec.azimuthal(
        core_level="3p",
        energy_eV=150.0,
        theta_deg=45.0,
        phi=(0.0, 90.0, 15.0),
        beamline=kg.FixedLinearPol(pol_theta_deg=90.0),
    )
    r_1dom, _ = kg.Job(
        name="d1", sample=s_1d, potential=kg.PotentialSpec.taris(), probe=pr_az, engine=eng
    ).run()
    r_2dom, _ = kg.Job(
        name="d2", sample=s_2d, potential=kg.PotentialSpec.taris(), probe=pr_az, engine=eng
    ).run()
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


def test_audit_regressions_all_4_groups(tmp_path: Path) -> None:
    """Regression suite covering every verified finding from the 4-agent audit."""
    # 1. Top-level exports work & stay import-pure
    assert hasattr(kg, "viz_studio") and hasattr(kg, "render_cluster_figure")
    assert hasattr(kg, "save_result_hdf5") and hasattr(kg, "build_nomad_archive")

    # 2. CLI --version, template --yaml, and lowercase --method override
    assert (
        subprocess.run(["korringa", "--version"], check=True, capture_output=True, text=True).returncode == 0
    )
    tpl_y = tmp_path / "tpl.yaml"
    subprocess.run(["korringa", "template", "--yaml", "-o", str(tpl_y)], check=True)
    assert kg.Job.load(tpl_y).sample.name == "Cu(111)"
    out_cli = tmp_path / "cli_lower.json"
    j_fast = kg.Job(
        name="cli_fast",
        sample=kg.StructureSpec.preset("Cu(111)", radius_A=4.0, depth_A=3.0, l_max=4),
        potential=kg.PotentialSpec.builtin(),
        probe=kg.ProbeSpec.polar(theta=(0.0, 30.0, 15.0)),
    )
    jf_y = j_fast.save_yaml(tmp_path / "jf.yaml")
    proc = subprocess.run(
        [
            "korringa",
            "run",
            str(jf_y),
            "--method",
            "single_scattering",
            "--device",
            "cpu",
            "-o",
            str(out_cli),
            "-q",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_cli.exists()

    # 3. optical theorem inequality sign: absorptive passes, amplifying fails
    from korringa.workflow import audit_optical_theorem

    dl_abs = np.array([0.4 + 0.15j, -0.2 + 0.05j])
    t_abs = np.exp(1j * dl_abs) * np.sin(dl_abs)
    assert audit_optical_theorem(t_abs) == 0.0
    dl_amp = np.array([0.4 - 0.15j])
    t_amp = np.exp(1j * dl_amp) * np.sin(dl_amp)
    assert audit_optical_theorem(t_amp) > 1e-3

    # 4. Job.from_experiment_spec uses debye_overrides (NOT temperature_K!)
    es = verify.ExperimentSpec(
        name="debye_test",
        doi="10.0000/d",
        source_file="d",
        reference_code="EDAC",
        core_level="1s",
        V0_eV=10.0,
        temperature_K=77.0,
        beamline=kg.UnpolarizedBeam(light_theta_deg=-55.0),
        debye_overrides=(("C", 450.0), ("O", 550.0)),
    )
    j_es = kg.Job.from_experiment_spec(
        es,
        kg.StructureSpec.preset("Cu(111)", radius_A=4.0, depth_A=3.0, l_max=4),
        kg.ProbeSpec.polar(theta=(0.0, 30.0, 15.0)),
    )
    assert abs(j_es.potential.debye_k - 500.0) < 1e-6

    # 5. Capture(tmatrix=True, amplitudes=True) captures real tmatrix & detector_amps
    j_cap = kg.Job(
        name="cap_real",
        sample=kg.StructureSpec.preset("Cu(111)", radius_A=4.0, depth_A=3.0, l_max=4),
        potential=kg.PotentialSpec.taris(),
        probe=kg.ProbeSpec.polar(theta=(0.0, 30.0, 15.0)),
        engine=kg.Engine(method="SingleScattering", device="CPU", precision="FP64"),
        capture=kg.Capture(tmatrix=True, phase_shifts=True, amplitudes=True),
    )
    r_cap, rep_cap = j_cap.run()
    assert "tmatrix" in r_cap.captured and "detector_amps" in r_cap.captured
    assert rep_cap.scattering.n_prototypes >= 1
    assert rep_cap.scattering.optical_theorem_max_violation is not None
    assert 0.0 <= rep_cap.scattering.optical_theorem_max_violation < 0.1

    # 6. verify_cluster handles z_surf=None, Z=0 empty spheres, 1-atom min_ratio=n/a, NaN panel audit
    cl_1 = kg.Cluster(np.array([[0.0, 0.0, 0.0]]), ["Cu"], emitter_index=0, l_max=4, z_surf=1.0)
    vc_1 = verify.verify_cluster(cl_1, allow_above_surface=True)
    assert "min_ratio=n/a" in vc_1.summary()
    cl_es = kg.Cluster(
        np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.25, 0.0, 0.0]]),
        ["Cu", "Cu", "X"],
        emitter_index=0,
        l_max=4,
        z_surf=1.5,
    )
    vc_es = verify.verify_cluster(cl_es, allow_above_surface=True)
    assert vc_es.certificate.emitter_cn == 1  # excludes Z=0 empty sphere!
    vc_es.render_preview(tmp_path / "es_studio.png", backend="studio", dpi=100)
    assert (tmp_path / "es_studio.png").exists()
    assert verify.audit_panel_metrics("nan_panel", float("nan")).status == "UNRESOLVED"

    # 7. render_stereographic_rgb supports 1D+1D+2D, transposed meshgrid, and NaN cluster safety
    th1 = np.linspace(10.0, 70.0, 8)
    ph1 = np.linspace(0.0, 120.0, 10)
    vals2 = np.cos(np.radians(th1))[:, None] * (1.0 + 0.3 * np.cos(3.0 * np.radians(ph1))[None, :])
    rgb_1d2d = kg.viz.render_stereographic_rgb(th1, ph1, vals2, size=80)
    assert rgb_1d2d.shape == (80, 80, 3)
    th_xy, ph_xy = np.meshgrid(th1, np.linspace(0.0, 355.0, 12), indexing="xy")
    vals_xy = np.cos(np.radians(th_xy)) * (1.0 + 0.3 * np.cos(3.0 * np.radians(ph_xy)))
    rgb_xy = kg.viz.render_stereographic_rgb(th_xy, ph_xy, vals_xy, size=80)
    assert rgb_xy.shape == (80, 80, 3) and rgb_xy.std() > 5.0
    rgb_nan = kg.viz.render_cluster_rgb(
        {"positions": [[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0]], "symbols": ["Cu", "Cu"]}, width=64, height=48
    )
    assert rgb_nan.shape == (48, 64, 3)

    # 8. Braille stereographic radial profile does not collapse theta to 0
    from korringa.tui import renderers

    th_g, ph_g = np.meshgrid(np.linspace(0.0, 60.0, 6), np.linspace(0.0, 300.0, 10), indexing="ij")
    res_mock = {
        "scan_type": "stereographic",
        "theta_deg": th_g.ravel(),
        "phi_deg": ph_g.ravel(),
        "intensity": np.ones((6, 10)),
    }
    bp = renderers.plot_result_braille(res_mock, cols=40, rows=8)
    assert "60" in bp.plain

    # 9. compute_taris_phase_preview reads real R_MT from mt.prototypes
    pv = builder.compute_taris_phase_preview(
        builder.TUIState(preset="Cu(111)", radius_A=4.2, depth_A=3.2, l_max=4)
    )
    assert "R_MT=[" in pv["mt_summary"]


def test_taris_vmt_and_prototypes_diagnostics() -> None:
    st = builder.TUIState(preset="Cu(111)", radius_A=4.0, depth_A=3.0, l_max=4)
    pv = builder.compute_taris_phase_preview(st)
    protos = pv["prototypes"]
    curves = pv["v_mt_curves"]
    assert len(protos) >= 1
    assert all(p["r_mt_A"] > 0.0 and p["count"] >= 0 for p in protos)
    assert len(curves) >= 1
    for _lbl, rr, vv in curves:
        assert rr.size > 0 and vv.size == rr.size
        assert np.all(np.isfinite(rr)) and np.all(np.isfinite(vv))


def test_taris_bo_empty_spheres_diagnostic() -> None:
    st = builder.TUIState(
        preset="Cu(111)",
        radius_A=4.0,
        depth_A=3.0,
        l_max=4,
        bo_max_es=4,
        bo_n_init=2,
        bo_n_iter=2,
    )
    cl_in = builder.build_cluster(st)
    new_cl, summary = builder.run_bo_empty_spheres(st, cl_in, max_es=4, n_init=2, n_iter=2)
    assert isinstance(new_cl, kg.Cluster)
    assert new_cl.n_atoms >= cl_in.n_atoms
    assert np.isfinite(summary["baseline_loss"])
    assert np.isfinite(summary["best_loss"])
    assert summary["evals"].size >= 1
    assert summary["best_so_far"].size == summary["evals"].size


def test_taris_mpse_pole_diagnostics() -> None:
    st = builder.TUIState(mpse_preset="Cu", mpse_n_poles=8)
    mp = builder.compute_mpse_pole_diagnostics(st)
    assert mp["material"] == "Cu"
    assert mp["omega_ev"].size == 8
    assert mp["weight"].size == 8
    assert 0.9 <= mp["f_sum_ratio"] <= 1.1
    assert np.all(np.isfinite(mp["re_sigma_ev"]))
    assert np.all(np.isfinite(mp["im_sigma_mag_ev"]))
    assert np.all(np.isfinite(mp["imfp_angstrom"]))


def test_taris_tui_app_removed_and_delegates() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    assert not (repo_root / "extern" / "taris" / "python" / "taris" / "tui" / "app.py").exists()
    from korringa.tui.app import KorringaTUIApp
    from taris.tui import TarisTUI, run_tui

    assert TarisTUI is KorringaTUIApp
    assert callable(run_tui)


def test_unified_tui_tab3_taris_diagnostics_pilot(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from textual.widgets import DataTable, Static
    from korringa.tui.app import KorringaTUIApp

    init_state = builder.TUIState(
        preset="Cu(111)",
        radius_A=4.0,
        depth_A=3.0,
        l_max=4,
        bo_max_es=2,
        bo_n_init=1,
        bo_n_iter=1,
        mpse_preset="Cu",
        mpse_n_poles=8,
        export_dir=str(tmp_path),
    )

    async def _run() -> None:
        app = KorringaTUIApp(initial_state=init_state)
        async with app.run_test(size=(136, 48)) as pilot:
            for _ in range(50):
                if app.cluster is not None:
                    break
                await pilot.pause(0.05)
            assert app.cluster is not None

            app.action_tab_3()
            await pilot.pause(0.15)
            app.query_one("#btn-phase-preview").press()
            app.query_one("#btn-mpse-poles").press()
            app.query_one("#btn-run-bo").press()

            for _ in range(240):
                pot_txt = str(app.query_one("#plot-pot", Static).render())
                mp_txt = str(app.query_one("#plot-mpse", Static).render())
                bo_txt = str(app.query_one("#plot-bo", Static).render())
                n_rows = app.query_one("#tbl-protos", DataTable).row_count
                if (
                    "Re V_MT(r)" in pot_txt
                    and n_rows >= 1
                    and "MPSE/GW Self-Energy" in mp_txt
                    and "BO Empty-Sphere" in bo_txt
                ):
                    break
                await pilot.pause(0.1)

            assert "Re V_MT(r)" in str(app.query_one("#plot-pot", Static).render())
            assert app.query_one("#tbl-protos", DataTable).row_count >= 1
            assert "MPSE/GW Self-Energy" in str(app.query_one("#plot-mpse", Static).render())
            assert "BO Empty-Sphere" in str(app.query_one("#plot-bo", Static).render())
            assert not app.query_one("#error-banner").has_class("visible")
            await pilot.press("q")

    asyncio.run(_run())
