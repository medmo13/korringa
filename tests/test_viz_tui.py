"""Unit and headless Textual Pilot tests for ``korringa.viz`` and ``korringa.tui``."""

from __future__ import annotations

import asyncio
import importlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import zlib

import numpy as np
import pytest

import korringa
from korringa import viz
from korringa.tui import builder

pytest.importorskip("rich")
from korringa.tui import renderers


def test_core_modules_do_not_import_textual_or_matplotlib() -> None:
    """Ensure core viz, builder, and renderers stay strictly free of textual & matplotlib."""
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[1] / 'python')!r}); "
        "import korringa.viz, korringa.tui.builder, korringa.tui.renderers; "
        "assert 'textual' not in sys.modules, 'textual leaked!'; "
        "assert 'matplotlib' not in sys.modules, 'matplotlib leaked!'; "
        "print('clean')"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert proc.stdout.strip() == "clean"


def test_render_cluster_rgb_shading_emitter_and_bonds() -> None:
    cl = korringa.cu_111(radius=4.5, depth=3.5, l_max=4)
    img_full = viz.render_cluster_rgb(
        cl, width=160, height=120, elev_deg=22.0, azim_deg=35.0, show_emitter=True, show_bonds=True
    )
    assert img_full.shape == (120, 160, 3)
    assert img_full.dtype == np.uint8
    assert img_full.std() > 10.0

    # Emitter highlight visibly changes pixels
    img_no_em = viz.render_cluster_rgb(
        cl, width=160, height=120, elev_deg=22.0, azim_deg=35.0, show_emitter=False, show_bonds=True
    )
    assert not np.array_equal(img_full, img_no_em)

    # Bond toggle visibly changes pixels
    img_no_bonds = viz.render_cluster_rgb(
        cl, width=160, height=120, elev_deg=22.0, azim_deg=35.0, show_emitter=True, show_bonds=False
    )
    assert not np.array_equal(img_full, img_no_bonds)

    # Camera rotation changes projection
    img_rot = viz.render_cluster_rgb(
        cl, width=160, height=120, elev_deg=70.0, azim_deg=125.0, show_emitter=True, show_bonds=True
    )
    assert not np.array_equal(img_full, img_rot)

    # Empty cluster edge case returns valid RGB array
    img_empty = viz.render_cluster_rgb(
        {"positions": [], "symbols": []}, width=32, height=24, background=(10, 20, 30)
    )
    assert img_empty.shape == (24, 32, 3)
    assert tuple(img_empty[0, 0]) == (10, 20, 30)


def test_render_cluster_vesta_polyhedra_and_panel(tmp_path: Path) -> None:
    import math
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from korringa import viz_studio

    # Build a single MoS6 trigonal prism around origin
    a = 3.16
    z_s = 1.59
    r_xy = a / math.sqrt(3.0)
    pos = [[0.0, 0.0, 0.0]]
    syms = ["Mo"]
    zs = [42]
    for z_sign in (-1.0, 1.0):
        for k in range(3):
            ang = math.radians(120.0 * k)
            pos.append([r_xy * math.cos(ang), r_xy * math.sin(ang), z_sign * z_s])
            syms.append("S")
            zs.append(16)
    cl = {"positions": np.array(pos), "symbols": syms, "z_atomic": np.array(zs), "emitter_index": 0}

    rgb_vesta = viz.render_cluster_rgb(
        cl, width=160, height=120, style="vesta", supersample=2, show_bonds=True, show_polyhedra=False
    )
    assert rgb_vesta.shape == (120, 160, 3)
    assert rgb_vesta.dtype == np.uint8
    assert tuple(rgb_vesta[0, 0]) == (255, 255, 255)

    rgb_poly = viz.render_cluster_rgb(
        cl,
        width=160,
        height=120,
        style="vesta",
        supersample=2,
        show_bonds=True,
        show_polyhedra=True,
        polyhedra_centers=["Mo"],
        polyhedra_alpha=0.30,
    )
    assert rgb_poly.shape == (120, 160, 3)
    assert not np.array_equal(rgb_vesta, rgb_poly)

    # Locked camera framing produces identical frame metadata
    c, hy, px_a = viz.compute_camera_frame(
        cl, width=160, height=120, style="vesta", center=[0.0, 0.0, 0.0], half_extent=3.2
    )
    assert np.allclose(c, 0.0)
    assert math.isclose(hy, 3.2)
    assert px_a > 0.0

    # VESTA panel helper + shaded 2D ball helper render cleanly without error
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.0, 3.0))
    info = viz_studio.render_vesta_panel(
        ax1,
        cl,
        width=180,
        height=140,
        supersample=2,
        show_polyhedra=True,
        polyhedra_centers=["Mo"],
        title="MoS6",
    )
    assert info["half_extent"] > 0.0
    viz_studio.draw_vesta_ball_2d(ax2, 0.0, 0.0, 0.4, "Mo", z_atomic=42, is_emitter=True)
    ax2.set_xlim(-1.0, 1.0)
    ax2.set_ylim(-1.0, 1.0)
    ax2.set_aspect("equal")
    out_png = tmp_path / "vesta_panel_test.png"
    fig.savefig(out_png, dpi=100)
    plt.close(fig)
    assert out_png.exists() and out_png.stat().st_size > 1000


def test_render_stereographic_rgb_2d_1d_and_nans() -> None:
    th1 = np.linspace(0.0, 70.0, 10)
    ph1 = np.linspace(0.0, 355.0, 16)
    th2, ph2 = np.meshgrid(th1, ph1, indexing="ij")
    vals = np.cos(np.radians(th2)) * (1.0 + 0.5 * np.cos(3.0 * np.radians(ph2)))
    vals[2:4, 4:7] = np.nan
    vals[0, 0] = np.inf

    rgb = viz.render_stereographic_rgb(th2, ph2, vals, size=120, colormap="inferno", normalize=True)
    assert rgb.shape == (120, 120, 3)
    assert rgb.dtype == np.uint8
    assert rgb.std() > 8.0

    # Different colormap produces distinct output
    rgb_vir = viz.render_stereographic_rgb(th2, ph2, vals, size=120, colormap="viridis", normalize=True)
    assert not np.array_equal(rgb, rgb_vir)

    # Scattered 1D input works cleanly
    rgb_1d = viz.render_stereographic_rgb(th2.ravel(), ph2.ravel(), vals.ravel(), size=80, colormap="plasma")
    assert rgb_1d.shape == (80, 80, 3)

    # All-NaN and constant arrays do not raise or produce invalid values
    rgb_all_nan = viz.render_stereographic_rgb(th2, ph2, np.full_like(vals, np.nan), size=64)
    assert rgb_all_nan.shape == (64, 64, 3)
    rgb_const = viz.render_stereographic_rgb(th2, ph2, np.full_like(vals, 42.0), size=64)
    assert rgb_const.shape == (64, 64, 3)


def test_save_png_valid_signature_and_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(29, 37, 3), dtype=np.uint8)
    out_path = viz.save_png(arr, tmp_path / "nested" / "test.png")
    assert out_path.exists()

    data = out_path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"

    # Parse chunks and verify exact IHDR + zlib IDAT pixel round-trip
    pos = 8
    chunks: dict[bytes, bytes] = {}
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        tag = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        chunks[tag] = chunks.get(tag, b"") + payload
        pos += 12 + length

    w, h, bit_depth, color_type, comp, flt, interlace = struct.unpack(">IIBBBBB", chunks[b"IHDR"])
    assert (w, h, bit_depth, color_type, comp, flt, interlace) == (37, 29, 8, 2, 0, 0, 0)
    raw = zlib.decompress(chunks[b"IDAT"])
    recon = np.frombuffer(raw, dtype=np.uint8).reshape(h, 1 + w * 3)[:, 1:].reshape(h, w, 3)
    np.testing.assert_array_equal(recon, arr)


def test_builder_presets_custom_json_vram_and_script(tmp_path: Path) -> None:
    for preset in ("Cu(111)", "Ag(111)", "MgO(001)"):
        st = builder.TUIState(preset=preset, radius_A=4.6, depth_A=3.5, l_max=4)
        cl = builder.build_cluster(st)
        assert cl.n_atoms > 0
        est = builder.estimate_vram_and_memory(cl, st)
        assert est["vram_total_mib"] >= 100.0
        assert est["n_atoms"] == cl.n_atoms
        assert est["status"] in ("ok", "warning", "exceeds")
        script = builder.generate_reproducible_script(st)
        compile(script, f"<{preset}>", "exec")

    # Verify custom JSON cluster loading
    cu = korringa.cu_111(radius=4.0, depth=3.0, l_max=4)
    json_path = tmp_path / "custom_cluster.json"
    json_path.write_text(
        json.dumps(cu.as_dict(), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    )
    st_custom = builder.TUIState(preset="Custom JSON/Cluster", custom_path=str(json_path))
    cl_custom = builder.build_cluster(st_custom)
    assert cl_custom.n_atoms == cu.n_atoms
    compile(builder.generate_reproducible_script(st_custom), "<custom>", "exec")

    # Verify script compiles for all scan types
    for scan in builder.SCAN_TYPES:
        st_scan = builder.TUIState(
            scan_type=scan, solver_method="single_scattering", device="cpu", precision="fp64"
        )
        compile(builder.generate_reproducible_script(st_scan), f"<{scan}>", "exec")

    # Huge cluster triggers VRAM warning/exceeds against RTX A500 budget
    st_big = builder.TUIState(
        preset="Cu(111)", radius_A=12.0, l_max=16, solver_method="dense_lu", precision="fp64", device="cuda"
    )
    est_big = builder.estimate_vram_and_memory(None, st_big)
    assert est_big["vram_total_mib"] > 0.0
    assert est_big["status"] in ("warning", "exceeds")
    assert est_big["fits_vram"] is False


def test_builder_run_and_load_result_files(tmp_path: Path) -> None:
    st = builder.TUIState(
        preset="Cu(111)",
        radius_A=4.2,
        depth_A=3.2,
        l_max=4,
        scan_type="polar",
        solver_method="single_scattering",
        device="cpu",
        precision="fp64",
        energy_eV=150.0,
        theta_min_deg=0.0,
        theta_max_deg=60.0,
        theta_step_deg=15.0,
    )
    cl, res, wall_s = builder.run_simulation(st)
    assert cl.n_atoms > 0
    assert wall_s >= 0.0
    assert res.intensity.size == 5

    for ext in ("json", "npz", "csv"):
        out_p = tmp_path / f"scan.{ext}"
        res.save(out_p)
        loaded = builder.load_result_file(out_p)
        assert loaded["intensity"].size == 5
        assert np.all(np.isfinite(loaded["intensity"]))


def test_renderers_halfblock_and_braille() -> None:
    cl = korringa.cu_111(radius=4.2, depth=3.2, l_max=4)
    rgb = viz.render_cluster_rgb(cl, width=96, height=72)
    hb = renderers.rgb_to_halfblock(rgb, cols=32, rows=12, auto_crop=True)
    assert "▀" in hb.plain
    assert len(hb.plain.splitlines()) == 12

    ansi = renderers.rgb_to_ansi_halfblock(rgb, cols=20, rows=8)
    assert "\x1b[38;2;" in ansi and "▀" in ansi

    # Invalid image returns clean fallback
    assert "no image" in renderers.rgb_to_halfblock(np.zeros((2, 2)), cols=10, rows=4).plain

    # Braille plot multi-curve + edge cases
    x = np.linspace(0.0, 60.0, 25)
    y = np.sin(np.radians(x))
    y_nan = y.copy()
    y_nan[5] = np.nan
    bp = renderers.braille_plot(
        [("sin", x, y_nan, "#38bdf8"), ("flat", x, np.ones_like(x), "#f59e0b")],
        cols=36,
        rows=8,
        title="Test Plot",
        xlabel="θ (deg)",
        ylabel="I",
    )
    txt = bp.plain
    assert any(0x2800 <= ord(ch) <= 0x28FF for ch in txt)
    assert "Test Plot" in txt

    bp_empty = renderers.braille_plot([], cols=20, rows=6)
    assert "no finite data" in bp_empty.plain

    bp_one = renderers.braille_plot([("pt", np.array([1.0]), np.array([2.0]), "#38bdf8")], cols=20, rows=6)
    assert any(0x2800 <= ord(ch) <= 0x28FF for ch in bp_one.plain)


def test_missing_textual_graceful_fallback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "textual", None)
    import korringa.tui.app as app_mod

    reloaded = importlib.reload(app_mod)
    try:
        rc = reloaded.launch_tui()
        assert rc == 1
        err = capsys.readouterr().err
        assert "korringa[tui]" in err
    finally:
        monkeypatch.undo()
        importlib.reload(app_mod)


def test_textual_pilot_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from textual.widgets import TabbedContent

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
        energy_eV=150.0,
        theta_min_deg=0.0,
        theta_max_deg=60.0,
        theta_step_deg=15.0,
        export_dir=str(tmp_path),
    )

    async def _exercise() -> None:
        app = KorringaTUIApp(initial_state=init_state)
        async with app.run_test(size=(136, 44)) as pilot:
            await pilot.pause(0.2)
            # Wait for initial cluster build worker
            for _ in range(50):
                if app.cluster is not None:
                    break
                await pilot.pause(0.05)
            assert app.cluster is not None

            tabs = app.query_one("#tabs", TabbedContent)
            for key, expected in (
                ("2", "tab-cluster"),
                ("3", "tab-telemetry"),
                ("4", "tab-plot"),
                ("5", "tab-export"),
                ("1", "tab-setup"),
            ):
                await pilot.press(key)
                await pilot.pause(0.05)
                assert tabs.active == expected

            # Trigger fast single-scattering run via 'r'
            await pilot.press("r")
            for _ in range(80):
                if app.last_result is not None:
                    break
                await pilot.pause(0.05)
            assert app.last_result is not None
            assert app.last_result.intensity.size == 5

            # Export reproducible script via 'e'
            await pilot.press("e")
            await pilot.pause(0.1)
            exported_py = tmp_path / "run_korringa.py"
            assert exported_py.exists()
            compile(exported_py.read_text(encoding="utf-8"), str(exported_py), "exec")

            # Clean quit via 'q'
            await pilot.press("q")
            await pilot.pause(0.05)

    asyncio.run(_exercise())


def test_render_cluster_vesta_atom_colors() -> None:
    cl = korringa.cu_111(radius=4.2, depth=3.2, l_max=4)
    rgb_default = viz.render_cluster_rgb(cl, width=96, height=72, style="vesta")
    custom = np.tile(np.array([[0.12, 0.38, 0.88]], dtype=np.float64), (cl.n_atoms, 1))
    rgb_custom = viz.render_cluster_rgb(cl, width=96, height=72, style="vesta", atom_colors=custom)
    assert rgb_custom.shape == (72, 96, 3)
    assert rgb_custom.dtype == np.uint8
    assert np.isfinite(rgb_custom).all()
    assert not np.array_equal(rgb_custom, rgb_default)
    with pytest.raises(ValueError, match="atom_colors"):
        viz.render_cluster_rgb(cl, width=48, height=36, style="vesta", atom_colors=np.zeros((1, 3)))
