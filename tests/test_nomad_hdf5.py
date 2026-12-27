"""Tests for `korringa.io.hdf5` and `korringa.io.nomad` (Phase 2 Wave 2A)."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pytest

import korringa
from korringa import Cluster, KorringaConfig, SimulationResult
from korringa.io import (
    HDF5_SCHEMA_VERSION,
    NOMAD_SCHEMA_FILENAME,
    NOMAD_SCHEMA_VERSION,
    KorringaNomadParser,
    build_nomad_archive,
    bundle_nomad_zip,
    generate_nomad_schema_yaml,
    is_hdf5_available,
    load_result_hdf5,
    save_result_hdf5,
    upload_nomad_bundle,
)


def _sample_cluster() -> Cluster:
    return Cluster(
        positions=np.array([[0.0, 0.0, 0.0], [1.8, 1.8, 0.0], [0.0, 1.8, 1.8]], dtype=np.float64),
        symbols=["Cu", "Cu", "Cu"],
        emitter_index=0,
        l_max=6,
        V0_eV=12.5,
        temperature_K=300.0,
        debye_temp_K=343.0,
        metadata={"t_convention": "korringa_neg_sin", "source": "unit_test"},
    )


def _sample_config() -> KorringaConfig:
    cfg = KorringaConfig()
    cfg.potential.xc_model = "hedin_lundqvist_complex"
    cfg.propagator.mode = "shell_gemm"
    cfg.propagator.precision = "mixed"
    cfg.solver.method = "fgmres_p3_ord2"
    cfg.solver.formulation = "reciprocity"
    cfg.solver.device = "cpu"
    cfg.post.barrier_model = "sharp_snell"
    cfg.metadata["t_convention"] = "korringa_neg_sin"
    return cfg


def _sample_result(*, with_nan: bool = False) -> SimulationResult:
    energies = np.array([100.0, 150.0, 200.0], dtype=np.float64)
    theta = np.array([0.0, 15.0, 30.0, 45.0], dtype=np.float64)
    phi = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    intensity = np.array(
        [
            [1.0, 1.2, 0.9, 1.1],
            [1.1, 1.3, 0.85, 1.05],
            [0.95, 1.15, 0.92, 1.08],
        ],
        dtype=np.float64,
    )
    i0 = np.full_like(intensity, 1.0)
    if with_nan:
        intensity[0, 1] = np.nan
        i0[1, 2] = np.inf
    per_em = np.stack([intensity * 0.6, intensity * 0.4], axis=0)
    det_amps = intensity.astype(np.complex128)
    det_amps.imag = 0.25 * i0
    timings = [
        {
            "total_ms": 12.5,
            "solve_ms": 7.0,
            "propagator_build_ms": 3.0,
            "fmm_build_ms": 0.5,
            "preconditioner_ms": 1.0,
            "post_ms": 1.0,
            "host_rss_mib": 128.0,
            "gpu_vram_mib": 256.5,
            "iterations": 4,
            "device_used": "cpu",
            "precision_used": "mixed",
            "method_used": "fgmres_p3_ord2",
            "requested_method": "fgmres_p3_ord2",
            "propagator_used": "shell_gemm",
            "formulation_used": "reciprocity",
            "simd_isa_used": "avx2",
            "final_rel_residual": 1.2e-7,
            "estimated_spectral_radius": 0.42,
        }
    ]
    certs = [
        {
            "krylov_rel_residual": 1.2e-7,
            "lmax_truncation_bound": 1e-4,
            "fmm_multipole_bound": 0.0,
            "total_estimated_bound": 1.01e-4,
            "dof_compression_ratio": 1.5,
            "lmax_min_used": 4,
            "lmax_max_used": 6,
            "dwr_functional_bound": 2.5e-5,
        }
    ]
    meta = {
        "potential_source": "taris",
        "t_convention": "korringa_neg_sin",
        "taris_bundle": {
            "bundle_id": "cu_001_demo",
            "version": "0.1.7",
            "schema": "taris.nexus/v0.1.7",
            "sha256": "deadbeef" * 8,
            "t_convention": "korringa_neg_sin",
        },
    }
    return SimulationResult(
        scan_type="polar",
        energies_eV=energies,
        theta_deg=theta,
        phi_deg=phi,
        intensity=intensity,
        intensity_direct=i0,
        per_emitter_intensity=per_em,
        detector_amps=det_amps,
        certificates=certs,
        timings=timings,
        metadata=meta,
    )


def test_import_purity_numpy_only() -> None:
    """Fresh interpreter import of `korringa` and `korringa.io` must not pull optional deps."""
    python_root = str(Path(korringa.__file__).resolve().parent.parent)
    code = (
        "import sys; "
        f"sys.path.insert(0, {python_root!r}); "
        "before = set(sys.modules); "
        "import korringa; "
        "import korringa.io; "
        "avail = korringa.io.is_hdf5_available(); "
        # Python <=3.11 stdlib pathlib imports urllib.parse at module level;
        # verify no HTTP client or optional packages are loaded.
        "forbidden = ('h5py', 'yaml', 'requests', 'urllib.request', 'urllib.error'); "
        "loaded = [m for m in forbidden if m in sys.modules and m not in before]; "
        "assert not loaded, f'Unexpected imports: {loaded}'; "
        "assert isinstance(avail, bool)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"


def test_hdf5_round_trip_and_nexus_layout(tmp_path: Path) -> None:
    pytest.importorskip("h5py")
    import h5py

    res = _sample_result()
    cl = _sample_cluster()
    cfg = _sample_config()
    ml_desc = {
        "feature_names": ["cn_shell1", "d_nn1_A"],
        "feature_vector": [12.0, 2.556],
        "source": "taris",
    }

    h5_path = tmp_path / "run_001.h5"
    out = save_result_hdf5(
        res,
        h5_path,
        cluster=cl,
        config=cfg,
        metadata={"tag": "wave2a"},
        ml_descriptors=ml_desc,
        compression="gzip",
        compression_opts=4,
    )
    assert out == h5_path
    assert h5_path.is_file()

    # Check NeXus group layout and gzip compression directly.
    with h5py.File(h5_path, "r") as f:
        assert f.attrs["NX_class"] == "NXroot"
        assert f.attrs["schema_version"] == HDF5_SCHEMA_VERSION
        assert f.attrs["korringa_version"] == korringa.version()
        entry = f["entry"]
        for sub in ("instrument", "sample", "config", "results", "telemetry", "ml"):
            assert sub in entry, f"Missing NeXus group /entry/{sub}"
        assert entry["results"]["intensity"].compression == "gzip"
        assert entry["results"]["i0"].compression == "gzip"
        assert entry["results"]["chi"].compression == "gzip"
        assert entry["instrument"].attrs["t_convention"] == "korringa_neg_sin"

    loaded = load_result_hdf5(h5_path)
    assert loaded["schema_version"] == HDF5_SCHEMA_VERSION
    assert loaded["korringa_version"] == korringa.version()
    assert loaded["scan_type"] == "polar"
    np.testing.assert_allclose(loaded["energies_eV"], res.energies_eV)
    np.testing.assert_allclose(loaded["theta_deg"], res.theta_deg)
    np.testing.assert_allclose(loaded["phi_deg"], res.phi_deg)
    np.testing.assert_allclose(loaded["intensity"], res.intensity)
    np.testing.assert_allclose(loaded["i0"], res.intensity_direct)
    np.testing.assert_allclose(loaded["chi"], res.chi)
    np.testing.assert_allclose(loaded["per_emitter_intensity"], res.per_emitter_intensity)
    np.testing.assert_allclose(loaded["detector_amps"], res.detector_amps)
    assert loaded["timings"][0]["gpu_vram_mib"] == pytest.approx(256.5)
    assert loaded["telemetry"]["gpu_vram_mib"] == pytest.approx(256.5)
    assert loaded["config"]["solver"]["method"] == "fgmres_p3_ord2"
    assert json.loads(loaded["config_json"])["propagator"]["mode"] == "shell_gemm"
    assert loaded["cluster"]["symbols"] == ["Cu", "Cu", "Cu"]
    assert loaded["cluster"]["emitter_index"] == 0
    assert loaded["metadata"]["tag"] == "wave2a"
    assert loaded["metadata"]["taris_bundle"]["bundle_id"] == "cu_001_demo"
    assert loaded["ml_descriptors"]["feature_names"] == ["cn_shell1", "d_nn1_A"]
    np.testing.assert_allclose(loaded["ml_descriptors"]["feature_vector"], [12.0, 2.556])


def test_hdf5_atomic_write_leaves_no_temp_and_preserves_old(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("h5py")
    h5_path = tmp_path / "atomic.h5"
    res = _sample_result()
    save_result_hdf5(res, h5_path)
    orig_bytes = h5_path.read_bytes()

    # Overwrite succeeds cleanly with no leftover .tmp files.
    res2 = _sample_result()
    res2.intensity = res2.intensity * 2.0
    save_result_hdf5(res2, h5_path)
    assert [p.name for p in tmp_path.iterdir()] == ["atomic.h5"]
    loaded = load_result_hdf5(h5_path)
    np.testing.assert_allclose(loaded["intensity"], res2.intensity)
    assert h5_path.read_bytes() != orig_bytes

    # Simulate failure inside h5py.File write; existing file stays intact.
    import h5py

    good_bytes = h5_path.read_bytes()

    def _boom(*args, **kwargs):
        raise OSError("simulated disk full")

    monkeypatch.setattr(h5py, "File", _boom)
    with pytest.raises(OSError, match="simulated disk full"):
        save_result_hdf5(res, h5_path)

    assert h5_path.read_bytes() == good_bytes
    assert [p.name for p in tmp_path.iterdir()] == ["atomic.h5"]


def test_hdf5_missing_optional_graceful_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "h5py", None)
    assert is_hdf5_available() is False
    with pytest.raises(ImportError, match="h5py"):
        save_result_hdf5(_sample_result(), tmp_path / "nope.h5")
    with pytest.raises(ImportError, match="h5py"):
        load_result_hdf5(tmp_path / "nope.h5")


def test_nomad_schema_yaml_validity(tmp_path: Path) -> None:
    yaml = pytest.importorskip("yaml")
    out_file = tmp_path / NOMAD_SCHEMA_FILENAME
    text = generate_nomad_schema_yaml(out_file)
    assert out_file.read_text(encoding="utf-8") == text

    parsed = yaml.safe_load(text)
    sections = parsed["definitions"]["sections"]
    for name in (
        "KorringaCluster",
        "KorringaPotentialProvenance",
        "KorringaRunSettings",
        "KorringaScanData",
        "KorringaValidationMetrics",
        "KorringaTelemetry",
        "KorringaCalculation",
    ):
        assert name in sections, f"Missing schema section {name}"

    prov_q = sections["KorringaPotentialProvenance"]["quantities"]
    assert "taris_bundle_id" in prov_q
    assert "t_convention" in prov_q
    val_q = sections["KorringaValidationMetrics"]["quantities"]
    assert "pendry_rp" in val_q
    assert "RR" in val_q
    tel_q = sections["KorringaTelemetry"]["quantities"]
    assert "gpu_vram_mib" in tel_q
    assert "solve_ms" in tel_q


def test_build_nomad_archive_json_serializable() -> None:
    res = _sample_result(with_nan=True)
    cl = _sample_cluster()
    cfg = _sample_config()
    arc = build_nomad_archive(
        res,
        cluster=cl,
        config=cfg,
        metadata={"experiment": "Cu001_Cu2p"},
        r_factors={"pendry_rp": 0.14, "RR": 0.03, "r1": 0.08, "pearson_r": 0.97},
        entry_name="cu_001_test",
    )
    # Must be strict RFC 8259 JSON (no NaN/Infinity tokens).
    dumped = json.dumps(arc, allow_nan=False)
    reloaded = json.loads(dumped)
    d = reloaded["data"]
    assert d["schema_version"] == NOMAD_SCHEMA_VERSION
    assert d["entry_name"] == "cu_001_test"
    assert d["cluster"]["formula"] == "Cu3"
    assert d["cluster"]["emitter_index"] == 0
    assert d["potential_provenance"]["taris_bundle_id"] == "cu_001_demo"
    assert d["potential_provenance"]["t_convention"] == "korringa_neg_sin"
    assert d["settings"]["propagator_mode"] == "shell_gemm"
    assert d["settings"]["solver_method"] == "fgmres_p3_ord2"
    assert d["settings"]["barrier_model"] == "sharp_snell"
    assert d["validation"]["pendry_rp"] == pytest.approx(0.14)
    assert d["validation"]["RR"] == pytest.approx(0.03)
    assert d["telemetry"]["gpu_vram_mib"] == pytest.approx(256.5)
    assert d["telemetry"]["solve_ms"] == pytest.approx(7.0)


def test_nomad_parser_h5_npz_json(tmp_path: Path) -> None:
    pytest.importorskip("h5py")
    res = _sample_result()
    cl = _sample_cluster()
    cfg = _sample_config()

    h5_p = save_result_hdf5(res, tmp_path / "case_a.h5", cluster=cl, config=cfg)
    npz_p = res.to_npz(tmp_path / "case_b.npz")
    json_p = tmp_path / "case_c.json"
    res.to_json(json_p)

    wrapped_p = tmp_path / "case_d.json"
    wrapped_arc = build_nomad_archive(res, cluster=cl, config=cfg, entry_name="case_d")
    wrapped_p.write_text(json.dumps(wrapped_arc), encoding="utf-8")

    unrelated_p = tmp_path / "other.json"
    unrelated_p.write_text(json.dumps({"hello": "world"}), encoding="utf-8")
    txt_p = tmp_path / "notes.txt"
    txt_p.write_text("not a korringa file", encoding="utf-8")

    parser = KorringaNomadParser()
    assert parser.is_mainfile(h5_p) is True
    assert parser.is_mainfile(npz_p) is True
    assert parser.is_mainfile(json_p) is True
    assert parser.is_mainfile(wrapped_p) is True
    assert parser.is_mainfile(unrelated_p) is False
    assert parser.is_mainfile(txt_p) is False

    for p, expected_name in ((h5_p, "case_a"), (npz_p, "case_b"), (json_p, "case_c"), (wrapped_p, "case_d")):
        target: dict = {}
        parsed = parser.parse(p, archive=target)
        assert target == parsed
        assert parsed["data"]["schema_version"] == NOMAD_SCHEMA_VERSION
        assert parsed["data"]["entry_name"] == expected_name
        assert parsed["data"]["scan_data"]["energies_eV"] == [100.0, 150.0, 200.0]

    # Verify h5-parsed entry retains hdf5_file & cluster/config.
    h5_parsed = parser.parse(h5_p)
    assert h5_parsed["data"]["hdf5_file"] == "case_a.h5"
    assert h5_parsed["data"]["cluster"]["formula"] == "Cu3"


def test_bundle_nomad_zip_reproducible_and_sha256(tmp_path: Path) -> None:
    pytest.importorskip("h5py")
    res = _sample_result()
    h5_p = save_result_hdf5(res, tmp_path / "run_h5.h5", cluster=_sample_cluster(), config=_sample_config())
    npz_p = res.to_npz(tmp_path / "run_npz.npz")
    arc = build_nomad_archive(res, cluster=_sample_cluster(), config=_sample_config(), entry_name="run_mem")

    zip1 = tmp_path / "bundle1.zip"
    zip2 = tmp_path / "bundle2.zip"
    entries = {"run_h5": h5_p, "run_npz": npz_p, "run_mem": arc}
    bundle_nomad_zip(entries, zip1, include_schema=True, bundle_title="Wave 2A Bundle")
    bundle_nomad_zip(entries, zip2, include_schema=True, bundle_title="Wave 2A Bundle")

    # Byte-for-byte reproducible archive.
    assert zip1.read_bytes() == zip2.read_bytes()

    with zipfile.ZipFile(zip1, "r") as zf:
        names = set(zf.namelist())
        assert NOMAD_SCHEMA_FILENAME in names
        assert "manifest.json" in names
        assert "run_h5.archive.json" in names
        assert "run_h5.h5" in names
        assert "run_npz.archive.json" in names
        assert "run_npz.npz" in names
        assert "run_mem.archive.json" in names

        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["n_entries"] == 3
        assert manifest["include_schema"] is True
        assert set(manifest["sha256"].keys()) == names - {"manifest.json"}
        for fname, expected_sha in manifest["sha256"].items():
            actual_sha = hashlib.sha256(zf.read(fname)).hexdigest()
            assert actual_sha == expected_sha, f"SHA-256 mismatch for {fname}"

    zip_no_schema = tmp_path / "bundle_no_schema.zip"
    bundle_nomad_zip([("single", arc)], zip_no_schema, include_schema=False)
    with zipfile.ZipFile(zip_no_schema, "r") as zf:
        assert NOMAD_SCHEMA_FILENAME not in zf.namelist()
        assert "manifest.json" in zf.namelist()


def test_upload_nomad_bundle_dry_run_and_mocked_http(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arc = build_nomad_archive(_sample_result(), cluster=_sample_cluster(), entry_name="u1")
    zpath = bundle_nomad_zip({"u1": arc}, tmp_path / "upload.zip")

    # Dry-run without token works offline and never leaks anything.
    monkeypatch.delenv("NOMAD_API_TOKEN", raising=False)
    plan = upload_nomad_bundle(zpath, dry_run=True)
    assert plan["dry_run"] is True
    assert plan["token_configured"] is False
    assert plan["method"] == "POST"
    assert plan["sha256"] == hashlib.sha256(zpath.read_bytes()).hexdigest()

    # Dry-run with env token redacts it.
    secret = "super-secret-nomad-token-12345"
    monkeypatch.setenv("NOMAD_API_TOKEN", secret)
    plan_tok = upload_nomad_bundle(zpath, dry_run=True, publish=True)
    assert plan_tok["token_configured"] is True
    assert secret not in json.dumps(plan_tok)

    # Missing token on real upload raises ValueError.
    monkeypatch.delenv("NOMAD_API_TOKEN", raising=False)
    with pytest.raises(ValueError, match="NOMAD_API_TOKEN"):
        upload_nomad_bundle(zpath, dry_run=False)

    # Mock urllib.request.urlopen for POST upload + publish action.
    import urllib.request

    calls: list[dict] = []

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=60.0):
        calls.append(
            {
                "url": req.full_url,
                "method": req.get_method(),
                "auth": req.get_header("Authorization"),
                "data_len": len(req.data or b""),
                "timeout": timeout,
            }
        )
        if req.full_url.endswith("/action/publish"):
            return _FakeResp(json.dumps({"data": {"published": True}}).encode("utf-8"))
        return _FakeResp(
            json.dumps({"upload_id": "up_abc123", "data": {"process_status": "SUCCESS"}}).encode("utf-8")
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setenv("NOMAD_API_TOKEN", secret)
    resp = upload_nomad_bundle(
        zpath,
        api_url="https://example.invalid/api/v1",
        publish=True,
        dry_run=False,
        timeout=30,
        upload_name="korringa-test",
    )
    assert resp["dry_run"] is False
    assert resp["upload_id"] == "up_abc123"
    assert resp["published"] is True
    assert secret not in json.dumps(resp)
    assert len(calls) == 2
    assert calls[0]["method"] == "POST"
    assert calls[0]["url"] == "https://example.invalid/api/v1/uploads?upload_name=korringa-test"
    assert calls[0]["auth"] == f"Bearer {secret}"
    assert calls[0]["data_len"] == zpath.stat().st_size
    assert calls[1]["url"] == "https://example.invalid/api/v1/uploads/up_abc123/action/publish"
