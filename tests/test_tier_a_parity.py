"""Tier-A Cu/Ag/MgO parity archive validation, korringa self-consistency, Taris parity,
and cleanly-gated live external code parity tests (EDAC / MsSpec / MSCD v1.37).
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple
import unittest

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_DIR = _REPO_ROOT / "python"
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import korringa as kp
from korringa import io_legacy, metrics
from korringa.slab import tpp2m_imfp_A

_ARCHIVE_PATH = _REPO_ROOT / "benchmarks" / "tier_a_parity.json"
_FORBIDDEN_LEGACY = "".join(("velox", "ped"))

_TH_POLAR = np.arange(0.0, 69.0, 4.0, dtype=np.float64)
_PH_POLAR = np.zeros_like(_TH_POLAR)
_PH_AZIM = np.arange(0.0, 355.0, 10.0, dtype=np.float64)
_TH_AZIM = np.full_like(_PH_AZIM, 45.0)
_KE_EV = 150.0


def _assert_all_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            raise AssertionError(f"Non-finite number at {path}: {obj!r}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
        return
    if isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{idx}]")


def _tier_a_systems() -> List[Dict[str, Any]]:
    return [
        {
            "id": "cu_111_3p",
            "builder": lambda: kp.cu_111(
                radius=3.0, core_level="3p", emitter_depth_layers=1, l_max=6, temperature_K=0.0
            ),
            "core_level": "3p",
            "imfp_A": float(tpp2m_imfp_A(_KE_EV, material="Cu")),
        },
        {
            "id": "cu_111_3d",
            "builder": lambda: kp.cu_111(
                radius=3.0, core_level="3d", emitter_depth_layers=1, l_max=6, temperature_K=0.0
            ),
            "core_level": "3d",
            "imfp_A": float(tpp2m_imfp_A(_KE_EV, material="Cu")),
        },
        {
            "id": "ag_111_3d",
            "builder": lambda: kp.ag_111(
                radius=3.4, core_level="3d", emitter_depth_layers=1, l_max=6, temperature_K=0.0
            ),
            "core_level": "3d",
            "imfp_A": float(tpp2m_imfp_A(_KE_EV, material="Ag")),
        },
        {
            "id": "mgo_001_o1s",
            "builder": lambda: kp.mgo_001(
                radius=3.5,
                emitter_symbol="O",
                core_level="1s",
                emitter_depth_layers=1,
                l_max=6,
                temperature_K=0.0,
            ),
            "core_level": "1s",
            "imfp_A": float(tpp2m_imfp_A(_KE_EV, material="MgO")),
        },
    ]


def _find_taris_python() -> Optional[Path]:
    env_p = os.environ.get("TARIS_PYTHON")
    if env_p:
        p = Path(env_p)
        if p.is_dir():
            return p
    if importlib.util.find_spec("taris") is not None:
        return Path("")
    default_p = Path(__file__).resolve().parents[1] / "extern" / "taris" / "python"
    if default_p.is_dir():
        return default_p
    return None


def _find_edac_bin() -> Optional[Path]:
    for var in ("KORRINGA_EDAC_BIN", "PED_BENCH_EDAC_BIN"):
        val = os.environ.get(var)
        if val:
            p = Path(val)
            if p.is_file() and os.access(p, os.X_OK):
                return p
    default_p = Path(os.environ.get("KORRINGA_EDAC_BIN", ""))
    if default_p.is_file() and os.access(default_p, os.X_OK):
        return default_p
    found = shutil.which("edac")
    return Path(found) if found else None


def _find_msspec_src() -> Optional[Path]:
    if importlib.util.find_spec("ase") is None:
        return None
    for var in ("KORRINGA_MSSPEC_SRC", "PED_BENCH_MSSPEC_SRC"):
        val = os.environ.get(var)
        if val:
            p = Path(val)
            if (p / "msspec").is_dir():
                return p
    default_p = Path(os.environ.get("KORRINGA_MSSPEC_SRC", ""))
    if (default_p / "msspec").is_dir():
        return default_p
    if importlib.util.find_spec("msspec") is not None:
        return Path("")
    return None


def _find_mscd_paths() -> Optional[Tuple[Path, Path]]:
    bin_path: Optional[Path] = None
    for var in ("KORRINGA_MSCD_BIN", "PED_BENCH_MSCD_BIN"):
        val = os.environ.get(var)
        if val:
            p = Path(val)
            if p.is_file() and os.access(p, os.X_OK):
                bin_path = p
                break
    if bin_path is None:
        which_bin = shutil.which("mscd")
        if which_bin:
            bin_path = Path(which_bin)
    if bin_path is None:
        for dvar in ("KORRINGA_MSCD_DIR", "PED_BENCH_MSCD_DIR"):
            dval = os.environ.get(dvar)
            if dval:
                cand = Path(dval) / "build" / "mscd"
                if cand.is_file() and os.access(cand, os.X_OK):
                    bin_path = cand
                    break
    if bin_path is None:
        return None

    mscd_dir: Optional[Path] = None
    for dvar in ("KORRINGA_MSCD_DIR", "PED_BENCH_MSCD_DIR"):
        dval = os.environ.get(dvar)
        if dval and Path(dval).is_dir():
            mscd_dir = Path(dval)
            break
    if mscd_dir is None:
        mscd_dir = bin_path.parent.parent if bin_path.parent.name == "build" else bin_path.parent
    if not (mscd_dir / "phase").is_dir():
        return None
    return bin_path, mscd_dir


def _extract_edac_mt_phases(
    edac_bin: Path,
    cluster: kp.Cluster,
    ke_eV: float,
    imfp_A: float,
    work_dir: Path,
) -> Dict[str, Any]:
    """Run EDAC muffin-tin + zero-order amplitude probe to extract shared PhaseShiftTable."""
    work_dir.mkdir(parents=True, exist_ok=True)
    em_idx = int(cluster.emitter_index)
    em_sp = cluster.species[int(cluster.species_ids[em_idx])]
    v0 = float(cluster.V0_eV)
    lm = int(cluster.l_max)
    e_int = max(float(ke_eV) + v0, 1.0)
    ex, ey, ez = cluster.positions[em_idx]
    l_c = int(cluster.emitter.l_core)

    atom_lines = [
        f"add cluster atom {cluster.symbols[i]} l(A) "
        f"{cluster.positions[i, 0]:.8f} {cluster.positions[i, 1]:.8f} {cluster.positions[i, 2]:.8f}"
        for i in range(cluster.n_atoms)
    ]

    probe_out = work_dir / "mt_cluster.dat"
    probe_ms = work_dir / "probe_mt.ms"
    probe_ms.write_text(
        "\n".join(
            ["verbose off", "cluster surface off", "cluster reference-point l(A) 0 0 0"]
            + atom_lines
            + ["muffin-tin", f"cluster output l(A) {probe_out.name}", "end"]
        )
        + "\n",
        encoding="utf-8",
    )
    proc_p = subprocess.run(
        [str(edac_bin), probe_ms.name], cwd=str(work_dir), capture_output=True, text=True, check=False
    )
    if proc_p.returncode != 0 or not probe_out.exists():
        raise RuntimeError(f"EDAC probe failed: {proc_p.stderr}")

    plines = [ln.strip() for ln in probe_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    atom_to_raw = np.full(cluster.n_atoms, -1, dtype=np.int32)
    for ln in plines[1 : 1 + cluster.n_atoms]:
        toks = ln.split()
        tid = int(toks[1])
        pos_ed = np.array([float(toks[2]), float(toks[3]), float(toks[4])], dtype=np.float64)
        a_idx = int(np.argmin(np.linalg.norm(cluster.positions - pos_ed[None, :], axis=1)))
        atom_to_raw[a_idx] = tid
    unique_types = sorted(set(int(t) for t in atom_to_raw))
    type_to_col = {tid: col for col, tid in enumerate(unique_types)}
    a2t_compact = np.array([type_to_col[int(t)] for t in atom_to_raw], dtype=np.int32)

    emit_tid = int(atom_to_raw[em_idx])
    em_pot_raw = work_dir / "em_pot_raw.dat"
    em_pot_scr = work_dir / "em_pot_scr.dat"
    em_pot_ms = work_dir / "extract_em_pot.ms"
    em_pot_ms.write_text(
        "\n".join(
            ["verbose off", "cluster surface off", "cluster reference-point l(A) 0 0 0"]
            + atom_lines
            + ["muffin-tin", f"scan scatterer {emit_tid} potential {em_pot_raw.name}", "end"]
        )
        + "\n",
        encoding="utf-8",
    )
    proc_em = subprocess.run(
        [str(edac_bin), em_pot_ms.name], cwd=str(work_dir), capture_output=True, text=True, check=False
    )
    if proc_em.returncode != 0 or not em_pot_raw.exists():
        raise RuntimeError(f"EDAC emitter potential dump failed: {proc_em.stderr}")
    pot_lines = [ln.strip() for ln in em_pot_raw.read_text(encoding="utf-8").splitlines() if ln.strip()]
    scr_lines = list(pot_lines[:2])
    for ln in pot_lines[2:]:
        toks = ln.split()
        if len(toks) >= 2:
            r_au = float(toks[0])
            rv_au = float(toks[1]) - math.exp(-r_au * metrics.BOHR_A)
            scr_lines.append(f"{r_au:.12g} {rv_au:.12g}")
    em_pot_scr.write_text("\n".join(scr_lines) + "\n", encoding="utf-8")
    scr_col = len(unique_types)
    a2t_compact[em_idx] = scr_col

    thetas_ex = np.array([10.0, 35.0, 60.0], dtype=np.float64)
    l_cols = [l_c + 1] if l_c == 0 else [l_c + 1, l_c - 1]
    design = np.zeros((thetas_ex.size, len(l_cols)), dtype=np.complex128)
    for it, th_deg in enumerate(thetas_ex):
        y_all = metrics.sph_harm_condon_shortley(l_c + 1, math.radians(float(th_deg)), 0.0)
        for ic, lf in enumerate(l_cols):
            g_ang = metrics.gaunt_coeff(lf, 0, l_c, 0, 1, 0)
            y_l0 = y_all[lf * (lf + 1)]
            design[it, ic] = (
                math.sqrt(8.0 * math.pi) * ((-1.0j) ** lf) * math.sqrt(4.0 * math.pi / 3.0) * g_ang * y_l0
            )

    amp_out = work_dir / "edac_amp.out"
    ex_lines = (
        ["verbose off", "cluster surface off", "cluster reference-point l(A) 0 0 0"]
        + atom_lines
        + [
            "emitters 1 l(A)",
            f"  {ex:.8f} {ey:.8f} {ez:.8f} {int(em_sp.z_atomic)}",
            f"cluster surface l(A) {ez:.8f}",
            f"initial state {cluster.emitter.core_level}",
            "initial m0 0",
            "V0 E(eV) 0.0",
            f"lmax {lm}",
            "temperature 0.0 300.0",
            "imfp inline 1 l(A) 10000.0",
            "muffin-tin",
            f"emission energy E(eV) {e_int:.6f} {e_int:.6f} 1",
            f"emission angle theta {thetas_ex[0]:.2f} {thetas_ex[-1]:.2f} {thetas_ex.size}",
            "emission angle phi 0.0 0.0 1",
        ]
    )
    for tid in unique_types:
        ex_lines.append(f"scan scatterer {tid} phase-shifts edac_mt_t{tid}.dat")
    ex_lines.extend(
        [
            f"scatterer 999 {em_pot_scr.name}",
            "scan scatterer 999 phase-shifts edac_mt_em_scr.dat",
            f"cluster reference-point l(A) {ex:.8f} {ey:.8f} {ez:.8f}",
            "iteration recursion",
            "orders 1 0",
            "emission angle window 0",
            "fixed cluster",
            "polarization direction 0.0 0.0",
            f"scan pd amplitude {amp_out.name}",
            "end",
        ]
    )
    ex_ms = work_dir / "extract_phases.ms"
    ex_ms.write_text("\n".join(ex_lines) + "\n", encoding="utf-8")
    proc_ex = subprocess.run(
        [str(edac_bin), ex_ms.name], cwd=str(work_dir), capture_output=True, text=True, check=False
    )
    if proc_ex.returncode != 0 or not amp_out.exists():
        raise RuntimeError(f"EDAC phase extraction failed: {proc_ex.stderr}")

    dl_list = []
    for tid in unique_types:
        dl_list.append(io_legacy.parse_edac_phase_file(work_dir / f"edac_mt_t{tid}.dat")["delta_l"][0, 0, :])
    dl_list.append(io_legacy.parse_edac_phase_file(work_dir / "edac_mt_em_scr.dat")["delta_l"][0, 0, :])
    n_l = max(a.size for a in dl_list)
    dl_stack = np.zeros((1, len(dl_list), n_l), dtype=np.complex128)
    for idx_t, arr in enumerate(dl_list):
        dl_stack[0, idx_t, : arr.size] = arr

    amps: List[complex] = []
    in_pd = False
    for ln in amp_out.read_text(encoding="utf-8").splitlines():
        if "--- scan PD" in ln:
            in_pd = True
            continue
        if in_pd:
            toks = ln.split()
            if len(toks) >= 2:
                try:
                    vals = [float(t) for t in toks]
                    amps.append(complex(vals[-2], vals[-1]))
                except ValueError:
                    pass
    sol, _, _, _ = np.linalg.lstsq(design, np.asarray(amps, dtype=np.complex128), rcond=None)
    rad_plus = np.array([sol[0]], dtype=np.complex128)
    rad_minus = np.array([sol[1] if len(sol) > 1 else 0.0j], dtype=np.complex128)

    return io_legacy.to_korringa_phase_table(
        {
            "energies_ext_eV": np.array([float(ke_eV)], dtype=np.float64),
            "delta_l": dl_stack,
            "radial_dipole_plus": rad_plus,
            "radial_dipole_minus": rad_minus,
            "atom_to_type": a2t_compact,
            "l_max": n_l - 1,
        },
        cluster=cluster,
        v0_eV=v0,
        imfp_A=imfp_A,
        l_max=lm,
    )


def _run_edac_scan(
    edac_bin: Path,
    cluster: kp.Cluster,
    scan: str,
    ke_eV: float,
    theta_deg: Sequence[float] | float,
    phi_deg: Sequence[float] | float,
    imfp_A: float,
    mode: str,
    work_dir: Path,
) -> np.ndarray:
    work_dir.mkdir(parents=True, exist_ok=True)
    em_idx = int(cluster.emitter_index)
    em_sp = cluster.species[int(cluster.species_ids[em_idx])]
    ex, ey, ez = cluster.positions[em_idx]
    lines = ["verbose off", "cluster surface off", "cluster reference-point l(A) 0 0 0"]
    for i in range(cluster.n_atoms):
        x, y, z = cluster.positions[i]
        lines.append(f"add cluster atom {cluster.symbols[i]} l(A) {x:.8f} {y:.8f} {z:.8f}")
    lines.extend(
        [
            "emitters 1 l(A)",
            f"  {ex:.8f} {ey:.8f} {ez:.8f} {int(em_sp.z_atomic)}",
            f"cluster surface l(A) {float(cluster.z_surf):.8f}",
            f"initial state {cluster.emitter.core_level}",
            f"V0 E(eV) {float(cluster.V0_eV):.6f}",
            f"lmax {int(cluster.l_max)}",
            f"temperature 0.0 {float(em_sp.debye_temp_K):.2f}",
            f"imfp inline 1 l(A) {float(imfp_A):.6f}",
            "muffin-tin",
            f"emission energy E(eV) {float(ke_eV):.4f} {float(ke_eV):.4f} 1",
        ]
    )
    if scan == "polar":
        th = np.asarray(theta_deg, dtype=np.float64).ravel()
        ph0 = float(phi_deg[0] if hasattr(phi_deg, "__len__") else phi_deg)
        lines.append(f"emission angle theta {th[0]:.4f} {th[-1]:.4f} {th.size}")
        lines.append(f"emission angle phi {ph0:.4f} {ph0:.4f} 1")
    else:
        ph = np.asarray(phi_deg, dtype=np.float64).ravel()
        th0 = float(theta_deg[0] if hasattr(theta_deg, "__len__") else theta_deg)
        lines.append(f"emission angle theta {th0:.4f} {th0:.4f} 1")
        lines.append(f"emission angle phi {ph[0]:.4f} {ph[-1]:.4f} {ph.size}")

    if mode == "exact":
        lines.extend(["iteration exact", "orders 1 1"])
    else:
        lines.extend(["iteration recursion", "orders 1 8"])
    out_file = work_dir / f"edac_{mode}.out"
    lines.extend(
        [
            "emission angle window 0",
            "fixed cluster",
            "polarization direction 0.0 0.0",
            f"scan pd {out_file.name}",
            "end",
        ]
    )
    in_file = work_dir / f"edac_{mode}.ms"
    in_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    proc = subprocess.run(
        [str(edac_bin), in_file.name], cwd=str(work_dir), capture_output=True, text=True, check=False
    )
    if proc.returncode != 0 or not out_file.exists():
        raise RuntimeError(f"EDAC run failed: {proc.stderr}")
    vals: List[float] = []
    in_pd = False
    for ln in out_file.read_text(encoding="utf-8").splitlines():
        if "--- scan PD" in ln:
            in_pd = True
            continue
        if in_pd:
            toks = ln.split()
            if len(toks) in (1, 2, 3):
                try:
                    [float(t) for t in toks]
                    vals.append(float(toks[-1]))
                except ValueError:
                    pass
    return np.asarray(vals, dtype=np.float64)


def _parse_semver_tuple(ver: str) -> Tuple[int, int, int]:
    parts = str(ver).strip().split(".")
    if len(parts) < 3:
        raise AssertionError(f"Expected X.Y.Z version string, got {ver!r}")
    nums: List[int] = []
    for part in parts[:3]:
        digits = ""
        for ch in part:
            if ch.isdigit():
                digits += ch
            else:
                break
        if not digits:
            raise AssertionError(f"Invalid semantic version component in {ver!r}")
        nums.append(int(digits))
    return (nums[0], nums[1], nums[2])


class TestTierAArchiveAndSelfConsistency(unittest.TestCase):
    def test_archive_schema_finiteness_and_thresholds(self) -> None:
        self.assertTrue(_ARCHIVE_PATH.is_file(), f"Missing Tier-A archive: {_ARCHIVE_PATH}")
        raw_text = _ARCHIVE_PATH.read_text(encoding="utf-8")
        self.assertNotIn(_FORBIDDEN_LEGACY, raw_text.lower())

        data = json.loads(raw_text)
        self.assertEqual(data["schema_version"], "korringa.tier_a_parity/v1")
        parsed_ver = _parse_semver_tuple(data["korringa_version"])
        current_ver = _parse_semver_tuple(kp.__version__)
        self.assertGreaterEqual(parsed_ver, (0, 1, 7))
        self.assertLessEqual(parsed_ver, current_ver)
        self.assertEqual(float(data["kinetic_energy_eV"]), 150.0)
        _assert_all_finite(data)

        systems = data["systems"]
        for sys_id in ("cu_111_3p", "cu_111_3d", "ag_111_3d", "mgo_001_o1s"):
            self.assertIn(sys_id, systems)
            sys_rec = systems[sys_id]
            for scan_name in ("polar", "azimuthal"):
                self.assertIn(scan_name, sys_rec["scans"])
                sc = sys_rec["scans"][scan_name]

                k_self = sc["korringa_self"]
                self.assertLess(k_self["forward_vs_reciprocity"]["pendry_rp"], 1e-10)
                self.assertGreater(k_self["forward_vs_reciprocity"]["pearson_r"], 0.999999)
                self.assertLess(k_self["dense_lu_vs_fgmres_p3"]["pendry_rp"], 1e-6)
                self.assertLess(k_self["snell_jacobian_factor_max_rel_err"], 1e-12)

                tk = sc["taris_korringa"]
                self.assertLess(tk["forward_vs_reciprocity"]["pendry_rp"], 1e-10)
                self.assertLess(tk["dense_lu_vs_fgmres_p3"]["pendry_rp"], 1e-6)
                self.assertLess(tk["in_memory_vs_npz_bundle"]["pendry_rp"], 1e-12)

                edac = sc["edac"]
                self.assertLess(edac["shared_phases_exact_raw"]["pendry_rp"], 0.015)
                self.assertGreater(edac["shared_phases_exact_raw"]["pearson_r"], 0.99)
                self.assertLess(edac["shared_phases_exact_snell_jacobian_matched"]["pendry_rp"], 1e-6)
                self.assertGreater(edac["shared_phases_exact_snell_jacobian_matched"]["pearson_r"], 0.999999)
                self.assertLess(edac["shared_phases_recursion_raw"]["pendry_rp"], 0.015)
                self.assertGreater(edac["shared_phases_recursion_raw"]["pearson_r"], 0.99)

                if sys_id in ("cu_111_3p", "cu_111_3d"):
                    mscd_m = sc["mscd"]["shared_phases_ra2"]
                    self.assertLess(mscd_m["pendry_rp"], 0.05)
                    if scan_name == "polar" or sys_id == "cu_111_3p":
                        self.assertGreater(mscd_m["pearson_r"], 0.99)

                msspec = sc["msspec"]
                if sys_id == "cu_111_3p":
                    self.assertLess(msspec["shared_phagen_MI"]["pendry_rp"], 0.015)
                    self.assertGreater(msspec["shared_phagen_MI"]["pearson_r"], 0.99)
                    self.assertLess(msspec["shared_phagen_SE"]["pendry_rp"], 0.015)
                    self.assertGreater(msspec["shared_phagen_SE"]["pearson_r"], 0.99)
                elif sys_id == "ag_111_3d" and scan_name == "polar":
                    self.assertLess(msspec["shared_phagen_MI"]["pendry_rp"], 0.015)
                    self.assertGreater(msspec["shared_phagen_MI"]["pearson_r"], 0.99)
                elif sys_id == "mgo_001_o1s":
                    self.assertGreater(msspec["shared_phagen_MI"]["pearson_r"], 0.99)
                    self.assertGreater(msspec["shared_phagen_SE"]["pearson_r"], 0.99)

    @unittest.skipUnless(kp.is_compiled(), "Requires compiled _korringa C++/CUDA extension")
    def test_live_korringa_tier_a_self_consistency_and_determinism(self) -> None:
        for sys_spec in _tier_a_systems():
            cl = sys_spec["builder"]()
            imfp = sys_spec["imfp_A"]
            pot_cfg = kp.PotentialConfig(
                l_max=6, imfp_override_A=imfp, thermal_model="static", include_zpm=False, device="cpu"
            )
            prop_cfg = kp.PropagatorConfig(mode="pair_rtr", device="cpu")
            solv_fwd = kp.SolverConfig(
                formulation="forward",
                method="dense_lu",
                precision="fp64",
                thermal_tmatrix=False,
                device="cpu",
            )
            solv_rec = kp.SolverConfig(
                formulation="reciprocity",
                method="dense_lu",
                precision="fp64",
                thermal_tmatrix=False,
                device="cpu",
            )
            post_raw = kp.PostConfig(barrier_model="sharp_snell", apply_snell_jacobian=False, device="cpu")
            post_jac = kp.PostConfig(barrier_model="sharp_snell", apply_snell_jacobian=True, device="cpu")

            pot_meta = kp.compute_potential(cl, potential_config=pot_cfg)
            v_snell = float(cl.V0_eV) - float(pot_meta["v_mt0_eV"])

            for scan_name, th, ph, x_ax in (
                ("polar", _TH_POLAR, _PH_POLAR, _TH_POLAR),
                ("azimuthal", _TH_AZIM, _PH_AZIM, _PH_AZIM),
            ):
                with self.subTest(system=sys_spec["id"], scan=scan_name):
                    r_fwd = kp.Simulation(
                        cl,
                        potential_config=pot_cfg,
                        propagator_config=prop_cfg,
                        solver_config=solv_fwd,
                        post_config=post_raw,
                    ).run([_KE_EV], th, ph)
                    r_fwd_2 = kp.Simulation(
                        cl,
                        potential_config=pot_cfg,
                        propagator_config=prop_cfg,
                        solver_config=solv_fwd,
                        post_config=post_raw,
                    ).run([_KE_EV], th, ph)
                    r_rec = kp.Simulation(
                        cl,
                        potential_config=pot_cfg,
                        propagator_config=prop_cfg,
                        solver_config=solv_rec,
                        post_config=post_raw,
                    ).run([_KE_EV], th, ph)
                    r_jac = kp.Simulation(
                        cl,
                        potential_config=pot_cfg,
                        propagator_config=prop_cfg,
                        solver_config=solv_fwd,
                        post_config=post_jac,
                    ).run([_KE_EV], th, ph)

                    self.assertTrue(np.all(np.isfinite(r_fwd.intensity)))
                    self.assertTrue(np.all(r_fwd.intensity > 0.0))
                    self.assertTrue(np.all(np.isfinite(r_jac.intensity)))
                    self.assertTrue(np.all(r_jac.intensity > 0.0))

                    # Determinism
                    np.testing.assert_allclose(r_fwd.intensity, r_fwd_2.intensity, rtol=1e-14, atol=1e-15)

                    # Forward vs Reciprocity duality
                    cmp_fr = metrics.compare_patterns(r_fwd.intensity, r_rec.intensity, x=x_ax, vi=10.0)
                    self.assertLess(cmp_fr["r_pendry"], 1e-10)
                    self.assertGreater(cmp_fr["pearson_r"], 0.999999)

                    # Exact Snell-Jacobian identity & chi invariance
                    th_rad = np.radians(th)
                    ratio = _KE_EV / (_KE_EV + v_snell)
                    j_exp = (np.cos(th_rad) / np.sqrt(1.0 - ratio * (np.sin(th_rad) ** 2))) * ratio
                    self.assertTrue(np.all(j_exp > 0.0))
                    np.testing.assert_allclose(
                        r_jac.intensity / r_fwd.intensity, j_exp, rtol=1e-12, atol=1e-13
                    )
                    np.testing.assert_allclose(r_jac.chi, r_fwd.chi, rtol=1e-12, atol=1e-13)

    @unittest.skipUnless(kp.is_compiled(), "Requires compiled _korringa C++/CUDA extension")
    def test_live_taris_tier_a_parity(self) -> None:
        taris_py = _find_taris_python()
        if taris_py is None:
            self.skipTest("Taris python path not found (set TARIS_PYTHON or install taris)")

        added = bool(str(taris_py)) and str(taris_py) not in sys.path
        if added:
            sys.path.insert(0, str(taris_py))
        try:
            import taris  # type: ignore[import-not-found]

            calc = taris.Calculator(
                spectroscopy="PED", xc="hl", relativity="sr", lmax_mode="imposed", imposed_lmax=6
            )
            with tempfile.TemporaryDirectory() as tmpd:
                for sys_spec in _tier_a_systems():
                    if sys_spec["id"] not in ("cu_111_3p", "ag_111_3d", "mgo_001_o1s"):
                        continue
                    cl = sys_spec["builder"]()
                    t_res = calc.calculate(
                        cl.to_taris(), kinetic_energy=[_KE_EV], level=sys_spec["core_level"]
                    )
                    cl_mem, pt_mem = kp.from_taris((cl, t_res))
                    bp = Path(tmpd) / f"{sys_spec['id']}.npz"
                    t_res.export_korringa(bp, t_convention="edac")
                    cl_bp, pt_bp = kp.from_taris(bp, cluster=cl)

                    self.assertEqual(pt_mem["v_mt0_eV"], 0.0)
                    np.testing.assert_allclose(pt_mem["k_tilde"], t_res.tmatrix.k_tilde_angstrom, rtol=1e-14)
                    np.testing.assert_allclose(
                        pt_mem["v0_per_energy_eV"], t_res.tmatrix.v0_snell_ev, rtol=1e-14
                    )

                    pot_cfg = kp.PotentialConfig(
                        l_max=6, thermal_model="static", include_zpm=False, device="cpu"
                    )
                    prop_cfg = kp.PropagatorConfig(mode="pair_rtr", device="cpu")
                    solv_lu = kp.SolverConfig(
                        formulation="forward",
                        method="dense_lu",
                        precision="fp64",
                        thermal_tmatrix=False,
                        device="cpu",
                    )
                    solv_rec = kp.SolverConfig(
                        formulation="reciprocity",
                        method="dense_lu",
                        precision="fp64",
                        thermal_tmatrix=False,
                        device="cpu",
                    )
                    solv_fg = kp.SolverConfig(
                        formulation="forward",
                        method="fgmres_p3_ord2",
                        tol=1e-10,
                        thermal_tmatrix=False,
                        device="cpu",
                    )

                    for scan_name, th, ph, x_ax in (
                        ("polar", _TH_POLAR, _PH_POLAR, _TH_POLAR),
                        ("azimuthal", _TH_AZIM, _PH_AZIM, _PH_AZIM),
                    ):
                        with self.subTest(system=sys_spec["id"], scan=scan_name):
                            r_lu = kp.Simulation(
                                cl_mem,
                                external_phases=pt_mem,
                                potential_config=pot_cfg,
                                propagator_config=prop_cfg,
                                solver_config=solv_lu,
                                post_config=kp.PostConfig(device="cpu"),
                            ).run([_KE_EV], th, ph)
                            r_rec = kp.Simulation(
                                cl_mem,
                                external_phases=pt_mem,
                                potential_config=pot_cfg,
                                propagator_config=prop_cfg,
                                solver_config=solv_rec,
                                post_config=kp.PostConfig(device="cpu"),
                            ).run([_KE_EV], th, ph)
                            r_fg = kp.Simulation(
                                cl_mem,
                                external_phases=pt_mem,
                                potential_config=pot_cfg,
                                propagator_config=prop_cfg,
                                solver_config=solv_fg,
                                post_config=kp.PostConfig(device="cpu"),
                            ).run([_KE_EV], th, ph)
                            r_bp = kp.Simulation(
                                cl_bp,
                                external_phases=pt_bp,
                                potential_config=pot_cfg,
                                propagator_config=prop_cfg,
                                solver_config=solv_lu,
                                post_config=kp.PostConfig(device="cpu"),
                            ).run([_KE_EV], th, ph)

                            self.assertLess(
                                metrics.pendry_rp(x_ax, r_lu.intensity, r_rec.intensity, vi=10.0), 1e-10
                            )
                            self.assertLess(
                                metrics.pendry_rp(x_ax, r_lu.intensity, r_fg.intensity, vi=10.0), 1e-6
                            )
                            self.assertLess(
                                metrics.pendry_rp(x_ax, r_lu.intensity, r_bp.intensity, vi=10.0), 1e-12
                            )
        finally:
            if added and str(taris_py) in sys.path:
                sys.path.remove(str(taris_py))


_EDAC_BIN = _find_edac_bin()
_MSSPEC_SRC = _find_msspec_src()
_MSCD_PATHS = _find_mscd_paths()


@unittest.skipUnless(kp.is_compiled(), "Requires compiled _korringa C++/CUDA extension")
class TestLiveExternalTierAParity(unittest.TestCase):
    @unittest.skipUnless(
        _EDAC_BIN is not None, "EDAC binary not found (set KORRINGA_EDAC_BIN or PED_BENCH_EDAC_BIN)"
    )
    def test_live_edac_tier_a_parity(self) -> None:
        assert _EDAC_BIN is not None
        with tempfile.TemporaryDirectory() as tmpd:
            tmp = Path(tmpd)
            for sys_spec in _tier_a_systems():
                if sys_spec["id"] not in ("cu_111_3p", "ag_111_3d", "mgo_001_o1s"):
                    continue
                cl = sys_spec["builder"]()
                imfp = sys_spec["imfp_A"]
                edac_pt = _extract_edac_mt_phases(_EDAC_BIN, cl, _KE_EV, imfp, tmp / f"{sys_spec['id']}_pt")

                pot_cfg = kp.PotentialConfig(
                    l_max=6, imfp_override_A=imfp, thermal_model="static", include_zpm=False, device="cpu"
                )
                prop_cfg = kp.PropagatorConfig(mode="pair_rtr", device="cpu")
                solv_cfg = kp.SolverConfig(
                    formulation="forward",
                    method="dense_lu",
                    precision="fp64",
                    thermal_tmatrix=False,
                    device="cpu",
                )

                for scan_name, th, ph, x_ax in (
                    ("polar", _TH_POLAR, _PH_POLAR, _TH_POLAR),
                    ("azimuthal", _TH_AZIM, _PH_AZIM, _PH_AZIM),
                ):
                    with self.subTest(system=sys_spec["id"], scan=scan_name):
                        ed_ex = _run_edac_scan(
                            _EDAC_BIN,
                            cl,
                            scan_name,
                            _KE_EV,
                            _TH_POLAR if scan_name == "polar" else 45.0,
                            0.0 if scan_name == "polar" else _PH_AZIM,
                            imfp,
                            "exact",
                            tmp / f"{sys_spec['id']}_{scan_name}_ex",
                        )
                        k_raw = kp.Simulation(
                            cl,
                            external_phases=edac_pt,
                            potential_config=pot_cfg,
                            propagator_config=prop_cfg,
                            solver_config=solv_cfg,
                            post_config=kp.PostConfig(apply_snell_jacobian=False, device="cpu"),
                        ).run([_KE_EV], th, ph)
                        k_jac = kp.Simulation(
                            cl,
                            external_phases=edac_pt,
                            potential_config=pot_cfg,
                            propagator_config=prop_cfg,
                            solver_config=solv_cfg,
                            post_config=kp.PostConfig(apply_snell_jacobian=True, device="cpu"),
                        ).run([_KE_EV], th, ph)

                        m_raw = metrics.compare_patterns(k_raw.intensity, ed_ex, x=x_ax, vi=10.0)
                        m_jac = metrics.compare_patterns(k_jac.intensity, ed_ex, x=x_ax, vi=10.0)
                        self.assertLess(m_raw["r_pendry"], 0.015)
                        self.assertGreater(m_raw["pearson_r"], 0.99)
                        self.assertLess(m_jac["r_pendry"], 1e-6)
                        self.assertGreater(m_jac["pearson_r"], 0.999999)

    @unittest.skipUnless(
        _MSSPEC_SRC is not None, "MsSpec/ASE not found (set KORRINGA_MSSPEC_SRC or PED_BENCH_MSSPEC_SRC)"
    )
    def test_live_msspec_tier_a_parity(self) -> None:
        assert _MSSPEC_SRC is not None
        worker_code = """
import json, os, shutil, sys
import numpy as np
cfg = json.loads(sys.argv[1])
if cfg["msspec_src"]:
    sys.path.insert(0, cfg["msspec_src"])
from ase import Atoms
from msspec.calculator import MSSPEC
atoms = Atoms(symbols=cfg["symbols"], positions=np.asarray(cfg["positions"], dtype=float), pbc=False)
atoms.absorber = int(cfg["emitter_index"])
shutil.rmtree(cfg["folder"], ignore_errors=True)
calc = MSSPEC(spectroscopy="PED", algorithm=cfg["algorithm"], polarization="linear_qOz", folder=cfg["folder"], txt=None)
calc.set_atoms(atoms)
if cfg["scalar_rel"]:
    calc.muffintin_parameters.set_parameter("relativistic_mode", "scalar_relativistic")
calc.muffintin_parameters.set_parameter("interstitial_potential", float(cfg["v0_eV"]))
calc.tmatrix_parameters.set_parameter("exchange_correlation", "hedin_lundqvist_complex")
calc.tmatrix_parameters.set_parameter("lmax_mode", "imposed")
calc.tmatrix_parameters.set_parameter("lmaxt", 6)
calc.calculation_parameters.set_parameter("vibrational_damping", None)
calc.calculation_parameters.set_parameter("mean_free_path", float(cfg["imfp_A"]))
calc.source_parameters.set_parameter("theta", 90.0)
calc.source_parameters.set_parameter("phi", 0.0)
calc.spec_parameters.set_parameter("ped_imod", 0)
if cfg["algorithm"] == "expansion":
    calc.calculation_parameters.set_parameter("scattering_order", 4)
    calc.calculation_parameters.set_parameter("RA_cutoff", 2)
data = calc.get_theta_scan(level=cfg["core_level"], kinetic_energy=float(cfg["ke_eV"]), theta=np.asarray(cfg["theta_deg"], dtype=float), phi=0.0)
dset = data.get_last_dset()
np.savez(cfg["out_npz"], intensity=np.asarray(dset.cross_section, dtype=float))
"""
        with tempfile.TemporaryDirectory() as tmpd:
            tmp = Path(tmpd)
            for sys_spec in _tier_a_systems():
                if sys_spec["id"] not in ("cu_111_3p", "ag_111_3d"):
                    continue
                cl = sys_spec["builder"]()
                imfp = sys_spec["imfp_A"]
                max_z = max(int(sp.z_atomic) for sp in cl.species)
                for alg, alg_tag in (("inversion", "MI"), ("expansion", "SE")):
                    run_dir = tmp / f"{sys_spec['id']}_{alg_tag}"
                    run_dir.mkdir(parents=True, exist_ok=True)
                    out_npz = run_dir / "ms_out.npz"
                    cfg = {
                        "msspec_src": str(_MSSPEC_SRC),
                        "symbols": list(cl.symbols),
                        "positions": np.asarray(cl.positions, dtype=np.float64).tolist(),
                        "emitter_index": int(cl.emitter_index),
                        "folder": str(run_dir / "work"),
                        "algorithm": alg,
                        "scalar_rel": max_z >= 40,
                        "v0_eV": float(cl.V0_eV),
                        "imfp_A": imfp,
                        "core_level": sys_spec["core_level"],
                        "ke_eV": _KE_EV,
                        "theta_deg": _TH_POLAR.tolist(),
                        "out_npz": str(out_npz),
                    }
                    env = os.environ.copy()
                    env.setdefault("MPLCONFIGDIR", str(tmp / "mpl"))
                    if alg == "expansion":
                        env["OMP_NUM_THREADS"] = "1"
                    proc = subprocess.run(
                        [sys.executable, "-c", worker_code, json.dumps(cfg)],
                        cwd=str(run_dir),
                        env=env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
                    ms_inten = np.asarray(np.load(out_npz)["intensity"], dtype=np.float64)

                    tl_path = run_dir / "work" / "output" / "tmatrix.tl"
                    rad_path = run_dir / "work" / "output" / "tmatrix.rad"
                    ph_pt = io_legacy.load_phagen_scattering_inputs(
                        tl_path=tl_path,
                        rad_path=rad_path if rad_path.exists() else None,
                        energies_ext_eV=[_KE_EV],
                        cluster=cl,
                        v0_eV=cl.V0_eV,
                        imfp_A=imfp,
                        l_max=6,
                        per_atom=True,
                    )
                    k_res = kp.Simulation(
                        cl,
                        external_phases=ph_pt,
                        potential_config=kp.PotentialConfig(
                            l_max=6,
                            imfp_override_A=imfp,
                            thermal_model="static",
                            include_zpm=False,
                            device="cpu",
                        ),
                        propagator_config=kp.PropagatorConfig(mode="pair_rtr", device="cpu"),
                        solver_config=kp.SolverConfig(
                            formulation="forward",
                            method="dense_lu",
                            precision="fp64",
                            thermal_tmatrix=False,
                            device="cpu",
                        ),
                        post_config=kp.PostConfig(device="cpu"),
                    ).run([_KE_EV], _TH_POLAR, _PH_POLAR)

                    cmp_m = metrics.compare_patterns(k_res.intensity, ms_inten, x=_TH_POLAR, vi=10.0)
                    with self.subTest(system=sys_spec["id"], algorithm=alg_tag):
                        if sys_spec["id"] == "cu_111_3p":
                            self.assertLess(cmp_m["r_pendry"], 0.015)
                            self.assertGreater(cmp_m["pearson_r"], 0.99)
                        else:
                            self.assertLess(cmp_m["r_pendry"], 0.025)
                            self.assertGreater(cmp_m["pearson_r"], 0.97)

    @unittest.skipUnless(
        _MSCD_PATHS is not None, "MSCD binary not found (set KORRINGA_MSCD_BIN or put mscd on PATH)"
    )
    def test_live_mscd_tier_a_parity(self) -> None:
        assert _MSCD_PATHS is not None
        mscd_bin, mscd_dir = _MSCD_PATHS
        sys_spec = _tier_a_systems()[0]  # Cu(111) 3p
        cl = sys_spec["builder"]()
        imfp = sys_spec["imfp_A"]
        ps_cu = mscd_dir / "phase" / "pscu.txt"
        rm_cu3p = mscd_dir / "radma" / "rmcu3p.txt"
        if not (ps_cu.is_file() and rm_cu3p.is_file()):
            self.skipTest("MSCD built-in Cu phase/radma files not found")

        with tempfile.TemporaryDirectory() as tmpd:
            rdir = Path(tmpd)
            (rdir / "pscu.txt").write_text(
                ps_cu.read_text(encoding="utf-8").replace("\r\n", "\n"), encoding="utf-8"
            )
            (rdir / "rmcu3p.txt").write_text(
                rm_cu3p.read_text(encoding="utf-8").replace("\r\n", "\n"), encoding="utf-8"
            )
            deck = io_legacy.generate_mscd_deck(
                cl,
                scan="polar",
                energies_eV=[_KE_EV],
                theta_deg=_TH_POLAR,
                phi_deg=0.0,
                phase_files={"Cu": "pscu.txt"},
                rmat_file="rmcu3p.txt",
                out_file="mscd_out.txt",
                ms_order=8,
                ra_order=2,
                l_max=6,
                v0_eV=cl.V0_eV,
                imfp_A=imfp,
                temperature_K=0.0,
            )
            (rdir / "mscd_in.txt").write_text(deck, encoding="utf-8")
            proc = subprocess.run(
                [str(mscd_bin), "mscd_in.txt"], cwd=str(rdir), capture_output=True, text=True, check=False
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
            parsed_out = io_legacy.parse_mscd_output(rdir / "mscd_out.txt")

            mscd_pt = io_legacy.load_mscd_scattering_inputs(
                phase_files={"Cu": ps_cu},
                rmat_file=rm_cu3p,
                energies_ext_eV=[_KE_EV],
                cluster=cl,
                v0_eV=cl.V0_eV,
                imfp_A=imfp,
                l_max=6,
            )
            k_res = kp.Simulation(
                cl,
                external_phases=mscd_pt,
                potential_config=kp.PotentialConfig(
                    l_max=6, imfp_override_A=imfp, thermal_model="static", include_zpm=False, device="cpu"
                ),
                propagator_config=kp.PropagatorConfig(mode="pair_rtr", device="cpu"),
                solver_config=kp.SolverConfig(
                    formulation="forward",
                    method="dense_lu",
                    precision="fp64",
                    thermal_tmatrix=False,
                    device="cpu",
                ),
                post_config=kp.PostConfig(device="cpu"),
            ).run([_KE_EV], _TH_POLAR, _PH_POLAR)

            cmp_m = metrics.compare_patterns(k_res.intensity, parsed_out["intensity"], x=_TH_POLAR, vi=10.0)
            self.assertLess(cmp_m["r_pendry"], 0.05)
            self.assertGreater(cmp_m["pearson_r"], 0.99)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
