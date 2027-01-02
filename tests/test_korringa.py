"""Automated unit and physics verification suite for `korringa`.

Runs in two tiers:
  1. Pure-Python tests (always executed): crystal builders, XYZ/POSCAR/CIF parsers,
     TPP-2M slab carving, multi-depth emitter discovery, O(3) domain matrices,
     DFT .cube/LOCPOT I/O, LCAO MolecularOrbital builders, analytic dimer &
     Cohen-Fano formulas, Pendry R_P, MsSpec/EDAC/MSCD legacy converters, CLI configs,
     and strict runtime dependency audit (zero ase/scipy/h5py/matplotlib at import).
  2. Compiled C++/CUDA kernel tests (`@unittest.skipUnless(korringa.is_compiled(), ...)`):
     math selftest, 2-atom analytic dimer exactness, Cohen-Fano LCAO interference,
     Forward == Reciprocity exactness (1-emitter, multi-depth slab, multi-element MgO),
     Shell-GEMM == Pair-RTR, Krylov/LU/CBS parity, adaptive-lmax certificates,
     FMM -> RTR convergence, core-hole screening + dynamic V0(E), SmoothDFT/Jennings
     barrier transmission, C3v/C4v domain averaging, OMP/CUDA parity, CLI E2E,
     GPU FMM & Reciprocity parity + VRAM leak check, and O(N) cell-list RTR pruning.
"""

from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Tuple
import unittest
import numpy as np

# Ensure local `korringa/python` resolves first without needing editable pip install
_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_DIR = _REPO_ROOT / "python"
if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import korringa as kp
from korringa import cli, dft_io, io_legacy, metrics, orbitals, slab


def _build_synthetic_vasp_locpot_text(
    cluster: kp.Cluster, nx: int = 12, ny: int = 12, nz: int = 24
) -> Tuple[str, np.ndarray]:
    """Create a realistic VASP LOCPOT string with Fortran (ix, iy, iz) ordering."""
    lx, ly, lz = 6.0, 6.0, 14.0
    pos_frac = np.column_stack(
        [
            (cluster.positions[:, 0] / lx + 0.5) % 1.0,
            (cluster.positions[:, 1] / ly + 0.5) % 1.0,
            np.clip((cluster.positions[:, 2] + 6.0) / lz, 0.05, 0.70),
        ]
    )
    lines = [
        "Synthetic VASP LOCPOT slab",
        "1.0",
        f"  {lx:.6f} 0.0 0.0",
        f"  0.0 {ly:.6f} 0.0",
        f"  0.0 0.0 {lz:.6f}",
        f"  {cluster.symbols[0]}",
        f"  {cluster.n_atoms}",
        "Direct",
    ]
    for fpos in pos_frac:
        lines.append(f"  {fpos[0]:.8f} {fpos[1]:.8f} {fpos[2]:.8f}")
    lines.append("")
    lines.append(f"  {nx}  {ny}  {nz}")

    z_vals = np.linspace(0.0, lz, nz, endpoint=False)
    v_1d = -10.5 * 0.5 * (1.0 - np.tanh((z_vals - 9.0) / 0.8))  # 0 in vacuum (z>9), -10.5 in slab
    grid = np.broadcast_to(v_1d[None, None, :], (nx, ny, nz)).copy()
    # Fortran order flattening: index = ix + nx * (iy + ny * iz)
    flat = grid.ravel(order="F")
    row = []
    for i, val in enumerate(flat):
        row.append(f"{val:16.8E}")
        if (i + 1) % 5 == 0:
            lines.append(" ".join(row))
            row = []
    if row:
        lines.append(" ".join(row))
    return "\n".join(lines) + "\n", grid


class TestRuntimeDependencies(unittest.TestCase):
    def test_zero_heavy_optional_imports_at_runtime(self) -> None:
        code = (
            "import sys; sys.path.insert(0, %r); import korringa; "
            "forbidden = [m for m in ('ase', 'scipy', 'h5py', 'matplotlib', 'nanobind') if m in sys.modules]; "
            "assert not forbidden, f'Forbidden imports loaded: {forbidden}'"
        ) % str(_PY_DIR)
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


class TestCrystalAndStructures(unittest.TestCase):
    def test_parametric_builders_and_carving(self) -> None:
        cu_h = kp.cu_111(radius=6.2, shape="hemisphere", emitter_depth_layers=1)
        cu_p = kp.cu_111(
            radius=6.2, depth=5.0, shape="paraboloid", paraboloid_curvature=1.0, emitter_depth_layers=1
        )
        self.assertGreater(cu_h.n_atoms, 10)
        self.assertGreater(cu_p.n_atoms, 5)
        self.assertLessEqual(cu_p.n_atoms, cu_h.n_atoms + 2)
        self.assertEqual(cu_h.emitter.core_level, "3p")
        self.assertEqual(cu_h.emitter.q_rhs, 6)

        mgo = kp.mgo_001(radius=5.5, emitter_symbol="O", core_level="1s")
        self.assertEqual(sorted({s for s in mgo.symbols}), ["Mg", "O"])
        self.assertEqual(mgo.symbols[mgo.emitter_index], "O")
        self.assertEqual(mgo.emitter.q_rhs, 3)

        for cl in (kp.cu_001(radius=5.5), kp.ag_111(radius=5.5), kp.w_110(radius=5.5), kp.si_001(radius=5.5)):
            self.assertGreater(cl.n_atoms, 4)

    def test_xyz_poscar_cif_roundtrip_and_symops(self) -> None:
        cl = kp.cu_111(radius=5.0, emitter_depth_layers=1)
        xyz_txt = cl.to_xyz()
        cl_rt = kp.Cluster.from_xyz(xyz_txt)
        np.testing.assert_allclose(cl_rt.positions, cl.positions, atol=1e-6)
        self.assertEqual(cl_rt.symbols, cl.symbols)

        st = kp.Structure(
            cl.positions,
            cl.symbols,
            cell=[[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 12.0]],
            pbc=(True, True, False),
        )
        poscar_txt = st.to_poscar(direct=True)
        st_p = kp.Structure.from_poscar(poscar_txt)
        np.testing.assert_allclose(st_p.positions, st.positions, atol=1e-6)

        # Safe affine CIF symop evaluation (P2_1 example without eval)
        cif_txt = """data_test_cu
_cell_length_a 3.615
_cell_length_b 3.615
_cell_length_c 3.615
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_space_group_symop_operation_xyz
  x,y,z
  -x,-y,z+1/2
  1/2+x,1/2+y,z
loop_
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
  Cu 0.0000 0.0000 0.0000
"""
        st_cif = kp.Structure.from_cif(cif_txt)
        self.assertEqual(st_cif.n_atoms, 3)
        self.assertEqual(st_cif.symbols, ["Cu", "Cu", "Cu"])
        np.testing.assert_allclose(st_cif.positions[1], [0.0, 0.0, 0.5 * 3.615], atol=1e-6)

    def test_emitter_selection_and_layer_grouping(self) -> None:
        mgo = kp.mgo_001(radius=5.5, emitter_symbol="Mg", core_level="2p")
        groups = mgo.group_emitters_by_layer(symbol="Mg")
        self.assertGreaterEqual(len(groups), 2)
        for i in range(len(groups) - 1):
            self.assertGreaterEqual(groups[i].z_A, groups[i + 1].z_A)


class TestSlabAndDomains(unittest.TestCase):
    def test_tpp2m_imfp_and_dimension_scaling(self) -> None:
        lam_150 = slab.tpp2m_imfp_A(150.0, material="Cu")
        lam_500 = slab.tpp2m_imfp_A(500.0, material="Cu")
        lam_1500 = slab.tpp2m_imfp_A(1500.0, material="Cu")
        self.assertTrue(3.5 < lam_150 < 8.5, f"Cu 150 eV IMFP unexpected: {lam_150}")
        self.assertGreater(lam_500, lam_150)
        self.assertGreater(lam_1500, lam_500)

        d_low = slab.recommend_cluster_dimensions(150.0, theta_max_deg=60.0)
        d_high = slab.recommend_cluster_dimensions(800.0, theta_max_deg=75.0)
        self.assertGreater(d_high.depth_A, d_low.depth_A)
        self.assertGreater(d_high.radius_A, d_low.radius_A)

    def test_carve_slab_multi_depth_emitters_down_to_3imfp(self) -> None:
        cl = slab.carve_slab(
            "Cu(111)",
            kinetic_energy_eV=150.0,
            core_level="3p",
            shape="paraboloid",
            radius_A=6.2,
            n_imfp_depth=3.0,
        )
        em = cl.emitter
        self.assertIsNotNone(em.emitter_indices)
        self.assertIsNotNone(em.emitter_weights)
        self.assertGreaterEqual(len(em.emitter_indices), 2)
        w = np.asarray(em.emitter_weights, dtype=np.float64)
        self.assertAlmostEqual(float(np.sum(w)), 1.0, places=10)
        # Deeper layers receive monotonically smaller exponential attenuation weights
        for i in range(len(w) - 1):
            self.assertGreater(w[i], w[i + 1] - 1e-12)
        lam = cl.metadata["slab_dimensions"]["imfp_A"]
        max_em_depth = max(cl.metadata["emitter_depths_A"])
        self.assertLessEqual(max_em_depth, 3.0 * lam + 0.25)

    def test_carve_slab_from_dft_and_poscar(self) -> None:
        cu_small = kp.cu_111(radius=5.0, emitter_depth_layers=1)
        dft = dft_io.build_synthetic_dft_slab(cu_small, v0_eV=11.2)
        cl = slab.carve_slab(dft, kinetic_energy_eV=200.0, radius_A=5.0)
        self.assertAlmostEqual(cl.V0_eV, 11.2, places=1)
        self.assertIsNotNone(cl.emitter.emitter_indices)

    def test_orthogonal_domain_matrices_and_averaging(self) -> None:
        c3v = slab.symmetry_rotations_c3v()
        c4v = slab.symmetry_rotations_c4v()
        c2v = slab.symmetry_rotations_c2v()
        si_2d = slab.symmetry_rotations_si001_2x1("two_domain")
        self.assertEqual(c3v.shape, (6, 3, 3))
        self.assertEqual(c4v.shape, (8, 3, 3))
        self.assertEqual(c2v.shape, (4, 3, 3))
        self.assertEqual(si_2d.shape, (2, 3, 3))
        for mats in (c3v, c4v, c2v, si_2d):
            for d in range(mats.shape[0]):
                np.testing.assert_allclose(mats[d].T @ mats[d], np.eye(3), atol=1e-12)

        # Verify pure-Python C4v domain averaging symmetrizes cos(phi) modulation to zero
        th_1d = np.array([25.0, 45.0, 65.0])
        ph_1d = np.arange(0.0, 360.0, 10.0)
        th_g, ph_g = np.meshgrid(th_1d, ph_1d, indexing="ij")
        asymmetric = 1.0 + 0.4 * np.cos(np.radians(ph_g)) + 0.2 * np.sin(np.radians(2.0 * ph_g))
        sym_avg = slab.apply_domain_average_python(th_g, ph_g, asymmetric, c4v)
        np.testing.assert_allclose(sym_avg, 1.0, atol=1e-12)


class TestDftIo(unittest.TestCase):
    def test_cube_write_and_read_roundtrip(self) -> None:
        cu = kp.cu_111(radius=4.0, emitter_depth_layers=0)
        dft = dft_io.build_synthetic_dft_slab(cu, nx=8, ny=8, nz=16, v0_eV=12.4)
        self.assertGreater(dft.v0_eV, 8.0)
        with tempfile.TemporaryDirectory() as td:
            p_v = Path(td) / "vtot.cube"
            p_r = Path(td) / "rho.cube"
            dft_io.write_cube_file(dft, p_v, what="potential")
            dft_io.write_cube_file(dft, p_r, what="density")
            loaded = dft_io.read_cube(p_v, rho_cube=p_r)
        np.testing.assert_allclose(loaded.v_tot_eV, dft.v_tot_eV, rtol=1e-5, atol=2e-4)
        np.testing.assert_allclose(loaded.rho_A3, dft.rho_A3, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(loaded.z_atomic, dft.z_atomic)
        self.assertLess(abs(loaded.v0_eV - dft.v0_eV), 0.2)

    def test_vasp_locpot_fortran_order_parsing(self) -> None:
        cu = kp.cu_111(radius=3.5, emitter_depth_layers=0)
        txt, expected = _build_synthetic_vasp_locpot_text(cu, nx=8, ny=8, nz=16)
        loaded = dft_io.read_vasp_locpot(txt)
        np.testing.assert_allclose(loaded.v_tot_eV, expected, atol=1e-6)
        self.assertGreater(loaded.v0_eV, 9.0)


class TestOrbitals(unittest.TestCase):
    def test_molecular_orbital_sigma_and_pi(self) -> None:
        sg = orbitals.MolecularOrbital.sigma_dimer(atom_a=0, atom_b=1, bonding=True, core_level="1s")
        su = orbitals.MolecularOrbital.sigma_dimer(atom_a=0, atom_b=1, bonding=False, core_level="1s")
        self.assertEqual(len(sg.terms), 2)
        self.assertAlmostEqual(sg.terms[0].coeff.real, su.terms[0].coeff.real)
        self.assertAlmostEqual(sg.terms[1].coeff.real, -su.terms[1].coeff.real)
        d_sg = sg.to_c_dict()
        self.assertEqual(len(d_sg["coherent_terms"]), 2)
        self.assertFalse(d_sg["coherent_terms"][0]["include_all_m"])

        pi_x = orbitals.MolecularOrbital.pi_orbital(atom_indices=[0, 1], axis="x")
        d_pi = pi_x.to_c_dict()
        self.assertFalse(d_pi["coherent_terms"][0]["include_all_m"])

        # Mixed 1s + 2p LCAO must pair n_core=2 with l_core=1 (never invalid n_core=1, l_core=1)
        mixed = orbitals.MolecularOrbital(
            terms=[
                orbitals.OrbitalTerm(
                    atom_index=0, n_core=1, l_core=0, m_core=0, coeff=0.6, include_all_m=False
                ),
                orbitals.OrbitalTerm(
                    atom_index=1, n_core=2, l_core=1, m_core=0, coeff=0.8, include_all_m=False
                ),
            ],
            name="sp_mix",
        )
        self.assertEqual(mixed.l_core, 1)
        self.assertEqual(mixed.n_core, 2)


class TestMetricsAndAnalytic(unittest.TestCase):
    def test_pendry_and_spherical_identities(self) -> None:
        e = np.linspace(50.0, 250.0, 101)
        curve = 1.0 + 0.4 * np.sin(0.12 * e) + 0.15 * np.cos(0.25 * e)
        self.assertAlmostEqual(metrics.pendry_r_factor(e, curve, curve), 0.0, places=10)
        self.assertAlmostEqual(metrics.pendry_r_factor(e, 3.7 * curve, curve), 0.0, places=10)
        anti = 2.0 - curve
        self.assertGreater(metrics.pendry_r_factor(e, anti, curve), 1.0)

        # Gaunt selection rules
        self.assertAlmostEqual(
            metrics.gaunt_coeff(0, 0, 0, 0, 0, 0), 1.0 / math.sqrt(4.0 * math.pi), places=12
        )
        self.assertEqual(metrics.gaunt_coeff(1, 0, 1, 0, 1, 0), 0.0)  # parity violation

    def test_analytic_cohen_fano_nodal_interference(self) -> None:
        # Bond along z (d = 1.1 A); evaluate polar emission at theta = 20 deg across energy
        bond_vec = np.array([0.0, 0.0, 1.1], dtype=np.float64)
        e_arr = np.linspace(40.0, 300.0, 80)
        c_norm = 1.0 / math.sqrt(2.0)
        i_g = np.array(
            [
                metrics.analytic_cohen_fano_dimer(
                    bond_vec, [20.0], [0.0], ev, coeff_0=c_norm, coeff_1=c_norm
                )[0]
                for ev in e_arr
            ]
        )
        i_u = np.array(
            [
                metrics.analytic_cohen_fano_dimer(
                    bond_vec, [20.0], [0.0], ev, coeff_0=c_norm, coeff_1=-c_norm
                )[0]
                for ev in e_arr
            ]
        )
        # Out-of-phase (sigma_u) peak aligns cleanly with in-phase (sigma_g) minimum
        self.assertLess(metrics.pearson_r(i_g, i_u), -0.8)


class TestIoLegacy(unittest.TestCase):
    def test_msspec_edac_mscd_roundtrips(self) -> None:
        cu = kp.cu_111(radius=4.5, emitter_depth_layers=1)
        deck_edac = io_legacy.generate_edac_deck(cu, scan="polar", ke_eV=150.0, theta_deg=[0.0, 30.0, 60.0])
        parsed_edac = io_legacy.parse_edac_deck(deck_edac)
        self.assertEqual(parsed_edac["cluster"].n_atoms, cu.n_atoms)

        deck_mscd = io_legacy.generate_mscd_deck(cu, scan="polar", ke_eV=150.0, theta_deg=[0.0, 30.0, 60.0])
        parsed_mscd = io_legacy.parse_mscd_deck(deck_mscd)
        self.assertEqual(parsed_mscd["datakind"], 741)

        dl = np.array([[0.3 + 0.02j, 0.1 + 0.01j, -0.05 + 0.005j]], dtype=np.complex128)
        ph_txt = io_legacy.format_edac_phase_file([150.0], dl, units="E(eV)", kind="regular", comp="tl")
        p_ed = io_legacy.parse_edac_phase_file(ph_txt)
        np.testing.assert_allclose(p_ed["delta_l"][0, 0], dl[0], atol=1e-6)

        kt = io_legacy.to_korringa_phase_table(p_ed, cluster=cu)
        self.assertEqual(kt["delta_l"].shape, (1, 1, 3))
        self.assertEqual(kt["atom_to_type"].shape, (cu.n_atoms,))

        # Heterogeneous same-element dimer rows must assign distinct atom_to_type [0, 1]
        dim = kp.Cluster.dimer(bond_vec=(0.0, 0.0, 2.55), emitter="Cu", l_max=2)
        dl_het = np.zeros((1, 2, 3), dtype=np.complex128)
        dl_het[0, 0, 0] = 0.50 + 0.01j
        dl_het[0, 1, 0] = 0.25 + 0.02j
        kt_het = io_legacy.to_korringa_phase_table(
            {"energies_ext_eV": [150.0], "delta_l": dl_het}, cluster=dim
        )
        self.assertEqual(kt_het["atom_to_type"].tolist(), [0, 1])

        # Headerless PHAGEN tmatrix.tl + CONJG unconjugation check
        k_ex = complex(6.4, 0.09)
        t_ms = np.sin(0.25 + 0.01j) * np.exp(1.0j * (0.25 + 0.01j))
        tl_lines = [
            "1",
            f" {k_ex.real:.8f} {-k_ex.imag:.8f} {t_ms.real:.8f} {-t_ms.imag:.8f}",
            f" {k_ex.real:.8f} {-k_ex.imag:.8f} {t_ms.real:.8f} {-t_ms.imag:.8f}",
        ]
        p_ph = io_legacy.parse_phagen_tl("\n".join(tl_lines), n_atoms=1, energies_ext_eV=[150.0], v0_eV=10.0)
        np.testing.assert_allclose(p_ph["k_tilde"][0], k_ex, atol=1e-7)
        np.testing.assert_allclose(p_ph["delta_l"][0, 0, 0], 0.25 + 0.01j, atol=1e-6)

    def test_tmatrix_converters_and_cross_code_importers(self) -> None:
        """Verify t_l <-> delta_l converters, 3/5-col MSCD rmat parsing, and k-interpolated loaders."""
        dl_ref = np.array(
            [[[0.42 + 0.03j, -0.18 + 0.01j, 0.07 + 0.005j]], [[0.38 + 0.02j, -0.15 + 0.015j, 0.09 + 0.004j]]],
            dtype=np.complex128,
        )
        for conv in ("kkr", "edac", "msspec", "phagen"):
            t_mat = kp.delta_l_to_tmatrix(dl_ref, convention=conv)
            dl_back = kp.tmatrix_to_delta_l(t_mat, convention=conv)
            t_back = kp.delta_l_to_tmatrix(dl_back, convention=conv)
            np.testing.assert_allclose(dl_back, dl_ref, atol=1e-13)
            np.testing.assert_allclose(t_back, t_mat, atol=1e-14)

        # Build PhaseShiftTable directly from complex KKR t-matrices
        cu = kp.cu_111(radius=3.5, core_level="3d", emitter_depth_layers=1, l_max=2)
        pt_t = kp.build_phase_table_from_tmatrix(
            kp.delta_l_to_tmatrix(dl_ref[:1], convention="edac"),
            energies_ext_eV=[150.0],
            cluster=cu,
            convention="edac",
            rad_plus=[0.4 + 0.2j],
            rad_minus=[0.1 - 0.05j],
        )
        np.testing.assert_allclose(pt_t["delta_l"], dl_ref[:1], atol=1e-13)
        np.testing.assert_allclose(pt_t["radial_dipole_plus"], [0.4 + 0.2j], atol=1e-14)

        # MSCD 3-column (s-shell) vs 5-column (d-shell) rmat round-trip and polar phase unwrapping
        k_grid = np.array([5.0, 7.0, 9.0], dtype=np.float64)
        rp_vals = np.array([0.8 * np.exp(1.0j * 6.1), 0.5 * np.exp(1.0j * 0.2), 0.3 * np.exp(1.0j * 0.5)])
        rm_vals = np.array([0.2 * np.exp(-0.4j), 0.12 * np.exp(-0.6j), 0.08 * np.exp(-0.8j)])
        rmat_3col = "\n".join(
            [
                "   721    10     3     datakind",
                "----------------------------------------------------------------",
                "        binding energy = 100.0 eV",
                "            k     R(li+1)    phase(li+1)",
                "       5.0000     .80000          6.1000",
                "       7.0000     .50000           .2000",
            ]
        )
        p3 = io_legacy.parse_mscd_rmat_file(rmat_3col)
        np.testing.assert_allclose(p3["k_int_A"], [5.0, 7.0], atol=1e-6)
        np.testing.assert_allclose(p3["radial_dipole_minus"], [0.0j, 0.0j], atol=1e-12)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ps_path = td_p / "ps_cu.txt"
            rm_path = td_p / "rm_cu3d.txt"
            dl_k = np.array(
                [[0.30, -0.10, 0.05], [0.50, -0.20, 0.09], [0.70, -0.30, 0.13]], dtype=np.complex128
            )
            io_legacy.write_mscd_phase_file(ps_path, k_grid, dl_k, l_max=2, symbol="Cu")
            io_legacy.write_mscd_rmat_file(
                rm_path, k_grid, rp_vals, rm_vals, e_bind_eV=3.0, symbol="Cu", core_level="3d"
            )
            e_mid = metrics.HBAR2_2ME * (6.0**2) - cu.V0_eV
            pt_mscd = kp.load_mscd_scattering_inputs(
                {"Cu": ps_path}, rmat_file=rm_path, energies_ext_eV=[e_mid], cluster=cu, imfp_A=8.0
            )
            np.testing.assert_allclose(pt_mscd["delta_l"][0, 0], [0.40, -0.15, 0.07], atol=1e-4)
            # Magnitude should interpolate linearly at midpoint (~0.65), not dip toward zero across 2*pi branch wrap
            self.assertGreater(abs(pt_mscd["radial_dipole_plus"][0]), 0.63)

            # EDAC loader with internal energies E_int = E_ext + V0 and interpolation
            ed_ps = td_p / "scat_cu.dat"
            ed_rm = td_p / "rm_cu.dat"
            e_int_grid = np.array([110.0, 210.0], dtype=np.float64)
            dl_ed = np.array([[0.20 + 0.01j, 0.05, 0.01], [0.40 + 0.03j, 0.15, 0.03]], dtype=np.complex128)
            io_legacy.write_edac_phase_file(
                ed_ps, e_int_grid, dl_ed, units="E(eV)", kind="regular", comp="complex"
            )
            io_legacy.write_edac_rmat_file(
                ed_rm, e_int_grid, 2, [0.5 + 0.0j, 0.3 + 0.0j], [0.2 + 0.0j, 0.1 + 0.0j]
            )
            k_mid_ed = 0.5 * (math.sqrt(110.0 / metrics.HBAR2_2ME) + math.sqrt(210.0 / metrics.HBAR2_2ME))
            e_ext_mid = metrics.HBAR2_2ME * (k_mid_ed**2) - cu.V0_eV
            pt_ed = kp.load_edac_scattering_inputs(
                [ed_ps],
                rmat_file=ed_rm,
                energies_ext_eV=[e_ext_mid],
                cluster=cu,
                imfp_A=8.0,
                energies_are_internal=True,
            )
            np.testing.assert_allclose(pt_ed["delta_l"][0, 0], [0.30 + 0.02j, 0.10, 0.02], atol=1e-4)
            np.testing.assert_allclose(abs(pt_ed["radial_dipole_plus"][0]), 0.40, atol=1e-4)

            # PHAGEN loader folds emitter t_em into bare RHOR when include_emitter_tmat=True
            # and preserves k_tilde from tmatrix.tl while honoring explicit imfp_A
            k_ph = complex(6.373, 0.0608)
            dl_ph = np.array([0.40 + 0.01j, -0.20 + 0.02j, 0.12 + 0.005j, 0.04 + 0.001j], dtype=np.complex128)
            t_ph = np.sin(dl_ph) * np.exp(1.0j * dl_ph)
            rm_ph, rp_ph = complex(0.35, -0.15), complex(0.80, 0.25)
            tl_p = td_p / "tmatrix.tl"
            rad_p = td_p / "tmatrix.rad"
            tl_body = [" ".join(["3"] * min(4, cu.n_atoms - off)) for off in range(0, cu.n_atoms, 4)]
            for ia in range(cu.n_atoms):
                tl_body.append(f" ATOM {ia + 1}")
                for l_i in range(4):
                    tl_body.append(
                        f" {k_ph.real:.8f} {-k_ph.imag:.8f} {t_ph[l_i].real:.8f} {-t_ph[l_i].imag:.8f}"
                    )
            tl_p.write_text("\n".join(tl_body) + "\n")
            rad_lines = [f"hdr line {i}" for i in range(7)] + [
                f" {rm_ph.real:.8f} {-rm_ph.imag:.8f} {rp_ph.real:.8f} {-rp_ph.imag:.8f}"
            ]
            rad_p.write_text("\n".join(rad_lines) + "\n")
            pt_ph_bare = kp.load_phagen_scattering_inputs(
                tl_p,
                rad_path=rad_p,
                energies_ext_eV=[150.0],
                cluster=cu,
                imfp_A=5.0,
                include_emitter_tmat=False,
            )
            pt_ph_dressed = kp.load_phagen_scattering_inputs(
                tl_p,
                rad_path=rad_p,
                energies_ext_eV=[150.0],
                cluster=cu,
                imfp_A=5.0,
                include_emitter_tmat=True,
            )
            np.testing.assert_allclose(pt_ph_bare["radial_dipole_plus"][0], rp_ph, atol=1e-7)
            np.testing.assert_allclose(pt_ph_bare["radial_dipole_minus"][0], rm_ph, atol=1e-7)
            np.testing.assert_allclose(pt_ph_dressed["radial_dipole_plus"][0], rp_ph * t_ph[3], atol=1e-7)
            np.testing.assert_allclose(pt_ph_dressed["radial_dipole_minus"][0], rm_ph * t_ph[1], atol=1e-7)
            np.testing.assert_allclose(pt_ph_dressed["k_tilde"][0], k_ph, atol=1e-7)
            np.testing.assert_allclose(pt_ph_dressed["imfp_A"][0], 5.0, atol=1e-12)


class TestCliPurePython(unittest.TestCase):
    def test_config_cluster_and_orbital_builders(self) -> None:
        cfg = {
            "cluster": {
                "positions": [[0.0, 0.0, 0.0], [0.0, 0.0, 1.1]],
                "symbols": ["N", "N"],
                "core_level": "1s",
                "l_max": 5,
                "V0_eV": 0.0,
                "temperature_K": 0.0,
            },
            "orbital": {"type": "sigma_dimer", "parity": "g", "core_level": "1s"},
        }
        cl = cli.build_cluster_from_config(cfg)
        self.assertEqual(cl.n_atoms, 2)
        orb = cli._build_initial_state(cfg)
        self.assertIsNotNone(orb)
        self.assertEqual(len(orb.terms), 2)

        env = {**os.environ, "PYTHONPATH": str(_PY_DIR)}
        p_info = subprocess.run(
            [sys.executable, "-m", "korringa", "info"], env=env, capture_output=True, text=True, check=False
        )
        self.assertEqual(p_info.returncode, 0, msg=p_info.stderr)
        p_tpl = subprocess.run(
            [sys.executable, "-m", "korringa", "template"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_tpl.returncode, 0, msg=p_tpl.stderr)
        self.assertIn("korringa_result.json", p_tpl.stdout)

        # Synthetic DFT loader & SimulationResult exporters (JSON / CSV / NPZ)
        dft_syn = cli._load_dft_grid(
            {"dft_grid": {"synthetic": True, "nx": 6, "ny": 6, "nz": 12, "v0_eV": 10.5}}, cl
        )
        self.assertIsNotNone(dft_syn)
        res = kp.SimulationResult(
            scan_type="polar",
            energies_eV=np.array([150.0]),
            theta_deg=np.array([0.0, 20.0, 40.0]),
            phi_deg=np.zeros(3),
            intensity=np.array([1.2, 0.9, 1.1]),
            intensity_direct=np.array([1.0, 1.0, 1.0]),
            certificates=[
                {
                    "krylov_rel_residual": 1e-6,
                    "total_estimated_bound": 5e-5,
                    "dof_compression_ratio": 1.8,
                    "lmax_min_used": 4,
                    "lmax_max_used": 10,
                }
            ],
            timings=[
                {
                    "host_rss_mib": 42.0,
                    "gpu_vram_mib": 128.0,
                    "iterations": 4,
                    "method_used": "FGMRES_P3_Ord2",
                    "formulation_used": "Reciprocity",
                    "propagator_used": "ShellGEMM",
                    "simd_isa_used": "AVX2",
                    "total_ms": 12.5,
                }
            ],
        )
        self.assertAlmostEqual(res.host_rss_mib, 42.0)
        self.assertAlmostEqual(res.gpu_vram_mib, 128.0)
        self.assertEqual(res.iterations, 4)
        self.assertEqual(res.formulation_used, "Reciprocity")
        self.assertEqual(res.propagator_used, "ShellGEMM")
        self.assertEqual(res.certificate.lmax_min_used, 4)
        with tempfile.TemporaryDirectory() as td:
            for ext_name in ("out.json", "out.csv", "out.npz"):
                p = Path(td) / ext_name
                res.save(p)
                self.assertTrue(p.is_file() and p.stat().st_size > 20)


# =============================================================================
# Compiled C++/CUDA Numerical & Physics Verification Suite
# =============================================================================


@unittest.skipUnless(kp.is_compiled(), "_korringa C++/CUDA extension is not built yet")
class TestCompiledKorringaPhysics(unittest.TestCase):
    def test_01_math_special_selftest(self) -> None:
        res = kp.selftest()
        if isinstance(res, dict):
            self.assertTrue(res.get("passed", True))
            err = float(res.get("max_error", res.get("max_err", 0.0)))
            self.assertLess(err, 1e-10)
        else:
            self.assertLess(float(res), 1e-10)

    def test_02_analytic_2atom_dimer_exact_match(self) -> None:
        cl = kp.Cluster.dimer(
            bond_vec=(0.0, 0.0, 2.55),
            emitter="Cu",
            l_max=5,
            V0_eV=0.0,
            temperature_K=0.0,
            core_level="1s",
            z_surf=0.0,
        )
        # Heterogeneous emitter vs scatterer phase shifts verify per-atom atom_to_type routing
        dl = np.zeros((1, 2, 6), dtype=np.complex128)
        dl[0, 0, :3] = [0.45 + 0.01j, -0.22 + 0.005j, 0.08 + 0.002j]
        dl[0, 1, :3] = [0.31 + 0.02j, -0.15 + 0.004j, 0.05 + 0.001j]
        imfp_val = 8.0
        v0_val = 0.0
        ext = io_legacy.to_korringa_phase_table(
            {
                "energies_ext_eV": [200.0],
                "delta_l": dl,
                "radial_dipole_minus": [0.0],
                "radial_dipole_plus": [1.0 + 0.0j],
            },
            cluster=cl,
            v0_eV=v0_val,
            imfp_A=imfp_val,
        )
        th = np.linspace(0.0, 70.0, 15)
        res = kp.Simulation(
            cl,
            external_phases=ext,
            solver_config=kp.SolverConfig(formulation="forward", method="dense_lu", thermal_tmatrix=False),
            propagator_config=kp.PropagatorConfig(mode="pair_rtr", enable_k3_dedup=False),
            post_config=kp.PostConfig(
                pol_mode="fixed_linear", pol_theta_deg=0.0, pol_phi_deg=0.0, barrier_model="sharp_snell"
            ),
        ).polar_scan(ke_eV=200.0, theta_deg=th, phi_deg=0.0, device="cpu")

        ref = metrics.analytic_dimer_ped(
            bond_vec_A=cl.positions[1] - cl.positions[0],
            theta_ext_deg=th,
            phi_ext_deg=np.zeros_like(th),
            energy_ext_eV=200.0,
            delta_l_scatterer=dl[0, 1],
            delta_l_emitter=dl[0, 0],
            l_core=0,
            rad_minus=0.0j,
            rad_plus=1.0 + 0.0j,
            pol_vec=(0.0, 0.0, 1.0),
            V0_eV=v0_val,
            imfp_A=imfp_val,
            z_surf_A=0.0,
            mode="ms",
        )
        i_ref, i0_ref = ref["intensity"], ref["intensity_direct"]
        np.testing.assert_allclose(res.intensity / np.max(res.intensity), i_ref / np.max(i_ref), atol=1e-4)
        np.testing.assert_allclose(
            res.intensity_direct / np.max(res.intensity_direct), i0_ref / np.max(i0_ref), atol=1e-4
        )

    def test_03_cohen_fano_two_center_interference(self) -> None:
        pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.10]], dtype=np.float64)
        cl = kp.Cluster(
            pos, ["N", "N"], emitter_index=0, l_max=4, V0_eV=0.0, temperature_K=0.0, core_level="1s"
        )
        # Weak scatterer check so Cohen-Fano direct MO interference dominates cleanly
        dl = np.full((1, 2, 5), 1e-6 + 0.0j, dtype=np.complex128)
        e_list = [45.0, 85.0, 140.0, 210.0, 290.0]
        ext = io_legacy.to_korringa_phase_table(
            {"energies_ext_eV": e_list, "delta_l": np.repeat(dl, len(e_list), axis=0)},
            cluster=cl,
            v0_eV=0.0,
            imfp_A=100.0,
        )
        post = kp.PostConfig(
            pol_mode="fixed_linear", pol_theta_deg=0.0, pol_phi_deg=0.0, barrier_model="sharp_snell"
        )
        c_norm = 1.0 / math.sqrt(2.0)
        for bonding, sign, form in (
            (True, 1.0, "forward"),
            (False, -1.0, "forward"),
            (True, 1.0, "reciprocity"),
        ):
            orb = kp.MolecularOrbital.sigma_dimer(atom_a=0, atom_b=1, bonding=bonding, core_level="1s")
            res = kp.Simulation(
                cl,
                initial_state=orb,
                external_phases=ext,
                solver_config=kp.SolverConfig(formulation=form, method="dense_lu", thermal_tmatrix=False),
                post_config=post,
            ).energy_scan(energies_eV=e_list, theta_deg=15.0, phi_deg=0.0, device="cpu")
            ref = np.array(
                [
                    metrics.analytic_cohen_fano_dimer(
                        pos[1] - pos[0],
                        [15.0],
                        [0.0],
                        ev,
                        coeff_0=c_norm,
                        coeff_1=sign * c_norm,
                        pol_vec=(0.0, 0.0, 1.0),
                        imfp_A=100.0,
                        z_surf_A=cl.z_surf,
                    )[0]
                    for ev in e_list
                ]
            )
            np.testing.assert_allclose(res.intensity / np.max(res.intensity), ref / np.max(ref), atol=1e-4)

    def test_04_forward_equals_reciprocity_exactness(self) -> None:
        # 1. Single-emitter Cu(111)
        cu = kp.cu_111(radius=4.8, emitter_depth_layers=1, l_max=6)
        th = np.linspace(0.0, 70.0, 15)
        r_fwd = kp.polar_scan(
            cu, ke_eV=150.0, theta_deg=th, phi_deg=0.0, formulation="forward", method="dense_lu", device="cpu"
        )
        r_rec = kp.polar_scan(
            cu,
            ke_eV=150.0,
            theta_deg=th,
            phi_deg=0.0,
            formulation="reciprocity",
            method="dense_lu",
            device="cpu",
        )
        np.testing.assert_allclose(r_rec.intensity, r_fwd.intensity, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(r_rec.intensity_direct, r_fwd.intensity_direct, rtol=1e-5, atol=1e-8)
        self.assertLess(metrics.pendry_r_factor(th, r_rec.intensity, r_fwd.intensity, vi=10.0), 1e-4)
        self.assertLess(metrics.nrmse(r_rec.intensity, r_fwd.intensity), 1e-5)

        # 2. Multi-depth slab: Reciprocity == weighted incoherent sum of Forward runs
        slab_cl = slab.carve_slab("Cu(111)", kinetic_energy_eV=150.0, radius_A=4.8, l_max=6)
        em_idx = list(slab_cl.emitter.emitter_indices or [0])[:3]
        em_w = np.asarray((slab_cl.emitter.emitter_weights or [1.0])[: len(em_idx)], dtype=np.float64)
        em_w = em_w / np.sum(em_w)
        slab_cl.emitter = kp.Emitter.from_core_level(
            "3p", atom_index=em_idx[0], emitter_indices=em_idx, emitter_weights=em_w.tolist()
        )

        r_multi = kp.polar_scan(
            slab_cl,
            ke_eV=150.0,
            theta_deg=th,
            phi_deg=0.0,
            formulation="reciprocity",
            method="dense_lu",
            store_per_emitter=True,
            device="cpu",
        )
        acc_i = np.zeros_like(r_multi.intensity)
        acc_i0 = np.zeros_like(r_multi.intensity_direct)
        for k, (idx, w) in enumerate(zip(em_idx, em_w)):
            single_cl = slab_cl.with_emitter(idx, core_level="3p")
            r_k = kp.polar_scan(
                single_cl,
                ke_eV=150.0,
                theta_deg=th,
                phi_deg=0.0,
                formulation="forward",
                method="dense_lu",
                device="cpu",
            )
            acc_i += w * r_k.intensity
            acc_i0 += w * r_k.intensity_direct
            if r_multi.per_emitter_intensity is not None:
                pe_k = np.asarray(r_multi.per_emitter_intensity).reshape(-1, th.size)[k]
                np.testing.assert_allclose(pe_k, r_k.intensity, rtol=1e-4, atol=1e-7)
        np.testing.assert_allclose(r_multi.intensity, acc_i, rtol=1e-4, atol=1e-7)
        np.testing.assert_allclose(r_multi.intensity_direct, acc_i0, rtol=1e-4, atol=1e-7)

        # 3. Multi-element MgO(001)
        mgo = kp.mgo_001(radius=4.8, emitter_symbol="O", core_level="1s", l_max=6)
        m_fwd = kp.polar_scan(
            mgo, ke_eV=200.0, theta_deg=th, formulation="forward", method="dense_lu", device="cpu"
        )
        m_rec = kp.polar_scan(
            mgo, ke_eV=200.0, theta_deg=th, formulation="reciprocity", method="dense_lu", device="cpu"
        )
        np.testing.assert_allclose(m_rec.intensity, m_fwd.intensity, rtol=1e-5, atol=1e-8)

    def test_05_shell_gemm_equals_pair_rtr(self) -> None:
        cu = kp.cu_111(radius=5.2, emitter_depth_layers=1, l_max=6)
        th = np.linspace(0.0, 70.0, 15)
        r_rtr = kp.polar_scan(
            cu, ke_eV=180.0, theta_deg=th, propagator="pair_rtr", method="fgmres_p3", device="cpu"
        )
        r_sh = kp.polar_scan(
            cu, ke_eV=180.0, theta_deg=th, propagator="shell_gemm", method="fgmres_p3", device="cpu"
        )
        np.testing.assert_allclose(r_sh.intensity, r_rtr.intensity, rtol=1e-4, atol=1e-6)

    def test_06_solver_methods_parity(self) -> None:
        cu = kp.cu_111(radius=4.8, emitter_depth_layers=1, l_max=6)
        th = np.linspace(0.0, 60.0, 13)
        r_lu = kp.polar_scan(cu, ke_eV=300.0, theta_deg=th, method="dense_lu", device="cpu")
        r_p3 = kp.polar_scan(cu, ke_eV=300.0, theta_deg=th, method="fgmres_p3", device="cpu")
        r_p2 = kp.polar_scan(cu, ke_eV=300.0, theta_deg=th, method="fgmres_p2", device="cpu")
        r_cbs = kp.polar_scan(cu, ke_eV=300.0, theta_deg=th, method="cbs", device="cpu")
        for other in (r_p3, r_p2, r_cbs):
            np.testing.assert_allclose(other.intensity, r_lu.intensity, rtol=5e-3, atol=1e-5)

    def test_07_adaptive_lmax_error_certificate(self) -> None:
        cu = kp.cu_111(radius=5.0, emitter_depth_layers=1, l_max=14)
        th = np.linspace(0.0, 70.0, 15)
        r_full = kp.polar_scan(
            cu, ke_eV=150.0, theta_deg=th, adaptive_lmax=False, method="dense_lu", device="cpu"
        )
        r_adp = kp.polar_scan(
            cu, ke_eV=150.0, theta_deg=th, adaptive_lmax=True, method="dense_lu", device="cpu"
        )
        cert = r_adp.certificate
        self.assertGreater(cert.dof_compression_ratio, 1.0)
        self.assertGreaterEqual(cert.lmax_min_used, 4)
        self.assertLess(cert.lmax_min_used, 14)
        rel_diff = np.max(np.abs(r_adp.intensity - r_full.intensity)) / max(np.max(r_full.intensity), 1e-12)
        self.assertLess(rel_diff, 1e-2)

    def test_08_fmm_converges_to_rtr(self) -> None:
        cu = kp.cu_111(radius=6.8, emitter_depth_layers=1, l_max=5)
        th = np.linspace(0.0, 60.0, 9)
        r_exact = kp.polar_scan(
            cu, ke_eV=250.0, theta_deg=th, propagator="pair_rtr", method="fgmres_p3", device="cpu"
        )
        errs = []
        bounds = []
        for p_ord in (6, 10, 14):
            r_fmm = kp.Simulation(
                cu, fmm_config=kp.FmmConfig(leaf_max_atoms=8, multipole_order=p_ord)
            ).polar_scan(ke_eV=250.0, theta_deg=th, propagator="fmm", method="fgmres_p3", device="cpu")
            rel_err = float(np.max(np.abs(r_fmm.intensity - r_exact.intensity)) / np.max(r_exact.intensity))
            errs.append(rel_err)
            bounds.append(r_fmm.certificate.fmm_multipole_bound)
        self.assertLess(errs[-1], 2e-2)
        self.assertLessEqual(bounds[-1], bounds[0] + 1e-12)

    def test_09_core_hole_screening_and_dynamic_v0(self) -> None:
        cu = kp.cu_111(radius=4.5, emitter_depth_layers=1, l_max=5)
        pot_neu = kp.compute_potential(cu, potential_config=kp.PotentialConfig(emitter_screening="neutral"))
        pot_zp1 = kp.compute_potential(
            cu, potential_config=kp.PotentialConfig(emitter_screening="z_plus_one")
        )
        e_grid = [50.0, 150.0, 350.0]
        ph_neu = kp.compute_phase_shifts(
            cu,
            pot_neu,
            e_grid,
            potential_config=kp.PotentialConfig(emitter_screening="neutral", v0_model="constant"),
        )
        ph_zp1 = kp.compute_phase_shifts(
            cu,
            pot_zp1,
            e_grid,
            potential_config=kp.PotentialConfig(
                emitter_screening="z_plus_one", v0_model="hedin_lundqvist_dynamic"
            ),
        )
        self.assertFalse(
            np.allclose(ph_neu["delta_l"][0, cu.emitter_index], ph_zp1["delta_l"][0, cu.emitter_index])
        )
        v0_dyn = np.asarray(ph_zp1["v0_per_energy_eV"], dtype=np.float64)
        self.assertGreater(float(np.ptp(v0_dyn)), 0.01)

    def test_10_smooth_dft_barrier_and_snell_limit(self) -> None:
        cu = kp.cu_111(radius=4.2, emitter_depth_layers=1, l_max=5)
        dft = dft_io.build_synthetic_dft_slab(cu, nx=8, ny=8, nz=24, v0_eV=10.5)
        t_low, r_low = kp.eval_smooth_barrier_1d(
            12.0, 0.2, 10.5, 0.0, kp.PostConfig(barrier_model="smooth_dft"), dft
        )
        t_hi, r_hi = kp.eval_smooth_barrier_1d(
            500.0, 0.2, 10.5, 0.0, kp.PostConfig(barrier_model="smooth_dft"), dft
        )
        self.assertGreater(abs(t_hi), 0.90)
        self.assertLess(abs(r_hi), abs(r_low) + 1e-6)

        th = np.linspace(0.0, 60.0, 9)
        r_dft = kp.Simulation(cu, dft_grid=dft).polar_scan(
            ke_eV=400.0, theta_deg=th, v0_model="dft_projected", barrier_model="smooth_dft", device="cpu"
        )
        r_snell = kp.Simulation(cu).polar_scan(
            ke_eV=400.0, theta_deg=th, barrier_model="sharp_snell", device="cpu"
        )
        self.assertLess(metrics.pendry_r_factor(th, r_dft.intensity, r_snell.intensity, vi=10.0), 0.15)
        self.assertLess(metrics.nrmse(r_dft.intensity, r_snell.intensity), 0.15)

    def test_11_symmetry_domain_averaging_restores_c3v(self) -> None:
        cu = slab.carve_slab("Cu(111)", kinetic_energy_eV=200.0, radius_A=4.5, l_max=5)
        sim = kp.Simulation(cu, domain_rotations="C3v")
        res = sim.stereographic_scan(
            ke_eV=200.0,
            n_theta=6,
            theta_max_deg=60.0,
            n_phi=12,
            phi_max_deg=330.0,
            store_per_emitter=True,
            device="cpu",
        )
        # Rotating by 120 deg (index shift by +4 in n_phi=12 grid) must leave pattern invariant
        np.testing.assert_allclose(res.intensity, np.roll(res.intensity, 4, axis=1), rtol=1e-4, atol=1e-6)
        self.assertIsNotNone(res.per_emitter_intensity)
        pe_3d = res.per_emitter_intensity.reshape(-1, 6, 12)
        np.testing.assert_allclose(pe_3d, np.roll(pe_3d, 4, axis=2), rtol=1e-4, atol=1e-6)

    def test_12_energy_warm_start_omp_and_cuda_parity(self) -> None:
        cu = kp.cu_111(radius=4.5, emitter_depth_layers=1, l_max=5)
        e_arr = [120.0, 128.0, 136.0]
        r_warm = kp.energy_scan(
            cu,
            energies_eV=e_arr,
            theta_deg=20.0,
            method="fgmres_p3",
            device="cpu",
            solver_config=kp.SolverConfig(method="fgmres_p3", warm_start=True),
        )
        r_cold = kp.energy_scan(
            cu,
            energies_eV=e_arr,
            theta_deg=20.0,
            method="fgmres_p3",
            device="cpu",
            solver_config=kp.SolverConfig(method="fgmres_p3", warm_start=False),
        )
        np.testing.assert_allclose(r_warm.intensity, r_cold.intensity, rtol=1e-4, atol=1e-6)

        # OpenMP 1T vs 20T bit-level / numerical parity via clean subprocesses
        snippet = (
            "import json, sys; sys.path.insert(0, %r); import korringa as kp, numpy as np; "
            "cu = kp.cu_111(radius=4.5, emitter_depth_layers=1, l_max=5); "
            "res = kp.polar_scan(cu, ke_eV=200.0, theta_deg=np.linspace(0, 60, 13), method='fgmres_p3', device='cpu'); "
            "print(json.dumps(res.intensity.tolist()))"
        ) % str(_PY_DIR)
        r_1t = subprocess.run(
            [sys.executable, "-c", snippet],
            env={**os.environ, "OMP_NUM_THREADS": "1"},
            capture_output=True,
            text=True,
            check=True,
        )
        r_20t = subprocess.run(
            [sys.executable, "-c", snippet],
            env={**os.environ, "OMP_NUM_THREADS": "20"},
            capture_output=True,
            text=True,
            check=True,
        )
        arr_1t = np.asarray(json.loads(r_1t.stdout), dtype=np.float64)
        arr_20t = np.asarray(json.loads(r_20t.stdout), dtype=np.float64)
        np.testing.assert_allclose(arr_20t, arr_1t, rtol=1e-5, atol=1e-8)

        info = kp.backend_info()
        if info.get("cuda_available", False):
            th = np.linspace(0.0, 60.0, 13)
            r_cpu = kp.polar_scan(cu, ke_eV=200.0, theta_deg=th, method="dense_lu", device="cpu")
            r_gpu = kp.polar_scan(cu, ke_eV=200.0, theta_deg=th, method="dense_lu", device="gpu")
            np.testing.assert_allclose(r_gpu.intensity, r_cpu.intensity, rtol=1e-4, atol=1e-6)

    def test_13_edgedp_high_ke_parity(self) -> None:
        cu = kp.cu_111(radius=4.5, emitter_depth_layers=1, l_max=6)
        th = np.linspace(0.0, 60.0, 11)
        r_rtr = kp.polar_scan(
            cu, ke_eV=450.0, theta_deg=th, propagator="pair_rtr", method="dense_lu", device="cpu"
        )
        r_edp = kp.polar_scan(
            cu,
            ke_eV=450.0,
            theta_deg=th,
            propagator="edgedp",
            propagator_config=kp.PropagatorConfig(mode="edgedp", ra_nu=3, max_scattering_order=6),
            device="cpu",
        )
        self.assertLess(metrics.pendry_r_factor(th, r_edp.intensity, r_rtr.intensity, vi=10.0), 0.15)
        self.assertLess(metrics.nrmse(r_edp.intensity, r_rtr.intensity), 0.15)

    def test_14_cli_and_exporters_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_p = Path(td) / "cfg.json"
            out_json = Path(td) / "out.json"
            out_csv = Path(td) / "out.csv"
            out_npz = Path(td) / "out.npz"
            cfg = {
                "cluster": {"builder": "cu_111", "radius": 4.5, "shape": "paraboloid", "l_max": 5},
                "scan": {
                    "type": "polar",
                    "energy_eV": 150.0,
                    "theta_min_deg": 0.0,
                    "theta_max_deg": 40.0,
                    "theta_step_deg": 10.0,
                },
                "solver": {"formulation": "auto", "method": "auto", "device": "cpu"},
                "output": [str(out_json), str(out_csv), str(out_npz)],
            }
            cfg_p.write_text(json.dumps(cfg))
            env = {**os.environ, "PYTHONPATH": str(_PY_DIR)}
            proc = subprocess.run(
                [sys.executable, "-m", "korringa", "run", str(cfg_p)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
            loaded = json.loads(out_json.read_text())
            self.assertIn("timings", loaded)
            self.assertIn("certificates", loaded)
            self.assertTrue(out_csv.is_file() and out_npz.is_file())

    def test_15_gpu_fmm_and_reciprocity_parity(self) -> None:
        """Verify device-resident GPU FMM & Reciprocity match CPU/RTR baselines with <= 0.5 MiB VRAM growth."""
        if not kp.backend_info().get("cuda_available", False):
            self.skipTest("CUDA GPU not available")

        # Carve a ~53-atom multi-depth Cu(111) hemisphere slab (sufficient depth & radius for V-list M2L)
        sl_multi = slab.carve_slab(
            "Cu(111)", kinetic_energy_eV=200.0, radius_A=6.4, depth_A=6.4, shape="hemisphere", l_max=5
        )
        self.assertGreaterEqual(sl_multi.n_atoms, 40)
        self.assertLessEqual(sl_multi.n_atoms, 80)
        em_list = list(sl_multi.emitter.emitter_indices or [sl_multi.emitter_index])
        self.assertGreaterEqual(len(em_list), 2)

        sl_single = sl_multi.with_emitter(em_list[1], core_level="3p")
        th = np.linspace(0.0, 60.0, 13)
        fmm_cfg = kp.FmmConfig(leaf_max_atoms=8, multipole_order=14, imfp_prune_tau=1e-5)
        solv_fgmres = kp.SolverConfig(method="fgmres_p3", tol=1e-5)

        # Single-emitter deep site: GPU FMM (Forward & Reciprocity) vs CPU FMM vs Exact PairRTR
        r_rtr_ref = kp.Simulation(sl_single, solver_config=solv_fgmres).polar_scan(
            ke_eV=200.0, theta_deg=th, propagator="pair_rtr", formulation="forward", device="cpu"
        )
        r_cpu_fmm = kp.Simulation(sl_single, fmm_config=fmm_cfg, solver_config=solv_fgmres).polar_scan(
            ke_eV=200.0, theta_deg=th, propagator="fmm", formulation="forward", device="cpu"
        )
        r_gpu_fmm_fwd = kp.Simulation(sl_single, fmm_config=fmm_cfg, solver_config=solv_fgmres).polar_scan(
            ke_eV=200.0, theta_deg=th, propagator="fmm", formulation="forward", device="gpu"
        )
        r_gpu_fmm_rec = kp.Simulation(sl_single, fmm_config=fmm_cfg, solver_config=solv_fgmres).polar_scan(
            ke_eV=200.0, theta_deg=th, propagator="fmm", formulation="reciprocity", device="gpu"
        )

        self.assertIn("CUDA", r_gpu_fmm_fwd.simd_isa_used)
        self.assertIn("CUDA", r_gpu_fmm_rec.simd_isa_used)
        self.assertIn("Fmm", r_gpu_fmm_fwd.propagator_used)
        self.assertLess(
            metrics.pendry_r_factor(th, r_gpu_fmm_fwd.intensity, r_cpu_fmm.intensity, vi=10.0), 1e-6
        )
        self.assertLess(metrics.nrmse(r_gpu_fmm_fwd.intensity, r_cpu_fmm.intensity), 1e-4)
        self.assertLess(
            metrics.pendry_r_factor(th, r_gpu_fmm_fwd.intensity, r_rtr_ref.intensity, vi=10.0), 1e-6
        )
        self.assertLess(metrics.nrmse(r_gpu_fmm_fwd.intensity, r_rtr_ref.intensity), 1e-4)
        self.assertLess(
            metrics.pendry_r_factor(th, r_gpu_fmm_rec.intensity, r_gpu_fmm_fwd.intensity, vi=10.0), 1e-6
        )
        self.assertLess(metrics.nrmse(r_gpu_fmm_rec.intensity, r_gpu_fmm_fwd.intensity), 1e-4)

        # Multi-depth emitter slab: GPU Reciprocity (PairRTR & FMM) vs CPU Reciprocity & Forward
        r_multi_fwd = kp.Simulation(sl_multi, solver_config=solv_fgmres).polar_scan(
            ke_eV=200.0, theta_deg=th, propagator="pair_rtr", formulation="forward", device="cpu"
        )
        r_multi_cpu_rec = kp.Simulation(sl_multi, solver_config=solv_fgmres).polar_scan(
            ke_eV=200.0, theta_deg=th, propagator="pair_rtr", formulation="reciprocity", device="cpu"
        )
        r_multi_gpu_rec = kp.Simulation(sl_multi, solver_config=solv_fgmres).polar_scan(
            ke_eV=200.0, theta_deg=th, propagator="pair_rtr", formulation="reciprocity", device="gpu"
        )
        r_multi_gpu_fmm_rec = kp.Simulation(
            sl_multi, fmm_config=fmm_cfg, solver_config=solv_fgmres
        ).polar_scan(ke_eV=200.0, theta_deg=th, propagator="fmm", formulation="reciprocity", device="gpu")

        self.assertIn("CUDA", r_multi_gpu_rec.simd_isa_used)
        self.assertIn("CUDA", r_multi_gpu_fmm_rec.simd_isa_used)
        self.assertLess(
            metrics.pendry_r_factor(th, r_multi_gpu_rec.intensity, r_multi_cpu_rec.intensity, vi=10.0), 1e-6
        )
        self.assertLess(metrics.nrmse(r_multi_gpu_rec.intensity, r_multi_cpu_rec.intensity), 1e-4)
        self.assertLess(
            metrics.pendry_r_factor(th, r_multi_gpu_rec.intensity, r_multi_fwd.intensity, vi=10.0), 1e-6
        )
        self.assertLess(metrics.nrmse(r_multi_gpu_rec.intensity, r_multi_fwd.intensity), 1e-4)
        self.assertLess(
            metrics.pendry_r_factor(th, r_multi_gpu_fmm_rec.intensity, r_multi_fwd.intensity, vi=10.0), 1e-6
        )
        self.assertLess(metrics.nrmse(r_multi_gpu_fmm_rec.intensity, r_multi_fwd.intensity), 1e-4)

        # Repeated solve VRAM stability check after pool warmup
        gc.collect()
        vram_before = float(kp.backend_info().get("vram_used_mib", 0.0))
        for _ in range(10):
            kp.Simulation(sl_single, fmm_config=fmm_cfg, solver_config=solv_fgmres).polar_scan(
                ke_eV=200.0, theta_deg=th, propagator="fmm", formulation="forward", device="gpu"
            )
            kp.Simulation(sl_multi, solver_config=solv_fgmres).polar_scan(
                ke_eV=200.0, theta_deg=th, propagator="pair_rtr", formulation="reciprocity", device="gpu"
            )
        gc.collect()
        vram_after = float(kp.backend_info().get("vram_used_mib", 0.0))
        self.assertLessEqual(vram_after - vram_before, 0.5)

    def test_16_imfp_pruned_cell_list_rtr_parity(self) -> None:
        """Verify O(N) SpatialCellGrid K5 IMFP pruning matches exact RTR/ShellGEMM and CPU Auto N>=400 FMM gate."""
        cu_small = kp.cu_111(radius=8.0, emitter_depth_layers=1, l_max=4)  # 137 atoms (< 150)
        cu_ext = kp.cu_111(radius=8.4, emitter_depth_layers=1, l_max=4)  # 155 atoms (>= 150)
        self.assertLess(cu_small.n_atoms, 150)
        self.assertGreaterEqual(cu_ext.n_atoms, 150)
        self.assertLessEqual(cu_ext.n_atoms, 220)

        th = np.linspace(0.0, 60.0, 13)
        r_rtr_pruned = kp.polar_scan(
            cu_ext,
            ke_eV=150.0,
            theta_deg=th,
            method="fgmres_p3",
            device="cpu",
            propagator_config=kp.PropagatorConfig(mode="pair_rtr", enable_k5_prune=True, prune_tau=1e-6),
        )
        r_rtr_exact = kp.polar_scan(
            cu_ext,
            ke_eV=150.0,
            theta_deg=th,
            method="fgmres_p3",
            device="cpu",
            propagator_config=kp.PropagatorConfig(mode="pair_rtr", enable_k5_prune=False),
        )
        r_shell_exact = kp.polar_scan(
            cu_ext,
            ke_eV=150.0,
            theta_deg=th,
            method="fgmres_p3",
            device="cpu",
            propagator_config=kp.PropagatorConfig(mode="shell_gemm", enable_k5_prune=False),
        )
        r_shell_pruned = kp.polar_scan(
            cu_ext,
            ke_eV=150.0,
            theta_deg=th,
            method="fgmres_p3",
            device="cpu",
            propagator_config=kp.PropagatorConfig(mode="shell_gemm", enable_k5_prune=True, prune_tau=1e-6),
        )

        self.assertLess(
            metrics.pendry_r_factor(th, r_rtr_pruned.intensity, r_rtr_exact.intensity, vi=10.0), 1e-5
        )
        self.assertLess(metrics.nrmse(r_rtr_pruned.intensity, r_rtr_exact.intensity), 1e-4)
        self.assertLess(
            metrics.pendry_r_factor(th, r_rtr_pruned.intensity, r_shell_exact.intensity, vi=10.0), 1e-5
        )
        self.assertLess(metrics.nrmse(r_rtr_pruned.intensity, r_shell_exact.intensity), 1e-4)
        self.assertLess(
            metrics.pendry_r_factor(th, r_shell_pruned.intensity, r_rtr_exact.intensity, vi=10.0), 1e-5
        )
        self.assertLess(metrics.nrmse(r_shell_pruned.intensity, r_rtr_exact.intensity), 1e-4)

        # CPU Auto crossover raised from 150 to 400: n_atoms < 400 -> PairRTR, explicit fmm -> FmmOctree
        r_auto_small = kp.polar_scan(
            cu_small, ke_eV=150.0, theta_deg=th, propagator="auto", method="fgmres_p3", device="cpu"
        )
        r_auto_ext = kp.polar_scan(
            cu_ext, ke_eV=150.0, theta_deg=th, propagator="auto", method="fgmres_p3", device="cpu"
        )
        r_fmm_ext = kp.polar_scan(
            cu_ext, ke_eV=150.0, theta_deg=th, propagator="fmm", method="fgmres_p3", device="cpu"
        )
        self.assertEqual(r_auto_small.propagator_used, "PairRTR")
        self.assertEqual(r_auto_ext.propagator_used, "PairRTR")
        self.assertEqual(r_fmm_ext.propagator_used, "FmmOctree")

    def test_17_static_vs_zpm_and_einstein_surface_thermal(self) -> None:
        """Verify Static vs ZPM T=0 separation, Debye/Einstein equipartition, SurfaceDebye, and GPU parity."""
        u2_static = kp.compute_debye_u2_3d(63.546, 343.0, 0.0, include_zpm=False)
        u2_zpm = kp.compute_debye_u2_3d(63.546, 343.0, 0.0, include_zpm=True)
        self.assertEqual(u2_static, 0.0)
        self.assertGreater(u2_zpm, 0.0)

        # High-temperature equipartition equivalence: Theta_E = Theta_D / sqrt(3)
        u2_debye_ht = kp.compute_debye_u2_3d(63.546, 343.0, 5000.0, include_zpm=True)
        u2_einst_ht = kp.compute_einstein_u2_3d(63.546, 343.0 / math.sqrt(3.0), 5000.0, include_zpm=True)
        self.assertLess(abs(u2_einst_ht - u2_debye_ht) / u2_debye_ht, 1e-3)

        cl_300 = kp.cu_111(radius=4.5, emitter_depth_layers=2, l_max=5, temperature_K=300.0)
        cl_0 = kp.cu_111(radius=4.5, emitter_depth_layers=2, l_max=5, temperature_K=0.0)
        th = np.linspace(0.0, 65.0, 14)

        r_static_300 = kp.polar_scan(
            cl_300,
            ke_eV=150.0,
            theta_deg=th,
            method="fgmres_p3",
            device="cpu",
            potential_config=kp.PotentialConfig(l_max=5, thermal_model="static"),
        )
        r_no_zpm_0 = kp.polar_scan(
            cl_0,
            ke_eV=150.0,
            theta_deg=th,
            method="fgmres_p3",
            device="cpu",
            potential_config=kp.PotentialConfig(l_max=5, thermal_model="brouder_debye", include_zpm=False),
        )
        self.assertLess(
            metrics.pendry_r_factor(th, r_static_300.intensity, r_no_zpm_0.intensity, vi=10.0), 1e-12
        )
        self.assertLess(metrics.nrmse(r_static_300.intensity, r_no_zpm_0.intensity), 1e-12)

        r_zpm_0 = kp.polar_scan(
            cl_0,
            ke_eV=150.0,
            theta_deg=th,
            method="fgmres_p3",
            device="cpu",
            potential_config=kp.PotentialConfig(l_max=5, thermal_model="brouder_debye", include_zpm=True),
        )
        self.assertGreater(metrics.nrmse(r_zpm_0.intensity, r_static_300.intensity), 1e-4)

        # Monotonic temperature ladder: 0 K static < 0 K ZPM < 77 K < 300 K < 600 K
        temps = [77.0, 300.0, 600.0]
        u2_vals = [0.0, u2_zpm] + [kp.compute_debye_u2_3d(63.546, 343.0, t, include_zpm=True) for t in temps]
        for lo, hi in zip(u2_vals[:-1], u2_vals[1:]):
            self.assertGreater(hi, lo)

        pot_data = kp.compute_potential(cl_300, potential_config=kp.PotentialConfig(l_max=5))
        phases = kp.compute_phase_shifts(
            cl_300, pot_data, [150.0], potential_config=kp.PotentialConfig(l_max=5)
        )
        diff_norms = []
        for _idx, (t_val, mod_name, zpm_flag) in enumerate(
            [
                (0.0, "static", False),
                (0.0, "brouder_debye", True),
                (77.0, "brouder_debye", True),
                (300.0, "brouder_debye", True),
                (600.0, "brouder_debye", True),
            ]
        ):
            tm = kp.compute_tmatrix(
                phases,
                cl_300,
                temperature_K=t_val,
                potential_config=kp.PotentialConfig(l_max=5, thermal_model=mod_name, include_zpm=zpm_flag),
            )
            diff_norms.append(float(np.linalg.norm(tm["t_bare"] - tm["t_thermal"])))
        for lo, hi in zip(diff_norms[:-1], diff_norms[1:]):
            self.assertGreater(hi, lo)

        cl_600 = kp.cu_111(radius=4.5, emitter_depth_layers=2, l_max=5, temperature_K=600.0)
        r_600 = kp.polar_scan(
            cl_600,
            ke_eV=150.0,
            theta_deg=th,
            method="fgmres_p3",
            device="cpu",
            potential_config=kp.PotentialConfig(l_max=5, thermal_model="brouder_debye", include_zpm=True),
        )
        self.assertLess(float(np.std(r_600.chi)), float(np.std(r_static_300.chi)))

        # Depth-dependent SurfaceDebyeBrouder: surface layer has larger <u^2>_3D than deep bulk layer
        tm_surf = kp.compute_tmatrix(
            phases,
            cl_300,
            temperature_K=300.0,
            potential_config=kp.PotentialConfig(
                l_max=5,
                thermal_model="surface_debye_brouder",
                surface_debye_ratio=0.7,
                surface_decay_length_A=2.5,
            ),
        )
        u2_surf_types = np.asarray(tm_surf["u2_3d_A2"], dtype=np.float64)
        a2t = np.asarray(tm_surf["atom_to_type"], dtype=np.int32)
        i_top = int(np.argmax(cl_300.positions[:, 2]))
        i_bot = int(np.argmin(cl_300.positions[:, 2]))
        self.assertGreater(len(u2_surf_types), 1)
        self.assertGreater(u2_surf_types[a2t[i_top]], u2_surf_types[a2t[i_bot]])

        # Verify Einstein and SurfaceDebye models end-to-end on CPU and (when available) GPU
        for tmodel in ("brouder_einstein", "surface_debye_brouder"):
            pot_cfg = kp.PotentialConfig(l_max=5, thermal_model=tmodel, device="cpu")
            r_cpu = kp.polar_scan(
                cl_300,
                ke_eV=150.0,
                theta_deg=th,
                method="fgmres_p3",
                device="cpu",
                potential_config=pot_cfg,
            )
            self.assertTrue(np.all(np.isfinite(r_cpu.intensity)))
            self.assertGreater(metrics.nrmse(r_cpu.intensity, r_static_300.intensity), 1e-4)
            if kp.gpu_info().get("cuda_available", False):
                pot_gpu = kp.PotentialConfig(l_max=5, thermal_model=tmodel, device="gpu")
                r_gpu = kp.polar_scan(
                    cl_300,
                    ke_eV=150.0,
                    theta_deg=th,
                    method="fgmres_p3",
                    device="gpu",
                    potential_config=pot_gpu,
                )
                self.assertLess(metrics.pendry_r_factor(th, r_gpu.intensity, r_cpu.intensity, vi=10.0), 1e-8)
                self.assertLess(metrics.nrmse(r_gpu.intensity, r_cpu.intensity), 1e-6)

    def test_18_correlated_debye_waller_edges_and_farfield(self) -> None:
        """Verify Beni-Platzman CDW MSRD limits, edge weights across solvers/energies, and farfield_dw_correlated."""
        u2_cu = kp.compute_debye_u2_3d(63.546, 343.0, 300.0, include_zpm=True)
        uncorr_1d_pair = (2.0 / 3.0) * u2_cu
        msrd_0 = kp.compute_correlated_debye_msrd(1e-5, 63.546, 63.546, 343.0, 300.0, 8.96, True)
        msrd_nn = kp.compute_correlated_debye_msrd(2.556, 63.546, 63.546, 343.0, 300.0, 8.96, True)
        msrd_far = kp.compute_correlated_debye_msrd(200.0, 63.546, 63.546, 343.0, 300.0, 8.96, True)
        self.assertLess(msrd_0, 1e-10)
        self.assertGreater(msrd_nn, 0.0)
        self.assertLess(msrd_nn, uncorr_1d_pair)
        self.assertLess(abs(msrd_far - uncorr_1d_pair) / uncorr_1d_pair, 0.02)

        cl = kp.cu_111(radius=4.5, emitter_depth_layers=2, l_max=5, temperature_K=300.0)
        th = np.linspace(0.0, 65.0, 14)

        r_static = kp.polar_scan(
            cl,
            ke_eV=150.0,
            theta_deg=th,
            method="fgmres_p3",
            device="cpu",
            potential_config=kp.PotentialConfig(l_max=5, thermal_model="static"),
        )
        r_cdw_rtr = kp.polar_scan(
            cl,
            ke_eV=150.0,
            theta_deg=th,
            method="fgmres_p3",
            device="cpu",
            potential_config=kp.PotentialConfig(l_max=5, thermal_model="correlated_debye_edge"),
            propagator_config=kp.PropagatorConfig(mode="pair_rtr"),
        )
        r_cdw_shell = kp.polar_scan(
            cl,
            ke_eV=150.0,
            theta_deg=th,
            method="fgmres_p3",
            device="cpu",
            potential_config=kp.PotentialConfig(l_max=5, thermal_model="correlated_debye_edge"),
            propagator_config=kp.PropagatorConfig(mode="shell_gemm"),
        )
        self.assertTrue(np.all(np.isfinite(r_cdw_rtr.intensity)) and np.all(r_cdw_rtr.intensity > 0.0))
        self.assertGreater(metrics.nrmse(r_cdw_rtr.intensity, r_static.intensity), 1e-4)
        self.assertLess(
            metrics.pendry_r_factor(th, r_cdw_shell.intensity, r_cdw_rtr.intensity, vi=10.0), 1e-6
        )
        self.assertLess(metrics.nrmse(r_cdw_shell.intensity, r_cdw_rtr.intensity), 1e-5)

        r_ff_cdw = kp.polar_scan(
            cl,
            ke_eV=150.0,
            theta_deg=th,
            method="fgmres_p3",
            device="cpu",
            potential_config=kp.PotentialConfig(l_max=5, thermal_model="static"),
            post_config=kp.PostConfig(farfield_dw_correlated=True),
        )
        self.assertTrue(np.all(np.isfinite(r_ff_cdw.intensity)))
        self.assertGreater(metrics.nrmse(r_ff_cdw.intensity, r_static.intensity), 1e-4)

        # Multi-energy scan triggering update_rtr_energy with enable_cdw_edges=True
        r_en = kp.simulate(
            cl,
            energies_eV=[120.0, 180.0],
            theta_deg=th,
            phi_deg=np.zeros_like(th),
            solver_config=kp.SolverConfig(method="fgmres_p3", device="cpu"),
            potential_config=kp.PotentialConfig(l_max=5, thermal_model="correlated_debye_edge"),
            propagator_config=kp.PropagatorConfig(mode="pair_rtr"),
        )
        self.assertEqual(r_en.intensity.shape, (2, th.size))
        self.assertTrue(np.all(np.isfinite(r_en.intensity)) and np.all(r_en.intensity > 0.0))

    def test_19_monte_carlo_frozen_phonon_convergence(self) -> None:
        """Verify Monte Carlo Frozen-Phonon displacement ensembles and convergence toward Brouder."""
        cl = kp.cu_111(radius=4.5, emitter_depth_layers=2, l_max=4, temperature_K=300.0)
        du1, _ = kp.sample_atomic_displacements(
            cl,
            kp.MonteCarloThermalConfig(mode="isotropic_debye", n_configs=512, seed=123, temperature_K=300.0),
        )
        du2, _ = kp.sample_atomic_displacements(
            cl,
            kp.MonteCarloThermalConfig(mode="isotropic_debye", n_configs=512, seed=123, temperature_K=300.0),
        )
        np.testing.assert_array_equal(du1, du2)

        du_zero, _ = kp.sample_atomic_displacements(
            cl,
            kp.MonteCarloThermalConfig(
                mode="isotropic_debye", n_configs=8, seed=1, temperature_K=0.0, include_zpm=False
            ),
        )
        np.testing.assert_array_equal(du_zero, np.zeros_like(du_zero))

        du_surf, _ = kp.sample_atomic_displacements(
            cl,
            kp.MonteCarloThermalConfig(
                mode="surface_anisotropic", n_configs=512, seed=123, temperature_K=300.0
            ),
        )
        i_top = int(np.argmax(cl.positions[:, 2]))
        i_bot = int(np.argmin(cl.positions[:, 2]))
        self.assertGreater(float(np.var(du_surf[:, i_top, :])), float(np.var(du_surf[:, i_bot, :])))

        du_corr, _ = kp.sample_atomic_displacements(
            cl,
            kp.MonteCarloThermalConfig(
                mode="correlated_beni_platzman", n_configs=512, seed=123, temperature_K=300.0
            ),
        )
        dists = np.linalg.norm(cl.positions - cl.positions[cl.emitter_index], axis=1)
        dists[cl.emitter_index] = 1e30
        nn_idx = int(np.argmin(dists))
        b_hat = (cl.positions[nn_idx] - cl.positions[cl.emitter_index]) / dists[nn_idx]
        rel_iso = (du1[:, cl.emitter_index, :] - du1[:, nn_idx, :]) @ b_hat
        rel_corr = (du_corr[:, cl.emitter_index, :] - du_corr[:, nn_idx, :]) @ b_hat
        self.assertLess(float(np.mean(rel_corr**2)), float(np.mean(rel_iso**2)))

        # Small 13-atom Cu(111) Frozen-Phonon vs analytical Brouder Debye
        cl_13 = kp.cu_111(radius=3.0, emitter_depth_layers=1, l_max=4, temperature_K=300.0)
        th = np.linspace(0.0, 65.0, 14)
        ph = np.zeros_like(th)
        mc_res = kp.run_mc_frozen_phonon(
            cl_13,
            energies_eV=[150.0],
            theta_deg=th,
            phi_deg=ph,
            mc_config=kp.MonteCarloThermalConfig(mode="isotropic_debye", n_configs=16, seed=7),
            solver_config=kp.SolverConfig(method="fgmres_p3", device="cpu"),
        )
        ref_debye = kp.polar_scan(
            cl_13,
            ke_eV=150.0,
            theta_deg=th,
            method="fgmres_p3",
            device="cpu",
            potential_config=kp.PotentialConfig(l_max=4, thermal_model="brouder_debye"),
        )
        self.assertTrue(np.all(np.isfinite(mc_res.intensity)) and np.all(mc_res.intensity > 0.0))
        self.assertTrue(np.all(mc_res.intensity_stderr >= 0.0))
        self.assertGreater(metrics.pearson_r(mc_res.intensity, ref_debye.intensity), 0.90)

    def test_20_thermal_runtime_dependencies_clean(self) -> None:
        """Verify thermal_mc introduces zero heavy optional imports (scipy/ase/h5py/matplotlib/nanobind)."""
        code = (
            "import sys; sys.path.insert(0, %r); import korringa as kp; "
            "cl = kp.cu_111(radius=3.0, emitter_depth_layers=1, l_max=4); "
            "kp.sample_atomic_displacements(cl, kp.MonteCarloThermalConfig(mode='correlated_beni_platzman', n_configs=4)); "
            "forbidden = [m for m in ('ase', 'scipy', 'h5py', 'matplotlib', 'nanobind') if m in sys.modules]; "
            "assert not forbidden, f'Forbidden imports loaded: {forbidden}'"
        ) % str(_PY_DIR)
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_21_version_aligned(self) -> None:
        """Verify unified semantic version from CMakeLists.txt across all SSoT sites and runtime."""
        import re

        root = _PY_DIR.parent
        cmake_txt = (root / "CMakeLists.txt").read_text(encoding="utf-8")
        m = re.search(r"project\s*\(\s*korringa\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)", cmake_txt)
        self.assertIsNotNone(m, msg="Could not parse project(korringa VERSION ...) from CMakeLists.txt")
        assert m is not None
        target = m.group(1)
        self.assertGreaterEqual(tuple(int(x) for x in target.split(".")), (0, 1, 4))
        self.assertEqual(kp.__version__, target)
        self.assertEqual(kp.version(), target)
        self.assertEqual(kp._require_extension().version(), target)
        self.assertIn(f'version = "{target}"', (root / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertIn(f"version: {target}", (root / "CITATION.cff").read_text(encoding="utf-8"))
        types_txt = (root / "include" / "korringa" / "types.hpp").read_text(encoding="utf-8")
        self.assertIn(f'"{target}"', types_txt)
        init_txt = (root / "python" / "korringa" / "__init__.py").read_text(encoding="utf-8")
        self.assertIn(f'"{target}"', init_txt)
        mk_txt = (root / "Makefile").read_text(encoding="utf-8")
        has_literal_ver = target in mk_txt
        has_dynamic_ver = bool(
            re.search(r"CMakeLists\.txt", mk_txt) and re.search(r"(sed|awk|grep|python)", mk_txt)
        )
        self.assertTrue(
            has_literal_ver or has_dynamic_ver,
            msg=f"Makefile must either specify version {target} or extract it dynamically from CMakeLists.txt",
        )

    def test_22_fixed_crystal_polarization_cpu_gpu(self) -> None:
        """Verify fixed_crystal=True matches fixed-crystal vector without goniometer rot_to_crystal."""
        cl = kp.cu_001(radius=4.0, emitter_depth_layers=1, l_max=5, core_level="2p")
        th = np.array([0.0, 20.0, 40.0, 60.0], dtype=np.float64)
        ph = np.array([0.0, 30.0, 30.0, 30.0], dtype=np.float64)
        tL, pL = np.radians(54.7356), np.radians(15.0)
        ep_lab = np.array([np.cos(tL) * np.cos(pL), np.cos(tL) * np.sin(pL), -np.sin(tL)])
        es_lab = np.array([-np.sin(pL), np.cos(pL), 0.0])

        for pol_mode, sign in (("circular_plus", +1.0j), ("circular_minus", -1.0j)):
            manual_vec = tuple((ep_lab + sign * es_lab) / np.sqrt(2.0))
            r_manual = kp.simulate(
                cl,
                energies_eV=[150.0],
                theta_deg=th,
                phi_deg=ph,
                solver_config=kp.SolverConfig(method="dense_lu", device="cpu"),
                post_config=kp.PostConfig(
                    pol_mode="fixed_linear", use_pol_vec=True, pol_vec=manual_vec, device="cpu"
                ),
            )
            r_fc_cpu = kp.simulate(
                cl,
                energies_eV=[150.0],
                theta_deg=th,
                phi_deg=ph,
                solver_config=kp.SolverConfig(method="dense_lu", device="cpu"),
                post_config=kp.PostConfig(
                    pol_mode=pol_mode,
                    light_theta_deg=54.7356,
                    light_phi_deg=15.0,
                    fixed_crystal=True,
                    device="cpu",
                ),
            )
            np.testing.assert_allclose(r_fc_cpu.intensity, r_manual.intensity, rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(r_fc_cpu.chi, r_manual.chi, rtol=1e-12, atol=1e-14)

            # Default fixed_crystal=False applies rot_to_crystal, so theta > 0 points differ
            r_rot = kp.simulate(
                cl,
                energies_eV=[150.0],
                theta_deg=th,
                phi_deg=ph,
                solver_config=kp.SolverConfig(method="dense_lu", device="cpu"),
                post_config=kp.PostConfig(
                    pol_mode=pol_mode,
                    light_theta_deg=54.7356,
                    light_phi_deg=15.0,
                    fixed_crystal=False,
                    device="cpu",
                ),
            )
            self.assertAlmostEqual(float(r_rot.intensity[0]), float(r_fc_cpu.intensity[0]), places=12)
            rel_diff = np.max(np.abs(r_rot.intensity[1:] - r_fc_cpu.intensity[1:])) / np.max(
                r_fc_cpu.intensity[1:]
            )
            self.assertGreater(rel_diff, 1e-2)

            if kp.gpu_info().get("cuda_available", False):
                r_fc_gpu = kp.simulate(
                    cl,
                    energies_eV=[150.0],
                    theta_deg=th,
                    phi_deg=ph,
                    solver_config=kp.SolverConfig(method="dense_lu", device="cpu"),
                    post_config=kp.PostConfig(
                        pol_mode=pol_mode,
                        light_theta_deg=54.7356,
                        light_phi_deg=15.0,
                        fixed_crystal=True,
                        device="gpu",
                    ),
                )
                np.testing.assert_allclose(r_fc_gpu.intensity, r_fc_cpu.intensity, rtol=1e-12, atol=1e-14)

        # Unpolarized fixed_crystal vs 0.5*(ep_lab + es_lab)
        r_p = kp.simulate(
            cl,
            energies_eV=[150.0],
            theta_deg=th,
            phi_deg=ph,
            solver_config=kp.SolverConfig(method="dense_lu", device="cpu"),
            post_config=kp.PostConfig(
                pol_mode="fixed_linear", use_pol_vec=True, pol_vec=tuple(ep_lab), device="cpu"
            ),
        )
        r_s = kp.simulate(
            cl,
            energies_eV=[150.0],
            theta_deg=th,
            phi_deg=ph,
            solver_config=kp.SolverConfig(method="dense_lu", device="cpu"),
            post_config=kp.PostConfig(
                pol_mode="fixed_linear", use_pol_vec=True, pol_vec=tuple(es_lab), device="cpu"
            ),
        )
        r_unp = kp.simulate(
            cl,
            energies_eV=[150.0],
            theta_deg=th,
            phi_deg=ph,
            solver_config=kp.SolverConfig(method="dense_lu", device="cpu"),
            post_config=kp.PostConfig(
                pol_mode="unpolarized",
                light_theta_deg=54.7356,
                light_phi_deg=15.0,
                fixed_crystal=True,
                device="cpu",
            ),
        )
        np.testing.assert_allclose(
            r_unp.intensity, 0.5 * (r_p.intensity + r_s.intensity), rtol=1e-12, atol=1e-14
        )

    def test_23_apply_snell_jacobian_cpu_gpu_and_reciprocity(self) -> None:
        """Verify apply_snell_jacobian=True matches J_Snell(theta_ext) and keeps chi invariant."""
        cl = kp.cu_001(radius=4.0, emitter_depth_layers=1, l_max=5, V0_eV=10.0)
        e_ext = 150.0
        th = np.array([0.0, 25.0, 50.0, 72.0], dtype=np.float64)
        ph = np.zeros_like(th)

        pot_meta = kp.compute_potential(cl, potential_config=kp.PotentialConfig(l_max=5))
        v_snell = cl.V0_eV - float(pot_meta["v_mt0_eV"])
        th_rad = np.radians(th)
        cos_ext = np.cos(th_rad)
        sin_int = np.sqrt(e_ext / (e_ext + v_snell)) * np.sin(th_rad)
        cos_int = np.sqrt(1.0 - sin_int**2)
        j_expected = (cos_ext / cos_int) * (e_ext / (e_ext + v_snell))

        for form in ("forward", "reciprocity"):
            r_raw = kp.simulate(
                cl,
                energies_eV=[e_ext],
                theta_deg=th,
                phi_deg=ph,
                solver_config=kp.SolverConfig(formulation=form, method="dense_lu", device="cpu"),
                potential_config=kp.PotentialConfig(l_max=5),
                post_config=kp.PostConfig(apply_snell_jacobian=False, device="cpu"),
            )
            r_jac = kp.simulate(
                cl,
                energies_eV=[e_ext],
                theta_deg=th,
                phi_deg=ph,
                solver_config=kp.SolverConfig(formulation=form, method="dense_lu", device="cpu"),
                potential_config=kp.PotentialConfig(l_max=5),
                post_config=kp.PostConfig(apply_snell_jacobian=True, device="cpu"),
            )
            np.testing.assert_allclose(r_jac.intensity / r_raw.intensity, j_expected, rtol=1e-12, atol=1e-13)
            np.testing.assert_allclose(
                r_jac.intensity_direct / r_raw.intensity_direct, j_expected, rtol=1e-12, atol=1e-13
            )
            np.testing.assert_allclose(r_jac.chi, r_raw.chi, rtol=1e-13, atol=1e-14)

        if kp.gpu_info().get("cuda_available", False):
            r_gpu_raw = kp.simulate(
                cl,
                energies_eV=[e_ext],
                theta_deg=th,
                phi_deg=ph,
                solver_config=kp.SolverConfig(formulation="forward", method="dense_lu", device="cpu"),
                potential_config=kp.PotentialConfig(l_max=5),
                post_config=kp.PostConfig(apply_snell_jacobian=False, device="gpu"),
            )
            r_gpu_jac = kp.simulate(
                cl,
                energies_eV=[e_ext],
                theta_deg=th,
                phi_deg=ph,
                solver_config=kp.SolverConfig(formulation="forward", method="dense_lu", device="cpu"),
                potential_config=kp.PotentialConfig(l_max=5),
                post_config=kp.PostConfig(apply_snell_jacobian=True, device="gpu"),
            )
            np.testing.assert_allclose(
                r_gpu_jac.intensity / r_gpu_raw.intensity, j_expected, rtol=1e-12, atol=1e-13
            )
            np.testing.assert_allclose(r_gpu_jac.chi, r_gpu_raw.chi, rtol=1e-13, atol=1e-14)

    def test_24_taris_bridge_mock_and_live(self) -> None:
        """Verify zero-import duck-typed Taris bridge and live Taris -> korringa parity if present."""
        from types import SimpleNamespace
        from korringa.metrics import BOHR_A

        # 1. Zero-import duck-typed mock TarisCluster & TarisResult
        mock_tc = SimpleNamespace(
            symbols=["Cu", "Cu"],
            positions_angstrom=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.556]], dtype=np.float64),
            absorber_index=0,
            core_hole_labels=["2p", None],
        )
        cl = kp.Cluster.from_taris(mock_tc, l_max=5, V0_eV=10.0)
        self.assertEqual(cl.emitter.core_level, "2p")
        self.assertEqual(cl.n_atoms, 2)
        td = cl.to_taris_dict()
        self.assertEqual(td["absorber_index"], 0)
        self.assertEqual(td["core_hole_labels"][0], "2p")

        dl = np.array([0.5, -0.3, 0.15, 0.04, 0.01, 0.002], dtype=np.complex128)
        t_edac = np.sin(dl) * np.exp(1.0j * dl)
        ent0 = SimpleNamespace(lmax_used=5, delta=dl, t=t_edac, t_minus=t_edac)
        k_angs = 6.5 + 0.08j
        k_bohr = k_angs * BOHR_A
        mock_tm = SimpleNamespace(
            energies_ev=np.array([150.0]),
            k_eff=np.array([k_bohr]),
            imfp_angstrom=np.array([0.5 / np.imag(k_angs)]),
            n_prototypes=1,
            max_l_global=5,
            table=[[ent0]],
        )
        mock_mt = SimpleNamespace(atom_to_proto=np.array([0, 0], dtype=np.int32))
        mock_rad = SimpleNamespace(l0=1, e1=np.array([[0.01 + 0.02j, -0.05 - 0.01j]], dtype=np.complex128))
        mock_res = SimpleNamespace(tmatrix=mock_tm, muffintin=mock_mt, radial=mock_rad)

        pt = kp.load_taris_scattering_inputs(mock_res, cluster=cl)
        np.testing.assert_allclose(pt["k_tilde"], np.array([k_angs]), rtol=1e-13)
        np.testing.assert_allclose(pt["radial_dipole_minus"], np.array([0.01 + 0.02j]), rtol=1e-13)
        np.testing.assert_allclose(pt["radial_dipole_plus"], np.array([-0.05 - 0.01j]), rtol=1e-13)

        th = np.linspace(0.0, 60.0, 7)
        r_direct = kp.polar_scan(
            cl, ke_eV=150.0, theta_deg=th, method="dense_lu", device="cpu", external_phases=mock_res
        )
        r_via_pt = kp.polar_scan(
            cl, ke_eV=150.0, theta_deg=th, method="dense_lu", device="cpu", external_phases=pt
        )
        np.testing.assert_allclose(r_direct.intensity, r_via_pt.intensity, rtol=1e-14, atol=1e-15)

        # 2. Live Taris package end-to-end check when configured via TARIS_PYTHON or installed
        import importlib.util

        taris_env = os.environ.get("TARIS_PYTHON")
        taris_py = Path(taris_env) if taris_env else None
        taris_available = bool(importlib.util.find_spec("taris") is not None) or (
            taris_py is not None and taris_py.is_dir()
        )
        if taris_available:
            import tempfile

            sys_path_added = bool(
                taris_py is not None and taris_py.is_dir() and str(taris_py) not in sys.path
            )
            if sys_path_added:
                sys.path.insert(0, str(taris_py))
            try:
                import taris  # type: ignore[import-not-found]

                tc = taris.make_fcc_cluster("Cu", 3.615, 4.0, core_hole_label="2p")
                calc = taris.Calculator(
                    spectroscopy="PED", xc="hl", relativity="sr", lmax_mode="imposed", imposed_lmax=6
                )
                t_res = calc.calculate(tc, kinetic_energy=[140.0, 150.0, 160.0], level="2p")
                k_cl = kp.Cluster.from_taris(tc, l_max=6, V0_eV=10.0)
                tc_rt = k_cl.to_taris()
                self.assertEqual(tc_rt.n_atoms, tc.n_atoms)
                r_live = kp.polar_scan(
                    k_cl, ke_eV=150.0, theta_deg=th, method="dense_lu", device="cpu", external_phases=t_res
                )
                v0_snell_150 = float(t_res.tmatrix.v0_snell_ev[1])
                with tempfile.TemporaryDirectory() as tmpd:
                    t_res.export_edac(tmpd, comp="tmatrix")
                    pt_edac_all = kp.load_taris_scattering_inputs(
                        tmpd,
                        cluster=k_cl,
                        v0_eV=v0_snell_150,
                        l_max=6,
                        imfp_A=t_res.tmatrix.imfp_angstrom,
                        atom_to_type=t_res.muffintin.atom_to_proto,
                    )
                    e_edac_150 = float(pt_edac_all["energies_ext_eV"][1])
                    pt_edac_150 = kp.load_taris_scattering_inputs(
                        tmpd,
                        cluster=k_cl,
                        v0_eV=v0_snell_150,
                        l_max=6,
                        target_energies_ext_eV=[e_edac_150],
                        imfp_A=[float(t_res.tmatrix.imfp_angstrom[1])],
                        atom_to_type=t_res.muffintin.atom_to_proto,
                    )
                    r_edac = kp.polar_scan(
                        k_cl,
                        ke_eV=e_edac_150,
                        theta_deg=th,
                        method="dense_lu",
                        device="cpu",
                        external_phases=pt_edac_150,
                    )
                rp = metrics.pendry_r_factor(th, r_live.intensity, r_edac.intensity, vi=10.0)
                self.assertLess(rp, 1e-3, msg=f"Taris live vs export_edac R_P={rp}")
            finally:
                if sys_path_added and str(taris_py) in sys.path:
                    sys.path.remove(str(taris_py))

    def test_25_memory_pool_bypass_env_smoke(self) -> None:
        """Verify KORRINGA_USE_MEMORY_POOL=0 runs compiled CPU/GPU solves cleanly without crashes."""
        snippet = "\n".join(
            [
                "import json, sys",
                f"sys.path.insert(0, {str(_PY_DIR)!r})",
                "import numpy as np, korringa as kp",
                "cu = kp.cu_111(radius=4.0, emitter_depth_layers=1, l_max=4)",
                "th = np.linspace(0.0, 60.0, 7)",
                "r_cpu = kp.polar_scan(cu, ke_eV=150.0, theta_deg=th, method='dense_lu', device='cpu')",
                "assert np.all(np.isfinite(r_cpu.intensity)) and np.all(r_cpu.intensity > 0.0)",
                "out = {'cpu': r_cpu.intensity.tolist(), 'cuda': False}",
                "if kp.gpu_info().get('cuda_available', False):",
                "    r_gpu = kp.polar_scan(cu, ke_eV=150.0, theta_deg=th, method='fgmres_p3', device='gpu')",
                "    assert np.all(np.isfinite(r_gpu.intensity)) and np.all(r_gpu.intensity > 0.0)",
                "    out['cuda'] = True",
                "    out['gpu'] = r_gpu.intensity.tolist()",
                "print(json.dumps(out))",
            ]
        )
        env = {**os.environ, "KORRINGA_USE_MEMORY_POOL": "0"}
        proc = subprocess.run(
            [sys.executable, "-c", snippet], env=env, capture_output=True, text=True, check=False
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        payload = json.loads(proc.stdout)
        cpu_arr = np.asarray(payload["cpu"], dtype=np.float64)
        self.assertEqual(cpu_arr.shape, (7,))
        self.assertTrue(np.all(np.isfinite(cpu_arr)))
        if payload.get("cuda"):
            gpu_arr = np.asarray(payload["gpu"], dtype=np.float64)
            self.assertEqual(gpu_arr.shape, (7,))
            self.assertTrue(np.all(np.isfinite(gpu_arr)))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
