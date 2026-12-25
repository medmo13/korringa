"""Zero-friction ctypes loader for libtaris.so."""

from __future__ import annotations

import ctypes
import os
import pathlib


def _locate_shared_library() -> pathlib.Path:
    env_path = os.environ.get("TARIS_LIB_PATH")
    if env_path:
        p = pathlib.Path(env_path)
        if p.is_file():
            return p
        raise RuntimeError(f"TARIS_LIB_PATH={env_path!r} does not point to an existing shared library.")
    here = pathlib.Path(__file__).resolve()
    taris_root = here.parents[2]
    korringa_root = here.parents[4] if len(here.parents) >= 5 else taris_root
    names = ("libtaris.so", "libtaris.so.0", "libtaris.so.0.2.0")
    search_dirs = [
        here.parent,
        korringa_root / "build" / "cuda-release" / "extern_taris",
        korringa_root / "build" / "cpu-release" / "extern_taris",
        korringa_root / "build" / "cpu-asan-ubsan" / "extern_taris",
        korringa_root / "build" / "extern_taris",
        taris_root / "build",
        taris_root,
        here.parent.parent / "korringa",
    ]
    load_errors: list[str] = []
    for sdir in search_dirs:
        for name in names:
            cand = sdir / name
            if cand.is_file():
                try:
                    ctypes.CDLL(str(cand))
                    return cand
                except OSError as exc:
                    load_errors.append(f"{cand}: {exc}")
    detail = f" (load errors: {'; '.join(load_errors)})" if load_errors else ""
    raise RuntimeError(
        "Could not locate a loadable libtaris.so. Build with `cmake --preset cpu-release && "
        "cmake --build --preset cpu-release` (or `cuda-release`) or set TARIS_LIB_PATH." + detail
    )


def _load_lib() -> ctypes.CDLL:
    lib_path = _locate_shared_library()
    lib = ctypes.CDLL(str(lib_path))

    c_dbl_p = ctypes.POINTER(ctypes.c_double)
    c_int_p = ctypes.POINTER(ctypes.c_int)
    c_void_p = ctypes.c_void_p

    lib.taris_version_string.argtypes = []
    lib.taris_version_string.restype = ctypes.c_char_p

    lib.taris_spherical_bessel_jy.argtypes = [
        ctypes.c_double,
        ctypes.c_int,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
    ]
    lib.taris_spherical_bessel_jy.restype = ctypes.c_int

    lib.taris_square_well_phase_shifts.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        c_dbl_p,
    ]
    lib.taris_square_well_phase_shifts.restype = ctypes.c_int

    lib.taris_phase_to_tmatrix.argtypes = [
        ctypes.c_size_t,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
    ]
    lib.taris_phase_to_tmatrix.restype = None

    lib.taris_unitarity_residual.argtypes = [
        ctypes.c_size_t,
        c_dbl_p,
        c_dbl_p,
    ]
    lib.taris_unitarity_residual.restype = ctypes.c_double

    lib.taris_radial_phase_shifts_nr.argtypes = [
        ctypes.c_double,
        ctypes.c_size_t,
        c_dbl_p,
        c_dbl_p,
        ctypes.c_int,
        c_dbl_p,
    ]
    lib.taris_radial_phase_shifts_nr.restype = ctypes.c_int

    # Atomic SCF bindings (v0.2.0)
    lib.taris_atomic_z_from_symbol.argtypes = [ctypes.c_char_p]
    lib.taris_atomic_z_from_symbol.restype = ctypes.c_int

    lib.taris_atomic_symbol_from_z.argtypes = [ctypes.c_int]
    lib.taris_atomic_symbol_from_z.restype = ctypes.c_char_p

    lib.taris_solve_atom.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_double,
        c_int_p,
    ]
    lib.taris_solve_atom.restype = c_void_p

    lib.taris_free_atom.argtypes = [c_void_p]
    lib.taris_free_atom.restype = None

    lib.taris_atom_z.argtypes = [c_void_p]
    lib.taris_atom_z.restype = ctypes.c_int

    lib.taris_atom_converged.argtypes = [c_void_p]
    lib.taris_atom_converged.restype = ctypes.c_int

    lib.taris_atom_iterations.argtypes = [c_void_p]
    lib.taris_atom_iterations.restype = ctypes.c_int

    lib.taris_atom_residual.argtypes = [c_void_p]
    lib.taris_atom_residual.restype = ctypes.c_double

    lib.taris_atom_total_electrons.argtypes = [c_void_p]
    lib.taris_atom_total_electrons.restype = ctypes.c_double

    lib.taris_atom_nr.argtypes = [c_void_p]
    lib.taris_atom_nr.restype = ctypes.c_size_t

    lib.taris_atom_r_ptr.argtypes = [c_void_p]
    lib.taris_atom_r_ptr.restype = c_dbl_p

    lib.taris_atom_rho_rad_ptr.argtypes = [c_void_p]
    lib.taris_atom_rho_rad_ptr.restype = c_dbl_p

    lib.taris_atom_v_coul_ry_ptr.argtypes = [c_void_p]
    lib.taris_atom_v_coul_ry_ptr.restype = c_dbl_p

    lib.taris_atom_v_total_ry_ptr.argtypes = [c_void_p]
    lib.taris_atom_v_total_ry_ptr.restype = c_dbl_p

    lib.taris_atom_n_orbitals.argtypes = [c_void_p]
    lib.taris_atom_n_orbitals.restype = ctypes.c_size_t

    lib.taris_atom_orbital_meta.argtypes = [
        c_void_p,
        ctypes.c_size_t,
        c_int_p,
        c_int_p,
        c_int_p,
        c_dbl_p,
        c_dbl_p,
    ]
    lib.taris_atom_orbital_meta.restype = ctypes.c_int

    lib.taris_atom_orbital_p_ptr.argtypes = [c_void_p, ctypes.c_size_t]
    lib.taris_atom_orbital_p_ptr.restype = c_dbl_p

    lib.taris_atom_orbital_q_ptr.argtypes = [c_void_p, ctypes.c_size_t]
    lib.taris_atom_orbital_q_ptr.restype = c_dbl_p

    # v0.0.3 XC & Muffin-Tin bindings
    pass_char_pp = ctypes.POINTER(ctypes.c_char_p)

    lib.taris_eval_xc.argtypes = [
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        c_dbl_p,
        c_dbl_p,
    ]
    lib.taris_eval_xc.restype = None

    lib.taris_lowdin_average.argtypes = [
        ctypes.c_size_t,
        c_dbl_p,
        c_dbl_p,
        ctypes.c_double,
        ctypes.c_size_t,
        c_dbl_p,
        ctypes.c_int,
        c_dbl_p,
    ]
    lib.taris_lowdin_average.restype = None

    lib.taris_build_muffintin.argtypes = [
        ctypes.c_size_t,
        c_int_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_int_p,
        c_dbl_p,
        c_int_p,
        pass_char_pp,
        c_dbl_p,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        c_int_p,
    ]
    lib.taris_build_muffintin.restype = c_void_p

    lib.taris_free_muffintin.argtypes = [c_void_p]
    lib.taris_free_muffintin.restype = None

    lib.taris_mt_n_atoms.argtypes = [c_void_p]
    lib.taris_mt_n_atoms.restype = ctypes.c_size_t

    lib.taris_mt_n_prototypes.argtypes = [c_void_p]
    lib.taris_mt_n_prototypes.restype = ctypes.c_size_t

    lib.taris_mt_atom_to_proto.argtypes = [c_void_p, ctypes.c_size_t]
    lib.taris_mt_atom_to_proto.restype = ctypes.c_size_t

    lib.taris_mt_v_cons_ry.argtypes = [c_void_p]
    lib.taris_mt_v_cons_ry.restype = ctypes.c_double

    lib.taris_mt_rho_int.argtypes = [c_void_p]
    lib.taris_mt_rho_int.restype = ctypes.c_double

    lib.taris_mt_rs_int.argtypes = [c_void_p]
    lib.taris_mt_rs_int.restype = ctypes.c_double

    lib.taris_mt_ef_tr_ry.argtypes = [c_void_p]
    lib.taris_mt_ef_tr_ry.restype = ctypes.c_double

    lib.taris_mt_proto_z.argtypes = [c_void_p, ctypes.c_size_t]
    lib.taris_mt_proto_z.restype = ctypes.c_int

    lib.taris_mt_proto_r_mt.argtypes = [c_void_p, ctypes.c_size_t]
    lib.taris_mt_proto_r_mt.restype = ctypes.c_double

    lib.taris_mt_proto_r_ws.argtypes = [c_void_p, ctypes.c_size_t]
    lib.taris_mt_proto_r_ws.restype = ctypes.c_double

    lib.taris_mt_proto_nr.argtypes = [c_void_p, ctypes.c_size_t]
    lib.taris_mt_proto_nr.restype = ctypes.c_size_t

    lib.taris_mt_proto_r_ptr.argtypes = [c_void_p, ctypes.c_size_t]
    lib.taris_mt_proto_r_ptr.restype = c_dbl_p

    lib.taris_mt_proto_rho_rad_ptr.argtypes = [c_void_p, ctypes.c_size_t]
    lib.taris_mt_proto_rho_rad_ptr.restype = c_dbl_p

    lib.taris_mt_proto_v_coul_ry_ptr.argtypes = [c_void_p, ctypes.c_size_t]
    lib.taris_mt_proto_v_coul_ry_ptr.restype = c_dbl_p

    lib.taris_mt_eval_proto_potential.argtypes = [
        c_void_p,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_double,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
    ]
    lib.taris_mt_eval_proto_potential.restype = ctypes.c_int

    # v0.0.4 Complex Bessel & Continuum T-Matrix bindings
    lib.taris_complex_bessel_jy.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
    ]
    lib.taris_complex_bessel_jy.restype = ctypes.c_int

    lib.taris_compute_tmatrix.argtypes = [
        c_void_p,
        ctypes.c_size_t,
        c_dbl_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        c_int_p,
    ]
    lib.taris_compute_tmatrix.restype = c_void_p

    lib.taris_free_tmatrix.argtypes = [c_void_p]
    lib.taris_free_tmatrix.restype = None

    lib.taris_tmat_n_energies.argtypes = [c_void_p]
    lib.taris_tmat_n_energies.restype = ctypes.c_int

    lib.taris_tmat_n_prototypes.argtypes = [c_void_p]
    lib.taris_tmat_n_prototypes.restype = ctypes.c_int

    lib.taris_tmat_max_l_global.argtypes = [c_void_p]
    lib.taris_tmat_max_l_global.restype = ctypes.c_int

    lib.taris_tmat_rel_mode.argtypes = [c_void_p]
    lib.taris_tmat_rel_mode.restype = ctypes.c_int

    lib.taris_tmat_k_eff.argtypes = [c_void_p, ctypes.c_int, c_dbl_p, c_dbl_p]
    lib.taris_tmat_k_eff.restype = None

    lib.taris_tmat_v0_ry.argtypes = [c_void_p, ctypes.c_int, c_dbl_p, c_dbl_p]
    lib.taris_tmat_v0_ry.restype = None

    lib.taris_tmat_entry_lmax.argtypes = [c_void_p, ctypes.c_int, ctypes.c_int]
    lib.taris_tmat_entry_lmax.restype = ctypes.c_int

    lib.taris_tmat_get_entry.argtypes = [
        c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
    ]
    lib.taris_tmat_get_entry.restype = ctypes.c_int

    # v0.0.5 Radial E1 / E2 Integrals bindings
    lib.taris_compute_radial_integrals.argtypes = [
        c_void_p,
        c_void_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        c_int_p,
    ]
    lib.taris_compute_radial_integrals.restype = c_void_p

    lib.taris_free_radial_integrals.argtypes = [c_void_p]
    lib.taris_free_radial_integrals.restype = None

    lib.taris_rad_n_energies.argtypes = [c_void_p]
    lib.taris_rad_n_energies.restype = ctypes.c_int

    lib.taris_rad_n0.argtypes = [c_void_p]
    lib.taris_rad_n0.restype = ctypes.c_int

    lib.taris_rad_l0.argtypes = [c_void_p]
    lib.taris_rad_l0.restype = ctypes.c_int

    lib.taris_rad_get_energy.argtypes = [
        c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
    ]
    lib.taris_rad_get_energy.restype = ctypes.c_int

    lib.taris_solve_custom_continuum.argtypes = [
        ctypes.c_size_t,
        c_dbl_p,
        ctypes.c_double,
        ctypes.c_int,
        c_dbl_p,
        c_dbl_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
    ]
    lib.taris_solve_custom_continuum.restype = ctypes.c_int

    # v0.1.2 Consumer GPU (CUDA sm_86) & Telemetry bindings
    lib.taris_gpu_available.argtypes = []
    lib.taris_gpu_available.restype = ctypes.c_int

    lib.taris_gpu_device_info.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        c_int_p,
        c_int_p,
        c_dbl_p,
    ]
    lib.taris_gpu_device_info.restype = ctypes.c_int

    c_tel_p = ctypes.POINTER(C_TarisTelemetry)

    lib.taris_build_muffintin_ex.argtypes = [
        ctypes.c_size_t,
        c_int_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_int_p,
        c_dbl_p,
        c_int_p,
        pass_char_pp,
        c_dbl_p,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        c_tel_p,
        c_int_p,
    ]
    lib.taris_build_muffintin_ex.restype = c_void_p

    lib.taris_compute_tmatrix_ex.argtypes = [
        c_void_p,
        ctypes.c_size_t,
        c_dbl_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        c_tel_p,
        c_int_p,
    ]
    lib.taris_compute_tmatrix_ex.restype = c_void_p

    # v0.1.3 Empirical IMFP override Continuum binding
    lib.taris_compute_tmatrix_imfp.argtypes = [
        c_void_p,
        ctypes.c_size_t,
        c_dbl_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        c_dbl_p,
        ctypes.c_int,
        ctypes.c_int,
        c_tel_p,
        c_int_p,
    ]
    lib.taris_compute_tmatrix_imfp.restype = c_void_p

    # v0.1.4 Extended SCF, Muffin-Tin v2, and Continuum v2 bindings
    lib.taris_solve_atom_ex.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_double,
        c_int_p,
    ]
    lib.taris_solve_atom_ex.restype = c_void_p

    lib.taris_build_muffintin_v2.argtypes = [
        ctypes.c_size_t,
        c_int_p,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        c_int_p,
        c_dbl_p,
        c_int_p,
        pass_char_pp,
        c_dbl_p,
        c_dbl_p,
        c_dbl_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        c_tel_p,
        c_int_p,
    ]
    lib.taris_build_muffintin_v2.restype = c_void_p

    lib.taris_compute_tmatrix_v2.argtypes = [
        c_void_p,
        ctypes.c_size_t,
        c_dbl_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        c_dbl_p,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_tel_p,
        c_int_p,
    ]
    lib.taris_compute_tmatrix_v2.restype = c_void_p

    if hasattr(lib, "taris_tmatrix_get_device_ptrs"):
        lib.taris_tmatrix_get_device_ptrs.argtypes = [
            c_void_p,
            ctypes.POINTER(C_TarisTmatDeviceView),
        ]
        lib.taris_tmatrix_get_device_ptrs.restype = ctypes.c_int

    # v0.2.0 Sprint 1: Many-Pole GW (MPSE), ELF & self-energy bindings (additive)
    if hasattr(lib, "taris_poles_create"):
        c_mpse_cfg_p = ctypes.POINTER(C_TarisMpseConfig)
        c_poles_diag_p = ctypes.POINTER(C_TarisPolesDiagnostics)
        c_tmat_opt_p = ctypes.POINTER(C_TarisTmatOptions)

        lib.taris_mpse_config_default.argtypes = [c_mpse_cfg_p]
        lib.taris_mpse_config_default.restype = None

        lib.taris_tmat_options_default.argtypes = [c_tmat_opt_p]
        lib.taris_tmat_options_default.restype = None

        lib.taris_poles_create.argtypes = [
            ctypes.c_size_t,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            ctypes.c_double,
            ctypes.c_double,
            c_int_p,
        ]
        lib.taris_poles_create.restype = c_void_p

        lib.taris_poles_fit_elf.argtypes = [
            ctypes.c_size_t,
            c_dbl_p,
            c_dbl_p,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_int,
            c_poles_diag_p,
            c_int_p,
        ]
        lib.taris_poles_fit_elf.restype = c_void_p

        lib.taris_poles_auto_from_mt.argtypes = [
            c_void_p,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_size_t,
            c_poles_diag_p,
            c_int_p,
        ]
        lib.taris_poles_auto_from_mt.restype = c_void_p

        lib.taris_poles_free.argtypes = [c_void_p]
        lib.taris_poles_free.restype = None

        lib.taris_poles_get_diagnostics.argtypes = [c_void_p, c_poles_diag_p]
        lib.taris_poles_get_diagnostics.restype = ctypes.c_int

        lib.taris_poles_unpack.argtypes = [
            c_void_p,
            ctypes.c_size_t,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
        ]
        lib.taris_poles_unpack.restype = ctypes.c_int

        lib.taris_se_eval_batch.argtypes = [
            c_void_p,
            c_mpse_cfg_p,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_size_t,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
        ]
        lib.taris_se_eval_batch.restype = ctypes.c_int

        lib.taris_se_eval_offshell_ry.argtypes = [
            c_void_p,
            c_mpse_cfg_p,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_size_t,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
        ]
        lib.taris_se_eval_offshell_ry.restype = ctypes.c_int

        lib.taris_mt_query_self_energy.argtypes = [
            c_void_p,
            c_void_p,
            c_mpse_cfg_p,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_size_t,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
        ]
        lib.taris_mt_query_self_energy.restype = ctypes.c_int

        lib.taris_mt_eval_proto_potential_v2.argtypes = [
            c_void_p,
            ctypes.c_size_t,
            ctypes.c_double,
            ctypes.c_double,
            c_void_p,
            c_mpse_cfg_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
        ]
        lib.taris_mt_eval_proto_potential_v2.restype = ctypes.c_int

        lib.taris_compute_tmatrix_v3.argtypes = [
            c_void_p,
            ctypes.c_size_t,
            c_dbl_p,
            c_tmat_opt_p,
            c_tel_p,
            c_int_p,
        ]
        lib.taris_compute_tmatrix_v3.restype = c_void_p

    return lib


class C_TarisTmatDeviceView(ctypes.Structure):
    _fields_ = [
        ("n_energies", ctypes.c_int),
        ("n_prototypes", ctypes.c_int),
        ("n_atoms", ctypes.c_int),
        ("stride", ctypes.c_int),
        ("device_id", ctypes.c_int),
        ("d_k_eff", ctypes.c_void_p),
        ("d_t_plus", ctypes.c_void_p),
        ("d_t_minus", ctypes.c_void_p),
        ("d_delta_plus", ctypes.c_void_p),
        ("d_delta_minus", ctypes.c_void_p),
        ("d_lmax_used", ctypes.c_void_p),
        ("d_atom_to_proto", ctypes.c_void_p),
    ]

    def to_dict(self) -> dict[str, int | str | None]:
        return {
            "n_energies": int(self.n_energies),
            "n_prototypes": int(self.n_prototypes),
            "n_atoms": int(self.n_atoms),
            "stride": int(self.stride),
            "device_id": int(self.device_id),
            "complex_dtype": "complex128",
            "d_k_eff": int(self.d_k_eff) if self.d_k_eff else 0,
            "d_t_plus": int(self.d_t_plus) if self.d_t_plus else 0,
            "d_t_minus": int(self.d_t_minus) if self.d_t_minus else 0,
            "d_delta_plus": int(self.d_delta_plus) if self.d_delta_plus else 0,
            "d_delta_minus": int(self.d_delta_minus) if self.d_delta_minus else 0,
            "d_lmax_used": int(self.d_lmax_used) if self.d_lmax_used else 0,
            "d_atom_to_proto": int(self.d_atom_to_proto) if self.d_atom_to_proto else 0,
        }


class C_TarisMpseConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("dispersion_mode", ctypes.c_int),
        ("scaling_mode", ctypes.c_int),
        ("eval_mode", ctypes.c_int),
        ("onshell_dyson", ctypes.c_int),
        ("rs_empty_cutoff_bohr", ctypes.c_double),
        ("cheb_tol_ry", ctypes.c_double),
        ("atomic_density_bohr3", ctypes.c_double),
    ]


class C_TarisPolesDiagnostics(ctypes.Structure):
    _fields_ = [
        ("n_poles", ctypes.c_size_t),
        ("omega_p_ref_ry", ctypes.c_double),
        ("rs_ref_bohr", ctypes.c_double),
        ("gap_ry", ctypes.c_double),
        ("f_sum_ratio", ctypes.c_double),
        ("kk_ps_sum", ctypes.c_double),
        ("bethe_mean_exc_ry", ctypes.c_double),
        ("elf_l2_rel_err", ctypes.c_double),
    ]


class C_TarisTmatOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("rel_mode", ctypes.c_int),
        ("lmax_mode", ctypes.c_int),
        ("imposed_lmax", ctypes.c_int),
        ("max_tl", ctypes.c_int),
        ("tl_threshold", ctypes.c_double),
        ("gamma_ry", ctypes.c_double),
        ("v0_shift_ry", ctypes.c_double),
        ("imfp_override_bohr", ctypes.POINTER(ctypes.c_double)),
        ("real_phases_only", ctypes.c_int),
        ("l_promote_cutoff", ctypes.c_int),
        ("backend", ctypes.c_int),
        ("precision", ctypes.c_int),
        ("poles_override", ctypes.c_void_p),
        ("mpse_override", ctypes.POINTER(C_TarisMpseConfig)),
    ]


class C_TarisTelemetry(ctypes.Structure):
    _fields_ = [
        ("backend_used", ctypes.c_int),
        ("precision_used", ctypes.c_int),
        ("promoted_l_count", ctypes.c_int),
        ("mt_gpu_ms", ctypes.c_double),
        ("cont_gpu_ms", ctypes.c_double),
        ("peak_vram_mb", ctypes.c_double),
        ("max_unitarity_err", ctypes.c_double),
    ]

    def to_dict(self) -> dict[str, int | float | str]:
        be_names = {0: "cpu", 1: "gpu"}
        prec_names = {0: "fp64", 1: "fp32", 2: "mixed", 3: "tensor_fp16"}
        return {
            "backend_used": be_names.get(int(self.backend_used), str(self.backend_used)),
            "precision_used": prec_names.get(int(self.precision_used), str(self.precision_used)),
            "promoted_l_count": int(self.promoted_l_count),
            "mt_gpu_ms": float(self.mt_gpu_ms),
            "cont_gpu_ms": float(self.cont_gpu_ms),
            "peak_vram_mb": float(self.peak_vram_mb),
            "max_unitarity_err": float(self.max_unitarity_err),
        }


_LIB = _load_lib()


def get_lib() -> ctypes.CDLL:
    return _LIB


def version() -> str:
    return _LIB.taris_version_string().decode("ascii")


def gpu_available() -> bool:
    return bool(_LIB.taris_gpu_available())


def gpu_device_info() -> dict[str, object]:
    if not gpu_available():
        return {"available": False, "name": "", "sm_major": 0, "sm_minor": 0, "vram_mb": 0.0}
    buf = ctypes.create_string_buffer(256)
    maj = ctypes.c_int(0)
    minor = ctypes.c_int(0)
    vram = ctypes.c_double(0.0)
    rc = _LIB.taris_gpu_device_info(
        buf,
        ctypes.sizeof(buf),
        ctypes.byref(maj),
        ctypes.byref(minor),
        ctypes.byref(vram),
    )
    if rc != 0:
        return {"available": False, "name": "", "sm_major": 0, "sm_minor": 0, "vram_mb": 0.0}
    return {
        "available": True,
        "name": buf.value.decode("utf-8", errors="replace"),
        "sm_major": int(maj.value),
        "sm_minor": int(minor.value),
        "vram_mb": float(vram.value),
    }
