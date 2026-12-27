"""Relativistic continuum scattering (NR / SR / SO) and complex Bessel wrappers."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Mapping, Sequence

import numpy as np

from ._lib import C_TarisMpseConfig, C_TarisTelemetry, C_TarisTmatDeviceView, C_TarisTmatOptions, get_lib
from .constants import BOHR_TO_ANGSTROM, ANGSTROM_TO_BOHR, EV_TO_RY, RY_TO_EV
from .mpse import MpseConfig, PoleSet, normalize_mpse_config
from .muffintin import MuffinTinResult, XcType, parse_backend, parse_precision


class RelativisticMode(IntEnum):
    NR = 0
    SR = 1
    SO = 2


class LmaxMode(IntEnum):
    TRUE_KE = 0
    MAX_KE = 1
    IMPOSED = 2


def parse_relativity(mode: str | int | RelativisticMode) -> RelativisticMode:
    if isinstance(mode, RelativisticMode):
        return mode
    if isinstance(mode, int):
        return RelativisticMode(mode)
    key = mode.strip().lower().replace("-", "_")
    mapping = {
        "nr": RelativisticMode.NR,
        "non_relativistic": RelativisticMode.NR,
        "nonrelativistic": RelativisticMode.NR,
        "sr": RelativisticMode.SR,
        "scalar_relativistic": RelativisticMode.SR,
        "so": RelativisticMode.SO,
        "spin_orbit": RelativisticMode.SO,
        "dirac": RelativisticMode.SO,
    }
    if key in mapping:
        return mapping[key]
    raise ValueError(f"Unknown relativistic mode: {mode!r}")


def parse_lmax_mode(mode: str | int | LmaxMode) -> LmaxMode:
    if isinstance(mode, LmaxMode):
        return mode
    if isinstance(mode, int):
        return LmaxMode(mode)
    key = mode.strip().lower().replace("-", "_")
    mapping = {
        "true_ke": LmaxMode.TRUE_KE,
        "max_ke": LmaxMode.MAX_KE,
        "imposed": LmaxMode.IMPOSED,
    }
    if key in mapping:
        return mapping[key]
    raise ValueError(f"Unknown lmax_mode: {mode!r}")


def complex_spherical_bessel_jy(
    z: complex | float, lmax: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate complex spherical j_l(z), y_l(z), dj_l/dz, dy_l/dz for l = 0..lmax."""
    lib = get_lib()
    zc = complex(z)
    n = int(lmax) + 1
    jr, ji = np.empty(n, dtype=np.float64), np.empty(n, dtype=np.float64)
    yr, yi = np.empty(n, dtype=np.float64), np.empty(n, dtype=np.float64)
    djr, dji = np.empty(n, dtype=np.float64), np.empty(n, dtype=np.float64)
    dyr, dyi = np.empty(n, dtype=np.float64), np.empty(n, dtype=np.float64)
    rc = lib.taris_complex_bessel_jy(
        zc.real,
        zc.imag,
        int(lmax),
        jr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ji.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        yr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        yi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        djr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        dji.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        dyr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        dyi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise RuntimeError(f"taris_complex_bessel_jy failed with code {rc}")
    return jr + 1j * ji, yr + 1j * yi, djr + 1j * dji, dyr + 1j * dyi


@dataclass
class PrototypeTMatrix:
    """T-matrix and phase-shift arrays for one prototype at one kinetic energy."""

    energy_idx: int
    proto_idx: int
    lmax_used: int
    t: np.ndarray  # complex128 shape (lmax_used+1,)
    t_minus: np.ndarray  # complex128 shape (lmax_used+1,) (j = l - 1/2 in SO; equals t in NR/SR)
    delta: np.ndarray  # complex128 shape (lmax_used+1,)
    delta_minus: np.ndarray | None = (
        None  # complex128 shape (lmax_used+1,) (j = l - 1/2 in SO; equals delta in NR/SR)
    )

    def __post_init__(self) -> None:
        if self.delta_minus is None:
            self.delta_minus = self.delta


@dataclass
class TMatrixResult:
    """Cluster scattering t-matrices over an energy grid and all unique prototypes."""

    energies_ev: np.ndarray
    energies_ry: np.ndarray
    rel_mode: RelativisticMode
    lmax_mode: LmaxMode
    max_l_global: int
    n_energies: int
    n_prototypes: int
    k_eff: np.ndarray  # complex128 (Bohr^-1)
    v0_ry: np.ndarray  # complex128 (Ry)
    table: list[list[PrototypeTMatrix]]  # [ie][ip]
    _handle: int = field(repr=False)
    telemetry: dict[str, int | float | str] = field(default_factory=dict)
    ef_tr_ry: float = 0.0
    v_cons_ry: float = 0.0
    _lmax_used_all: np.ndarray | None = field(default=None, repr=False)
    _t_all: np.ndarray | None = field(default=None, repr=False)
    _t_minus_all: np.ndarray | None = field(default=None, repr=False)
    _delta_all: np.ndarray | None = field(default=None, repr=False)
    _delta_minus_all: np.ndarray | None = field(default=None, repr=False)

    def get_t(self, energy_idx: int, proto_idx: int) -> np.ndarray:
        return self.table[energy_idx][proto_idx].t

    def _materialize_bulk(self) -> None:
        if (
            self._lmax_used_all is not None
            and self._t_all is not None
            and self._t_minus_all is not None
            and self._delta_all is not None
            and self._delta_minus_all is not None
        ):
            return
        n_e = int(self.n_energies)
        n_p = int(self.n_prototypes)
        nl = max(1, int(self.max_l_global) + 1)
        lmax_mat = np.zeros((n_e, n_p), dtype=np.int32)
        t_arr = np.zeros((n_e, n_p, nl), dtype=np.complex128)
        tm_arr = np.zeros((n_e, n_p, nl), dtype=np.complex128)
        d_arr = np.zeros((n_e, n_p, nl), dtype=np.complex128)
        dm_arr = np.zeros((n_e, n_p, nl), dtype=np.complex128)
        for ie in range(n_e):
            for ip in range(n_p):
                ent = self.table[ie][ip]
                lu = ent.lmax_used + 1
                lmax_mat[ie, ip] = ent.lmax_used
                t_arr[ie, ip, :lu] = ent.t
                tm_arr[ie, ip, :lu] = ent.t_minus
                d_arr[ie, ip, :lu] = ent.delta
                dm_arr[ie, ip, :lu] = ent.delta_minus if ent.delta_minus is not None else ent.delta
        self._lmax_used_all = lmax_mat
        self._t_all = t_arr
        self._t_minus_all = tm_arr
        self._delta_all = d_arr
        self._delta_minus_all = dm_arr

    @property
    def k_tilde_angstrom(self) -> np.ndarray:
        """Complex effective wavevector in canonical e^{+ikr} convention (Angstrom^-1)."""
        return np.ascontiguousarray(self.k_eff / BOHR_TO_ANGSTROM, dtype=np.complex128)

    @property
    def lmax_used(self) -> np.ndarray:
        """Per-(energy, prototype) angular-momentum cutoff array, int32 shape [n_e, n_p]."""
        self._materialize_bulk()
        assert self._lmax_used_all is not None
        return self._lmax_used_all

    @property
    def t_all(self) -> np.ndarray:
        """Contiguous t_l+ (or spin-averaged t_l) array, complex128 [n_e, n_p, max_l_global+1]."""
        self._materialize_bulk()
        assert self._t_all is not None
        return self._t_all

    @property
    def t_minus_all(self) -> np.ndarray:
        """Contiguous t_l- array (j=l-1/2 in SO; equals t_all in NR/SR), complex128 [n_e, n_p, max_l_global+1]."""
        self._materialize_bulk()
        assert self._t_minus_all is not None
        return self._t_minus_all

    @property
    def delta_all(self) -> np.ndarray:
        """Contiguous complex phase-shift delta_l+ array, complex128 [n_e, n_p, max_l_global+1]."""
        self._materialize_bulk()
        assert self._delta_all is not None
        return self._delta_all

    @property
    def delta_minus_all(self) -> np.ndarray:
        """Contiguous complex phase-shift delta_l- array, complex128 [n_e, n_p, max_l_global+1]."""
        self._materialize_bulk()
        assert self._delta_minus_all is not None
        return self._delta_minus_all

    @property
    def v0_snell_ev(self) -> np.ndarray:
        """Real inner-potential shift V_{0,snell}(E) in eV such that E_int = E_ext + V_{0,snell}(E)."""
        return np.ascontiguousarray((float(self.ef_tr_ry) - np.real(self.v0_ry)) * RY_TO_EV, dtype=np.float64)

    @property
    def v_mt0_ev(self) -> float:
        """Static interstitial muffin-tin zero V_cons in eV."""
        return float(self.v_cons_ry * RY_TO_EV)

    @property
    def v0_ev(self) -> np.ndarray:
        """Complex optical inner potential V0(E) in eV."""
        return np.ascontiguousarray(self.v0_ry * RY_TO_EV, dtype=np.complex128)

    @property
    def ef_tr_ev(self) -> float:
        """Interstitial Fermi/reference level E_{F,tr} in eV."""
        return float(self.ef_tr_ry * RY_TO_EV)

    @property
    def imfp_angstrom(self) -> np.ndarray:
        """Derived inelastic mean free path lambda(E) = 1 / (2 Im k_eff) in Angstroms."""
        kim = np.imag(self.k_eff)
        out = np.full(kim.shape, np.inf, dtype=np.float64)
        mask = kim > 1e-15
        out[mask] = (0.5 / kim[mask]) * BOHR_TO_ANGSTROM
        return out

    def device_ptrs(self) -> dict[str, int | str | None]:
        """Return handle-owned CUDA device pointers (interleaved complex128) for zero-copy handoff.

        Pointers stay valid until this `TMatrixResult` is freed (`_handle` released).
        """
        if not self._handle:
            raise RuntimeError("TMatrixResult has no active C handle (freed or loaded from disk).")
        lib = get_lib()
        fn = getattr(lib, "taris_tmatrix_get_device_ptrs", None)
        if fn is None:
            raise RuntimeError("Loaded libtaris does not export taris_tmatrix_get_device_ptrs.")
        view = C_TarisTmatDeviceView()
        rc = int(fn(ctypes.c_void_p(self._handle), ctypes.byref(view)))
        if rc != 0:
            raise RuntimeError(f"taris_tmatrix_get_device_ptrs failed with code {rc}")
        return view.to_dict()

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            try:
                get_lib().taris_free_tmatrix(ctypes.c_void_p(handle))
            except Exception:
                pass
            self._handle = 0


_TMAT_BULK_CACHE: dict[int, object | None] = {}


def _get_tmat_bulk_fn(lib: ctypes.CDLL):
    key = id(lib)
    if key in _TMAT_BULK_CACHE:
        return _TMAT_BULK_CACHE[key]
    fn = getattr(lib, "taris_tmatrix_unpack_bulk", None)
    if fn is not None:
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        c_int_p = ctypes.POINTER(ctypes.c_int)
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_int_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
        ]
        fn.restype = ctypes.c_int
    _TMAT_BULK_CACHE[key] = fn
    return fn


def compute_tmatrix(
    mt: MuffinTinResult,
    energies_ev: Sequence[float] | np.ndarray,
    relativity: str | int | RelativisticMode = "sr",
    lmax_mode: str | int | LmaxMode = "true_ke",
    imposed_lmax: int = 15,
    max_tl: int = 40,
    tl_threshold: float = 1e-4,
    gamma_ev: float = 0.0,
    backend: str | int = "cpu",
    precision: str | int = "fp64",
    imfp_override_angstrom: Sequence[float] | np.ndarray | None = None,
    *,
    v0_shift_ev: float = 0.0,
    real_phases_only: bool = False,
    l_promote_cutoff: int = 14,
    poles: PoleSet | None = None,
    mpse_config: MpseConfig | Mapping[str, Any] | None = None,
) -> TMatrixResult:
    """Compute complex scattering t-matrices in canonical e^{+ikr} convention (CPU OpenMP or CUDA sm_86)."""
    if not mt._handle:
        raise RuntimeError("MuffinTinResult handle has been freed.")
    lib = get_lib()
    e_ev = np.ascontiguousarray(energies_ev, dtype=np.float64)
    e_ry = np.ascontiguousarray(e_ev * EV_TO_RY, dtype=np.float64)
    rel_enum = parse_relativity(relativity)
    lmode_enum = parse_lmax_mode(lmax_mode)
    be_enum = parse_backend(backend)
    prec_enum = parse_precision(precision)
    tel = C_TarisTelemetry()
    err = ctypes.c_int(0)
    imfp_ptr = ctypes.POINTER(ctypes.c_double)()
    if imfp_override_angstrom is not None:
        imfp_a = np.ascontiguousarray(imfp_override_angstrom, dtype=np.float64)
        if imfp_a.shape != e_ev.shape:
            raise ValueError(f"imfp_override_angstrom shape {imfp_a.shape} != energies shape {e_ev.shape}")
        imfp_bohr = np.ascontiguousarray(imfp_a * ANGSTROM_TO_BOHR, dtype=np.float64)
        imfp_ptr = imfp_bohr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    mcfg = normalize_mpse_config(mpse_config)
    use_v3 = (
        poles is not None
        or mcfg is not None
        or mt.xc_mode in (XcType.MPSE_COMPLEX, XcType.MPSE_REAL, XcType.PENN_COMPLEX)
    )
    if use_v3:
        if not hasattr(lib, "taris_compute_tmatrix_v3"):
            raise RuntimeError("Loaded libtaris does not export taris_compute_tmatrix_v3.")
        opts = C_TarisTmatOptions()
        lib.taris_tmat_options_default(ctypes.byref(opts))
        opts.struct_size = ctypes.sizeof(C_TarisTmatOptions)
        opts.rel_mode = int(rel_enum)
        opts.lmax_mode = int(lmode_enum)
        opts.imposed_lmax = int(imposed_lmax)
        opts.max_tl = int(max_tl)
        opts.tl_threshold = float(tl_threshold)
        opts.gamma_ry = float(gamma_ev) * EV_TO_RY
        opts.v0_shift_ry = float(v0_shift_ev) * EV_TO_RY
        opts.imfp_override_bohr = imfp_ptr
        opts.real_phases_only = 1 if real_phases_only else 0
        opts.l_promote_cutoff = int(l_promote_cutoff)
        opts.backend = int(be_enum)
        opts.precision = int(prec_enum)
        opts.poles_override = (
            ctypes.c_void_p(poles._require_handle()) if poles is not None else ctypes.c_void_p(0)
        )
        c_mcfg = mcfg.to_c_struct() if mcfg is not None else None
        opts.mpse_override = (
            ctypes.pointer(c_mcfg) if c_mcfg is not None else ctypes.POINTER(C_TarisMpseConfig)()
        )
        handle = lib.taris_compute_tmatrix_v3(
            ctypes.c_void_p(mt._handle),
            e_ry.size,
            e_ry.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(opts),
            ctypes.byref(tel),
            ctypes.byref(err),
        )
        if err.value != 0 or not handle:
            raise RuntimeError(f"taris_compute_tmatrix_v3 failed with code {err.value}")
    else:
        handle = lib.taris_compute_tmatrix_v2(
            ctypes.c_void_p(mt._handle),
            e_ry.size,
            e_ry.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(rel_enum),
            int(lmode_enum),
            int(imposed_lmax),
            int(max_tl),
            float(tl_threshold),
            float(gamma_ev) * EV_TO_RY,
            imfp_ptr,
            float(v0_shift_ev) * EV_TO_RY,
            1 if real_phases_only else 0,
            int(l_promote_cutoff),
            int(be_enum),
            int(prec_enum),
            ctypes.byref(tel),
            ctypes.byref(err),
        )
        if err.value != 0 or not handle:
            raise RuntimeError(f"taris_compute_tmatrix_v2 failed with code {err.value}")

    try:
        n_e = int(lib.taris_tmat_n_energies(ctypes.c_void_p(handle)))
        n_p = int(lib.taris_tmat_n_prototypes(ctypes.c_void_p(handle)))
        max_l_glob = int(lib.taris_tmat_max_l_global(ctypes.c_void_p(handle)))

        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        c_int_p = ctypes.POINTER(ctypes.c_int)
        bulk_fn = _get_tmat_bulk_fn(lib)
        lmax_bulk: np.ndarray | None = None
        t_bulk: np.ndarray | None = None
        tm_bulk: np.ndarray | None = None
        d_bulk: np.ndarray | None = None
        dm_bulk: np.ndarray | None = None
        if bulk_fn is not None:
            stride = max(1, max_l_glob + 1)
            k_re = np.empty(n_e, dtype=np.float64)
            k_im = np.empty(n_e, dtype=np.float64)
            v_re = np.empty(n_e, dtype=np.float64)
            v_im = np.empty(n_e, dtype=np.float64)
            lmax_buf = np.empty((n_e, n_p), dtype=np.int32)
            shape3 = (n_e, n_p, stride)
            t_re = np.empty(shape3, dtype=np.float64)
            t_im = np.empty(shape3, dtype=np.float64)
            tm_re = np.empty(shape3, dtype=np.float64)
            tm_im = np.empty(shape3, dtype=np.float64)
            d_re = np.empty(shape3, dtype=np.float64)
            d_im = np.empty(shape3, dtype=np.float64)
            dm_re = np.empty(shape3, dtype=np.float64)
            dm_im = np.empty(shape3, dtype=np.float64)
            rc = bulk_fn(
                ctypes.c_void_p(handle),
                stride,
                k_re.ctypes.data_as(c_dbl_p),
                k_im.ctypes.data_as(c_dbl_p),
                v_re.ctypes.data_as(c_dbl_p),
                v_im.ctypes.data_as(c_dbl_p),
                lmax_buf.ctypes.data_as(c_int_p),
                t_re.ctypes.data_as(c_dbl_p),
                t_im.ctypes.data_as(c_dbl_p),
                tm_re.ctypes.data_as(c_dbl_p),
                tm_im.ctypes.data_as(c_dbl_p),
                d_re.ctypes.data_as(c_dbl_p),
                d_im.ctypes.data_as(c_dbl_p),
                dm_re.ctypes.data_as(c_dbl_p),
                dm_im.ctypes.data_as(c_dbl_p),
            )
            if rc != 0:
                raise RuntimeError(f"taris_tmatrix_unpack_bulk failed with code {rc}")
            k_eff = k_re + 1j * k_im
            v0_ry = v_re + 1j * v_im
            t_all = t_re + 1j * t_im
            tm_all = tm_re + 1j * tm_im
            d_all = d_re + 1j * d_im
            dm_all = dm_re + 1j * dm_im
            lmax_bulk = lmax_buf
            t_bulk = t_all
            tm_bulk = tm_all
            d_bulk = d_all
            dm_bulk = dm_all
            lmax_rows = lmax_buf.tolist()
            proto_cls = PrototypeTMatrix
            table = [
                [
                    proto_cls(
                        energy_idx=ie,
                        proto_idx=ip,
                        lmax_used=lu,
                        t=t_row[ip, : lu + 1],
                        t_minus=tm_row[ip, : lu + 1],
                        delta=d_row[ip, : lu + 1],
                        delta_minus=dm_row[ip, : lu + 1],
                    )
                    for ip, lu in enumerate(lmax_rows[ie])
                ]
                for ie, (t_row, tm_row, d_row, dm_row) in enumerate(zip(t_all, tm_all, d_all, dm_all))
            ]
        else:
            k_eff = np.empty(n_e, dtype=np.complex128)
            v0_ry = np.empty(n_e, dtype=np.complex128)
            kre, kim = ctypes.c_double(0.0), ctypes.c_double(0.0)
            vre, vim = ctypes.c_double(0.0), ctypes.c_double(0.0)
            for ie in range(n_e):
                lib.taris_tmat_k_eff(ctypes.c_void_p(handle), ie, ctypes.byref(kre), ctypes.byref(kim))
                lib.taris_tmat_v0_ry(ctypes.c_void_p(handle), ie, ctypes.byref(vre), ctypes.byref(vim))
                k_eff[ie] = kre.value + 1j * kim.value
                v0_ry[ie] = vre.value + 1j * vim.value

            table: list[list[PrototypeTMatrix]] = []
            for ie in range(n_e):
                row: list[PrototypeTMatrix] = []
                for ip in range(n_p):
                    lu = int(lib.taris_tmat_entry_lmax(ctypes.c_void_p(handle), ie, ip))
                    n_ch = lu + 1
                    tre, tim = np.empty(n_ch, dtype=np.float64), np.empty(n_ch, dtype=np.float64)
                    tmre, tmim = np.empty(n_ch, dtype=np.float64), np.empty(n_ch, dtype=np.float64)
                    dre, dim = np.empty(n_ch, dtype=np.float64), np.empty(n_ch, dtype=np.float64)
                    rc = lib.taris_tmat_get_entry(
                        ctypes.c_void_p(handle),
                        ie,
                        ip,
                        tre.ctypes.data_as(c_dbl_p),
                        tim.ctypes.data_as(c_dbl_p),
                        tmre.ctypes.data_as(c_dbl_p),
                        tmim.ctypes.data_as(c_dbl_p),
                        dre.ctypes.data_as(c_dbl_p),
                        dim.ctypes.data_as(c_dbl_p),
                    )
                    if rc != 0:
                        raise RuntimeError(f"taris_tmat_get_entry failed with code {rc}")
                    t_m = tmre + 1j * tmim
                    d_p = dre + 1j * dim
                    if rel_enum == RelativisticMode.SO:
                        d_m = -0.5j * np.log(1.0 + 2.0j * t_m)
                        if d_m.size > 0:
                            d_m[0] = 0.0 + 0.0j
                    else:
                        d_m = d_p
                    row.append(
                        PrototypeTMatrix(
                            energy_idx=ie,
                            proto_idx=ip,
                            lmax_used=lu,
                            t=tre + 1j * tim,
                            t_minus=t_m,
                            delta=d_p,
                            delta_minus=d_m,
                        )
                    )
                table.append(row)
    except Exception:
        lib.taris_free_tmatrix(ctypes.c_void_p(handle))
        raise

    return TMatrixResult(
        energies_ev=e_ev,
        energies_ry=e_ry,
        rel_mode=rel_enum,
        lmax_mode=lmode_enum,
        max_l_global=max_l_glob,
        n_energies=n_e,
        n_prototypes=n_p,
        k_eff=k_eff,
        v0_ry=v0_ry,
        table=table,
        _handle=int(handle),
        telemetry=tel.to_dict(),
        ef_tr_ry=float(mt.ef_tr_ry),
        v_cons_ry=float(mt.v_cons_ry),
        _lmax_used_all=lmax_bulk,
        _t_all=t_bulk,
        _t_minus_all=tm_bulk,
        _delta_all=d_bulk,
        _delta_minus_all=dm_bulk,
    )
