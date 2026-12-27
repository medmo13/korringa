"""High-level clean-sheet Calculator API and universal spectroscopy exporters."""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .cache import TarisCache
from .config import (
    CacheConfig,
    ContinuumConfig,
    CoreHole,
    ExecutionConfig,
    OpticalConfig,
    PotentialConfig,
    TarisConfig,
    parse_mt_mode,
)
from .constants import ANGSTROM_TO_BOHR, BOHR_TO_ANGSTROM
from .continuum import (
    LmaxMode,
    PrototypeTMatrix,
    RelativisticMode,
    TMatrixResult,
    compute_tmatrix,
    parse_lmax_mode,
    parse_relativity,
)
from .descriptors import extract_descriptors
from .imfp import resolve_imfp_angstrom
from .io import edac as io_edac
from .io import hdf5 as io_hdf5
from .io import korringa as io_korringa
from .io import mscd as io_mscd
from .io import msspec as io_msspec
from .mpse import MpseConfig, PoleSet, SelfEnergyResult, normalize_mpse_config, query_muffintin_self_energy
from .muffintin import (
    Cluster,
    MuffinTinResult,
    PrototypePotential,
    XcType,
    build_muffintin,
    parse_backend,
    parse_precision,
    parse_xc_mode,
)
from .radial import RadialIntegralsResult, SpectroscopyType, compute_radial_integrals, parse_spectroscopy


@dataclass
class TarisResult:
    """Complete single-site potential, continuum t-matrix, and radial integral output."""

    cluster: Cluster
    muffintin: MuffinTinResult
    tmatrix: TMatrixResult
    radial: RadialIntegralsResult | None
    relativity: str
    spectroscopy: str
    xc: str
    level: str | None
    telemetry: dict[str, object] = field(default_factory=dict)
    config: TarisConfig | None = None
    _poles: PoleSet | None = field(default=None, repr=False)
    _mpse_config: MpseConfig | None = field(default=None, repr=False)

    def query_self_energy(
        self,
        energies_ev: Sequence[float] | np.ndarray | None = None,
        *,
        per_pole: bool = False,
    ) -> SelfEnergyResult:
        """Query the interstitial self-energy associated with this `TarisResult`."""
        e_arr = self.tmatrix.energies_ev if energies_ev is None else energies_ev
        gamma_ev = float(self.config.optical.gamma_ev) if self.config is not None else 0.0
        v0_shift_ev = float(self.config.optical.v0_shift_ev) if self.config is not None else 0.0
        return query_muffintin_self_energy(
            self.muffintin,
            e_arr,
            poles=self._poles,
            mpse_config=self._mpse_config,
            relativity=self.relativity,
            gamma_ev=gamma_ev,
            v0_shift_ev=v0_shift_ev,
            per_pole=per_pole,
        )

    def extract_descriptors(
        self, *, r_cut_angstrom: float = 6.0, rdf_bins: int = 8, max_l_moments: int = 4
    ) -> dict[str, Any]:
        """Extract on-the-fly structural, electronic, and scattering ML descriptors."""
        return extract_descriptors(
            self,
            r_cut_angstrom=r_cut_angstrom,
            rdf_bins=rdf_bins,
            max_l_moments=max_l_moments,
        )

    def to_hdf5(
        self,
        path: str | pathlib.Path,
        *,
        compression: str = "gzip",
        compression_opts: int = 4,
        include_descriptors: bool = True,
        include_potentials: bool = True,
        notes: str | None = None,
    ) -> pathlib.Path:
        """Save full TarisResult in compressed NOMAD/NeXus HDF5 format."""
        return io_hdf5.save_hdf5(
            self,
            path,
            compression=compression,
            compression_opts=compression_opts,
            include_descriptors=include_descriptors,
            include_potentials=include_potentials,
            notes=notes,
        )

    def export_nomad(self, path: str | pathlib.Path | None = None) -> dict[str, Any]:
        """Generate a NOMAD Metainfo-compatible JSON archive dictionary."""
        return io_hdf5.export_nomad_archive_json(self, path=path)

    def export_korringa(
        self,
        path: str | pathlib.Path,
        *,
        t_convention: str = "edac",
        compressed: bool = True,
    ) -> pathlib.Path:
        """Export a self-describing `.npz` bundle (`taris.korringa_bundle/v1`) for `korringa (0.1.2)`."""
        return io_korringa.export_korringa(
            self,
            path,
            t_convention=t_convention,
            compressed=compressed,
        )

    def export_msspec(
        self,
        folder: str | pathlib.Path,
        proto_rep_atoms: Sequence[int] | None = None,
        write_cluster: bool = True,
    ) -> dict[str, pathlib.Path]:
        """Export fort.35 (tmatrix.tl), fort.55 (tmatrix.rad), and cluster.clu to `folder`."""
        out_dir = pathlib.Path(folder)
        out_dir.mkdir(parents=True, exist_ok=True)
        mt = self.muffintin
        tm = self.tmatrix

        # Conjugate (k, t_l) into MsSpec/PHAGEN e^{-ikr} outgoing-wave convention
        k_angs_ph = np.conj(tm.k_eff) / BOHR_TO_ANGSTROM
        if proto_rep_atoms is None:
            proto_map = list(range(mt.n_prototypes))
        else:
            proto_map = [int(mt.atom_to_proto[int(a)]) for a in proto_rep_atoms]
        n_e = tm.n_energies
        tl_ph = [[np.conj(tm.table[ie][ip].t) for ie in range(n_e)] for ip in proto_map]
        tl_spin = None
        if self.relativity.lower() == "so":
            tl_spin = [[np.conj(tm.table[ie][ip].t_minus) for ie in range(n_e)] for ip in proto_map]

        tl_path = out_dir / "tmatrix.tl"
        f35_path = out_dir / "fort.35"
        # Match PHAGEN phagen_scf_2.2_dp.f:559 (0 = real potential, 1 = complex potential)
        xc_l = self.xc.lower()
        ipot = 0 if xc_l in ("xalpha", "dh_real", "hl_real", "mpse_real", "real") else 1
        for p in (tl_path, f35_path):
            io_msspec.write_tmatrix_tl(
                p,
                k_angs_ph,
                tl_ph,
                energies_ev=tm.energies_ev,
                itl=1,
                ipot=ipot,
                lmax_mode=int(tm.lmax_mode),
                tl_spin=tl_spin,
            )

        clu_path = out_dir / "cluster.clu"
        if write_cluster:
            rel_pos = (
                self.cluster.positions_angstrom
                - self.cluster.positions_angstrom[self.cluster.absorber_index][None, :]
            )
            io_msspec.write_cluster_clu(
                clu_path,
                rel_pos,
                mt.atom_to_proto + 1,
                symbols=self.cluster.symbols,
                ipha=2,
                atomic_numbers=self.cluster.atomic_numbers,
            )

        rad_path = out_dir / "tmatrix.rad"
        f55_path = out_dir / "fort.55"
        if self.radial is not None:
            l0 = self.radial.l0
            t_e1 = np.zeros((n_e, 2), dtype=np.complex128)
            t_e2 = np.zeros((n_e, 3), dtype=np.complex128)
            t_e1_so = np.zeros((n_e, 2), dtype=np.complex128)
            t_e2_so = np.zeros((n_e, 3), dtype=np.complex128)
            abs_p = self.radial.proto_idx
            for ie in range(n_e):
                ent = tm.table[ie][abs_p]
                lu = ent.lmax_used
                if l0 - 1 >= 0 and l0 - 1 <= lu:
                    t_e1[ie, 0] = ent.t[l0 - 1]
                    t_e1_so[ie, 0] = ent.t_minus[l0 - 1]
                if l0 + 1 <= lu:
                    t_e1[ie, 1] = ent.t[l0 + 1]
                    t_e1_so[ie, 1] = ent.t_minus[l0 + 1]
                if l0 - 2 >= 0 and l0 - 2 <= lu:
                    t_e2[ie, 0] = ent.t[l0 - 2]
                    t_e2_so[ie, 0] = ent.t_minus[l0 - 2]
                if l0 <= lu:
                    t_e2[ie, 1] = ent.t[l0]
                    t_e2_so[ie, 1] = ent.t_minus[l0]
                if l0 + 2 <= lu:
                    t_e2[ie, 2] = ent.t[l0 + 2]
                    t_e2_so[ie, 2] = ent.t_minus[l0 + 2]

            for p in (rad_path, f55_path):
                io_msspec.write_tmatrix_rad(
                    p,
                    tm.k_eff,
                    self.radial.e1,
                    self.radial.e2,
                    t_e1,
                    t_e2,
                    relativity=self.relativity,
                    spectroscopy=self.spectroscopy,
                    e1_so=self.radial.e1_so,
                    e2_so=self.radial.e2_so,
                    t_e1_so=t_e1_so,
                    t_e2_so=t_e2_so,
                )

        out: dict[str, pathlib.Path] = {"tmatrix.tl": tl_path, "fort.35": f35_path}
        if self.radial is not None:
            out["tmatrix.rad"] = rad_path
            out["fort.55"] = f55_path
        if write_cluster:
            out["cluster.clu"] = clu_path
        return out

    def export_edac(self, folder: str | pathlib.Path, comp: str = "tmatrix") -> dict[str, pathlib.Path]:
        """Export EDAC external phases/tmatrix files (`phases_proto_*.dat`) in canonical e^{+ikr} convention."""
        if comp not in ("tmatrix", "tl", "complex", "real"):
            raise ValueError(f"Unsupported EDAC component tag: {comp!r}")
        out_dir = pathlib.Path(folder)
        out_dir.mkdir(parents=True, exist_ok=True)
        tm = self.tmatrix
        n_e = tm.n_energies
        k_angs = np.real(tm.k_eff) / BOHR_TO_ANGSTROM
        lmax = tm.max_l_global
        nl = lmax + 1
        rel_l = self.relativity.lower()
        mode = "so" if rel_l == "so" else "regular"
        n_c = 2 if mode == "so" else 1

        exported: dict[str, pathlib.Path] = {}
        for ip, proto in enumerate(self.muffintin.prototypes):
            arr = np.zeros((n_e, n_c, nl), dtype=np.complex128)
            for ie in range(n_e):
                ent = tm.table[ie][ip]
                lu = ent.lmax_used + 1
                if comp == "tmatrix":
                    arr[ie, 0, :lu] = ent.t
                    if n_c == 2:
                        arr[ie, 1, :lu] = ent.t_minus
                else:
                    arr[ie, 0, :lu] = ent.delta
                    if n_c == 2:
                        arr[ie, 1, :lu] = ent.delta_minus if hasattr(ent, "delta_minus") else ent.delta
            fname = out_dir / f"phases_proto_{ip}_{proto.symbol.strip()}.dat"
            io_edac.write_phases(fname, k_angs, arr, mode=mode, comp=comp, units="k(A)")
            exported[f"proto_{ip}"] = fname
        if self.radial is not None and self.spectroscopy.upper() != "LEED":
            rfile = out_dir / f"rmat_{self.level or 'core'}.dat"
            io_edac.write_rmat(rfile, k_angs, self.radial.e1, l0=self.radial.l0, units="k(A)")
            exported["rmat"] = rfile
        return exported

    def export_mscd(self, folder: str | pathlib.Path) -> dict[str, pathlib.Path]:
        """Export MSCD `ps_*.txt` (datakind 711) and `rm_*.txt` (datakind 721) files."""
        out_dir = pathlib.Path(folder)
        out_dir.mkdir(parents=True, exist_ok=True)
        tm = self.tmatrix
        n_e = tm.n_energies
        k_angs = np.real(tm.k_eff) / BOHR_TO_ANGSTROM
        lmax = tm.max_l_global
        nl = lmax + 1
        exported: dict[str, pathlib.Path] = {}

        for ip, proto in enumerate(self.muffintin.prototypes):
            phases = np.zeros((n_e, nl), dtype=np.float64)
            for ie in range(n_e):
                ent = tm.table[ie][ip]
                phases[ie, : ent.lmax_used + 1] = np.real(ent.delta)
            # Ensure phase shifts vary continuously vs energy without pi branch jumps for MSCD splines
            if n_e >= 2:
                for l in range(nl):
                    phases[:, l] = np.unwrap(2.0 * phases[:, l]) * 0.5
            pfile = out_dir / f"ps_proto_{ip}_{proto.symbol.strip()}.txt"
            io_mscd.write_phase_file(
                pfile, k_angs, phases, title=f"{proto.symbol.strip()} phase shifts (Taris)"
            )
            exported[f"ps_{ip}"] = pfile

        if self.radial is not None and self.spectroscopy.upper() != "LEED":
            rp1 = np.abs(self.radial.e1[:, 1])
            pp1 = np.unwrap(np.angle(-self.radial.e1[:, 1]))
            rm1 = np.abs(self.radial.e1[:, 0]) if self.radial.l0 >= 1 else None
            pm1 = np.unwrap(np.angle(-self.radial.e1[:, 0])) if self.radial.l0 >= 1 else None
            rfile = out_dir / f"rm_{self.level or 'core'}.txt"
            io_mscd.write_radma_file(
                rfile,
                k_angs,
                rp1,
                pp1,
                r_lm1=rm1,
                phase_lm1=pm1,
                title=f"{self.cluster.symbols[self.cluster.absorber_index]} {self.level} radial matrix (Taris)",
            )
            exported["radma"] = rfile
        return exported

    def plot_potentials(self, **kwargs: Any):
        """Plot prototype muffin-tin potentials (`taris.viz.plot_potentials`)."""
        from .viz import plot_potentials

        return plot_potentials(self, **kwargs)

    def plot_tmatrix(self, **kwargs: Any):
        """Plot |t_l| partial-wave scattering magnitudes and IMFP (`taris.viz.plot_tmatrix`)."""
        from .viz import plot_tmatrix

        return plot_tmatrix(self, **kwargs)


_UNSET = object()


class Calculator:
    """High-level Taris calculator for clean-sheet scattering and radial integrals (CPU / CUDA sm_86)."""

    def __init__(
        self,
        spectroscopy: str = _UNSET,  # type: ignore[assignment]
        xc: str = _UNSET,  # type: ignore[assignment]
        relativity: str = _UNSET,  # type: ignore[assignment]
        lmax_mode: str = _UNSET,  # type: ignore[assignment]
        imposed_lmax: int = _UNSET,  # type: ignore[assignment]
        max_tl: int = _UNSET,  # type: ignore[assignment]
        tl_threshold: float = _UNSET,  # type: ignore[assignment]
        gamma_ev: float = _UNSET,  # type: ignore[assignment]
        radius_overlapping: float = _UNSET,  # type: ignore[assignment]
        hydrogen_radius_angstrom: float = _UNSET,  # type: ignore[assignment]
        alpha_xalpha: float = _UNSET,  # type: ignore[assignment]
        backend: str = _UNSET,  # type: ignore[assignment]
        precision: str = _UNSET,  # type: ignore[assignment]
        imfp: str | float | Sequence[float] | Callable[[np.ndarray], np.ndarray] | None = _UNSET,  # type: ignore[assignment]
        imfp_params: Mapping[str, Any] | None = _UNSET,  # type: ignore[assignment]
        *,
        config: TarisConfig | None = None,
        mt_mode: str = _UNSET,  # type: ignore[assignment]
        element_overlaps: Mapping[str, float] | None = _UNSET,  # type: ignore[assignment]
        r_mt_overrides: Mapping[str, float] | None = _UNSET,  # type: ignore[assignment]
        use_prototypes: bool = _UNSET,  # type: ignore[assignment]
        proto_tol_bohr: float = _UNSET,  # type: ignore[assignment]
        v0_shift_ev: float = _UNSET,  # type: ignore[assignment]
        real_phases_only: bool = _UNSET,  # type: ignore[assignment]
        l_promote_cutoff: int = _UNSET,  # type: ignore[assignment]
        s02: float = _UNSET,  # type: ignore[assignment]
        core_hole_fraction: float = _UNSET,  # type: ignore[assignment]
        charge_relaxation: bool | None = _UNSET,  # type: ignore[assignment]
        visualize: bool = _UNSET,  # type: ignore[assignment]
        poles: PoleSet | None = None,
        mpse_config: MpseConfig | Mapping[str, Any] | None = _UNSET,  # type: ignore[assignment]
        cache: TarisCache | CacheConfig | bool = True,
    ) -> None:
        base = config if config is not None else TarisConfig()

        def _pick(val, default):
            return default if val is _UNSET else val

        self.spectroscopy = str(_pick(spectroscopy, base.spectroscopy))
        self.xc = str(_pick(xc, base.potential.xc))
        self.relativity = str(_pick(relativity, base.continuum.relativistic))
        self.lmax_mode = str(_pick(lmax_mode, base.continuum.lmax_mode))
        self.imposed_lmax = int(_pick(imposed_lmax, base.continuum.imposed_lmax))
        self.max_tl = int(_pick(max_tl, base.continuum.max_tl))
        self.tl_threshold = float(_pick(tl_threshold, base.continuum.tl_threshold))
        self.gamma_ev = float(_pick(gamma_ev, base.optical.gamma_ev))
        self.radius_overlapping = float(_pick(radius_overlapping, base.potential.radius_overlapping))
        self.hydrogen_radius_angstrom = float(
            _pick(hydrogen_radius_angstrom, base.potential.hydrogen_radius_angstrom)
        )
        self.alpha_xalpha = float(_pick(alpha_xalpha, base.potential.alpha_xalpha))
        self.backend = str(_pick(backend, base.execution.backend))
        self.precision = str(_pick(precision, base.execution.precision))
        self.imfp = _pick(imfp, base.optical.imfp)
        self.imfp_params = _pick(imfp_params, base.optical.imfp_params)

        self.mt_mode = str(_pick(mt_mode, base.potential.mt_mode))
        self.element_overlaps = dict(_pick(element_overlaps, base.potential.element_overlaps) or {})
        self.r_mt_overrides = dict(_pick(r_mt_overrides, base.potential.r_mt_overrides) or {})
        self.use_prototypes = bool(_pick(use_prototypes, base.potential.use_prototypes))
        self.proto_tol_bohr = float(_pick(proto_tol_bohr, base.potential.proto_tol_bohr))
        self.v0_shift_ev = float(_pick(v0_shift_ev, base.optical.v0_shift_ev))
        self.real_phases_only = bool(_pick(real_phases_only, base.continuum.real_phases_only))
        self.l_promote_cutoff = int(_pick(l_promote_cutoff, base.execution.l_promote_cutoff))
        self.visualize = bool(_pick(visualize, base.execution.visualize))
        self.s02 = float(_pick(s02, base.continuum.s02))
        self.default_core_hole_level = base.core_hole.level
        self._explicit_core_hole_fraction = core_hole_fraction is not _UNSET
        self.core_hole_fraction = float(_pick(core_hole_fraction, base.core_hole.fraction))
        self._explicit_charge_relaxation = charge_relaxation is not _UNSET and charge_relaxation is not None
        self.default_charge_relaxation = (
            base.core_hole.relaxed
            if charge_relaxation is _UNSET or charge_relaxation is None
            else bool(charge_relaxation)
        )
        self.poles: PoleSet | None = poles
        raw_mpse = base.optical.mpse if mpse_config is _UNSET else mpse_config
        self.mpse_config: MpseConfig | None = normalize_mpse_config(raw_mpse)

        parse_spectroscopy(self.spectroscopy)
        parse_xc_mode(self.xc)
        parse_mt_mode(self.mt_mode)
        parse_relativity(self.relativity)
        parse_lmax_mode(self.lmax_mode)
        parse_backend(self.backend)
        parse_precision(self.precision)

        if isinstance(cache, TarisCache):
            self.cache: TarisCache | None = cache
        elif isinstance(cache, CacheConfig):
            self.cache = TarisCache(cache)
        elif cache is False:
            self.cache = None
        else:
            self.cache = TarisCache(base.cache if config is not None else CacheConfig())

        self.config = TarisConfig(
            spectroscopy=self.spectroscopy,
            core_hole=CoreHole(
                level=self.default_core_hole_level,
                fraction=self.core_hole_fraction,
                relaxed=self.default_charge_relaxation,
            ),
            potential=PotentialConfig(
                xc=self.xc,
                alpha_xalpha=self.alpha_xalpha,
                mt_mode=self.mt_mode,
                radius_overlapping=self.radius_overlapping,
                element_overlaps=dict(self.element_overlaps),
                r_mt_overrides=dict(self.r_mt_overrides),
                hydrogen_radius_angstrom=self.hydrogen_radius_angstrom,
                use_prototypes=self.use_prototypes,
                proto_tol_bohr=self.proto_tol_bohr,
            ),
            optical=OpticalConfig(
                gamma_ev=self.gamma_ev,
                imfp=(
                    self.imfp.tolist()
                    if isinstance(self.imfp, np.ndarray)
                    else (self.imfp if not callable(self.imfp) else "callable")
                ),
                imfp_params=dict(self.imfp_params) if self.imfp_params is not None else None,
                v0_shift_ev=self.v0_shift_ev,
                mpse=self.mpse_config.to_dict() if self.mpse_config is not None else None,
            ),
            continuum=ContinuumConfig(
                relativistic=self.relativity,
                lmax_mode=self.lmax_mode,
                imposed_lmax=self.imposed_lmax,
                max_tl=self.max_tl,
                tl_threshold=self.tl_threshold,
                real_phases_only=self.real_phases_only,
                s02=self.s02,
            ),
            execution=ExecutionConfig(
                backend=self.backend,
                precision=self.precision,
                l_promote_cutoff=self.l_promote_cutoff,
                visualize=self.visualize,
            ),
            cache=self.cache.config
            if self.cache is not None
            else CacheConfig(scf_cache=False, mt_cache_mb=0),
        )

    @classmethod
    def from_config(cls, config: TarisConfig, **overrides: Any) -> "Calculator":
        """Construct a `Calculator` from a `TarisConfig` preset or JSON config."""
        return cls(config=config, **overrides)

    def _serialize_to_npz(self, result: TarisResult) -> dict[str, np.ndarray]:
        mt = result.muffintin
        tm = result.tmatrix
        lmax_mat = tm.lmax_used
        t_arr = tm.t_all
        tm_arr = tm.t_minus_all
        d_arr = tm.delta_all
        dm_arr = tm.delta_minus_all
        arrs: dict[str, np.ndarray] = {
            "mt_scalars": np.array(
                [
                    mt.n_atoms,
                    mt.n_prototypes,
                    mt.v_cons_ry,
                    mt.rho_int,
                    mt.rs_int,
                    mt.ef_tr_ry,
                    int(mt.xc_mode),
                ],
                dtype=np.float64,
            ),
            "atom_to_proto": np.asarray(mt.atom_to_proto, dtype=np.int64),
            "proto_z": np.array([p.z for p in mt.prototypes], dtype=np.int32),
            "proto_rmt_bohr": np.array([p.r_mt_bohr for p in mt.prototypes], dtype=np.float64),
            "proto_rws_bohr": np.array([p.r_ws_bohr for p in mt.prototypes], dtype=np.float64),
            "energies_ev": tm.energies_ev,
            "energies_ry": tm.energies_ry,
            "k_eff": tm.k_eff,
            "v0_ry": tm.v0_ry,
            "lmax_used": lmax_mat,
            "t": t_arr,
            "t_minus": tm_arr,
            "delta": d_arr,
            "delta_minus": dm_arr,
            "meta_json": np.array(
                [
                    json.dumps(
                        {
                            "tel": result.telemetry,
                            "max_l": tm.max_l_global,
                            "rel": int(tm.rel_mode),
                            "lmode": int(tm.lmax_mode),
                        }
                    )
                ]
            ),
        }
        for ip, p in enumerate(mt.prototypes):
            arrs[f"p_{ip}_r"] = p.r_bohr
            arrs[f"p_{ip}_rho"] = p.rho_rad
            arrs[f"p_{ip}_vc"] = p.v_coul_ry
        if result.radial is not None:
            r = result.radial
            arrs["rad_meta"] = np.array(
                [int(r.spectroscopy), r.proto_idx, r.n0, r.l0, r.s02], dtype=np.float64
            )
            arrs["rad_e1"] = r.e1
            arrs["rad_e2"] = r.e2
            arrs["rad_e1_so"] = r.e1_so
            arrs["rad_e2_so"] = r.e2_so
        return arrs

    def _deserialize_from_npz(
        self, arrs: dict[str, np.ndarray], cl: Cluster, hole_label: str | None
    ) -> TarisResult:
        from .atomic import atomic_symbol_from_z

        sc = arrs["mt_scalars"]
        n_proto = int(sc[1])
        mt = MuffinTinResult(
            n_atoms=int(sc[0]),
            n_prototypes=n_proto,
            atom_to_proto=np.asarray(arrs["atom_to_proto"], dtype=np.int64),
            v_cons_ry=float(sc[2]),
            rho_int=float(sc[3]),
            rs_int=float(sc[4]),
            ef_tr_ry=float(sc[5]),
            xc_mode=XcType(int(sc[6])),
            prototypes=[],
            _handle=0,
            telemetry={},
        )
        pz = arrs["proto_z"]
        prmt = arrs["proto_rmt_bohr"]
        prws = arrs["proto_rws_bohr"]
        for ip in range(n_proto):
            z_val = int(pz[ip])
            mt.prototypes.append(
                PrototypePotential(
                    proto_index=ip,
                    z=z_val,
                    symbol=atomic_symbol_from_z(z_val),
                    r_mt_bohr=float(prmt[ip]),
                    r_ws_bohr=float(prws[ip]),
                    r_bohr=np.asarray(arrs[f"p_{ip}_r"], dtype=np.float64),
                    rho_rad=np.asarray(arrs[f"p_{ip}_rho"], dtype=np.float64),
                    v_coul_ry=np.asarray(arrs[f"p_{ip}_vc"], dtype=np.float64),
                    _parent=mt,
                )
            )

        meta = json.loads(str(arrs["meta_json"][0]))
        lmax_mat = arrs["lmax_used"]
        t_arr, tm_arr, d_arr = arrs["t"], arrs["t_minus"], arrs["delta"]
        dm_arr = arrs["delta_minus"] if "delta_minus" in arrs else d_arr
        n_e, n_p = lmax_mat.shape
        table: list[list[PrototypeTMatrix]] = []
        for ie in range(n_e):
            row: list[PrototypeTMatrix] = []
            for ip in range(n_p):
                lu = int(lmax_mat[ie, ip])
                row.append(
                    PrototypeTMatrix(
                        energy_idx=ie,
                        proto_idx=ip,
                        lmax_used=lu,
                        t=t_arr[ie, ip, : lu + 1],
                        t_minus=tm_arr[ie, ip, : lu + 1],
                        delta=d_arr[ie, ip, : lu + 1],
                        delta_minus=dm_arr[ie, ip, : lu + 1],
                    )
                )
            table.append(row)
        lmax_c = np.ascontiguousarray(lmax_mat, dtype=np.int32)
        t_c = np.ascontiguousarray(t_arr, dtype=np.complex128)
        tm_c = np.ascontiguousarray(tm_arr, dtype=np.complex128)
        d_c = np.ascontiguousarray(d_arr, dtype=np.complex128)
        dm_c = np.ascontiguousarray(dm_arr, dtype=np.complex128)
        tm = TMatrixResult(
            energies_ev=np.asarray(arrs["energies_ev"], dtype=np.float64),
            energies_ry=np.asarray(arrs["energies_ry"], dtype=np.float64),
            rel_mode=RelativisticMode(int(meta["rel"])),
            lmax_mode=LmaxMode(int(meta["lmode"])),
            max_l_global=int(meta["max_l"]),
            n_energies=n_e,
            n_prototypes=n_p,
            k_eff=np.asarray(arrs["k_eff"], dtype=np.complex128),
            v0_ry=np.asarray(arrs["v0_ry"], dtype=np.complex128),
            table=table,
            _handle=0,
            telemetry={},
            ef_tr_ry=float(mt.ef_tr_ry),
            v_cons_ry=float(mt.v_cons_ry),
            _lmax_used_all=lmax_c,
            _t_all=t_c,
            _t_minus_all=tm_c,
            _delta_all=d_c,
            _delta_minus_all=dm_c,
        )
        rad = None
        if "rad_meta" in arrs:
            rm = arrs["rad_meta"]
            rad = RadialIntegralsResult(
                spectroscopy=SpectroscopyType(int(rm[0])),
                level_label=hole_label or "1s",
                proto_idx=int(rm[1]),
                n0=int(rm[2]),
                l0=int(rm[3]),
                n_energies=n_e,
                e1=arrs["rad_e1"],
                e2=arrs["rad_e2"],
                e1_so=arrs["rad_e1_so"],
                e2_so=arrs["rad_e2_so"],
                s02=float(rm[4]),
            )
        tel = dict(meta.get("tel", {}))
        tel["cache_hit"] = "l3_disk"
        return TarisResult(
            cluster=cl,
            muffintin=mt,
            tmatrix=tm,
            radial=rad,
            relativity=self.relativity,
            spectroscopy=self.spectroscopy,
            xc=self.xc,
            level=hole_label,
            telemetry=tel,
            config=self.config,
            _poles=self.poles,
            _mpse_config=self.mpse_config,
        )

    def calculate(
        self,
        cluster: Any,
        kinetic_energy: float | Sequence[float],
        level: str | None = _UNSET,  # type: ignore[assignment]
        *,
        core_hole_fraction: float | None = None,
        show_cluster: bool | None = None,
    ) -> TarisResult:
        """Compute cluster muffin-tin potential, continuum t-matrices, and radial transition integrals.

        Accepts a `taris.Cluster`, `ase.Atoms`, or `pymatgen.Structure`.
        """
        if np.ndim(kinetic_energy) == 0:
            energies_ev = np.array([float(kinetic_energy)], dtype=np.float64)
        else:
            energies_ev = np.asarray(kinetic_energy, dtype=np.float64)
        if (
            energies_ev.ndim != 1
            or energies_ev.size == 0
            or not np.all(np.isfinite(energies_ev))
            or np.any(energies_ev <= 0.0)
        ):
            raise ValueError("kinetic_energy must contain finite positive values in eV.")

        req_level = self.default_core_hole_level if level is _UNSET else level
        spec_up = self.spectroscopy.strip().upper()
        hole_label = None if spec_up == "LEED" else req_level
        frac_val = self.core_hole_fraction if core_hole_fraction is None else float(core_hole_fraction)

        cl = Cluster.from_structure(cluster)
        if show_cluster is True or (show_cluster is None and self.visualize):
            from .viz import view_cluster

            view_cluster(cl, block=False)
        # Apply requested core-hole label / fraction / charge_relaxation cleanly
        holes = list(cl.core_hole_labels) if cl.core_hole_labels is not None else [None] * cl.n_atoms
        frac_explicit = (core_hole_fraction is not None) or self._explicit_core_hole_fraction
        needs_leed_clear = (spec_up == "LEED") and any(h is not None for h in holes)
        needs_hole_update = (hole_label is not None) and (holes[cl.absorber_index] != hole_label)
        needs_frac_update = frac_explicit and (
            cl.core_hole_fraction is None
            or abs(float(cl.core_hole_fraction[cl.absorber_index]) - frac_val) > 1e-9
        )
        needs_relax_update = (cl.charge_relaxation is None and not self.default_charge_relaxation) or (
            self._explicit_charge_relaxation
            and (
                cl.charge_relaxation is None
                or bool(cl.charge_relaxation[cl.absorber_index]) != self.default_charge_relaxation
            )
        )
        if needs_leed_clear or needs_hole_update or needs_frac_update or needs_relax_update:
            new_holes = (
                [None] * cl.n_atoms
                if needs_leed_clear
                else (holes if hole_label is not None else cl.core_hole_labels)
            )
            if hole_label is not None:
                assert new_holes is not None
                new_holes[cl.absorber_index] = hole_label
            if needs_frac_update:
                chf = (
                    np.array(cl.core_hole_fraction, dtype=np.float64, copy=True)
                    if cl.core_hole_fraction is not None
                    else np.ones(cl.n_atoms, dtype=np.float64)
                )
                chf[cl.absorber_index] = frac_val
            else:
                chf = cl.core_hole_fraction
            if needs_relax_update:
                crelax = (
                    np.array(cl.charge_relaxation, dtype=np.int32, copy=True)
                    if cl.charge_relaxation is not None
                    else np.ones(cl.n_atoms, dtype=np.int32)
                )
                crelax[cl.absorber_index] = 1 if self.default_charge_relaxation else 0
            else:
                crelax = cl.charge_relaxation
            cl = Cluster(
                symbols=cl.symbols,
                positions_angstrom=cl.positions_angstrom,
                absorber_index=cl.absorber_index,
                ionicity=cl.ionicity,
                charge_relaxation=crelax,
                core_hole_labels=new_holes,
                r_mt_angstrom=cl.r_mt_angstrom,
                core_hole_fraction=chf,
                overlap_override=cl.overlap_override,
                z_surf_angstrom=cl.z_surf_angstrom,
                temperature_K=cl.temperature_K,
                debye_temp_K=cl.debye_temp_K,
                metadata=dict(cl.metadata),
            )

        pot_params = {
            "xc": self.xc,
            "mt_mode": self.mt_mode,
            "ov": self.radius_overlapping,
            "el_ov": self.element_overlaps,
            "rmt_ov": self.r_mt_overrides,
            "h_r": self.hydrogen_radius_angstrom,
            "alpha": self.alpha_xalpha,
            "use_proto": self.use_prototypes,
            "ptol": self.proto_tol_bohr,
            "be": self.backend,
            "prec": self.precision,
            "relax": bool(self.default_charge_relaxation),
        }
        imfp_is_callable = callable(self.imfp)
        imfp_key = (
            self.imfp.tolist()
            if isinstance(self.imfp, np.ndarray)
            else (self.imfp if not imfp_is_callable else "callable")
        )
        mt_key = TarisCache.make_mt_key(cl, pot_params) if self.cache is not None else ""
        calc_params = {
            "spec": self.spectroscopy,
            "level": hole_label,
            "rel": self.relativity,
            "lmode": self.lmax_mode,
            "ilmax": self.imposed_lmax,
            "mtl": self.max_tl,
            "tlt": self.tl_threshold,
            "gamma": self.gamma_ev,
            "imfp": imfp_key,
            "imfp_p": self.imfp_params,
            "v0s": self.v0_shift_ev,
            "rpo": self.real_phases_only,
            "s02": self.s02,
            "lcut": self.l_promote_cutoff,
            "be": self.backend,
            "prec": self.precision,
            "poles_fp": self.poles.fingerprint() if self.poles is not None else None,
            "mpse_cfg": self.mpse_config.to_dict() if self.mpse_config is not None else None,
        }
        res_key = (
            TarisCache.make_result_key(mt_key, energies_ev, calc_params) if self.cache is not None else ""
        )

        if self.cache is not None and not imfp_is_callable:
            disk_arrs = self.cache.get_disk(res_key)
            if disk_arrs is not None:
                try:
                    return self._deserialize_from_npz(disk_arrs, cl, hole_label)
                except (KeyError, ValueError, TypeError, json.JSONDecodeError):
                    pass

        mt = self.cache.get_mt(mt_key) if self.cache is not None else None
        cache_hit = "l2_mt" if mt is not None else "none"
        if mt is None:
            mt = build_muffintin(
                cl,
                xc=self.xc,
                radius_overlapping=self.radius_overlapping,
                hydrogen_radius_bohr=self.hydrogen_radius_angstrom * ANGSTROM_TO_BOHR,
                alpha_xalpha=self.alpha_xalpha,
                backend=self.backend,
                precision=self.precision,
                mt_mode=self.mt_mode,
                use_prototypes=self.use_prototypes,
                proto_tol_bohr=self.proto_tol_bohr,
                element_overlaps=self.element_overlaps or None,
                r_mt_overrides=self.r_mt_overrides or None,
            )
            if self.cache is not None:
                self.cache.put_mt(mt_key, mt)

        imfp_override = resolve_imfp_angstrom(
            self.imfp, energies_ev, cl.symbols, imfp_params=self.imfp_params
        )
        tm = compute_tmatrix(
            mt,
            energies_ev=energies_ev,
            relativity=self.relativity,
            lmax_mode=self.lmax_mode,
            imposed_lmax=self.imposed_lmax,
            max_tl=self.max_tl,
            tl_threshold=self.tl_threshold,
            gamma_ev=self.gamma_ev,
            backend=self.backend,
            precision=self.precision,
            imfp_override_angstrom=imfp_override,
            v0_shift_ev=self.v0_shift_ev,
            real_phases_only=self.real_phases_only,
            l_promote_cutoff=self.l_promote_cutoff,
            poles=self.poles,
            mpse_config=self.mpse_config,
        )

        abs_proto = int(mt.atom_to_proto[cl.absorber_index])
        rad = None
        if spec_up != "LEED":
            rad = compute_radial_integrals(
                mt,
                tm,
                level=hole_label or "1s",
                spectroscopy=self.spectroscopy,
                absorber_proto_idx=abs_proto,
                s02=self.s02,
            )

        tel = {
            "mt_backend_used": mt.telemetry.get("backend_used", "cpu"),
            "cont_backend_used": tm.telemetry.get("backend_used", "cpu"),
            "precision_used": tm.telemetry.get("precision_used", self.precision),
            "promoted_l_count": tm.telemetry.get("promoted_l_count", 0),
            "mt_gpu_ms": mt.telemetry.get("mt_gpu_ms", 0.0),
            "cont_gpu_ms": tm.telemetry.get("cont_gpu_ms", 0.0),
            "peak_vram_mb": max(
                float(mt.telemetry.get("peak_vram_mb", 0.0)),
                float(tm.telemetry.get("peak_vram_mb", 0.0)),
            ),
            "max_unitarity_err": float(tm.telemetry.get("max_unitarity_err", 0.0)),
            "cache_hit": cache_hit,
        }

        res = TarisResult(
            cluster=cl,
            muffintin=mt,
            tmatrix=tm,
            radial=rad,
            relativity=self.relativity,
            spectroscopy=self.spectroscopy,
            xc=self.xc,
            level=hole_label,
            telemetry=tel,
            config=self.config,
            _poles=self.poles,
            _mpse_config=self.mpse_config,
        )
        if self.cache is not None and self.cache.config.disk_dir and not imfp_is_callable:
            self.cache.put_disk(res_key, self._serialize_to_npz(res))
        return res

    def calculate_batch(
        self,
        structures: Sequence[Any],
        kinetic_energy: float | Sequence[float],
        level: str | None = _UNSET,  # type: ignore[assignment]
        *,
        hdf5_dataset_path: str | pathlib.Path | None = None,
        core_hole_fraction: float | None = None,
    ) -> list[TarisResult]:
        """Run `calculate()` across many structures (optionally streaming into a compressed `DatasetWriter` HDF5)."""
        results: list[TarisResult] = []
        writer = io_hdf5.DatasetWriter(hdf5_dataset_path) if hdf5_dataset_path is not None else None
        try:
            for st in structures:
                r = self.calculate(
                    st,
                    kinetic_energy,
                    level=level,
                    core_hole_fraction=core_hole_fraction,
                )
                results.append(r)
                if writer is not None:
                    writer.append(r)
        finally:
            if writer is not None:
                writer.close()
        return results

    def calculate_trajectory(
        self,
        trajectory: Sequence[Any],
        kinetic_energy: float | Sequence[float],
        level: str | None = _UNSET,  # type: ignore[assignment]
        *,
        hdf5_dataset_path: str | pathlib.Path | None = None,
        core_hole_fraction: float | None = None,
    ) -> list[TarisResult]:
        """Evaluate an MD/relaxation trajectory of `ase.Atoms` or `Cluster` frames."""
        return self.calculate_batch(
            trajectory,
            kinetic_energy,
            level=level,
            hdf5_dataset_path=hdf5_dataset_path,
            core_hole_fraction=core_hole_fraction,
        )
