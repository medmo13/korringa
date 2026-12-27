"""Pure NumPy/C++ Monte Carlo Frozen-Phonon Vibrational Averaging for ``korringa``.

Generates ensembles of thermally displaced static crystal configurations R + du^{(c)}
and averages static multiple-scattering PED intensities:
    <I(E, k_hat)> = (1 / N_cfg) sum_{c=1}^{N_cfg} I_static(E, k_hat; R_0 + du^{(c)})

Supported vibrational covariance ensembles:
  - "isotropic_debye": independent per-atom 3D Gaussian displacements from the
    quantum + thermal 3D Debye MSD (including optional ZPM).
  - "surface_anisotropic": depth-softened surface Debye temperature Theta_D(z)
    with optional surface-normal vibrational anisotropy sigma_z^2 / sigma_xy^2.
  - "correlated_beni_platzman": full N-atom correlated acoustic-phonon covariance
    C_{ab} matching Beni & Platzman (1976) PRB 14, 1514 MSRD sigma^2_CDW(R_ab, T),
    preserving acoustic in-phase nearest-neighbor motion.

References:
  - C. Brouder, J. Phys. C: Solid State Phys. 21, 5075 (1988)
  - G. Beni and P. M. Platzman, Phys. Rev. B 14, 1514 (1976)
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import importlib
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .config import (
    FmmConfig,
    PostConfig,
    PotentialConfig,
    PropagatorConfig,
    SolverConfig,
)
from .crystal import Cluster, Emitter, element_info
from .dft_io import DftGrid
from .io_legacy import (
    is_taris_result,
    load_taris_scattering_inputs,
    normalize_external_phases,
)
from .orbitals import MolecularOrbital
from .slab import (
    apply_domain_average_python,
    domain_matrices,
    symmetry_rotations_from_rotations_mirrors,
)


def _require_c_ext() -> Any:
    pkg = __package__ or "korringa"
    try:
        return importlib.import_module("._korringa", package=pkg)
    except ImportError as exc:
        raise RuntimeError(
            f"korringa._korringa C++/CUDA extension is not built yet ({exc}). "
            "Run `make` inside korringa/ to compile it."
        ) from exc


# Physical constants consistent with include/korringa/types.hpp and potential.cpp
_KPREF_3D = 436.5758405
_KPREF_1D = _KPREF_3D / 3.0  # 145.525280167 A^2 * K * amu
_K_QD_CONST = 35.661689056  # 6 * pi^2 * N_A * 1e-24

_GL16_NODES = np.array(
    [
        -0.989400934991649932596,
        -0.944575023073232576078,
        -0.865631202387831743880,
        -0.755404408355003033895,
        -0.617876244402643748447,
        -0.458016777657227386342,
        -0.281603550779258913230,
        -0.095012509837637440185,
        0.095012509837637440185,
        0.281603550779258913230,
        0.458016777657227386342,
        0.617876244402643748447,
        0.755404408355003033895,
        0.865631202387831743880,
        0.944575023073232576078,
        0.989400934991649932596,
    ],
    dtype=np.float64,
)
_GL16_WEIGHTS = np.array(
    [
        0.027152459411754094852,
        0.062253523938647892863,
        0.095158511682492784810,
        0.124628971255533872052,
        0.149595988816576732081,
        0.169156519395002538189,
        0.182603415044923588867,
        0.189450610455068496285,
        0.189450610455068496285,
        0.182603415044923588867,
        0.169156519395002538189,
        0.149595988816576732081,
        0.124628971255533872052,
        0.095158511682492784810,
        0.062253523938647892863,
        0.027152459411754094852,
    ],
    dtype=np.float64,
)


@dataclass
class MonteCarloThermalConfig:
    """Configuration for Frozen-Phonon Monte Carlo vibrational averaging."""

    mode: str = "isotropic_debye"
    n_configs: int = 32
    seed: Optional[int] = 42
    temperature_K: Optional[float] = None
    include_zpm: bool = True
    surface_debye_ratio: float = 0.7071067811865475
    surface_decay_length_A: float = 2.5
    surface_normal_ratio: float = 1.4  # Out-of-plane / in-plane variance ratio at z = z_surf
    antithetic: bool = True  # Pair +du and -du to halve variance of symmetric observables


@dataclass
class MonteCarloThermalResult:
    """Ensemble-averaged Frozen-Phonon PED intensities and lattice displacement statistics."""

    mode: str
    temperature_K: float
    include_zpm: bool
    n_configs: int
    energies_eV: np.ndarray
    theta_deg: np.ndarray
    phi_deg: np.ndarray
    intensity: np.ndarray
    intensity_std: np.ndarray
    intensity_stderr: np.ndarray
    intensity_direct: np.ndarray
    chi: np.ndarray
    mean_u2_3d_A2: np.ndarray
    sample_u2_3d_A2: np.ndarray
    sample_nn_msrd_A2: float
    wall_time_s: float
    metadata: Dict[str, Any] = field(default_factory=dict)


def _resolve_atom_thermal_params(
    cluster: Cluster,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-atom (mass_amu, debye_temp_K, density_g_cm3) arrays."""
    n_at = cluster.n_atoms
    masses = np.empty(n_at, dtype=np.float64)
    thetas = np.empty(n_at, dtype=np.float64)
    densities = np.empty(n_at, dtype=np.float64)
    for a in range(n_at):
        sid = int(cluster.species_ids[a])
        sp = cluster.species[sid]
        _, _, el_mass, el_debye, el_dens, _ = element_info(int(sp.z_atomic))
        masses[a] = float(sp.mass_amu) if sp.mass_amu > 0.0 else float(el_mass)
        thetas[a] = float(sp.debye_temp_K) if sp.debye_temp_K > 0.0 else float(el_debye)
        densities[a] = float(sp.density_g_cm3) if sp.density_g_cm3 > 0.0 else float(el_dens)
    return masses, thetas, densities


def _debye_pair_correlation_matrix(
    positions_A: np.ndarray,
    masses_amu: np.ndarray,
    thetas_K: np.ndarray,
    densities_g_cm3: np.ndarray,
    temperature_K: float,
    include_zpm: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build (N, N) isotropic Beni-Platzman 1D displacement covariance matrix K_ab.

    Returns (K, target_u2_3d) where K_aa = <u_a,1D^2> = (1/3) target_u2_3d[a] and
    K_ab = <u_a,alpha * u_b,alpha> for each Cartesian component alpha in {x, y, z}.
    """
    _c = _require_c_ext()

    n_at = int(positions_A.shape[0])
    T = max(0.0, float(temperature_K))
    u2_3d = np.array(
        [
            float(_c.compute_debye_u2_3d(float(masses_amu[a]), float(thetas_K[a]), T, bool(include_zpm)))
            for a in range(n_at)
        ],
        dtype=np.float64,
    )
    diag_1d = u2_3d / 3.0
    if n_at <= 1:
        return np.diag(diag_1d), u2_3d

    diffs = positions_A[:, None, :] - positions_A[None, :, :]
    R = np.linalg.norm(diffs, axis=2)

    m_avg = 0.5 * (masses_amu[:, None] + masses_amu[None, :])
    m_geom = np.sqrt(masses_amu[:, None] * masses_amu[None, :])
    t_eff = 0.5 * (thetas_K[:, None] + thetas_K[None, :])
    rho_eff = 0.5 * (densities_g_cm3[:, None] + densities_g_cm3[None, :])
    qD = np.cbrt(_K_QD_CONST * np.maximum(rho_eff, 0.5) / np.maximum(m_avg, 1.0))
    qD_R = qD * R

    max_qR = float(np.max(qD_R))
    n_panels = min(32, max(4, int(math.ceil(max_qR / 4.0)))) if max_qR > 0.0 else 4
    h = 1.0 / float(n_panels)

    x_pts = []
    w_pts = []
    for p in range(n_panels):
        a = p * h
        half_h = 0.5 * h
        x_pts.append(a + half_h * (_GL16_NODES + 1.0))
        w_pts.append(half_h * _GL16_WEIGHTS)
    x_q = np.concatenate(x_pts)  # (Q,)
    w_q = np.concatenate(w_pts)  # (Q,)

    # Evaluate Bochner pair-correlation integral int_0^1 x * [0.5*zpm + n(x)] * j0(qD*R*x) dx
    u = qD_R[..., None] * x_q[None, None, :]
    sinc_u = np.where(u < 1e-4, 1.0 - (u * u) / 6.0 + (u**4) / 120.0, np.sin(u) / np.where(u >= 1e-4, u, 1.0))

    if T > 1e-8:
        arg = x_q[None, None, :] * t_eff[..., None] / T
        n_bose = np.zeros_like(arg)
        small = arg < 1e-5
        mid = (~small) & (arg < 60.0)
        arg_s = np.where(small, arg, 1.0)
        n_bose[small] = (1.0 / arg_s[small]) - 0.5 + arg_s[small] / 12.0
        arg_m = np.where(mid, arg, 1.0)
        n_bose[mid] = 1.0 / np.expm1(arg_m[mid])
    else:
        n_bose = np.zeros((1, 1, x_q.size), dtype=np.float64)

    occ = (0.5 if include_zpm else 0.0) + n_bose
    integrand = x_q[None, None, :] * occ * sinc_u
    c_int = np.sum(integrand * w_q[None, None, :], axis=2)

    K = (_KPREF_1D / (m_geom * np.maximum(t_eff, 1e-6))) * c_int
    np.fill_diagonal(K, diag_1d)
    K = 0.5 * (K + K.T)
    return K, u2_3d


def sample_atomic_displacements(
    cluster: Cluster,
    config: Optional[MonteCarloThermalConfig] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample Monte Carlo atomic displacement tensors ``du`` of shape ``(n_configs, n_atoms, 3)``.

    Returns ``(displacements_A, target_u2_3d_A2)``.
    """
    _c = _require_c_ext()

    cfg = MonteCarloThermalConfig() if config is None else config
    mode_tok = str(cfg.mode).strip().lower().replace("-", "_")
    n_cfg = int(cfg.n_configs)
    if n_cfg <= 0:
        raise ValueError(f"n_configs must be positive, got {n_cfg}")

    n_at = cluster.n_atoms
    T = float(cluster.temperature_K if cfg.temperature_K is None else cfg.temperature_K)
    rng = np.random.default_rng(cfg.seed)
    masses, thetas, densities = _resolve_atom_thermal_params(cluster)

    if mode_tok in ("isotropic_debye", "debye", "isotropic"):
        target_u2 = np.array(
            [
                float(_c.compute_debye_u2_3d(float(masses[a]), float(thetas[a]), T, bool(cfg.include_zpm)))
                for a in range(n_at)
            ],
            dtype=np.float64,
        )
        sig = np.sqrt(target_u2 / 3.0)[:, None]  # (n_at, 1)
        if cfg.antithetic and n_cfg >= 2:
            half = (n_cfg + 1) // 2
            z = rng.standard_normal((half, n_at, 3))
            du = np.concatenate([z, -z], axis=0)[:n_cfg] * sig[None, :, :]
        else:
            du = rng.standard_normal((n_cfg, n_at, 3)) * sig[None, :, :]
        return du, target_u2

    if mode_tok in ("surface_anisotropic", "surface", "anisotropic"):
        depth = np.maximum(float(cluster.z_surf) - cluster.positions[:, 2], 0.0)
        lam_s = max(float(cfg.surface_decay_length_A), 1e-6)
        r_s = min(max(float(cfg.surface_debye_ratio), 0.1), 2.0)
        theta_z = thetas * (1.0 - (1.0 - r_s) * np.exp(-depth / lam_s))
        u2_iso = np.array(
            [
                float(_c.compute_debye_u2_3d(float(masses[a]), float(theta_z[a]), T, bool(cfg.include_zpm)))
                for a in range(n_at)
            ],
            dtype=np.float64,
        )
        # Depth-decaying normal-to-in-plane anisotropy ratio
        norm_ratio = 1.0 + (max(float(cfg.surface_normal_ratio), 0.2) - 1.0) * np.exp(-depth / lam_s)
        u2_xy = u2_iso / (2.0 + norm_ratio)
        u2_z = norm_ratio * u2_xy
        sig_xyz = np.stack([np.sqrt(u2_xy), np.sqrt(u2_xy), np.sqrt(u2_z)], axis=1)
        target_u2 = 2.0 * u2_xy + u2_z

        if cfg.antithetic and n_cfg >= 2:
            half = (n_cfg + 1) // 2
            z = rng.standard_normal((half, n_at, 3))
            du = np.concatenate([z, -z], axis=0)[:n_cfg] * sig_xyz[None, :, :]
        else:
            du = rng.standard_normal((n_cfg, n_at, 3)) * sig_xyz[None, :, :]
        return du, target_u2

    if mode_tok in ("correlated_beni_platzman", "correlated", "cdw", "beni_platzman"):
        K, target_u2 = _debye_pair_correlation_matrix(
            cluster.positions, masses, thetas, densities, T, cfg.include_zpm
        )
        evals, evecs = np.linalg.eigh(K)
        evals_pos = np.maximum(evals, 0.0)
        factor = evecs * np.sqrt(evals_pos)[None, :]  # K ~ factor @ factor.T

        if cfg.antithetic and n_cfg >= 2:
            half = (n_cfg + 1) // 2
            z = rng.standard_normal((half, n_at, 3))
            z_all = np.concatenate([z, -z], axis=0)[:n_cfg]
        else:
            z_all = rng.standard_normal((n_cfg, n_at, 3))
        du = np.einsum("ik,ckd->cid", factor, z_all, optimize=True)
        return du, target_u2

    raise ValueError(
        f"Unknown MonteCarloThermalConfig.mode={cfg.mode!r}; expected "
        "'isotropic_debye', 'surface_anisotropic', or 'correlated_beni_platzman'"
    )


def _resolve_domain_matrices(
    domain_rotations: Optional[Any],
    rotations_deg: Sequence[float],
    mirrors_deg: Sequence[float],
) -> Optional[np.ndarray]:
    if domain_rotations is not None:
        if isinstance(domain_rotations, str):
            return domain_matrices(domain_rotations)
        mats = np.asarray(domain_rotations, dtype=np.float64).reshape(-1, 3, 3)
        for d in range(mats.shape[0]):
            if np.max(np.abs(mats[d].T @ mats[d] - np.eye(3))) > 1e-6:
                raise ValueError(f"domain_rotations[{d}] is not an orthogonal 3x3 matrix")
        return mats
    if (
        len(rotations_deg) > 1
        or len(mirrors_deg) > 0
        or (len(rotations_deg) == 1 and abs(rotations_deg[0]) > 1e-9)
    ):
        return symmetry_rotations_from_rotations_mirrors(rotations_deg, mirrors_deg)
    return None


def _can_post_interpolate_domains(th_flat: np.ndarray, ph_flat: np.ndarray) -> bool:
    ph_mod = ph_flat % 360.0
    for tk in np.unique(np.round(th_flat, 5)):
        if abs(float(tk)) <= 1e-4:
            continue
        ring_ph = np.sort(ph_mod[np.round(th_flat, 5) == tk])
        if ring_ph.size < 3:
            return False
        uniq = np.sum(np.diff(ring_ph) > 1e-6) + 1
        if uniq < 3:
            return False
    return True


def _expand_vectors_with_domains(
    th_flat: np.ndarray,
    ph_flat: np.ndarray,
    mats: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    st = np.sin(np.radians(th_flat))
    ct = np.cos(np.radians(th_flat))
    pr = np.radians(ph_flat)
    k_vec = np.column_stack([st * np.cos(pr), st * np.sin(pr), ct])
    th_list: List[np.ndarray] = []
    ph_list: List[np.ndarray] = []
    for d in range(mats.shape[0]):
        kr = k_vec @ mats[d].T
        th_d = np.degrees(np.arccos(np.clip(kr[:, 2], -1.0, 1.0)))
        ph_d = np.degrees(np.arctan2(kr[:, 1], kr[:, 0])) % 360.0
        th_list.append(th_d)
        ph_list.append(ph_d)
    return np.concatenate(th_list), np.concatenate(ph_list)


def _init_state_dict(
    cluster: Cluster,
    initial_state: Optional[Any],
    pot_screening: str,
) -> Dict[str, Any]:
    if isinstance(initial_state, MolecularOrbital):
        return initial_state.to_c_dict(screening=pot_screening)
    if isinstance(initial_state, Emitter):
        d = initial_state.to_c_dict()
        d.setdefault("screening", pot_screening)
        return d
    d = cluster.emitter.to_c_dict()
    d["screening"] = pot_screening if cluster.emitter.screening == "neutral" else cluster.emitter.screening
    return d


def run_mc_frozen_phonon(
    cluster: Cluster,
    energies_eV: Sequence[float],
    theta_deg: Sequence[float],
    phi_deg: Sequence[float],
    mc_config: Optional[MonteCarloThermalConfig] = None,
    initial_state: Optional[Any] = None,
    potential_config: Optional[PotentialConfig] = None,
    propagator_config: Optional[PropagatorConfig] = None,
    fmm_config: Optional[FmmConfig] = None,
    solver_config: Optional[SolverConfig] = None,
    post_config: Optional[PostConfig] = None,
    dft_grid: Optional[DftGrid] = None,
    external_phases: Optional[Dict[str, Any]] = None,
    reuse_equilibrium_phases: bool = True,
    domain_rotations: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    domain_weights: Optional[Sequence[float]] = None,
    rotations_deg: Optional[Sequence[float]] = None,
    mirrors_deg: Optional[Sequence[float]] = None,
) -> MonteCarloThermalResult:
    """Execute static multiple-scattering solves over thermally displaced realizations and average.

    By default computes (or accepts) the equilibrium muffin-tin phase shifts once and evaluates
    each displaced atomic geometry with ``thermal_model='static'`` and ``thermal_tmatrix=False``
    so there is zero double-counting of Debye-Waller attenuation.
    """
    _c = _require_c_ext()
    t_start = time.perf_counter()
    cfg = MonteCarloThermalConfig() if mc_config is None else mc_config
    e_arr = np.ascontiguousarray(energies_eV, dtype=np.float64).ravel()
    th_arr = np.asarray(theta_deg, dtype=np.float64)
    ph_arr = np.asarray(phi_deg, dtype=np.float64)
    th_flat = th_arr.ravel()
    ph_flat = ph_arr.ravel()
    if th_flat.shape != ph_flat.shape:
        raise ValueError(f"theta_deg and phi_deg must have equal size, got {th_flat.size} vs {ph_flat.size}")
    m_det = int(th_flat.size)
    n_e = int(e_arr.size)

    base_pot = PotentialConfig(l_max=cluster.l_max) if potential_config is None else potential_config
    static_pot = replace(base_pot, thermal_model="static", include_zpm=False)

    base_prop = PropagatorConfig() if propagator_config is None else propagator_config
    static_prop = replace(base_prop, enable_cdw_edges=False)

    base_fmm = FmmConfig() if fmm_config is None else fmm_config

    base_solv = SolverConfig() if solver_config is None else solver_config
    static_solv = replace(base_solv, thermal_tmatrix=False)

    base_post = PostConfig() if post_config is None else post_config
    static_post = replace(base_post, farfield_dw=False, farfield_dw_correlated=False)

    static_pot_dict = static_pot.to_c_dict()
    static_prop_dict = static_prop.to_c_dict()
    base_fmm_dict = base_fmm.to_c_dict()
    static_solv_dict = static_solv.to_c_dict()
    static_post_dict = static_post.to_c_dict()

    init_dict = _init_state_dict(cluster, initial_state, static_pot.emitter_screening)
    dft_dict = None if dft_grid is None else dft_grid.to_c_dict()

    eq_phases = normalize_external_phases(external_phases, cluster=cluster)
    if is_taris_result(external_phases):
        if (
            eq_phases is None
            or eq_phases["energies_ext_eV"].shape != e_arr.shape
            or not np.allclose(eq_phases["energies_ext_eV"], e_arr, rtol=0.0, atol=1e-8)
        ):
            eq_phases = load_taris_scattering_inputs(
                external_phases, cluster=cluster, target_energies_ext_eV=e_arr
            )

    if eq_phases is None and reuse_equilibrium_phases:
        cl_eq_dict = cluster.to_c_dict()
        pot_data = dict(_c.compute_potential(cl_eq_dict, init_dict, static_pot_dict, dft_dict))
        eq_phases = dict(_c.compute_phase_shifts(cl_eq_dict, pot_data, init_dict, e_arr, static_pot_dict))

    rots = (0.0,) if rotations_deg is None else tuple(float(x) for x in rotations_deg)
    mirs = () if mirrors_deg is None else tuple(float(x) for x in mirrors_deg)
    dom_w = None if domain_weights is None else list(domain_weights)
    dom_mats = _resolve_domain_matrices(domain_rotations, rots, mirs)

    can_post_interp = (
        dom_mats is not None and dom_w is None and _can_post_interpolate_domains(th_flat, ph_flat)
    )
    use_post_interp_cpp = can_post_interp and hasattr(_c, "apply_domain_average")
    use_post_interp_py = can_post_interp and not use_post_interp_cpp

    if dom_mats is not None and not can_post_interp:
        th_exec, ph_exec = _expand_vectors_with_domains(th_flat, ph_flat, dom_mats)
        n_dom = dom_mats.shape[0]
        w_arr = (
            np.full(n_dom, 1.0 / n_dom, dtype=np.float64)
            if dom_w is None
            else np.asarray(dom_w, dtype=np.float64)
        )
        w_arr = w_arr / np.sum(w_arr)
    else:
        th_exec, ph_exec = th_flat, ph_flat
        n_dom = 1
        w_arr = np.ones(1, dtype=np.float64)

    grid_dict = {
        "theta_ext_deg": np.ascontiguousarray(th_exec, dtype=np.float64),
        "phi_ext_deg": np.ascontiguousarray(ph_exec, dtype=np.float64),
    }

    if n_e == 1:
        out_shape: Tuple[int, ...] = th_arr.shape
    elif m_det == 1:
        out_shape = (n_e,)
    else:
        out_shape = (n_e,) + th_arr.shape

    du, target_u2 = sample_atomic_displacements(cluster, cfg)
    n_cfg = int(du.shape[0])
    T_eff = float(cluster.temperature_K if cfg.temperature_K is None else cfg.temperature_K)

    # Nearest-neighbor sample MSRD diagnostic
    pos0 = cluster.positions
    nn_j = -1
    if cluster.n_atoms >= 2:
        dists = np.linalg.norm(pos0 - pos0[int(cluster.emitter_index)], axis=1)
        dists[int(cluster.emitter_index)] = 1e30
        nn_j = int(np.argmin(dists))
        bond_dir = pos0[nn_j] - pos0[int(cluster.emitter_index)]
        bond_len = float(np.linalg.norm(bond_dir))
        if bond_len > 1e-12:
            bond_hat = bond_dir / bond_len
            rel = du[:, int(cluster.emitter_index), :] - du[:, nn_j, :]
            sample_nn_msrd = float(np.mean((rel @ bond_hat) ** 2))
        else:
            sample_nn_msrd = 0.0
    else:
        sample_nn_msrd = 0.0

    # Strip explicit static per-atom u2 overrides so displaced runs remain strictly static
    I_samples: List[np.ndarray] = []
    I0_samples: List[np.ndarray] = []
    th_out = th_arr
    ph_out = ph_arr

    for c in range(n_cfg):
        cl_c = cluster.copy()
        cl_c.positions = np.ascontiguousarray(pos0 + du[c], dtype=np.float64)
        cl_c.temperature_K = 0.0
        cl_c.atom_u2_3d_A2 = None

        raw = _c.run_ped_scan(
            cl_c.to_c_dict(),
            init_dict,
            static_pot_dict,
            static_prop_dict,
            base_fmm_dict,
            static_solv_dict,
            static_post_dict,
            grid_dict,
            e_arr,
            eq_phases,
            dft_dict,
        )
        inten_raw = np.asarray(raw["intensity"], dtype=np.float64).reshape(n_e, -1)
        i0_raw = np.asarray(raw["intensity_direct"], dtype=np.float64).reshape(n_e, -1)

        if dom_mats is not None and not can_post_interp:
            inten_e = np.tensordot(w_arr, inten_raw.reshape(n_e, n_dom, m_det), axes=([0], [1]))
            i0_e = np.tensordot(w_arr, i0_raw.reshape(n_e, n_dom, m_det), axes=([0], [1]))
        elif use_post_interp_cpp:
            assert dom_mats is not None
            base_grid = {
                "theta_ext_deg": np.ascontiguousarray(th_flat, dtype=np.float64),
                "phi_ext_deg": np.ascontiguousarray(ph_flat, dtype=np.float64),
            }
            inten_e = np.zeros((n_e, m_det), dtype=np.float64)
            i0_e = np.zeros((n_e, m_det), dtype=np.float64)
            for ie in range(n_e):
                single_payload = {
                    "intensity": np.ascontiguousarray(inten_raw[ie]),
                    "intensity_direct": np.ascontiguousarray(i0_raw[ie]),
                    "chi": np.zeros(m_det, dtype=np.float64),
                }
                avg_res = _c.apply_domain_average(base_grid, single_payload, dom_mats)
                inten_e[ie] = np.asarray(avg_res["intensity"], dtype=np.float64).ravel()
                i0_e[ie] = np.asarray(avg_res["intensity_direct"], dtype=np.float64).ravel()
        elif use_post_interp_py:
            assert dom_mats is not None
            inten_e = np.zeros((n_e, m_det), dtype=np.float64)
            i0_e = np.zeros((n_e, m_det), dtype=np.float64)
            for ie in range(n_e):
                inten_e[ie] = apply_domain_average_python(th_flat, ph_flat, inten_raw[ie], dom_mats)
                i0_e[ie] = apply_domain_average_python(th_flat, ph_flat, i0_raw[ie], dom_mats)
        else:
            inten_e, i0_e = inten_raw, i0_raw

        I_samples.append(inten_e.reshape(out_shape))
        I0_samples.append(i0_e.reshape(out_shape))

    I_stack = np.stack(I_samples, axis=0)
    I0_stack = np.stack(I0_samples, axis=0)
    mean_I = np.mean(I_stack, axis=0)
    std_I = np.std(I_stack, axis=0, ddof=1 if n_cfg > 1 else 0)
    stderr_I = std_I / math.sqrt(float(n_cfg))
    mean_I0 = np.mean(I0_stack, axis=0)
    denom = np.where(np.abs(mean_I0) > 1e-30, mean_I0, 1.0)
    chi = np.where(np.abs(mean_I0) > 1e-30, (mean_I - mean_I0) / denom, 0.0)
    sample_u2 = np.mean(np.sum(du * du, axis=2), axis=0)

    return MonteCarloThermalResult(
        mode=cfg.mode,
        temperature_K=T_eff,
        include_zpm=bool(cfg.include_zpm),
        n_configs=n_cfg,
        energies_eV=e_arr,
        theta_deg=th_out,
        phi_deg=ph_out,
        intensity=mean_I,
        intensity_std=std_I,
        intensity_stderr=stderr_I,
        intensity_direct=mean_I0,
        chi=chi,
        mean_u2_3d_A2=target_u2,
        sample_u2_3d_A2=sample_u2,
        sample_nn_msrd_A2=sample_nn_msrd,
        wall_time_s=time.perf_counter() - t_start,
        metadata={
            "reuse_equilibrium_phases": bool(reuse_equilibrium_phases or external_phases is not None),
            "antithetic": bool(cfg.antithetic),
            "nn_atom_index": nn_j,
        },
    )


__all__ = [
    "MonteCarloThermalConfig",
    "MonteCarloThermalResult",
    "sample_atomic_displacements",
    "run_mc_frozen_phonon",
]
