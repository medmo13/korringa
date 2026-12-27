"""Physics-guided and callback Bayesian Optimization of Voronoi empty spheres & muffin-tin overlaps."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import erf

from .atomic import solve_atom
from .cache import TarisCache
from .calculator import Calculator
from .constants import RY_TO_EV
from .muffintin import Cluster, MuffinTinResult, build_muffintin
from .surface import add_empty_spheres, find_void_candidates


@dataclass
class EmptySphereOptResult:
    """Result returned by `optimize_empty_spheres`."""

    best_cluster: Any
    best_params: dict[str, float]
    best_loss: float
    baseline_loss: float
    baseline_metrics: dict[str, Any]
    best_metrics: dict[str, Any]
    history: list[dict[str, Any]] = field(default_factory=list)

    def plot(self, **kwargs: Any):
        """Plot Bayesian Optimization convergence and best 3D cluster (`taris.viz.plot_bo_result`)."""
        from .viz import plot_bo_result

        return plot_bo_result(self, **kwargs)


def _halton_sequence(n: int, dim: int, seed_offset: int = 1) -> np.ndarray:
    """Deterministic low-discrepancy Halton points in [0, 1)^dim."""
    primes = [2, 3, 5, 7, 11, 13, 17][:dim]
    out = np.empty((n, dim), dtype=np.float64)
    for d, b in enumerate(primes):
        for i in range(n):
            f = 1.0
            r = 0.0
            idx = i + seed_offset
            while idx > 0:
                f /= b
                r += f * (idx % b)
                idx //= b
            out[i, d] = r
    return out


def evaluate_muffin_tin_loss(
    cluster: Cluster,
    mt: MuffinTinResult,
    *,
    n_samples: int = 1200,
    weights: tuple[float, float, float, float] = (1.0, 1.0, 0.35, 0.35),
    cache: TarisCache | None = None,
) -> dict[str, Any]:
    """Evaluate exact 3D L2 muffin-tin approximation error inside Taris (first-principles, no external code).

    Measures over deterministic 3D Halton samples inside core ``r <= 0.85 * R_cluster`` (excluding deep
    nuclear cusps ``d_j < 0.45 * r_MT,j`` where spherical approximation is exact):
      1. Full 3D RMS discrepancy ``E_MT = RMS(V_MT(x) - V_true(x))`` (eV), where ``V_MT(x)`` equals
         the spherically averaged prototype potential ``V_p(|x - R_j|)`` inside every atomic or
         empty sphere (Z=0) and ``V_cons`` in the remaining interstitial.
      2. Uncovered interstitial volume fraction ``interstitial_frac``.
      3. Excess overlap penalty and empty-sphere parsimony ``n_es / n_real``.
    """
    pos_b = np.asarray(cluster.positions_bohr, dtype=np.float64)
    z_arr = np.asarray(cluster.atomic_numbers, dtype=np.int32)
    n_atoms = cluster.n_atoms
    n_es = int(np.sum(z_arr == 0))
    n_real = max(1, int(np.sum(z_arr > 0)))

    r_mt_site = np.array(
        [mt.prototypes[int(mt.atom_to_proto[i])].r_mt_bohr for i in range(n_atoms)], dtype=np.float64
    )
    alpha = 2.0 / 3.0

    # Precompute static V_stat(r) = V_coul(r) + V_Xalpha(rho(r)) on each prototype radial grid
    proto_vstat: list[np.ndarray] = []
    jumps_ev: list[float] = []
    for p in mt.prototypes:
        r_g = np.maximum(p.r_bohr, 1e-12)
        rho_g = np.maximum(1e-30, p.rho_rad / (4.0 * np.pi * r_g * r_g))
        vx_g = -3.0 * alpha * np.cbrt(3.0 * rho_g / np.pi)
        vstat = p.v_coul_ry + vx_g
        proto_vstat.append(vstat)
        idx_mt = max(0, min(int(np.searchsorted(p.r_bohr, p.r_mt_bohr, side="right")) - 1, p.r_bohr.size - 1))
        jumps_ev.append(abs(float(vstat[idx_mt]) - mt.v_cons_ry) * RY_TO_EV)
    boundary_jump_ev = float(np.sqrt(np.mean(np.square(jumps_ev)))) if jumps_ev else 0.0

    # Deterministic 3D Halton sampling across the outer/valence + empty-sphere + interstitial volume
    real_pos_b = pos_b[z_arr > 0]
    centroid = np.mean(real_pos_b, axis=0)
    r_env = float(np.max(np.linalg.norm(real_pos_b - centroid[None, :], axis=1)))
    r_core = max(2.0, 0.85 * r_env)

    u = _halton_sequence(n_samples, 3, seed_offset=7)
    r_pts = r_core * (u[:, 0] ** (1.0 / 3.0))
    cos_th = 2.0 * u[:, 1] - 1.0
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
    phi = 2.0 * np.pi * u[:, 2]
    pts_b = centroid[None, :] + r_pts[:, None] * np.stack(
        [sin_th * np.cos(phi), sin_th * np.sin(phi), cos_th], axis=1
    )

    d_pts = np.linalg.norm(pts_b[:, None, :] - pos_b[None, :, :], axis=2)  # (S, N)
    outside_all = np.all(d_pts > r_mt_site[None, :], axis=1)
    interstitial_frac = float(np.sum(outside_all) / max(1, n_samples))

    # Include all interstitial points AND empty-sphere points AND outer atomic shells (d >= 0.45 r_MT)
    d_real = d_pts[:, z_arr > 0]
    rmt_real = r_mt_site[z_arr > 0]
    non_cusp = np.all(d_real >= 0.45 * rmt_real[None, :], axis=1)
    eval_pts = pts_b[non_cusp]
    d_eval = d_pts[non_cusp]
    n_eval = eval_pts.shape[0]

    if n_eval >= 8:
        # Nearest sphere covering each sample point (preferring atomic/empty site with smallest d / r_MT)
        norm_d = d_eval / np.maximum(1e-6, r_mt_site[None, :])
        nearest_site = np.argmin(norm_d, axis=1)
        min_norm = norm_d[np.arange(n_eval), nearest_site]

        v_mt_ry = np.full(n_eval, float(mt.v_cons_ry), dtype=np.float64)
        inside_any = min_norm <= 1.0
        for site_j in np.unique(nearest_site[inside_any]):
            sel = inside_any & (nearest_site == site_j)
            pid = int(mt.atom_to_proto[int(site_j)])
            p = mt.prototypes[pid]
            v_mt_ry[sel] = np.interp(d_eval[sel, int(site_j)], p.r_bohr, proto_vstat[pid])

        # Exact 3D Mattheiss superposition reference V_true(x)
        real_idx = np.where(z_arr > 0)[0]
        v_coul_sum = np.zeros(n_eval, dtype=np.float64)
        rho_sum = np.zeros(n_eval, dtype=np.float64)

        atom_cache: dict[tuple[Any, ...], Any] = {}
        holes = cluster.core_hole_labels
        crelax = cluster.charge_relaxation
        ion = cluster.ionicity
        chf = cluster.core_hole_fraction
        for i in real_idx:
            is_abs = i == cluster.absorber_index
            h_lbl = holes[i] if (is_abs and holes is not None) else None
            cr_val = bool(crelax[i]) if crelax is not None else True
            ion_val = float(ion[i]) if ion is not None else 0.0
            frac_val = float(chf[i]) if (is_abs and chf is not None) else 1.0
            key = (int(z_arr[i]), h_lbl, cr_val, round(ion_val, 6), round(frac_val, 6))
            at = atom_cache.get(key)
            if at is None:
                at = solve_atom(
                    int(z_arr[i]),
                    core_hole=h_lbl,
                    core_hole_fraction=frac_val,
                    charge_relaxation=cr_val,
                    ionicity=ion_val,
                    relativistic=True,
                    alpha_xalpha=alpha,
                    cache=cache,
                )
                atom_cache[key] = at

            dij = d_eval[:, i]
            dij_clamped = np.maximum(dij, float(at.r[0]))
            in_tail = dij <= float(at.r[-1])
            vc_i = np.zeros(n_eval, dtype=np.float64)
            rho_i = np.zeros(n_eval, dtype=np.float64)
            if np.any(in_tail):
                d_sub = dij_clamped[in_tail]
                vc_i[in_tail] = np.interp(d_sub, at.r, at.v_coul_ry)
                rrad = np.interp(d_sub, at.r, at.rho_rad)
                rho_i[in_tail] = rrad / (4.0 * np.pi * d_sub * d_sub)
            v_coul_sum += vc_i
            rho_sum += rho_i

        rho_safe = np.maximum(1e-30, rho_sum)
        v_true_ry = v_coul_sum - 3.0 * alpha * np.cbrt(3.0 * rho_safe / np.pi)
        diff_ev = (v_mt_ry - v_true_ry) * RY_TO_EV
        interstitial_std_ev = float(np.sqrt(np.mean(diff_ev * diff_ev)))
    else:
        interstitial_std_ev = 0.0

    ov_vals = cluster.overlap_override
    mean_ov = float(np.mean(np.maximum(0.0, ov_vals))) if ov_vals is not None else 0.0
    es_ratio = float(n_es / n_real)

    w_mt, w_frac, w_ov, w_pars = weights
    loss = (
        w_mt * (interstitial_std_ev / 3.0)
        + w_frac * interstitial_frac
        + w_ov * (mean_ov * 4.0) ** 2
        + w_pars * es_ratio
    )
    return {
        "loss": float(loss),
        "boundary_jump_ev": boundary_jump_ev,
        "interstitial_std_ev": interstitial_std_ev,
        "interstitial_frac": interstitial_frac,
        "n_es": n_es,
        "n_prototypes": int(mt.n_prototypes),
        "v_cons_ev": float(mt.v_cons_ry * RY_TO_EV),
    }


def _matern52(X1: np.ndarray, X2: np.ndarray, lengthscale: float, sigma_f: float) -> np.ndarray:
    d2 = np.sum((X1[:, None, :] - X2[None, :, :]) ** 2, axis=2) / max(1e-12, lengthscale**2)
    r = np.sqrt(np.maximum(0.0, d2))
    s5r = np.sqrt(5.0) * r
    return (sigma_f**2) * (1.0 + s5r + (5.0 / 3.0) * d2) * np.exp(-s5r)


class _GaussianProcessBO:
    """Compact Matérn-5/2 Gaussian-Process surrogate with Expected Improvement acquisition."""

    def __init__(self, bounds: np.ndarray, noise: float = 1e-4) -> None:
        self.bounds = np.asarray(bounds, dtype=np.float64)  # (D, 2)
        self.dim = self.bounds.shape[0]
        self.noise = float(noise)
        self.X_u: list[np.ndarray] = []
        self.y: list[float] = []
        self.ls = 0.35
        self.sigma_f = 1.0
        self.mu = 0.0
        self.sigma_y = 1.0
        self._L: Any = None
        self._alpha: np.ndarray | None = None

    def to_unit(self, x: np.ndarray) -> np.ndarray:
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        return (x - lo) / np.maximum(1e-12, hi - lo)

    def from_unit(self, u: np.ndarray) -> np.ndarray:
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        return lo + u * (hi - lo)

    def observe(self, x: np.ndarray, val: float) -> None:
        self.X_u.append(self.to_unit(np.asarray(x, dtype=np.float64)))
        self.y.append(float(val))

    def fit(self) -> None:
        X = np.asarray(self.X_u, dtype=np.float64)
        y = np.asarray(self.y, dtype=np.float64)
        self.mu = float(np.mean(y))
        self.sigma_y = max(1e-6, float(np.std(y)))
        yn = (y - self.mu) / self.sigma_y

        def _neg_lml(log_ls: np.ndarray) -> float:
            ls = float(np.exp(log_ls[0]))
            K = _matern52(X, X, ls, 1.0) + (self.noise + 1e-6) * np.eye(X.shape[0])
            try:
                c, low = cho_factor(K, lower=True)
            except np.linalg.LinAlgError:
                return 1e9
            alpha = cho_solve((c, low), yn)
            logdet = 2.0 * float(np.sum(np.log(np.diag(c))))
            return 0.5 * float(yn @ alpha) + 0.5 * logdet

        best_ls = 0.35
        best_nll = 1e12
        for init_ls in (0.15, 0.35, 0.8):
            res = minimize(_neg_lml, np.array([np.log(init_ls)]), bounds=[(-3.0, 1.5)], method="L-BFGS-B")
            if float(res.fun) < best_nll:
                best_nll = float(res.fun)
                best_ls = float(np.exp(res.x[0]))
        self.ls = best_ls
        K = _matern52(X, X, self.ls, 1.0) + (self.noise + 1e-6) * np.eye(X.shape[0])
        self._L = cho_factor(K, lower=True)
        self._alpha = cho_solve(self._L, yn)

    def expected_improvement(self, U: np.ndarray, xi: float = 0.01) -> np.ndarray:
        X = np.asarray(self.X_u, dtype=np.float64)
        y_best = (float(np.min(self.y)) - self.mu) / self.sigma_y
        Ks = _matern52(U, X, self.ls, 1.0)
        mean = Ks @ self._alpha
        v = cho_solve(self._L, Ks.T)
        var = np.maximum(1e-12, 1.0 - np.sum(Ks * v.T, axis=1))
        std = np.sqrt(var)
        imp = (y_best - mean) - xi
        z = imp / std
        pdf = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
        cdf = 0.5 * (1.0 + erf(z / np.sqrt(2.0)))
        ei = imp * cdf + std * pdf
        ei[std < 1e-9] = 0.0
        return ei

    def suggest(self, rng: np.random.Generator) -> np.ndarray:
        U_cand = rng.uniform(0.0, 1.0, size=(384, self.dim))
        ei = self.expected_improvement(U_cand)
        top_idx = np.argsort(-ei)[:4]
        best_u = U_cand[top_idx[0]]
        best_ei = float(ei[top_idx[0]])
        for idx in top_idx:
            res = minimize(
                lambda u: -float(self.expected_improvement(u[None, :])[0]),
                U_cand[idx],
                bounds=[(0.0, 1.0)] * self.dim,
                method="L-BFGS-B",
            )
            val = -float(res.fun)
            if val > best_ei:
                best_ei = val
                best_u = res.x
        return self.from_unit(np.clip(best_u, 0.0, 1.0))


def optimize_empty_spheres(
    structure: Any,
    *,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    n_init: int = 8,
    n_iter: int = 16,
    max_empty_spheres: int = 24,
    include_surface_vacuum: bool = False,
    xc: str = "hl",
    relativity: str = "sr",
    spectroscopy: str = "PED",
    level: str | None = "2p",
    energies_ev: Sequence[float] | None = None,
    callback: Callable[[Cluster, dict[str, float], Any], float] | None = None,
    loss_weights: tuple[float, float, float, float] = (1.0, 1.0, 0.35, 0.35),
    seed: int = 42,
    cache: TarisCache | None = None,
) -> EmptySphereOptResult:
    """Bayesian Optimization of Voronoi empty-sphere selection and MT overlaps.

    Mode A (``callback is None`` — Pure First-Principles Potential Fidelity):
        Optimizes ``(r_min, es_overlap, at_overlap)`` (plus ``z_vac_max`` when
        ``include_surface_vacuum=True``) to minimize Taris's 3D interstitial potential
        corrugation + sphere-boundary jump + parsimony loss ``evaluate_muffin_tin_loss``.
    Mode B (``callback is not None`` — Experimental / Full-Potential Callback Mode):
        Optimizes ``(r_min, es_overlap, at_overlap, v0_shift_ev)`` (plus ``z_vac_max``
        if requested) to minimize ``callback(augmented_cluster, params, taris_result)``.
    """
    is_ase_input = not isinstance(structure, Cluster)
    base_cl = Cluster.from_structure(structure)
    if level is not None and (
        base_cl.core_hole_labels is None or base_cl.core_hole_labels[base_cl.absorber_index] != level
    ):
        holes = [None] * base_cl.n_atoms
        holes[base_cl.absorber_index] = level if spectroscopy.strip().upper() != "LEED" else None
        base_cl = Cluster(
            symbols=base_cl.symbols,
            positions_angstrom=base_cl.positions_angstrom,
            absorber_index=base_cl.absorber_index,
            ionicity=base_cl.ionicity,
            charge_relaxation=base_cl.charge_relaxation,
            core_hole_labels=holes,
            r_mt_angstrom=base_cl.r_mt_angstrom,
            core_hole_fraction=base_cl.core_hole_fraction,
            overlap_override=base_cl.overlap_override,
        )

    work_cache = cache if cache is not None else TarisCache()
    cand_bulk = find_void_candidates(base_cl, at_overlap=0.0, include_surface_vacuum=False)
    r_max_cand = float(np.max(cand_bulk[1])) if cand_bulk[1].size else 0.8

    # Parameter vector schema
    default_bounds: dict[str, tuple[float, float]] = {
        "r_min": (0.45, max(1.30, r_max_cand + 0.15)),
        "es_overlap": (0.0, 0.22),
        "at_overlap": (0.0, 0.16),
    }
    if include_surface_vacuum:
        default_bounds["z_vac_max"] = (1.1, 2.6)
    if callback is not None:
        default_bounds["v0_shift_ev"] = (-6.0, 6.0)
    if bounds:
        for k, v in bounds.items():
            if k in default_bounds:
                default_bounds[k] = (float(v[0]), float(v[1]))

    param_names = list(default_bounds.keys())
    bound_arr = np.array([default_bounds[k] for k in param_names], dtype=np.float64)

    e_grid = list(energies_ev) if energies_ev is not None else [60.0, 150.0, 300.0]

    def _eval_point(vec: np.ndarray) -> tuple[float, dict[str, Any], Cluster]:
        params = {k: float(v) for k, v in zip(param_names, vec)}
        pre_cand = None if include_surface_vacuum else cand_bulk
        aug_cl = add_empty_spheres(
            base_cl,
            r_min=params["r_min"],
            es_overlap=params["es_overlap"],
            at_overlap=params["at_overlap"],
            max_empty_spheres=max_empty_spheres,
            include_surface_vacuum=include_surface_vacuum,
            z_vac_max=params.get("z_vac_max", 2.2),
            candidates=pre_cand,
        )
        if callback is None:
            mt = build_muffintin(aug_cl, xc=xc)
            metrics = evaluate_muffin_tin_loss(aug_cl, mt, weights=loss_weights, cache=work_cache)
            return float(metrics["loss"]), metrics, aug_cl
        calc = Calculator(
            spectroscopy=spectroscopy,
            xc=xc,
            relativity=relativity,
            v0_shift_ev=params.get("v0_shift_ev", 0.0),
            cache=work_cache,
        )
        res = calc.calculate(aug_cl, e_grid, level=level)
        loss_val = float(callback(aug_cl, params, res))
        if not np.isfinite(loss_val):
            raise ValueError(f"BO callback returned non-finite loss: {loss_val!r}")
        metrics = {
            "loss": loss_val,
            "n_es": int(np.sum(aug_cl.atomic_numbers == 0)),
            "n_prototypes": int(res.muffintin.n_prototypes),
            "v_cons_ev": float(res.muffintin.v_cons_ry * RY_TO_EV),
        }
        return loss_val, metrics, aug_cl

    # Baseline (no empty spheres, zero overlap)
    base_vec = np.array(
        [bound_arr[param_names.index("r_min"), 1] + 0.5 if k == "r_min" else 0.0 for k in param_names],
        dtype=np.float64,
    )
    baseline_loss, baseline_metrics, _ = _eval_point(base_vec)

    rng = np.random.default_rng(seed)
    bo = _GaussianProcessBO(bound_arr)
    history: list[dict[str, Any]] = []

    best_loss = baseline_loss
    best_params = {k: float(v) for k, v in zip(param_names, base_vec)}
    best_metrics = dict(baseline_metrics)
    best_cl = base_cl

    # Deterministic initial Latin-Hypercube + pure no-ES boundary seed
    u_init = _halton_sequence(max(2, int(n_init)), len(param_names), seed_offset=3)
    init_vecs = [bound_arr[:, 0] + u * (bound_arr[:, 1] - bound_arr[:, 0]) for u in u_init]
    # Also include conservative touching zero-ES baseline point inside BO training set
    no_es_vec = np.array(
        [
            bound_arr[i, 1]
            if k == "r_min"
            else (
                0.0
                if bound_arr[i, 0] <= 0.0 <= bound_arr[i, 1]
                else 0.5 * (bound_arr[i, 0] + bound_arr[i, 1])
            )
            for i, k in enumerate(param_names)
        ],
        dtype=np.float64,
    )
    init_vecs[0] = no_es_vec

    for step_idx, vec in enumerate(init_vecs):
        val, metrics, cl_cand = _eval_point(vec)
        bo.observe(vec, val)
        pdict = {k: float(v) for k, v in zip(param_names, vec)}
        history.append({"iter": step_idx, "phase": "init", "params": pdict, "loss": val, **metrics})
        if val < best_loss:
            best_loss, best_params, best_metrics, best_cl = val, pdict, dict(metrics), cl_cand

    for it in range(int(n_iter)):
        bo.fit()
        vec = bo.suggest(rng)
        val, metrics, cl_cand = _eval_point(vec)
        bo.observe(vec, val)
        pdict = {k: float(v) for k, v in zip(param_names, vec)}
        history.append({"iter": len(init_vecs) + it, "phase": "bo", "params": pdict, "loss": val, **metrics})
        if val < best_loss:
            best_loss, best_params, best_metrics, best_cl = val, pdict, dict(metrics), cl_cand

    out_best = best_cl
    if is_ase_input:
        from .surface import cluster_to_ase

        out_best = cluster_to_ase(best_cl)
        is_es = (best_cl.atomic_numbers == 0).astype(np.int32)
        out_best.arrays["taris_is_empty_sphere"] = is_es

    return EmptySphereOptResult(
        best_cluster=out_best,
        best_params=best_params,
        best_loss=float(best_loss),
        baseline_loss=float(baseline_loss),
        baseline_metrics=baseline_metrics,
        best_metrics=best_metrics,
        history=history,
    )
