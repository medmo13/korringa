"""On-the-fly SO(3)-invariant structural and scattering ML descriptors for Taris."""

from __future__ import annotations

from typing import Any

import numpy as np

from .constants import BOHR_TO_ANGSTROM


def _legendre_p(l: int, x: np.ndarray) -> np.ndarray:
    """Evaluate Legendre polynomial P_l(x) analytically for l = 4, 6 (SO(3)-invariant Steinhardt q_l)."""
    if l == 4:
        x2 = x * x
        return (35.0 * x2 * x2 - 30.0 * x2 + 3.0) / 8.0
    if l == 6:
        x2 = x * x
        return (231.0 * x2 * x2 * x2 - 315.0 * x2 * x2 + 105.0 * x2 - 5.0) / 16.0
    raise ValueError(f"Unsupported Legendre order l={l}")


def _steinhardt_ql(unit_vecs: np.ndarray, l: int) -> float:
    """Rotationally invariant Steinhardt bond-orientational order parameter q_l via addition theorem."""
    m = unit_vecs.shape[0]
    if m == 0:
        return 0.0
    cos_mat = np.clip(unit_vecs @ unit_vecs.T, -1.0, 1.0)
    val = float(np.mean(_legendre_p(l, cos_mat)))
    return float(np.sqrt(max(0.0, val)))


def extract_descriptors(
    obj: Any,
    *,
    r_cut_angstrom: float = 6.0,
    rdf_bins: int = 8,
    max_l_moments: int = 4,
) -> dict[str, Any]:
    """Compute a fixed-length structural + electronic + scattering feature vector on the fly.

    Accepts either a `TarisResult` (full structural + electronic + scattering descriptors)
    or a bare `Cluster` / `ase.Atoms` (structural descriptors only).
    """
    from .muffintin import Cluster

    if hasattr(obj, "cluster") and hasattr(obj, "tmatrix"):
        result = obj
        cluster = obj.cluster
    else:
        result = None
        cluster = Cluster.from_structure(obj)

    pos = np.asarray(cluster.positions_angstrom, dtype=np.float64)
    abs_idx = int(cluster.absorber_index)
    r_abs = pos[abs_idx]
    rel = pos - r_abs[None, :]
    dists = np.linalg.norm(rel, axis=1)
    z_nums = cluster.atomic_numbers
    mask_other = (np.arange(cluster.n_atoms) != abs_idx) & (z_nums > 0)
    n_empty_spheres = int(np.sum(z_nums == 0))
    d_nbr = dists[mask_other]
    rel_nbr = rel[mask_other]

    in_cut = d_nbr <= float(r_cut_angstrom)
    order = np.argsort(d_nbr[in_cut])
    d_cut = d_nbr[in_cut][order]
    rel_cut = rel_nbr[in_cut][order]

    d_nn1 = float(d_cut[0]) if d_cut.size >= 1 else 0.0
    if d_cut.size >= 1:
        shell1_vecs = rel_nbr[d_nbr <= (d_nn1 + 0.35)]
        shell1_norms = np.linalg.norm(shell1_vecs, axis=1, keepdims=True)
        u_vecs = shell1_vecs / np.maximum(shell1_norms, 1e-12)
        cn1 = float(shell1_vecs.shape[0])
        q4 = _steinhardt_ql(u_vecs, 4)
        q6 = _steinhardt_ql(u_vecs, 6)
        beyond = d_cut[d_cut > d_nn1 + 0.35]
        d_nn2 = float(beyond[0]) if beyond.size >= 1 else d_nn1
        d_mean = float(np.mean(d_cut))
        d_std = float(np.std(d_cut))
        # Upper-hemisphere exposure (1.0 = completely open surface, 0.5 = half-buried)
        n_above = float(np.sum(rel_cut[:, 2] > 0.25))
        z_exposure = float(1.0 / (1.0 + n_above / max(1.0, cn1)))
    else:
        cn1, q4, q6, d_nn2, d_mean, d_std, z_exposure = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0

    # Smooth Gaussian-broadened radial histogram centered at absorber
    centers = np.linspace(1.0, float(r_cut_angstrom), int(rdf_bins))
    sigma = 0.5 * (float(r_cut_angstrom) - 1.0) / max(1, int(rdf_bins) - 1)
    rdf_hist = np.zeros(int(rdf_bins), dtype=np.float64)
    if d_cut.size > 0:
        z_nbr = z_nums[mask_other][in_cut][order].astype(np.float64)
        for c_i, rc in enumerate(centers):
            w = np.exp(-0.5 * ((d_cut - rc) / max(0.15, sigma)) ** 2)
            rdf_hist[c_i] = float(np.sum(w * (z_nbr / 30.0)))

    feats: list[float] = [
        float(z_nums[abs_idx]),
        float(cluster.n_atoms),
        float(n_empty_spheres),
        cn1,
        float(d_cut.size),
        d_nn1,
        d_nn2,
        d_mean,
        d_std,
        q4,
        q6,
        z_exposure,
    ] + [float(x) for x in rdf_hist]

    names: list[str] = [
        "abs_z",
        "n_atoms",
        "n_empty_spheres",
        "cn_shell1",
        "cn_rcut",
        "d_nn1_angs",
        "d_nn2_angs",
        "d_rcut_mean_angs",
        "d_rcut_std_angs",
        "steinhardt_q4",
        "steinhardt_q6",
        "surface_exposure",
    ] + [f"z_rdf_bin_{i}" for i in range(int(rdf_bins))]

    if result is not None:
        mt = result.muffintin
        tm = result.tmatrix
        abs_p = int(mt.atom_to_proto[abs_idx])
        proto = mt.prototypes[abs_p]
        r_mt_angs = float(proto.r_mt_bohr * BOHR_TO_ANGSTROM)
        r_ws_angs = float(proto.r_ws_bohr * BOHR_TO_ANGSTROM)
        imfp_arr = tm.imfp_angstrom
        finite_imfp = imfp_arr[np.isfinite(imfp_arr)]
        mean_imfp = float(np.mean(finite_imfp)) if finite_imfp.size else 100.0
        mean_lmax = float(np.mean([tm.table[ie][abs_p].lmax_used for ie in range(tm.n_energies)]))

        feats.extend(
            [
                r_mt_angs,
                r_ws_angs,
                float(mt.v_cons_ry),
                float(mt.rho_int),
                float(mt.rs_int),
                float(mt.ef_tr_ry),
                float(mt.n_prototypes),
                mean_imfp,
                mean_lmax,
                r_mt_angs / max(0.5, mean_imfp),
            ]
        )
        names.extend(
            [
                "abs_r_mt_angs",
                "abs_r_ws_angs",
                "v_cons_ry",
                "rho_int",
                "rs_int",
                "ef_tr_ry",
                "n_prototypes",
                "imfp_mean_angs",
                "lmax_mean",
                "optical_depth_rmt_over_imfp",
            ]
        )

        for l in range(int(max_l_moments) + 1):
            mags = [
                float(np.abs(tm.table[ie][abs_p].t[l])) if l <= tm.table[ie][abs_p].lmax_used else 0.0
                for ie in range(tm.n_energies)
            ]
            dres = [
                float(np.real(tm.table[ie][abs_p].delta[l])) if l <= tm.table[ie][abs_p].lmax_used else 0.0
                for ie in range(tm.n_energies)
            ]
            so_diffs = [
                float(np.abs(tm.table[ie][abs_p].t[l] - tm.table[ie][abs_p].t_minus[l]))
                if l <= tm.table[ie][abs_p].lmax_used
                else 0.0
                for ie in range(tm.n_energies)
            ]
            feats.extend(
                [float(np.mean(mags)), float(np.max(mags)), float(np.mean(dres)), float(np.mean(so_diffs))]
            )
            names.extend([f"t_mag_mean_l{l}", f"t_mag_max_l{l}", f"delta_re_mean_l{l}", f"so_diff_mean_l{l}"])

        rad = getattr(result, "radial", None)
        if rad is not None:
            e1_mags = np.mean(np.abs(rad.e1), axis=0)
            e2_mags = np.mean(np.abs(rad.e2), axis=0)
            feats.extend(
                [
                    float(e1_mags[0]),
                    float(e1_mags[1]),
                    float(e2_mags[0]),
                    float(e2_mags[2]),
                    float(getattr(rad, "s02", 1.0)),
                ]
            )
            names.extend(["e1_minus_mean", "e1_plus_mean", "e2_minus_mean", "e2_plus_mean", "s02"])

    vec = np.array(feats, dtype=np.float64)
    return {
        "feature_names": names,
        "feature_vector": vec,
        "by_name": {k: float(v) for k, v in zip(names, vec)},
    }
