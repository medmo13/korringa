"""Pure-NumPy SO(3)-, translation-, and permutation-invariant ML descriptors for Korringa.

Provides lightweight, deterministic structural fingerprints for local atomic
environments, fixed-length diffraction-spectrum descriptors, and pickle-free
dataset export (``.npz`` and optional ``.h5``) for structure-spectrum learning.

Runtime dependencies: strictly Python stdlib + NumPy (``h5py`` is imported
lazily only when exporting HDF5 files).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


def _extract_cluster_arrays(cluster: Any) -> Tuple[np.ndarray, np.ndarray, int]:
    """Extract ``(positions_A, atomic_numbers, emitter_index)`` from a Cluster-like object."""
    if hasattr(cluster, "positions"):
        pos = np.asarray(cluster.positions, dtype=np.float64)
    elif hasattr(cluster, "positions_angstrom"):
        pos = np.asarray(cluster.positions_angstrom, dtype=np.float64)
    else:
        raise TypeError(
            "cluster must expose .positions (or .positions_angstrom) with shape (N, 3)"
        )

    if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] == 0:
        raise ValueError(f"positions must be non-empty with shape (N, 3), got {pos.shape}")

    if hasattr(cluster, "z_atomic"):
        z_arr = np.asarray(cluster.z_atomic, dtype=np.float64).ravel()
    elif hasattr(cluster, "atomic_numbers"):
        z_arr = np.asarray(cluster.atomic_numbers, dtype=np.float64).ravel()
    else:
        raise TypeError("cluster must expose .z_atomic (or .atomic_numbers)")

    if z_arr.shape[0] != pos.shape[0]:
        raise ValueError(
            f"atomic numbers length {z_arr.shape[0]} does not match N_atoms={pos.shape[0]}"
        )

    if hasattr(cluster, "emitter_index"):
        em_idx = int(cluster.emitter_index)
    elif hasattr(cluster, "absorber_index"):
        em_idx = int(cluster.absorber_index)
    else:
        em_idx = 0

    if not (0 <= em_idx < pos.shape[0]):
        raise IndexError(f"emitter_index={em_idx} out of range for N_atoms={pos.shape[0]}")

    return pos, z_arr, em_idx


def _smooth_cosine_cutoff(dists: np.ndarray, r_cut: float) -> np.ndarray:
    """Smooth C^1 Behler-Parrinello cosine cutoff envelope vanishing at ``r_cut``."""
    out = np.zeros_like(dists, dtype=np.float64)
    mask = dists < r_cut
    if np.any(mask):
        out[mask] = 0.5 * (np.cos(math.pi * dists[mask] / r_cut) + 1.0)
    return out


def _eval_spherical_harmonics_alm(
    unit_vecs: np.ndarray,
    l_max: int,
) -> List[List[np.ndarray]]:
    """Evaluate complex spherical harmonics Y_lm(x, y, z) for l=0..l_max, m=0..l.

    Uses the singularity-free polynomial form ``P_bar_l^m(z) * (x + i y)^m``
    with Condon-Shortley phase. Avoids trig calls and polar singularities at
    ``(0, 0, +-1)``, guaranteeing exact SO(3) invariance of power spectra.
    """
    n_pts = unit_vecs.shape[0]
    x = unit_vecs[:, 0]
    y = unit_vecs[:, 1]
    z = unit_vecs[:, 2]
    xy = x + 1j * y

    # p_bar[l][m] holds normalized P_bar_l^m(z) without the (1 - z^2)^{m/2} factor.
    p_bar: List[List[np.ndarray]] = [[np.empty(0)] * (l + 1) for l in range(l_max + 1)]
    p_bar[0][0] = np.full(n_pts, 1.0 / math.sqrt(4.0 * math.pi), dtype=np.float64)

    for m in range(1, l_max + 1):
        p_bar[m][m] = -math.sqrt((2.0 * m + 1.0) / (2.0 * m)) * p_bar[m - 1][m - 1]

    for m in range(0, l_max):
        p_bar[m + 1][m] = math.sqrt(2.0 * m + 3.0) * z * p_bar[m][m]

    for m in range(0, l_max - 1):
        for l in range(m + 2, l_max + 1):
            denom = float(l * l - m * m)
            a_lm = math.sqrt((4.0 * l * l - 1.0) / denom)
            b_lm = math.sqrt(((2.0 * l + 1.0) * ((l - 1) ** 2 - m * m)) / ((2.0 * l - 3.0) * denom))
            p_bar[l][m] = a_lm * z * p_bar[l - 1][m] - b_lm * p_bar[l - 2][m]

    y_lm: List[List[np.ndarray]] = [[np.empty(0)] * (l + 1) for l in range(l_max + 1)]
    xy_pow = np.ones(n_pts, dtype=np.complex128)
    for m in range(0, l_max + 1):
        for l in range(m, l_max + 1):
            y_lm[l][m] = p_bar[l][m] * xy_pow
        if m < l_max:
            xy_pow = xy_pow * xy

    return y_lm


def _single_center_descriptors(
    center_idx: int,
    pos: np.ndarray,
    z_arr: np.ndarray,
    *,
    r_cut_A: float,
    centers: np.ndarray,
    l_max: int,
    sigma_A: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute SO(3)-, translation-, and permutation-invariant descriptors at one site."""
    n_radial = centers.size
    n_atoms = pos.shape[0]
    mask_other = (np.arange(n_atoms) != center_idx) & (z_arr > 0.0)
    if not np.any(mask_other):
        return (
            np.zeros(n_radial, dtype=np.float64),
            np.zeros((l_max + 1, n_radial), dtype=np.float64),
            np.zeros(l_max + 1, dtype=np.float64),
            np.zeros(n_radial, dtype=np.float64),
            np.zeros(5, dtype=np.float64),
        )

    rel = pos[mask_other] - pos[center_idx][None, :]
    dists = np.linalg.norm(rel, axis=1)
    z_nbr = z_arr[mask_other]

    in_cut = (dists > 1e-12) & (dists < r_cut_A)
    if not np.any(in_cut):
        return (
            np.zeros(n_radial, dtype=np.float64),
            np.zeros((l_max + 1, n_radial), dtype=np.float64),
            np.zeros(l_max + 1, dtype=np.float64),
            np.zeros(n_radial, dtype=np.float64),
            np.zeros(5, dtype=np.float64),
        )

    d_cut = dists[in_cut]
    rel_cut = rel[in_cut]
    z_cut = z_nbr[in_cut]
    u_cut = rel_cut / d_cut[:, None]

    # Smooth radial Gaussian basis weighted by Behler-Parrinello cutoff taper.
    taper = _smooth_cosine_cutoff(d_cut, r_cut_A)  # (M,)
    inv_2s2 = 0.5 / (sigma_A * sigma_A)
    diff_r = d_cut[:, None] - centers[None, :]  # (M, n_radial)
    weights = np.exp(-(diff_r * diff_r) * inv_2s2) * taper[:, None]  # (M, n_radial)

    rdf = np.sum(weights, axis=0)  # (n_radial,)
    species_coord = np.sum(weights * (z_cut[:, None] / 30.0), axis=0)  # (n_radial,)

    # Exact SO(3)-invariant bond-orientational spherical-harmonic power spectrum:
    #   p_l(r_k) = sum_{m=-l}^{l} |c_{lm}(r_k)|^2 = |c_{l0}|^2 + 2 sum_{m=1}^{l} |c_{lm}|^2
    y_lm = _eval_spherical_harmonics_alm(u_cut, l_max)
    power = np.zeros((l_max + 1, n_radial), dtype=np.float64)
    for l in range(l_max + 1):
        c0 = y_lm[l][0] @ weights  # (n_radial,)
        pl = np.abs(c0) ** 2
        for m in range(1, l + 1):
            cm = y_lm[l][m] @ weights
            pl = pl + 2.0 * (np.abs(cm) ** 2)
        power[l, :] = pl

    # Steinhardt Q_l order parameters on first coordination shell (d <= d_nn1 + 0.35 A).
    d_nn1 = float(np.min(d_cut))
    shell1_mask = d_cut <= (d_nn1 + 0.35)
    n_s1 = float(np.sum(shell1_mask))
    steinhardt_q = np.zeros(l_max + 1, dtype=np.float64)
    if n_s1 > 0.0:
        inv_ns1 = 1.0 / n_s1
        for l in range(l_max + 1):
            q0 = np.sum(y_lm[l][0][shell1_mask]) * inv_ns1
            q_sq = float(np.abs(q0) ** 2)
            for m in range(1, l + 1):
                qm = np.sum(y_lm[l][m][shell1_mask]) * inv_ns1
                q_sq += 2.0 * float(np.abs(qm) ** 2)
            steinhardt_q[l] = math.sqrt(max(0.0, (4.0 * math.pi / (2.0 * l + 1.0)) * q_sq))

    beyond = d_cut[d_cut > d_nn1 + 0.35]
    d_nn2 = float(np.min(beyond)) if beyond.size > 0 else d_nn1
    d_mean = float(np.mean(d_cut))
    d_std = float(np.std(d_cut))
    geom_summary = np.array([d_nn1, d_nn2, n_s1, d_mean, d_std], dtype=np.float64)

    return rdf, power, steinhardt_q, species_coord, geom_summary


def compute_local_descriptors(
    cluster: Any,
    *,
    r_cut_A: float = 8.0,
    n_radial: int = 12,
    l_max: int = 4,
    sigma_A: float = 0.35,
    emitter_only: bool = False,
) -> Dict[str, np.ndarray]:
    """Compute SO(3)-, translation-, and permutation-invariant local descriptors.

    Parameters
    ----------
    cluster:
        A ``korringa.Cluster`` (or compatible object exposing ``positions``,
        ``z_atomic``, and ``emitter_index``).
    r_cut_A:
        Radial cutoff radius in Angstrom (smooth cosine taper to zero at ``r_cut_A``).
    n_radial:
        Number of Gaussian radial shell centers spanning ``[0.5, r_cut_A - 0.5]`` (clamped).
    l_max:
        Maximum angular momentum for spherical-harmonic power spectra and Steinhardt ``Q_l``.
    sigma_A:
        Gaussian radial smearing width in Angstrom.
    emitter_only:
        If ``True``, evaluate descriptors centered strictly on ``cluster.emitter_index``.
        If ``False``, symmetrically pool (mean) over all non-empty atoms so every
        returned array remains strictly invariant to atom permutations.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary of strictly ``np.ndarray`` float64 invariants:
        ``radial_distribution``, ``radial_centers_A``, ``power_spectrum``,
        ``steinhardt_q``, ``species_coordination``, ``summary``, and the flattened
        fixed-length ``feature_vector``.
    """
    r_cut = float(r_cut_A)
    n_rad = int(n_radial)
    lm = int(l_max)
    sig = float(sigma_A)
    if not math.isfinite(r_cut) or r_cut <= 0.0:
        raise ValueError(f"r_cut_A must be positive and finite, got {r_cut_A!r}")
    if n_rad < 1:
        raise ValueError(f"n_radial must be >= 1, got {n_radial!r}")
    if lm < 0:
        raise ValueError(f"l_max must be >= 0, got {l_max!r}")
    if not math.isfinite(sig) or sig <= 0.0:
        raise ValueError(f"sigma_A must be positive and finite, got {sigma_A!r}")

    pos, z_arr, em_idx = _extract_cluster_arrays(cluster)

    r_lo = min(0.5, 0.25 * r_cut)
    r_hi = max(r_lo, r_cut - min(0.5, 0.1 * r_cut))
    centers = np.linspace(r_lo, r_hi, n_rad, dtype=np.float64)

    if emitter_only:
        site_indices = [em_idx]
        z_ref = float(z_arr[em_idx])
    else:
        valid = np.flatnonzero(z_arr > 0.0)
        site_indices = valid.tolist() if valid.size > 0 else [em_idx]
        z_ref = float(np.mean(z_arr[site_indices]))

    rdf_acc = np.zeros(n_rad, dtype=np.float64)
    pow_acc = np.zeros((lm + 1, n_rad), dtype=np.float64)
    q_acc = np.zeros(lm + 1, dtype=np.float64)
    sp_acc = np.zeros(n_rad, dtype=np.float64)
    geom_acc = np.zeros(5, dtype=np.float64)

    for idx in site_indices:
        rdf_i, pow_i, q_i, sp_i, geom_i = _single_center_descriptors(
            idx,
            pos,
            z_arr,
            r_cut_A=r_cut,
            centers=centers,
            l_max=lm,
            sigma_A=sig,
        )
        rdf_acc += rdf_i
        pow_acc += pow_i
        q_acc += q_i
        sp_acc += sp_i
        geom_acc += geom_i

    inv_n = 1.0 / float(len(site_indices))
    rdf_out = rdf_acc * inv_n
    pow_out = pow_acc * inv_n
    q_out = q_acc * inv_n
    sp_out = sp_acc * inv_n
    geom_out = geom_acc * inv_n

    summary = np.array(
        [
            z_ref,
            float(pos.shape[0]),
            geom_out[0],  # d_nn1
            geom_out[1],  # d_nn2
            geom_out[2],  # cn_shell1
            geom_out[3],  # d_mean
            geom_out[4],  # d_std
            r_cut,
        ],
        dtype=np.float64,
    )

    feature_vector = np.concatenate(
        [summary, rdf_out, sp_out, q_out, pow_out.ravel()]
    ).astype(np.float64, copy=False)

    return {
        "radial_distribution": rdf_out,
        "radial_centers_A": centers,
        "power_spectrum": pow_out,
        "steinhardt_q": q_out,
        "species_coordination": sp_out,
        "summary": summary,
        "feature_vector": feature_vector,
    }


def _safe_moments(arr: np.ndarray) -> np.ndarray:
    """Return ``[mean, std, skew, excess_kurtosis, min, max]`` safely for any array."""
    flat = np.asarray(arr, dtype=np.float64).ravel()
    finite = flat[np.isfinite(flat)]
    if finite.size == 0:
        return np.zeros(6, dtype=np.float64)
    mean = float(np.mean(finite))
    centered = finite - mean
    var = float(np.mean(centered * centered))
    std = math.sqrt(var)
    if std > 1e-15:
        z = centered / std
        skew = float(np.mean(z * z * z))
        kurt = float(np.mean(z * z * z * z) - 3.0)
    else:
        skew = 0.0
        kurt = 0.0
    return np.array(
        [mean, std, skew, kurt, float(np.min(finite)), float(np.max(finite))],
        dtype=np.float64,
    )


def compute_diffraction_descriptors(
    intensity: np.ndarray,
    theta_deg: np.ndarray,
    phi_deg: Optional[np.ndarray] = None,
    *,
    chi: Optional[np.ndarray] = None,
    energies_eV: Optional[np.ndarray] = None,
    n_fourier: int = 12,
) -> Dict[str, np.ndarray]:
    """Compute fixed-length ML descriptors from a PED intensity or modulation scan.

    Returns a dictionary of strictly ``np.ndarray`` float64 values:
    ``moments``, ``chi_moments``, ``fourier_power``, ``contrast``,
    ``angular_moments``, ``energy_grad_norms``, and the concatenated fixed-length
    ``feature_vector`` of size ``25 + n_fourier``.
    """
    nf = int(n_fourier)
    if nf < 1:
        raise ValueError(f"n_fourier must be >= 1, got {n_fourier!r}")

    inten = np.asarray(intensity, dtype=np.float64)
    if inten.size == 0:
        raise ValueError("intensity must be non-empty")

    th = np.asarray(theta_deg, dtype=np.float64)
    moments = _safe_moments(inten)

    if chi is None:
        mean_i = float(np.mean(inten))
        chi_arr = (inten - mean_i) / mean_i if abs(mean_i) > 1e-30 else np.zeros_like(inten)
    else:
        chi_arr = np.asarray(chi, dtype=np.float64)
        if chi_arr.shape != inten.shape:
            raise ValueError(f"chi shape {chi_arr.shape} must match intensity shape {inten.shape}")

    c_m = _safe_moments(chi_arr)
    chi_rms = float(np.sqrt(np.mean(chi_arr * chi_arr)))
    chi_ptp = float(c_m[5] - c_m[4])
    chi_moments = np.array([c_m[0], c_m[1], chi_rms, c_m[2], chi_ptp], dtype=np.float64)

    # Normalized Fourier/angular modulation power spectrum resampled to fixed length n_fourier.
    chi_centered = chi_arr - float(np.mean(chi_arr))
    if chi_centered.ndim == 1:
        spec_1d = np.abs(np.fft.rfft(chi_centered)) ** 2
    else:
        fft_last = np.abs(np.fft.rfft(chi_centered, axis=-1)) ** 2
        spec_1d = np.mean(fft_last.reshape(-1, fft_last.shape[-1]), axis=0)
    # Drop DC component when AC bins exist.
    ac_spec = spec_1d[1:] if spec_1d.size > 1 else spec_1d
    ac_sum = float(np.sum(ac_spec))
    if ac_sum > 1e-30:
        ac_norm = ac_spec / ac_sum
    else:
        ac_norm = np.zeros_like(ac_spec)
    if ac_norm.size == nf:
        fourier_power = ac_norm.astype(np.float64, copy=False)
    elif ac_norm.size == 1:
        fourier_power = np.zeros(nf, dtype=np.float64)
        fourier_power[0] = float(ac_norm[0])
    else:
        src_x = np.linspace(0.0, 1.0, ac_norm.size, dtype=np.float64)
        dst_x = np.linspace(0.0, 1.0, nf, dtype=np.float64)
        fourier_power = np.interp(dst_x, src_x, ac_norm).astype(np.float64, copy=False)

    # Contrast / anisotropy / normalized entropy.
    i_min = float(moments[4])
    i_max = float(moments[5])
    michelson = (i_max - i_min) / (i_max + i_min) if (i_max + i_min) > 1e-30 else 0.0
    dynamic_range = (i_max - i_min) / abs(moments[0]) if abs(moments[0]) > 1e-30 else 0.0
    pos_i = np.maximum(inten.ravel(), 0.0)
    p_sum = float(np.sum(pos_i))
    if p_sum > 1e-30 and pos_i.size > 1:
        probs = pos_i / p_sum
        nz = probs > 1e-30
        entropy_norm = float(-np.sum(probs[nz] * np.log(probs[nz])) / math.log(float(pos_i.size)))
    else:
        entropy_norm = 0.0
    contrast = np.array([michelson, chi_rms, dynamic_range, entropy_norm], dtype=np.float64)

    # Intensity-weighted angular moments.
    w_flat = pos_i if p_sum > 1e-30 else np.ones(inten.size, dtype=np.float64)
    w_flat = w_flat / float(np.sum(w_flat))
    th_flat = np.broadcast_to(th, inten.shape).ravel() if th.shape != inten.shape and th.size in (1, inten.shape[-1]) else th.ravel()
    if th_flat.size == inten.size:
        th_rad = np.radians(th_flat)
        ct = np.cos(th_rad)
        st = np.sin(th_rad)
        mean_ct = float(np.sum(w_flat * ct))
        std_ct = math.sqrt(max(0.0, float(np.sum(w_flat * (ct - mean_ct) ** 2))))
        mean_st = float(np.sum(w_flat * st))
        std_st = math.sqrt(max(0.0, float(np.sum(w_flat * (st - mean_st) ** 2))))
    else:
        mean_ct = std_ct = mean_st = std_st = 0.0

    phi_c1 = 0.0
    phi_s1 = 0.0
    if phi_deg is not None:
        ph = np.asarray(phi_deg, dtype=np.float64)
        ph_flat = (
            np.broadcast_to(ph, inten.shape).ravel()
            if ph.shape != inten.shape and ph.size in (1, inten.shape[-1])
            else ph.ravel()
        )
        if ph_flat.size == inten.size:
            ph_rad = np.radians(ph_flat)
            phi_c1 = float(np.sum(w_flat * np.cos(ph_rad)))
            phi_s1 = float(np.sum(w_flat * np.sin(ph_rad)))

    angular_moments = np.array(
        [mean_ct, std_ct, mean_st, std_st, phi_c1, phi_s1],
        dtype=np.float64,
    )

    # Energy-gradient norms along axis 0 when energies_eV is supplied.
    energy_grad_norms = np.zeros(4, dtype=np.float64)
    if energies_eV is not None:
        e_arr = np.asarray(energies_eV, dtype=np.float64).ravel()
        if e_arr.size >= 2 and chi_arr.shape[0] == e_arr.size:
            d1 = np.gradient(chi_arr, e_arr, axis=0)
            d1_flat = d1.ravel()
            l1 = float(np.mean(np.abs(d1_flat)))
            l2 = float(np.sqrt(np.mean(d1_flat * d1_flat)))
            linf = float(np.max(np.abs(d1_flat)))
            if e_arr.size >= 3:
                d2 = np.gradient(d1, e_arr, axis=0)
                d2_mean = float(np.mean(np.abs(d2.ravel())))
            else:
                d2_mean = 0.0
            energy_grad_norms = np.array([l1, l2, linf, d2_mean], dtype=np.float64)

    feature_vector = np.concatenate(
        [moments, chi_moments, fourier_power, contrast, angular_moments, energy_grad_norms]
    ).astype(np.float64, copy=False)

    return {
        "moments": moments,
        "chi_moments": chi_moments,
        "fourier_power": fourier_power,
        "contrast": contrast,
        "angular_moments": angular_moments,
        "energy_grad_norms": energy_grad_norms,
        "feature_vector": feature_vector,
    }


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Metadata object of type {type(obj).__name__} is not JSON-serializable")


def export_ml_dataset(
    samples: Sequence[Mapping[str, Any]],
    path: Union[str, Path],
    *,
    format: str = "auto",
    compression: bool = True,
) -> Path:
    """Export paired ``(X_struct, y_spectrum, metadata)`` samples to ``.npz`` or ``.h5``.

    The ``.npz`` format is strictly pickle-free (compatible with
    ``np.load(path, allow_pickle=False)``): metadata is stored as a UTF-8 JSON
    string scalar array under key ``"metadata_json"``.
    HDF5 export imports ``h5py`` lazily.
    """
    if len(samples) == 0:
        raise ValueError("samples must contain at least one entry")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fmt = str(format).strip().lower()
    if fmt == "auto":
        suf = out_path.suffix.lower()
        if suf == ".npz":
            fmt = "npz"
        elif suf in (".h5", ".hdf5"):
            fmt = "h5"
        else:
            raise ValueError(f"Cannot infer export format from suffix {suf!r}; use .npz or .h5")
    elif fmt in ("hdf5", "h5"):
        fmt = "h5"
    elif fmt != "npz":
        raise ValueError(f"Unsupported format={format!r}; expected 'auto', 'npz', or 'h5'")

    x_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    meta_list: List[Any] = []
    for idx, sample in enumerate(samples):
        if "X_struct" in sample:
            x_val = sample["X_struct"]
        elif "X" in sample:
            x_val = sample["X"]
        elif "features" in sample:
            x_val = sample["features"]
        else:
            raise KeyError(f"Sample {idx} is missing 'X_struct' (or alias 'X'/'features')")

        if "y_spectrum" in sample:
            y_val = sample["y_spectrum"]
        elif "y" in sample:
            y_val = sample["y"]
        elif "intensity" in sample:
            y_val = sample["intensity"]
        else:
            raise KeyError(f"Sample {idx} is missing 'y_spectrum' (or alias 'y'/'intensity')")

        x_list.append(np.asarray(x_val, dtype=np.float64))
        y_list.append(np.asarray(y_val, dtype=np.float64))
        meta_list.append(dict(sample.get("metadata", {})))

    x_arr = np.stack(x_list, axis=0)
    y_arr = np.stack(y_list, axis=0)
    metadata_json = json.dumps(
        {"schema_version": "korringa.ml_dataset/v1", "n_samples": len(samples), "samples": meta_list},
        default=_json_default,
    )

    if fmt == "npz":
        payload = {
            "schema_version": np.array("korringa.ml_dataset/v1"),
            "X_struct": x_arr,
            "y_spectrum": y_arr,
            "metadata_json": np.array(metadata_json),
        }
        if compression:
            np.savez_compressed(out_path, **payload)  # type: ignore[arg-type]
        else:
            np.savez(out_path, **payload)  # type: ignore[arg-type]
        return out_path

    try:
        import h5py  # Lazy optional dependency
    except ImportError as exc:
        raise ImportError("Install h5py to export HDF5 ML datasets") from exc

    ds_kwargs: Dict[str, Any] = {"compression": "gzip"} if compression else {}
    with h5py.File(out_path, "w") as h5f:
        h5f.attrs["schema_version"] = "korringa.ml_dataset/v1"
        h5f.attrs["n_samples"] = len(samples)
        h5f.create_dataset("X_struct", data=x_arr, **ds_kwargs)
        h5f.create_dataset("y_spectrum", data=y_arr, **ds_kwargs)
        dt_str = h5py.string_dtype(encoding="utf-8")
        h5f.create_dataset("metadata_json", data=metadata_json, dtype=dt_str)

    return out_path


__all__ = [
    "compute_local_descriptors",
    "compute_diffraction_descriptors",
    "export_ml_dataset",
]
