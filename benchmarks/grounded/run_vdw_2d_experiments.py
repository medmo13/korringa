#!/usr/bin/env python3
"""Standalone cluster-geometry helpers for 2D van der Waals PED/XPD benchmarks.

Provides clean, zero-external-dependency cluster builders for:
  - Bilayer, trilayer, and twisted bilayer graphene (Tricot et al., 2025)
  - Corrugated 3.2 nm 13x13 h-BN / 12x12 Rh(111) nanomesh (de Lima et al., 2020)
"""

from __future__ import annotations

import numpy as np

# Graphene constants (Tricot et al. 2025: a = 2.46 A, d_inter = 3.46 A)
A_GR = 2.46
D_CC = A_GR / np.sqrt(3.0)
D_GR_Z = 3.46

# h-BN / Rh(111) nanomesh constants (de Lima et al. 2020: 13x13 h-BN on 12x12 Rh(111))
A_RH = 2.689
D_RH_Z = A_RH * np.sqrt(2.0 / 3.0)
A_HBN_MATCHED = 12.0 * A_RH / 13.0
L_MOIRE = 12.0 * A_RH

THETA_GRID_BLG = np.linspace(0.0, 75.0, 51)
THETA_GRID_HBN = np.linspace(0.0, 84.0, 57)
THETA_GRID = THETA_GRID_BLG
PHI_GRID = np.linspace(0.0, 360.0, 181)


def _graphene_sheet(
    r_max_xy: float,
    z_val: float,
    twist_deg: float = 0.0,
    shift_xy: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (sublattice_A_pts, sublattice_B_pts) of a graphene sheet at z=z_val."""
    a1 = np.array([A_GR, 0.0], dtype=np.float64)
    a2 = np.array([0.5 * A_GR, 0.5 * np.sqrt(3.0) * A_GR], dtype=np.float64)
    b_vec = np.array([0.5 * A_GR, 0.5 * D_CC], dtype=np.float64)

    nmax = int(np.ceil(r_max_xy / (A_GR * 0.5))) + 4
    ix = np.arange(-nmax, nmax + 1, dtype=np.float64)
    g1, g2 = np.meshgrid(ix, ix, indexing="ij")
    r0 = g1.ravel()[:, None] * a1 + g2.ravel()[:, None] * a2
    pa = r0.copy()
    pb = r0 + b_vec

    if abs(twist_deg) > 1e-9:
        ang = np.deg2rad(twist_deg)
        c, s = np.cos(ang), np.sin(ang)
        rot2 = np.array([[c, -s], [s, c]], dtype=np.float64)
        pa = pa @ rot2.T
        pb = pb @ rot2.T
    if shift_xy is not None:
        pa = pa + shift_xy
        pb = pb + shift_xy

    pa3 = np.column_stack([pa, np.full(len(pa), z_val, dtype=np.float64)])
    pb3 = np.column_stack([pb, np.full(len(pb), z_val, dtype=np.float64)])
    return pa3, pb3


def build_graphene_cluster(n_atoms: int, variant: str):
    """Build Bernal AB, AA, ABA trilayer, or twisted BLG graphene cluster."""
    from ase import Atoms

    r_est = np.sqrt(max(n_atoms, 100) / (2.0 * 0.3819)) + 15.0
    a_b = np.array([0.5 * A_GR, 0.5 * D_CC], dtype=np.float64)

    if variant.startswith("BLG_AB") or variant == "BLG_TOP":
        top_a, top_b = _graphene_sheet(r_est, 0.0, twist_deg=0.0)
        bot_a, bot_b = _graphene_sheet(r_est, -D_GR_Z, twist_deg=60.0)
        pts = np.vstack([top_a, top_b, bot_a, bot_b])
        if variant == "BLG_AB_A":
            em_pos = np.array([0.0, 0.0, -D_GR_Z])
        elif variant == "BLG_AB_B":
            em_pos = np.array([-a_b[0], -a_b[1], -D_GR_Z])
        elif variant == "BLG_TOP":
            em_pos = np.array([0.0, 0.0, 0.0])
        else:
            raise ValueError(f"Unknown BLG_AB variant={variant}")
    elif variant == "BLG_AA_BOT":
        top_a, top_b = _graphene_sheet(r_est, 0.0, twist_deg=0.0)
        bot_a, bot_b = _graphene_sheet(r_est, -D_GR_Z, twist_deg=0.0)
        pts = np.vstack([top_a, top_b, bot_a, bot_b])
        em_pos = np.array([0.0, 0.0, -D_GR_Z])
    elif variant in ("TLG_ABA_MID_A", "TLG_ABA_BUF_A"):
        l1_a, l1_b = _graphene_sheet(r_est, 0.0, twist_deg=0.0)
        l2_a, l2_b = _graphene_sheet(r_est, -D_GR_Z, twist_deg=60.0)
        l3_a, l3_b = _graphene_sheet(r_est, -2.0 * D_GR_Z, twist_deg=0.0)
        pts = np.vstack([l1_a, l1_b, l2_a, l2_b, l3_a, l3_b])
        em_pos = np.array([0.0, 0.0, -D_GR_Z if variant == "TLG_ABA_MID_A" else -2.0 * D_GR_Z])
    elif variant == "TBLG_100_SP":
        top_a, top_b = _graphene_sheet(r_est, 0.0, twist_deg=0.0)
        bot_a, bot_b = _graphene_sheet(r_est, -D_GR_Z, twist_deg=0.0, shift_xy=np.array([0.5 * A_GR, 0.0]))
        pts = np.vstack([top_a, top_b, bot_a, bot_b])
        em_pos = np.array([0.5 * A_GR, 0.0, -D_GR_Z])
    elif variant in ("TBLG_21p8_A", "TBLG_21p8_B"):
        theta_t = float(np.degrees(np.arccos(13.0 / 14.0)))
        top_a, top_b = _graphene_sheet(r_est, 0.0, twist_deg=0.0)
        bot_a, bot_b = _graphene_sheet(r_est, -D_GR_Z, twist_deg=theta_t)
        pts = np.vstack([top_a, top_b, bot_a, bot_b])
        if variant == "TBLG_21p8_A":
            em_pos = np.array([0.0, 0.0, -D_GR_Z])
        else:
            ang = np.deg2rad(theta_t)
            rot2 = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
            b_rot = rot2 @ a_b
            em_pos = np.array([b_rot[0], b_rot[1], -D_GR_Z])
    elif variant == "TBLG_30p0":
        top_a, top_b = _graphene_sheet(r_est, 0.0, twist_deg=0.0)
        bot_a, bot_b = _graphene_sheet(r_est, -D_GR_Z, twist_deg=30.0)
        pts = np.vstack([top_a, top_b, bot_a, bot_b])
        em_pos = np.array([0.0, 0.0, -D_GR_Z])
    else:
        raise ValueError(f"Unknown graphene variant={variant!r}")

    dists_em = np.linalg.norm(pts - em_pos, axis=1)
    idx_em = np.where(dists_em < 0.05)[0]
    if len(idx_em) != 1:
        raise RuntimeError(f"Expected 1 emitter match for {variant}, got {len(idx_em)}")

    keep = np.ones(len(pts), dtype=bool)
    keep[idx_em[0]] = False
    pts_host = pts[keep]

    dxy = np.hypot(pts_host[:, 0] - em_pos[0], pts_host[:, 1] - em_pos[1])
    ang = (np.arctan2(pts_host[:, 1] - em_pos[1], pts_host[:, 0] - em_pos[0]) + 2.0 * np.pi) % (2.0 * np.pi)
    sort_key = dxy + 1e-11 * np.abs(pts_host[:, 2] - em_pos[2]) + 1e-13 * ang
    sel = np.argsort(sort_key)[: (n_atoms - 1)]
    pos_all = np.vstack([em_pos.reshape(1, 3), pts_host[sel]])

    nn_dist = float(np.min(np.linalg.norm(pos_all[1:] - pos_all[0], axis=1)))
    assert abs(nn_dist - D_CC) < 0.02, f"{variant} NN C-C dist={nn_dist:.4f}"

    cl = Atoms(["C"] * len(pos_all), positions=pos_all)
    cl.absorber = 0
    return cl


def _hbn_nanomesh_z(
    x: np.ndarray,
    y: np.ndarray,
    pore_center_xy: np.ndarray,
    z_pore: float,
    z_wire: float,
    c_cut: float = 1.25,
    a2_harm: float = 0.0,
) -> np.ndarray:
    """Smooth 3.2 nm C3v/C6v nanomesh corrugation profile (2.20 A in pores -> 2.98 A on wires)."""
    dx = x - pore_center_xy[0]
    dy = y - pore_center_xy[1]
    g_len = 4.0 * np.pi / (np.sqrt(3.0) * L_MOIRE)
    dirs = [
        (0.0, 1.0),
        (0.5 * np.sqrt(3.0), -0.5),
        (-0.5 * np.sqrt(3.0), -0.5),
    ]
    scos = np.zeros_like(dx, dtype=np.float64)
    for ux, uy in dirs:
        scos += np.cos(g_len * (ux * dx + uy * dy))
    t = np.clip((float(c_cut) - scos) / max(float(c_cut) + 0.70, 1e-6), 0.0, 1.0)
    s1 = t * t * (3.0 - 2.0 * t)
    if abs(float(a2_harm)) > 1e-12:
        s = np.clip(s1 + float(a2_harm) * 4.0 * s1 * (1.0 - s1), 0.0, 1.0)
    else:
        s = s1
    return z_pore + (z_wire - z_pore) * s


def hbn_bond_length_stats(cl) -> dict[str, float]:
    """Compute all-3-bond covalent B-N length, strain, tilt, and sp2 elastic energy stats."""
    pos = cl.get_positions()
    syms = np.array(cl.get_chemical_symbols())
    pn = pos[syms == "N"]
    pb = pos[syms == "B"]
    if len(pn) == 0 or len(pb) == 0:
        return {
            "d_bn_min": 0.0,
            "d_bn_max": 0.0,
            "d_bn_mean": 0.0,
            "d_bn_p99": 0.0,
            "max_strain_pct": 0.0,
            "max_tilt_deg": 0.0,
            "n_bonds_checked": 0,
            "sp2_elastic_energy_ev_per_atom": 0.0,
        }
    diff = pn[:, None, :] - pb[None, :, :]
    dmat = np.linalg.norm(diff, axis=2)
    bond_mask = dmat < 2.15
    deg_n = bond_mask.sum(axis=1)
    deg_b = bond_mask.sum(axis=0)
    int_mask = bond_mask & (deg_n[:, None] >= 3) & (deg_b[None, :] >= 3)
    use_mask = int_mask if int_mask.any() else bond_mask
    ii, jj = np.where(use_mask)
    if len(ii) == 0:
        d_all = np.concatenate([np.min(dmat, axis=1), np.min(dmat, axis=0)])
        return {
            "d_bn_min": float(np.min(d_all)),
            "d_bn_max": float(np.max(d_all)),
            "d_bn_mean": float(np.mean(d_all)),
            "d_bn_p99": float(np.percentile(d_all, 99.0)),
            "max_strain_pct": 0.0,
            "max_tilt_deg": 0.0,
            "n_bonds_checked": int(len(d_all)),
            "sp2_elastic_energy_ev_per_atom": 0.0,
        }

    d_bonds = dmat[ii, jj]
    dz_bonds = np.abs(diff[ii, jj, 2])
    d0 = 2.504 / np.sqrt(3.0)
    tilts = np.degrees(np.arcsin(np.clip(dz_bonds / np.maximum(d_bonds, 1e-12), 0.0, 1.0)))

    k_s = 25.0
    kappa_b = 1.4
    e_stretch = 0.5 * k_s * float(np.sum((d_bonds - d0) ** 2))

    normals_n = np.zeros((len(pn), 3), dtype=np.float64)
    normals_n[:, 2] = 1.0
    valid_n = np.zeros(len(pn), dtype=bool)
    for ni in np.where(deg_n >= 3)[0]:
        nbrs = np.where(bond_mask[ni])[0]
        if len(nbrs) >= 3:
            v1 = pb[nbrs[0]] - pb[nbrs[2]]
            v2 = pb[nbrs[1]] - pb[nbrs[2]]
            cr = np.cross(v1, v2)
            nm = float(np.linalg.norm(cr))
            if nm > 1e-8:
                if cr[2] < 0.0:
                    cr = -cr
                normals_n[ni] = cr / nm
                valid_n[ni] = True

    normals_b = np.zeros((len(pb), 3), dtype=np.float64)
    normals_b[:, 2] = 1.0
    valid_b = np.zeros(len(pb), dtype=bool)
    for bi in np.where(deg_b >= 3)[0]:
        nbrs = np.where(bond_mask[:, bi])[0]
        if len(nbrs) >= 3:
            v1 = pn[nbrs[0]] - pn[nbrs[2]]
            v2 = pn[nbrs[1]] - pn[nbrs[2]]
            cr = np.cross(v1, v2)
            nm = float(np.linalg.norm(cr))
            if nm > 1e-8:
                if cr[2] < 0.0:
                    cr = -cr
                normals_b[bi] = cr / nm
                valid_b[bi] = True

    both_v = valid_n[ii] & valid_b[jj]
    if both_v.any():
        dots = np.sum(normals_n[ii[both_v]] * normals_b[jj[both_v]], axis=1)
        e_bend = kappa_b * float(np.sum(np.maximum(0.0, 1.0 - np.clip(dots, -1.0, 1.0))))
    else:
        e_bend = 0.0

    n_int_atoms = max(int(np.sum(deg_n >= 3) + np.sum(deg_b >= 3)), 1)
    e_per_atom = (e_stretch + e_bend) / float(n_int_atoms)

    return {
        "d_bn_min": float(np.min(d_bonds)),
        "d_bn_max": float(np.max(d_bonds)),
        "d_bn_mean": float(np.mean(d_bonds)),
        "d_bn_p99": float(np.percentile(d_bonds, 99.0)),
        "max_strain_pct": float(100.0 * (np.max(d_bonds) - d0) / d0),
        "max_tilt_deg": float(np.max(tilts)),
        "n_bonds_checked": int(len(d_bonds)),
        "sp2_elastic_energy_ev_per_atom": float(e_per_atom),
    }


def build_hbn_rh111_cluster(
    n_atoms: int,
    site: str,
    d_n_rh: float | None = None,
    corrugated: bool | None = None,
    d_nb_override: float | None = None,
    pore_c_cut: float = 1.25,
    z_wire_override: float | None = None,
    z_pore_override: float | None = None,
    matched_abn: bool | None = None,
    a2_harm: float = 0.0,
    rh_rumple: float = 0.0,
    d_nb_pore_override: float | None = None,
    d_nb_wire_override: float | None = None,
    emitter_xy_offset: tuple[float, float] | None = None,
    relax_xy: bool = True,
):
    """Build h-BN/Rh(111) cluster (from 160-at. local patch up to 3,000-at. 3.2 nm nanomesh)."""
    from ase import Atoms

    use_corr = (n_atoms >= 500) if corrugated is None else bool(corrugated)
    use_matched = use_corr if matched_abn is None else bool(matched_abn)
    a_bn = A_HBN_MATCHED if use_matched else 2.504
    d_bn_inplane = a_bn / np.sqrt(3.0)

    r_est = np.sqrt(max(n_atoms, 160) / (3.0 * 0.160 + 0.373)) + 16.0

    a1_rh = np.array([A_RH, 0.0])
    a2_rh = np.array([0.5 * A_RH, 0.5 * np.sqrt(3.0) * A_RH])
    s_hcp = (a1_rh + a2_rh) / 3.0
    s_fcc = -s_hcp

    n_rh = int(np.ceil(r_est / (A_RH * 0.5))) + 4
    ix_r = np.arange(-n_rh, n_rh + 1, dtype=np.float64)
    g1r, g2r = np.meshgrid(ix_r, ix_r, indexing="ij")
    xy_rh_base = g1r.ravel()[:, None] * a1_rh + g2r.ravel()[:, None] * a2_rh
    rh1 = np.column_stack([xy_rh_base, np.zeros(len(xy_rh_base))])
    rh2 = np.column_stack([xy_rh_base + s_hcp, np.full(len(xy_rh_base), -D_RH_Z)])
    rh3 = np.column_stack([xy_rh_base + s_fcc, np.full(len(xy_rh_base), -2.0 * D_RH_Z)])
    pts_rh = np.vstack([rh1, rh2, rh3])

    a1_bn = np.array([a_bn, 0.0])
    a2_bn = np.array([0.5 * a_bn, 0.5 * np.sqrt(3.0) * a_bn])
    v_step_bn = -(a1_bn + a2_bn) / 3.0

    n_bn = int(np.ceil(r_est / (a_bn * 0.5))) + 4
    ix_b = np.arange(-n_bn, n_bn + 1, dtype=np.float64)
    g1b, g2b = np.meshgrid(ix_b, ix_b, indexing="ij")
    xy_bn_base = g1b.ravel()[:, None] * a1_bn + g2b.ravel()[:, None] * a2_bn

    if site == "pore":
        n_shift = np.array([0.0, 0.0])
        z_local = 2.20 if d_n_rh is None else float(d_n_rh)
        d_nb = 0.07 if d_nb_override is None else float(d_nb_override)
    elif site == "wire_hcp":
        n_shift = s_hcp.copy()
        z_local = 2.98 if d_n_rh is None else float(d_n_rh)
        d_nb = 0.01 if d_nb_override is None else float(d_nb_override)
    elif site == "wire_fcc":
        n_shift = s_fcc.copy()
        z_local = 2.98 if d_n_rh is None else float(d_n_rh)
        d_nb = 0.01 if d_nb_override is None else float(d_nb_override)
    else:
        raise ValueError(f"Unknown h-BN site={site!r}")

    xy_n = xy_bn_base + n_shift
    xy_b = xy_n + v_step_bn

    if use_corr:
        if site == "pore":
            pc_rh = n_shift.copy()
            z_p = z_local
            z_w = (z_local + 0.78) if z_wire_override is None else float(z_wire_override)
            d_nb_pore = d_nb if d_nb_pore_override is None else float(d_nb_pore_override)
            d_nb_wire = 0.01 if d_nb_wire_override is None else float(d_nb_wire_override)
        elif site == "wire_hcp":
            pc_rh = n_shift + np.array([0.5 * L_MOIRE, 0.5 * L_MOIRE / np.sqrt(3.0)])
            z_w = z_local if z_wire_override is None else float(z_wire_override)
            z_p = (z_local - 0.78) if z_pore_override is None else float(z_pore_override)
            d_nb_pore = 0.07 if d_nb_pore_override is None else float(d_nb_pore_override)
            d_nb_wire = d_nb if d_nb_wire_override is None else float(d_nb_wire_override)
        else:
            pc_rh = n_shift - np.array([0.5 * L_MOIRE, 0.5 * L_MOIRE / np.sqrt(3.0)])
            z_w = z_local if z_wire_override is None else float(z_wire_override)
            z_p = (z_local - 0.78) if z_pore_override is None else float(z_pore_override)
            d_nb_pore = 0.07 if d_nb_pore_override is None else float(d_nb_pore_override)
            d_nb_wire = d_nb if d_nb_wire_override is None else float(d_nb_wire_override)

        if abs(float(rh_rumple)) > 1e-12:
            s_rh = _hbn_nanomesh_z(
                xy_rh_base[:, 0], xy_rh_base[:, 1], pc_rh, 0.0, 1.0,
                c_cut=pore_c_cut, a2_harm=a2_harm,
            )
            rh1[:, 2] = float(rh_rumple) * (1.0 - s_rh)
            pts_rh = np.vstack([rh1, rh2, rh3])
        z_p_eff = z_p + float(rh_rumple)

        z_n_raw = _hbn_nanomesh_z(xy_n[:, 0], xy_n[:, 1], pc_rh, z_p_eff, z_w, c_cut=pore_c_cut, a2_harm=a2_harm)
        z_n = (
            np.round(z_n_raw * 20.0) / 20.0
            if (abs(float(a2_harm)) < 1e-12 and abs(float(rh_rumple)) < 1e-12 and emitter_xy_offset is None)
            else z_n_raw
        )
        frac_w = np.clip((z_n - z_p_eff) / max(z_w - z_p_eff, 1e-6), 0.0, 1.0)
        if (
            d_nb_override is None
            and z_wire_override is None
            and z_pore_override is None
            and d_nb_pore_override is None
            and d_nb_wire_override is None
            and abs(pore_c_cut - 1.25) < 1e-12
            and abs(float(a2_harm)) < 1e-12
            and abs(float(rh_rumple)) < 1e-12
        ):
            d_nb_xy = np.round((0.07 * (1.0 - frac_w) + 0.01 * frac_w) * 100.0) / 100.0
        else:
            d_nb_xy = np.round((d_nb_pore * (1.0 - frac_w) + d_nb_wire * frac_w) * 1000.0) / 1000.0
        z_b_raw = _hbn_nanomesh_z(xy_b[:, 0], xy_b[:, 1], pc_rh, z_p_eff, z_w, c_cut=pore_c_cut, a2_harm=a2_harm)
        z_b_base = (
            np.round(z_b_raw * 20.0) / 20.0
            if (abs(float(a2_harm)) < 1e-12 and abs(float(rh_rumple)) < 1e-12 and emitter_xy_offset is None and not relax_xy)
            else z_b_raw
        )
        z_b = z_b_base - d_nb_xy

        if relax_xy:
            dxy_flat = np.hypot(xy_n[:, 0:1] - xy_b[None, :, 0], xy_n[:, 1:2] - xy_b[None, :, 1])
            bi_n, bi_b = np.where(dxy_flat < 1.75)
            if len(bi_n) > 0:
                r_n_ref = np.hypot(xy_n[:, 0] - n_shift[0], xy_n[:, 1] - n_shift[1])
                r_b_ref = np.hypot(xy_b[:, 0] - n_shift[0], xy_b[:, 1] - n_shift[1])
                r_lim = max(float(np.max(r_n_ref)) - 2.6, 5.0)
                pin_n = (r_n_ref < 0.6) | (r_n_ref > r_lim)
                pin_b = (r_b_ref < 1.8) | (r_b_ref > r_lim)
                d0_eq = d_bn_inplane
                for _it in range(90):
                    diff3 = np.column_stack([
                        xy_n[bi_n, 0] - xy_b[bi_b, 0],
                        xy_n[bi_n, 1] - xy_b[bi_b, 1],
                        z_n[bi_n] - z_b[bi_b],
                    ])
                    dl = np.maximum(np.linalg.norm(diff3, axis=1), 1e-9)
                    fac = ((dl - d0_eq) / dl) * 0.16
                    fx = fac * diff3[:, 0]
                    fy = fac * diff3[:, 1]
                    dn_x = np.zeros(len(xy_n), dtype=np.float64)
                    dn_y = np.zeros(len(xy_n), dtype=np.float64)
                    db_x = np.zeros(len(xy_b), dtype=np.float64)
                    db_y = np.zeros(len(xy_b), dtype=np.float64)
                    np.add.at(dn_x, bi_n, -fx)
                    np.add.at(dn_y, bi_n, -fy)
                    np.add.at(db_x, bi_b, fx)
                    np.add.at(db_y, bi_b, fy)
                    dn_x[pin_n] = 0.0
                    dn_y[pin_n] = 0.0
                    db_x[pin_b] = 0.0
                    db_y[pin_b] = 0.0
                    max_step = max(float(np.max(np.hypot(dn_x, dn_y))), float(np.max(np.hypot(db_x, db_y))))
                    xy_n[:, 0] += dn_x
                    xy_n[:, 1] += dn_y
                    xy_b[:, 0] += db_x
                    xy_b[:, 1] += db_y
                    z_n = _hbn_nanomesh_z(xy_n[:, 0], xy_n[:, 1], pc_rh, z_p_eff, z_w, c_cut=pore_c_cut, a2_harm=a2_harm)
                    z_b_base = _hbn_nanomesh_z(xy_b[:, 0], xy_b[:, 1], pc_rh, z_p_eff, z_w, c_cut=pore_c_cut, a2_harm=a2_harm)
                    frac_wb = np.clip((z_b_base - z_p_eff) / max(z_w - z_p_eff, 1e-6), 0.0, 1.0)
                    d_nb_xy = d_nb_pore * (1.0 - frac_wb) + d_nb_wire * frac_wb
                    z_b = z_b_base - d_nb_xy
                    if max_step < 2e-4:
                        break

        if emitter_xy_offset is None:
            r_n_em = np.hypot(xy_n[:, 0] - n_shift[0], xy_n[:, 1] - n_shift[1])
            r_b_em = np.hypot(xy_b[:, 0] - n_shift[0], xy_b[:, 1] - n_shift[1])
            z_em_local = z_p_eff if site == "pore" else z_w
            d_nb_em_local = d_nb_pore if site == "pore" else d_nb_wire
            z_n[r_n_em < 0.5] = z_em_local
            z_b[r_b_em < 1.8] = z_em_local - d_nb_em_local
    else:
        z_n = np.full(len(xy_n), z_local, dtype=np.float64)
        z_b = np.full(len(xy_b), z_local - d_nb, dtype=np.float64)

    pts_n = np.column_stack([xy_n, z_n])
    pts_b = np.column_stack([xy_b, z_b])

    if emitter_xy_offset is not None:
        tx = n_shift[0] + float(emitter_xy_offset[0])
        ty = n_shift[1] + float(emitter_xy_offset[1])
        em_idx_n = int(np.argmin(np.hypot(pts_n[:, 0] - tx, pts_n[:, 1] - ty)))
    else:
        em_idx_n = int(np.argmin(np.hypot(pts_n[:, 0] - n_shift[0], pts_n[:, 1] - n_shift[1])))
    em_pos = pts_n[em_idx_n].copy()

    keep_n = np.ones(len(pts_n), dtype=bool)
    keep_n[em_idx_n] = False

    pts_host = np.vstack([pts_n[keep_n], pts_b, pts_rh])
    syms_host = ["N"] * int(np.sum(keep_n)) + ["B"] * len(pts_b) + ["Rh"] * len(pts_rh)

    dxy = np.hypot(pts_host[:, 0] - em_pos[0], pts_host[:, 1] - em_pos[1])
    ang = (np.arctan2(pts_host[:, 1] - em_pos[1], pts_host[:, 0] - em_pos[0]) + 2.0 * np.pi) % (2.0 * np.pi)
    sort_key = dxy + 1e-11 * np.abs(pts_host[:, 2] - em_pos[2]) + 1e-13 * ang
    sel = np.argsort(sort_key)[: (n_atoms - 1)]

    pos_all = np.vstack([em_pos.reshape(1, 3), pts_host[sel]])
    syms_all = ["N"] + [syms_host[int(i)] for i in sel]

    dists_from_em = np.linalg.norm(pos_all[1:] - pos_all[0], axis=1)
    assert float(np.min(dists_from_em)) > 1.35, f"Unphysical overlap on h-BN {site}: min_d={np.min(dists_from_em):.3f}"
    b_mask = np.array([s == "B" for s in syms_all[1:]])
    nn_nb = float(np.min(dists_from_em[b_mask]))
    assert abs(nn_nb - d_bn_inplane) < 0.12, f"{site} NN N-B dist={nn_nb:.4f}"

    cl = Atoms(syms_all, positions=pos_all)
    cl.absorber = 0
    return cl
