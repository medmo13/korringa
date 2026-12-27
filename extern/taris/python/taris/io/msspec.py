"""MsSpec / PHAGEN drop-in adapters (tmatrix.tl / fort.35, tmatrix.rad / fort.55, cluster.clu)."""

from __future__ import annotations

import pathlib
import re
import numpy as np


_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+)(?:[EeDd][+-]?\d+)?")


def read_tmatrix_tl(path: str | pathlib.Path) -> dict:
    """Parse MsSpec fort.35 / tmatrix.tl into structured arrays."""
    lines = pathlib.Path(path).read_text(encoding="utf-8").splitlines()
    idx = 0
    header = [int(x) for x in lines[idx].split()]
    idx += 1
    nat, ne, itl, ipot, lmax_mode = header[:5]
    energies_ev = []
    lmax_all = np.zeros((nat, ne), dtype=int)
    tl_all = [[None for _ in range(ne)] for _ in range(nat)]

    for ie in range(ne):
        while idx < len(lines) and not lines[idx].strip():
            idx += 1
        if idx < len(lines) and "KINETIC ENERGY POINT" in lines[idx]:
            m = re.search(r":\s*([+-]?[0-9.eEdD+-]+)\s*eV", lines[idx])
            energies_ev.append(float(m.group(1)) if m else float("nan"))
            idx += 1
        lmaxs: list[int] = []
        while len(lmaxs) < nat and idx < len(lines):
            toks = lines[idx].split()
            if toks and all(re.match(r"^[+-]?\d+$", t) for t in toks):
                lmaxs.extend(int(t) for t in toks)
                idx += 1
            else:
                break
        lmax_all[:, ie] = lmaxs[:nat]
        for ia in range(nat):
            while idx < len(lines) and "ATOM" not in lines[idx]:
                idx += 1
            if idx >= len(lines):
                raise ValueError(f"Unexpected EOF in {path} at ie={ie}, ia={ia}")
            idx += 1
            nl = lmax_all[ia, ie] + 1
            rows = []
            for _ in range(nl):
                vals = [float(x.replace("D", "E").replace("d", "e")) for x in _FLOAT_RE.findall(lines[idx])]
                rows.append(vals)
                idx += 1
            tl_all[ia][ie] = np.asarray(rows, dtype=np.float64)

    return {
        "nat": nat,
        "ne": ne,
        "itl": itl,
        "ipot": ipot,
        "lmax_mode": lmax_mode,
        "energies_ev": np.asarray(energies_ev, dtype=np.float64),
        "lmax": lmax_all,
        "tl": tl_all,
    }


def write_tmatrix_tl(
    path: str | pathlib.Path,
    k_angs: np.ndarray,
    tl: list[list[np.ndarray]],
    energies_ev: np.ndarray | None = None,
    itl: int = 1,
    ipot: int = 2,
    lmax_mode: int = 0,
    tl_spin: list[list[np.ndarray]] | None = None,
) -> None:
    """Write MsSpec-compatible fort.35 / tmatrix.tl file matching PHAGEN/do_main.f."""
    del energies_ev  # Fortran tmatrix.tl carries no kinetic-energy text banner
    nat = len(tl)
    ne = len(k_angs)
    k_arr = np.asarray(k_angs, dtype=np.complex128)
    kre_list = k_arr.real.tolist()
    kim_list = k_arr.imag.tolist()
    atom_headers = [
        f"--------------------------  ATOM {ia + 1:3d}  -----------------------" for ia in range(nat)
    ]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"{nat:9d}{ne:9d}{itl:9d}{ipot:9d}{lmax_mode:9d}\n")
        for ie in range(ne):
            out_lines: list[str] = []
            lmax_row = [tl[ia][ie].shape[0] - 1 for ia in range(nat)]
            for start in range(0, nat, 4):
                chunk = lmax_row[start : start + 4]
                if len(chunk) == 4:
                    out_lines.append("%9d%9d%9d%9d" % tuple(chunk))
                else:
                    out_lines.append("".join(f"{val:9d}" for val in chunk))
            k_prefix = f"   {kre_list[ie]:9.4f} {kim_list[ie]:9.4f}     "
            if tl_spin is None:
                row_mod = (k_prefix + "%13.6E     %13.6E").__mod__
                for ia in range(nat):
                    out_lines.append(atom_headers[ia])
                    raw = tl[ia][ie]
                    arr = (
                        raw
                        if (isinstance(raw, np.ndarray) and raw.dtype == np.complex128)
                        else np.asarray(raw, dtype=np.complex128)
                    )
                    out_lines.extend(map(row_mod, zip(arr.real.tolist(), arr.imag.tolist())))
            else:
                row_mod = (k_prefix + "%13.6E     %13.6E     %13.6E     %13.6E").__mod__
                for ia in range(nat):
                    out_lines.append(atom_headers[ia])
                    raw = tl[ia][ie]
                    raw2 = tl_spin[ia][ie]
                    arr = (
                        raw
                        if (isinstance(raw, np.ndarray) and raw.dtype == np.complex128)
                        else np.asarray(raw, dtype=np.complex128)
                    )
                    arr2 = (
                        raw2
                        if (isinstance(raw2, np.ndarray) and raw2.dtype == np.complex128)
                        else np.asarray(raw2, dtype=np.complex128)
                    )
                    out_lines.extend(
                        map(
                            row_mod,
                            zip(
                                arr.real.tolist(),
                                arr.imag.tolist(),
                                arr2.real.tolist(),
                                arr2.imag.tolist(),
                            ),
                        )
                    )
            out_lines.append("")
            fh.write("\n".join(out_lines))


def read_cluster_clu(path: str | pathlib.Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Read MsSpec cluster.clu -> (positions, proto_indices_1based, ipha)."""
    lines = [
        ln.rstrip("\r\n") for ln in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    ipha = int(lines[0].split()[0])
    atom_lines = lines[1:]
    nat = len(atom_lines)
    pos = np.zeros((nat, 3), dtype=np.float64)
    proto = np.zeros(nat, dtype=int)
    for i, ln in enumerate(atom_lines):
        if len(ln) >= 51 and "." in ln[20:30] and "." in ln[30:40] and "." in ln[40:50]:
            pos[i, 0] = float(ln[20:30])
            pos[i, 1] = float(ln[30:40])
            pos[i, 2] = float(ln[40:50])
            proto[i] = int(ln[50:].strip().split()[0])
        else:
            toks = ln.split()
            pos[i, 0] = float(toks[3])
            pos[i, 1] = float(toks[4])
            pos[i, 2] = float(toks[5])
            proto[i] = int(toks[6])
    return pos, proto, ipha


def read_tmatrix_rad_values(path: str | pathlib.Path) -> np.ndarray:
    """Extract numeric radial matrix element floats from fort.55 / tmatrix.rad."""
    vals = []
    for ln in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        if "irregular" in ln.lower() and "==" in ln:
            continue
        for tok in _FLOAT_RE.findall(ln):
            vals.append(float(tok.replace("D", "E").replace("d", "e")))
    return np.asarray(vals, dtype=np.float64)


def write_cluster_clu(
    path: str | pathlib.Path,
    positions_angstrom: np.ndarray,
    proto_indices_1based: np.ndarray,
    symbols: list[str] | None = None,
    ipha: int = 2,
    atomic_numbers: np.ndarray | None = None,
) -> None:
    """Write MsSpec-compatible cluster.clu matching Fortran FORMAT 779 (11X,A2,5X,I2,3F10.4,I5)."""
    pos = np.asarray(positions_angstrom, dtype=np.float64)
    proto = np.asarray(proto_indices_1based, dtype=np.int64)
    n = pos.shape[0]
    px = pos[:, 0].tolist()
    py = pos[:, 1].tolist()
    pz = pos[:, 2].tolist()
    pr = proto.tolist()
    sym_list = [s.strip()[:2] for s in symbols] if symbols is not None else ["X"] * n
    z_list = np.asarray(atomic_numbers, dtype=np.int64).tolist() if atomic_numbers is not None else [0] * n
    # Cols: 1..5 idx, 6..11 spaces, 12..13 sym, 14..18 spaces (5) + %2d Z for Z<100 or 4 spaces + %3d for Z>=100 so cols 21..50 stay aligned
    fmt_z2 = "%5d      %2s     %2d%10.4f%10.4f%10.4f%5d"
    fmt_z3 = "%5d      %2s    %3d%10.4f%10.4f%10.4f%5d"
    lines = [f"{int(ipha):31d}"]
    lines.extend(
        (fmt_z3 if int(z_val) >= 100 else fmt_z2) % (i, sym, z_val, x, y, z, p)
        for i, sym, z_val, x, y, z, p in zip(range(1, n + 1), sym_list, z_list, px, py, pz, pr)
    )
    lines.append("")
    pathlib.Path(path).write_text("\n".join(lines), encoding="utf-8")


def write_tmatrix_rad(
    path: str | pathlib.Path,
    k_eff_bohr: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    t_e1: np.ndarray,
    t_e2: np.ndarray,
    relativity: str = "sr",
    spectroscopy: str = "PED",
    e1_so: np.ndarray | None = None,
    e2_so: np.ndarray | None = None,
    t_e1_so: np.ndarray | None = None,
    t_e2_so: np.ndarray | None = None,
) -> None:
    """Write MsSpec-compatible fort.55 / tmatrix.rad file (version 1.1 format)."""
    spec_tag = "XAS " if spectroscopy.upper() == "XAS" else "PED "
    rel_l = relativity.lower()
    corr_map = {
        "nr": "non-relativistic    ",
        "sr": "scalar relativistic ",
        "so": "spin-orbit          ",
    }
    corr = corr_map.get(rel_l, "scalar relativistic ")
    lines = [
        "-" * 138,
        f"                                   matrix elements of {spec_tag:<4s} with corrections of type: {corr:<20s}",
        "-" * 138,
    ]
    if spectroscopy.upper() != "LEED":
        lines.extend(
            [
                "                electric dipole radial integrals       +                      electric quadrupole radial integrals",
                "-" * 55 + "+" + "-" * 82,
                "      R(li --> li - 1)           R(li --> li + 1)      +      R(li --> li - 2)           R(li --> li)               R(li --> li + 2)",
                "-" * 55 + "+" + "-" * 82,
            ]
        )

    def _conv_vec(raw_arr: np.ndarray, t_arr: np.ndarray, sqrt_k_pi: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw_arr, dtype=np.complex128)
        tv = np.asarray(t_arr, dtype=np.complex128)
        out = np.zeros_like(raw)
        mask = (raw != 0.0) & (np.abs(tv) >= 1e-30)
        if np.any(mask):
            scale = np.broadcast_to(sqrt_k_pi, raw.shape)
            val = np.conj((raw[mask] / tv[mask]) * scale[mask])
            out[mask] = np.where(val.real < 0.0, -val, val)
        return out

    if spectroscopy.upper() != "LEED":
        kb = np.asarray(k_eff_bohr, dtype=np.complex128)
        n_e = kb.shape[0]
        sqrt_k_pi = np.sqrt(kb / np.pi)[:, None]
        reg_d = _conv_vec(e1, t_e1, sqrt_k_pi)
        reg_q = _conv_vec(e2, t_e2, sqrt_k_pi)
        reg_packed = np.empty((n_e, 10), dtype=np.float64)
        reg_packed[:, 0:4:2] = reg_d.real
        reg_packed[:, 1:4:2] = reg_d.imag
        reg_packed[:, 4:10:2] = reg_q.real
        reg_packed[:, 5:10:2] = reg_q.imag
        reg_rows = reg_packed.tolist()
        base_fmt = " %12.5E %12.5E  %12.5E %12.5E    %12.5E %12.5E  %12.5E %12.5E  %12.5E %12.5E    "
        reg_fmt = base_fmt + "regular  "
        has_so = (
            rel_l == "so"
            and e1_so is not None
            and e2_so is not None
            and t_e1_so is not None
            and t_e2_so is not None
        )
        if has_so:
            so_d = _conv_vec(e1_so, t_e1_so, sqrt_k_pi)
            so_q = _conv_vec(e2_so, t_e2_so, sqrt_k_pi)
            so_packed = np.empty((n_e, 10), dtype=np.float64)
            so_packed[:, 0:4:2] = so_d.real
            so_packed[:, 1:4:2] = so_d.imag
            so_packed[:, 4:10:2] = so_q.real
            so_packed[:, 5:10:2] = so_q.imag
            so_rows = so_packed.tolist()
            so_fmt = base_fmt + "spin-orbit"
            for rr, sr in zip(reg_rows, so_rows):
                lines.append(reg_fmt % tuple(rr))
                lines.append(so_fmt % tuple(sr))
        else:
            lines.extend(reg_fmt % tuple(rr) for rr in reg_rows)

    pathlib.Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
