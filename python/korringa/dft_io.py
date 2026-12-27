"""3D DFT potential & electron-density loaders (Gaussian .cube, VASP LOCPOT/CHGCAR) and Level-1/3 extractors.

Provides pure Python 3.14 stdlib + NumPy readers converting Kohn-Sham effective
potentials V_KS(r) and electron densities rho(r) into korringa::DftGridData dicts
for Level-1 muffin-tin shell projection and Level-3 SmoothDFT barrier reflection/refraction.

References:
  - R. O. Jones, P. J. Jennings, and O. Jepsen, Phys. Rev. B 29, 6474 (1984)
  - P. J. Jennings, R. O. Jones, and M. Weinert, Phys. Rev. B 37, 6113 (1988)
  - W. Kohn and L. J. Sham, Phys. Rev. 140, A1133 (1965)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from .crystal import Cluster, Structure, element_info
from .metrics import BOHR_A, HARTREE_EV


@dataclass
class DftGrid:
    """3D volumetric Kohn-Sham potential & electron-density container matching korringa::DftGridData."""

    cell_A: np.ndarray  # (3, 3) float64 lattice vectors in Angstrom (rows)
    origin_A: np.ndarray  # (3,) float64 grid origin in Angstrom
    v_tot_eV: np.ndarray  # (nx, ny, nz) float64 total effective potential V_KS(r) in eV
    rho_A3: Optional[np.ndarray] = None  # (nx, ny, nz) float64 electron density in A^-3
    positions_A: Optional[np.ndarray] = None
    z_atomic: Optional[np.ndarray] = None
    v_mt0_eV: Optional[float] = None
    v_vac_eV: Optional[float] = None
    v0_eV: Optional[float] = None
    e_fermi_eV: float = 0.0
    z_bar_A: Optional[np.ndarray] = None
    v_bar_z_eV: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.cell_A = np.asarray(self.cell_A, dtype=np.float64).reshape(3, 3)
        self.origin_A = np.asarray(self.origin_A, dtype=np.float64).reshape(3)
        self.v_tot_eV = np.ascontiguousarray(self.v_tot_eV, dtype=np.float64)
        if self.v_tot_eV.ndim != 3:
            raise ValueError(f"v_tot_eV must be 3D (nx, ny, nz), got {self.v_tot_eV.shape}")
        if self.rho_A3 is not None:
            self.rho_A3 = np.ascontiguousarray(self.rho_A3, dtype=np.float64)
            if self.rho_A3.shape != self.v_tot_eV.shape:
                raise ValueError("rho_A3 shape must match v_tot_eV shape")
        self.compute_planar_barrier()

    @property
    def shape(self) -> Tuple[int, int, int]:
        return tuple(int(x) for x in self.v_tot_eV.shape)  # type: ignore[return-value]

    def compute_planar_barrier(self, mt_mask_quantile: float = 0.75) -> None:
        """Compute Level-3 planar average V_bar(z) and estimate V_vac, V_MT0, and V0 = V_vac - V_MT0."""
        nx, ny, nz = self.shape
        v_bar = np.mean(self.v_tot_eV, axis=(0, 1))
        self.v_bar_z_eV = np.ascontiguousarray(v_bar, dtype=np.float64)
        dz_vec = self.cell_A[2] / float(nz)
        z0 = float(self.origin_A[2])
        self.z_bar_A = np.ascontiguousarray(
            z0 + np.arange(nz, dtype=np.float64) * float(dz_vec[2]),
            dtype=np.float64,
        )
        if self.v_vac_eV is None:
            # Vacuum plateau is typically the highest planar region along z
            self.v_vac_eV = float(np.max(v_bar))
        if self.v_mt0_eV is None:
            # Interstitial muffin-tin zero sits at the upper bulk valence plateau (avoiding deep atomic cores)
            if self.positions_A is not None and self.positions_A.shape[0] > 0:
                # Sample near the slab center between nuclear cores
                z_min = float(np.min(self.positions_A[:, 2]))
                z_max = float(np.max(self.positions_A[:, 2]))
                in_slab = (self.z_bar_A >= z_min - 0.5) & (self.z_bar_A <= z_max + 0.5)
                v_slab = self.v_tot_eV[:, :, in_slab] if np.any(in_slab) else self.v_tot_eV
                self.v_mt0_eV = float(np.quantile(v_slab, mt_mask_quantile))
            else:
                self.v_mt0_eV = float(np.quantile(self.v_tot_eV, mt_mask_quantile))
        if self.v0_eV is None:
            self.v0_eV = max(0.0, float(self.v_vac_eV) - float(self.v_mt0_eV))

    def to_c_dict(self) -> Dict[str, Any]:
        """Serialize to korringa::DftGridData C-API dictionary."""
        nx, ny, nz = self.shape
        d: Dict[str, Any] = {
            "cell_A": np.ascontiguousarray(self.cell_A, dtype=np.float64),
            "origin_A": np.ascontiguousarray(self.origin_A, dtype=np.float64),
            "nx": int(nx),
            "ny": int(ny),
            "nz": int(nz),
            "v_tot_eV": np.ascontiguousarray(self.v_tot_eV, dtype=np.float64),
            "v_mt0_eV": float(0.0 if self.v_mt0_eV is None else self.v_mt0_eV),
            "v_vac_eV": float(0.0 if self.v_vac_eV is None else self.v_vac_eV),
            "v0_eV": float(10.0 if self.v0_eV is None else self.v0_eV),
            "e_fermi_eV": float(self.e_fermi_eV),
        }
        if self.rho_A3 is not None:
            d["rho_A3"] = np.ascontiguousarray(self.rho_A3, dtype=np.float64)
        if self.z_bar_A is not None:
            d["z_bar_A"] = np.ascontiguousarray(self.z_bar_A, dtype=np.float64)
        if self.v_bar_z_eV is not None:
            d["v_bar_z_eV"] = np.ascontiguousarray(self.v_bar_z_eV, dtype=np.float64)
        if self.positions_A is not None and self.z_atomic is not None:
            d["positions"] = np.ascontiguousarray(self.positions_A, dtype=np.float64)
            d["z_atomic"] = np.ascontiguousarray(self.z_atomic, dtype=np.int32)
        return d


def _parse_cube_single(
    path_or_str: Union[str, Path], energy_unit: str = "hartree"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse a single Gaussian .cube file into (cell_A, origin_A, positions_A, z_atomic, data)."""
    if isinstance(path_or_str, Path) or (
        "\n" not in path_or_str and len(path_or_str) < 512 and Path(path_or_str).is_file()
    ):
        lines = Path(path_or_str).read_text().splitlines()
    else:
        lines = str(path_or_str).splitlines()
    if len(lines) < 7:
        raise ValueError("Gaussian .cube input has fewer than 7 lines")

    # Line 3: n_atoms, origin_x, origin_y, origin_z
    t3 = lines[2].split()
    n_at_raw = int(t3[0])
    n_at = abs(n_at_raw)
    # Gaussian .cube spec: n_atoms > 0 => Bohr, n_atoms < 0 => Angstrom;
    # standard .cube files from Quantum ESPRESSO/GPAW use Bohr for coordinates & axes.
    use_bohr = n_at_raw > 0
    len_scale = BOHR_A if use_bohr else 1.0
    origin = np.array([float(t3[1]), float(t3[2]), float(t3[3])], dtype=np.float64) * len_scale

    counts = []
    cell = np.zeros((3, 3), dtype=np.float64)
    for axis in range(3):
        ta = lines[3 + axis].split()
        n_g = int(ta[0])
        v_scale = BOHR_A if n_g > 0 else 1.0
        n_abs = abs(n_g)
        counts.append(n_abs)
        step_vec = np.array([float(ta[1]), float(ta[2]), float(ta[3])], dtype=np.float64) * v_scale
        cell[axis] = step_vec * float(n_abs)

    z_arr = np.zeros(n_at, dtype=np.int32)
    pos_arr = np.zeros((n_at, 3), dtype=np.float64)
    for ia in range(n_at):
        toks = lines[6 + ia].split()
        z_arr[ia] = int(toks[0])
        pos_arr[ia] = np.array([float(toks[2]), float(toks[3]), float(toks[4])], dtype=np.float64) * len_scale

    vals: List[float] = []
    for ln in lines[6 + n_at :]:
        if ln.strip():
            vals.extend(float(x) for x in ln.split())
    nx, ny, nz = counts
    expected = nx * ny * nz
    if len(vals) < expected:
        raise ValueError(f"Cube grid truncated: expected {expected} values, got {len(vals)}")
    arr = np.asarray(vals[:expected], dtype=np.float64).reshape(nx, ny, nz)

    u = energy_unit.lower().strip()
    if u == "hartree":
        arr = arr * HARTREE_EV
    elif u == "rydberg":
        arr = arr * (0.5 * HARTREE_EV)
    elif u == "ev":
        pass
    elif u == "density_bohr":
        arr = arr / (BOHR_A**3)
    elif u == "density_a":
        pass
    else:
        raise ValueError(f"Unknown cube unit {energy_unit!r}")

    return cell, origin, pos_arr, z_arr, arr


def read_cube(
    vtot_cube: Union[str, Path],
    rho_cube: Optional[Union[str, Path]] = None,
    potential_unit: str = "hartree",
    density_unit: str = "density_bohr",
) -> DftGrid:
    """Parse Gaussian .cube potential (and optional density) into a DftGrid object."""
    cell, origin, pos, z_arr, v_tot = _parse_cube_single(vtot_cube, energy_unit=potential_unit)
    rho = None
    if rho_cube is not None:
        _, _, _, _, rho = _parse_cube_single(rho_cube, energy_unit=density_unit)
    return DftGrid(
        cell_A=cell,
        origin_A=origin,
        v_tot_eV=v_tot,
        rho_A3=rho,
        positions_A=pos,
        z_atomic=z_arr,
        metadata={"source": "cube"},
    )


def _read_vasp_grid(path_or_str: Union[str, Path]) -> Tuple[Structure, Tuple[int, int, int], np.ndarray]:
    """Read VASP LOCPOT or CHGCAR (returns Structure, (nx,ny,nz), raw Fortran-ordered grid)."""
    if isinstance(path_or_str, Path) or (
        "\n" not in path_or_str and len(path_or_str) < 512 and Path(path_or_str).is_file()
    ):
        lines = Path(path_or_str).read_text().splitlines()
    else:
        lines = str(path_or_str).splitlines()

    # Locate the empty separator line after atomic coordinates -> next line is (nx, ny, nz)
    scale_raw = float(lines[1].split()[0])
    cell = np.array([[float(x) for x in lines[2 + i].split()[:3]] for i in range(3)], dtype=np.float64)
    if scale_raw < 0.0:
        scale = (-scale_raw / abs(float(np.linalg.det(cell)))) ** (1.0 / 3.0)
    else:
        scale = scale_raw
    cell = cell * scale

    t5 = lines[5].split()
    if all(t.lstrip("+-").isdigit() for t in t5):
        counts = [int(t) for t in t5]
        sp_names = [f"Z{i + 1}" for i in range(len(counts))]
        idx = 6
    else:
        sp_names = t5
        counts = [int(t) for t in lines[6].split()]
        idx = 7
    if lines[idx].strip().lower().startswith("s"):
        idx += 1
    mode = lines[idx].strip().lower()
    idx += 1
    n_tot = sum(counts)
    coords = np.array(
        [[float(x) for x in lines[idx + i].split()[:3]] for i in range(n_tot)], dtype=np.float64
    )
    cart = (coords @ cell) if mode.startswith("d") else (coords * scale)
    syms: List[str] = []
    for sp, cnt in zip(sp_names, counts):
        try:
            sym = element_info(sp)[1]
        except ValueError:
            sym = "X"
        syms.extend([sym] * cnt)
    idx += n_tot
    while idx < len(lines) and not lines[idx].strip():
        idx += 1
    dims_toks = lines[idx].split()
    nx, ny, nz = int(dims_toks[0]), int(dims_toks[1]), int(dims_toks[2])
    idx += 1

    vals: List[float] = []
    expected = nx * ny * nz
    while idx < len(lines) and len(vals) < expected:
        ln = lines[idx].strip()
        idx += 1
        if not ln:
            break
        vals.extend(float(x) for x in ln.split())
    if len(vals) < expected:
        raise ValueError(f"VASP grid truncated: expected {expected}, got {len(vals)}")
    # VASP volumetric files write x fastest, then y, then z (Fortran order)
    arr = np.asarray(vals[:expected], dtype=np.float64).reshape((nx, ny, nz), order="F")
    arr = np.ascontiguousarray(arr, dtype=np.float64)
    st = Structure(
        cart, syms if all(s != "X" for s in syms) else [1] * n_tot, cell=cell, pbc=(True, True, True)
    )
    return st, (nx, ny, nz), arr


def read_vasp_locpot(
    locpot_path: Union[str, Path],
    chgcar_path: Optional[Union[str, Path]] = None,
) -> DftGrid:
    """Read VASP LOCPOT (in eV) and optional CHGCAR (converted from e*V_cell to e/A^3)."""
    st, _, v_tot = _read_vasp_grid(locpot_path)
    if st.cell is None:
        raise ValueError(f"VASP grid file {locpot_path} is missing a lattice cell")
    rho = None
    if chgcar_path is not None:
        _, _, chg_raw = _read_vasp_grid(chgcar_path)
        vol = abs(float(np.linalg.det(st.cell)))
        rho = chg_raw / max(vol, 1e-12)
    return DftGrid(
        cell_A=st.cell,
        origin_A=np.zeros(3, dtype=np.float64),
        v_tot_eV=v_tot,
        rho_A3=rho,
        positions_A=st.positions,
        z_atomic=st.z_atomic,
        metadata={"source": "vasp"},
    )


def build_synthetic_dft_slab(
    cluster: Cluster,
    nx: int = 24,
    ny: int = 24,
    nz: int = 48,
    v0_eV: float = 11.5,
    vacuum_pad_A: float = 8.0,
    core_depth_eV: float = 38.0,
) -> DftGrid:
    """Construct an analytic 3D slab Kohn-Sham potential + Jennings-like surface barrier for tests.

    Combines periodic screened Coulomb atomic wells on `cluster.positions` with a smooth
    tanh surface potential barrier transitioning from interstitial V_MT0=0 to vacuum V_vac=v0_eV.
    """
    pos = cluster.positions
    xy_min = np.min(pos[:, :2], axis=0) - 2.5
    xy_max = np.max(pos[:, :2], axis=0) + 2.5
    z_min = float(np.min(pos[:, 2])) - 2.5
    z_max = float(cluster.z_surf) + vacuum_pad_A

    lx, ly, lz = float(xy_max[0] - xy_min[0]), float(xy_max[1] - xy_min[1]), float(z_max - z_min)
    cell = np.diag([max(lx, 6.0), max(ly, 6.0), max(lz, 10.0)])
    origin = np.array([float(xy_min[0]), float(xy_min[1]), z_min], dtype=np.float64)

    xs = origin[0] + np.arange(nx, dtype=np.float64) * (cell[0, 0] / nx)
    ys = origin[1] + np.arange(ny, dtype=np.float64) * (cell[1, 1] / ny)
    zs = origin[2] + np.arange(nz, dtype=np.float64) * (cell[2, 2] / nz)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")

    # Smooth surface barrier centered slightly above z_surf
    z_bar_center = float(cluster.z_surf) + 0.6
    barrier = 0.5 * float(v0_eV) * (1.0 + np.tanh((gz - z_bar_center) / 0.55))

    # Screened muffin-tin atomic wells
    v_wells = np.zeros_like(barrier)
    rho = np.full_like(barrier, 0.05) * (1.0 - barrier / max(float(v0_eV), 1e-6))
    for i in range(cluster.n_atoms):
        ax, ay, az = pos[i]
        z_a = float(cluster.z_atomic[i])
        r2 = (gx - ax) ** 2 + (gy - ay) ** 2 + (gz - az) ** 2 + 0.18
        r = np.sqrt(r2)
        v_wells -= (core_depth_eV * (z_a / 29.0) ** 0.6) * np.exp(-r / 0.65) / r
        rho += (z_a * 0.15) * np.exp(-r / 0.55)

    v_tot = barrier + v_wells
    return DftGrid(
        cell_A=cell,
        origin_A=origin,
        v_tot_eV=v_tot,
        rho_A3=np.maximum(rho, 1e-6),
        positions_A=pos.copy(),
        z_atomic=cluster.z_atomic.copy(),
        v_mt0_eV=0.0,
        v_vac_eV=float(v0_eV),
        v0_eV=float(v0_eV),
        metadata={"source": "synthetic"},
    )


def write_cube_file(dft: DftGrid, path: Union[str, Path], what: str = "potential") -> Path:
    """Write a DftGrid potential (in Hartree) or density (in Bohr^-3) to Gaussian .cube."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    nx, ny, nz = dft.shape
    pos = np.zeros((1, 3)) if dft.positions_A is None else dft.positions_A
    z_arr = np.array([1]) if dft.z_atomic is None else dft.z_atomic
    orig_b = dft.origin_A / BOHR_A
    lines = [
        "korringa generated cube",
        f"OUTER LOOP: X, MIDDLE LOOP: Y, INNER LOOP: Z ({what})",
        f"{pos.shape[0]:5d} {orig_b[0]:12.6f} {orig_b[1]:12.6f} {orig_b[2]:12.6f}",
        f"{nx:5d} {dft.cell_A[0, 0] / (nx * BOHR_A):12.6f} {dft.cell_A[0, 1] / (nx * BOHR_A):12.6f} {dft.cell_A[0, 2] / (nx * BOHR_A):12.6f}",
        f"{ny:5d} {dft.cell_A[1, 0] / (ny * BOHR_A):12.6f} {dft.cell_A[1, 1] / (ny * BOHR_A):12.6f} {dft.cell_A[1, 2] / (ny * BOHR_A):12.6f}",
        f"{nz:5d} {dft.cell_A[2, 0] / (nz * BOHR_A):12.6f} {dft.cell_A[2, 1] / (nz * BOHR_A):12.6f} {dft.cell_A[2, 2] / (nz * BOHR_A):12.6f}",
    ]
    for zv, (x, y, z) in zip(z_arr, pos):
        lines.append(
            f"{int(zv):5d} {float(zv):12.6f} {x / BOHR_A:12.6f} {y / BOHR_A:12.6f} {z / BOHR_A:12.6f}"
        )

    if what == "density":
        data = (np.zeros_like(dft.v_tot_eV) if dft.rho_A3 is None else dft.rho_A3) * (BOHR_A**3)
    else:
        data = dft.v_tot_eV / HARTREE_EV

    flat = data.ravel()
    chunks = [" ".join(f"{v:13.5e}" for v in flat[i : i + 6]) for i in range(0, flat.size, 6)]
    p.write_text("\n".join(lines + chunks) + "\n")
    return p


__all__ = [
    "DftGrid",
    "read_cube",
    "read_vasp_locpot",
    "build_synthetic_dft_slab",
    "write_cube_file",
]
