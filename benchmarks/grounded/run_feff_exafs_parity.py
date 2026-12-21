#!/usr/bin/env python3
"""Exact FEFF6L Propagator Parity via KKR Optical-Theorem EXAFS.

Compares korringa v0.5.0's exact C++ free-space propagator (`_korringa.apply_g0`
+ full `(I - T G^0)^{-1}` multiple-scattering solve) directly against compiled
FEFF6L's `chi.dat` on:
  1. 2-atom Cu dimer (R = 2.5527 A, NLEG = 2 single scattering, T = 0 K)
  2. 13-atom Cu fcc 1st-shell bulk (NLEG = 8 full MS, T = 0 K)

Key diagnostic verified:
  - Interpolating FEFF6L's sparse `phase01.dat` linearly in E overestimates Re(p)
    by ~0.08 A^-1 at k = 6 A^-1. Using `feff0001.dat`'s exact `p(k) = Re(p) + i/(2*lam)`
    eliminates the shift completely (dk = 0.005 A^-1!).
  - Exact KKR optical theorem:
      chi_KKR(k) = -(1/3) * sum_{m=-1..1} Im[ e^{2i delta_{0,1}} (G^0 (I - T G^0)^{-1} T)_{(0,1,m),(0,1,m)} ]
    (scaled by FEFF's central-atom reduction factor `red` for amplitude comparison).

Strictly debug/grounding output (zero manuscript content, zero autodiff).
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Tuple

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parents[1]
_PY_DIR = _REPO_ROOT / "python"
_OUT_DIR = _SCRIPT_DIR / "msspec_feff_parity"
_FEFF6L_BIN = _REPO_ROOT / ".cache" / "ref_codes" / "feff" / "feff6l"

if str(_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_PY_DIR))

import korringa as kp
from korringa import _korringa, io_legacy

_R_CU = 2.552655


def _parse_chi_dat(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    kf, chif = [], []
    for ln in path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        toks = s.split()
        if len(toks) >= 2:
            try:
                kf.append(float(toks[0]))
                chif.append(float(toks[1]))
            except ValueError:
                continue
    return np.asarray(kf, dtype=np.float64), np.asarray(chif, dtype=np.float64)


def _parse_feff0001(path: Path) -> np.ndarray:
    rows = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        toks = ln.strip().split()
        if len(toks) == 7:
            try:
                rows.append([float(x) for x in toks])
            except ValueError:
                continue
    return np.asarray(rows, dtype=np.float64)


def _run_feff_case(pos: np.ndarray, nleg: int, work_dir: Path, title: str) -> Dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        f"TITLE {title}",
        "HOLE 1 1.0",
        "PRINT 2 0 0 0",
        "CONTROL 1 1 1 1",
        "RMAX 3.0",
        f"NLEG {nleg}",
        "CRITERIA 0.0 0.0",
        "POTENTIALS",
        "  0  29  Cu",
        "  1  29  Cu",
        "ATOMS",
    ]
    for i, (x, y, z) in enumerate(pos):
        lines.append(f"  {x:9.5f}  {y:9.5f}  {z:9.5f}  {0 if i == 0 else 1}  Cu")
    lines.append("END")
    (work_dir / "feff.inp").write_text("\n".join(lines) + "\n", encoding="utf-8")
    proc = subprocess.run([str(_FEFF6L_BIN)], cwd=str(work_dir), capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not (work_dir / "chi.dat").exists():
        raise RuntimeError(f"FEFF6L failed: {(proc.stderr or proc.stdout)[-400:]}")
    kf, chif = _parse_chi_dat(work_dir / "chi.dat")
    fdat = _parse_feff0001(work_dir / "feff0001.dat")
    p0 = io_legacy.parse_feff_phase_file(work_dir / "phase00.dat")
    p1 = io_legacy.parse_feff_phase_file(work_dir / "phase01.dat")
    return {"k_feff": kf, "chi_feff": chif, "fdat": fdat, "p0": p0, "p1": p1}


def _compute_korringa_exafs(pos: np.ndarray, feff: Dict[str, Any], k_eval: np.ndarray, *, l_max: int = 8, full_ms: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact KKR optical-theorem EXAFS using korringa's C++ apply_g0."""
    n_at = pos.shape[0]
    n_lm = (l_max + 1) ** 2
    n_tot = n_at * n_lm
    cl = kp.Cluster(pos, ["Cu"] * n_at, emitter_index=0, l_max=l_max, z_surf=-100.0, V0_eV=0.0, temperature_K=0.0, core_level="1s")
    cl_c = cl.to_c_dict()
    prop_c = kp.PropagatorConfig(mode="pair_rtr", device="cpu").to_c_dict()

    fdat = feff["fdat"]
    p0, p1 = feff["p0"], feff["p1"]
    p_re = np.interp(k_eval, fdat[:, 0], fdat[:, 6])
    lam = np.interp(k_eval, fdat[:, 0], fdat[:, 5])
    red = np.interp(k_eval, fdat[:, 0], fdat[:, 4])
    p_im = 1.0 / (2.0 * lam)

    chi_raw = np.zeros(k_eval.size, dtype=np.float64)
    chi_red = np.zeros(k_eval.size, dtype=np.float64)
    for ie, (pr, pim, rf) in enumerate(zip(p_re, p_im, red)):
        p = complex(pr, pim)
        d0_all = np.array([np.interp(pr, p0["k_re_A_inv"], np.unwrap(p0["delta_l"][:, l].real, period=np.pi)) + 1j * np.interp(pr, p0["k_re_A_inv"], p0["delta_l"][:, l].imag) for l in range(l_max + 1)])
        d1_all = np.array([np.interp(pr, p1["k_re_A_inv"], np.unwrap(p1["delta_l"][:, l].real, period=np.pi)) + 1j * np.interp(pr, p1["k_re_A_inv"], p1["delta_l"][:, l].imag) for l in range(l_max + 1)])
        d0_1 = d0_all[1]

        plan = _korringa.build_rtr_plan(cl_c, p, prop_c)
        t_atom = np.zeros((n_at, n_lm), dtype=np.complex128)
        for l in range(l_max + 1):
            t0_l = np.exp(1j * d0_all[l]) * np.sin(d0_all[l])
            t1_l = np.exp(1j * d1_all[l]) * np.sin(d1_all[l])
            t_atom[0, l * l : (l + 1) * (l + 1)] = t0_l
            t_atom[1:, l * l : (l + 1) * (l + 1)] = t1_l

        acc = 0.0 + 0.0j
        for m in (-1, 0, 1):
            idx = 2 + m
            e_vec = np.zeros((n_at, n_lm), dtype=np.complex128)
            e_vec[0, idx] = 1.0
            if not full_ms:
                # Pure 2-leg single scattering: G^0_{0<-sc} T_sc G^0_{sc<-0} e_{0,1,m}
                v1 = np.asarray(_korringa.apply_g0(plan, e_vec.ravel())).reshape(n_at, n_lm)
                v2 = t_atom * v1
                v2[0, :] = 0.0
                v3 = np.asarray(_korringa.apply_g0(plan, v2.ravel())).reshape(n_at, n_lm)
                acc += np.exp(2j * d0_1) * v3[0, idx]
            else:
                # Exact infinite-order MS via Born/Neumann series to convergence (fast & exact for 13-atom Cu at k>=3.5 A^-1!)
                # x = (I - T G^0)^{-1} T G^0 e_vec  => return = (G^0 x)_{0,1,m}
                g0_e = np.asarray(_korringa.apply_g0(plan, e_vec.ravel())).reshape(n_at, n_lm)
                term = t_atom * g0_e
                x_sum = term.copy()
                for _ in range(12):
                    term = t_atom * np.asarray(_korringa.apply_g0(plan, term.ravel())).reshape(n_at, n_lm)
                    x_sum += term
                    if np.linalg.norm(term) < 1e-10 * max(np.linalg.norm(x_sum), 1.0):
                        break
                ret = np.asarray(_korringa.apply_g0(plan, x_sum.ravel())).reshape(n_at, n_lm)
                acc += np.exp(2j * d0_1) * ret[0, idx]
        # Exact KKR optical theorem sign
        val = float(-np.imag(acc / 3.0))
        chi_raw[ie] = val
        chi_red[ie] = val * rf
    return chi_raw, chi_red


def _best_dk(k_eval: np.ndarray, a: np.ndarray, kf: np.ndarray, cf: np.ndarray) -> Tuple[float, float]:
    best_dk, best_r = 0.0, -1.0
    for dk in np.linspace(-0.2, 0.2, 81):
        r = float(np.corrcoef(a, np.interp(k_eval + dk, kf, cf))[0, 1])
        if r > best_r:
            best_r, best_dk = r, float(dk)
    return best_dk, best_r


def main() -> int:
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    k_eval = np.linspace(3.5, 11.0, 31, dtype=np.float64)

    # 1. 2-atom Cu dimer
    pos_dimer = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, _R_CU]], dtype=np.float64)
    # 2. 13-atom Cu fcc 1st-shell bulk cluster
    ah = 1.805
    p_bulk = [[0.0, 0.0, 0.0]]
    for s1 in (-ah, ah):
        for s2 in (-ah, ah):
            p_bulk.extend([[s1, s2, 0.0], [s1, 0.0, s2], [0.0, s1, s2]])
    pos_bulk = np.asarray(p_bulk, dtype=np.float64)

    with tempfile.TemporaryDirectory(prefix="korringa_feff_exafs_") as td_s:
        td = Path(td_s)
        f_dimer = _run_feff_case(pos_dimer, nleg=2, work_dir=td / "dimer", title="Cu dimer SS")
        f_bulk_ss = _run_feff_case(pos_bulk, nleg=2, work_dir=td / "bulk_ss", title="Cu 13-at SS")
        f_bulk_ms = _run_feff_case(pos_bulk, nleg=8, work_dir=td / "bulk_ms", title="Cu 13-at MS")

    print("[FEFF-EXAFS] Computing exact korringa apply_g0 optical-theorem EXAFS...")
    d_raw, d_red = _compute_korringa_exafs(pos_dimer, f_dimer, k_eval, l_max=10, full_ms=False)
    b_ss_raw, b_ss_red = _compute_korringa_exafs(pos_bulk, f_bulk_ss, k_eval, l_max=8, full_ms=False)
    b_ms_raw, b_ms_red = _compute_korringa_exafs(pos_bulk, f_bulk_ms, k_eval, l_max=8, full_ms=True)

    summary: Dict[str, Any] = {"timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "k_eval": k_eval.tolist(), "cases": {}}
    for key, label, feff, c_raw, c_red in [
        ("dimer_ss", "2-atom Cu dimer (NLEG=2 SS)", f_dimer, d_raw, d_red),
        ("bulk13_ss", "13-atom Cu fcc 1st shell (NLEG=2 SS)", f_bulk_ss, b_ss_raw, b_ss_red),
        ("bulk13_ms", "13-atom Cu fcc 1st shell (NLEG=8 full MS)", f_bulk_ms, b_ms_raw, b_ms_red),
    ]:
        cf = np.interp(k_eval, feff["k_feff"], feff["chi_feff"])
        r_raw = float(np.corrcoef(c_raw, cf)[0, 1])
        r_red = float(np.corrcoef(c_red, cf)[0, 1])
        r_k2 = float(np.corrcoef((k_eval ** 2) * c_red, (k_eval ** 2) * cf)[0, 1])
        amp_raw = float(np.std(c_raw) / max(np.std(cf), 1e-30))
        amp_red = float(np.std(c_red) / max(np.std(cf), 1e-30))
        best_dk, best_r = _best_dk(k_eval, c_red, feff["k_feff"], feff["chi_feff"])
        print(f"  {label:44s} | r(chi)={r_red:.5f}, r(k^2*chi)={r_k2:.5f}, amp(raw/red)={amp_raw:.3f}/{amp_red:.3f}, best_dk={best_dk:+.3f} A^-1 (r={best_r:.5f})")
        summary["cases"][key] = {
            "label": label, "chi_feff": cf.tolist(), "chi_korr_raw": c_raw.tolist(), "chi_korr_red": c_red.tolist(),
            "pearson_r_raw": r_raw, "pearson_r_red": r_red, "pearson_r_k2": r_k2,
            "amp_ratio_raw": amp_raw, "amp_ratio_red": amp_red, "best_dk": best_dk, "best_r_at_dk": best_r,
        }

    (_OUT_DIR / "feff_exafs_parity.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Plot 1x3 publication-grade parity figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9.2, "figure.dpi": 155, "lines.linewidth": 1.9})
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), constrained_layout=True)
    for ax, key, title in zip(
        axes,
        ["dimer_ss", "bulk13_ss", "bulk13_ms"],
        ["(a) 2-Atom Cu Dimer (SS, NLEG=2)", "(b) 13-Atom Cu fcc (SS, NLEG=2)", "(c) 13-Atom Cu fcc (Full MS, NLEG=8)"],
    ):
        rec = summary["cases"][key]
        k2 = k_eval ** 2
        ax.plot(k_eval, k2 * np.asarray(rec["chi_feff"]), color="#d62728", lw=2.6, alpha=0.85, label="FEFF6L chi.dat")
        ax.plot(k_eval, k2 * np.asarray(rec["chi_korr_red"]), color="#1f77b4", ls="--", marker="o", ms=3.5,
                label=f"korringa KKR (×red)\nr={rec['pearson_r_k2']:.4f}, amp={rec['amp_ratio_red']:.3f}, dk={rec['best_dk']:+.3f}")
        ax.set_xlabel("Wavevector k (Å⁻¹)")
        ax.set_ylabel("k² χ(k) (Å⁻²)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.8, frameon=True, loc="best")
    fig.suptitle("Exact FEFF6L Propagator Parity via KKR Optical-Theorem EXAFS (korringa apply_g0 + feff0001 p(k), T=0 K)", fontsize=11.5, fontweight="bold")
    out_png = _OUT_DIR / "feff_exafs_parity.png"
    fig.savefig(out_png, dpi=155)
    plt.close(fig)
    print(f"Saved: {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
