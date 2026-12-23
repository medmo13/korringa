# Verification & Testing

`korringa` is verified through standalone C++20 oracle tests (`CTest`), `ASan + UBSan` sanitizer runs, modular `pytest` suites covering pure-Python and compiled CPU/CUDA/Taris paths, and automated benchmark regression gates.

## 1. C++ Oracles & Sanitizers (`tests/cpp/test_oracles.cpp`)

The zero-Python, zero-CUDA `test_oracles` executable validates core physical identities and numerical edge cases:

```bash
# Release CPU oracles + zero-CUDA linkage audit
cmake --preset cpu-release -G Ninja
cmake --build --preset cpu-release -j
ctest --preset cpu-release --output-on-failure
ldd build/cpu-release/test_oracles | grep -E 'libcudart|libcublas|libcusolver'

# AddressSanitizer + UndefinedBehaviorSanitizer
cmake --preset cpu-asan-ubsan -G Ninja
cmake --build --preset cpu-asan-ubsan --target test_oracles -j
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
ctest --preset cpu-asan-ubsan --output-on-failure
```

Covered C++ oracles include:

- **CODATA 2018 & Version SSoT:** Exact identities for `BOHR_A`, `RYDBERG_EV`, `HARTREE_EV`, `HBAR2_2ME`, `ALPHA_FS`, and `TMatrixSymmetry` / `MemorySpace` ABI enums.
- **Analytic Multiple-Scattering Oracles:** Dimer axial Hankel propagator $G^0_{10}(\ell 0, 00)$, algebraic transpose $(I - T G^0)^T = I - (G^0)^T T$ ($< 10^{-13}$), Forward vs. Reciprocity duality ($< 10^{-12}$), and Cohen–Fano $\sigma_g / \sigma_u$ interference ($< 10^{-10}$).
- **Conditioning & Symmetry Invariants:** $P_{\mathrm{smtx}} = (-1)^{\ell+m}$ reciprocity on 3D non-axial clusters, Bessel-envelope balancing at $\ell_{\max} \ge 10$, $S_b = \Lambda S \Lambda$ FP32 `DenseLU` equilibration, variable-block `SymLDL` pivot alignment, $\ell \ge 29$ Risbo/Gaunt overflow guard, and `NaN` fail-fast validation.
- **Precision, Dedup & Bounds:** Integer-lattice `lattice_spacing_A` deduplication, DWR bound exactness ($|F - \hat{F}| = |z^* r|$), subnormal $10^{-300}$ RHS Krylov solves, `Reflection2D` parity-sector reduction ($< 10^{-11}$ vs. `DenseLU` + asymmetric fallback), `FRAME_Q` pole-free bond rotation ($< 10^{-13}$), $35\;\mathrm{eV}$ `CBS` convergence ($< 10^{-6}$), and multi-atom `COCG` (`cocg_block_atoms=2`, $< 10^{-10}$).

## 2. Python CPU, CUDA & `Taris` Test Suites

```bash
PYTHONPATH=python pytest -v \
  tests/test_metrics.py \
  tests/test_korringa.py \
  tests/test_all_solvers.py \
  tests/test_taris_korringa_e2e.py \
  tests/test_v014_hardening.py \
  tests/test_v015_gpu_dwr.py \
  tests/test_v016_symmetry_cbs.py
```

- **Pure-Python Guarantees:** Verifies zero heavy optional imports (`scipy`, `ase`, `matplotlib`, `taris`, `nanobind`) at `import korringa`, `KorringaConfig` schema round-trips and validation, pole-free `pendry_rp` / `pendry_rp_2d` / `r_chi`, and `taris.korringa_bundle/v1` convention guards.
- **Compiled CPU & CUDA Parity:** Tests requiring a CUDA GPU or a live `Taris` installation (`TARIS_PYTHON` or installed `taris`) skip gracefully when unavailable and verify `< 1e-10` CPU/GPU parity, VRAM pool trimming (`trim_workspace_pool()`), and all 19 solvers (20 `SolverMethod` enums including `Auto`) + `Reflection2D` when present.
- **Automated Contract Gate (`CONTRACT.json` + `scripts/check_contract.py`):** Verifies module/symbol wiring, anti-mock E2E test coverage, SSoT docs/license/version/solver-count parity, C++/CUDA scientific citations, benchmark matrix coverage, forbidden patterns, git staging bans, and idle-host guards (`--check-host-idle`). Run `python3 scripts/run_gate.py` for the full unified gate.

## 3. Tier-A Cross-Code Parity (`Cu`, `Ag`, `MgO` vs `EDAC` / `MsSpec` / `MSCD`)

Under matched scattering inputs (shared `EDAC` phase shifts/`rmat` or `PHAGEN` `tmatrix.tl` and `MSCD` phase tables), `korringa` achieves tight cross-code agreement across polar, stereographic, and scanned-energy modes:

| System | Reference Code | Comparison Mode | Typical Pendry $R_P$ | Pearson $r$ |
|---|---|---|---:|---:|
| `Cu(111)` (`3p` / `2p`) | `EDAC` (Exact / Rec) | Shared `EDAC` inputs (polar/stereo) | $2.2 \times 10^{-5}\text{--}3.2 \times 10^{-5}$ | $0.99999\text{+}$ |
| `Cu(111)` (`500 eV`) | `EDAC` / `MsSpec` | Shared inputs (polar) | $\le 0.01$ (`EDAC`) | $\ge 0.998$ (`EDAC`), $\ge 0.950$ (`MsSpec`) |
| `Ag(111)` (`875 eV`) | `EDAC` / `MsSpec` | Shared inputs (polar) | $\le 0.01$ (`EDAC`) | $\ge 0.998$ (`EDAC`), $\ge 0.975$ (`MsSpec`) |
| `MgO(001)` (`O 1s`, `Mg 2p`) | `EDAC` / `MsSpec` / `MSCD` | Shared inputs (polar/stereo/T=0 K) | $2.0 \times 10^{-4}\text{--}8.6 \times 10^{-4}$ (`EDAC`), $2.6 \times 10^{-3}\text{--}0.01$ (`MSCD` $T=0$) | $0.9997\text{--}0.99999$ (`EDAC`), $0.9989\text{--}0.9998$ (`MSCD`) |

## 4. Automated Benchmark Threshold Gate (`benchmarks/thresholds.py`)

Benchmark JSON reports are gated automatically against `NaN`/`Inf` regressions and quantitative Track 1–5 accuracy/memory thresholds:

```bash
python3 benchmarks/thresholds.py benchmarks/data/korringa_results.json --require-all-tracks
```

This enforces `global_finite` (zero non-finite scalars/arrays anywhere in serialized output), Track 1 analytic ground-truth checks, Track 2 low-KE/FMM/adaptive-$\ell_{\max}$ bounds, Track 3 cross-code parity (`Cu`, `Ag`, `CO`, `MSCD`), Track 4 Brouder/Beni–Platzman thermal convergence vs. frozen-phonon Monte Carlo, and Track 5 exactness across all solver families plus $N=1000$ matrix-free RSS ($< 512\;\mathrm{MiB}$) and `DenseLU` OOM guards.

## 5. Experimental 2D XPD, Fresh `EDAC` Parity & `BOSS + MLIP` Recovery

Generated by `benchmarks/grounded/build_modern_3papers_summary.py` into `benchmarks/grounded/final_v050/modern_3papers_unified_summary.json` (strictly real-experiment benchmarks):

![Unified Experimental XPD Benchmark Summary](assets/experimental_xpd_summary.png)

| System | `N`, `l_max` | Pub vs Exp (`r`) | Fresh `EDAC` vs Pub / Exp (`r`) | `korringa` vs `fEDAC` / Exp | Speedup (`EDAC → GPU`) | VRAM vs Dense MI |
|---|---|---:|---:|---:|---:|---|
| `h-BN/Rh(111)` moiré wire `N 1s` (de Lima 2020) | `1,000`, `9` | — | — | `1−R_SI = 0.790` (pore `0.768`) | `4.53 s` | `1.86` vs `149.0 GiB` (`80.0×`) |
| `Fe₃O₄(001)` `S-2` as-grown (Taskin 2023) | `406`, `12` | `+0.706` | `+0.972` / `+0.732` | `+0.980` / `+0.723` *(Joint)* | `51.7×` (`93.0→1.80 s`) | `FmmOctree` |
| `Fe₃O₄(001)` `S-6` post-annealed (Taskin 2023) | `530`, `12` | `+0.701` | `+0.961` / `+0.718` | `+0.976` / `+0.721` *(Joint)* | `115.4×` (`163.9→1.42 s`) | `FmmOctree` |
| `β-SnSe/Au(111)` `Sn 3d` (Frezza 2023, `50/50` twin) | `167`, `14` | `+0.709` | `+0.876` / `+0.666` | `+0.969` / `+0.711` *(Joint)* | `200.2×` (`88.1→0.44 s`) | `FmmOctree` |
| `BLG/SiC(0001)` `C 1s` (Razado-Colambo 2018) | `403→1,514` | — | — | `r = +0.932` *(5-polar)* | `2.0–11.1 s` | `1.06` vs `500.1 GiB` (`472.5×`) |

**Joint `MF-BOSS + MACE-MP-0+D3` Recovered Structures:**

- **`h-BN/Rh(111)` 3.2 nm moiré:** `z_pore = 2.212 Å` (lit `2.20 Å`), `z_wire = 2.927 Å` (lit `3.02 Å`), `4-obs R_SI: 0.399 → 0.277`, `PhD Pore R_SI: 0.492 → 0.185` (`r = +0.814`).
- **`Fe₃O₄(001)` (`56`-at. `Fd-3m`):** `Δz_S0 = −0.091 Å`, `f_deep = 0.43`, `ΔE_MLIP = +0.83 meV/at.`; `MACE` substitution minimum correctly favors subsurface octahedral `S-4` / `S-6` (`0.000 eV`) over `S-2` (`+0.399 eV`), `S-3` tet (`+0.659 eV`), `S-0` (`+0.900 eV`), and `S-1` tet (`+1.103 eV`).
- **`β-SnSe/Au(111)` (`50/50` `0°+60°` twin, `z_surf = z_top`):** `z_Sn-Au = 2.417 Å` (lit `2.40 Å`), `Δz = 1.423 Å` (lit `1.61 Å`), `θ₁ = 57.3°` (lit `54° ± 1°`), `R_SI: 0.410 → 0.291` (`r: +0.591 → +0.711`).
