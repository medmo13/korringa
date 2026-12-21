# Physics, Reciprocity & Lean 4 Verification

## 1. Exact Reciprocity-Native Complex Symmetry

In `korringa`'s spherical-harmonic basis, the real symmetric involution

$$(\tilde{P} v)_{(a,\ell,m)} = (-1)^m v_{(a,\ell,-m)}$$

satisfies $(G^0)^T = \tilde{P} G^0 \tilde{P}$ to machine precision ($\sim 10^{-15}$ in FP64). Left-scaling the Lippmann–Schwinger operator $I - T G^0$ by $M = \tilde{P} T^{-1}$ on active channels ($|t_\ell| \ge \epsilon_{\text{RT}}$, Ramsauer–Townsend decoupling) gives

$$A_{\text{nat}} = \tilde{P} T^{-1} - \tilde{P} G^0 = A_{\text{nat}}^T.$$

## 2. `Block_PCOCR_pair2/4` & `StarRoot(Shell-1)` Symmetric `LDL^T`

- Pairing $(+m, -m)$ eliminates the $C_n$-isotropic breakdown $e_{+m}^T \tilde{P} e_{+m} = 0$ ($\det = -1 \ne 0$, Lean 4 Theorem 12).
- `StarRoot(Shell-1)` factors the emitter + first coordination shell with Bunch–Kaufman complex-symmetric `LDL^T`, attached via zero-fill Prim MST symmetric Schur complements ($S_{pp} \leftarrow S_{pp} - E_{pc} D_{cc}^{-1} E_{pc}^T$, Lean 4 Theorem 13b).

## 3. Universal 3-Tier `±R` Hybrid Geometry

- Tier 1: unique distances $\{r_u\}$.
- Tier 2: unique $|\cos\theta_v|$ using exact Wigner-$d$ parity $d^\ell_{m',m}(\pi - \theta) = (-1)^{\ell+m'} d^\ell_{m',-m}(\theta)$.
- Tier 3: undirected bond pairs $\{\pm \mathbf{R}_g\}$ sharing a single `G_block` via $G(-\mathbf{R}) = \tilde{P} G(+\mathbf{R})^T \tilde{P}$ (`~50%` RAM/VRAM savings).

## 4. Bundled `Taris v0.2.0` Physics Reductions

- $O(N)$ 3D cell-list Mattheiss superposition for $N > 512$ (`< 10 MB` RAM at $10^4$ atoms).
- Wiscombe (1980) Mie cutoff $\ell_{\text{eff}}(E) = \lceil kR_{\text{MT}} + 3.5(kR_{\text{MT}})^{1/3}\rceil + 2$.
- Dipole/quadrupole wavefunction pruning ($\ell \le 5$).
- Adaptive Chebyshev–Lobatto barycentric energy interpolation (Berrut & Trefethen 2004).

## 5. Key References

- J. Korringa, *Physica* **13**, 392 (1947); W. Kohn & N. Rostoker, *Phys. Rev.* **94**, 1111 (1954).
- J. B. Pendry, *Surf. Sci.* **57**, 679 (1976); J. J. Barton & D. A. Shirley, *Phys. Rev. B* **32**, 1892 (1985).
- H. A. van der Vorst & J. B. M. Melissen, *IEEE Trans. Magn.* **26**, 706 (1990).
- I. S. Duff, J. K. Reid, N. Munksgaard & H. B. Nielsen (1979).
- W. J. Wiscombe, *Appl. Opt.* **19**, 1505 (1980).
- J.-P. Berrut & L. N. Trefethen, *SIAM Rev.* **46**, 501 (2004).
