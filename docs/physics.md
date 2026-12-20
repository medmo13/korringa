# Physics & Formulations

## CODATA 2018 Fundamental Constants

`korringa` uses a single set of CODATA 2018 physical constants across `include/korringa/types.hpp`, `python/korringa/metrics.py`, and `python/korringa/io_legacy.py`:

| Symbol | Value | Units / Meaning |
|---|---|---|
| `BOHR_A` | `0.529177210903` | Bohr radius $a_0$ ($\mathrm{\AA}$) |
| `RYDBERG_EV` | `13.605693122994` | Rydberg energy $\mathrm{Ry}$ ($\mathrm{eV}$) |
| `HARTREE_EV` | `27.211386245988` | Hartree energy $E_{\mathrm{h}} = 2\,\mathrm{Ry}$ ($\mathrm{eV}$) |
| `HBAR2_2ME` | `3.809982116140719` | $\hbar^2 / (2 m_e) = \mathrm{Ry} \cdot a_0^2$ ($\mathrm{eV}\cdot\mathrm{\AA}^2$) |
| `ALPHA_FS` | `7.2973525693e-3` | Fine-structure constant $\alpha$ |

## Snell Refraction & Complex Interstitial Wavevector

Inside the solid, the photoelectron kinetic energy is shifted by the inner potential $V_0$:

$$E_{\mathrm{int}} = E_{\mathrm{ext}} + V_0, \qquad \tilde{k} = \sqrt{\frac{\max(E_{\mathrm{int}} - V_{\mathrm{MT0}},\, 0.1)}{\hbar^2 / (2 m_e)}} + \frac{\mathrm{i}}{2 \lambda_{\mathrm{IMFP}}},$$

with external-to-internal Snell refraction $\sin\theta_{\mathrm{int}} = \sqrt{E_{\mathrm{ext}} / (E_{\mathrm{ext}} + V_0)} \sin\theta_{\mathrm{ext}}$.

- For external phase tables (such as `Taris` inputs carrying per-energy `v0_snell_ev`), `korringa` sets `v_mt0_eV = 0.0` so $E_{\mathrm{int}} = E_{\mathrm{ext}} + V_{\mathrm{snell}}$ without double-subtracting $V_{\mathrm{MT0}}$.
- Setting `PostConfig(apply_snell_jacobian=True)` scales $I$ and $I_0$ by the flux Jacobian $J_{\mathrm{Snell}}(\theta_{\mathrm{ext}}) = (\cos\theta_{\mathrm{ext}} / \cos\theta_{\mathrm{int}})\, E_{\mathrm{ext}} / (E_{\mathrm{ext}} + V_{\mathrm{snell}})$, leaving normalized anisotropy $\chi = (I - I_0)/I_0$ invariant.

## Single-Site T-Matrix Convention

In the compact spherical harmonic basis $L = \ell(\ell+1) + m$, `korringa` uses the dimensionless single-site scattering $T$-matrix (`t_basis = "korringa_lm"`):

$$t_\ell(E) = \mathrm{i} \mathrm{e}^{\mathrm{i}\delta_\ell}\sin\delta_\ell = \frac{1}{2}\left(\mathrm{e}^{2\mathrm{i}\delta_\ell} - 1\right).$$

Along $+z$ ($\mathbf{R}_{10} = R\,\hat{z}$), the axial free-space propagator satisfies $(G^0_{\mathrm{ax}})_{\ell 0, 00} = (-1)^\ell \sqrt{2\ell+1}\,h_\ell^{(1)}(\tilde{k} R)$.

## Forward vs. Helmholtz Reciprocity Duality

`korringa` implements both exact algebraic formulations of multiple scattering (Pendry 1976; Barton & Shirley 1985):

- **Forward:** $(I - T G^0) C = C^0$, projecting $\psi(\mathbf{k}_d) = p_d^T C$.
- **Helmholtz Reciprocity:** $(I - (G^0)^T T) W = P$, contracting $\psi(\mathbf{k}_d) = (C^0)^T W$ using the exact **un-conjugated** algebraic transpose $(G^0)^T$.

Algebraic equivalence holds identically across emitters, coherent `MolecularOrbital` initial states, and detector angles:

$$p_d^T (I - T G^0)^{-1} c^0 = (c^0)^T (I - (G^0)^T T)^{-1} p_d.$$

When `SolverConfig.formulation = "auto"`, `korringa` picks `Forward` when $N_{\mathrm{emit}} \cdot q_{\mathrm{rhs}} \le M_{\mathrm{det}}$ and `Reciprocity` otherwise.

## Surface Barriers (`SharpSnell`, `SmoothDFT`, `JenningsImage`)

- **`sharp_snell` (`SharpSnell`):** Classical step refraction at `cluster.z_surf` ($|\bar{t}| = 1$ above critical angle, $0$ beyond).
- **`jennings_image` (`JenningsImage`):** Saturated Jennings–Jones–Jepsen image-potential barrier (`jennings_z_im_A`, `jennings_lambda_inv_A`).
- **`smooth_dft` (`SmoothDFT`):** 1D quantum Redheffer transfer-matrix solver (`eval_smooth_barrier_1d`) across the planar-averaged Kohn–Sham potential $\bar{V}_{\mathrm{DFT}}(z)$ from `DftGrid` (`.cube` or VASP `LOCPOT`), automatically aligning `V_step` with the DFT interior plateau.

## Thermal Vibrations: Brouder T-Matrix & Beni–Platzman CDW

- **Brouder Thermal $T$-Matrix (`thermal_model`):** Renormalizes $t_\ell(E, 0) \to t_\ell^{\mathrm{th}}(E, T)$ using Clebsch–Gordan/Wigner-$3j^2$ sums with scaled modified spherical Bessel functions $\mathrm{e}^{-\alpha_T} i_{\ell'}(\alpha_T)$ for `brouder_debye`, `brouder_einstein`, and depth-softened `surface_debye_brouder` (with quantum zero-point motion controlled by `include_zpm`).
- **Beni–Platzman Correlated Debye–Waller (`CDW`):** `PropagatorConfig(enable_cdw_edges=True)` (or `thermal_model="correlated_debye_edge"`) damps propagator edges $G^0_{ab}$ by $\exp\!\left(-\frac{1}{2} s\, k_r^2 \sigma^2_{\mathrm{CDW}}(R_{ab}, T)\right)$ using the 1D correlated mean-square relative displacement `compute_correlated_debye_msrd()`.
- **Frozen-Phonon Monte Carlo (`run_mc_frozen_phonon`):** Averages strictly static solves (`thermal_model="static"`, `thermal_tmatrix=False`, `farfield_dw=False`) over `isotropic_debye`, `surface_anisotropic`, or `correlated_beni_platzman` covariance ensembles.

## Fixed-`z_surf` Slab Convergence (`check_slab_convergence`)

When varying cluster lateral radius $R$ and substrate depth $D$, naively recomputing `z_surf` from $\max_a z_a$ or shifting the emitter coordinate origin can perturb the surface-barrier position and Beer–Lambert escape depths $\max(z_{\mathrm{surf}} - z_a, 0)$. `check_slab_convergence()` fixes `z_surf_A` once and verifies `abs(cl.z_surf - fixed_z_surf) <= 1e-12` at every `(radius_A, depth_A, l_max)` step while tracking `pendry_rp` and `max_rel_diff` against both the finest reference step and the previous step.

## Pole-Free Pendry $R_P$ (`korringa.metrics`)

`pendry_rp()` and `pendry_rp_2d()` evaluate the pole-free rational $Y$-function:

$$Y = \frac{I \cdot I'}{I^2 + V_i^2 (I')^2}, \qquad R_P = \frac{\sum (Y_{\mathrm{calc}} - Y_{\mathrm{ref}})^2}{\sum (Y_{\mathrm{calc}}^2 + Y_{\mathrm{ref}}^2)},$$

avoiding singularities at nodal intensity minima ($I = 0$) without artificial flooring, with contiguous finite-segment splitting, optional Lorentzian pre-smoothing (`lorentz_fwhm`), `periodic_phi=True` $360^\circ$ wrap differentiation, and secondary `r_chi()` evaluation.
