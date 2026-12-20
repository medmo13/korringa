# korringa v2.0 Future Roadmap

This document records physical, algorithmic, and hardware features intentionally scoped out of `korringa` v1.0 so the v1.0 C++20/SIMD/CUDA forward + reciprocity + damped-FMM architecture stays lean, deterministic, and rigorously verified.

## 1. Level-2 Full-Potential Voronoi FP-KKR (`FP-KKR`)
- Replace spherical Muffin-Tin site cells with Voronoi polyhedron shape functions $\Theta_a(\mathbf{r})$ expanded in spherical harmonics $Y_L(\hat{r})$ up to $\ell_{\text{shape}} \le 4\ell_{\max}$ using exact Kohn-Sham potentials $V_{\text{DFT}}(\mathbf{r})$ from `.cube` / PAW / LAPW inputs.
- Compute non-diagonal single-site $T$-matrices $T_{a; LL'}(E)$ via coupled-channel inward/outward radial integration (`FPMS` / `JuKKR` style) and plug directly into `RTRPlan` / `FmmPlan` (no changes needed to outer FGMRES or Reciprocity algebra).
- **Target impact:** Eliminates Muffin-Tin interstitial potential discontinuities in open covalent networks (Si(001) dimer, graphene, MOFs) and low-KE ($< 45\text{ eV}$) oxide surfaces.

## 2. ARM64 & Apple Silicon (`NEON` + `Accelerate`) Portability
- Add `[[gnu::target]]` / `#if defined(__aarch64__)` ARMv8 NEON complex planar kernels (`vmlaq_f64` / `vmlsq_f64`) inside `src/core/threading_blas.cpp`.
- Extend `SingleThreadBlasGuard` and `CMakeLists.txt` to detect Apple `Accelerate` (`VECLIB_MAXIMUM_THREADS`) and ARM Performance Libraries (`armpl`) alongside OpenBLAS/MKL/BLIS.

## 3. Relativistic Dirac Core States ($j_c = \ell_c \pm 1/2$) & Spin-Resolved CDAD / LDAD
- Upgrade `InitialStateSpec` and radial solver to full 4-component Dirac bound & continuum spinors (`kappa` quantum number), supporting spin-orbit split core levels ($2p_{3/2}$ vs $2p_{1/2}$, $4f_{7/2}$ vs $4f_{5/2}$) and spin-orbit continuum interference.
- Expose circular dichroism in angular distribution (CDAD) and linear dichroism (LDAD) observables directly in `PostResult`.

## 4. Layer-Resolved & Correlated Anisotropic Debye-Waller Factors
- Extend `AtomSite` with anisotropic $3\times 3$ mean-square displacement tensors $\mathbf{U}_a(T)$ (distinguishing surface normal $\langle u_\perp^2 \rangle$ from in-plane $\langle u_\parallel^2 \rangle$) and two-atom correlated vibrational displacement covariances $\langle (\mathbf{u}_a - \mathbf{u}_b)^2 \rangle$ (important for nearest-neighbor forward focusing along tight bonds).

## 5. HAXPES Electric-Quadrupole / Nondipole ($E1\text{--}E2$) Interference
- Add photon wavevector $\mathbf{q}_{\text{ph}}$ and $E2$ radial matrix elements $Q_{\ell_c, \ell_f}(E)$ producing dipole-quadrupole forward/backward asymmetry parameters $(\gamma, \delta)$ essential at $h\nu > 1.5\text{ keV}$ HAXPES energies.

## 6. Incremental Geometry Updates, ARPEFS Fourier Transform & `korringa.fit`
- Add `RTRPlan::update_positions()` for fast local coordinate perturbations without full neighbor-graph rebuilds, combined with `korringa.fit` (implicit Wirtinger adjoint solver $(I - T G^0)^H \boldsymbol{\lambda} = \mathbf{g}$ + Spherical Sliced-Wasserstein loss to avoid cycle skipping, plus `AAA` rational interpolation for ARPEFS resonance spectroscopy and Fourier-transform holographic inversion).
