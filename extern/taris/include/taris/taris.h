#ifndef TARIS_TARIS_H
#define TARIS_TARIS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Fundamental CODATA 2018 / atomic-unit constants used throughout Taris */
#define TARIS_RY_TO_EV          13.605693122994
#define TARIS_EV_TO_RY          (1.0 / TARIS_RY_TO_EV)
#define TARIS_HARTREE_TO_EV     (2.0 * TARIS_RY_TO_EV)
#define TARIS_BOHR_TO_ANGSTROM  0.529177210903
#define TARIS_ANGSTROM_TO_BOHR  (1.0 / TARIS_BOHR_TO_ANGSTROM)
#define TARIS_FINE_STRUCTURE    7.2973525693e-3
#define TARIS_SPEED_OF_LIGHT_AU (1.0 / TARIS_FINE_STRUCTURE)

/**
 * Return the semantic version string of libtaris (e.g. "0.1.2").
 */
const char* taris_version_string(void);

/**
 * Compute regular spherical Bessel j_l(x), Neumann y_l(x), and derivatives
 * d j_l(x)/dx, d y_l(x)/dx for l = 0..lmax (lmax <= 64, x > 0).
 * Output buffers must each have length >= (lmax + 1).
 * Returns 0 on success, non-zero on invalid inputs.
 */
int taris_spherical_bessel_jy(
    double x,
    int lmax,
    double* out_j,
    double* out_y,
    double* out_dj,
    double* out_dy);

/**
 * Compute complex spherical Bessel j_l(z), Neumann y_l(z), and derivatives
 * wrt z for complex argument z = z_re + i*z_im and l = 0..lmax (lmax <= 64).
 */
int taris_complex_bessel_jy(
    double z_re,
    double z_im,
    int lmax,
    double* out_j_re,
    double* out_j_im,
    double* out_y_re,
    double* out_y_im,
    double* out_dj_re,
    double* out_dj_im,
    double* out_dy_re,
    double* out_dy_im);

/**
 * Analytical phase shift delta_l(k) (radians, principal modulo pi branch)
 * for a spherical square well potential V(r) = v_well_ry (Ry) for r < radius_bohr,
 * V(r) = 0 for r >= radius_bohr, at momentum k_au = sqrt(E_ry) (Bohr^-1).
 * Note: v_well_ry < 0 denotes an attractive potential well.
 * out_delta must have length >= (lmax + 1).
 */
int taris_square_well_phase_shifts(
    double k_au,
    double v_well_ry,
    double radius_bohr,
    int lmax,
    double* out_delta);

/**
 * Convert complex (or real) phase shifts delta_l (radians) to the
 * dimensionless multiple-scattering t-matrix:
 *   t_l = (exp(2i * delta_l) - 1) / (2i) = exp(i * delta_l) * sin(delta_l).
 * Arrays store interleaved or split real/imag components of length n.
 */
void taris_phase_to_tmatrix(
    size_t n,
    const double* delta_re,
    const double* delta_im,
    double* out_t_re,
    double* out_t_im);

/**
 * Compute the maximum optical-theorem unitarity residual
 *   max_l | Im(t_l) - |t_l|^2 |
 * for dimensionless t_l = exp(i*delta_l)*sin(delta_l) under real potential.
 */
double taris_unitarity_residual(
    size_t n,
    const double* t_re,
    const double* t_im);

/**
 * Numerically integrate the general FP64 non-relativistic radial Schrodinger
 * equation on a uniform radial grid r[0..nr-1] with potential v_ry[0..nr-1]:
 *   u_l''(r) + (k^2 - V(r) - l(l+1)/r^2) u_l(r) = 0
 * and match at r[nr-1] = r_match against free-space spherical Bessel/Neumann waves
 * to extract phase shifts delta_l (wrapped to (-pi/2, pi/2] via atan2 of matching)
 * or continuous smooth delta_l. Uses 4th-order Runge-Kutta in FP64.
 * Expects r[0] > 0 uniformly spaced with dr = r[1] - r[0].
 */
int taris_radial_phase_shifts_nr(
    double k_au,
    size_t nr,
    const double* r_bohr,
    const double* v_ry,
    int lmax,
    double* out_delta);

/* =========================================================================
 * Self-Consistent Atomic Electronic Structure (v0.2.0, Z = 1..103)
 * ========================================================================= */

typedef struct taris_atom_s taris_atom_t;

/**
 * Look up atomic number Z (1..103) from element symbol (e.g. "Cu").
 * Returns -1 if unknown.
 */
int taris_atomic_z_from_symbol(const char* symbol);

/**
 * Return canonical element symbol for Z (1..103), or "" if invalid.
 */
const char* taris_atomic_symbol_from_z(int z);

/**
 * Solve the self-consistent isolated-atom Dirac-Slater (relativistic != 0) or
 * non-relativistic Hartree-Fock-Slater (relativistic == 0) equations in FP64.
 *   core_hole         : NULL/"" for ground state, or shell label ("1s", "2p", "2p3/2", "3d", "4f")
 *   charge_relaxation : non-zero adds screening electron to valence shell when core_hole is set
 *   ionicity          : net ionic charge (+ removes electrons, - adds electrons)
 *   alpha_xalpha      : Slater exchange parameter (standard = 2.0/3.0; 0.0 gives exact 1-e limit)
 * Caller must free returned handle with taris_free_atom().
 */
taris_atom_t* taris_solve_atom(
    int z,
    const char* core_hole,
    int charge_relaxation,
    double ionicity,
    int relativistic,
    double alpha_xalpha,
    int* out_err);

/**
 * Extended isolated-atom SCF solver allowing fractional core_hole_fraction in [0, 1].
 */
taris_atom_t* taris_solve_atom_ex(
    int z,
    const char* core_hole,
    double core_hole_fraction,
    int charge_relaxation,
    double ionicity,
    int relativistic,
    double alpha_xalpha,
    int* out_err);

void taris_free_atom(taris_atom_t* atom);

int taris_atom_z(const taris_atom_t* atom);
int taris_atom_converged(const taris_atom_t* atom);
int taris_atom_iterations(const taris_atom_t* atom);
double taris_atom_residual(const taris_atom_t* atom);
double taris_atom_total_electrons(const taris_atom_t* atom);

size_t taris_atom_nr(const taris_atom_t* atom);
const double* taris_atom_r_ptr(const taris_atom_t* atom);
const double* taris_atom_rho_rad_ptr(const taris_atom_t* atom);
const double* taris_atom_v_coul_ry_ptr(const taris_atom_t* atom);
const double* taris_atom_v_total_ry_ptr(const taris_atom_t* atom);

size_t taris_atom_n_orbitals(const taris_atom_t* atom);
int taris_atom_orbital_meta(
    const taris_atom_t* atom,
    size_t idx,
    int* out_n,
    int* out_l,
    int* out_kappa,
    double* out_occ,
    double* out_eigenvalue_ry);
const double* taris_atom_orbital_p_ptr(const taris_atom_t* atom, size_t idx);
const double* taris_atom_orbital_q_ptr(const taris_atom_t* atom, size_t idx);

/* =========================================================================
 * Cluster Muffin-Tin Potential & Exchange-Correlation (v0.0.3)
 * ========================================================================= */

typedef struct taris_mt_s taris_mt_t;

enum taris_xc_e {
    TARIS_XC_XALPHA_REAL = 0,
    TARIS_XC_DIRAC_HARA_REAL = 1,
    TARIS_XC_HEDIN_LUNDQVIST_REAL = 2,
    TARIS_XC_DIRAC_HARA_COMPLEX = 3,
    TARIS_XC_HEDIN_LUNDQVIST_COMPLEX = 4,
    TARIS_XC_MPSE_COMPLEX = 5,
    TARIS_XC_MPSE_REAL = 6,
    TARIS_XC_PENN_COMPLEX = 7
};

/**
 * Evaluate optical exchange-correlation potential (Ry) at Wigner-Seitz r_s (Bohr)
 * and local kinetic energy above Fermi level e_above_ef_ry (Ry).
 * out_im_mag_ry >= 0 is the non-negative absorption magnitude.
 */
void taris_eval_xc(
    int xc_mode,
    double rs_bohr,
    double e_above_ef_ry,
    double alpha_xalpha,
    double* out_re_ry,
    double* out_im_mag_ry);

/**
 * Analytical test helper exposing Lowdin alpha_0 spherical average on arbitrary radial grid.
 */
void taris_lowdin_average(
    size_t n_src,
    const double* r_src,
    const double* f_src,
    double d_bohr,
    size_t n_dst,
    const double* r_dst,
    int is_rho_rad,
    double* out_avg);

/**
 * Build Mattheiss muffin-tin potential for a cluster of N atoms in Bohr.
 * Array inputs (length n_atoms): z[], x_bohr[], y_bohr[], z_bohr[], is_absorber[],
 * ionicity[], charge_relaxation[], core_hole_str[] (or NULL), r_mt_override[].
 */
taris_mt_t* taris_build_muffintin(
    size_t n_atoms,
    const int* z,
    const double* x_bohr,
    const double* y_bohr,
    const double* z_bohr,
    const int* is_absorber,
    const double* ionicity,
    const int* charge_relaxation,
    const char* const* core_hole_labels,
    const double* r_mt_override,
    int xc_mode,
    double radius_overlapping,
    double hydrogen_radius_bohr,
    double alpha_xalpha,
    int* out_err);

void taris_free_muffintin(taris_mt_t* mt);

size_t taris_mt_n_atoms(const taris_mt_t* mt);
size_t taris_mt_n_prototypes(const taris_mt_t* mt);
int taris_mt_atom_to_proto(const taris_mt_t* mt, size_t atom_idx);
double taris_mt_v_cons_ry(const taris_mt_t* mt);
double taris_mt_rho_int(const taris_mt_t* mt);
double taris_mt_rs_int(const taris_mt_t* mt);
double taris_mt_ef_tr_ry(const taris_mt_t* mt);

int taris_mt_proto_z(const taris_mt_t* mt, size_t proto_idx);
double taris_mt_proto_r_mt(const taris_mt_t* mt, size_t proto_idx);
double taris_mt_proto_r_ws(const taris_mt_t* mt, size_t proto_idx);
size_t taris_mt_proto_nr(const taris_mt_t* mt, size_t proto_idx);
const double* taris_mt_proto_r_ptr(const taris_mt_t* mt, size_t proto_idx);
const double* taris_mt_proto_rho_rad_ptr(const taris_mt_t* mt, size_t proto_idx);
const double* taris_mt_proto_v_coul_ry_ptr(const taris_mt_t* mt, size_t proto_idx);

/**
 * Evaluate full complex optical potential V(r) = V_coul(r) + V_xc(r; E) (in Ry)
 * for prototype `proto_idx` at cluster kinetic energy `e_kin_ry` (relative to vacuum)
 * and extra constant broadening `gamma_ry >= 0` (out_im_mag_ry >= 0).
 */
int taris_mt_eval_proto_potential(
    const taris_mt_t* mt,
    size_t proto_idx,
    double e_kin_ry,
    double gamma_ry,
    double* out_v_re_ry,
    double* out_v_im_mag_ry,
    double* out_v0_re_ry,
    double* out_v0_im_mag_ry);

/* =========================================================================
 * Continuum Scattering & T-Matrices (v0.0.4: NR / SR / SO)
 * ========================================================================= */

typedef struct taris_tmat_s taris_tmat_t;

enum taris_relativity_e {
    TARIS_REL_NR = 0,
    TARIS_REL_SR = 1,
    TARIS_REL_SO = 2
};

enum taris_lmax_mode_e {
    TARIS_LMAX_TRUE_KE = 0,
    TARIS_LMAX_MAX_KE = 1,
    TARIS_LMAX_IMPOSED = 2
};

taris_tmat_t* taris_compute_tmatrix(
    const taris_mt_t* mt,
    size_t n_energies,
    const double* energies_ry,
    int rel_mode,
    int lmax_mode,
    int imposed_lmax,
    int max_tl,
    double tl_threshold,
    double gamma_ry,
    int* out_err);

void taris_free_tmatrix(taris_tmat_t* tm);

int taris_tmat_n_energies(const taris_tmat_t* tm);
int taris_tmat_n_prototypes(const taris_tmat_t* tm);
int taris_tmat_max_l_global(const taris_tmat_t* tm);
int taris_tmat_rel_mode(const taris_tmat_t* tm);
void taris_tmat_k_eff(const taris_tmat_t* tm, int energy_idx, double* out_re, double* out_im);
void taris_tmat_v0_ry(const taris_tmat_t* tm, int energy_idx, double* out_re, double* out_im);
int taris_tmat_entry_lmax(const taris_tmat_t* tm, int energy_idx, int proto_idx);

int taris_tmat_get_entry(
    const taris_tmat_t* tm,
    int energy_idx,
    int proto_idx,
    double* out_t_re,
    double* out_t_im,
    double* out_t_minus_re,
    double* out_t_minus_im,
    double* out_delta_re,
    double* out_delta_im);

/* =========================================================================
 * Radial E1 / E2 Transition Matrix Elements (v0.0.5)
 * ========================================================================= */

typedef struct taris_rad_s taris_rad_t;

enum taris_spectroscopy_e {
    TARIS_SPEC_PED = 0,
    TARIS_SPEC_XAS = 1,
    TARIS_SPEC_LEED = 2,
    TARIS_SPEC_AED = 3,
    TARIS_SPEC_EIG = 4
};

taris_rad_t* taris_compute_radial_integrals(
    const taris_mt_t* mt,
    const taris_tmat_t* tm,
    int absorber_proto_idx,
    const char* core_hole_label,
    int spectroscopy,
    int* out_err);

void taris_free_radial_integrals(taris_rad_t* rad);

int taris_rad_n_energies(const taris_rad_t* rad);
int taris_rad_n0(const taris_rad_t* rad);
int taris_rad_l0(const taris_rad_t* rad);

/* Retrieve E1 (length-2: l0-1, l0+1) and E2 (length-3: m2, 0, p2) canonical complex radial integrals
 * at energy `energy_idx`. Either both re/im pointers for a pair must be non-NULL or both NULL.
 */
int taris_rad_get_energy(
    const taris_rad_t* rad,
    int energy_idx,
    int so_branch,
    double* out_e1_re,
    double* out_e1_im,
    double* out_e2_re,
    double* out_e2_im);

/**
 * Solve Taris's production NR / SR / SO continuum radial equations on an arbitrary
 * logarithmic radial grid r_bohr[0..nr-1] with custom complex potential
 * V(r) = v_re_ry[i] - i * v_im_mag_ry[i] (Ry), matching at exact r_mt_bohr
 * against v0_re_ry - i * v0_im_mag_ry at total energy e_tot_ry (Ry).
 * Optionally, when bound_p != NULL and 0 <= rad_l_target <= lmax, also returns
 * the E1 dipole radial integral using Taris's 4th-order log-grid Gregory quadrature.
 */
int taris_solve_custom_continuum(
    size_t nr,
    const double* r_bohr,
    double r_mt_bohr,
    int z_cusp,
    const double* v_re_ry,
    const double* v_im_mag_ry,
    double e_tot_ry,
    double v0_re_ry,
    double v0_im_mag_ry,
    int rel_mode,
    int lmax,
    int rad_l_target,
    const double* bound_p,
    const double* bound_q,
    double* out_k_re,
    double* out_k_im,
    double* out_t_re,
    double* out_t_im,
    double* out_t_minus_re,
    double* out_t_minus_im,
    double* out_delta_re,
    double* out_delta_im,
    double* out_delta_minus_re,
    double* out_delta_minus_im,
    double* out_e1_re,
    double* out_e1_im);

/* =========================================================================
 * Consumer GPU (CUDA sm_86) Backend & Telemetry (v0.1.2)
 * ========================================================================= */

enum taris_backend_e {
    TARIS_BACKEND_CPU = 0,
    TARIS_BACKEND_GPU = 1,
    TARIS_BACKEND_AUTO = 2
};

enum taris_precision_e {
    TARIS_PREC_FP64 = 0,
    TARIS_PREC_FP32 = 1,
    TARIS_PREC_MIXED = 2,
    TARIS_PREC_TENSOR_FP16 = 3
};

typedef struct taris_telemetry_s {
    int backend_used;
    int precision_used;
    int promoted_l_count;
    double mt_gpu_ms;
    double cont_gpu_ms;
    double peak_vram_mb;
    double max_unitarity_err;
} taris_telemetry_t;

int taris_gpu_available(void);

int taris_gpu_device_info(
    char* out_name,
    size_t name_cap,
    int* out_sm_major,
    int* out_sm_minor,
    double* out_vram_mb);

taris_mt_t* taris_build_muffintin_ex(
    size_t n_atoms,
    const int* z,
    const double* x_bohr,
    const double* y_bohr,
    const double* z_bohr,
    const int* is_absorber,
    const double* ionicity,
    const int* charge_relaxation,
    const char* const* core_hole_labels,
    const double* r_mt_override,
    int xc_mode,
    double radius_overlapping,
    double hydrogen_radius_bohr,
    double alpha_xalpha,
    int backend,
    int precision,
    taris_telemetry_t* out_tel,
    int* out_err);

taris_tmat_t* taris_compute_tmatrix_ex(
    const taris_mt_t* mt,
    size_t n_energies,
    const double* energies_ry,
    int rel_mode,
    int lmax_mode,
    int imposed_lmax,
    int max_tl,
    double tl_threshold,
    double gamma_ry,
    int backend,
    int precision,
    taris_telemetry_t* out_tel,
    int* out_err);

/**
 * Compute cluster scattering t-matrices with optional empirical IMFP override
 * (`imfp_override_bohr` length `n_energies`; values <= 0 use native xc+gamma).
 */
taris_tmat_t* taris_compute_tmatrix_imfp(
    const taris_mt_t* mt,
    size_t n_energies,
    const double* energies_ry,
    int rel_mode,
    int lmax_mode,
    int imposed_lmax,
    int max_tl,
    double tl_threshold,
    double gamma_ry,
    const double* imfp_override_bohr,
    int backend,
    int precision,
    taris_telemetry_t* out_tel,
    int* out_err);

/* =========================================================================
 * Extended v0.1.4 ABI: Per-Site Overlaps, MT Modes, Prototype Control,
 * Rigid V0 Shift, Real-Phase Truncation, and GPU Promotion Threshold
 * ========================================================================= */

enum taris_mt_mode_e {
    TARIS_MT_NORMAN = 0,
    TARIS_MT_TOUCHING = 1,
    TARIS_MT_AFOLP = 2,
    TARIS_MT_NORMAN_CHARGE = 3
};

taris_mt_t* taris_build_muffintin_v2(
    size_t n_atoms,
    const int* z,
    const double* x_bohr,
    const double* y_bohr,
    const double* z_bohr,
    const int* is_absorber,
    const double* ionicity,
    const int* charge_relaxation,
    const char* const* core_hole_labels,
    const double* core_hole_fraction,
    const double* r_mt_override,
    const double* overlap_override,
    int xc_mode,
    int mt_mode,
    double radius_overlapping,
    double hydrogen_radius_bohr,
    double alpha_xalpha,
    int use_prototypes,
    double proto_tol_bohr,
    int backend,
    int precision,
    taris_telemetry_t* out_tel,
    int* out_err);

taris_tmat_t* taris_compute_tmatrix_v2(
    const taris_mt_t* mt,
    size_t n_energies,
    const double* energies_ry,
    int rel_mode,
    int lmax_mode,
    int imposed_lmax,
    int max_tl,
    double tl_threshold,
    double gamma_ry,
    const double* imfp_override_bohr,
    double v0_shift_ry,
    int real_phases_only,
    int l_promote_cutoff,
    int backend,
    int precision,
    taris_telemetry_t* out_tel,
    int* out_err);

/* =========================================================================
 * Bulk Contiguous Getters (additive, v0.1.4 ABI compatible)
 * ========================================================================= */

/**
 * Return the sum of radial grid lengths across all muffin-tin prototypes.
 */
size_t taris_mt_total_proto_nr(const taris_mt_t* mt);

/**
 * Bulk-unpack muffin-tin site mapping and prototype metadata/arrays in one call.
 * Any output pointer may be NULL to skip writing it.
 *   out_atom_to_proto : length n_atoms
 *   out_proto_z       : length n_prototypes
 *   out_proto_r_mt    : length n_prototypes
 *   out_proto_r_ws    : length n_prototypes
 *   out_proto_nr      : length n_prototypes
 *   out_proto_offsets : length n_prototypes + 1 (CSR offsets into packed arrays)
 *   out_r_bohr        : length taris_mt_total_proto_nr(mt)
 *   out_rho_rad       : length taris_mt_total_proto_nr(mt)
 *   out_v_coul_ry     : length taris_mt_total_proto_nr(mt)
 * Returns 0 on success, non-zero on invalid handle.
 */
int taris_mt_unpack_bulk(
    const taris_mt_t* mt,
    int64_t* out_atom_to_proto,
    int* out_proto_z,
    double* out_proto_r_mt,
    double* out_proto_r_ws,
    size_t* out_proto_nr,
    size_t* out_proto_offsets,
    double* out_r_bohr,
    double* out_rho_rad,
    double* out_v_coul_ry);

/**
 * Bulk-unpack t-matrix metadata and scattering channels for all (energy, proto)
 * entries in a single call. Any output pointer may be NULL to skip writing it.
 *   stride                 : row stride per (ie, ip) entry; must be >= max_l_global + 1
 *                            whenever any channel output pointer is non-NULL
 *   out_k_eff_re/im        : length n_energies
 *   out_v0_re/im           : length n_energies
 *   out_lmax_used          : length n_energies * n_prototypes (row-major [ie * n_p + ip])
 *   out_t_re/im            : length n_energies * n_prototypes * stride
 *   out_t_minus_re/im      : length n_energies * n_prototypes * stride
 *   out_delta_re/im        : length n_energies * n_prototypes * stride
 *   out_delta_minus_re/im  : length n_energies * n_prototypes * stride
 * Unused slots l in [lmax_used + 1, stride) are zero-filled.
 * Returns 0 on success, non-zero on invalid handle or insufficient stride.
 */
int taris_tmatrix_unpack_bulk(
    const taris_tmat_t* tm,
    int stride,
    double* out_k_eff_re,
    double* out_k_eff_im,
    double* out_v0_re,
    double* out_v0_im,
    int* out_lmax_used,
    double* out_t_re,
    double* out_t_im,
    double* out_t_minus_re,
    double* out_t_minus_im,
    double* out_delta_re,
    double* out_delta_im,
    double* out_delta_minus_re,
    double* out_delta_minus_im);

/**
 * Read-only CUDA device view over a t-matrix handle (handle-owned SoA slab).
 * Complex arrays are stored as interleaved complex128 (double2 / cuDoubleComplex):
 *   d_k_eff       : [n_energies] complex128 (Bohr^-1, canonical exp(+i*k*r))
 *   d_t_plus      : [n_energies * n_prototypes * stride] complex128
 *   d_t_minus     : [n_energies * n_prototypes * stride] complex128
 *   d_delta_plus  : [n_energies * n_prototypes * stride] complex128
 *   d_delta_minus : [n_energies * n_prototypes * stride] complex128
 *   d_lmax_used   : [n_energies * n_prototypes] int32
 *   d_atom_to_proto : [n_atoms] int32 (may be NULL if n_atoms == 0)
 * All pointers remain valid until taris_free_tmatrix(tm) is called.
 */
typedef struct taris_tmat_device_view_s {
    int n_energies;
    int n_prototypes;
    int n_atoms;
    int stride;
    int device_id;
    const double* d_k_eff;
    const double* d_t_plus;
    const double* d_t_minus;
    const double* d_delta_plus;
    const double* d_delta_minus;
    const int* d_lmax_used;
    const int* d_atom_to_proto;
} taris_tmat_device_view_t;

/**
 * Lazily materialize and return handle-owned CUDA device pointers for zero-copy
 * libtaris -> downstream CUDA solver handoff. Idempotent on repeated calls.
 * Error codes:
 *   0  : success
 *   1  : invalid handle or NULL out_view
 *   90 : CUDA backend disabled or no GPU available
 *   91 : CUDA allocation or transfer failure
 */
int taris_tmatrix_get_device_ptrs(
    const taris_tmat_t* tm,
    taris_tmat_device_view_t* out_view);

/* =========================================================================
 * Many-Pole GW (MPSE), Optical ELF & Self-Energy API (additive, v0.2.0)
 * All quantities in the C23 ABI use strictly atomic units (Ry, Bohr).
 * taris_mt_t remains strictly immutable and thread-safe.
 * ========================================================================= */

typedef struct taris_poles_s taris_poles_t;

enum taris_dispersion_e {
    TARIS_DISP_LUNDQVIST = 0,
    TARIS_DISP_QUADRATIC = 1,
    TARIS_DISP_PENN_SPA = 2,
    TARIS_DISP_PENN_FPA = 3
};

enum taris_mpse_scaling_e {
    TARIS_MPSE_SCALE_KAS_SHIFT = 0,
    TARIS_MPSE_SCALE_UNIFORM = 1
};

enum taris_mpse_eval_e {
    TARIS_MPSE_EVAL_CHEB = 0,
    TARIS_MPSE_EVAL_ANALYTIC = 1
};

enum taris_elf_fit_e {
    TARIS_ELF_FIT_KAS_EQUAL_AREA = 0,
    TARIS_ELF_FIT_NNLS_LORENTZ = 1
};

typedef struct taris_mpse_config_s {
    size_t struct_size;            /* sizeof(taris_mpse_config_t) */
    int dispersion_mode;           /* enum taris_dispersion_e */
    int scaling_mode;              /* enum taris_mpse_scaling_e */
    int eval_mode;                 /* enum taris_mpse_eval_e */
    int onshell_dyson;             /* 0 = on-shell k(E), 1 = self-consistent Dyson */
    double rs_empty_cutoff_bohr;   /* dilute cutoff radius (default 30.0 Bohr) */
    double cheb_tol_ry;            /* adaptive 1D Chebyshev target tol (default 1e-12) */
    double atomic_density_bohr3;   /* <= 0 means auto (Voronoi / STP table) */
} taris_mpse_config_t;

void taris_mpse_config_default(taris_mpse_config_t* out_cfg);

typedef struct taris_poles_diagnostics_s {
    size_t n_poles;
    double omega_p_ref_ry;
    double rs_ref_bohr;
    double gap_ry;
    double f_sum_ratio;
    double kk_ps_sum;
    double bethe_mean_exc_ry;
    double elf_l2_rel_err;
} taris_poles_diagnostics_t;

typedef struct taris_tmat_options_s {
    size_t struct_size;            /* sizeof(taris_tmat_options_t) */
    int rel_mode;
    int lmax_mode;
    int imposed_lmax;
    int max_tl;
    double tl_threshold;
    double gamma_ry;
    double v0_shift_ry;
    const double* imfp_override_bohr; /* nullable, length n_energies */
    int real_phases_only;
    int l_promote_cutoff;
    int backend;
    int precision;
    const taris_poles_t* poles_override;      /* nullable */
    const taris_mpse_config_t* mpse_override; /* nullable */
} taris_tmat_options_t;

void taris_tmat_options_default(taris_tmat_options_t* out_opt);

taris_poles_t* taris_poles_create(
    size_t n_poles,
    const double* omega_ry,
    const double* gamma_ry,
    const double* weight,
    double omega_p_ref_ry,
    double gap_ry,
    int* out_err);

taris_poles_t* taris_poles_fit_elf(
    size_t n_grid,
    const double* omega_ry,
    const double* elf,
    double omega_p_ref_ry,
    double gap_ry,
    size_t n_poles,
    int fit_method,
    int broaden_poles,
    double min_gamma_ry,
    int enforce_fsum,
    taris_poles_diagnostics_t* out_diag,
    int* out_err);

taris_poles_t* taris_poles_auto_from_mt(
    const taris_mt_t* mt,
    double atomic_density_bohr3,
    double gap_ry,
    size_t n_poles,
    taris_poles_diagnostics_t* out_diag,
    int* out_err);

void taris_poles_free(taris_poles_t* poles);

int taris_poles_get_diagnostics(
    const taris_poles_t* poles,
    taris_poles_diagnostics_t* out_diag);

int taris_poles_unpack(
    const taris_poles_t* poles,
    size_t max_n,
    double* out_omega_ry,
    double* out_gamma_ry,
    double* out_weight,
    double* out_omega_p_ref_ry,
    double* out_gap_ry);

int taris_se_eval_batch(
    const taris_poles_t* poles,
    const taris_mpse_config_t* cfg,
    double rs_bohr,
    double v_cons_ry,
    double ef_tr_ry,
    double v0_shift_ry,
    int rel_mode,
    size_t n_energies,
    const double* energies_ry,
    double* out_re_sigma_ry,
    double* out_im_sigma_mag_ry,
    double* out_lambda_bohr,
    double* out_k_tilde_re_bohr,
    double* out_k_tilde_im_bohr,
    double* out_v0_snell_ry,
    double* out_z_qp,
    double* out_pole_re_ry,
    double* out_pole_im_mag_ry);

int taris_se_eval_offshell_ry(
    const taris_poles_t* poles,
    const taris_mpse_config_t* cfg,
    double rs_bohr,
    double k_bohr,
    size_t n_energies,
    const double* e_tot_ry,
    double* out_re_sigma_ry,
    double* out_im_sigma_mag_ry);

int taris_mt_query_self_energy(
    const taris_mt_t* mt,
    const taris_poles_t* poles_override,
    const taris_mpse_config_t* mpse_override,
    int rel_mode,
    double gamma_ry,
    double v0_shift_ry,
    size_t n_energies,
    const double* energies_ry,
    double* out_re_sigma_ry,
    double* out_im_sigma_mag_ry,
    double* out_lambda_bohr,
    double* out_k_tilde_re_bohr,
    double* out_k_tilde_im_bohr,
    double* out_v0_snell_ry,
    double* out_z_qp,
    double* out_pole_re_ry,
    double* out_pole_im_mag_ry);

int taris_mt_eval_proto_potential_v2(
    const taris_mt_t* mt,
    size_t proto_idx,
    double e_kin_ry,
    double gamma_ry,
    const taris_poles_t* poles_override,
    const taris_mpse_config_t* mpse_override,
    double* out_v_re_ry,
    double* out_v_im_mag_ry,
    double* out_v0_re_ry,
    double* out_v0_im_mag_ry);

taris_tmat_t* taris_compute_tmatrix_v3(
    const taris_mt_t* mt,
    size_t n_energies,
    const double* energies_ry,
    const taris_tmat_options_t* opts,
    taris_telemetry_t* out_tel,
    int* out_err);

#ifdef __cplusplus
}
#endif

#endif /* TARIS_TARIS_H */
