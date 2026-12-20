#pragma once

/**
 * @file adjoint.hpp
 * @brief Exact implicit-differentiation (adjoint) atomic-position gradients for
 *        multiple-scattering photoelectron diffraction (PED).
 *
 * Given the forward system A(R) C = C^0 with A(R) = I - T G^0(R) and objective
 * L({I_d(R)}):
 *   - If target_intensity is empty:
 *       L = sum_d I_d
 *   - If target_intensity is non-empty:
 *       L = 0.5 * sum_d w_d * (I_d - target_d)^2
 *     (uniform w_d = 1.0 when weights is empty)
 *
 * The exact gradient with respect to atomic Cartesian coordinates R_a (A) is
 * obtained by solving a single adjoint system A(R)^T lambda = g_C (where g_C
 * is the Wirtinger derivative dL/dC) and contracting against dG^0/dR_a plus
 * the explicit far-field phase derivative dP/dR_a.
 *
 * Zero CUDA headers are included here.
 */

#include "korringa/potential.hpp"
#include "korringa/propagator.hpp"
#include "korringa/solver.hpp"
#include "korringa/types.hpp"

#include <array>
#include <vector>

namespace korringa {

/// Result of an exact forward + adjoint position-gradient evaluation at one energy.
struct AdjointGradResult {
    std::vector<double> grad_R;           // [3 * n_atoms]: dL / d(x_a, y_a, z_a) in units of [L] / A
    std::vector<double> intensity;        // [n_angles]: total PED intensity I_d
    std::vector<double> intensity_direct; // [n_angles]: direct-wave intensity I_{0,d}
    std::vector<double> chi;              // [n_angles]: modulation (I_d - I_{0,d}) / I_{0,d}
    double loss = 0.0;                    // Objective scalar L
    StageTimings timings;
};

/// Result of an exact forward + adjoint scalar-parameter gradient evaluation at one energy.
struct AdjointParamGradResult {
    double loss = 0.0;
    double grad_V0 = 0.0;
    double grad_imfp = 0.0;
    double grad_u2 = 0.0;
    double grad_s02 = 0.0;
    std::vector<double> intensity;
    std::vector<double> intensity_direct;
    StageTimings timings;
};

/**
 * @brief Computes exact implicit-differentiation gradients dL/dR_a for all atoms
 *        in cluster at a single kinetic energy index.
 *
 * @param cluster              Atomic cluster geometry, species, emitter, and V0.
 * @param init_state           Core-level / multi-emitter / LCAO initial state.
 * @param tmat                 Precomputed T-matrix table containing energy_idx.
 * @param energy_idx           Index into tmat.energies_ext_eV.
 * @param grid                 Detector emission angles (theta_ext_deg, phi_ext_deg).
 * @param solver_cfg           Linear solver configuration for forward and adjoint solves.
 * @param prop_cfg             Propagator configuration (RTR / pruning / taper / CDW).
 * @param post_cfg             Polarization, barrier, softplus z_surf, cone blur, and DW options.
 * @param target_intensity     Optional target spectrum [n_angles]; empty => L = sum_d I_d.
 * @param weights              Optional nonnegative weights [n_angles] for least-squares L;
 *                             empty => uniform weight 1.0 when target_intensity is non-empty.
 * @param dft                  Optional 3D/planar DFT grid data for SmoothDFT barrier & V_step guard.
 * @param custom_dL_dI         Optional custom outer derivative dL/dI_out [n_angles]; overrides
 *                             built-in loss derivative when non-empty.
 * @param domain_rotations     Optional 3x3 orthogonal domain rotation/mirror matrices.
 * @param domain_average_after If true and domain_rotations is non-empty, applies domain averaging
 *                             after cone smoothing and pulls back via apply_symmetry_domain_average_adjoint.
 */
AdjointGradResult compute_adjoint_position_gradients(
    const ClusterSpec& cluster,
    const InitialStateSpec& init_state,
    const TMatrixTable& tmat,
    int energy_idx,
    const DetectorGrid& grid,
    const SolverConfig& solver_cfg,
    const PropagatorConfig& prop_cfg,
    const PostConfig& post_cfg,
    const std::vector<double>& target_intensity = {},
    const std::vector<double>& weights = {},
    const DftGridData* dft = nullptr,
    const std::vector<double>& custom_dL_dI = {},
    const std::vector<std::array<double, 9>>& domain_rotations = {},
    bool domain_average_after = false);

/**
 * @brief Computes exact implicit-differentiation scalar parameter gradients
 *        (dL/dV0_eV, dL/dimfp_A, dL/du2_3d_A2, dL/ds02) at a single kinetic energy index.
 */
AdjointParamGradResult compute_parameter_gradients(
    const ClusterSpec& cluster,
    const InitialStateSpec& init_state,
    const TMatrixTable& tmat,
    int energy_idx,
    const DetectorGrid& grid,
    const SolverConfig& solver_cfg,
    const PropagatorConfig& prop_cfg,
    const PostConfig& post_cfg,
    const std::vector<double>& target_intensity = {},
    const std::vector<double>& weights = {},
    const DftGridData* dft = nullptr,
    const std::vector<double>& custom_dL_dI = {});

} // namespace korringa
