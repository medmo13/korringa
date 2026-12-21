#ifndef TARIS_GPU_HPP
#define TARIS_GPU_HPP

#include "taris/atomic.hpp"
#include "taris/continuum.hpp"
#include "taris/muffintin.hpp"
#include "taris/taris.h"

#include <string>
#include <vector>

namespace taris::gpu {

enum class Backend : int {
    Cpu = 0,
    Gpu = 1,
    Auto = 2,
};

enum class Precision : int {
    Fp64 = 0,
    Fp32 = 1,
    Mixed = 2,
    TensorFp16 = 3,
};

struct GpuTelemetry {
    int backend_used = 0;       /* 0 = CPU, 1 = GPU */
    int precision_used = 0;     /* 0 = FP64, 1 = FP32, 2 = Mixed, 3 = Tensor-FP16 */
    int promoted_l_count = 0;   /* Channels promoted from FP32 to FP64 */
    double mt_gpu_ms = 0.0;
    double cont_gpu_ms = 0.0;
    double peak_vram_mb = 0.0;
    double max_unitarity_err = 0.0;
};

bool is_available();

bool get_device_info(
    std::string& name,
    int& sm_major,
    int& sm_minor,
    double& vram_mb);

int lowdin_superpose_gpu(
    const std::vector<atomic::AtomSolution>& species_atoms,
    const std::vector<int>& site_species,
    const std::vector<int>& proto_rep_site,
    const std::vector<std::vector<double>>& dist,
    int precision,
    std::vector<mt::PrototypePotential>& prototypes,
    GpuTelemetry* tel);

int compute_tmatrix_gpu(
    const mt::MuffinTinModel& mt,
    const std::vector<double>& energies_ry,
    const cont::ContinuumOptions& opt,
    int precision,
    cont::TMatrixSolution& out_sol,
    GpuTelemetry* tel);

struct TMatrixDeviceCache;

int get_tmatrix_device_ptrs(
    const cont::TMatrixSolution& sol,
    TMatrixDeviceCache*& cache,
    taris_tmat_device_view_t* out_view);

void free_tmatrix_device_cache(TMatrixDeviceCache*& cache);

}  // namespace taris::gpu

#endif /* TARIS_GPU_HPP */
