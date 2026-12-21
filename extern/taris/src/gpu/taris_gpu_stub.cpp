#include "taris/gpu.hpp"

namespace taris::gpu {

bool is_available() {
    return false;
}

bool get_device_info(
    std::string& name,
    int& sm_major,
    int& sm_minor,
    double& vram_mb) {
    name.clear();
    sm_major = 0;
    sm_minor = 0;
    vram_mb = 0.0;
    return false;
}

int lowdin_superpose_gpu(
    const std::vector<atomic::AtomSolution>&,
    const std::vector<int>&,
    const std::vector<int>&,
    const std::vector<std::vector<double>>&,
    int,
    std::vector<mt::PrototypePotential>&,
    GpuTelemetry*) {
    return 90; /* CUDA backend disabled / unavailable */
}

int compute_tmatrix_gpu(
    const mt::MuffinTinModel&,
    const std::vector<double>&,
    const cont::ContinuumOptions&,
    int,
    cont::TMatrixSolution&,
    GpuTelemetry*) {
    return 90; /* CUDA backend disabled / unavailable */
}

struct TMatrixDeviceCache {};

int get_tmatrix_device_ptrs(
    const cont::TMatrixSolution&,
    TMatrixDeviceCache*&,
    taris_tmat_device_view_t* out_view) {
    if (out_view) {
        *out_view = taris_tmat_device_view_t{};
    }
    return 90; /* CUDA backend disabled / unavailable */
}

void free_tmatrix_device_cache(TMatrixDeviceCache*& cache) {
    cache = nullptr;
}

}  // namespace taris::gpu
