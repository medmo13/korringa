# GPU Acceleration & Precision Modes

## Optional CUDA Architecture (`ENABLE_CUDA`)

`korringa` isolates CUDA completely from its core headers and CPU kernels:

- All headers in `include/korringa/` and sources in `src/core/` contain **zero** CUDA headers (`<cuda_runtime.h>`, `<cublas_v2.h>`, `<cusolverDn.h>`).
- When configured with `ENABLE_CUDA=OFF` (`cmake --preset cpu-release` or `make ENABLE_CUDA=0`), `korringa` builds strictly with C++20 + OpenMP + BLAS/LAPACK and **zero** CUDA shared-library linkage.
- When configured with `ENABLE_CUDA=ON` (or `AUTO` with `nvcc` present), `src/cuda/cuda_backend.cu` compiles separately and registers device entry points into `CudaBackendOps` via `register_cuda_backend()` at DSO load time.

Verify zero CUDA linkage on any CPU build with `ldd`:

```bash
ldd build/cpu-release/test_oracles | grep -E 'libcudart|libcublas|libcusolver'
ldd python/korringa/_korringa*.so | grep -E 'libcudart|libcublas|libcusolver'
```

Both commands should produce no output.

## Live VRAM Budget (`B_vram`) & Admission Gating

Before allocating dense device matrices or workspace arenas, `korringa` queries live free VRAM via `cudaMemGetInfo` and computes the safe admission budget (`include/korringa/cuda_backend.hpp`):

$$B_{\mathrm{vram}} = \max\!\left(0,\; \frac{\text{free\_bytes} - R_{\mathrm{res}}}{1.15}\right),$$

where $R_{\mathrm{res}}$ defaults to $256\;\mathrm{MiB}$ and can be overridden via the `KORRINGA_VRAM_RESERVE_MIB` environment variable. Direct solvers (`SymLDL`, `DenseLU_FP16`, `DenseLU`) exceeding $B_{\mathrm{vram}}$ fall back safely without triggering device OOM errors.

## Workspace Memory Pool (`KORRINGA_USE_MEMORY_POOL` & `trim_workspace_pool()`)

- **Persistent Pool:** `CudaWorkspacePool` reuses staging buffers, cuBLAS/cuSOLVER handles, and precomputed Wigner tables across repeated calls so fixed-shape and varying-shape scans run with zero VRAM drift.
- **Disabling the Pool:** Disable at compile time with `-DKORRINGA_USE_MEMORY_POOL=OFF` (useful under sanitizers/profilers) or at runtime by setting `KORRINGA_USE_MEMORY_POOL=0` (or `OFF`, `FALSE`, `NO`).
- **Explicit Reclamation:** Call `korringa.trim_workspace_pool()` in Python (safe no-op on CPU-only builds) to release cached device and pinned-host workspace slabs immediately, and inspect live memory with `korringa.gpu_info()` or `korringa.backend_info()`.

## Precision Modes

`SolverConfig.precision`, `PropagatorConfig.precision`, and `FmmConfig.precision` map directly to `korringa::PrecisionMode` (`include/korringa/types.hpp` and `python/korringa/config.py`):

| Token (Aliases) | `PrecisionMode` | Behavior |
|---|---|---|
| `"fp64"` (`"f64"`, `"double"`, `"64"`) | `FP64` | Full IEEE-754 double precision across propagators, Krylov orthogonalization, and direct solves |
| `"fp32"` (`"f32"`, `"float"`, `"32"`) | `FP32` | Single precision for propagator matvecs and dense LU |
| `"mixed"` (`"mixed_fp32_fp64"`, `"fp32_fp64"`) | `MixedFP32_FP64` | Default mode: `FP32` inner matvecs/preconditioners paired with `FP64` outer residuals, CGS2 orthogonalization, and iterative refinement |
| `"fp16"` (`"fp16_fp64"`) | `FP16_FP64` | Half-precision GPU `half2` matrix storage (`DenseLU_FP16` with FP32 panel LU, FP16 Tensor-Core trailing updates, and FP64 iterative refinement); falls back cleanly to `FP32` + IR (`fallback_reason = "no_cpu_fp16_lu"`) on CPU |

For `DenseLU_FP16` specifically, set `SolverConfig(method="dense_lu_fp16", precision="fp16", fp16_refine=True)` (on CPU-only runs, `SimulationResult.fallback_reason` transparently reports `"no_cpu_fp16_lu"`).
