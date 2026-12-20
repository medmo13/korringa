## Summary

Describe the physical, numerical, or API change in this pull request.

## Verification Checklist

- [ ] `cmake --preset cpu-release -G Ninja && cmake --build --preset cpu-release -j` succeeds without new warnings (`-Wall -Wextra -Wpedantic`)
- [ ] `ctest --preset cpu-release --output-on-failure` passes (`test_oracles`)
- [ ] `cmake --preset cpu-asan-ubsan -G Ninja && cmake --build --preset cpu-asan-ubsan --target test_oracles -j && ctest --preset cpu-asan-ubsan --output-on-failure` passes cleanly
- [ ] `PYTHONPATH=python pytest -v tests/test_metrics.py tests/test_korringa.py tests/test_all_solvers.py tests/test_taris_korringa_e2e.py tests/test_v014_hardening.py tests/test_v015_gpu_dwr.py tests/test_v016_symmetry_cbs.py` passes
- [ ] CPU build shows zero CUDA linkage via `ldd` (`libcudart|libcublas|libcusolver`)
- [ ] `korringa` core remains strictly MIT-licensed and NumPy-only at import (`zero` mandatory `scipy`/`ase`/`taris` imports)
- [ ] Relevant documentation in `docs/` updated if public APIs, solvers, or physics options changed
