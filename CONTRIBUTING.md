# Contributing to korringa

Thank you for your interest in contributing to **korringa**.

## Licensing & Dependency Boundaries

- **MIT License:** By contributing to `korringa`, you agree that your contributions are licensed under the **MIT License** ([LICENSE](LICENSE)).
- **License Isolation (Zero GPL Mixing):** `korringa` core C++20, CUDA, and Python code must remain strictly MIT-compatible. Never copy or link GPL-licensed source code (such as `Taris` `GPL-3.0-or-later` internals) into `korringa`. Runtime interoperability with `Taris` is strictly optional, duck-typed, and lazy (`korringa.from_taris()`, `Cluster.from_taris()`, or `taris.korringa_bundle/v1` `.npz` files).
- **Minimal Runtime Dependencies:** `import korringa` must require only Python `>= 3.11` stdlib and `numpy >= 2.0`. Optional helpers (`matplotlib`, `ase`, `scipy`) must be imported lazily inside the functions that use them.

## Development Setup

```bash
git clone https://github.com/medmo13/korringa.git
cd korringa
cmake --preset cpu-release -G Ninja
cmake --build --preset cpu-release -j
```

For CUDA builds (requires NVIDIA CUDA Toolkit):

```bash
cmake --preset cuda-release -G Ninja
cmake --build --preset cuda-release -j
```

## Code Style & Static Analysis

- **Formatting:** C++20 headers and sources follow [`.clang-format`](.clang-format) (LLVM-based, 4-space indent, 100-column limit, attach braces).
- **Linting:** Run [`.clang-tidy`](.clang-tidy) checks on modified C++ files and keep `-Wall -Wextra -Wpedantic` warning-free.
- **Floating-Point Discipline:** Keep `-fno-fast-math -fno-finite-math-only -fno-associative-math` intact; never silently mask `NaN`/`Inf` values or subnormal RHS norms.

## Verification Before Submitting a Pull Request

1. **Zero-CUDA CPU Release Oracles (`ENABLE_CUDA=OFF`):**
   ```bash
   cmake --preset cpu-release -G Ninja
   cmake --build --preset cpu-release -j
   ctest --preset cpu-release --output-on-failure
   ldd build/cpu-release/test_oracles | grep -E 'libcudart|libcublas|libcusolver' && echo "ERROR: CUDA linked" || echo "OK: 0 CUDA linkage"
   ```
2. **Address & Undefined-Behavior Sanitizers (`ASan + UBSan`):**
   ```bash
   cmake --preset cpu-asan-ubsan -G Ninja
   cmake --build --preset cpu-asan-ubsan --target test_oracles -j
   ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
   UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
   ctest --preset cpu-asan-ubsan --output-on-failure
   ```
3. **Python Test Suite:**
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
4. **Documentation:** Update the corresponding guides under `docs/` if you add or modify solvers, physics options, or public Python/CLI APIs.
