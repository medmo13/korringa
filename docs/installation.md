# Installation

## Requirements

| Component | Requirement | Notes |
|---|---|---|
| **Python** | `>= 3.11` with `numpy >= 2.0` | Runtime core uses strictly Python stdlib + NumPy; `matplotlib >= 3.8` and `ase >= 3.22` are optional extras |
| **C++ Toolchain** | C++20 compiler (`g++` or `clang++`), CMake `>= 3.24` | OpenMP, BLAS, and LAPACK required |
| **Python Bindings** | `nanobind >= 2.0` (optional) | Canonical binding when found (`ENABLE_NANOBIND=ON`); automatically falls back to `src/python/pybind_capi.cpp` if disabled or absent |
| **GPU Backend** | NVIDIA CUDA Toolkit (optional) | Controlled via `-DENABLE_CUDA=AUTO|ON|OFF`; CPU-only builds have zero CUDA linkage |

## Building with CMake Presets (Recommended)

`korringa` ships three standard presets in `CMakePresets.json`:

=== "CPU Release (Zero-CUDA)"

    ```bash
    cmake --preset cpu-release -G Ninja
    cmake --build --preset cpu-release -j
    ctest --preset cpu-release --output-on-failure
    ```

=== "CPU ASan + UBSan"

    ```bash
    cmake --preset cpu-asan-ubsan -G Ninja
    cmake --build --preset cpu-asan-ubsan --target test_oracles -j
    ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
    UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
    ctest --preset cpu-asan-ubsan --output-on-failure
    ```

=== "CUDA Release"

    ```bash
    cmake --preset cuda-release -G Ninja
    cmake --build --preset cuda-release -j
    ctest --preset cuda-release --output-on-failure
    ```

To run the Python package directly from the source tree after building a preset, copy or link the compiled `_korringa*.so` into `python/korringa/` (or install via `pip`).

!!! tip "Selecting the Active Python Environment (`-DPython_EXECUTABLE`)"
    When multiple Python installations, virtualenvs, or Conda environments exist on your system, pass `-DPython_EXECUTABLE="$(which python3)"` explicitly at configure time so CMake's `find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)` resolves the exact interpreter and NumPy headers you intend to run:

    ```bash
    cmake --preset cpu-release -G Ninja -DPython_EXECUTABLE="$(which python3)"
    ```

## Portable `Makefile` Fallback

When CMake or Ninja is unavailable, the root `Makefile` parses `VERSION` dynamically from `CMakeLists.txt` and locates Python/NumPy include paths via `python3-config` and `numpy.get_include()`:

```bash
make ENABLE_CUDA=0            # CPU-only build (zero CUDA linkage)
make ENABLE_CUDA=1            # CUDA-enabled build
make test-oracles             # Build and execute standalone C++ test_oracles
```

Override `CXX`, `PYTHON`, or `CUDA_ARCH` as needed (for example, `make ENABLE_CUDA=0 PYTHON=python3.12`).

## Python Package Installation

Install into the active Python environment using `scikit-build-core`:

```bash
pip install .
# Or for editable development with optional plotting/ASE extras:
pip install --no-build-isolation -e ".[plot,ase]"
```

The `pyproject.toml` build passes `-DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=AUTO` to CMake by default. Force a CPU-only pip build with:

```bash
CMAKE_ARGS="-DENABLE_CUDA=OFF" pip install .
```
