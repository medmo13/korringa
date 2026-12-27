cmake_minimum_required(VERSION 3.24)
project(korringa VERSION 0.5.0 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(ENABLE_NANOBIND "Use nanobind for Python bindings when found (opt-in; pybind_capi is canonical for dict-based Python API)" OFF)
option(KORRINGA_USE_MEMORY_POOL "Enable persistent CUDA workspace memory pool" ON)
option(KORRINGA_BUNDLE_TARIS "Build bundled Taris v0.2.0 potential/T-matrix engine" ON)
set(ENABLE_CUDA "AUTO" CACHE STRING "Enable CUDA GPU backend: AUTO, ON, or OFF")
set_property(CACHE ENABLE_CUDA PROPERTY STRINGS "AUTO" "ON" "OFF")

set(KORRINGA_ABI_SOVERSION 0)
configure_file(
    include/korringa/version.h.in
    ${CMAKE_CURRENT_BINARY_DIR}/generated/include/korringa/version.h
    @ONLY
)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

include(CTest)

find_package(OpenMP REQUIRED)
find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)
find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)

set(KORRINGA_CORE_SOURCES
    src/core/math_special.cpp
    src/core/threading_blas.cpp
    src/core/potential.cpp
    src/core/propagator.cpp
    src/core/fmm.cpp
    src/core/solver.cpp
    src/core/solvers_sym.cpp
    src/core/solvers_krylov_ext.cpp
    src/core/solvers_series_ext.cpp
    src/core/adjoint.cpp
    src/core/post.cpp
)

add_library(korringa_core STATIC ${KORRINGA_CORE_SOURCES})
set_target_properties(korringa_core PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
target_include_directories(korringa_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_BINARY_DIR}/generated/include
)
target_compile_definitions(korringa_core
    PUBLIC
        KORRINGA_VERSION="${PROJECT_VERSION}"
    PRIVATE
        KORRINGA_USE_MEMORY_POOL=$<BOOL:${KORRINGA_USE_MEMORY_POOL}>
)
target_compile_options(korringa_core PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -fno-fast-math -fno-finite-math-only -fno-associative-math>
)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    target_compile_options(korringa_core PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-msse4.2>
    )
endif()
target_link_libraries(korringa_core PUBLIC
    ${BLAS_LIBRARIES}
    ${LAPACK_LIBRARIES}
    OpenMP::OpenMP_CXX
    ${CMAKE_DL_LIBS}
)

set(KORRINGA_USE_CUDA OFF)
if(ENABLE_CUDA STREQUAL "ON")
    set(KORRINGA_USE_CUDA ON)
elseif(ENABLE_CUDA STREQUAL "AUTO")
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/cuda_backend.cu")
        set(KORRINGA_USE_CUDA ON)
    endif()
elseif(NOT ENABLE_CUDA STREQUAL "OFF")
    message(FATAL_ERROR "Invalid ENABLE_CUDA='${ENABLE_CUDA}'; expected AUTO, ON, or OFF")
endif()

if(KORRINGA_USE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit REQUIRED)
    add_library(korringa_cuda OBJECT src/cuda/cuda_backend.cu)
    target_include_directories(korringa_cuda PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_BINARY_DIR}/generated/include
    )
    target_compile_definitions(korringa_cuda PRIVATE
        KORRINGA_HAS_CUDA=1
        KORRINGA_VERSION="${PROJECT_VERSION}"
        KORRINGA_USE_MEMORY_POOL=$<BOOL:${KORRINGA_USE_MEMORY_POOL}>
    )
    target_compile_options(korringa_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-fopenmp,-fPIC,-fvisibility=hidden,-fvisibility-inlines-hidden,-fno-fast-math,-fno-finite-math-only,-fno-associative-math>
    )
    set_target_properties(korringa_cuda PROPERTIES
        CUDA_ARCHITECTURES ${CMAKE_CUDA_ARCHITECTURES}
        CUDA_VISIBILITY_PRESET hidden
        CXX_VISIBILITY_PRESET hidden
    )
endif()

# Bundled Taris v0.2.0 (GPL-3.0-or-later) relativistic atomic/MPSE/T-matrix engine.
# Built alongside korringa in a single CMake invocation (CPU-only when ENABLE_CUDA=OFF).
option(KORRINGA_ENABLE_SANITIZERS "Propagate ASan+UBSan flags to bundled libraries" OFF)
if(KORRINGA_BUNDLE_TARIS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/extern/taris/CMakeLists.txt")
    set(TARIS_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(TARIS_ENABLE_CUDA ${KORRINGA_USE_CUDA} CACHE BOOL "" FORCE)
    set(TARIS_ENABLE_NATIVE_ARCH OFF CACHE BOOL "" FORCE)
    set(TARIS_ENABLE_SANITIZERS ${KORRINGA_ENABLE_SANITIZERS} CACHE BOOL "" FORCE)
    add_subdirectory(extern/taris ${CMAKE_CURRENT_BINARY_DIR}/extern_taris)
    target_compile_definitions(korringa_core PUBLIC KORRINGA_HAS_BUNDLED_TARIS=1)
endif()

set(nanobind_FOUND OFF)
if(ENABLE_NANOBIND)
    find_package(nanobind CONFIG QUIET)
endif()

if(ENABLE_NANOBIND AND nanobind_FOUND)
    message(STATUS "korringa: using canonical nanobind Python bindings")
    nanobind_add_module(_korringa MODULE src/python/bindings_nanobind.cpp)
else()
    message(STATUS "korringa: using pybind_capi fallback Python bindings")
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -c "import numpy; print(numpy.get_include())"
        OUTPUT_VARIABLE NUMPY_INCLUDE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE NUMPY_RESULT
    )
    if(NOT NUMPY_RESULT EQUAL 0 OR NOT NUMPY_INCLUDE_DIR)
        message(FATAL_ERROR "Failed to locate NumPy include directory via ${Python_EXECUTABLE}")
    endif()
    Python_add_library(_korringa MODULE src/python/pybind_capi.cpp)
    target_include_directories(_korringa PRIVATE "${NUMPY_INCLUDE_DIR}")
endif()

target_compile_definitions(_korringa PRIVATE
    KORRINGA_VERSION="${PROJECT_VERSION}"
    KORRINGA_USE_MEMORY_POOL=$<BOOL:${KORRINGA_USE_MEMORY_POOL}>
)
target_compile_options(_korringa PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -fno-fast-math -fno-finite-math-only -fno-associative-math>
)

if(KORRINGA_USE_CUDA)
    target_sources(_korringa PRIVATE $<TARGET_OBJECTS:korringa_cuda>)
    target_link_libraries(_korringa PRIVATE korringa_core CUDA::cudart CUDA::cublas CUDA::cusolver)
else()
    target_link_libraries(_korringa PRIVATE korringa_core)
endif()

add_library(korringa SHARED src/core/c_api.cpp)
set_target_properties(korringa PROPERTIES
    SOVERSION ${KORRINGA_ABI_SOVERSION}
    VERSION ${PROJECT_VERSION}
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
target_include_directories(korringa PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_BINARY_DIR}/generated/include
)
target_compile_definitions(korringa PRIVATE
    KORRINGA_BUILDING_DLL
    KORRINGA_VERSION="${PROJECT_VERSION}"
    KORRINGA_USE_MEMORY_POOL=$<BOOL:${KORRINGA_USE_MEMORY_POOL}>
)
target_compile_options(korringa PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -fno-fast-math -fno-finite-math-only -fno-associative-math>
)
if(KORRINGA_USE_CUDA)
    target_sources(korringa PRIVATE $<TARGET_OBJECTS:korringa_cuda>)
    target_link_libraries(korringa PRIVATE korringa_core CUDA::cudart CUDA::cublas CUDA::cusolver)
else()
    target_link_libraries(korringa PRIVATE korringa_core)
endif()
if(UNIX AND NOT APPLE)
    target_link_options(korringa PRIVATE
        -Wl,--exclude-libs,ALL
        -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/core/libkorringa.map
    )
    set_target_properties(korringa PROPERTIES
        LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/core/libkorringa.map"
    )
endif()

if(BUILD_TESTING)
    add_executable(test_oracles tests/cpp/test_oracles.cpp)
    target_link_libraries(test_oracles PRIVATE korringa_core)
    target_compile_definitions(test_oracles PRIVATE
        KORRINGA_VERSION="${PROJECT_VERSION}"
        KORRINGA_USE_MEMORY_POOL=$<BOOL:${KORRINGA_USE_MEMORY_POOL}>
    )
    target_compile_options(test_oracles PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -fno-fast-math -fno-finite-math-only -fno-associative-math>
    )
    add_test(NAME test_oracles COMMAND test_oracles)

    add_executable(test_c_abi_c17 tests/c/test_c_abi.c)
    target_link_libraries(test_c_abi_c17 PRIVATE korringa)
    target_compile_options(test_c_abi_c17 PRIVATE
        $<$<C_COMPILER_ID:GNU,Clang>:-std=c17 -Wall -Wextra -Wpedantic>
    )
    add_test(NAME test_c_abi_c17 COMMAND test_c_abi_c17)

    find_package(Threads REQUIRED)
    add_executable(test_adversarial_abi tests/cpp/test_adversarial_abi.cpp)
    target_link_libraries(test_adversarial_abi PRIVATE korringa Threads::Threads)
    target_compile_options(test_adversarial_abi PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -fno-fast-math -fno-finite-math-only -fno-associative-math>
    )
    add_test(NAME test_adversarial_abi COMMAND test_adversarial_abi)

    include(CheckCCompilerFlag)
    check_c_compiler_flag("-std=c23 -Wpedantic" KORRINGA_HAS_C23)
    if(KORRINGA_HAS_C23)
        add_executable(test_c_abi_c23 tests/c/test_c_abi.c)
        target_link_libraries(test_c_abi_c23 PRIVATE korringa)
        target_compile_options(test_c_abi_c23 PRIVATE
            $<$<C_COMPILER_ID:GNU,Clang>:-std=c23 -Wall -Wextra -Wpedantic>
        )
        add_test(NAME test_c_abi_c23 COMMAND test_c_abi_c23)
    endif()
endif()

install(TARGETS _korringa LIBRARY DESTINATION korringa)
if(TARGET korringa)
    install(TARGETS korringa LIBRARY DESTINATION korringa)
endif()
if(TARGET taris)
    install(TARGETS taris LIBRARY DESTINATION taris)
endif()
