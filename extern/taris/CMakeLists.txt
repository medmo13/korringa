cmake_minimum_required(VERSION 3.20)
project(taris VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(TARIS_BUILD_TESTS "Build C++ unit tests" ON)
option(TARIS_ENABLE_OPENMP "Enable OpenMP CPU parallelism" ON)
option(TARIS_ENABLE_CUDA "Enable optional CUDA sm_86 GPU backend" ON)
option(TARIS_ENABLE_NATIVE_ARCH "Enable safe host SIMD flags (-march=native or -mavx2 -mfma) for CXX" ON)
option(TARIS_ENABLE_OPENBLAS "Enable optional OpenBLAS cblas_dgemm acceleration for CPU Mattheiss" ON)
option(TARIS_ENABLE_SANITIZERS "Enable ASan+UBSan on taris and C++ tests" OFF)

set(TARIS_GPU_SOURCES src/gpu/taris_gpu_stub.cpp)
set(TARIS_USE_CUDA OFF)
if(TARIS_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES 86)
        endif()
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        set(TARIS_GPU_SOURCES src/gpu/taris_gpu.cu)
        set(TARIS_USE_CUDA ON)
    endif()
endif()

add_library(taris SHARED
    src/core/atomic_scf.cpp
    src/core/bessel.cpp
    src/core/continuum.cpp
    src/core/exchange_corr.cpp
    src/core/mpse_cheb2d_data.cpp
    src/core/mpse_elf.cpp
    src/core/mpse_kernel.cpp
    src/core/muffintin.cpp
    src/core/oracles.cpp
    src/core/periodic_table.cpp
    src/core/radial_integrals.cpp
    src/core/taris_api.cpp
    ${TARIS_GPU_SOURCES}
)

set_target_properties(taris PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(taris
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_compile_definitions(taris
    PRIVATE
        TARIS_VERSION_STRING="${PROJECT_VERSION}"
)

if(TARIS_USE_CUDA)
    target_compile_definitions(taris PRIVATE TARIS_HAS_CUDA=1)
    target_link_libraries(taris PUBLIC CUDA::cudart CUDA::cublas)
    set_target_properties(taris PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
endif()

set(TARIS_CXX_ARCH_FLAGS "")
if(TARIS_ENABLE_NATIVE_ARCH)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-march=native" TARIS_HAS_MARCH_NATIVE)
    if(TARIS_HAS_MARCH_NATIVE)
        list(APPEND TARIS_CXX_ARCH_FLAGS -march=native)
    else()
        check_cxx_compiler_flag("-mavx2" TARIS_HAS_MAVX2)
        check_cxx_compiler_flag("-mfma" TARIS_HAS_MFMA)
        if(TARIS_HAS_MAVX2 AND TARIS_HAS_MFMA)
            list(APPEND TARIS_CXX_ARCH_FLAGS -mavx2 -mfma)
        endif()
    endif()
endif()

# Strictly keep IEEE-754 FP64/NaN/Inf exact (never pass -ffast-math).
target_compile_options(taris PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wpedantic ${TARIS_CXX_ARCH_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
)

if(TARIS_ENABLE_SANITIZERS)
    target_compile_options(taris PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined -fno-omit-frame-pointer>)
    target_link_options(taris PUBLIC -fsanitize=address,undefined)
endif()

set(TARIS_USE_OPENBLAS OFF)
if(TARIS_ENABLE_OPENBLAS)
    find_path(TARIS_OPENBLAS_INCLUDE_DIR
        NAMES cblas-openblas.h cblas.h
        PATH_SUFFIXES openblas x86_64-linux-gnu
    )
    find_library(TARIS_OPENBLAS_LIB NAMES openblas)
    if(TARIS_OPENBLAS_INCLUDE_DIR AND TARIS_OPENBLAS_LIB)
        target_include_directories(taris PRIVATE ${TARIS_OPENBLAS_INCLUDE_DIR})
        target_link_libraries(taris PRIVATE ${TARIS_OPENBLAS_LIB})
        target_compile_definitions(taris PRIVATE TARIS_HAS_OPENBLAS=1)
        if(EXISTS "${TARIS_OPENBLAS_INCLUDE_DIR}/cblas-openblas.h")
            target_compile_definitions(taris PRIVATE TARIS_OPENBLAS_HEADER_OPENBLAS=1)
        endif()
        set(TARIS_USE_OPENBLAS ON)
        message(STATUS "Found OpenBLAS: ${TARIS_OPENBLAS_LIB} (include: ${TARIS_OPENBLAS_INCLUDE_DIR})")
    endif()
endif()

if(TARIS_ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(taris PUBLIC OpenMP::OpenMP_CXX)
    endif()
endif()

if(TARIS_BUILD_TESTS)
    enable_testing()
    add_executable(test_taris_oracles tests/cpp/test_oracles.cpp)
    target_link_libraries(test_taris_oracles PRIVATE taris)
    target_compile_options(test_taris_oracles PRIVATE -O2 -Wall -Wextra -Wpedantic)
    add_test(NAME taris_oracles COMMAND test_taris_oracles)

    add_executable(test_taris_atomic tests/cpp/test_atomic.cpp)
    target_link_libraries(test_taris_atomic PRIVATE taris)
    target_compile_options(test_taris_atomic PRIVATE -O2 -Wall -Wextra -Wpedantic)
    add_test(NAME taris_atomic COMMAND test_taris_atomic)

    add_executable(test_taris_muffintin tests/cpp/test_muffintin.cpp)
    target_link_libraries(test_taris_muffintin PRIVATE taris)
    target_compile_options(test_taris_muffintin PRIVATE -O2 -Wall -Wextra -Wpedantic)
    add_test(NAME taris_muffintin COMMAND test_taris_muffintin)

    add_executable(test_taris_continuum tests/cpp/test_continuum.cpp)
    target_link_libraries(test_taris_continuum PRIVATE taris)
    target_compile_options(test_taris_continuum PRIVATE -O2 -Wall -Wextra -Wpedantic)
    add_test(NAME taris_continuum COMMAND test_taris_continuum)

    add_executable(test_taris_radial tests/cpp/test_radial_integrals.cpp)
    target_link_libraries(test_taris_radial PRIVATE taris)
    target_compile_options(test_taris_radial PRIVATE -O2 -Wall -Wextra -Wpedantic)
    add_test(NAME taris_radial COMMAND test_taris_radial)

    add_executable(test_taris_adversarial tests/cpp/test_adversarial_abi.cpp)
    target_link_libraries(test_taris_adversarial PRIVATE taris)
    target_compile_options(test_taris_adversarial PRIVATE -O2 -Wall -Wextra -Wpedantic)
    add_test(NAME taris_adversarial COMMAND test_taris_adversarial)

    add_executable(test_taris_mpse tests/cpp/test_mpse.cpp)
    target_link_libraries(test_taris_mpse PRIVATE taris)
    target_compile_options(test_taris_mpse PRIVATE -O2 -Wall -Wextra -Wpedantic)
    add_test(NAME taris_mpse COMMAND test_taris_mpse)

    if(TARIS_ENABLE_SANITIZERS)
        foreach(_t test_taris_oracles test_taris_atomic test_taris_muffintin
                   test_taris_continuum test_taris_radial test_taris_adversarial
                   test_taris_mpse)
            target_compile_options(${_t} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
            target_link_options(${_t} PRIVATE -fsanitize=address,undefined)
        endforeach()
    endif()
endif()
