ENABLE_CUDA ?= AUTO
CUDA_ARCH   ?= sm_86
CXX         ?= g++
NVCC        ?= nvcc
PYTHON      ?= python3

# Single Source of Truth: parse version dynamically from CMakeLists.txt
VERSION := $(shell tr -s '()' '  ' < CMakeLists.txt | awk '/^project[[:space:]]+korringa[[:space:]]/ { for (i = 1; i < NF; ++i) if ($$i == "VERSION") { print $$(i+1); exit } }')
ifeq ($(VERSION),)
  $(error Failed to parse korringa VERSION from CMakeLists.txt)
endif
KORRINGA_VERSION := $(VERSION)

# Portable Python & NumPy include discovery
PYTHON_CONFIG ?= $(shell command -v $(PYTHON)-config 2>/dev/null || command -v python3-config 2>/dev/null)
PY_INC        := $(shell if [ -n "$(PYTHON_CONFIG)" ]; then $(PYTHON_CONFIG) --includes; else $(PYTHON) -c "import sysconfig; print('-I' + sysconfig.get_path('include'))"; fi)
NP_INC        := $(shell $(PYTHON) -c "import numpy; print(numpy.get_include())")
EXT_SUFFIX    := $(shell if [ -n "$(PYTHON_CONFIG)" ]; then $(PYTHON_CONFIG) --extension-suffix; else $(PYTHON) -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX') or '.so')"; fi)

UNAME_M := $(shell uname -m)
ifneq ($(filter x86_64 amd64 AMD64,$(UNAME_M)),)
  ARCH_FLAGS := -msse4.2
else
  ARCH_FLAGS :=
endif

BASE_CXXFLAGS := -std=c++20 -O3 -fopenmp -fPIC $(ARCH_FLAGS) -Wall -Wextra -Wpedantic -DKORRINGA_VERSION=\"$(VERSION)\" -Iinclude
PY_CXXFLAGS   := $(BASE_CXXFLAGS) $(PY_INC) -I$(NP_INC)
CPU_LDFLAGS   ?= -lopenblas -llapack -lgomp -ldl

ifeq ($(ENABLE_CUDA),AUTO)
  HAS_NVCC     := $(shell command -v $(NVCC) >/dev/null 2>&1 && echo 1 || echo 0)
  HAS_CUDA_SRC := $(if $(wildcard src/cuda/cuda_backend.cu),1,0)
  ifeq ($(HAS_NVCC)$(HAS_CUDA_SRC),11)
    USE_CUDA := 1
  else
    USE_CUDA := 0
  endif
else ifneq ($(filter ON 1,$(ENABLE_CUDA)),)
  USE_CUDA := 1
else ifneq ($(filter OFF 0,$(ENABLE_CUDA)),)
  USE_CUDA := 0
else
  $(error Invalid ENABLE_CUDA=$(ENABLE_CUDA); expected AUTO, ON, OFF, 1, or 0)
endif

CORE_SRCS := \
	src/core/math_special.cpp \
	src/core/threading_blas.cpp \
	src/core/potential.cpp \
	src/core/propagator.cpp \
	src/core/fmm.cpp \
	src/core/solver.cpp \
	src/core/solvers_sym.cpp \
	src/core/solvers_krylov_ext.cpp \
	src/core/solvers_series_ext.cpp \
	src/core/adjoint.cpp \
	src/core/post.cpp \
	src/core/c_api.cpp

CORE_OBJS := $(patsubst src/core/%.cpp,obj_cpu/%.o,$(CORE_SRCS))
PY_OBJ    := obj_cpu/pybind_capi.o

ifeq ($(USE_CUDA),1)
  CUDA_OBJS   := obj_cuda/cuda_backend.o
  NVCC_FLAGS  := -ccbin $(CXX) -std=c++20 -O3 -arch=$(CUDA_ARCH) -DKORRINGA_HAS_CUDA=1 -DKORRINGA_VERSION=\"$(VERSION)\" -Iinclude -Xcompiler "-fopenmp -fPIC $(ARCH_FLAGS) -Wall -Wextra"
  ALL_LDFLAGS := $(CPU_LDFLAGS) -lcudart -lcublas -lcusolver
else
  CUDA_OBJS   :=
  ALL_LDFLAGS := $(CPU_LDFLAGS)
endif

TARGET := python/korringa/_korringa$(EXT_SUFFIX)

.PHONY: all clean test test-oracles cpu-core

all: $(TARGET)

cpu-core: obj_cpu/math_special.o obj_cpu/threading_blas.o

$(TARGET): $(CORE_OBJS) $(PY_OBJ) $(CUDA_OBJS)
	@mkdir -p $(dir $@)
ifeq ($(USE_CUDA),1)
	$(NVCC) -ccbin $(CXX) -shared -Xcompiler "-fopenmp -fPIC" $^ -o $@ $(ALL_LDFLAGS)
else
	$(CXX) -shared -fopenmp -fPIC $^ -o $@ $(ALL_LDFLAGS)
endif

obj_cpu/%.o: src/core/%.cpp include/korringa/*.hpp include/korringa/*.h
	@mkdir -p $(dir $@)
	$(CXX) $(BASE_CXXFLAGS) -c $< -o $@

obj_cpu/pybind_capi.o: src/python/pybind_capi.cpp include/korringa/*.hpp
	@mkdir -p $(dir $@)
	$(CXX) $(PY_CXXFLAGS) -c $< -o $@

obj_cuda/cuda_backend.o: src/cuda/cuda_backend.cu include/korringa/*.hpp
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

obj_cpu/test_oracles: tests/cpp/test_oracles.cpp $(CORE_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(BASE_CXXFLAGS) tests/cpp/test_oracles.cpp $(CORE_OBJS) -o $@ $(CPU_LDFLAGS)

test-oracles: obj_cpu/test_oracles
	./obj_cpu/test_oracles

clean:
	rm -rf obj_cpu/*.o obj_cpu/test_oracles obj_cuda/*.o python/korringa/_korringa*.so

test: $(TARGET)
	PYTHONPATH=python $(PYTHON) -m unittest discover -s tests -v
