/**
 * @file pybind_capi.cpp
 * @brief Legacy fallback Python >=3.11 + NumPy 2 C-API extension module `_korringa`.
 *
 * LEGACY / SUNSETTING NOTICE (korringa v0.2.1):
 *   `src/python/bindings_nanobind.cpp` (`nanobind`) is the primary Python
 *   binding backend for `_korringa`. This raw CPython C-API translation unit
 *   (`_BINDING_BACKEND = "pybind_capi_legacy"`, `_PYBIND_CAPI_DEPRECATED = True`)
 *   is deprecated and scheduled for removal once `nanobind` is universally
 *   present in downstream packaging environments, while preserving full runtime
 *   fallback compatibility whenever `nanobind` is absent (`CMakeLists.txt` /
 *   GNU `Makefile`).
 *
 * Exposes all modular korringa C++ / CUDA stages cleanly to Python without
 * external binding-generator runtime dependencies:
 *   - PyCapsule handles (`_handle`) keep C++ `std::shared_ptr` objects
 *     (`ClusterPotentialData`, `PhaseShiftTable`, `TMatrixTable`, `RTRPlan`,
 *     `FmmPlan`, `DftGridData`) resident across stages with zero copy overhead,
 *     while seamlessly accepting pure-Python / NumPy synthetic dictionaries.
 *   - `AllowThreadsGuard` (RAII `PyEval_SaveThread`/`PyEval_RestoreThread`) releases
 *     the Python GIL around all C++ / OpenMP / BLAS / CUDA compute kernels.
 *   - NumPy 2 NPY_1_7_API_VERSION contiguous buffers validate shapes and dtypes
 *     explicitly and translate C++ exceptions into typed Python errors.
 */

#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION

#include <Python.h>
#include <numpy/arrayobject.h>

#include "korringa/adjoint.hpp"
#include "korringa/cuda_backend.hpp"
#include "korringa/fmm.hpp"
#include "korringa/math_special.hpp"
#include "korringa/post.hpp"
#include "korringa/potential.hpp"
#include "korringa/propagator.hpp"
#include "korringa/solver.hpp"
#include "korringa/solvers_ext.hpp"
#include "korringa/threading_blas.hpp"
#include "korringa/types.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <complex>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace korringa_py {

using namespace korringa;

static_assert(sizeof(c64) == 2 * sizeof(double), "c64 must match NumPy complex128 layout");
static_assert(alignof(c64) == alignof(double), "c64 alignment must match double");

// ============================================================================
// RAII Guards (PyObject Reference Wrapper + GIL Release)
// ============================================================================
struct PyRef {
    PyObject* ptr = nullptr;

    PyRef() noexcept = default;
    explicit PyRef(PyObject* p) noexcept : ptr(p) {}
    ~PyRef() { Py_XDECREF(ptr); }

    PyRef(const PyRef&) = delete;
    PyRef& operator=(const PyRef&) = delete;

    PyRef(PyRef&& other) noexcept : ptr(other.ptr) { other.ptr = nullptr; }
    PyRef& operator=(PyRef&& other) noexcept {
        if (this != &other) {
            Py_XDECREF(ptr);
            ptr = other.ptr;
            other.ptr = nullptr;
        }
        return *this;
    }

    static PyRef borrowed(PyObject* p) noexcept {
        Py_XINCREF(p);
        return PyRef(p);
    }

    PyObject* get() const noexcept { return ptr; }
    explicit operator bool() const noexcept { return ptr != nullptr; }
    PyObject* release() noexcept {
        PyObject* out = ptr;
        ptr = nullptr;
        return out;
    }
};

struct AllowThreadsGuard {
    PyThreadState* saved = nullptr;
    AllowThreadsGuard() noexcept : saved(PyEval_SaveThread()) {}
    ~AllowThreadsGuard() {
        if (saved) PyEval_RestoreThread(saved);
    }
    AllowThreadsGuard(const AllowThreadsGuard&) = delete;
    AllowThreadsGuard& operator=(const AllowThreadsGuard&) = delete;
};

// ============================================================================
// PyCapsule Ownership Helpers
// ============================================================================
template <typename T>
void capsule_deleter(PyObject* cap) noexcept {
    const char* name = PyCapsule_GetName(cap);
    void* ptr = PyCapsule_GetPointer(cap, name);
    delete static_cast<std::shared_ptr<T>*>(ptr);
}

template <typename T>
PyObject* make_shared_capsule(const std::shared_ptr<T>& sp, const char* name) {
    auto* holder = new std::shared_ptr<T>(sp);
    PyObject* cap = PyCapsule_New(holder, name, capsule_deleter<T>);
    if (!cap) {
        delete holder;
        return nullptr;
    }
    return cap;
}

template <typename T>
std::shared_ptr<T> try_get_capsule(PyObject* obj, const char* name) {
    if (!obj || obj == Py_None) return nullptr;
    if (PyCapsule_CheckExact(obj)) {
        void* p = PyCapsule_GetPointer(obj, name);
        if (p) return *static_cast<std::shared_ptr<T>*>(p);
        PyErr_Clear();
        return nullptr;
    }
    PyObject* cap = nullptr;
    bool owned = false;
    if (PyDict_Check(obj)) {
        cap = PyDict_GetItemString(obj, "_handle");
    } else if (PyObject_HasAttrString(obj, "_handle")) {
        cap = PyObject_GetAttrString(obj, "_handle");
        owned = true;
    }
    std::shared_ptr<T> res;
    if (cap && cap != Py_None && PyCapsule_IsValid(cap, name)) {
        void* p = PyCapsule_GetPointer(cap, name);
        if (p) res = *static_cast<std::shared_ptr<T>*>(p);
    }
    if (owned) Py_XDECREF(cap);
    return res;
}

// ============================================================================
// Generic Mapping / Attribute Readers & Scalar / NumPy Extractors
// ============================================================================
PyRef get_item_opt(PyObject* obj, const char* key) {
    if (!obj || obj == Py_None) return PyRef();
    if (PyDict_Check(obj)) {
        PyObject* v = PyDict_GetItemString(obj, key);
        return PyRef::borrowed(v);
    }
    if (PyMapping_Check(obj)) {
        PyObject* v = PyMapping_GetItemString(obj, key);
        if (v) return PyRef(v);
        PyErr_Clear();
    }
    if (PyObject_HasAttrString(obj, key)) {
        PyObject* v = PyObject_GetAttrString(obj, key);
        if (v) return PyRef(v);
        PyErr_Clear();
    }
    return PyRef();
}

PyRef get_item_any(PyObject* obj, const char* k1, const char* k2 = nullptr, const char* k3 = nullptr) {
    PyRef r = get_item_opt(obj, k1);
    if (r && r.get() != Py_None) return r;
    if (k2) {
        r = get_item_opt(obj, k2);
        if (r && r.get() != Py_None) return r;
    }
    if (k3) {
        r = get_item_opt(obj, k3);
        if (r && r.get() != Py_None) return r;
    }
    return PyRef();
}

int parse_int(PyObject* obj, const char* ctx) {
    if (!obj || obj == Py_None) {
        throw std::invalid_argument(std::string(ctx) + ": expected int, got None");
    }
    long v = PyLong_AsLong(obj);
    if (v == -1 && PyErr_Occurred()) {
        PyErr_Clear();
        if (PyObject_HasAttrString(obj, "value")) {
            PyRef val(PyObject_GetAttrString(obj, "value"));
            if (val && PyLong_Check(val.get())) {
                return static_cast<int>(PyLong_AsLong(val.get()));
            }
        }
        throw std::invalid_argument(std::string(ctx) + ": failed converting object to int");
    }
    return static_cast<int>(v);
}

double parse_double(PyObject* obj, const char* ctx) {
    if (!obj || obj == Py_None) {
        throw std::invalid_argument(std::string(ctx) + ": expected float, got None");
    }
    double v = PyFloat_AsDouble(obj);
    if (v == -1.0 && PyErr_Occurred()) {
        PyErr_Clear();
        throw std::invalid_argument(std::string(ctx) + ": failed converting object to float");
    }
    return v;
}

bool parse_bool(PyObject* obj) {
    int truth = PyObject_IsTrue(obj);
    if (truth < 0) {
        PyErr_Clear();
        throw std::invalid_argument("Failed converting object to bool");
    }
    return truth != 0;
}

std::string parse_string(PyObject* obj, const char* ctx) {
    if (!obj || !PyUnicode_Check(obj)) {
        throw std::invalid_argument(std::string(ctx) + ": expected str");
    }
    Py_ssize_t len = 0;
    const char* s = PyUnicode_AsUTF8AndSize(obj, &len);
    if (!s) {
        PyErr_Clear();
        throw std::invalid_argument(std::string(ctx) + ": UTF-8 conversion failed");
    }
    return std::string(s, static_cast<size_t>(len));
}

c64 parse_complex(PyObject* obj, const char* ctx) {
    if (!obj || obj == Py_None) {
        throw std::invalid_argument(std::string(ctx) + ": expected complex, got None");
    }
    if (PyComplex_Check(obj)) {
        Py_complex z = PyComplex_AsCComplex(obj);
        if (PyErr_Occurred()) {
            PyErr_Clear();
            throw std::invalid_argument(std::string(ctx) + ": invalid complex");
        }
        return c64(z.real, z.imag);
    }
    if (PyFloat_Check(obj) || PyLong_Check(obj) || PyArray_IsScalar(obj, Floating) ||
        PyArray_IsScalar(obj, Integer)) {
        return c64(parse_double(obj, ctx), 0.0);
    }
    Py_complex z = PyComplex_AsCComplex(obj);
    if (PyErr_Occurred()) {
        PyErr_Clear();
        throw std::invalid_argument(std::string(ctx) + ": cannot convert value to complex");
    }
    return c64(z.real, z.imag);
}

int opt_int(PyObject* obj, const char* key, int def_val, const char* alt = nullptr) {
    PyRef v = get_item_any(obj, key, alt);
    if (!v || v.get() == Py_None) return def_val;
    return parse_int(v.get(), key);
}

double opt_double(PyObject* obj, const char* key, double def_val, const char* alt = nullptr) {
    PyRef v = get_item_any(obj, key, alt);
    if (!v || v.get() == Py_None) return def_val;
    return parse_double(v.get(), key);
}

bool opt_bool(PyObject* obj, const char* key, bool def_val, const char* alt = nullptr) {
    PyRef v = get_item_any(obj, key, alt);
    if (!v || v.get() == Py_None) return def_val;
    return parse_bool(v.get());
}

std::string opt_string(PyObject* obj, const char* key, const std::string& def_val,
                       const char* alt = nullptr) {
    PyRef v = get_item_any(obj, key, alt);
    if (!v || v.get() == Py_None) return def_val;
    return parse_string(v.get(), key);
}

template <typename T>
std::vector<T> extract_1d_vec(PyObject* obj, const char* ctx) {
    int npy_type = NPY_DOUBLE;
    if constexpr (std::is_same_v<T, int>) npy_type = NPY_INT32;
    else if constexpr (std::is_same_v<T, c64>) npy_type = NPY_COMPLEX128;

    PyRef arr(PyArray_FROM_OTF(obj, npy_type, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    if (!arr) {
        PyErr_Clear();
        throw std::invalid_argument(std::string(ctx) + ": failed converting input to array");
    }
    auto* a = reinterpret_cast<PyArrayObject*>(arr.get());
    npy_intp n = PyArray_SIZE(a);
    std::vector<T> out(static_cast<size_t>(n));
    if (n > 0) {
        std::memcpy(out.data(), PyArray_DATA(a), static_cast<size_t>(n) * sizeof(T));
    }
    return out;
}

template <typename T>
std::vector<T> extract_nd_vec(PyObject* obj, std::vector<npy_intp>& shape_out, const char* ctx) {
    int npy_type = NPY_DOUBLE;
    if constexpr (std::is_same_v<T, int>) npy_type = NPY_INT32;
    else if constexpr (std::is_same_v<T, c64>) npy_type = NPY_COMPLEX128;

    PyRef arr(PyArray_FROM_OTF(obj, npy_type, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED));
    if (!arr) {
        PyErr_Clear();
        throw std::invalid_argument(std::string(ctx) + ": failed converting input to ndarray");
    }
    auto* a = reinterpret_cast<PyArrayObject*>(arr.get());
    int ndim = PyArray_NDIM(a);
    const npy_intp* dims = PyArray_DIMS(a);
    shape_out.assign(dims, dims + ndim);
    npy_intp n = PyArray_SIZE(a);
    std::vector<T> out(static_cast<size_t>(n));
    if (n > 0) {
        std::memcpy(out.data(), PyArray_DATA(a), static_cast<size_t>(n) * sizeof(T));
    }
    return out;
}

// ============================================================================
// Normalized Enum Parsers (case/punctuation-insensitive str or int/Enum)
// ============================================================================
std::string norm_enum_token(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char ch : s) {
        if (ch == '_' || ch == '-' || std::isspace(ch)) continue;
        out.push_back(static_cast<char>(std::tolower(ch)));
    }
    return out;
}

template <typename EnumT>
EnumT parse_enum_str(const std::string& tok, const char* name);

template <typename EnumT>
EnumT parse_enum_obj(PyObject* obj, EnumT def_val, const char* name) {
    if (!obj || obj == Py_None) return def_val;
    if (PyUnicode_Check(obj)) {
        return parse_enum_str<EnumT>(norm_enum_token(parse_string(obj, name)), name);
    }
    if (PyLong_Check(obj)) {
        return static_cast<EnumT>(parse_int(obj, name));
    }
    if (PyObject_HasAttrString(obj, "value")) {
        PyRef v(PyObject_GetAttrString(obj, "value"));
        if (v && v.get() != Py_None) return parse_enum_obj<EnumT>(v.get(), def_val, name);
    }
    return static_cast<EnumT>(parse_int(obj, name));
}

template <>
Formulation parse_enum_str<Formulation>(const std::string& t, const char* name) {
    if (t == "auto") return Formulation::Auto;
    if (t == "forward" || t == "fwd") return Formulation::Forward;
    if (t == "reciprocity" || t == "recip" || t == "adjoint") return Formulation::Reciprocity;
    throw std::invalid_argument(std::string("Unknown ") + name + ": " + t);
}

template <>
EmitterScreening parse_enum_str<EmitterScreening>(const std::string& t, const char* name) {
    if (t == "neutral" || t == "none" || t == "gs") return EmitterScreening::Neutral;
    if (t == "zplusone" || t == "z+1" || t == "zplus1") return EmitterScreening::ZPlusOne;
    if (t == "slatertransition" || t == "slater" || t == "transition") {
        return EmitterScreening::SlaterTransition;
    }
    throw std::invalid_argument(std::string("Unknown ") + name + ": " + t);
}

template <>
V0Model parse_enum_str<V0Model>(const std::string& t, const char* name) {
    if (t == "constant" || t == "const") return V0Model::Constant;
    if (t == "hedinlundqvistdynamic" || t == "hldynamic" || t == "dynamic" || t == "hl") {
        return V0Model::HedinLundqvistDynamic;
    }
    if (t == "dftprojected" || t == "dft") return V0Model::DftProjected;
    throw std::invalid_argument(std::string("Unknown ") + name + ": " + t);
}

template <>
BarrierModel parse_enum_str<BarrierModel>(const std::string& t, const char* name) {
    if (t == "sharpsnell" || t == "sharp" || t == "snell") return BarrierModel::SharpSnell;
    if (t == "smoothdft" || t == "dft") return BarrierModel::SmoothDFT;
    if (t == "jenningsimage" || t == "jennings") return BarrierModel::JenningsImage;
    throw std::invalid_argument(std::string("Unknown ") + name + ": " + t);
}

template <>
PropagatorMode parse_enum_str<PropagatorMode>(const std::string& t, const char* name) {
    if (t == "auto") return PropagatorMode::Auto;
    if (t == "pairrtr" || t == "rtr") return PropagatorMode::PairRTR;
    if (t == "shellgemm" || t == "gemm" || t == "shell") return PropagatorMode::ShellGEMM;
    if (t == "fmmoctree" || t == "fmm") return PropagatorMode::FmmOctree;
    if (t == "edgedp" || t == "ra" || t == "rehraibers") return PropagatorMode::EdgeDP;
    throw std::invalid_argument(std::string("Unknown ") + name + ": " + t);
}

template <>
SolverMethod parse_enum_str<SolverMethod>(const std::string& t, const char* name) {
    if (t == "auto") return SolverMethod::Auto;
    if (t == "singlescattering" || t == "ss") return SolverMethod::SingleScattering;
    if (t == "denselu" || t == "lu") return SolverMethod::DenseLU;
    if (t == "denselufp16" || t == "lufp16" || t == "fp16") return SolverMethod::DenseLU_FP16;
    if (t == "fgmresp3ord2" || t == "p3ord2" || t == "fgmresp3" || t == "gmresp3" ||
        t == "p3" || t == "fgmres" || t == "gmres") {
        return SolverMethod::FGMRES_P3_Ord2;
    }
    if (t == "fgmresp2core" || t == "p2core" || t == "fgmresp2" || t == "gmresp2" || t == "p2") {
        return SolverMethod::FGMRES_P2_Core;
    }
    if (t == "cbs" || t == "born") return SolverMethod::CBS;
    if (t == "edgedp") return SolverMethod::EdgeDP;
    if (t == "symldl" || t == "ldl") return SolverMethod::SymLDL;
    if (t == "cocg") return SolverMethod::COCG;
    if (t == "bicgstabtree" || t == "bicgstab") return SolverMethod::BiCGSTAB_Tree;
    if (t == "fgmrestree" || t == "gmrestree") return SolverMethod::FGMRES_Tree;
    if (t == "fgmrespmultigrid" || t == "pmultigrid" || t == "pmg") {
        return SolverMethod::FGMRES_PMultigrid;
    }
    if (t == "outwardsweep" || t == "sweep") return SolverMethod::OutwardSweep;
    if (t == "fgmressweep" || t == "gmressweep") return SolverMethod::FGMRES_Sweep;
    if (t == "renormseriesomega" || t == "omegaseries" || t == "renormomega") {
        return SolverMethod::RenormSeries_Omega;
    }
    if (t == "edgedpdag" || t == "dag") return SolverMethod::EdgeDP_DAG;
    if (t == "blockpcocr" || t == "pcocr" || t == "blockpcocrpair2" || t == "blockpcocrpair4") {
        return SolverMethod::Block_PCOCR;
    }
    if (t == "blockpcocrstartree" || t == "pcocrstartree" || t == "startree") {
        return SolverMethod::Block_PCOCR_StarTree;
    }
    if (t == "treecheb4rre" || t == "treechebrre" || t == "cheb4rre") {
        return SolverMethod::Tree_Cheb4_RRE;
    }
    throw std::invalid_argument(std::string("Unknown ") + name + ": " + t);
}

template <>
DeviceMode parse_enum_str<DeviceMode>(const std::string& t, const char* name) {
    if (t == "auto") return DeviceMode::Auto;
    if (t == "cpu") return DeviceMode::CPU;
    if (t == "gpu" || t == "cuda") return DeviceMode::GPU;
    throw std::invalid_argument(std::string("Unknown ") + name + ": " + t);
}

template <>
PrecisionMode parse_enum_str<PrecisionMode>(const std::string& t, const char* name) {
    if (t == "fp64" || t == "f64" || t == "double" || t == "64") return PrecisionMode::FP64;
    if (t == "fp32" || t == "f32" || t == "float" || t == "32") return PrecisionMode::FP32;
    if (t == "mixedfp32fp64" || t == "mixed" || t == "fp32fp64") {
        return PrecisionMode::MixedFP32_FP64;
    }
    if (t == "fp16fp64" || t == "fp16") return PrecisionMode::FP16_FP64;
    throw std::invalid_argument(std::string("Unknown ") + name + ": " + t);
}

template <>
ImfpModel parse_enum_str<ImfpModel>(const std::string& t, const char* name) {
    if (t == "fixed" || t == "const") return ImfpModel::Fixed;
    if (t == "tpp2m" || t == "tpp") return ImfpModel::TPP2M;
    if (t == "seahdench" || t == "seah") return ImfpModel::SeahDench;
    if (t == "hedinlundqvist" || t == "hl") return ImfpModel::HedinLundqvist;
    throw std::invalid_argument(std::string("Unknown ") + name + ": " + t);
}

template <>
XcModel parse_enum_str<XcModel>(const std::string& t, const char* name) {
    if (t == "hedinlundqvistreal" || t == "hlreal") return XcModel::HedinLundqvistReal;
    if (t == "hedinlundqvistcomplex" || t == "hlcomplex" || t == "hl") {
        return XcModel::HedinLundqvistComplex;
    }
    if (t == "xalpha") return XcModel::XAlpha;
    if (t == "slaterlda" || t == "slater" || t == "lda") return XcModel::SlaterLDA;
    throw std::invalid_argument(std::string("Unknown ") + name + ": " + t);
}

template <>
MtRadiusRule parse_enum_str<MtRadiusRule>(const std::string& t, const char* name) {
    if (t == "norman") return MtRadiusRule::Norman;
    if (t == "touching") return MtRadiusRule::Touching;
    if (t == "fixed") return MtRadiusRule::Fixed;
    throw std::invalid_argument(std::string("Unknown ") + name + ": " + t);
}

template <>
PolarizationMode parse_enum_str<PolarizationMode>(const std::string& t, const char* name) {
    if (t == "fixedlinear" || t == "fixed" || t == "linear") return PolarizationMode::FixedLinear;
    if (t == "goniometerlinear" || t == "goniometer") return PolarizationMode::GoniometerLinear;
    if (t == "unpolarized" || t == "unpol") return PolarizationMode::Unpolarized;
    if (t == "circularplus" || t == "rcp" || t == "plus" || t == "circ+") {
        return PolarizationMode::CircularPlus;
    }
    if (t == "circularminus" || t == "lcp" || t == "minus" || t == "circ-") {
        return PolarizationMode::CircularMinus;
    }
    throw std::invalid_argument(std::string("Unknown ") + name + ": " + t);
}

template <>
ThermalModel parse_enum_str<ThermalModel>(const std::string& t, const char* name) {
    if (t == "static" || t == "frozen" || t == "none") return ThermalModel::Static;
    if (t == "brouderdebye" || t == "debye" || t == "brouder") return ThermalModel::BrouderDebye;
    if (t == "broudereinstein" || t == "einstein") return ThermalModel::BrouderEinstein;
    if (t == "surfacedebyebrouder" || t == "surfacedebye" || t == "surface") {
        return ThermalModel::SurfaceDebyeBrouder;
    }
    if (t == "correlateddebyeedge" || t == "correlateddebye" || t == "cdw" || t == "beniplatzman") {
        return ThermalModel::CorrelatedDebyeEdge;
    }
    throw std::invalid_argument(std::string("Unknown ") + name + ": " + t);
}

std::string enum_to_str(Formulation f) {
    switch (f) {
        case Formulation::Auto: return "Auto";
        case Formulation::Forward: return "Forward";
        case Formulation::Reciprocity: return "Reciprocity";
    }
    return "Forward";
}

// ============================================================================
// NumPy Serialization Helpers (Copy Into Newly Owned PyArrayObject)
// ============================================================================
template <typename T>
PyObject* vec_to_np1d(const T* data, size_t n, int typenum) {
    npy_intp dims[1] = {static_cast<npy_intp>(n)};
    PyObject* arr = PyArray_SimpleNew(1, dims, typenum);
    if (!arr) return nullptr;
    if (n > 0 && data != nullptr) {
        std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject*>(arr)), data, n * sizeof(T));
    }
    return arr;
}

template <typename T>
PyObject* vec_to_np2d(const T* data, npy_intp d0, npy_intp d1, int typenum) {
    npy_intp dims[2] = {d0, d1};
    PyObject* arr = PyArray_SimpleNew(2, dims, typenum);
    if (!arr) return nullptr;
    size_t n = static_cast<size_t>(d0) * static_cast<size_t>(d1);
    if (n > 0 && data != nullptr) {
        std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject*>(arr)), data, n * sizeof(T));
    }
    return arr;
}

template <typename T>
PyObject* vec_to_np3d(const T* data, npy_intp d0, npy_intp d1, npy_intp d2, int typenum) {
    npy_intp dims[3] = {d0, d1, d2};
    PyObject* arr = PyArray_SimpleNew(3, dims, typenum);
    if (!arr) return nullptr;
    size_t n = static_cast<size_t>(d0) * static_cast<size_t>(d1) * static_cast<size_t>(d2);
    if (n > 0 && data != nullptr) {
        std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject*>(arr)), data, n * sizeof(T));
    }
    return arr;
}

bool dict_set_steal(PyObject* d, const char* key, PyObject* val) {
    if (!val) return false;
    int rc = PyDict_SetItemString(d, key, val);
    Py_DECREF(val);
    return rc == 0;
}

bool dict_set_float(PyObject* d, const char* key, double v) {
    return dict_set_steal(d, key, PyFloat_FromDouble(v));
}

bool dict_set_int(PyObject* d, const char* key, long v) {
    return dict_set_steal(d, key, PyLong_FromLong(v));
}

bool dict_set_bool(PyObject* d, const char* key, bool v) {
    return PyDict_SetItemString(d, key, v ? Py_True : Py_False) == 0;
}

bool dict_set_str(PyObject* d, const char* key, const std::string& s) {
    return dict_set_steal(d, key, PyUnicode_FromStringAndSize(s.data(), static_cast<Py_ssize_t>(s.size())));
}

// ============================================================================
// C++ Struct Deserializers (Python dict or dataclass object -> C++)
// ============================================================================
ClusterSpec parse_cluster(PyObject* obj) {
    if (!obj || obj == Py_None) throw std::invalid_argument("cluster cannot be None");
    ClusterSpec cl;
    cl.emitter_index = opt_int(obj, "emitter_index", 0);
    cl.l_max = opt_int(obj, "l_max", 10);
    cl.z_surf = opt_double(obj, "z_surf", 0.0, "z_surf_A");
    cl.V0_eV = opt_double(obj, "V0_eV", 10.0, "v0_eV");
    cl.temperature_K = opt_double(obj, "temperature_K", 300.0);

    if (PyRef sp_ref = get_item_opt(obj, "species")) {
        if (sp_ref.get() != Py_None) {
            PyRef seq(PySequence_Fast(sp_ref.get(), "cluster.species must be a sequence"));
            if (!seq) {
                PyErr_Clear();
                throw std::invalid_argument("cluster.species must be a sequence");
            }
            Py_ssize_t ns = PySequence_Fast_GET_SIZE(seq.get());
            PyObject** items = PySequence_Fast_ITEMS(seq.get());
            cl.species.reserve(static_cast<size_t>(ns));
            for (Py_ssize_t i = 0; i < ns; ++i) {
                SpeciesSpec sp;
                sp.z_atomic = opt_int(items[i], "z_atomic", 29, "Z");
                sp.symbol = opt_string(items[i], "symbol", "Cu");
                sp.mass_amu = opt_double(items[i], "mass_amu", 63.546);
                sp.debye_temp_K = opt_double(items[i], "debye_temp_K", 343.0);
                sp.u2_3d_A2 = opt_double(items[i], "u2_3d_A2", -1.0);
                sp.r_mt_A = opt_double(items[i], "r_mt_A", -1.0);
                sp.density_g_cm3 = opt_double(items[i], "density_g_cm3", -1.0);
                sp.n_valence = opt_double(items[i], "n_valence", -1.0);
                sp.bandgap_eV = opt_double(items[i], "bandgap_eV", 0.0);
                sp.l_max = opt_int(items[i], "l_max", -1);
                cl.species.push_back(std::move(sp));
            }
        }
    }

    PyRef atoms_ref = get_item_opt(obj, "atoms");
    if (atoms_ref && atoms_ref.get() != Py_None) {
        PyRef seq(PySequence_Fast(atoms_ref.get(), "cluster.atoms must be a sequence"));
        if (!seq) {
            PyErr_Clear();
            throw std::invalid_argument("cluster.atoms must be a sequence");
        }
        Py_ssize_t na = PySequence_Fast_GET_SIZE(seq.get());
        PyObject** items = PySequence_Fast_ITEMS(seq.get());
        cl.atoms.reserve(static_cast<size_t>(na));
        for (Py_ssize_t i = 0; i < na; ++i) {
            PyObject* it = items[i];
            AtomSite site;
            if (PyTuple_Check(it) || PyList_Check(it)) {
                Py_ssize_t m = PySequence_Size(it);
                if (m >= 3) {
                    PyRef x(PySequence_GetItem(it, 0));
                    PyRef y(PySequence_GetItem(it, 1));
                    PyRef z(PySequence_GetItem(it, 2));
                    site.x = parse_double(x.get(), "atom.x");
                    site.y = parse_double(y.get(), "atom.y");
                    site.z = parse_double(z.get(), "atom.z");
                    if (m >= 4) {
                        PyRef zf(PySequence_GetItem(it, 3));
                        site.z_atomic = parse_int(zf.get(), "atom.z_atomic");
                    }
                    if (m >= 5) {
                        PyRef sf(PySequence_GetItem(it, 4));
                        site.species_id = parse_int(sf.get(), "atom.species_id");
                    }
                }
            } else {
                site.x = opt_double(it, "x", 0.0);
                site.y = opt_double(it, "y", 0.0);
                site.z = opt_double(it, "z", 0.0);
                site.species_id = opt_int(it, "species_id", 0);
                int def_z = (site.species_id >= 0 &&
                             site.species_id < static_cast<int>(cl.species.size()))
                                ? cl.species[site.species_id].z_atomic
                                : 29;
                site.z_atomic = opt_int(it, "z_atomic", def_z, "Z");
                site.l_max = opt_int(it, "l_max", -1);
                site.u2_3d_A2 = opt_double(it, "u2_3d_A2", -1.0);
                site.r_mt_A = opt_double(it, "r_mt_A", -1.0);
            }
            cl.atoms.push_back(site);
        }
    } else if (PyRef pos_ref = get_item_any(obj, "positions", "positions_A", "coords")) {
        std::vector<npy_intp> shape;
        std::vector<double> pos = extract_nd_vec<double>(pos_ref.get(), shape, "cluster.positions");
        if (shape.size() != 2 || shape[1] != 3) {
            throw std::invalid_argument("cluster.positions must have shape (N_at, 3)");
        }
        const int n_at = static_cast<int>(shape[0]);
        cl.atoms.resize(static_cast<size_t>(n_at));

        std::vector<int> sids;
        if (PyRef sid_ref = get_item_any(obj, "species_id", "species_ids")) {
            sids = extract_1d_vec<int>(sid_ref.get(), "cluster.species_id");
        }
        std::vector<int> zarr;
        if (PyRef z_ref = get_item_any(obj, "z_atomic", "Z")) {
            zarr = extract_1d_vec<int>(z_ref.get(), "cluster.z_atomic");
        }
        std::vector<int> larr;
        if (PyRef l_ref = get_item_any(obj, "atom_l_max", "atom_lmax")) {
            larr = extract_1d_vec<int>(l_ref.get(), "cluster.atom_l_max");
        }
        std::vector<double> u2arr;
        if (PyRef u_ref = get_item_any(obj, "atom_u2_3d_A2", "u2_3d_A2")) {
            u2arr = extract_1d_vec<double>(u_ref.get(), "cluster.atom_u2_3d_A2");
        }
        std::vector<double> rarr;
        if (PyRef r_ref = get_item_any(obj, "atom_r_mt_A", "r_mt_A")) {
            rarr = extract_1d_vec<double>(r_ref.get(), "cluster.atom_r_mt_A");
        }

        for (int a = 0; a < n_at; ++a) {
            AtomSite& st = cl.atoms[a];
            st.x = pos[static_cast<size_t>(a) * 3 + 0];
            st.y = pos[static_cast<size_t>(a) * 3 + 1];
            st.z = pos[static_cast<size_t>(a) * 3 + 2];
            st.species_id = (a < static_cast<int>(sids.size())) ? sids[a] : 0;
            if (a < static_cast<int>(zarr.size())) {
                st.z_atomic = zarr[a];
            } else if (st.species_id >= 0 &&
                       st.species_id < static_cast<int>(cl.species.size())) {
                st.z_atomic = cl.species[st.species_id].z_atomic;
            } else {
                st.z_atomic = 29;
            }
            if (a < static_cast<int>(larr.size())) st.l_max = larr[a];
            if (a < static_cast<int>(u2arr.size())) st.u2_3d_A2 = u2arr[a];
            if (a < static_cast<int>(rarr.size())) st.r_mt_A = rarr[a];
        }
    }

    if (cl.atoms.empty()) {
        throw std::invalid_argument("cluster contains no atoms (supply 'atoms' or 'positions')");
    }
    return cl;
}

InitialStateSpec parse_initial_state(PyObject* obj) {
    InitialStateSpec is;
    if (!obj || obj == Py_None) return is;
    is.n_core = opt_int(obj, "n_core", 3);
    is.l_core = opt_int(obj, "l_core", 1);
    is.j_core = opt_double(obj, "j_core", 0.0);
    if (PyRef sc = get_item_any(obj, "screening", "emitter_screening")) {
        is.screening = parse_enum_obj<EmitterScreening>(sc.get(), is.screening, "screening");
    }
    if (PyRef ei = get_item_opt(obj, "emitter_indices")) {
        if (ei.get() != Py_None) {
            is.emitter_indices = extract_1d_vec<int>(ei.get(), "init_state.emitter_indices");
        }
    }
    if (PyRef ew = get_item_opt(obj, "emitter_weights")) {
        if (ew.get() != Py_None) {
            is.emitter_weights = extract_1d_vec<double>(ew.get(), "init_state.emitter_weights");
        }
    }
    if (PyRef ct = get_item_opt(obj, "coherent_terms")) {
        if (ct.get() != Py_None) {
            PyRef seq(PySequence_Fast(ct.get(), "init_state.coherent_terms must be a sequence"));
            if (!seq) {
                PyErr_Clear();
                throw std::invalid_argument("init_state.coherent_terms must be a sequence");
            }
            Py_ssize_t nt = PySequence_Fast_GET_SIZE(seq.get());
            PyObject** items = PySequence_Fast_ITEMS(seq.get());
            is.coherent_terms.reserve(static_cast<size_t>(nt));
            for (Py_ssize_t i = 0; i < nt; ++i) {
                PyObject* it = items[i];
                OrbitalTerm term;
                term.atom_index = opt_int(it, "atom_index", 0);
                term.n_core = opt_int(it, "n_core", is.n_core);
                term.l_core = opt_int(it, "l_core", is.l_core);
                term.m_core = opt_int(it, "m_core", 0);
                if (PyRef c_ref = get_item_opt(it, "coeff")) {
                    if (c_ref.get() != Py_None) term.coeff = parse_complex(c_ref.get(), "term.coeff");
                }
                term.include_all_m = opt_bool(it, "include_all_m", false);
                is.coherent_terms.push_back(term);
            }
        }
    }
    return is;
}

PotentialConfig parse_pot_cfg(PyObject* obj) {
    PotentialConfig cfg;
    if (!obj || obj == Py_None) return cfg;
    if (PyRef v = get_item_opt(obj, "xc_model")) cfg.xc_model = parse_enum_obj(v.get(), cfg.xc_model, "xc_model");
    if (PyRef v = get_item_opt(obj, "mt_rule")) cfg.mt_rule = parse_enum_obj(v.get(), cfg.mt_rule, "mt_rule");
    if (PyRef v = get_item_opt(obj, "imfp_model")) cfg.imfp_model = parse_enum_obj(v.get(), cfg.imfp_model, "imfp_model");
    if (PyRef v = get_item_opt(obj, "v0_model")) cfg.v0_model = parse_enum_obj(v.get(), cfg.v0_model, "v0_model");
    if (PyRef v = get_item_any(obj, "emitter_screening", "screening")) {
        cfg.emitter_screening = parse_enum_obj(v.get(), cfg.emitter_screening, "emitter_screening");
    }
    cfg.imfp_override_A = opt_double(obj, "imfp_override_A", cfg.imfp_override_A);
    cfg.use_v_mt0_override = opt_bool(obj, "use_v_mt0_override", cfg.use_v_mt0_override);
    cfg.v_mt0_override_eV = opt_double(obj, "v_mt0_override_eV", cfg.v_mt0_override_eV);
    cfg.v0_override_eV = opt_double(obj, "v0_override_eV", cfg.v0_override_eV);
    cfg.scalar_relativistic = opt_bool(obj, "scalar_relativistic", cfg.scalar_relativistic);
    cfg.radial_grid_points = opt_int(obj, "radial_grid_points", cfg.radial_grid_points);
    cfg.r_min_A = opt_double(obj, "r_min_A", cfg.r_min_A);
    cfg.mattheiss_cutoff_A = opt_double(obj, "mattheiss_cutoff_A", cfg.mattheiss_cutoff_A);
    cfg.l_max = opt_int(obj, "l_max", cfg.l_max);
    cfg.l_max_thermal_pad = opt_int(obj, "l_max_thermal_pad", cfg.l_max_thermal_pad);
    cfg.adaptive_lmax = opt_bool(obj, "adaptive_lmax", cfg.adaptive_lmax);
    cfg.lmax_trunc_eps = opt_double(obj, "lmax_trunc_eps", cfg.lmax_trunc_eps);
    cfg.l_max_min = opt_int(obj, "l_max_min", cfg.l_max_min);
    if (PyRef v = get_item_opt(obj, "thermal_model")) {
        cfg.thermal_model = parse_enum_obj(v.get(), cfg.thermal_model, "thermal_model");
    }
    cfg.include_zpm = opt_bool(obj, "include_zpm", cfg.include_zpm);
    cfg.einstein_temp_K = opt_double(obj, "einstein_temp_K", cfg.einstein_temp_K);
    cfg.surface_debye_ratio = opt_double(obj, "surface_debye_ratio", cfg.surface_debye_ratio);
    cfg.surface_decay_length_A = opt_double(obj, "surface_decay_length_A", cfg.surface_decay_length_A);
    if (PyRef v = get_item_opt(obj, "device")) cfg.device = parse_enum_obj(v.get(), cfg.device, "device");
    return cfg;
}

PropagatorConfig parse_prop_cfg(PyObject* obj) {
    PropagatorConfig cfg;
    if (!obj || obj == Py_None) return cfg;
    if (PyRef v = get_item_any(obj, "mode", "propagator")) {
        cfg.mode = parse_enum_obj(v.get(), cfg.mode, "mode");
    }
    if (PyRef v = get_item_opt(obj, "precision")) cfg.precision = parse_enum_obj(v.get(), cfg.precision, "precision");
    if (PyRef v = get_item_opt(obj, "device")) cfg.device = parse_enum_obj(v.get(), cfg.device, "device");
    cfg.enable_k3_dedup = opt_bool(obj, "enable_k3_dedup", cfg.enable_k3_dedup);
    cfg.dedup_tol = opt_double(obj, "dedup_tol", cfg.dedup_tol);
    cfg.enable_k5_prune = opt_bool(obj, "enable_k5_prune", cfg.enable_k5_prune);
    cfg.prune_tau = opt_double(obj, "prune_tau", cfg.prune_tau);
    cfg.enable_k5_ltrunc = opt_bool(obj, "enable_k5_ltrunc", cfg.enable_k5_ltrunc);
    cfg.born_ltrunc_tol = opt_double(obj, "born_ltrunc_tol", cfg.born_ltrunc_tol);
    cfg.use_c2_taper = opt_bool(obj, "use_c2_taper", cfg.use_c2_taper);
    cfg.taper_rc_A = opt_double(obj, "taper_rc_A", cfg.taper_rc_A);
    cfg.taper_width_A = opt_double(obj, "taper_width_A", cfg.taper_width_A);
    cfg.enable_cdw_edges = opt_bool(obj, "enable_cdw_edges", cfg.enable_cdw_edges);
    cfg.cdw_damping_scale = opt_double(obj, "cdw_damping_scale", cfg.cdw_damping_scale);
    cfg.cdw_include_zpm = opt_bool(obj, "cdw_include_zpm", cfg.cdw_include_zpm);
    cfg.cdw_temperature_K = opt_double(obj, "cdw_temperature_K", cfg.cdw_temperature_K);
    cfg.near_neighbor_cutoff_factor = opt_double(obj, "near_neighbor_cutoff_factor", cfg.near_neighbor_cutoff_factor);
    cfg.shell_gemm_tol_A = opt_double(obj, "shell_gemm_tol_A", cfg.shell_gemm_tol_A);
    cfg.shell_min_batch = opt_int(obj, "shell_min_batch", cfg.shell_min_batch);
    cfg.shell_gemm_max_mb = opt_double(obj, "shell_gemm_max_mb", cfg.shell_gemm_max_mb);
    cfg.lattice_spacing_A = opt_double(obj, "lattice_spacing_A", cfg.lattice_spacing_A);
    cfg.ra_nu = opt_int(obj, "ra_nu", cfg.ra_nu);
    cfg.max_scattering_order = opt_int(obj, "max_scattering_order", cfg.max_scattering_order);
    cfg.edgedp_wynn_pade = opt_bool(obj, "edgedp_wynn_pade", cfg.edgedp_wynn_pade);
    cfg.edgedp_max_gb = opt_double(obj, "edgedp_max_gb", cfg.edgedp_max_gb);
    cfg.edgedp_ss_bootstrap = opt_bool(obj, "edgedp_ss_bootstrap", cfg.edgedp_ss_bootstrap);
    cfg.enable_su2_taylor_cluster = opt_bool(obj, "enable_su2_taylor_cluster", cfg.enable_su2_taylor_cluster);
    cfg.su2_taylor_tol = opt_double(obj, "su2_taylor_tol", cfg.su2_taylor_tol);
    cfg.edgedp_extrap_mode = opt_int(obj, "edgedp_extrap_mode", cfg.edgedp_extrap_mode);
    return cfg;
}

FmmConfig parse_fmm_cfg(PyObject* obj) {
    FmmConfig cfg;
    if (!obj || obj == Py_None) return cfg;
    cfg.leaf_max_atoms = opt_int(obj, "leaf_max_atoms", cfg.leaf_max_atoms);
    cfg.multipole_order = opt_int(obj, "multipole_order", cfg.multipole_order);
    cfg.fmm_eps = opt_double(obj, "fmm_eps", cfg.fmm_eps);
    cfg.mac_theta = opt_double(obj, "mac_theta", cfg.mac_theta);
    cfg.imfp_prune_tau = opt_double(obj, "imfp_prune_tau", cfg.imfp_prune_tau);
    if (PyRef v = get_item_opt(obj, "precision")) cfg.precision = parse_enum_obj(v.get(), cfg.precision, "precision");
    if (PyRef v = get_item_opt(obj, "device")) cfg.device = parse_enum_obj(v.get(), cfg.device, "device");
    return cfg;
}

SolverConfig parse_solv_cfg(PyObject* obj) {
    SolverConfig cfg;
    if (!obj || obj == Py_None) return cfg;
    if (PyRef v = get_item_opt(obj, "formulation")) cfg.formulation = parse_enum_obj(v.get(), cfg.formulation, "formulation");
    if (PyRef v = get_item_opt(obj, "method")) cfg.method = parse_enum_obj(v.get(), cfg.method, "method");
    if (PyRef v = get_item_opt(obj, "device")) cfg.device = parse_enum_obj(v.get(), cfg.device, "device");
    if (PyRef v = get_item_opt(obj, "precision")) cfg.precision = parse_enum_obj(v.get(), cfg.precision, "precision");
    cfg.thermal_tmatrix = opt_bool(obj, "thermal_tmatrix", cfg.thermal_tmatrix);
    cfg.tol = opt_double(obj, "tol", cfg.tol);
    cfg.gmres_restart = opt_int(obj, "gmres_restart", cfg.gmres_restart);
    cfg.max_iters = opt_int(obj, "max_iters", cfg.max_iters);
    cfg.max_refinement_steps = opt_int(obj, "max_refinement_steps", cfg.max_refinement_steps);
    cfg.refinement_tol = opt_double(obj, "refinement_tol", cfg.refinement_tol);
    cfg.fp16_refine = opt_bool(obj, "fp16_refine", cfg.fp16_refine);
    cfg.p2_core_atoms = opt_int(obj, "p2_core_atoms", cfg.p2_core_atoms);
    cfg.p3_order = opt_int(obj, "p3_order", cfg.p3_order);
    cfg.cbs_alpha_re = opt_double(obj, "cbs_alpha_re", cfg.cbs_alpha_re);
    cfg.cbs_alpha_im = opt_double(obj, "cbs_alpha_im", cfg.cbs_alpha_im);
    cfg.cbs_t_cutoff = opt_double(obj, "cbs_t_cutoff", cfg.cbs_t_cutoff);
    cfg.auto_dense_lu_max_n = opt_int(obj, "auto_dense_lu_max_n", cfg.auto_dense_lu_max_n);
    cfg.auto_rho_crossover = opt_double(obj, "auto_rho_crossover", cfg.auto_rho_crossover);
    cfg.warm_start = opt_bool(obj, "warm_start", cfg.warm_start);
    cfg.compute_I0_direct = opt_bool(obj, "compute_I0_direct", cfg.compute_I0_direct);
    cfg.compute_dwr_bound = opt_bool(obj, "compute_dwr_bound", cfg.compute_dwr_bound);
    cfg.use_diagonal_balancing = opt_bool(obj, "use_diagonal_balancing", cfg.use_diagonal_balancing);
    cfg.use_r0_start = opt_bool(obj, "use_r0_start", cfg.use_r0_start);
    cfg.adaptive_tol = opt_bool(obj, "adaptive_tol", cfg.adaptive_tol);
    cfg.warm_start_max_dE_eV = opt_double(obj, "warm_start_max_dE_eV", cfg.warm_start_max_dE_eV);
    cfg.pmg_l_coarse = opt_int(obj, "pmg_l_coarse", cfg.pmg_l_coarse);
    cfg.pmg_t_thresh = opt_double(obj, "pmg_t_thresh", cfg.pmg_t_thresh);
    cfg.sweep_group_size = opt_int(obj, "sweep_group_size", cfg.sweep_group_size);
    cfg.sweep_max_order = opt_int(obj, "sweep_max_order", cfg.sweep_max_order);
    cfg.sweep_omega = opt_double(obj, "sweep_omega", cfg.sweep_omega);
    cfg.omega_arnoldi_m = opt_int(obj, "omega_arnoldi_m", cfg.omega_arnoldi_m);
    cfg.dag_ordering = opt_int(obj, "dag_ordering", cfg.dag_ordering);
    cfg.dag_symmetric_sgs = opt_bool(obj, "dag_symmetric_sgs", cfg.dag_symmetric_sgs);
    cfg.dag_max_sweeps = opt_int(obj, "dag_max_sweeps", cfg.dag_max_sweeps);
    cfg.enable_reflection_symmetry =
        opt_bool(obj, "enable_reflection_symmetry", cfg.enable_reflection_symmetry);
    cfg.cbs_use_osnabrugge_shift =
        opt_bool(obj, "cbs_use_osnabrugge_shift", cfg.cbs_use_osnabrugge_shift);
    cfg.cocg_block_atoms = opt_int(obj, "cocg_block_atoms", cfg.cocg_block_atoms);
    cfg.pcocr_block_size = opt_int(obj, "pcocr_block_size", cfg.pcocr_block_size);
    cfg.pcocr_recycle_k = opt_int(obj, "pcocr_recycle_k", cfg.pcocr_recycle_k);
    cfg.star_root_atoms = opt_int(obj, "star_root_atoms", cfg.star_root_atoms);
    cfg.ramsauer_t_cutoff = opt_double(obj, "ramsauer_t_cutoff", cfg.ramsauer_t_cutoff);
    return cfg;
}

DetectorGrid parse_detector_grid(PyObject* obj) {
    if (!obj || obj == Py_None) throw std::invalid_argument("grid cannot be None");
    DetectorGrid grid;
    PyRef th_ref = get_item_any(obj, "theta_ext_deg", "theta_deg");
    PyRef ph_ref = get_item_any(obj, "phi_ext_deg", "phi_deg");
    if (!th_ref || !ph_ref) {
        throw std::invalid_argument("grid must provide theta_ext_deg and phi_ext_deg");
    }
    grid.theta_ext_deg = extract_1d_vec<double>(th_ref.get(), "grid.theta_ext_deg");
    grid.phi_ext_deg = extract_1d_vec<double>(ph_ref.get(), "grid.phi_ext_deg");
    if (grid.theta_ext_deg.size() != grid.phi_ext_deg.size()) {
        throw std::invalid_argument("grid theta_ext_deg and phi_ext_deg length mismatch");
    }
    return grid;
}

PostConfig parse_post_cfg(PyObject* obj) {
    PostConfig cfg;
    if (!obj || obj == Py_None) return cfg;
    if (PyRef v = get_item_opt(obj, "pol_mode")) cfg.pol_mode = parse_enum_obj(v.get(), cfg.pol_mode, "pol_mode");
    cfg.pol_theta_deg = opt_double(obj, "pol_theta_deg", cfg.pol_theta_deg);
    cfg.pol_phi_deg = opt_double(obj, "pol_phi_deg", cfg.pol_phi_deg);
    cfg.use_pol_vec = opt_bool(obj, "use_pol_vec", cfg.use_pol_vec);
    if (PyRef pv = get_item_opt(obj, "pol_vec")) {
        if (pv.get() != Py_None) {
            std::vector<c64> vec = extract_1d_vec<c64>(pv.get(), "post_cfg.pol_vec");
            if (vec.size() != 3) {
                throw std::invalid_argument("post_cfg.pol_vec must have length 3");
            }
            for (int i = 0; i < 3; ++i) cfg.pol_vec[i] = vec[i];
        }
    }
    cfg.light_theta_deg = opt_double(obj, "light_theta_deg", cfg.light_theta_deg);
    cfg.light_phi_deg = opt_double(obj, "light_phi_deg", cfg.light_phi_deg);
    cfg.light_pol_alpha_deg = opt_double(obj, "light_pol_alpha_deg", cfg.light_pol_alpha_deg);
    cfg.fixed_crystal = opt_bool(obj, "fixed_crystal", cfg.fixed_crystal);
    if (PyRef v = get_item_opt(obj, "barrier_model")) {
        cfg.barrier_model = parse_enum_obj(v.get(), cfg.barrier_model, "barrier_model");
    }
    cfg.jennings_z_im_A = opt_double(obj, "jennings_z_im_A", cfg.jennings_z_im_A);
    cfg.jennings_lambda_inv_A = opt_double(obj, "jennings_lambda_inv_A", cfg.jennings_lambda_inv_A);
    cfg.z_surf_softplus_tau_A = opt_double(obj, "z_surf_softplus_tau_A", cfg.z_surf_softplus_tau_A);
    cfg.apply_snell_jacobian = opt_bool(obj, "apply_snell_jacobian", cfg.apply_snell_jacobian);
    cfg.cone_sigma_deg = opt_double(obj, "cone_sigma_deg", cfg.cone_sigma_deg);
    cfg.farfield_dw = opt_bool(obj, "farfield_dw", cfg.farfield_dw);
    cfg.farfield_dw_correlated = opt_bool(obj, "farfield_dw_correlated", cfg.farfield_dw_correlated);
    cfg.store_detector_amps = opt_bool(obj, "store_detector_amps", cfg.store_detector_amps);
    cfg.store_per_emitter = opt_bool(obj, "store_per_emitter", cfg.store_per_emitter);
    if (PyRef v = get_item_opt(obj, "device")) cfg.device = parse_enum_obj(v.get(), cfg.device, "device");
    return cfg;
}

std::shared_ptr<DftGridData> parse_dft_grid_opt(PyObject* obj) {
    if (!obj || obj == Py_None) return nullptr;
    if (auto cap = try_get_capsule<DftGridData>(obj, "korringa.DftGridData")) {
        return cap;
    }
    auto dft = std::make_shared<DftGridData>();
    if (PyRef cell = get_item_opt(obj, "cell_A")) {
        std::vector<double> c = extract_1d_vec<double>(cell.get(), "dft_grid.cell_A");
        if (c.size() != 9) throw std::invalid_argument("dft_grid.cell_A must have 9 elements");
        for (int r = 0; r < 3; ++r) {
            for (int col = 0; col < 3; ++col) dft->cell_A[r][col] = c[r * 3 + col];
        }
    }
    if (PyRef orig = get_item_opt(obj, "origin_A")) {
        std::vector<double> o = extract_1d_vec<double>(orig.get(), "dft_grid.origin_A");
        if (o.size() != 3) throw std::invalid_argument("dft_grid.origin_A must have 3 elements");
        for (int i = 0; i < 3; ++i) dft->origin_A[i] = o[i];
    }
    dft->nx = opt_int(obj, "nx", 0);
    dft->ny = opt_int(obj, "ny", 0);
    dft->nz = opt_int(obj, "nz", 0);
    if (PyRef vt = get_item_opt(obj, "v_tot_eV")) {
        if (vt.get() != Py_None) {
            std::vector<npy_intp> sh;
            dft->v_tot_eV = extract_nd_vec<double>(vt.get(), sh, "dft_grid.v_tot_eV");
            if (sh.size() == 3 && (dft->nx <= 0 || dft->ny <= 0 || dft->nz <= 0)) {
                dft->nx = static_cast<int>(sh[0]);
                dft->ny = static_cast<int>(sh[1]);
                dft->nz = static_cast<int>(sh[2]);
            }
        }
    }
    if (PyRef rho = get_item_opt(obj, "rho_A3")) {
        if (rho.get() != Py_None) dft->rho_A3 = extract_1d_vec<double>(rho.get(), "dft_grid.rho_A3");
    }
    dft->v_mt0_eV = opt_double(obj, "v_mt0_eV", 0.0);
    dft->v_vac_eV = opt_double(obj, "v_vac_eV", 0.0);
    dft->v0_eV = opt_double(obj, "v0_eV", 10.0);
    dft->e_fermi_eV = opt_double(obj, "e_fermi_eV", 0.0);
    if (PyRef zb = get_item_opt(obj, "z_bar_A")) {
        if (zb.get() != Py_None) dft->z_bar_A = extract_1d_vec<double>(zb.get(), "dft_grid.z_bar_A");
    }
    if (PyRef vb = get_item_opt(obj, "v_bar_z_eV")) {
        if (vb.get() != Py_None) dft->v_bar_z_eV = extract_1d_vec<double>(vb.get(), "dft_grid.v_bar_z_eV");
    }
    if (PyRef pos_ref = get_item_any(obj, "positions", "positions_A")) {
        std::vector<npy_intp> sh;
        std::vector<double> pos = extract_nd_vec<double>(pos_ref.get(), sh, "dft_grid.positions");
        if (sh.size() == 2 && sh[1] == 3) {
            std::vector<int> zvec;
            if (PyRef zr = get_item_any(obj, "z_atomic", "Z")) {
                zvec = extract_1d_vec<int>(zr.get(), "dft_grid.z_atomic");
            }
            const int na = static_cast<int>(sh[0]);
            dft->atoms.resize(static_cast<size_t>(na));
            for (int a = 0; a < na; ++a) {
                dft->atoms[a].x = pos[static_cast<size_t>(a) * 3 + 0];
                dft->atoms[a].y = pos[static_cast<size_t>(a) * 3 + 1];
                dft->atoms[a].z = pos[static_cast<size_t>(a) * 3 + 2];
                dft->atoms[a].z_atomic = (a < static_cast<int>(zvec.size())) ? zvec[a] : 29;
            }
        }
    }
    return dft;
}

std::shared_ptr<ClusterPotentialData> parse_cluster_potential(PyObject* obj) {
    if (!obj || obj == Py_None) throw std::invalid_argument("pot cannot be None");
    if (auto cap = try_get_capsule<ClusterPotentialData>(obj, "korringa.ClusterPotentialData")) {
        return cap;
    }
    throw std::invalid_argument("pot must contain a valid ClusterPotentialData _handle from compute_potential");
}

std::shared_ptr<PhaseShiftTable> parse_phase_shifts(PyObject* obj) {
    if (!obj || obj == Py_None) throw std::invalid_argument("phases cannot be None");
    if (auto cap = try_get_capsule<PhaseShiftTable>(obj, "korringa.PhaseShiftTable")) {
        return cap;
    }

    auto ph = std::make_shared<PhaseShiftTable>();
    PyRef dl_ref = get_item_opt(obj, "delta_l");
    if (!dl_ref || dl_ref.get() == Py_None) {
        throw std::invalid_argument("Synthetic phases dict must provide 'delta_l'");
    }
    std::vector<npy_intp> dl_sh;
    ph->delta_l = extract_nd_vec<c64>(dl_ref.get(), dl_sh, "phases.delta_l");

    int nE = 0;
    if (PyRef e_ref = get_item_any(obj, "energies_ext_eV", "energies_eV")) {
        if (e_ref.get() != Py_None) {
            ph->energies_ext_eV = extract_1d_vec<double>(e_ref.get(), "phases.energies_ext_eV");
            nE = static_cast<int>(ph->energies_ext_eV.size());
        }
    }

    if (dl_sh.size() == 3) {
        if (nE == 0) nE = static_cast<int>(dl_sh[0]);
        ph->n_types = static_cast<int>(dl_sh[1]);
        ph->l_max = static_cast<int>(dl_sh[2]) - 1;
    } else if (dl_sh.size() == 2) {
        if (nE == 0) nE = static_cast<int>(dl_sh[0]);
        int nt_in = opt_int(obj, "n_types", 1);
        int lm_in = opt_int(obj, "l_max", -1);
        if (nt_in > 1 && lm_in >= 0 && dl_sh[1] == nt_in * (lm_in + 1)) {
            ph->n_types = nt_in;
            ph->l_max = lm_in;
        } else {
            ph->n_types = 1;
            ph->l_max = (lm_in >= 0) ? lm_in : (static_cast<int>(dl_sh[1]) - 1);
        }
    } else {
        throw std::invalid_argument("phases.delta_l must be 2D [nE, l_max+1] or 3D [nE, n_types, l_max+1]");
    }

    if (nE <= 0 || ph->n_types <= 0 || ph->l_max < 0) {
        throw std::invalid_argument("Invalid synthetic PhaseShiftTable dimensions");
    }
    if (ph->energies_ext_eV.empty()) {
        ph->energies_ext_eV.resize(nE, 100.0);
    } else if (static_cast<int>(ph->energies_ext_eV.size()) != nE) {
        throw std::invalid_argument("phases.energies_ext_eV length mismatch");
    }
    {
        const size_t expected_delta =
            static_cast<size_t>(nE) * static_cast<size_t>(ph->n_types) * static_cast<size_t>(ph->l_max + 1);
        if (ph->delta_l.size() != expected_delta) {
            throw std::invalid_argument(
                "phases.delta_l length does not match nE * n_types * (l_max + 1)");
        }
    }

    ph->v_mt0_eV = opt_double(obj, "v_mt0_eV", 0.0);
    ph->v0_eV = opt_double(obj, "v0_eV", 10.0, "V0_eV");

    if (PyRef v0e = get_item_opt(obj, "v0_per_energy_eV")) {
        if (v0e.get() != Py_None) {
            ph->v0_per_energy_eV = extract_1d_vec<double>(v0e.get(), "phases.v0_per_energy_eV");
        }
    }
    if (ph->v0_per_energy_eV.empty()) {
        ph->v0_per_energy_eV.assign(static_cast<size_t>(nE), ph->v0_eV);
    } else if (static_cast<int>(ph->v0_per_energy_eV.size()) != nE) {
        throw std::invalid_argument("phases.v0_per_energy_eV length does not match nE");
    }

    if (PyRef kt = get_item_opt(obj, "k_tilde")) {
        if (kt.get() != Py_None) ph->k_tilde = extract_1d_vec<c64>(kt.get(), "phases.k_tilde");
    }
    if (PyRef imf = get_item_opt(obj, "imfp_A")) {
        if (imf.get() != Py_None) ph->imfp_A = extract_1d_vec<double>(imf.get(), "phases.imfp_A");
    }
    if (!ph->imfp_A.empty() && static_cast<int>(ph->imfp_A.size()) != nE) {
        throw std::invalid_argument("phases.imfp_A length does not match nE");
    }
    if (ph->k_tilde.empty()) {
        ph->k_tilde.resize(static_cast<size_t>(nE));
        for (int ie = 0; ie < nE; ++ie) {
            double imfp = (ie < static_cast<int>(ph->imfp_A.size())) ? ph->imfp_A[ie] : 8.0;
            ph->k_tilde[ie] = compute_k_tilde(
                ph->energies_ext_eV[ie], ph->effective_v0(ie), ph->v_mt0_eV, imfp);
        }
    } else if (static_cast<int>(ph->k_tilde.size()) != nE) {
        throw std::invalid_argument("phases.k_tilde length does not match nE");
    }
    if (ph->imfp_A.empty()) {
        ph->imfp_A.resize(static_cast<size_t>(nE));
        for (int ie = 0; ie < nE; ++ie) {
            double ki = ph->k_tilde[ie].imag();
            ph->imfp_A[ie] = (ki > 1e-12) ? (0.5 / ki) : 1e30;
        }
    }

    if (PyRef a2t = get_item_opt(obj, "atom_to_type")) {
        if (a2t.get() != Py_None) ph->atom_to_type = extract_1d_vec<int>(a2t.get(), "phases.atom_to_type");
    }
    if (PyRef rm = get_item_opt(obj, "radial_dipole_minus")) {
        if (rm.get() != Py_None) {
            ph->radial_dipole_minus = extract_1d_vec<c64>(rm.get(), "phases.radial_dipole_minus");
        }
    }
    if (PyRef rp = get_item_opt(obj, "radial_dipole_plus")) {
        if (rp.get() != Py_None) {
            ph->radial_dipole_plus = extract_1d_vec<c64>(rp.get(), "phases.radial_dipole_plus");
        }
    }
    if (ph->radial_dipole_minus.empty()) {
        ph->radial_dipole_minus.assign(nE, c64(0.0, 0.0));
    } else if (static_cast<int>(ph->radial_dipole_minus.size()) != nE) {
        throw std::invalid_argument("phases.radial_dipole_minus length does not match nE");
    }
    if (ph->radial_dipole_plus.empty()) {
        ph->radial_dipole_plus.assign(nE, c64(1.0, 0.0));
    } else if (static_cast<int>(ph->radial_dipole_plus.size()) != nE) {
        throw std::invalid_argument("phases.radial_dipole_plus length does not match nE");
    }
    ph->has_radial = opt_bool(obj, "has_radial", true);

    return ph;
}

std::shared_ptr<TMatrixTable> parse_tmatrix(PyObject* obj) {
    if (!obj || obj == Py_None) throw std::invalid_argument("tmat cannot be None");
    if (auto cap = try_get_capsule<TMatrixTable>(obj, "korringa.TMatrixTable")) {
        return cap;
    }

    auto tm = std::make_shared<TMatrixTable>();
    if (PyRef e = get_item_any(obj, "energies_ext_eV", "energies_eV")) {
        if (e.get() != Py_None) tm->energies_ext_eV = extract_1d_vec<double>(e.get(), "tmat.energies_ext_eV");
    }
    tm->temperature_K = opt_double(obj, "temperature_K", 300.0);
    tm->n_types = opt_int(obj, "n_types", 1);
    tm->l_max = opt_int(obj, "l_max", -1);
    tm->v_mt0_eV = opt_double(obj, "v_mt0_eV", 0.0);
    tm->v0_eV = opt_double(obj, "v0_eV", 10.0, "V0_eV");

    if (PyRef tb = get_item_opt(obj, "t_bare")) {
        std::vector<npy_intp> sh;
        tm->t_bare = extract_nd_vec<c64>(tb.get(), sh, "tmat.t_bare");
        if (sh.size() == 3) {
            if (tm->energies_ext_eV.empty()) tm->energies_ext_eV.resize(sh[0], 100.0);
            tm->n_types = static_cast<int>(sh[1]);
            if (tm->l_max < 0) tm->l_max = static_cast<int>(sh[2]) - 1;
        }
    }
    if (PyRef th = get_item_opt(obj, "t_thermal")) {
        std::vector<npy_intp> sh;
        tm->t_thermal = extract_nd_vec<c64>(th.get(), sh, "tmat.t_thermal");
        if (tm->t_bare.empty()) tm->t_bare = tm->t_thermal;
        if (sh.size() == 3) {
            if (tm->energies_ext_eV.empty()) tm->energies_ext_eV.resize(sh[0], 100.0);
            tm->n_types = static_cast<int>(sh[1]);
            if (tm->l_max < 0) tm->l_max = static_cast<int>(sh[2]) - 1;
        }
    }
    if (tm->t_thermal.empty()) tm->t_thermal = tm->t_bare;
    if (tm->t_bare.empty()) throw std::invalid_argument("tmat must contain _handle or t_bare/t_thermal");

    if (PyRef v = get_item_opt(obj, "v0_per_energy_eV")) {
        if (v.get() != Py_None) tm->v0_per_energy_eV = extract_1d_vec<double>(v.get(), "tmat.v0_per_energy_eV");
    }
    if (PyRef v = get_item_opt(obj, "k_tilde")) {
        if (v.get() != Py_None) tm->k_tilde = extract_1d_vec<c64>(v.get(), "tmat.k_tilde");
    }
    if (PyRef v = get_item_opt(obj, "imfp_A")) {
        if (v.get() != Py_None) tm->imfp_A = extract_1d_vec<double>(v.get(), "tmat.imfp_A");
    }
    if (PyRef v = get_item_opt(obj, "atom_to_type")) {
        if (v.get() != Py_None) tm->atom_to_type = extract_1d_vec<int>(v.get(), "tmat.atom_to_type");
    }
    if (PyRef v = get_item_opt(obj, "u2_3d_A2")) {
        if (v.get() != Py_None) tm->u2_3d_A2 = extract_1d_vec<double>(v.get(), "tmat.u2_3d_A2");
    }
    if (PyRef v = get_item_opt(obj, "per_atom_lmax")) {
        if (v.get() != Py_None) tm->per_atom_lmax = extract_1d_vec<int>(v.get(), "tmat.per_atom_lmax");
    }
    if (PyRef v = get_item_opt(obj, "tail_t_norm")) {
        if (v.get() != Py_None) tm->tail_t_norm = extract_1d_vec<double>(v.get(), "tmat.tail_t_norm");
    }
    if (PyRef v = get_item_opt(obj, "radial_dipole_minus")) {
        if (v.get() != Py_None) tm->radial_dipole_minus = extract_1d_vec<c64>(v.get(), "tmat.radial_dipole_minus");
    }
    if (PyRef v = get_item_opt(obj, "radial_dipole_plus")) {
        if (v.get() != Py_None) tm->radial_dipole_plus = extract_1d_vec<c64>(v.get(), "tmat.radial_dipole_plus");
    }
    tm->has_radial = opt_bool(obj, "has_radial", true);
    return tm;
}

std::shared_ptr<RTRPlan> parse_rtr_plan(PyObject* obj) {
    if (auto cap = try_get_capsule<RTRPlan>(obj, "korringa.RTRPlan")) return cap;
    throw std::invalid_argument("plan must be a valid RTRPlan dict/_handle from build_rtr_plan");
}

std::shared_ptr<FmmPlan> parse_fmm_plan_opt(PyObject* obj) {
    if (!obj || obj == Py_None) return nullptr;
    if (auto cap = try_get_capsule<FmmPlan>(obj, "korringa.FmmPlan")) return cap;
    throw std::invalid_argument("fmm_plan must be None or a valid FmmPlan dict/_handle");
}

// ============================================================================
// C++ Struct Serializers -> Python dicts
// ============================================================================
PyObject* timings_to_dict(const StageTimings& t) {
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    dict_set_float(d, "potential_ms", t.potential_ms);
    dict_set_float(d, "phase_shifts_ms", t.phase_shifts_ms);
    dict_set_float(d, "tmatrix_ms", t.tmatrix_ms);
    dict_set_float(d, "propagator_build_ms", t.propagator_build_ms);
    dict_set_float(d, "fmm_build_ms", t.fmm_build_ms);
    dict_set_float(d, "preconditioner_ms", t.preconditioner_ms);
    dict_set_float(d, "solve_ms", t.solve_ms);
    dict_set_float(d, "post_ms", t.post_ms);
    dict_set_float(d, "total_ms", t.total_ms);
    dict_set_float(d, "host_rss_mib", t.host_rss_mib);
    dict_set_float(d, "gpu_vram_mib", t.gpu_vram_mib);
    dict_set_int(d, "iterations", t.iterations);
    dict_set_int(d, "restart_cycles", t.restart_cycles);
    dict_set_float(d, "final_rel_residual", t.final_rel_residual);
    dict_set_float(d, "estimated_spectral_radius", t.estimated_spectral_radius);
    dict_set_str(d, "requested_method", t.requested_method);
    dict_set_str(d, "method_used", t.method_used);
    dict_set_str(d, "device_used", t.device_used);
    dict_set_str(d, "precision_used", t.precision_used);
    dict_set_str(d, "fallback_reason", t.fallback_reason);
    dict_set_str(d, "formulation_used", t.formulation_used);
    dict_set_str(d, "propagator_used", t.propagator_used);
    dict_set_str(d, "simd_isa_used", t.simd_isa_used);
    return d;
}

PyObject* cert_to_dict(const ErrorCertificate& c) {
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    dict_set_float(d, "krylov_rel_residual", c.krylov_rel_residual);
    dict_set_float(d, "lmax_truncation_bound", c.lmax_truncation_bound);
    dict_set_float(d, "fmm_multipole_bound", c.fmm_multipole_bound);
    dict_set_float(d, "total_estimated_bound", c.total_estimated_bound);
    dict_set_float(d, "dof_compression_ratio", c.dof_compression_ratio);
    dict_set_int(d, "lmax_min_used", c.lmax_min_used);
    dict_set_int(d, "lmax_max_used", c.lmax_max_used);
    dict_set_float(d, "dwr_functional_bound", c.dwr_functional_bound);
    return d;
}

PyObject* phase_table_to_dict(const std::shared_ptr<PhaseShiftTable>& ph,
                              const StageTimings* timings = nullptr) {
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    const npy_intp nE = ph->n_energies();
    const npy_intp nT = ph->n_types;
    const npy_intp nL = ph->stride_l();
    dict_set_steal(d, "_handle", make_shared_capsule(ph, "korringa.PhaseShiftTable"));
    dict_set_int(d, "n_types", ph->n_types);
    dict_set_int(d, "l_max", ph->l_max);
    dict_set_float(d, "v_mt0_eV", ph->v_mt0_eV);
    dict_set_float(d, "v0_eV", ph->v0_eV);
    dict_set_steal(d, "energies_ext_eV",
                   vec_to_np1d(ph->energies_ext_eV.data(), ph->energies_ext_eV.size(), NPY_DOUBLE));
    dict_set_steal(d, "v0_per_energy_eV",
                   vec_to_np1d(ph->v0_per_energy_eV.data(), ph->v0_per_energy_eV.size(), NPY_DOUBLE));
    dict_set_steal(d, "k_tilde", vec_to_np1d(ph->k_tilde.data(), ph->k_tilde.size(), NPY_COMPLEX128));
    dict_set_steal(d, "imfp_A", vec_to_np1d(ph->imfp_A.data(), ph->imfp_A.size(), NPY_DOUBLE));
    dict_set_steal(d, "atom_to_type",
                   vec_to_np1d(ph->atom_to_type.data(), ph->atom_to_type.size(), NPY_INT32));
    dict_set_steal(d, "delta_l", vec_to_np3d(ph->delta_l.data(), nE, nT, nL, NPY_COMPLEX128));
    dict_set_steal(d, "radial_dipole_minus",
                   vec_to_np1d(ph->radial_dipole_minus.data(), ph->radial_dipole_minus.size(), NPY_COMPLEX128));
    dict_set_steal(d, "radial_dipole_plus",
                   vec_to_np1d(ph->radial_dipole_plus.data(), ph->radial_dipole_plus.size(), NPY_COMPLEX128));
    dict_set_steal(d, "has_radial", PyBool_FromLong(ph->has_radial ? 1 : 0));
    if (timings) dict_set_steal(d, "timings", timings_to_dict(*timings));
    return d;
}

PyObject* tmatrix_table_to_dict(const std::shared_ptr<TMatrixTable>& tm,
                                const StageTimings* timings = nullptr) {
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    const npy_intp nE = tm->n_energies();
    const npy_intp nT = tm->n_types;
    const npy_intp nL = tm->stride_l();
    dict_set_steal(d, "_handle", make_shared_capsule(tm, "korringa.TMatrixTable"));
    dict_set_float(d, "temperature_K", tm->temperature_K);
    dict_set_int(d, "n_types", tm->n_types);
    dict_set_int(d, "l_max", tm->l_max);
    dict_set_float(d, "v_mt0_eV", tm->v_mt0_eV);
    dict_set_float(d, "v0_eV", tm->v0_eV);
    dict_set_steal(d, "energies_ext_eV",
                   vec_to_np1d(tm->energies_ext_eV.data(), tm->energies_ext_eV.size(), NPY_DOUBLE));
    dict_set_steal(d, "v0_per_energy_eV",
                   vec_to_np1d(tm->v0_per_energy_eV.data(), tm->v0_per_energy_eV.size(), NPY_DOUBLE));
    dict_set_steal(d, "k_tilde", vec_to_np1d(tm->k_tilde.data(), tm->k_tilde.size(), NPY_COMPLEX128));
    dict_set_steal(d, "imfp_A", vec_to_np1d(tm->imfp_A.data(), tm->imfp_A.size(), NPY_DOUBLE));
    dict_set_steal(d, "atom_to_type",
                   vec_to_np1d(tm->atom_to_type.data(), tm->atom_to_type.size(), NPY_INT32));
    dict_set_steal(d, "u2_3d_A2", vec_to_np1d(tm->u2_3d_A2.data(), tm->u2_3d_A2.size(), NPY_DOUBLE));
    dict_set_steal(d, "t_bare", vec_to_np3d(tm->t_bare.data(), nE, nT, nL, NPY_COMPLEX128));
    dict_set_steal(d, "t_thermal", vec_to_np3d(tm->t_thermal.data(), nE, nT, nL, NPY_COMPLEX128));
    dict_set_steal(d, "per_atom_lmax",
                   vec_to_np1d(tm->per_atom_lmax.data(), tm->per_atom_lmax.size(), NPY_INT32));
    dict_set_steal(d, "tail_t_norm",
                   vec_to_np1d(tm->tail_t_norm.data(), tm->tail_t_norm.size(), NPY_DOUBLE));
    dict_set_steal(d, "radial_dipole_minus",
                   vec_to_np1d(tm->radial_dipole_minus.data(), tm->radial_dipole_minus.size(), NPY_COMPLEX128));
    dict_set_steal(d, "radial_dipole_plus",
                   vec_to_np1d(tm->radial_dipole_plus.data(), tm->radial_dipole_plus.size(), NPY_COMPLEX128));
    dict_set_steal(d, "has_radial", PyBool_FromLong(tm->has_radial ? 1 : 0));
    if (timings) dict_set_steal(d, "timings", timings_to_dict(*timings));
    return d;
}

PyObject* rtr_plan_to_dict(const std::shared_ptr<RTRPlan>& plan,
                           const StageTimings* timings = nullptr) {
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    dict_set_steal(d, "_handle", make_shared_capsule(plan, "korringa.RTRPlan"));
    dict_set_int(d, "n_atoms", plan->n_atoms);
    dict_set_int(d, "max_lmax", plan->max_lmax);
    dict_set_int(d, "n_dim", plan->n_dim);
    dict_set_int(d, "n_edges", plan->n_edges);
    dict_set_int(d, "n_nn_edges", plan->n_nn_edges);
    dict_set_int(d, "n_unique_r", plan->n_unique_r);
    dict_set_int(d, "n_unique_theta", plan->n_unique_theta);
    dict_set_int(d, "n_bond_shells", static_cast<long>(plan->bond_shells.size()));
    dict_set_float(d, "r_nn_A", plan->r_nn_A);
    dict_set_float(d, "prune_ratio", plan->prune_ratio);
    dict_set_float(d, "dof_compression_ratio", plan->dof_compression_ratio);
    dict_set_float(d, "lattice_spacing_A", plan->lattice_spacing_A);
    dict_set_steal(d, "atom_lmax", vec_to_np1d(plan->atom_lmax.data(), plan->atom_lmax.size(), NPY_INT32));
    dict_set_steal(d, "atom_offset", vec_to_np1d(plan->atom_offset.data(), plan->atom_offset.size(), NPY_INT32));
    if (timings) dict_set_steal(d, "timings", timings_to_dict(*timings));
    return d;
}

PyObject* fmm_plan_to_dict(const std::shared_ptr<FmmPlan>& fmm,
                           const StageTimings* timings = nullptr) {
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    dict_set_steal(d, "_handle", make_shared_capsule(fmm, "korringa.FmmPlan"));
    dict_set_int(d, "n_atoms", fmm->n_atoms);
    dict_set_int(d, "max_lmax", fmm->max_lmax);
    dict_set_int(d, "n_dim", fmm->n_dim);
    dict_set_int(d, "max_p", fmm->max_p);
    dict_set_int(d, "n_levels", fmm->n_levels);
    dict_set_int(d, "n_boxes", static_cast<long>(fmm->boxes.size()));
    dict_set_int(d, "n_m2l_pairs", static_cast<long>(fmm->m2l_pairs.size()));
    dict_set_int(d, "n_near_edges", fmm->near_plan ? fmm->near_plan->n_edges : 0);
    dict_set_float(d, "multipole_error_bound", fmm->multipole_error_bound);
    dict_set_steal(d, "atom_lmax", vec_to_np1d(fmm->atom_lmax.data(), fmm->atom_lmax.size(), NPY_INT32));
    dict_set_steal(d, "atom_offset", vec_to_np1d(fmm->atom_offset.data(), fmm->atom_offset.size(), NPY_INT32));
    if (timings) dict_set_steal(d, "timings", timings_to_dict(*timings));
    return d;
}

PyObject* post_result_to_dict(const PostResult& pr) {
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    const npy_intp nAng = static_cast<npy_intp>(pr.intensity.size());
    dict_set_float(d, "energy_ext_eV", pr.energy_ext_eV);
    dict_set_steal(d, "intensity", vec_to_np1d(pr.intensity.data(), pr.intensity.size(), NPY_DOUBLE));
    dict_set_steal(d, "intensity_direct",
                   vec_to_np1d(pr.intensity_direct.data(), pr.intensity_direct.size(), NPY_DOUBLE));
    dict_set_steal(d, "chi", vec_to_np1d(pr.chi.data(), pr.chi.size(), NPY_DOUBLE));
    if (!pr.per_emitter_intensity.empty() && nAng > 0) {
        npy_intp nEmit = static_cast<npy_intp>(pr.per_emitter_intensity.size()) / nAng;
        dict_set_steal(d, "per_emitter_intensity",
                       vec_to_np2d(pr.per_emitter_intensity.data(), nEmit, nAng, NPY_DOUBLE));
    }
    if (!pr.detector_amps.empty() && nAng > 0) {
        npy_intp q = static_cast<npy_intp>(pr.detector_amps.size()) / nAng;
        dict_set_steal(d, "detector_amps",
                       vec_to_np2d(pr.detector_amps.data(), nAng, q, NPY_COMPLEX128));
    }
    dict_set_steal(d, "certificate", cert_to_dict(pr.certificate));
    dict_set_steal(d, "timings", timings_to_dict(pr.timings));
    return d;
}

PyObject* solver_output_to_dict(const SolverOutput& out, bool is_reciprocity) {
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    dict_set_int(d, "n_atoms", out.n_atoms);
    dict_set_int(d, "n_dim", out.n_dim);
    dict_set_int(d, "q_rhs", out.q_rhs);
    dict_set_str(d, "formulation_used", enum_to_str(out.formulation_used));

    PyObject* arr_tot = vec_to_np2d(out.C_total.data(), out.n_dim, out.q_rhs, NPY_COMPLEX128);
    if (!arr_tot) {
        Py_DECREF(d);
        return nullptr;
    }
    PyDict_SetItemString(d, "C_total", arr_tot);
    if (is_reciprocity) {
        PyDict_SetItemString(d, "W_reciprocity", arr_tot);
    }
    Py_DECREF(arr_tot);

    if (!out.C_direct.empty()) {
        dict_set_steal(d, "C_direct",
                       vec_to_np2d(out.C_direct.data(), out.n_dim, out.q_rhs, NPY_COMPLEX128));
    }
    dict_set_steal(d, "certificate", cert_to_dict(out.certificate));
    dict_set_steal(d, "timings", timings_to_dict(out.timings));
    return d;
}

void resolve_atom_layout_from_cluster_tmat(const ClusterSpec& cluster,
                                           const TMatrixTable& tmat,
                                           int energy_idx,
                                           std::vector<int>& atom_lmax,
                                           std::vector<int>& atom_offset) {
    const int n_at = cluster.n_atoms();
    atom_lmax.resize(n_at);
    atom_offset.resize(n_at + 1, 0);
    for (int a = 0; a < n_at; ++a) {
        int l_site = !tmat.per_atom_lmax.empty()
                         ? tmat.atom_effective_lmax(energy_idx, a, n_at)
                         : cluster.atom_lmax(a);
        atom_lmax[a] = l_site;
        atom_offset[a + 1] = atom_offset[a] + n_channels(l_site);
    }
}

void resolve_opt_layout_args(PyObject* lmax_obj,
                             PyObject* offset_obj,
                             const ClusterSpec& cluster,
                             const TMatrixTable& tmat,
                             int energy_idx,
                             std::vector<int>& atom_lmax,
                             std::vector<int>& atom_offset) {
    if (lmax_obj && lmax_obj != Py_None && offset_obj && offset_obj != Py_None) {
        atom_lmax = extract_1d_vec<int>(lmax_obj, "atom_lmax");
        atom_offset = extract_1d_vec<int>(offset_obj, "atom_offset");
        return;
    }
    resolve_atom_layout_from_cluster_tmat(cluster, tmat, energy_idx, atom_lmax, atom_offset);
}

// Translate std::exception cleanly back into Python
PyObject* handle_cpp_exception() {
    try {
        throw;
    } catch (const std::out_of_range& e) {
        PyErr_SetString(PyExc_IndexError, e.what());
    } catch (const std::invalid_argument& e) {
        PyErr_SetString(PyExc_ValueError, e.what());
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "Unknown C++ exception in _korringa");
    }
    return nullptr;
}

// ============================================================================
// Exposed Python Module Functions
// ============================================================================
static PyObject* py_compute_potential(PyObject*, PyObject* args, PyObject* kwargs) {
    PyObject *cl_obj = nullptr, *init_obj = nullptr, *pot_obj = Py_None, *dft_obj = Py_None;
    static const char* kw[] = {"cluster", "init_state", "pot_cfg", "dft_grid", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|OO:compute_potential",
                                     const_cast<char**>(kw),
                                     &cl_obj, &init_obj, &pot_obj, &dft_obj)) {
        return nullptr;
    }
    try {
        ClusterSpec cluster = parse_cluster(cl_obj);
        InitialStateSpec init_state = parse_initial_state(init_obj);
        PotentialConfig pot_cfg = parse_pot_cfg(pot_obj);
        std::shared_ptr<DftGridData> dft = parse_dft_grid_opt(dft_obj);
        StageTimings timings{};
        std::shared_ptr<ClusterPotentialData> pot;
        {
            AllowThreadsGuard gil;
            pot = std::make_shared<ClusterPotentialData>(
                build_cluster_potential(cluster, init_state, pot_cfg, dft.get(), &timings));
        }

        std::vector<double> r_mt(pot->species_pots.size());
        for (size_t i = 0; i < pot->species_pots.size(); ++i) r_mt[i] = pot->species_pots[i].r_mt_A;

        PyObject* out = PyDict_New();
        if (!out) return nullptr;
        dict_set_steal(out, "_handle", make_shared_capsule(pot, "korringa.ClusterPotentialData"));
        dict_set_float(out, "v_mt0_eV", pot->v_mt0_eV);
        dict_set_float(out, "v0_eV", pot->v0_eV);
        dict_set_float(out, "r_s_avg", pot->r_s_avg);
        dict_set_steal(out, "r_mt_A", vec_to_np1d(r_mt.data(), r_mt.size(), NPY_DOUBLE));
        dict_set_steal(out, "atom_to_type",
                       vec_to_np1d(pot->atom_to_type.data(), pot->atom_to_type.size(), NPY_INT32));
        dict_set_steal(out, "timings", timings_to_dict(timings));
        return out;
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_compute_phase_shifts(PyObject*, PyObject* args, PyObject* kwargs) {
    PyObject *cl_obj = nullptr, *pot_data_obj = nullptr, *init_obj = nullptr;
    PyObject *energies_obj = nullptr, *pot_cfg_obj = Py_None;
    static const char* kw[] = {"cluster", "pot", "init_state", "energies", "pot_cfg", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOOO|O:compute_phase_shifts",
                                     const_cast<char**>(kw),
                                     &cl_obj, &pot_data_obj, &init_obj, &energies_obj, &pot_cfg_obj)) {
        return nullptr;
    }
    try {
        ClusterSpec cluster = parse_cluster(cl_obj);
        auto pot = parse_cluster_potential(pot_data_obj);
        InitialStateSpec init_state = parse_initial_state(init_obj);
        std::vector<double> energies = extract_1d_vec<double>(energies_obj, "energies");
        PotentialConfig pot_cfg = parse_pot_cfg(pot_cfg_obj);
        StageTimings timings{};
        std::shared_ptr<PhaseShiftTable> phases;
        {
            AllowThreadsGuard gil;
            phases = std::make_shared<PhaseShiftTable>(
                compute_phase_shifts(cluster, *pot, init_state, energies, pot_cfg, &timings));
        }
        return phase_table_to_dict(phases, &timings);
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_compute_tmatrix(PyObject*, PyObject* args, PyObject* kwargs) {
    PyObject *ph_obj = nullptr, *cl_obj = nullptr, *pot_cfg_obj = Py_None, *temp_obj = Py_None;
    int thermal_enabled = 1;
    static const char* kw[] = {"phases", "cluster", "pot_cfg", "temperature_K", "thermal_enabled", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|OOp:compute_tmatrix",
                                     const_cast<char**>(kw),
                                     &ph_obj, &cl_obj, &pot_cfg_obj, &temp_obj, &thermal_enabled)) {
        return nullptr;
    }
    try {
        auto phases = parse_phase_shifts(ph_obj);
        ClusterSpec cluster = parse_cluster(cl_obj);
        PotentialConfig pot_cfg = parse_pot_cfg(pot_cfg_obj);
        double temp_K = (temp_obj == nullptr || temp_obj == Py_None)
                            ? cluster.temperature_K
                            : parse_double(temp_obj, "temperature_K");
        StageTimings timings{};
        std::shared_ptr<TMatrixTable> tmat;
        {
            AllowThreadsGuard gil;
            tmat = std::make_shared<TMatrixTable>(
                compute_tmatrix(*phases, cluster, pot_cfg, temp_K, thermal_enabled != 0, &timings));
        }
        return tmatrix_table_to_dict(tmat, &timings);
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_parse_phagen(PyObject*, PyObject* args, PyObject* kwargs) {
    const char* path = nullptr;
    int l_max_target = -1;
    static const char* kw[] = {"path", "l_max_target", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "s|i:parse_phagen",
                                     const_cast<char**>(kw), &path, &l_max_target)) {
        return nullptr;
    }
    try {
        std::string p(path);
        std::shared_ptr<PhaseShiftTable> ph;
        {
            AllowThreadsGuard gil;
            ph = std::make_shared<PhaseShiftTable>(parse_phagen_file(p, l_max_target));
        }
        return phase_table_to_dict(ph, nullptr);
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_parse_edac(PyObject*, PyObject* args, PyObject* kwargs) {
    const char* path = nullptr;
    int l_max_target = -1;
    static const char* kw[] = {"path", "l_max_target", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "s|i:parse_edac",
                                     const_cast<char**>(kw), &path, &l_max_target)) {
        return nullptr;
    }
    try {
        std::string p(path);
        std::shared_ptr<PhaseShiftTable> ph;
        {
            AllowThreadsGuard gil;
            ph = std::make_shared<PhaseShiftTable>(parse_edac_phase_file(p, l_max_target));
        }
        return phase_table_to_dict(ph, nullptr);
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_parse_cube_dft(PyObject*, PyObject* args, PyObject* kwargs) {
    const char* vtot_path = nullptr;
    const char* rho_path = "";
    static const char* kw[] = {"vtot_path", "rho_path", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "s|s:parse_cube_dft",
                                     const_cast<char**>(kw), &vtot_path, &rho_path)) {
        return nullptr;
    }
    try {
        std::string vp(vtot_path), rp(rho_path ? rho_path : "");
        std::shared_ptr<DftGridData> dft;
        {
            AllowThreadsGuard gil;
            dft = std::make_shared<DftGridData>(parse_cube_dft_file(vp, rp));
        }

        PyObject* d = PyDict_New();
        if (!d) return nullptr;
        dict_set_steal(d, "_handle", make_shared_capsule(dft, "korringa.DftGridData"));
        dict_set_int(d, "nx", dft->nx);
        dict_set_int(d, "ny", dft->ny);
        dict_set_int(d, "nz", dft->nz);
        dict_set_float(d, "v_mt0_eV", dft->v_mt0_eV);
        dict_set_float(d, "v_vac_eV", dft->v_vac_eV);
        dict_set_float(d, "v0_eV", dft->v0_eV);
        dict_set_float(d, "e_fermi_eV", dft->e_fermi_eV);
        dict_set_steal(d, "cell_A", vec_to_np2d(&dft->cell_A[0][0], 3, 3, NPY_DOUBLE));
        dict_set_steal(d, "origin_A", vec_to_np1d(dft->origin_A, 3, NPY_DOUBLE));
        dict_set_steal(d, "z_bar_A", vec_to_np1d(dft->z_bar_A.data(), dft->z_bar_A.size(), NPY_DOUBLE));
        dict_set_steal(d, "v_bar_z_eV",
                       vec_to_np1d(dft->v_bar_z_eV.data(), dft->v_bar_z_eV.size(), NPY_DOUBLE));
        if (!dft->v_tot_eV.empty() && dft->nx > 0 && dft->ny > 0 && dft->nz > 0) {
            dict_set_steal(d, "v_tot_eV",
                           vec_to_np3d(dft->v_tot_eV.data(), dft->nx, dft->ny, dft->nz, NPY_DOUBLE));
        }
        if (!dft->rho_A3.empty() && dft->nx > 0 && dft->ny > 0 && dft->nz > 0) {
            dict_set_steal(d, "rho_A3",
                           vec_to_np3d(dft->rho_A3.data(), dft->nx, dft->ny, dft->nz, NPY_DOUBLE));
        }
        return d;
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_build_rtr_plan(PyObject*, PyObject* args, PyObject* kwargs) {
    PyObject *cl_obj = nullptr, *k_obj = nullptr, *prop_obj = Py_None, *tm_obj = Py_None;
    int energy_idx = 0;
    static const char* kw[] = {"cluster", "k_tilde", "prop_cfg", "tmat", "energy_idx", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|OOi:build_rtr_plan",
                                     const_cast<char**>(kw),
                                     &cl_obj, &k_obj, &prop_obj, &tm_obj, &energy_idx)) {
        return nullptr;
    }
    try {
        ClusterSpec cluster = parse_cluster(cl_obj);
        c64 k_tilde = parse_complex(k_obj, "k_tilde");
        PropagatorConfig prop_cfg = parse_prop_cfg(prop_obj);
        std::shared_ptr<TMatrixTable> tmat;
        if (tm_obj && tm_obj != Py_None) tmat = parse_tmatrix(tm_obj);
        StageTimings timings{};
        std::shared_ptr<RTRPlan> plan;
        {
            AllowThreadsGuard gil;
            plan = build_rtr_plan(cluster, k_tilde, prop_cfg, tmat.get(), energy_idx, &timings);
        }
        return rtr_plan_to_dict(plan, &timings);
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_update_rtr_energy(PyObject*, PyObject* args, PyObject* kwargs) {
    PyObject *plan_obj = nullptr, *cl_obj = nullptr, *k_obj = nullptr;
    PyObject *prop_obj = Py_None, *tm_obj = Py_None;
    int energy_idx = 0;
    static const char* kw[] = {"plan", "cluster", "k_tilde", "prop_cfg", "tmat", "energy_idx", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOO|OOi:update_rtr_energy",
                                     const_cast<char**>(kw),
                                     &plan_obj, &cl_obj, &k_obj, &prop_obj, &tm_obj, &energy_idx)) {
        return nullptr;
    }
    try {
        auto plan = parse_rtr_plan(plan_obj);
        ClusterSpec cluster = parse_cluster(cl_obj);
        c64 k_tilde = parse_complex(k_obj, "k_tilde");
        PropagatorConfig prop_cfg = parse_prop_cfg(prop_obj);
        std::shared_ptr<TMatrixTable> tmat;
        if (tm_obj && tm_obj != Py_None) tmat = parse_tmatrix(tm_obj);
        {
            AllowThreadsGuard gil;
            update_rtr_energy(*plan, cluster, k_tilde, prop_cfg, tmat.get(), energy_idx);
        }
        return rtr_plan_to_dict(plan, nullptr);
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_apply_g0(PyObject*, PyObject* args, PyObject* kwargs) {
    PyObject *plan_obj = nullptr, *x_obj = nullptr, *dev_obj = Py_None;
    int transpose = 0, conjugate = 0;
    static const char* kw[] = {"plan", "x", "transpose", "conjugate", "device", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|ppO:apply_g0",
                                     const_cast<char**>(kw),
                                     &plan_obj, &x_obj, &transpose, &conjugate, &dev_obj)) {
        return nullptr;
    }
    try {
        if (auto fmm = try_get_capsule<FmmPlan>(plan_obj, "korringa.FmmPlan")) {
            std::vector<npy_intp> sh;
            std::vector<c64> X = extract_nd_vec<c64>(x_obj, sh, "x");
            if (sh.size() != 1 && sh.size() != 2) {
                throw std::invalid_argument(
                    "apply_g0: x must be a 1D [n_dim] or 2D [n_dim, q] complex128 array");
            }
            if (sh[0] != static_cast<npy_intp>(fmm->n_dim)) {
                throw std::invalid_argument("apply_g0: x.shape[0] does not match plan.n_dim");
            }
            const npy_intp n_dim = sh[0];
            const npy_intp q = (sh.size() == 1) ? 1 : sh[1];
            (void)parse_enum_obj<DeviceMode>(dev_obj, DeviceMode::Auto, "device");
            if (q == 0 || n_dim == 0) {
                if (sh.size() == 1) {
                    return vec_to_np1d<c64>(nullptr, static_cast<size_t>(n_dim), NPY_COMPLEX128);
                }
                return vec_to_np2d<c64>(nullptr, n_dim, q, NPY_COMPLEX128);
            }
            std::vector<c64> Y(static_cast<size_t>(n_dim) * static_cast<size_t>(q), c64(0.0, 0.0));
            {
                AllowThreadsGuard gil;
                apply_g0_fmm(*fmm, X.data(), Y.data(), static_cast<int>(q),
                             transpose != 0, conjugate != 0);
            }
            if (sh.size() == 1) {
                return vec_to_np1d(Y.data(), static_cast<size_t>(n_dim), NPY_COMPLEX128);
            }
            return vec_to_np2d(Y.data(), n_dim, q, NPY_COMPLEX128);
        }

        auto plan = parse_rtr_plan(plan_obj);
        std::vector<npy_intp> sh;
        std::vector<c64> X = extract_nd_vec<c64>(x_obj, sh, "x");
        if (sh.size() != 1 && sh.size() != 2) {
            throw std::invalid_argument(
                "apply_g0: x must be a 1D [n_dim] or 2D [n_dim, q] complex128 array");
        }
        if (sh[0] != static_cast<npy_intp>(plan->n_dim)) {
            throw std::invalid_argument("apply_g0: x.shape[0] does not match plan.n_dim");
        }
        const npy_intp n_dim = sh[0];
        const npy_intp q = (sh.size() == 1) ? 1 : sh[1];
        DeviceMode dev = parse_enum_obj<DeviceMode>(dev_obj, DeviceMode::Auto, "device");
        if (q == 0 || n_dim == 0) {
            if (sh.size() == 1) {
                return vec_to_np1d<c64>(nullptr, static_cast<size_t>(n_dim), NPY_COMPLEX128);
            }
            return vec_to_np2d<c64>(nullptr, n_dim, q, NPY_COMPLEX128);
        }

        std::vector<c64> Y(static_cast<size_t>(n_dim) * static_cast<size_t>(q), c64(0.0, 0.0));
        {
            AllowThreadsGuard gil;
            bool used_gpu = false;
            if (dev == DeviceMode::GPU && cuda_available()) {
                const CudaBackendOps* ops = get_cuda_backend();
                if (ops && ops->apply_g0_host_f64) {
                    used_gpu = ops->apply_g0_host_f64(
                        *plan, X.data(), Y.data(), static_cast<int>(q),
                        transpose != 0, conjugate != 0);
                }
            }
            if (!used_gpu) {
                apply_g0_cpu_f64(*plan, X.data(), Y.data(), static_cast<int>(q),
                                 transpose != 0, conjugate != 0);
            }
        }
        if (sh.size() == 1) {
            return vec_to_np1d(Y.data(), static_cast<size_t>(n_dim), NPY_COMPLEX128);
        }
        return vec_to_np2d(Y.data(), n_dim, q, NPY_COMPLEX128);
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_build_fmm_plan(PyObject*, PyObject* args, PyObject* kwargs) {
    PyObject *cl_obj = nullptr, *k_obj = nullptr, *fmm_obj = Py_None;
    PyObject *prop_obj = Py_None, *tm_obj = Py_None;
    int energy_idx = 0;
    static const char* kw[] = {"cluster", "k_tilde", "fmm_cfg", "prop_cfg", "tmat", "energy_idx", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|OOOi:build_fmm_plan",
                                     const_cast<char**>(kw),
                                     &cl_obj, &k_obj, &fmm_obj, &prop_obj, &tm_obj, &energy_idx)) {
        return nullptr;
    }
    try {
        ClusterSpec cluster = parse_cluster(cl_obj);
        c64 k_tilde = parse_complex(k_obj, "k_tilde");
        FmmConfig fmm_cfg = parse_fmm_cfg(fmm_obj);
        PropagatorConfig prop_cfg = parse_prop_cfg(prop_obj);
        std::shared_ptr<TMatrixTable> tmat;
        if (tm_obj && tm_obj != Py_None) tmat = parse_tmatrix(tm_obj);
        StageTimings timings{};
        std::shared_ptr<FmmPlan> fmm;
        {
            AllowThreadsGuard gil;
            fmm = build_fmm_plan(cluster, k_tilde, fmm_cfg, prop_cfg, tmat.get(), energy_idx, &timings);
        }
        return fmm_plan_to_dict(fmm, &timings);
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_update_fmm_energy(PyObject*, PyObject* args, PyObject* kwargs) {
    PyObject *fmm_plan_obj = nullptr, *cl_obj = nullptr, *k_obj = nullptr;
    PyObject *fmm_cfg_obj = Py_None, *prop_obj = Py_None, *tm_obj = Py_None;
    int energy_idx = 0;
    static const char* kw[] = {"fmm_plan", "cluster", "k_tilde", "fmm_cfg", "prop_cfg", "tmat", "energy_idx", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOO|OOOi:update_fmm_energy",
                                     const_cast<char**>(kw),
                                     &fmm_plan_obj, &cl_obj, &k_obj, &fmm_cfg_obj, &prop_obj, &tm_obj, &energy_idx)) {
        return nullptr;
    }
    try {
        auto fmm = try_get_capsule<FmmPlan>(fmm_plan_obj, "korringa.FmmPlan");
        if (!fmm) throw std::invalid_argument("fmm_plan must be a valid FmmPlan dict/_handle");
        ClusterSpec cluster = parse_cluster(cl_obj);
        c64 k_tilde = parse_complex(k_obj, "k_tilde");
        FmmConfig fmm_cfg = parse_fmm_cfg(fmm_cfg_obj);
        PropagatorConfig prop_cfg = parse_prop_cfg(prop_obj);
        std::shared_ptr<TMatrixTable> tmat;
        if (tm_obj && tm_obj != Py_None) tmat = parse_tmatrix(tm_obj);
        {
            AllowThreadsGuard gil;
            update_fmm_energy(*fmm, cluster, k_tilde, fmm_cfg, prop_cfg, tmat.get(), energy_idx);
        }
        return fmm_plan_to_dict(fmm, nullptr);
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_build_canonical_rhs(PyObject*, PyObject* args, PyObject* kwargs) {
    PyObject *cl_obj = nullptr, *lmax_obj = Py_None, *off_obj = Py_None, *tm_obj = nullptr;
    int emitter_atom_idx = 0, l_core = 1, energy_idx = 0;
    static const char* kw[] = {"cluster", "emitter_atom_idx", "l_core", "atom_lmax", "atom_offset",
                               "tmat", "energy_idx", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OiiOOOi:build_canonical_rhs",
                                     const_cast<char**>(kw),
                                     &cl_obj, &emitter_atom_idx, &l_core, &lmax_obj, &off_obj,
                                     &tm_obj, &energy_idx)) {
        return nullptr;
    }
    try {
        ClusterSpec cluster = parse_cluster(cl_obj);
        auto tmat = parse_tmatrix(tm_obj);
        std::vector<int> atom_lmax, atom_offset;
        resolve_opt_layout_args(lmax_obj, off_obj, cluster, *tmat, energy_idx, atom_lmax, atom_offset);
        std::vector<c64> C0;
        int q_rhs = 0;
        {
            AllowThreadsGuard gil;
            build_canonical_rhs(cluster, emitter_atom_idx, l_core, atom_lmax, atom_offset,
                                *tmat, energy_idx, C0, q_rhs);
        }
        npy_intp n_dim = atom_offset.back();
        return vec_to_np2d(C0.data(), n_dim, q_rhs, NPY_COMPLEX128);
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_build_initial_state_rhs(PyObject*, PyObject* args, PyObject* kwargs) {
    PyObject *cl_obj = nullptr, *init_obj = nullptr, *lmax_obj = Py_None, *off_obj = Py_None, *tm_obj = nullptr;
    int energy_idx = 0;
    static const char* kw[] = {"cluster", "init_state", "atom_lmax", "atom_offset",
                               "tmat", "energy_idx", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOOOOi:build_initial_state_rhs",
                                     const_cast<char**>(kw),
                                     &cl_obj, &init_obj, &lmax_obj, &off_obj, &tm_obj, &energy_idx)) {
        return nullptr;
    }
    try {
        ClusterSpec cluster = parse_cluster(cl_obj);
        InitialStateSpec init_state = parse_initial_state(init_obj);
        auto tmat = parse_tmatrix(tm_obj);
        std::vector<int> atom_lmax, atom_offset;
        resolve_opt_layout_args(lmax_obj, off_obj, cluster, *tmat, energy_idx, atom_lmax, atom_offset);
        std::vector<c64> C0;
        int q_rhs = 0;
        {
            AllowThreadsGuard gil;
            build_initial_state_rhs(cluster, init_state, atom_lmax, atom_offset,
                                    *tmat, energy_idx, C0, q_rhs);
        }
        npy_intp n_dim = atom_offset.back();
        return vec_to_np2d(C0.data(), n_dim, q_rhs, NPY_COMPLEX128);
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_build_reciprocity_rhs(PyObject*, PyObject* args, PyObject* kwargs) {
    PyObject *cl_obj = nullptr, *lmax_obj = Py_None, *off_obj = Py_None;
    PyObject *tm_obj = nullptr, *grid_obj = nullptr, *post_obj = Py_None, *dft_obj = Py_None;
    int energy_idx = 0;
    static const char* kw[] = {"cluster", "atom_lmax", "atom_offset", "tmat", "energy_idx",
                               "grid", "post_cfg", "dft_grid", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOOOiO|OO:build_reciprocity_rhs",
                                     const_cast<char**>(kw),
                                     &cl_obj, &lmax_obj, &off_obj, &tm_obj, &energy_idx,
                                     &grid_obj, &post_obj, &dft_obj)) {
        return nullptr;
    }
    try {
        ClusterSpec cluster = parse_cluster(cl_obj);
        auto tmat = parse_tmatrix(tm_obj);
        DetectorGrid grid = parse_detector_grid(grid_obj);
        PostConfig post_cfg = parse_post_cfg(post_obj);
        auto dft = parse_dft_grid_opt(dft_obj);
        std::vector<int> atom_lmax, atom_offset;
        resolve_opt_layout_args(lmax_obj, off_obj, cluster, *tmat, energy_idx, atom_lmax, atom_offset);
        npy_intp n_dim = atom_offset.back();
        npy_intp m_det = grid.size();
        std::vector<c64> P_out(static_cast<size_t>(n_dim) * static_cast<size_t>(m_det));
        {
            AllowThreadsGuard gil;
            build_reciprocity_rhs(cluster, atom_lmax, atom_offset, *tmat, energy_idx,
                                  grid, post_cfg, dft.get(), P_out.data(), nullptr);
        }
        return vec_to_np2d(P_out.data(), n_dim, m_det, NPY_COMPLEX128);
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_estimate_spectral_radius(PyObject*, PyObject* args, PyObject* kwargs) {
    PyObject *plan_obj = nullptr, *tm_obj = nullptr, *fmm_obj = Py_None;
    int energy_idx = 0, thermal = 1, n_power_steps = 3;
    static const char* kw[] = {"plan", "tmat", "energy_idx", "thermal", "n_power_steps", "fmm_plan", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|ipiO:estimate_spectral_radius",
                                     const_cast<char**>(kw),
                                     &plan_obj, &tm_obj, &energy_idx, &thermal, &n_power_steps, &fmm_obj)) {
        return nullptr;
    }
    try {
        auto plan = parse_rtr_plan(plan_obj);
        auto tmat = parse_tmatrix(tm_obj);
        auto fmm = parse_fmm_plan_opt(fmm_obj);
        double rho = 0.0;
        {
            AllowThreadsGuard gil;
            rho = estimate_spectral_radius(*plan, *tmat, energy_idx, thermal != 0,
                                           n_power_steps, fmm.get());
        }
        return PyFloat_FromDouble(rho);
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_run_solver(PyObject*, PyObject* args, PyObject* kwargs) {
    PyObject *cl_obj = nullptr, *init_obj = nullptr, *tm_obj = nullptr, *plan_obj = nullptr;
    PyObject *solv_obj = Py_None, *fmm_obj = Py_None, *warm_obj = Py_None;
    int energy_idx = 0, emitter_atom_idx = -1;
    static const char* kw[] = {"cluster", "init_state", "tmat", "energy_idx", "plan",
                               "solv_cfg", "fmm_plan", "warm_guess", "emitter_atom_idx", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOOiO|OOOi:run_solver",
                                     const_cast<char**>(kw),
                                     &cl_obj, &init_obj, &tm_obj, &energy_idx, &plan_obj,
                                     &solv_obj, &fmm_obj, &warm_obj, &emitter_atom_idx)) {
        return nullptr;
    }
    try {
        ClusterSpec cluster = parse_cluster(cl_obj);
        InitialStateSpec init_state = parse_initial_state(init_obj);
        auto tmat = parse_tmatrix(tm_obj);
        auto plan = parse_rtr_plan(plan_obj);
        SolverConfig solv_cfg = parse_solv_cfg(solv_obj);
        auto fmm = parse_fmm_plan_opt(fmm_obj);
        std::vector<c64> warm_vec;
        const std::vector<c64>* warm_ptr = nullptr;
        if (warm_obj && warm_obj != Py_None) {
            warm_vec = extract_1d_vec<c64>(warm_obj, "warm_guess");
            warm_ptr = &warm_vec;
        }
        SolverOutput out;
        {
            AllowThreadsGuard gil;
            out = solve_ms_forward(cluster, init_state, emitter_atom_idx, *tmat, energy_idx,
                                   *plan, solv_cfg, fmm.get(), warm_ptr);
        }
        return solver_output_to_dict(out, false);
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_run_reciprocity_solver(PyObject*, PyObject* args, PyObject* kwargs) {
    PyObject *cl_obj = nullptr, *tm_obj = nullptr, *plan_obj = nullptr, *p_obj = nullptr;
    PyObject *solv_obj = Py_None, *fmm_obj = Py_None, *warm_obj = Py_None;
    int energy_idx = 0;
    static const char* kw[] = {"cluster", "tmat", "energy_idx", "plan", "P_rhs",
                               "solv_cfg", "fmm_plan", "warm_guess", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOiOO|OOO:run_reciprocity_solver",
                                     const_cast<char**>(kw),
                                     &cl_obj, &tm_obj, &energy_idx, &plan_obj, &p_obj,
                                     &solv_obj, &fmm_obj, &warm_obj)) {
        return nullptr;
    }
    try {
        ClusterSpec cluster = parse_cluster(cl_obj);
        auto tmat = parse_tmatrix(tm_obj);
        auto plan = parse_rtr_plan(plan_obj);
        std::vector<npy_intp> p_sh;
        std::vector<c64> P_rhs = extract_nd_vec<c64>(p_obj, p_sh, "P_rhs");
        if (p_sh.size() != 2) throw std::invalid_argument("P_rhs must be 2D [n_dim, M_det]");
        int m_det = static_cast<int>(p_sh[1]);
        SolverConfig solv_cfg = parse_solv_cfg(solv_obj);
        auto fmm = parse_fmm_plan_opt(fmm_obj);
        std::vector<c64> warm_vec;
        const std::vector<c64>* warm_ptr = nullptr;
        if (warm_obj && warm_obj != Py_None) {
            warm_vec = extract_1d_vec<c64>(warm_obj, "warm_guess");
            warm_ptr = &warm_vec;
        }
        SolverOutput out;
        {
            AllowThreadsGuard gil;
            out = solve_ms_reciprocity(cluster, *tmat, energy_idx, *plan, solv_cfg,
                                       P_rhs.data(), m_det, fmm.get(), warm_ptr);
        }
        return solver_output_to_dict(out, true);
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_run_edgedp(PyObject*, PyObject* args, PyObject* kwargs) {
    PyObject *cl_obj = nullptr, *init_obj = nullptr, *tm_obj = nullptr;
    PyObject *grid_obj = nullptr, *prop_obj = Py_None, *post_obj = Py_None;
    int energy_idx = 0;
    static const char* kw[] = {"cluster", "init_state", "tmat", "energy_idx",
                               "grid", "prop_cfg", "post_cfg", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOOiO|OO:run_edgedp",
                                     const_cast<char**>(kw),
                                     &cl_obj, &init_obj, &tm_obj, &energy_idx,
                                     &grid_obj, &prop_obj, &post_obj)) {
        return nullptr;
    }
    try {
        ClusterSpec cluster = parse_cluster(cl_obj);
        InitialStateSpec init_state = parse_initial_state(init_obj);
        auto tmat = parse_tmatrix(tm_obj);
        DetectorGrid grid = parse_detector_grid(grid_obj);
        PropagatorConfig prop_cfg = parse_prop_cfg(prop_obj);
        PostConfig post_cfg = parse_post_cfg(post_obj);
        EdgeDPResult edp;
        {
            AllowThreadsGuard gil;
            edp = run_edgedp(cluster, init_state, *tmat, energy_idx, grid, prop_cfg, post_cfg);
        }
        PyObject* out = post_result_to_dict(edp.post);
        if (!out) return nullptr;
        dict_set_int(out, "n_orders", edp.n_orders);
        dict_set_int(out, "q_rhs", edp.q_rhs);
        if (!edp.order_amps.empty() && edp.n_orders > 0 && grid.size() > 0 && edp.q_rhs > 0) {
            dict_set_steal(out, "order_amps",
                           vec_to_np3d(edp.order_amps.data(), edp.n_orders, grid.size(), edp.q_rhs, NPY_COMPLEX128));
        }
        dict_set_steal(out, "timings", timings_to_dict(edp.timings));
        return out;
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_run_post(PyObject*, PyObject* args, PyObject* kwargs) {
    PyObject *cl_obj = nullptr, *init_obj = nullptr, *tm_obj = nullptr;
    PyObject *coeffs_obj = nullptr, *grid_obj = nullptr, *post_obj = Py_None;
    PyObject *lmax_obj = Py_None, *off_obj = Py_None, *cdir_obj = Py_None, *dft_obj = Py_None;
    int energy_idx = 0, is_reciprocity = -1;
    static const char* kw[] = {"cluster", "init_state", "tmat", "energy_idx", "coeffs",
                               "grid", "post_cfg", "atom_lmax", "atom_offset",
                               "C_direct", "dft_grid", "is_reciprocity", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOOiOO|OOOOOi:run_post",
                                     const_cast<char**>(kw),
                                     &cl_obj, &init_obj, &tm_obj, &energy_idx, &coeffs_obj,
                                     &grid_obj, &post_obj, &lmax_obj, &off_obj,
                                     &cdir_obj, &dft_obj, &is_reciprocity)) {
        return nullptr;
    }
    try {
        ClusterSpec cluster = parse_cluster(cl_obj);
        InitialStateSpec init_state = parse_initial_state(init_obj);
        auto tmat = parse_tmatrix(tm_obj);
        DetectorGrid grid = parse_detector_grid(grid_obj);
        PostConfig post_cfg = parse_post_cfg(post_obj);
        auto dft = parse_dft_grid_opt(dft_obj);
        std::vector<int> atom_lmax, atom_offset;
        resolve_opt_layout_args(lmax_obj, off_obj, cluster, *tmat, energy_idx, atom_lmax, atom_offset);

        PyRef arr_ref = PyRef::borrowed(coeffs_obj);
        PyRef cdir_ref = PyRef::borrowed(cdir_obj);
        bool recip_mode = (is_reciprocity > 0);
        if (PyDict_Check(coeffs_obj)) {
            if (is_reciprocity < 0) {
                std::string fstr = opt_string(coeffs_obj, "formulation_used", "");
                if (norm_enum_token(fstr) == "reciprocity" || PyDict_GetItemString(coeffs_obj, "W_reciprocity")) {
                    recip_mode = true;
                }
            }
            PyRef wref = get_item_any(coeffs_obj, "W_reciprocity", "C_total");
            if (!wref) throw std::invalid_argument("coeffs dict missing C_total/W_reciprocity");
            arr_ref = std::move(wref);
            if (!cdir_ref || cdir_ref.get() == Py_None) {
                if (PyRef dref = get_item_opt(coeffs_obj, "C_direct")) cdir_ref = std::move(dref);
            }
        } else if (is_reciprocity < 0) {
            recip_mode = false;
        }

        std::vector<npy_intp> sh;
        std::vector<c64> C = extract_nd_vec<c64>(arr_ref.get(), sh, "coeffs");
        if (sh.size() != 2) throw std::invalid_argument("coeffs must be 2D");
        int q_cols = static_cast<int>(sh[1]);
        std::vector<c64> C_dir;
        if (cdir_ref && cdir_ref.get() != Py_None) {
            C_dir = extract_1d_vec<c64>(cdir_ref.get(), "C_direct");
        }

        PostResult pr;
        {
            AllowThreadsGuard gil;
            if (recip_mode) {
                pr = eval_post_reciprocity(cluster, init_state, atom_lmax, atom_offset, *tmat,
                                           energy_idx, C.data(), grid, post_cfg, dft.get());
            } else {
                pr = eval_post_forward(cluster, init_state, atom_lmax, atom_offset, *tmat, energy_idx,
                                       C.data(), q_cols, grid, post_cfg,
                                       C_dir.empty() ? nullptr : C_dir.data(), dft.get());
            }
        }
        return post_result_to_dict(pr);
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_apply_domain_average(PyObject*, PyObject* args, PyObject* kwargs) {
    PyObject *grid_obj = nullptr, *single_obj = nullptr, *rot_obj = nullptr;
    static const char* kw[] = {"grid", "single_domain", "domain_rotations", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOO:apply_domain_average",
                                     const_cast<char**>(kw), &grid_obj, &single_obj, &rot_obj)) {
        return nullptr;
    }
    try {
        DetectorGrid grid = parse_detector_grid(grid_obj);
        PostResult single;
        single.energy_ext_eV = opt_double(single_obj, "energy_ext_eV", 0.0);
        if (PyRef ir = get_item_opt(single_obj, "intensity")) {
            single.intensity = extract_1d_vec<double>(ir.get(), "single_domain.intensity");
        }
        if (PyRef id = get_item_opt(single_obj, "intensity_direct")) {
            if (id.get() != Py_None) {
                single.intensity_direct = extract_1d_vec<double>(id.get(), "single_domain.intensity_direct");
            }
        }
        if (single.intensity_direct.empty()) {
            single.intensity_direct.assign(single.intensity.size(), 1.0);
        }
        if (PyRef ch = get_item_opt(single_obj, "chi")) {
            if (ch.get() != Py_None) {
                single.chi = extract_1d_vec<double>(ch.get(), "single_domain.chi");
            }
        }
        if (single.chi.size() != single.intensity.size()) {
            single.chi.assign(single.intensity.size(), 0.0);
        }
        if (PyRef pe = get_item_opt(single_obj, "per_emitter_intensity")) {
            if (pe.get() != Py_None) {
                single.per_emitter_intensity = extract_1d_vec<double>(
                    pe.get(), "single_domain.per_emitter_intensity");
            }
        }

        std::vector<npy_intp> rsh;
        std::vector<double> rots_flat = extract_nd_vec<double>(rot_obj, rsh, "domain_rotations");
        if (rsh.size() != 3 || rsh[1] != 3 || rsh[2] != 3) {
            throw std::invalid_argument("domain_rotations must have shape (n_domains, 3, 3)");
        }
        std::vector<std::array<double, 9>> mats(static_cast<size_t>(rsh[0]));
        for (npy_intp k = 0; k < rsh[0]; ++k) {
            std::copy_n(rots_flat.data() + static_cast<size_t>(k) * 9, 9, mats[k].data());
        }

        PostResult avg;
        {
            AllowThreadsGuard gil;
            avg = apply_symmetry_domain_average(grid, single, mats);
        }
        return post_result_to_dict(avg);
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_eval_smooth_barrier_1d(PyObject*, PyObject* args, PyObject* kwargs) {
    double E_ext_eV = 0.0, theta_ext_rad = 0.0, V0_eV = 0.0, V_MT0_eV = 0.0;
    PyObject *post_obj = Py_None, *dft_obj = Py_None;
    static const char* kw[] = {"E_ext_eV", "theta_ext_rad", "V0_eV", "V_MT0_eV", "post_cfg", "dft_grid", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "ddd|dOO:eval_smooth_barrier_1d",
                                     const_cast<char**>(kw),
                                     &E_ext_eV, &theta_ext_rad, &V0_eV, &V_MT0_eV, &post_obj, &dft_obj)) {
        return nullptr;
    }
    try {
        PostConfig post_cfg = parse_post_cfg(post_obj);
        auto dft = parse_dft_grid_opt(dft_obj);
        c64 t_bar(0.0, 0.0), r_bar(0.0, 0.0);
        {
            AllowThreadsGuard gil;
            t_bar = eval_smooth_barrier_1d(E_ext_eV, theta_ext_rad, V0_eV, V_MT0_eV,
                                           post_cfg, dft.get(), &r_bar);
        }
        PyObject* tup = PyTuple_New(2);
        if (!tup) return nullptr;
        PyTuple_SET_ITEM(tup, 0, PyComplex_FromDoubles(t_bar.real(), t_bar.imag()));
        PyTuple_SET_ITEM(tup, 1, PyComplex_FromDoubles(r_bar.real(), r_bar.imag()));
        return tup;
    } catch (...) {
        return handle_cpp_exception();
    }
}

/// Computes exact implicit-differentiation (adjoint) atomic-position gradients dL/dR_a.
static PyObject* py_compute_adjoint_gradients(PyObject*, PyObject* args, PyObject* kwargs) {
    PyObject *cl_obj = nullptr, *init_obj = nullptr, *tm_obj = nullptr, *grid_obj = nullptr;
    PyObject *solv_obj = Py_None, *prop_obj = Py_None, *post_obj = Py_None;
    PyObject *target_obj = Py_None, *weights_obj = Py_None, *dft_obj = Py_None;
    PyObject *custom_dl_obj = Py_None, *dom_rot_obj = Py_None;
    int domain_average_after = 0;
    int energy_idx = 0;
    static const char* kw[] = {"cluster", "init_state", "tmat", "energy_idx", "grid",
                               "solv_cfg", "prop_cfg", "post_cfg",
                               "target_intensity", "weights", "dft_grid",
                               "custom_dL_dI", "domain_rotations", "domain_average_after", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOOiO|OOOOOOOOp:compute_adjoint_gradients",
                                     const_cast<char**>(kw),
                                     &cl_obj, &init_obj, &tm_obj, &energy_idx, &grid_obj,
                                     &solv_obj, &prop_obj, &post_obj,
                                     &target_obj, &weights_obj, &dft_obj,
                                     &custom_dl_obj, &dom_rot_obj, &domain_average_after)) {
        return nullptr;
    }
    try {
        ClusterSpec cluster = parse_cluster(cl_obj);
        InitialStateSpec init_state = parse_initial_state(init_obj);
        auto tmat = parse_tmatrix(tm_obj);
        DetectorGrid grid = parse_detector_grid(grid_obj);
        SolverConfig solv_cfg = parse_solv_cfg(solv_obj);
        PropagatorConfig prop_cfg = parse_prop_cfg(prop_obj);
        PostConfig post_cfg = parse_post_cfg(post_obj);
        auto dft = parse_dft_grid_opt(dft_obj);

        std::vector<double> target_intensity;
        if (target_obj && target_obj != Py_None) {
            target_intensity = extract_1d_vec<double>(target_obj, "target_intensity");
        }
        std::vector<double> weights;
        if (weights_obj && weights_obj != Py_None) {
            weights = extract_1d_vec<double>(weights_obj, "weights");
        }
        std::vector<double> custom_dL_dI;
        if (custom_dl_obj && custom_dl_obj != Py_None) {
            custom_dL_dI = extract_1d_vec<double>(custom_dl_obj, "custom_dL_dI");
        }
        std::vector<std::array<double, 9>> domain_rotations;
        if (dom_rot_obj && dom_rot_obj != Py_None) {
            std::vector<npy_intp> rsh;
            std::vector<double> rots_flat = extract_nd_vec<double>(dom_rot_obj, rsh, "domain_rotations");
            if (rsh.size() != 3 || rsh[1] != 3 || rsh[2] != 3) {
                throw std::invalid_argument("domain_rotations must have shape (n_domains, 3, 3)");
            }
            domain_rotations.resize(static_cast<size_t>(rsh[0]));
            for (npy_intp k = 0; k < rsh[0]; ++k) {
                std::copy_n(rots_flat.data() + static_cast<size_t>(k) * 9, 9, domain_rotations[k].data());
            }
        }

        AdjointGradResult res;
        {
            AllowThreadsGuard gil;
            res = compute_adjoint_position_gradients(
                cluster, init_state, *tmat, energy_idx, grid, solv_cfg, prop_cfg, post_cfg,
                target_intensity, weights, dft.get(), custom_dL_dI, domain_rotations,
                domain_average_after != 0);
        }

        const npy_intp n_atoms = static_cast<npy_intp>(cluster.n_atoms());
        PyObject* out = PyDict_New();
        if (!out) return nullptr;
        dict_set_steal(out, "grad_R", vec_to_np2d(res.grad_R.data(), n_atoms, 3, NPY_DOUBLE));
        dict_set_steal(out, "intensity",
                       vec_to_np1d(res.intensity.data(), res.intensity.size(), NPY_DOUBLE));
        dict_set_steal(out, "intensity_direct",
                       vec_to_np1d(res.intensity_direct.data(), res.intensity_direct.size(), NPY_DOUBLE));
        dict_set_steal(out, "chi", vec_to_np1d(res.chi.data(), res.chi.size(), NPY_DOUBLE));
        dict_set_float(out, "loss", res.loss);
        dict_set_steal(out, "timings", timings_to_dict(res.timings));
        return out;
    } catch (...) {
        return handle_cpp_exception();
    }
}

/// Computes exact adjoint gradients w.r.t. scalar parameters (V0, IMFP, <u^2>_3D, S0^2).
static PyObject* py_compute_parameter_gradients(PyObject*, PyObject* args, PyObject* kwargs) {
    PyObject *cl_obj = nullptr, *init_obj = nullptr, *tm_obj = nullptr, *grid_obj = nullptr;
    PyObject *solv_obj = Py_None, *prop_obj = Py_None, *post_obj = Py_None;
    PyObject *target_obj = Py_None, *weights_obj = Py_None, *dft_obj = Py_None;
    PyObject *custom_dl_obj = Py_None;
    int energy_idx = 0;
    static const char* kw[] = {"cluster", "init_state", "tmat", "energy_idx", "grid",
                               "solv_cfg", "prop_cfg", "post_cfg",
                               "target_intensity", "weights", "dft_grid",
                               "custom_dL_dI", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOOiO|OOOOOOO:compute_parameter_gradients",
                                     const_cast<char**>(kw),
                                     &cl_obj, &init_obj, &tm_obj, &energy_idx, &grid_obj,
                                     &solv_obj, &prop_obj, &post_obj,
                                     &target_obj, &weights_obj, &dft_obj,
                                     &custom_dl_obj)) {
        return nullptr;
    }
    try {
        ClusterSpec cluster = parse_cluster(cl_obj);
        InitialStateSpec init_state = parse_initial_state(init_obj);
        auto tmat = parse_tmatrix(tm_obj);
        DetectorGrid grid = parse_detector_grid(grid_obj);
        SolverConfig solv_cfg = parse_solv_cfg(solv_obj);
        PropagatorConfig prop_cfg = parse_prop_cfg(prop_obj);
        PostConfig post_cfg = parse_post_cfg(post_obj);
        auto dft = parse_dft_grid_opt(dft_obj);

        std::vector<double> target_intensity;
        if (target_obj && target_obj != Py_None) {
            target_intensity = extract_1d_vec<double>(target_obj, "target_intensity");
        }
        std::vector<double> weights;
        if (weights_obj && weights_obj != Py_None) {
            weights = extract_1d_vec<double>(weights_obj, "weights");
        }
        std::vector<double> custom_dL_dI;
        if (custom_dl_obj && custom_dl_obj != Py_None) {
            custom_dL_dI = extract_1d_vec<double>(custom_dl_obj, "custom_dL_dI");
        }

        AdjointParamGradResult res;
        {
            AllowThreadsGuard gil;
            res = compute_parameter_gradients(
                cluster, init_state, *tmat, energy_idx, grid, solv_cfg, prop_cfg, post_cfg,
                target_intensity, weights, dft.get(), custom_dL_dI);
        }

        PyObject* out = PyDict_New();
        if (!out) return nullptr;
        dict_set_float(out, "loss", res.loss);
        dict_set_float(out, "grad_V0", res.grad_V0);
        dict_set_float(out, "grad_imfp", res.grad_imfp);
        dict_set_float(out, "grad_u2", res.grad_u2);
        dict_set_float(out, "grad_s02", res.grad_s02);
        dict_set_steal(out, "intensity",
                       vec_to_np1d(res.intensity.data(), res.intensity.size(), NPY_DOUBLE));
        dict_set_steal(out, "intensity_direct",
                       vec_to_np1d(res.intensity_direct.data(), res.intensity_direct.size(), NPY_DOUBLE));
        dict_set_steal(out, "timings", timings_to_dict(res.timings));
        return out;
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_run_ped_scan(PyObject*, PyObject* args, PyObject* kwargs) {
    PyObject *cl_obj = nullptr, *init_obj = nullptr, *pot_obj = Py_None, *prop_obj = Py_None;
    PyObject *fmm_obj = Py_None, *solv_obj = Py_None, *post_obj = Py_None;
    PyObject *grid_obj = nullptr, *en_obj = nullptr, *ext_ph_obj = Py_None, *dft_obj = Py_None;
    static const char* kw[] = {"cluster", "init_state", "pot_cfg", "prop_cfg", "fmm_cfg",
                               "solv_cfg", "post_cfg", "grid", "energies",
                               "external_phases", "dft_grid", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|OOOOOOOOO:run_ped_scan",
                                     const_cast<char**>(kw),
                                     &cl_obj, &init_obj, &pot_obj, &prop_obj, &fmm_obj,
                                     &solv_obj, &post_obj, &grid_obj, &en_obj,
                                     &ext_ph_obj, &dft_obj)) {
        return nullptr;
    }
    try {
        ClusterSpec cluster = parse_cluster(cl_obj);
        InitialStateSpec init_state = parse_initial_state(init_obj);
        PotentialConfig pot_cfg = parse_pot_cfg(pot_obj);
        PropagatorConfig prop_cfg = parse_prop_cfg(prop_obj);
        FmmConfig fmm_cfg = parse_fmm_cfg(fmm_obj);
        SolverConfig solv_cfg = parse_solv_cfg(solv_obj);
        PostConfig post_cfg = parse_post_cfg(post_obj);
        DetectorGrid grid = parse_detector_grid(grid_obj);
        if (!en_obj || en_obj == Py_None) throw std::invalid_argument("energies cannot be None");
        std::vector<double> energies = extract_1d_vec<double>(en_obj, "energies");
        std::shared_ptr<PhaseShiftTable> ext_phases;
        if (ext_ph_obj && ext_ph_obj != Py_None) ext_phases = parse_phase_shifts(ext_ph_obj);
        auto dft = parse_dft_grid_opt(dft_obj);

        std::vector<PostResult> results;
        {
            AllowThreadsGuard gil;
            results = run_ped_scan(cluster, init_state, pot_cfg, prop_cfg, fmm_cfg, solv_cfg,
                                   post_cfg, grid, energies, ext_phases.get(), dft.get());
        }

        const npy_intp nE = static_cast<npy_intp>(results.size());
        const npy_intp nAng = static_cast<npy_intp>(grid.size());
        std::vector<double> I_all(static_cast<size_t>(nE) * nAng);
        std::vector<double> I0_all(static_cast<size_t>(nE) * nAng);
        std::vector<double> chi_all(static_cast<size_t>(nE) * nAng);

        npy_intp n_emit_pe = 0;
        if (nE > 0 && !results[0].per_emitter_intensity.empty() && nAng > 0) {
            n_emit_pe = static_cast<npy_intp>(results[0].per_emitter_intensity.size()) / nAng;
        }
        std::vector<double> pe_all(
            (n_emit_pe > 0) ? (static_cast<size_t>(nE) * n_emit_pe * nAng) : 0);

        npy_intp q_det = 0;
        if (nE > 0 && !results[0].detector_amps.empty() && nAng > 0) {
            q_det = static_cast<npy_intp>(results[0].detector_amps.size()) / nAng;
        }
        std::vector<c64> det_all(
            (q_det > 0) ? (static_cast<size_t>(nE) * nAng * q_det) : 0);

        PyRef cert_list(PyList_New(nE));
        PyRef tim_list(PyList_New(nE));
        if (!cert_list || !tim_list) return nullptr;

        for (npy_intp ie = 0; ie < nE; ++ie) {
            const auto& pr = results[ie];
            size_t row_off = static_cast<size_t>(ie) * nAng;
            if (static_cast<npy_intp>(pr.intensity.size()) == nAng) {
                std::copy_n(pr.intensity.data(), nAng, I_all.data() + row_off);
                std::copy_n(pr.intensity_direct.data(), nAng, I0_all.data() + row_off);
                std::copy_n(pr.chi.data(), nAng, chi_all.data() + row_off);
            }
            if (n_emit_pe > 0 && static_cast<npy_intp>(pr.per_emitter_intensity.size()) == n_emit_pe * nAng) {
                std::copy_n(pr.per_emitter_intensity.data(), n_emit_pe * nAng,
                            pe_all.data() + static_cast<size_t>(ie) * n_emit_pe * nAng);
            }
            if (q_det > 0 && static_cast<npy_intp>(pr.detector_amps.size()) == nAng * q_det) {
                std::copy_n(pr.detector_amps.data(), nAng * q_det,
                            det_all.data() + static_cast<size_t>(ie) * nAng * q_det);
            }
            PyObject* cd = cert_to_dict(pr.certificate);
            PyObject* td = timings_to_dict(pr.timings);
            if (!cd || !td) {
                Py_XDECREF(cd);
                Py_XDECREF(td);
                return nullptr;
            }
            PyList_SET_ITEM(cert_list.get(), ie, cd);
            PyList_SET_ITEM(tim_list.get(), ie, td);
        }

        PyObject* out = PyDict_New();
        if (!out) return nullptr;
        dict_set_steal(out, "energies_ext_eV", vec_to_np1d(energies.data(), energies.size(), NPY_DOUBLE));
        dict_set_steal(out, "intensity", vec_to_np2d(I_all.data(), nE, nAng, NPY_DOUBLE));
        dict_set_steal(out, "intensity_direct", vec_to_np2d(I0_all.data(), nE, nAng, NPY_DOUBLE));
        dict_set_steal(out, "chi", vec_to_np2d(chi_all.data(), nE, nAng, NPY_DOUBLE));
        if (!pe_all.empty()) {
            dict_set_steal(out, "per_emitter_intensity",
                           vec_to_np3d(pe_all.data(), nE, n_emit_pe, nAng, NPY_DOUBLE));
        }
        if (!det_all.empty()) {
            dict_set_steal(out, "detector_amps",
                           vec_to_np3d(det_all.data(), nE, nAng, q_det, NPY_COMPLEX128));
        }
        dict_set_steal(out, "certificates", cert_list.release());
        dict_set_steal(out, "timings", tim_list.release());
        return out;
    } catch (...) {
        return handle_cpp_exception();
    }
}

// ============================================================================
// Special Functions & Runtime Diagnostics
// ============================================================================
static PyObject* py_math_special_selftest(PyObject*, PyObject*) {
    try {
        double max_err = 0.0;
        {
            AllowThreadsGuard gil;
            max_err = math::run_math_special_selftest();
        }
        return PyFloat_FromDouble(max_err);
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_eval_sph_harm(PyObject*, PyObject* args, PyObject* kwargs) {
    int l_max = 0;
    PyObject *th_obj = nullptr, *ph_obj = nullptr;
    static const char* kw[] = {"l_max", "theta_rad", "phi_rad", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "iOO:eval_sph_harm",
                                     const_cast<char**>(kw), &l_max, &th_obj, &ph_obj)) {
        return nullptr;
    }
    try {
        if (l_max < 0) throw std::invalid_argument("l_max must be >= 0");
        std::vector<double> th = extract_1d_vec<double>(th_obj, "theta_rad");
        std::vector<double> ph = extract_1d_vec<double>(ph_obj, "phi_rad");
        if (th.size() != ph.size()) throw std::invalid_argument("theta_rad and phi_rad length mismatch");
        std::vector<c64> out;
        {
            AllowThreadsGuard gil;
            math::eval_sph_harm_batch(l_max, th, ph, out);
        }
        return vec_to_np2d(out.data(), static_cast<npy_intp>(th.size()), n_channels(l_max), NPY_COMPLEX128);
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_eval_sph_hankel1(PyObject*, PyObject* args, PyObject* kwargs) {
    int l_max = 0;
    PyObject* z_obj = nullptr;
    static const char* kw[] = {"l_max", "z", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "iO:eval_sph_hankel1",
                                     const_cast<char**>(kw), &l_max, &z_obj)) {
        return nullptr;
    }
    try {
        if (l_max < 0) throw std::invalid_argument("l_max must be >= 0");
        std::vector<c64> z = extract_1d_vec<c64>(z_obj, "z");
        std::vector<c64> out;
        {
            AllowThreadsGuard gil;
            math::eval_sph_hankel1_batch(l_max, z, out);
        }
        return vec_to_np2d(out.data(), static_cast<npy_intp>(z.size()), l_max + 1, NPY_COMPLEX128);
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_eval_wigner_d(PyObject*, PyObject* args, PyObject* kwargs) {
    int l_max = 0;
    PyObject* beta_obj = nullptr;
    static const char* kw[] = {"l_max", "beta_rad", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "iO:eval_wigner_d",
                                     const_cast<char**>(kw), &l_max, &beta_obj)) {
        return nullptr;
    }
    try {
        if (l_max < 0) throw std::invalid_argument("l_max must be >= 0");
        std::vector<double> beta = extract_1d_vec<double>(beta_obj, "beta_rad");
        std::vector<double> out;
        {
            AllowThreadsGuard gil;
            math::eval_wigner_d_batch(l_max, beta, out);
        }
        npy_intp sz = math::wigner_d_total_size(l_max);
        return vec_to_np2d(out.data(), static_cast<npy_intp>(beta.size()), sz, NPY_DOUBLE);
    } catch (...) {
        return handle_cpp_exception();
    }
}

static PyObject* py_gaunt_coeff(PyObject*, PyObject* args) {
    int l1 = 0, m1 = 0, l2 = 0, m2 = 0, l3 = 0, m3 = 0;
    if (!PyArg_ParseTuple(args, "iiiiii:gaunt_coeff", &l1, &m1, &l2, &m2, &l3, &m3)) {
        return nullptr;
    }
    return PyFloat_FromDouble(math::gaunt_coeff(l1, m1, l2, m2, l3, m3));
}

static PyObject* py_compute_debye_u2_3d(PyObject*, PyObject* args, PyObject* kwargs) {
    double mass_amu = 0.0, debye_temp_K = 0.0, temperature_K = 0.0;
    int include_zpm = 1;
    static const char* kw[] = {"mass_amu", "debye_temp_K", "temperature_K", "include_zpm", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "ddd|p:compute_debye_u2_3d",
                                     const_cast<char**>(kw),
                                     &mass_amu, &debye_temp_K, &temperature_K, &include_zpm)) {
        return nullptr;
    }
    return PyFloat_FromDouble(compute_debye_u2_3d(mass_amu, debye_temp_K, temperature_K, include_zpm != 0));
}

static PyObject* py_compute_einstein_u2_3d(PyObject*, PyObject* args, PyObject* kwargs) {
    double mass_amu = 0.0, einstein_temp_K = 0.0, temperature_K = 0.0;
    int include_zpm = 1;
    static const char* kw[] = {"mass_amu", "einstein_temp_K", "temperature_K", "include_zpm", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "ddd|p:compute_einstein_u2_3d",
                                     const_cast<char**>(kw),
                                     &mass_amu, &einstein_temp_K, &temperature_K, &include_zpm)) {
        return nullptr;
    }
    return PyFloat_FromDouble(compute_einstein_u2_3d(mass_amu, einstein_temp_K, temperature_K, include_zpm != 0));
}

static PyObject* py_compute_correlated_debye_msrd(PyObject*, PyObject* args, PyObject* kwargs) {
    double R_A = 0.0, mass_a_amu = 0.0, mass_b_amu = 0.0, debye_temp_K = 0.0;
    double temperature_K = 0.0, rho_g_cm3 = 0.0;
    int include_zpm = 1;
    static const char* kw[] = {"R_A", "mass_a_amu", "mass_b_amu", "debye_temp_K",
                               "temperature_K", "rho_g_cm3", "include_zpm", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "ddddd|dp:compute_correlated_debye_msrd",
                                     const_cast<char**>(kw),
                                     &R_A, &mass_a_amu, &mass_b_amu, &debye_temp_K,
                                     &temperature_K, &rho_g_cm3, &include_zpm)) {
        return nullptr;
    }
    return PyFloat_FromDouble(
        compute_correlated_debye_msrd(R_A, mass_a_amu, mass_b_amu, debye_temp_K,
                                      temperature_K, rho_g_cm3, include_zpm != 0));
}

static PyObject* py_cpu_info(PyObject*, PyObject*) {
    CpuCapabilities caps = detect_cpu_capabilities();
    BlasThreadStatus bt = query_blas_threads();
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    dict_set_str(d, "simd_isa", simd_isa_name(caps.best_isa));
    dict_set_int(d, "hw_threads", caps.hw_threads);
    dict_set_bool(d, "sse42", caps.has_sse42);
    dict_set_bool(d, "avx2", caps.has_avx2);
    dict_set_bool(d, "fma", caps.has_fma);
    dict_set_bool(d, "avx512f", caps.has_avx512f);
    dict_set_bool(d, "has_openblas", bt.has_openblas);
    dict_set_int(d, "openblas_threads", bt.openblas_threads);
    dict_set_bool(d, "has_mkl", bt.has_mkl);
    dict_set_int(d, "mkl_threads", bt.mkl_threads);
    dict_set_bool(d, "has_blis", bt.has_blis);
    dict_set_int(d, "blis_threads", bt.blis_threads);
    return d;
}

static PyObject* py_gpu_info(PyObject*, PyObject*) {
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    bool comp = cuda_compiled();
    bool avail = cuda_available();
    dict_set_bool(d, "cuda_compiled", comp);
    dict_set_bool(d, "cuda_available", avail);
    dict_set_float(d, "vram_used_mib", gpu_vram_used_mib());
    dict_set_float(d, "vram_free_mib", gpu_vram_free_mib());
    dict_set_float(d, "vram_total_mib", gpu_vram_total_mib());
    return d;
}

static PyObject* py_trim_workspace_pool(PyObject*, PyObject*) {
    {
        AllowThreadsGuard gil;
        korringa::trim_workspace_pool();
    }
    Py_RETURN_NONE;
}

static PyObject* py_backend_info(PyObject*, PyObject*) {
    CpuCapabilities caps = detect_cpu_capabilities();
    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    dict_set_bool(d, "cuda_compiled", cuda_compiled());
    dict_set_bool(d, "cuda_available", cuda_available());
    dict_set_str(d, "simd_isa", simd_isa_name(caps.best_isa));
    dict_set_int(d, "hw_threads", caps.hw_threads);
    dict_set_bool(d, "avx2", caps.has_avx2);
    dict_set_bool(d, "fma", caps.has_fma);
    dict_set_bool(d, "avx512f", caps.has_avx512f);
    dict_set_float(d, "vram_used_mib", gpu_vram_used_mib());
    dict_set_float(d, "vram_free_mib", gpu_vram_free_mib());
    dict_set_float(d, "vram_total_mib", gpu_vram_total_mib());
    dict_set_float(d, "host_rss_mib", current_host_rss_mib());
    dict_set_float(d, "peak_host_rss_mib", peak_host_rss_mib());
    return d;
}

static PyObject* py_version(PyObject* /*self*/, PyObject* /*args*/) {
    return PyUnicode_FromString(korringa::version());
}

static PyObject* py_detect_surface_point_group(PyObject*, PyObject* args, PyObject* kwargs) {
    static const char* kwlist[] = {"cluster", "emitter_atom_idx", "tol_A", nullptr};
    PyObject* cl_obj = nullptr;
    int em_idx = 0;
    double tol_A = 1e-4;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|id", const_cast<char**>(kwlist),
                                     &cl_obj, &em_idx, &tol_A)) {
        return nullptr;
    }
    try {
        ClusterSpec cluster = parse_cluster(cl_obj);
        PointGroupInfo pg = detect_surface_point_group(cluster, em_idx, tol_A);
        PyObject* d = PyDict_New();
        if (!d) return nullptr;
        PyObject* s_name = PyUnicode_FromString(pg.name.c_str());
        PyDict_SetItemString(d, "name", s_name);
        PyDict_SetItemString(d, "point_group", s_name);
        Py_DECREF(s_name);
        PyObject* o_ord = PyLong_FromLong(pg.order);
        PyDict_SetItemString(d, "order", o_ord);
        PyDict_SetItemString(d, "group_order", o_ord);
        Py_DECREF(o_ord);
        PyObject* o_fold = PyLong_FromLong(pg.n_fold);
        PyDict_SetItemString(d, "n_fold", o_fold);
        Py_DECREF(o_fold);
        PyDict_SetItemString(d, "has_mirror", pg.has_mirror ? Py_True : Py_False);
        PyObject* o_norb = PyLong_FromLong(pg.n_orbits);
        PyDict_SetItemString(d, "n_orbits", o_norb);
        Py_DECREF(o_norb);
        auto vec_to_list = [](const std::vector<int>& v) -> PyObject* {
            PyObject* lst = PyList_New(static_cast<Py_ssize_t>(v.size()));
            for (size_t i = 0; i < v.size(); ++i) {
                PyList_SET_ITEM(lst, static_cast<Py_ssize_t>(i), PyLong_FromLong(v[i]));
            }
            return lst;
        };
        PyObject* a2o = vec_to_list(pg.atom_to_orbit);
        PyObject* orep = vec_to_list(pg.orbit_rep);
        PyObject* omul = vec_to_list(pg.orbit_mult);
        PyDict_SetItemString(d, "atom_to_orbit", a2o); Py_DECREF(a2o);
        PyDict_SetItemString(d, "orbit_rep", orep); Py_DECREF(orep);
        PyDict_SetItemString(d, "orbit_mult", omul); Py_DECREF(omul);
        return d;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}

static PyObject* py_abi_version(PyObject* /*self*/, PyObject* /*args*/) {
    return PyLong_FromLong(1L);
}

// ============================================================================
// Method Table & Module Initialization
// ============================================================================
#define KORRINGA_KW(fn) reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)(void)>(fn))

static PyMethodDef korringa_methods[] = {
    {"compute_potential", KORRINGA_KW(py_compute_potential),
     METH_VARARGS | METH_KEYWORDS, "Construct Mattheiss or DFT-extracted muffin-tin cluster potential."},
    {"compute_phase_shifts", KORRINGA_KW(py_compute_phase_shifts),
     METH_VARARGS | METH_KEYWORDS, "Compute scalar-relativistic phase shifts and emitter radial dipole elements."},
    {"compute_tmatrix", KORRINGA_KW(py_compute_tmatrix),
     METH_VARARGS | METH_KEYWORDS, "Compute bare and Brouder Debye-Waller thermal T-matrices (supports synthetic phases dicts)."},
    {"parse_phagen", KORRINGA_KW(py_parse_phagen),
     METH_VARARGS | METH_KEYWORDS, "Parse PHAGEN tmatrix.tl phase-shift file."},
    {"parse_edac", KORRINGA_KW(py_parse_edac),
     METH_VARARGS | METH_KEYWORDS, "Parse EDAC scatterer phase-shift file."},
    {"parse_cube_dft", KORRINGA_KW(py_parse_cube_dft),
     METH_VARARGS | METH_KEYWORDS, "Parse Gaussian .cube DFT potential and optional electron density files."},
    {"build_rtr_plan", KORRINGA_KW(py_build_rtr_plan),
     METH_VARARGS | METH_KEYWORDS, "Build deduplicated RTR / Shell-GEMM free-space propagator plan."},
    {"update_rtr_energy", KORRINGA_KW(py_update_rtr_energy),
     METH_VARARGS | METH_KEYWORDS, "Update RTR / Shell-GEMM plan for a new complex wavevector k_tilde."},
    {"apply_g0", KORRINGA_KW(py_apply_g0),
     METH_VARARGS | METH_KEYWORDS, "Apply matrix-free free-space propagator G^0 (or G^0^T / G^0^H) to 1D/2D complex128 array."},
    {"build_fmm_plan", KORRINGA_KW(py_build_fmm_plan),
     METH_VARARGS | METH_KEYWORDS, "Build O(N) damped-Helmholtz FMM octree propagator plan."},
    {"update_fmm_energy", KORRINGA_KW(py_update_fmm_energy),
     METH_VARARGS | METH_KEYWORDS, "Update FMM octree plan for a new complex wavevector k_tilde."},
    {"build_canonical_rhs", KORRINGA_KW(py_build_canonical_rhs),
     METH_VARARGS | METH_KEYWORDS, "Build canonical single-emitter dipole RHS C^0 [n_dim, q_rhs]."},
    {"build_initial_state_rhs", KORRINGA_KW(py_build_initial_state_rhs),
     METH_VARARGS | METH_KEYWORDS, "Build coherent multi-center LCAO/Wannier initial-state RHS C^0."},
    {"build_reciprocity_rhs", KORRINGA_KW(py_build_reciprocity_rhs),
     METH_VARARGS | METH_KEYWORDS, "Build Helmholtz reciprocity detector RHS P [n_dim, M_det]."},
    {"estimate_spectral_radius", KORRINGA_KW(py_estimate_spectral_radius),
     METH_VARARGS | METH_KEYWORDS, "3-step power iteration estimating spectral radius rho_hat(T * G^0)."},
    {"run_solver", KORRINGA_KW(py_run_solver),
     METH_VARARGS | METH_KEYWORDS, "Solve forward multiple-scattering system (I - T G^0) C = C^0."},
    {"run_reciprocity_solver", KORRINGA_KW(py_run_reciprocity_solver),
     METH_VARARGS | METH_KEYWORDS, "Solve Helmholtz reciprocity adjoint-transpose system (I - (G^0)^T T) W = P."},
    {"run_edgedp", KORRINGA_KW(py_run_edgedp),
     METH_VARARGS | METH_KEYWORDS, "Run Rehr-Albers directed edge-state DP solver with optional Wynn-epsilon."},
    {"run_post", KORRINGA_KW(py_run_post),
     METH_VARARGS | METH_KEYWORDS, "Evaluate far-field PED intensities I, I_0, and chi from Forward or Reciprocity amplitudes."},
    {"apply_domain_average", KORRINGA_KW(py_apply_domain_average),
     METH_VARARGS | METH_KEYWORDS, "Average PED intensity/chi incoherently over 3x3 domain rotation/mirror matrices."},
    {"eval_smooth_barrier_1d", KORRINGA_KW(py_eval_smooth_barrier_1d),
     METH_VARARGS | METH_KEYWORDS, "Evaluate 1D quantum surface barrier transmission & reflection amplitudes (t_bar, r_bar)."},
    {"run_ped_scan", KORRINGA_KW(py_run_ped_scan),
     METH_VARARGS | METH_KEYWORDS, "Run batched multi-energy PED scan end-to-end across C++ / OpenMP / CUDA."},
    {"compute_adjoint_gradients", KORRINGA_KW(py_compute_adjoint_gradients),
     METH_VARARGS | METH_KEYWORDS, "Compute exact implicit-differentiation (adjoint) atomic-position gradients dL/dR_a."},
    {"compute_parameter_gradients", KORRINGA_KW(py_compute_parameter_gradients),
     METH_VARARGS | METH_KEYWORDS, "Compute exact adjoint gradients w.r.t. scalar parameters (V0, IMFP, <u^2>_3D, S0^2)."},
    {"math_special_selftest", py_math_special_selftest,
     METH_NOARGS, "Execute mathematical special-function accuracy self-tests."},
    {"eval_sph_harm", KORRINGA_KW(py_eval_sph_harm),
     METH_VARARGS | METH_KEYWORDS, "Batch evaluate orthonormal Condon-Shortley spherical harmonics Y_lm."},
    {"eval_sph_hankel1", KORRINGA_KW(py_eval_sph_hankel1),
     METH_VARARGS | METH_KEYWORDS, "Batch evaluate spherical Hankel functions h_l^(1)(z)."},
    {"eval_wigner_d", KORRINGA_KW(py_eval_wigner_d),
     METH_VARARGS | METH_KEYWORDS, "Batch evaluate reduced Wigner rotation matrices d^l_{m,m'}(beta)."},
    {"gaunt_coeff", py_gaunt_coeff,
     METH_VARARGS, "Evaluate Gaunt integral <Y_{l1,m1}|Y_{l3,m3}|Y_{l2,m2}>."},
    {"compute_debye_u2_3d", KORRINGA_KW(py_compute_debye_u2_3d),
     METH_VARARGS | METH_KEYWORDS, "Compute 3D isotropic Debye mean-square displacement <u^2>_3D (A^2)."},
    {"compute_einstein_u2_3d", KORRINGA_KW(py_compute_einstein_u2_3d),
     METH_VARARGS | METH_KEYWORDS, "Compute 3D isotropic Einstein harmonic oscillator <u^2>_3D (A^2)."},
    {"compute_correlated_debye_msrd", KORRINGA_KW(py_compute_correlated_debye_msrd),
     METH_VARARGS | METH_KEYWORDS, "Compute Beni-Platzman (1976) correlated bond MSRD sigma^2_CDW(R, T) (A^2)."},
    {"detect_surface_point_group", KORRINGA_KW(py_detect_surface_point_group),
     METH_VARARGS | METH_KEYWORDS, "Detect exact surface point-group symmetry (C_6v..C_1) centered on the emitter atom."},
    {"backend_info", py_backend_info,
     METH_NOARGS, "Query SIMD ISA, thread counts, CUDA status, VRAM, and host RSS."},
    {"cpu_info", py_cpu_info,
     METH_NOARGS, "Query CPU SIMD ISA and BLAS threading capabilities."},
    {"gpu_info", py_gpu_info,
     METH_NOARGS, "Query compiled CUDA availability and VRAM usage."},
    {"trim_workspace_pool", py_trim_workspace_pool,
     METH_NOARGS, "Free all cached CUDA workspace and pinned memory slabs."},
    {"version", py_version,
     METH_NOARGS, "Return compiled korringa C++/CUDA library version string."},
    {"abi_version", py_abi_version,
     METH_NOARGS, "Return the korringa public C ABI version integer (1)."},
    {nullptr, nullptr, 0, nullptr}
};
#undef KORRINGA_KW

static struct PyModuleDef korringa_module = {
    PyModuleDef_HEAD_INIT,
    "_korringa",
    "High-performance C++20 / OpenMP / CUDA Multiple-Scattering Photoelectron Diffraction engine.",
    -1,
    korringa_methods,
    nullptr,
    nullptr,
    nullptr,
    nullptr
};

} // namespace korringa_py

PyMODINIT_FUNC PyInit__korringa(void) {
    import_array();
    if (PyErr_Occurred()) return nullptr;
    PyObject* m = PyModule_Create(&korringa_py::korringa_module);
    if (!m) return nullptr;
    if (PyModule_AddStringConstant(m, "_BINDING_BACKEND", "pybind_capi_legacy") < 0) {
        Py_DECREF(m);
        return nullptr;
    }
    Py_INCREF(Py_True);
    if (PyModule_AddObject(m, "_PYBIND_CAPI_DEPRECATED", Py_True) < 0) {
        Py_DECREF(Py_True);
        Py_DECREF(m);
        return nullptr;
    }
    if (PyModule_AddIntConstant(m, "DEVICE_MISMATCH_STATUS", 92) < 0) {
        Py_DECREF(m);
        return nullptr;
    }
    return m;
}
