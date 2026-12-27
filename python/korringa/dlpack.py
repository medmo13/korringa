"""DLPack v1.0 zero-copy interoperability and Array API helpers for Korringa.

Strictly NumPy-only on import: never imports ``torch``, ``jax``, or ``cupy``.
"""

from __future__ import annotations

import sys
from typing import Any, Dict, Optional, Tuple

import numpy as np

# Canonical DLPack device type codes (DLDeviceType).
DL_DEVICE_CPU: int = 1
DL_DEVICE_CUDA: int = 2
DL_DEVICE_CUDA_HOST: int = 3
DL_DEVICE_ROCM: int = 10
DL_DEVICE_CUDA_MANAGED: int = 13

DLPACK_MAX_VERSION: Tuple[int, int] = (1, 0)


def dlpack_device(obj: Any) -> Tuple[int, int]:
    """Return the DLPack ``(device_type, device_id)`` tuple for an array-like object."""
    fn = getattr(obj, "__dlpack_device__", None)
    if callable(fn):
        dev = fn()
        if isinstance(dev, (tuple, list)) and len(dev) >= 2:
            return (int(dev[0]), int(dev[1]))
        raise TypeError(f"__dlpack_device__ returned invalid value: {dev!r}")
    if isinstance(obj, np.ndarray):
        return (DL_DEVICE_CPU, 0)
    if hasattr(obj, "__cuda_array_interface__"):
        return (DL_DEVICE_CUDA, 0)
    raise TypeError(f"Object of type {type(obj).__name__} does not expose __dlpack_device__")


def _normalize_device_request(device: Optional[Any]) -> Optional[str]:
    if device is None:
        return None
    if isinstance(device, str):
        return device.strip().lower()
    if isinstance(device, tuple) and len(device) == 2:
        code = int(device[0])
        if code == DL_DEVICE_CPU:
            return "cpu"
        if code in (DL_DEVICE_CUDA, DL_DEVICE_CUDA_MANAGED):
            return f"cuda:{int(device[1])}"
        return f"device({code},{int(device[1])})"
    return str(device).strip().lower()


def to_dlpack(
    arr: Any,
    *,
    stream: Optional[int] = None,
    max_version: Tuple[int, int] = DLPACK_MAX_VERSION,
    dl_device: Optional[Tuple[int, int]] = None,
    copy: Optional[bool] = None,
) -> Any:
    """Export an array supporting ``__dlpack__`` as a DLPack v1.0 PyCapsule.

    Falls back cleanly if a producer only supports the legacy DLPack v0.x
    ``__dlpack__(stream=...)`` signature.
    """
    dlpack_fn = getattr(arr, "__dlpack__", None)
    if not callable(dlpack_fn):
        arr = np.asarray(arr)
        dlpack_fn = arr.__dlpack__

    kwargs: Dict[str, Any] = {}
    if stream is not None:
        kwargs["stream"] = stream
    if max_version is not None:
        kwargs["max_version"] = tuple(max_version)
    if dl_device is not None:
        kwargs["dl_device"] = tuple(dl_device)
    if copy is not None:
        kwargs["copy"] = bool(copy)

    try:
        return dlpack_fn(**kwargs)
    except TypeError:
        legacy_kwargs: Dict[str, Any] = {}
        if stream is not None:
            legacy_kwargs["stream"] = stream
        return dlpack_fn(**legacy_kwargs)


def from_dlpack(
    obj: Any,
    *,
    device: Optional[Any] = None,
    copy: Optional[bool] = None,
) -> np.ndarray:
    """Import a DLPack producer as a ``np.ndarray`` with explicit CPU/CUDA checks.

    Uses NumPy 2.x ``np.from_dlpack(obj, device=..., copy=...)``. Rejects
    zero-copy CPU imports of CUDA tensors with a clear ``ValueError`` instead of
    silently failing or producing invalid host pointers.
    """
    req_dev = _normalize_device_request(device)
    src_dev: Optional[Tuple[int, int]] = None
    if hasattr(obj, "__dlpack_device__"):
        src_dev = dlpack_device(obj)

    if src_dev is not None and src_dev[0] == DL_DEVICE_CUDA:
        if req_dev is None or req_dev == "cpu":
            if copy is False:
                raise ValueError(
                    "Cannot zero-copy import a CUDA tensor into CPU NumPy (copy=False); "
                    "transfer to host CPU first (e.g. arr.cpu()) or use copy=True."
                )
            raise ValueError(
                "NumPy cannot directly wrap a CUDA DLPack tensor on CPU; "
                "transfer the tensor to CPU first (e.g. tensor.detach().cpu())."
            )

    if req_dev is not None and req_dev.startswith("cuda"):
        raise ValueError(
            f"korringa.dlpack.from_dlpack returns CPU np.ndarray and cannot place output on {req_dev!r}"
        )

    np_kwargs: Dict[str, Any] = {}
    if device is not None:
        np_kwargs["device"] = device
    if copy is not None:
        np_kwargs["copy"] = bool(copy)

    try:
        return np.from_dlpack(obj, **np_kwargs)
    except TypeError:
        return np.from_dlpack(obj)


def cuda_array_interface(arr: Any) -> Optional[Dict[str, Any]]:
    """Return the ``__cuda_array_interface__`` metadata dict if present, else ``None``."""
    cai = getattr(arr, "__cuda_array_interface__", None)
    if cai is None:
        return None
    if not isinstance(cai, dict):
        return dict(cai)
    return cai


def has_cuda_array_interface(arr: Any) -> bool:
    """Return ``True`` if ``arr`` exposes ``__cuda_array_interface__``."""
    return cuda_array_interface(arr) is not None


def get_array_namespace(*arrays: Any, api_version: Optional[str] = None) -> Any:
    """Return the Python Array API namespace shared by ``arrays``.

    Follows the Array API standard: delegates to ``__array_namespace__`` on each
    array, rejects incompatible non-NumPy namespaces, and falls back to NumPy
    for plain Python sequences/scalars.
    """
    if not arrays:
        return np

    namespaces = []
    for arr in arrays:
        ns_fn = getattr(arr, "__array_namespace__", None)
        if callable(ns_fn):
            ns = ns_fn() if api_version is None else ns_fn(api_version=api_version)
            namespaces.append(ns)
        elif isinstance(arr, (np.ndarray, np.generic)):
            namespaces.append(np)
        else:
            root_mod = type(arr).__module__.split(".", 1)[0]
            if root_mod == "torch" and "torch" in sys.modules:
                namespaces.append(sys.modules["torch"])
            elif root_mod in ("jax", "jaxlib") and "jax" in sys.modules:
                namespaces.append(sys.modules["jax"].numpy)
            elif root_mod == "cupy" and "cupy" in sys.modules:
                namespaces.append(sys.modules["cupy"])

    if not namespaces:
        return np

    first = namespaces[0]
    first_name = getattr(first, "__name__", repr(first))
    for ns in namespaces[1:]:
        ns_name = getattr(ns, "__name__", repr(ns))
        if ns is not first and ns_name != first_name:
            raise TypeError(
                f"Incompatible array namespaces: {first_name!r} and {ns_name!r}"
            )
    return first


__all__ = [
    "DL_DEVICE_CPU",
    "DL_DEVICE_CUDA",
    "DL_DEVICE_CUDA_HOST",
    "DL_DEVICE_CUDA_MANAGED",
    "DL_DEVICE_ROCM",
    "DLPACK_MAX_VERSION",
    "cuda_array_interface",
    "dlpack_device",
    "from_dlpack",
    "get_array_namespace",
    "has_cuda_array_interface",
    "to_dlpack",
]
