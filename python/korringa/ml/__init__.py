"""Optional PyTorch and JAX autograd plug adapters for Korringa.

Korringa's C++/CUDA core executes 100% of forward multiple-scattering and exact
implicit adjoint physics. ``korringa.ml.torch`` and ``korringa.ml.jax`` are
thin (~50-line) optional adapters that hook those compiled kernels into
framework autograd tapes with zero import-time dependency on either framework.
"""

from __future__ import annotations

import importlib.util
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .jax import predict_ped_jax as predict_ped_jax
    from .torch import KorringaPEDFunction as KorringaPEDFunction
    from .torch import predict_ped_torch as predict_ped_torch


def has_torch() -> bool:
    """Return ``True`` if PyTorch is importable (without importing it)."""
    return importlib.util.find_spec("torch") is not None


def has_jax() -> bool:
    """Return ``True`` if JAX is importable (without importing it)."""
    return importlib.util.find_spec("jax") is not None


def __getattr__(name: str) -> Any:
    if name in ("KorringaPEDFunction", "predict_ped_torch"):
        from . import torch as _torch_mod

        return getattr(_torch_mod, name)
    if name == "predict_ped_jax":
        from . import jax as _jax_mod

        return getattr(_jax_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "KorringaPEDFunction",
    "has_jax",
    "has_torch",
    "predict_ped_jax",
    "predict_ped_torch",
]
