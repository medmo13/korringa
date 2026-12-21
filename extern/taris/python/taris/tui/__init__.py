"""Optional Textual terminal user interface for Taris.

Install optional dependencies with::

    pip install "taris[tui]"
"""

from __future__ import annotations

import pathlib
from typing import Any

_INSTALL_MSG = 'Optional TUI dependency missing. Install with: pip install "taris[tui]"'


def _require_textual() -> None:
    try:
        import textual  # noqa: F401
    except ImportError as exc:
        raise ImportError(_INSTALL_MSG) from exc


def run_tui(
    structure_path: str | pathlib.Path | None = None,
    preset: str = "ped",
    *,
    initial_preset: str | None = None,
) -> None:
    """Launch the interactive Taris Textual application."""
    _require_textual()
    from .app import TarisTUI

    app = TarisTUI(
        structure_path=structure_path,
        spectroscopy_preset=preset,
        initial_preset=initial_preset,
    )
    app.run()


def __getattr__(name: str) -> Any:
    if name == "TarisTUI":
        _require_textual()
        from .app import TarisTUI

        return TarisTUI
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["TarisTUI", "run_tui"]
