"""Optional Textual terminal user interface for Taris.

The standalone Taris TUI has been unified into ``korringa.tui.app``
(``Korringa Studio``). Both ``TarisTUI`` and ``run_tui`` delegate directly
to ``korringa.tui.app`` so ``taris tui`` launches the unified workbench.

Install optional dependencies with::

    pip install "korringa[tui]"
"""

from __future__ import annotations

import pathlib
from typing import Any

_INSTALL_MSG = (
    'Unified TUI requires korringa and textual. Install with: pip install "korringa[tui]"'
)


def _import_unified_tui() -> tuple[Any, Any]:
    try:
        from korringa.tui.app import KorringaTUIApp, launch_tui
    except ImportError as exc:
        raise ImportError(_INSTALL_MSG) from exc
    return KorringaTUIApp, launch_tui


def run_tui(
    structure_path: str | pathlib.Path | None = None,
    preset: str | None = None,
    *,
    export_dir: str | pathlib.Path | None = None,
) -> int:
    """Launch the unified Korringa Studio Textual workbench."""
    _, launch_tui = _import_unified_tui()
    return int(
        launch_tui(
            preset=preset,
            structure_path=structure_path,
            export_dir=export_dir,
        )
    )


def __getattr__(name: str) -> Any:
    if name == "TarisTUI":
        KorringaTUIApp, _ = _import_unified_tui()
        return KorringaTUIApp
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["TarisTUI", "run_tui"]
