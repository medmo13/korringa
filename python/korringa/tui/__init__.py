"""Optional interactive Textual TUI package for ``korringa``.

Core imports of ``korringa``, ``korringa.viz``, ``korringa.tui.builder``, and
``korringa.tui.renderers`` never import ``textual``. Install the optional UI extra
with ``pip install "korringa[tui]"`` to launch the interactive workbench.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .app import KorringaTUIApp as KorringaTUIApp


def _require_textual() -> None:
    try:
        import textual  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            'Optional TUI dependency missing. Install with: pip install "korringa[tui]"'
        ) from exc


def launch_tui(*args: Any, **kwargs: Any) -> int:
    """Launch the interactive ``korringa`` Textual workbench."""
    from .app import launch_tui as _launch_tui

    return _launch_tui(*args, **kwargs)


def __getattr__(name: str) -> Any:
    if name == "KorringaTUIApp":
        _require_textual()
        from .app import KorringaTUIApp

        return KorringaTUIApp
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["KorringaTUIApp", "launch_tui"]
