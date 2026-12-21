"""Allow running the Taris CLI via ``python -m taris``."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
