"""Zero-extra-dependency terminal renderers for Taris Textual TUI.

Provides:
- ``rgb_to_halfblock``: 24-bit truecolor Unicode upper-half-block (▀) renderer
  for displaying ``taris.viz.render_cluster_image`` PNG/RGB arrays directly in
  any modern terminal (works over SSH, tmux, GNOME Terminal, Ghostty, Kitty,
  WezTerm, iTerm2).
- ``braille_plot``: Crisp Unicode Braille (2x4 sub-pixel) multi-curve 2D line
  plotter with axis ticks, title, and compact legend.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from PIL import Image
from rich.text import Text

# Braille dot bitmask indexed by [row_0_to_3][col_0_to_1]
_BRAILLE_BITS = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)


def rgb_to_halfblock(rgb: np.ndarray, cols: int = 58, rows: int = 24) -> Text:
    """Convert an ``(H, W, 3)`` uint8 RGB image to 24-bit half-block Rich text.

    Each character cell encodes two vertically stacked pixels: the top pixel as
    foreground on ``▀`` and the bottom pixel as background.
    """
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] < 3 or cols <= 0 or rows <= 0:
        return Text("(no image)", style="dim")

    arr = np.asarray(rgb[:, :, :3], dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    resized = np.asarray(img.resize((int(cols), int(rows * 2)), Image.Resampling.LANCZOS), dtype=np.uint8)

    out = Text(no_wrap=True, overflow="crop")
    for r in range(rows):
        top = resized[2 * r]
        bot = resized[2 * r + 1]
        # Run-length merge adjacent cells sharing identical (fg, bg) colors
        c = 0
        while c < cols:
            tr, tg, tb = int(top[c, 0]), int(top[c, 1]), int(top[c, 2])
            br, bg, bb = int(bot[c, 0]), int(bot[c, 1]), int(bot[c, 2])
            c_end = c + 1
            while (
                c_end < cols
                and top[c_end, 0] == tr
                and top[c_end, 1] == tg
                and top[c_end, 2] == tb
                and bot[c_end, 0] == br
                and bot[c_end, 1] == bg
                and bot[c_end, 2] == bb
            ):
                c_end += 1
            style = f"#{tr:02x}{tg:02x}{tb:02x} on #{br:02x}{bg:02x}{bb:02x}"
            out.append("▀" * (c_end - c), style=style)
            c = c_end
        if r + 1 < rows:
            out.append("\n")
    return out


def _fmt_tick(val: float) -> str:
    av = abs(val)
    if av == 0.0:
        return "0"
    if av >= 1000.0 or av < 0.01:
        return f"{val:.1e}"
    if av >= 100.0:
        return f"{val:.0f}"
    if av >= 10.0:
        return f"{val:.1f}"
    return f"{val:.2f}"


def _draw_line(mask: np.ndarray, owner: np.ndarray, x0: int, y0: int, x1: int, y1: int, sid: int) -> None:
    """Integer Bresenham rasterizer into a (py, px) Braille sub-pixel canvas."""
    ph, pw = mask.shape
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    cx, cy = x0, y0
    while True:
        if 0 <= cy < ph and 0 <= cx < pw:
            mask[cy, cx] = True
            owner[cy, cx] = sid
        if cx == x1 and cy == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            cx += sx
        if e2 <= dx:
            err += dx
            cy += sy


def braille_plot(
    series: Sequence[tuple[str, np.ndarray, np.ndarray, str]],
    *,
    cols: int = 60,
    rows: int = 12,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    y_range: tuple[float, float] | None = None,
    x_range: tuple[float, float] | None = None,
) -> Text:
    """Render a crisp multi-curve Unicode Braille line plot as a Rich ``Text``.

    Parameters
    ----------
    series:
        Sequence of ``(label, x_values, y_values, rich_color)`` tuples.
    """
    cols = max(12, int(cols))
    rows = max(4, int(rows))

    cleaned: list[tuple[str, np.ndarray, np.ndarray, str]] = []
    xs_all: list[np.ndarray] = []
    ys_all: list[np.ndarray] = []
    for label, xv, yv, color in series:
        xa = np.asarray(xv, dtype=np.float64).ravel()
        ya = np.asarray(yv, dtype=np.float64).ravel()
        n = min(len(xa), len(ya))
        if n == 0:
            continue
        xa = xa[:n]
        ya = ya[:n]
        ok = np.isfinite(xa) & np.isfinite(ya)
        if not np.any(ok):
            continue
        xa, ya = xa[ok], ya[ok]
        cleaned.append((str(label), xa, ya, str(color)))
        xs_all.append(xa)
        ys_all.append(ya)

    out = Text()
    if title:
        out.append(f" {title}\n", style="bold #e2e8f0")

    if not cleaned:
        out.append("  (no finite data to plot yet)\n", style="dim italic")
        return out

    x_min = float(x_range[0]) if x_range is not None else float(min(np.min(a) for a in xs_all))
    x_max = float(x_range[1]) if x_range is not None else float(max(np.max(a) for a in xs_all))
    y_min = float(y_range[0]) if y_range is not None else float(min(np.min(a) for a in ys_all))
    y_max = float(y_range[1]) if y_range is not None else float(max(np.max(a) for a in ys_all))

    if x_max <= x_min:
        pad = max(1.0, abs(x_min) * 0.1)
        x_min -= pad
        x_max += pad
    if y_max <= y_min:
        pad = max(1.0, abs(y_min) * 0.1)
        y_min -= pad
        y_max += pad

    pw = cols * 2
    ph = rows * 4
    # Per-series bitmasks so overlapping curves cleanly take the latest drawn color
    owner = np.full((ph, pw), -1, dtype=np.int16)
    mask = np.zeros((ph, pw), dtype=bool)

    for sid, (_label, xa, ya, _color) in enumerate(cleaned):
        pxs = np.clip(np.round((xa - x_min) / (x_max - x_min) * (pw - 1)).astype(int), 0, pw - 1)
        pys = np.clip(np.round((y_max - ya) / (y_max - y_min) * (ph - 1)).astype(int), 0, ph - 1)
        if len(pxs) == 1:
            mask[pys[0], pxs[0]] = True
            owner[pys[0], pxs[0]] = sid
        else:
            for i in range(len(pxs) - 1):
                _draw_line(mask, owner, int(pxs[i]), int(pys[i]), int(pxs[i + 1]), int(pys[i + 1]), sid)

    tick_w = 8
    y_mid = 0.5 * (y_min + y_max)
    for r in range(rows):
        if r == 0:
            ytxt = f"{_fmt_tick(y_max):>{tick_w}}"
        elif r == rows // 2:
            ytxt = f"{_fmt_tick(y_mid):>{tick_w}}"
        elif r == rows - 1:
            ytxt = f"{_fmt_tick(y_min):>{tick_w}}"
        else:
            ytxt = " " * tick_w
        out.append(ytxt + " │", style="#94a3b8")

        for c in range(cols):
            bits = 0
            last_sid = -1
            for dr in range(4):
                pr = r * 4 + dr
                for dc in range(2):
                    pc = c * 2 + dc
                    if mask[pr, pc]:
                        bits |= _BRAILLE_BITS[dr][dc]
                        if owner[pr, pc] >= last_sid:
                            last_sid = int(owner[pr, pc])
            if bits == 0:
                out.append(" ")
            else:
                out.append(chr(0x2800 + bits), style=cleaned[last_sid][3])
        out.append("\n")

    # Bottom axis
    out.append(" " * tick_w + " └" + "─" * cols + "\n", style="#64748b")
    xl_s = _fmt_tick(x_min)
    xr_s = _fmt_tick(x_max)
    mid_lbl = xlabel
    gap = cols - len(xl_s) - len(xr_s)
    if mid_lbl and gap >= len(mid_lbl) + 4:
        left_pad = (gap - len(mid_lbl)) // 2
        right_pad = gap - len(mid_lbl) - left_pad
        xline = " " * (tick_w + 2) + xl_s + " " * left_pad + mid_lbl + " " * right_pad + xr_s
    else:
        xline = " " * (tick_w + 2) + xl_s + " " * max(1, gap) + xr_s
    out.append(xline + "\n", style="#94a3b8")

    if ylabel:
        out.append(f" {' ' * (tick_w - 1)}y: {ylabel}\n", style="dim")

    # Compact inline legend
    leg_prefix = " " * (tick_w + 2)
    out.append(leg_prefix)
    for i, (label, _xa, _ya, color) in enumerate(cleaned):
        if i > 0:
            out.append("  ")
        out.append("━━ ", style=color)
        out.append(label, style="#cbd5e1")
    out.append("\n")
    return out
