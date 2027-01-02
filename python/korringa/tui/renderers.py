"""Pure-NumPy + Rich terminal renderers for ``korringa`` TUI.

Works over plain SSH and ``tmux`` without Kitty/SIXEL protocols, ``Pillow``,
``matplotlib``, or ``textual``:

- ``rgb_to_halfblock`` / ``rgb_to_ansi_halfblock``: 24-bit truecolor upper half-block
  (``▀``) renderer with run-length color merging.
- ``braille_plot`` / ``plot_result_braille``: Unicode Braille (2x4 sub-pixel) multi-curve
  2D line plotter with min/mid/max ticks, axis labels, and inline legend.

SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from rich.text import Text

# Braille dot bitmask indexed by [row_0_to_3][col_0_to_1]
_BRAILLE_BITS = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)


def _resize_rgb(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Pure-NumPy RGB resize (area-weighted box average when downsampling, bilinear otherwise)."""
    in_h, in_w = arr.shape[:2]
    if in_h == out_h and in_w == out_w:
        return arr.astype(np.uint8, copy=False)

    f = arr.astype(np.float32)

    # Resample rows
    if out_h < in_h:
        edges = np.linspace(0.0, float(in_h), out_h + 1)
        row_out = np.empty((out_h, in_w, 3), dtype=np.float32)
        for r in range(out_h):
            i0 = int(np.floor(edges[r]))
            i1 = max(i0 + 1, min(in_h, int(np.ceil(edges[r + 1]))))
            row_out[r] = f[i0:i1].mean(axis=0)
    else:
        ys = np.linspace(0.0, max(0.0, float(in_h - 1)), out_h)
        i0 = np.floor(ys).astype(np.int32)
        i1 = np.minimum(i0 + 1, in_h - 1)
        wy = (ys - i0)[:, None, None].astype(np.float32)
        row_out = f[i0] * (1.0 - wy) + f[i1] * wy

    # Resample columns
    if out_w < in_w:
        edges = np.linspace(0.0, float(in_w), out_w + 1)
        out = np.empty((out_h, out_w, 3), dtype=np.float32)
        for c in range(out_w):
            j0 = int(np.floor(edges[c]))
            j1 = max(j0 + 1, min(in_w, int(np.ceil(edges[c + 1]))))
            out[:, c, :] = row_out[:, j0:j1, :].mean(axis=1)
    else:
        xs = np.linspace(0.0, max(0.0, float(in_w - 1)), out_w)
        j0 = np.floor(xs).astype(np.int32)
        j1 = np.minimum(j0 + 1, in_w - 1)
        wx = (xs - j0)[None, :, None].astype(np.float32)
        out = row_out[:, j0, :] * (1.0 - wx) + row_out[:, j1, :] * wx

    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _tight_crop_rgb(arr: np.ndarray, tol: int = 8) -> np.ndarray:
    """Tightly crop uniform outer background padding around foreground pixels."""
    if arr.shape[0] < 8 or arr.shape[1] < 8:
        return arr
    ref = arr[0, 0].astype(np.int16)
    diff = np.max(np.abs(arr.astype(np.int16) - ref[None, None, :]), axis=2)
    ys, xs = np.where(diff > tol)
    if ys.size == 0:
        return arr
    pad_y = max(2, int(0.03 * arr.shape[0]))
    pad_x = max(2, int(0.03 * arr.shape[1]))
    y0 = max(0, int(ys.min()) - pad_y)
    y1 = min(arr.shape[0], int(ys.max()) + pad_y + 1)
    x0 = max(0, int(xs.min()) - pad_x)
    x1 = min(arr.shape[1], int(xs.max()) + pad_x + 1)
    return arr[y0:y1, x0:x1]


def rgb_to_halfblock(
    rgb: np.ndarray,
    cols: int = 58,
    rows: int = 24,
    *,
    auto_crop: bool = False,
    crop_tol: int = 10,
) -> Text:
    """Convert an ``(H, W, 3)`` uint8 RGB image to 24-bit half-block Rich ``Text``."""
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] < 3 or cols <= 0 or rows <= 0:
        return Text("(no image)", style="dim")

    arr = np.asarray(rgb[:, :, :3], dtype=np.uint8)
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        return Text("(empty image)", style="dim")
    if auto_crop:
        arr = _tight_crop_rgb(arr, tol=crop_tol)

    cols_i = int(cols)
    rows_i = int(rows)
    resized = _resize_rgb(arr, rows_i * 2, cols_i)

    out = Text(no_wrap=True, overflow="crop")
    for r in range(rows_i):
        top = resized[2 * r]
        bot = resized[2 * r + 1]
        c = 0
        while c < cols_i:
            tr, tg, tb = int(top[c, 0]), int(top[c, 1]), int(top[c, 2])
            br, bg, bb = int(bot[c, 0]), int(bot[c, 1]), int(bot[c, 2])
            c_end = c + 1
            while (
                c_end < cols_i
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
        if r + 1 < rows_i:
            out.append("\n")
    return out


def rgb_to_ansi_halfblock(
    rgb: np.ndarray,
    cols: int = 58,
    rows: int = 24,
    *,
    auto_crop: bool = False,
) -> str:
    """Convert an ``(H, W, 3)`` RGB image into a raw 24-bit ANSI half-block string."""
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] < 3 or cols <= 0 or rows <= 0:
        return "(no image)"
    arr = np.asarray(rgb[:, :, :3], dtype=np.uint8)
    if auto_crop:
        arr = _tight_crop_rgb(arr)
    cols_i = int(cols)
    rows_i = int(rows)
    resized = _resize_rgb(arr, rows_i * 2, cols_i)

    lines: list[str] = []
    for r in range(rows_i):
        top = resized[2 * r]
        bot = resized[2 * r + 1]
        parts: list[str] = []
        c = 0
        while c < cols_i:
            tr, tg, tb = int(top[c, 0]), int(top[c, 1]), int(top[c, 2])
            br, bg, bb = int(bot[c, 0]), int(bot[c, 1]), int(bot[c, 2])
            c_end = c + 1
            while (
                c_end < cols_i
                and top[c_end, 0] == tr
                and top[c_end, 1] == tg
                and top[c_end, 2] == tb
                and bot[c_end, 0] == br
                and bot[c_end, 1] == bg
                and bot[c_end, 2] == bb
            ):
                c_end += 1
            parts.append(f"\x1b[38;2;{tr};{tg};{tb};48;2;{br};{bg};{bb}m" + "▀" * (c_end - c))
            c = c_end
        parts.append("\x1b[0m")
        lines.append("".join(parts))
    return "\n".join(lines)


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


def _draw_line(
    mask: np.ndarray,
    owner: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    sid: int,
) -> None:
    """Integer Bresenham rasterizer into a ``(py, px)`` Braille sub-pixel canvas."""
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
    """Render a multi-curve Unicode Braille (2x4 sub-pixel) 2D plot as Rich ``Text``.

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
        n = min(xa.size, ya.size)
        if n == 0:
            continue
        xa, ya = xa[:n], ya[:n]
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
    owner = np.full((ph, pw), -1, dtype=np.int16)
    mask = np.zeros((ph, pw), dtype=bool)

    for sid, (_label, xa, ya, _color) in enumerate(cleaned):
        pxs = np.clip(np.round((xa - x_min) / (x_max - x_min) * (pw - 1)).astype(int), 0, pw - 1)
        pys = np.clip(np.round((y_max - ya) / (y_max - y_min) * (ph - 1)).astype(int), 0, ph - 1)
        if pxs.size == 1:
            mask[pys[0], pxs[0]] = True
            owner[pys[0], pxs[0]] = sid
        else:
            for i in range(pxs.size - 1):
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

    out.append(" " * tick_w + " └" + "─" * cols + "\n", style="#64748b")
    xl_s = _fmt_tick(x_min)
    xr_s = _fmt_tick(x_max)
    gap = cols - len(xl_s) - len(xr_s)
    if xlabel and gap >= len(xlabel) + 4:
        left_pad = (gap - len(xlabel)) // 2
        right_pad = gap - len(xlabel) - left_pad
        xline = " " * (tick_w + 2) + xl_s + " " * left_pad + xlabel + " " * right_pad + xr_s
    else:
        xline = " " * (tick_w + 2) + xl_s + " " * max(1, gap) + xr_s
    out.append(xline + "\n", style="#94a3b8")

    if ylabel:
        out.append(f" {' ' * (tick_w - 1)}y: {ylabel}\n", style="dim")

    out.append(" " * (tick_w + 2))
    for i, (label, _xa, _ya, color) in enumerate(cleaned):
        if i > 0:
            out.append("  ")
        out.append("━━ ", style=color)
        out.append(label, style="#cbd5e1")
    out.append("\n")
    return out


def plot_result_braille(
    result: Any,
    *,
    quantity: str = "intensity",
    cols: int = 62,
    rows: int = 12,
) -> Text:
    """Render a Braille curve from a ``SimulationResult`` or loaded result dictionary."""
    if isinstance(result, Mapping):
        scan_type = str(result.get("scan_type", "polar")).lower()
        energies = np.asarray(result.get("energies_eV", []), dtype=np.float64)
        theta = np.asarray(result.get("theta_deg", []), dtype=np.float64)
        phi = np.asarray(result.get("phi_deg", []), dtype=np.float64)
        qmap = {
            "intensity": result.get("intensity", []),
            "chi": result.get("chi", []),
            "direct": result.get("intensity_direct", []),
        }
    else:
        scan_type = str(getattr(result, "scan_type", "polar")).lower()
        energies = np.asarray(getattr(result, "energies_eV", []), dtype=np.float64)
        theta = np.asarray(getattr(result, "theta_deg", []), dtype=np.float64)
        phi = np.asarray(getattr(result, "phi_deg", []), dtype=np.float64)
        qmap = {
            "intensity": getattr(result, "intensity", []),
            "chi": getattr(result, "chi", []),
            "direct": getattr(result, "intensity_direct", []),
        }

    q = quantity.strip().lower()
    y = np.asarray(qmap.get(q, qmap["intensity"]), dtype=np.float64)
    ylabel = {"intensity": "I (a.u.)", "chi": "χ = (I - I₀)/I₀", "direct": "I₀ (a.u.)"}.get(q, q)

    if scan_type == "energy":
        x = energies
        xlabel = "Kinetic energy (eV)"
        title = f"PhD Energy Scan — {ylabel}"
        return braille_plot(
            [(q, x, y, "#38bdf8")], cols=cols, rows=rows, title=title, xlabel=xlabel, ylabel=ylabel
        )

    if scan_type == "azimuthal":
        x = phi
        xlabel = "Azimuth φ (deg)"
        title = f"Azimuthal Scan — {ylabel}"
        return braille_plot(
            [(q, x, y, "#f59e0b")], cols=cols, rows=rows, title=title, xlabel=xlabel, ylabel=ylabel
        )

    y_shape: tuple[int, ...] = y.shape
    if scan_type == "stereographic" and len(y_shape) >= 2:
        n_th, n_ph = int(y_shape[-2]), int(y_shape[-1])
        # Show radial profile averaged over phi plus slice at phi=0
        if theta.ndim == 2 and theta.shape == (n_th, n_ph):
            th_1d = theta[:, 0]
        elif theta.size == n_th * n_ph:
            th_1d = theta.reshape((n_th, n_ph))[:, 0]
        elif theta.size == n_th:
            th_1d = theta.ravel()
        else:
            th_1d = np.linspace(0.0, float(np.nanmax(theta)) if theta.size else 70.0, n_th)
        y_2d = y.reshape((n_th, n_ph)) if len(y_shape) > 2 else y
        y_mean = np.nanmean(y_2d, axis=1)
        y_slice = y_2d[:, 0]
        return braille_plot(
            [
                ("φ-avg", th_1d, y_mean, "#38bdf8"),
                ("φ=0°", th_1d, y_slice, "#f59e0b"),
            ],
            cols=cols,
            rows=rows,
            title=f"Stereographic Radial Profile — {ylabel}",
            xlabel="Polar θ (deg)",
            ylabel=ylabel,
        )

    # Default: polar scan I(theta)
    series: list[tuple[str, np.ndarray, np.ndarray, str]] = [(q, theta, y, "#38bdf8")]
    if q == "intensity":
        y0 = np.asarray(qmap["direct"], dtype=np.float64)
        if y0.size == y.size and np.any(np.isfinite(y0)):
            series.append(("I₀ direct", theta, y0, "#94a3b8"))
    return braille_plot(
        series,
        cols=cols,
        rows=rows,
        title=f"Polar Scan — {ylabel}",
        xlabel="Polar θ (deg)",
        ylabel=ylabel,
    )


__all__ = [
    "braille_plot",
    "plot_result_braille",
    "rgb_to_ansi_halfblock",
    "rgb_to_halfblock",
]
