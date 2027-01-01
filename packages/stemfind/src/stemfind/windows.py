"""The thin windows of a membrane chip, and the holes milled in them, on a low-magnification frame.

A window is a region well above the dark of the thick membrane. A hole is a round patch clearly
brighter than that window's own film. Where one window is fully open it sets the scale: a hole as
bright as it is open, or carries something too thin to see at this magnification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .image import erode, filled, gaussian, opened, regions


@dataclass(frozen=True)
class Hole:
    x: float
    y: float
    d_px: float
    counts: float
    open: float | None  # 0 as the window's film, 1 as an open window; None when none is open


@dataclass(frozen=True)
class Window:
    name: str
    x: float
    y: float
    width_px: int
    height_px: int
    film: float  # counts
    is_open: bool
    holes: list[Hole]


def find_windows(a: np.ndarray, *, min_area_px: int = 400, min_hole_px: float = 6.0) -> list[Window]:
    """The windows, named A, B, ... from left to right and top to bottom, with their holes.

    `a` is one frame, or the mean of several of the same view: a short look is noisy. `min_hole_px`
    is the smallest hole's diameter.
    """
    a = np.asarray(a, float)
    low, high = np.percentile(a, [5, 99.5])
    masks = regions(filled(opened(a > low + 0.25 * (high - low), 2)), min_area_px, diagonal=True)
    blurred = gaussian(a, 2.0)
    rows = []
    for m in masks:
        y, x = np.nonzero(m)
        film, holes = _holes(a, blurred, m, min_hole_px)
        rows.append((float(x.mean()), float(y.mean()), m, film, holes))
    # columns about a twelfth of the frame wide, each read from the top
    rows.sort(key=lambda r: (round(r[0] / (a.shape[1] / 12.8)), r[1]))
    level = _open_level([r[3] for r in rows])
    out = []
    for n, (x, y, m, film, holes) in enumerate(rows):
        is_open = level is not None and film >= 0.95 * level
        graded = [Hole(u, v, d, c, (c - film) / (level - film) if level and not is_open else None)
                  for u, v, d, c in holes]
        ys, xs = np.nonzero(m)
        out.append(Window(_name(n), x, y, int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1, film, is_open,
                          graded))
    return out


def _holes(a: np.ndarray, blurred: np.ndarray, window: np.ndarray,
           min_d: float) -> tuple[float, list[tuple[float, float, float, float]]]:
    """The film's level and the holes (x, y, diameter, counts) of one window."""
    core = erode(window, 3)
    if not core.any():
        core = window
    values = blurred[core]
    film = float(np.median(values))
    spread = float(np.median(np.abs(values - film))) * 1.4826
    top = float(np.percentile(values, 99.5))
    if top - film < 3 * spread:  # no step between the film and the brightest: no hole
        return film, []
    out = []
    bright = opened(core & (blurred > 0.5 * (film + top)))
    for m in regions(bright, math.pi * min_d**2 / 4, diagonal=True):
        y, x = np.nonzero(m)
        out.append((float(x.mean()), float(y.mean()), 2 * math.sqrt(len(x) / math.pi),
                    float(a[m].mean())))
    return film, out


def _open_level(films: list[float]) -> float | None:
    """The level of a window with nothing in it: far brighter than the other windows' film."""
    if len(films) < 3:
        return None
    middle, best = float(np.median(films)), max(films)
    return best if best > 1.3 * middle else None


def _name(n: int) -> str:
    return (_name(n // 26 - 1) if n >= 26 else "") + chr(ord("A") + n % 26)
