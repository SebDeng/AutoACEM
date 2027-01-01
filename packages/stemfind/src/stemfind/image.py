"""The few image operations the finders share, in NumPy alone.

Frames are 2D arrays. A point is (x, y) in pixels: x is the column, y is the row, so y runs down.
An angle is measured from +x towards +y.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


class NotFound(ValueError):
    """The frame does not hold what was asked for, or not clearly enough to say so."""


@dataclass(frozen=True)
class Circle:
    x: float
    y: float
    r: float
    rms_px: float  # of the edge points about the circle
    seen: float  # the share of the circumference inside the frame


def gaussian(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur, the frame mirrored at its border."""
    a = np.asarray(a, float)
    pad = math.ceil(4 * sigma)
    p = np.pad(a, pad, mode="symmetric")
    ky = np.fft.fftfreq(p.shape[0])[:, None]
    kx = np.fft.rfftfreq(p.shape[1])[None, :]
    f = np.fft.rfft2(p) * np.exp(-2 * (math.pi * sigma) ** 2 * (kx**2 + ky**2))
    return np.fft.irfft2(f, p.shape)[pad : pad + a.shape[0], pad : pad + a.shape[1]]


def erode(mask: np.ndarray, times: int = 1) -> np.ndarray:
    """Take off the outer pixel (4 neighbours), `times` over. The frame's border does not erode."""
    for _ in range(times):
        p = np.pad(mask, 1, constant_values=True)
        mask = mask & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return mask


def opened(mask: np.ndarray, times: int = 1) -> np.ndarray:
    """Erode then dilate: specks and bridges thinner than about 2 * times pixels go."""
    return ~erode(~erode(mask, times), times)


def label(mask: np.ndarray, *, diagonal: bool = False) -> tuple[np.ndarray, int]:
    """Number the connected regions of a mask 1..n (0 outside), joined by sides, or also corners."""
    h, w = mask.shape
    step = np.diff(np.pad(mask.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    row, start = np.nonzero(step == 1)
    end = np.nonzero(step == -1)[1]
    # each run of pixels is joined to the runs it touches in the next row
    wide = w + 3
    reach = int(diagonal)
    first = np.searchsorted(row * wide + end, (row + 1) * wide + start - reach, side="right")
    last = np.searchsorted(row * wide + start, (row + 1) * wide + end + reach, side="left")
    root = list(range(len(row)))

    def find(i: int) -> int:
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for i, (lo, hi) in enumerate(zip(first.tolist(), last.tolist(), strict=True)):
        for j in range(lo, hi):
            a, b = find(i), find(j)
            root[max(a, b)] = min(a, b)
    roots = np.array([find(i) for i in range(len(row))], int)
    names, number = np.unique(roots, return_inverse=True)
    out = np.zeros((h, w + 1), int)
    np.add.at(out, (row, start), number + 1)
    np.add.at(out, (row, end), -(number + 1))
    return np.cumsum(out, axis=1)[:, :w], len(names)


def regions(mask: np.ndarray, min_area: float, *, diagonal: bool = False) -> list[np.ndarray]:
    """The mask's connected regions of at least `min_area` pixels, one mask each."""
    lab, n = label(mask, diagonal=diagonal)
    area = np.bincount(lab.ravel(), minlength=n + 1)
    return [lab == i for i in range(1, n + 1) if area[i] >= min_area]


def filled(mask: np.ndarray) -> np.ndarray:
    """The mask with its enclosed gaps filled: a gap that reaches the frame's border stays."""
    lab, n = label(~mask)
    open_ = np.zeros(n + 1, bool)
    for side in (lab[0], lab[-1], lab[:, 0], lab[:, -1]):
        open_[side] = True
    open_[0] = False
    return ~open_[lab]


def rim(mask: np.ndarray, border: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """(x, y) of a region's outermost pixels, without those within `border` px of the frame's side."""
    edge = mask & ~erode(mask)
    edge[:border] = edge[-border:] = False
    edge[:, :border] = edge[:, -border:] = False
    y, x = np.nonzero(edge)
    return x.astype(float), y.astype(float)


def fit_circle(x: np.ndarray, y: np.ndarray, shape: tuple[int, int], soft: float = 3.0) -> Circle:
    """The circle through edge points; points more than about `soft` px off it count for less."""
    x0, y0 = x.mean(), y.mean()
    u, v = x - x0, y - y0
    c = np.linalg.lstsq(np.column_stack([u, v, np.ones_like(u)]), u**2 + v**2, rcond=None)[0]
    p = np.array([c[0] / 2, c[1] / 2, math.sqrt(max(c[2] + (c[0] ** 2 + c[1] ** 2) / 4, 1e-9))])
    for _ in range(30):
        d = np.maximum(np.hypot(u - p[0], v - p[1]), 1e-9)
        res = d - p[2]
        w = (1 + (res / soft) ** 2) ** -0.25  # the square root of the soft-L1 weight
        jac = np.column_stack([(p[0] - u) / d, (p[1] - v) / d, -np.ones_like(d)])
        step = np.linalg.lstsq(jac * w[:, None], -res * w, rcond=None)[0]
        p += step
        if np.abs(step).max() < 1e-4:
            break
    res = np.hypot(u - p[0], v - p[1]) - p[2]
    cx, cy, r = float(p[0] + x0), float(p[1] + y0), float(p[2])
    t = np.linspace(0, 2 * math.pi, 720, endpoint=False)
    px, py = cx + r * np.cos(t), cy + r * np.sin(t)
    seen = (px >= 0) & (px <= shape[1] - 1) & (py >= 0) & (py <= shape[0] - 1)
    return Circle(cx, cy, r, float(np.sqrt(np.median(res**2)) * 1.4826), float(seen.mean()))
