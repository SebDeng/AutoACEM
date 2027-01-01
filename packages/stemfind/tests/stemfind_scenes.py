"""Synthetic frames with known truth."""

from __future__ import annotations

import math

import numpy as np


def grid(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float))


def film_with_holes(n: int, holes: list[tuple[float, float, float]], rng, noise=0.15) -> np.ndarray:
    """Bright film of 1, dark round holes (x, y, r)."""
    x, y = grid(n)
    a = np.ones((n, n))
    for cx, cy, r in holes:
        a -= 0.9 / (1 + np.exp((np.hypot(x - cx, y - cy) - r) / 1.5))
    return a + noise * rng.standard_normal((n, n))


def turned(points: np.ndarray, deg: float, scale: float, shift) -> np.ndarray:
    t = math.radians(deg)
    m = scale * np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    return points @ m.T + np.asarray(shift, float)


def add_blobs(a: np.ndarray, spots, sigma: float = 3.0, height: float = 1.0) -> np.ndarray:
    """Add round particles at (x, y)."""
    a = a.copy()
    half = int(5 * sigma)
    for px, py in spots:
        i, j = round(px), round(py)
        y0, y1 = max(0, j - half), min(a.shape[0], j + half + 1)
        x0, x1 = max(0, i - half), min(a.shape[1], i + half + 1)
        if y0 < y1 and x0 < x1:
            y, x = np.mgrid[y0:y1, x0:x1]
            a[y0:y1, x0:x1] += height * np.exp(-((x - px) ** 2 + (y - py) ** 2) / (2 * sigma**2))
    return a


def particle(n: int, field_nm: float, at, radius_nm: float, waves, rng, noise: float,
             depth: float = 0.25) -> np.ndarray:
    """A bright disc with fringes of (spacing nm, direction deg) on a flat film, shot-like noise."""
    px = field_nm / n
    x, y = grid(n)
    x, y = (x - at[0]) * px, (y - at[1]) * px
    inside = 1 / (1 + np.exp((np.hypot(x, y) - radius_nm) / (2 * px)))
    f = np.zeros((n, n))
    for d, deg in waves:
        t = math.radians(deg)
        f += np.cos(2 * math.pi * (x * math.cos(t) + y * math.sin(t)) / d)
    a = 1 + inside * (3 + depth * f)
    return a + noise * np.sqrt(a) * rng.standard_normal((n, n))


def beam(n: int, at, r: float, sigma: float, rng, *, member=None) -> np.ndarray:
    """A lit disc with a soft edge; `member` is the specimen's transmission inside it."""
    from math import erf

    x, y = grid(n)
    d = (r - np.hypot(x - at[0], y - at[1])) / (math.sqrt(2) * sigma)
    table = np.linspace(-4, 4, 2001)
    edge = np.interp(d, table, [0.5 * (1 + erf(t)) for t in table])
    a = 20000 * edge * (1 if member is None else member)
    return a + 100 * rng.standard_normal((n, n))


def chip(n: int, windows, rng, noise=60.0) -> np.ndarray:
    """Dark membrane; windows (x, y, half side, film counts, [(x, y, r, counts), ...])."""
    x, y = grid(n)
    a = np.full((n, n), 300.0)
    for cx, cy, half, film, holes in windows:
        a[(abs(x - cx) <= half) & (abs(y - cy) <= half)] = film
        for hx, hy, r, counts in holes:
            a[np.hypot(x - hx, y - hy) <= r] = counts
    return a + noise * rng.standard_normal((n, n))
