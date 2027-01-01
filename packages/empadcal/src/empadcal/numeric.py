"""The few numerical helpers the methods share, so that NumPy is the only dependency."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def wavelength_nm(ht_kv: float) -> float:
    """The electron's relativistic wavelength."""
    v = ht_kv * 1e3
    return 1.22643 / np.sqrt(v * (1 + 0.97847e-6 * v))


def bilinear(image: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """``image`` read between its pixels; NaN outside it."""
    y0 = np.clip(np.floor(rows).astype(int), 0, image.shape[0] - 2)
    x0 = np.clip(np.floor(cols).astype(int), 0, image.shape[1] - 2)
    fy, fx = rows - y0, cols - x0
    out = (
        image[y0, x0] * (1 - fy) * (1 - fx) + image[y0, x0 + 1] * (1 - fy) * fx
        + image[y0 + 1, x0] * fy * (1 - fx) + image[y0 + 1, x0 + 1] * fy * fx
    )
    return np.where((fy >= 0) & (fy <= 1) & (fx >= 0) & (fx <= 1), out, np.nan)


def blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """A Gaussian blur of ``sigma`` pixels, the edges mirrored."""
    reach = max(1, int(4 * sigma + 0.5))
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    for axis in (0, 1):
        pad = [(reach, reach) if k == axis else (0, 0) for k in (0, 1)]
        wide = np.pad(image, pad, mode="symmetric")
        image = np.apply_along_axis(np.convolve, axis, wide, kernel, mode="valid")
    return image


def peak_offset(c: np.ndarray, i: int, j: int) -> tuple[float, float]:
    """The sub-pixel offset (row, column) of a maximum at (i, j), by a parabola along each axis."""

    def vertex(a: float, b: float, d: float) -> float:
        curvature = a - 2 * b + d
        if not np.isfinite(curvature) or curvature >= 0:
            return 0.0
        return float(np.clip(0.5 * (a - d) / curvature, -0.5, 0.5))

    return vertex(c[i - 1, j], c[i, j], c[i + 1, j]), vertex(c[i, j - 1], c[i, j], c[i, j + 1])


def simplex(
    cost: Callable[[np.ndarray], float], start: np.ndarray, spread: np.ndarray,
    *, tol: float = 1e-5, most: int = 800,
) -> tuple[np.ndarray, float]:
    """The minimum of ``cost`` near ``start`` by the Nelder-Mead simplex, and its value there.

    ``spread`` is the first simplex's size along each parameter; the search ends when the simplex is
    ``tol`` of it and its costs agree to 1e-9.
    """
    start, spread = np.asarray(start, float), np.asarray(spread, float)
    x = np.vstack([start, start + np.diag(spread)])
    f = np.array([cost(p) for p in x])
    for _ in range(most):
        order = np.argsort(f, kind="stable")
        x, f = x[order], f[order]
        if np.all(np.abs(x[1:] - x[0]) <= tol * np.abs(spread)) and f[-1] - f[0] <= 1e-9:
            break
        middle = x[:-1].mean(0)
        tried = 2 * middle - x[-1]
        value = cost(tried)
        if value < f[0]:
            further = 3 * middle - 2 * x[-1]
            better = cost(further)
            x[-1], f[-1] = (further, better) if better < value else (tried, value)
        elif value < f[-2]:
            x[-1], f[-1] = tried, value
        else:
            inner = 0.5 * (middle + (tried if value < f[-1] else x[-1]))
            held = cost(inner)
            if held < min(value, f[-1]):
                x[-1], f[-1] = inner, held
            else:
                x[1:] = x[0] + 0.5 * (x[1:] - x[0])
                f[1:] = [cost(p) for p in x[1:]]
    best = int(np.argmin(f))
    return x[best], float(f[best])
