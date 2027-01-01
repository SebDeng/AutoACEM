"""The few image filters the readers need, in NumPy (edges mirrored, as SciPy's default)."""

from __future__ import annotations

import numpy as np


def _along(a: np.ndarray, axis: int, reach: int) -> tuple[np.ndarray, int]:
    """The array with `axis` last, padded by `reach` mirrored pixels, and that axis's length."""
    b = np.moveaxis(a, axis, -1)
    return np.pad(b, ((0, 0), (reach, reach)), mode="symmetric"), b.shape[-1]


def gaussian(a: np.ndarray, sigma: float) -> np.ndarray:
    """A 2D Gaussian blur, cut at 4 sigma."""
    reach = int(4 * sigma + 0.5)
    x = np.arange(-reach, reach + 1)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    out = np.asarray(a, dtype=float)
    for axis in (0, 1):
        padded, n = _along(out, axis, reach)
        out = np.moveaxis(
            sum(w * padded[:, i:i + n] for i, w in enumerate(kernel)), -1, axis)
    return out


def box_max(a: np.ndarray, size: int) -> np.ndarray:
    """The largest value in the odd size x size box around each pixel."""
    out = a
    for axis in (0, 1):
        padded, n = _along(out, axis, size // 2)
        best = padded[:, :n].copy()
        for i in range(1, size):
            np.maximum(best, padded[:, i:i + n], out=best)
        out = np.moveaxis(best, -1, axis)
    return out


def box_median(a: np.ndarray, size: int, every: int = 4) -> np.ndarray:
    """The median of the odd size x size box, taken at every 4th pixel and interpolated between."""
    half = size // 2
    padded = np.pad(a, half, mode="symmetric")
    nodes = [np.unique(np.append(np.arange(0, n, every), n - 1)) for n in a.shape]
    boxes = np.lib.stride_tricks.sliding_window_view(padded, (size, size))
    rows = [np.median(boxes[r, nodes[1]].reshape(len(nodes[1]), -1), axis=1) for r in nodes[0]]
    return _interpolate(np.array(rows), nodes, a.shape)


def _interpolate(v: np.ndarray, nodes: list[np.ndarray], shape: tuple[int, ...]) -> np.ndarray:
    for axis, (at, n) in enumerate(zip(nodes, shape, strict=True)):
        if len(at) == 1:
            v = np.repeat(v, n, axis=axis)
            continue
        x = np.arange(n)
        i = np.clip(np.searchsorted(at, x, side="right") - 1, 0, len(at) - 2)
        t = (x - at[i]) / (at[i + 1] - at[i])
        t = t[:, None] if axis == 0 else t
        v = np.take(v, i, axis=axis) * (1 - t) + np.take(v, i + 1, axis=axis) * t
    return v


def robust_sigma(a: np.ndarray) -> float:
    """The standard deviation a Gaussian with this median absolute deviation would have."""
    return 1.4826 * float(np.median(np.abs(a - np.median(a))))


def radii(shape: tuple[int, ...], centre: tuple[float, float]) -> np.ndarray:
    """Each pixel's distance from `centre` (row, column)."""
    return np.hypot(np.arange(shape[0])[:, None] - centre[0], np.arange(shape[1]) - centre[1])


def destripe(a: np.ndarray, centre: tuple[float, float], radius: float = 40.0) -> np.ndarray:
    """Each column's median, then each row's, taken off; both are read `radius` from the centre."""
    outside = radii(a.shape, centre) > radius
    for axis in (0, 1):
        level = np.nanmedian(np.where(outside, a, np.nan), axis=axis, keepdims=True)
        a = a - np.nan_to_num(level)
    return a
