"""The few image operations the checks share, in NumPy."""

from __future__ import annotations

import numpy as np

Array = np.ndarray


def hann2(shape: tuple[int, int]) -> Array:
    return np.outer(np.hanning(shape[0]), np.hanning(shape[1]))


def centre_crop(a: Array, side: int) -> Array:
    h, w = a.shape
    y0, x0 = (h - side) // 2, (w - side) // 2
    return a[y0 : y0 + side, x0 : x0 + side]


def detrend(a: Array) -> Array:
    """`a` less its least-squares plane."""
    yy, xx = np.indices(a.shape)
    design = np.column_stack([np.ones(a.size), yy.ravel(), xx.ravel()])
    coef, *_ = np.linalg.lstsq(design, a.ravel(), rcond=None)
    return a - (design @ coef).reshape(a.shape)


def fourier_shift(a: Array, dy: float, dx: float) -> Array:
    """`a` moved by (+dy, +dx) px: fourier_shift(a, 1, 0) equals np.roll(a, 1, axis=0)."""
    ky = np.fft.fftfreq(a.shape[0])[:, None]
    kx = np.fft.fftfreq(a.shape[1])[None, :]
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2j * np.pi * (ky * dy + kx * dx))).real


def gaussian(a: Array, sigma: float) -> Array:
    """Gaussian blur with mirrored edges, cut at 4 sigma."""
    r = int(4 * sigma + 0.5)
    x = np.arange(-r, r + 1)
    kernel = np.exp(-(x**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    out = np.asarray(a, float)
    for axis in (0, 1):
        out = np.moveaxis(out, axis, -1)
        size = out.shape[-1]
        padded = np.pad(out, ((0, 0), (r, r)), mode="symmetric")
        n = size + 2 * r
        full = np.fft.irfft(np.fft.rfft(padded) * np.fft.rfft(kernel, n), n)
        out = np.moveaxis(full[:, 2 * r : 2 * r + size], -1, axis)
    return out


def bilinear(a: Array, y: Array, x: Array) -> Array:
    """`a` read at (y, x) by bilinear interpolation; points outside read the nearest edge."""
    y = np.clip(y, 0, a.shape[0] - 1)
    x = np.clip(x, 0, a.shape[1] - 1)
    i = np.minimum(y.astype(int), a.shape[0] - 2)
    j = np.minimum(x.astype(int), a.shape[1] - 2)
    v, u = y - i, x - j
    return (
        a[i, j] * (1 - v) * (1 - u)
        + a[i + 1, j] * v * (1 - u)
        + a[i, j + 1] * (1 - v) * u
        + a[i + 1, j + 1] * v * u
    )


def local_maxima(a: Array, size: int) -> Array:
    """True where a pixel is the largest of the (odd) size x size box about it."""
    r = size // 2
    top = np.pad(a, r, constant_values=-np.inf)
    for axis in (0, 1):
        top = np.lib.stride_tricks.sliding_window_view(top, size, axis=axis).max(axis=-1)
    return a == top


def wrap(x: Array | float) -> Array | float:
    """An angle in radians, brought into [-pi, pi)."""
    return (np.asarray(x) + np.pi) % (2 * np.pi) - np.pi


def vertex(left: float, mid: float, right: float) -> float:
    """Where a parabola through three neighbours peaks, in px from the middle one, at most 0.5."""
    curve = left - 2 * mid + right
    return 0.0 if curve >= 0 else float(np.clip(0.5 * (left - right) / curve, -0.5, 0.5))


def electron_wavelength_a(kv: float) -> float:
    volts = kv * 1e3
    return 12.2643 / np.sqrt(volts * (1 + 0.97847e-6 * volts))
