"""Fourier ring correlation of two reconstructions of one field, registered first."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from .arrays import Array, centre_crop, detrend, fourier_shift, hann2, vertex

BAND_EDGES_A = (np.inf, 20.0, 10.0, 5.0, 3.3, 2.0, 1.25, 0.8)
FIRST_RINGS = 3  # the first rings hold few pixels and dip at random
SMOOTH_RINGS = 7


def _refine(c: Array, i: int, j: int) -> tuple[float, float]:
    h, w = c.shape
    dy = i + vertex(c[i - 1, j], c[i, j], c[(i + 1) % h, j])
    dx = j + vertex(c[i, j - 1], c[i, j], c[i, (j + 1) % w])
    return (dy - h if dy > h / 2 else dy), (dx - w if dx > w / 2 else dx)


def register(
    a: Array,
    b: Array,
    guess: tuple[float, float] | None = None,
    radius_px: float = 0.0,
    band_px: tuple[float, float] = (12.0, 48.0),
) -> tuple[float, float]:
    """The shift (dy, dx) in px that lays `b` on `a`: fourier_shift(b, dy, dx) matches `a`.

    Without a guess, the peak of the phase correlation over the whole square. With one, the guess
    itself (radius 0), or the peak of the cross-correlation within `radius_px` of it, both images
    band-passed to periods between `band_px`.
    """
    if guess is not None and radius_px <= 0:
        return float(guess[0]), float(guess[1])
    win = hann2(a.shape)
    cross = np.fft.fft2(a * win) * np.conj(np.fft.fft2(b * win))
    if guess is None:
        c = np.fft.ifft2(cross / (np.abs(cross) + 1e-12)).real
    else:
        ky, kx = np.fft.fftfreq(a.shape[0])[:, None], np.fft.fftfreq(a.shape[1])[None, :]
        kr = np.hypot(ky, kx)
        c = np.fft.ifft2(cross * ((kr > 1 / band_px[1]) & (kr < 1 / band_px[0]))).real
        far = np.hypot(ky * a.shape[0] - guess[0], kx * a.shape[1] - guess[1]) > radius_px
        if far.all():
            raise ValueError("the guessed shift lies outside the kept square")
        i, j = np.unravel_index(np.argmax(np.where(far, -np.inf, c)), c.shape)
        return _refine(c, int(i), int(j))
    i, j = np.unravel_index(np.argmax(c), c.shape)
    return _refine(c, int(i), int(j))


def ring_correlation(
    a: Array, b: Array, exclude: Array | None = None
) -> tuple[Array, Array, Array]:
    """(k, frc, count) of two registered squares, k in cycles per px; one-pixel rings.

    `exclude` marks Fourier pixels (zero frequency at the centre) left out of every ring.
    """
    n = a.shape[0]
    win = hann2(a.shape)
    fa, fb = (np.fft.fftshift(np.fft.fft2(x * win)).ravel() for x in (a, b))
    yy, xx = np.indices((n, n)) - n // 2
    ring = np.hypot(yy, xx).astype(int).ravel()
    keep = np.ones(ring.size) if exclude is None else (~exclude).ravel().astype(float)
    rings = n // 2
    cross = np.bincount(ring, keep * (fa * np.conj(fb)).real)[:rings]
    pa = np.bincount(ring, keep * np.abs(fa) ** 2)[:rings]
    pb = np.bincount(ring, keep * np.abs(fb) ** 2)[:rings]
    return np.arange(rings) / n, cross / np.sqrt(pa * pb + 1e-30), np.bincount(ring, keep)[:rings]


def half_bit(count: Array) -> Array:
    """The half-bit threshold for rings of `count` pixels."""
    root = np.sqrt(np.maximum(count, 1))
    return (0.2071 + 1.9102 / root) / (1.2071 + 0.9102 / root)


def first_below(frc: Array, threshold: Array | float) -> int | None:
    """The first ring whose FRC, averaged over seven rings, falls below the threshold."""
    smooth = np.convolve(frc, np.ones(SMOOTH_RINGS) / SMOOTH_RINGS, mode="same")
    below = np.nonzero(smooth[FIRST_RINGS:] < np.broadcast_to(threshold, frc.shape)[FIRST_RINGS:])[
        0
    ]
    return int(below[0]) + FIRST_RINGS if below.size else None


def near_vectors(n: int, vectors: Array, radius_px: float) -> Array:
    """Fourier pixels (n x n, zero at the centre) within `radius_px` of any of `vectors`, which
    are (y, x) in cycles per px."""
    mask = np.zeros((n, n), bool)
    r = int(np.ceil(radius_px)) + 1
    for gy, gx in vectors:
        y, x = gy * n + n // 2, gx * n + n // 2
        y0, x0 = max(round(y) - r, 0), max(round(x) - r, 0)
        y1, x1 = min(round(y) + r + 1, n), min(round(x) + r + 1, n)
        if y0 < y1 and x0 < x1:
            yy, xx = np.ogrid[y0:y1, x0:x1]
            mask[y0:y1, x0:x1] |= np.hypot(yy - y, xx - x) <= radius_px
    return mask


def frc_pair(
    a: Array,
    b: Array,
    dx_a: float,
    fraction: float = 0.6,
    guess: tuple[float, float] | None = None,
    radius_px: float = 0.0,
    band_px: tuple[float, float] = (12.0, 48.0),
    raster: Array | None = None,
) -> dict[str, Any]:
    """Register `b` on `a` and correlate them ring by ring.

    `fraction` is the side of the central square kept, over the smaller side: keep the scanned
    area, not the padding. `raster`, the scan's harmonics as (y, x) in cycles per px, leaves those
    out of the rings: two scans on one raster share its print.
    """
    side = int(fraction * min(a.shape + b.shape)) // 2 * 2
    if side < 32:
        raise ValueError(f"only {side} px would be kept; 32 are the least")
    a, b = detrend(centre_crop(a, side)), detrend(centre_crop(b, side))
    dy, dx = register(a, b, guess, radius_px, band_px)
    margin = int(np.ceil(max(abs(dy), abs(dx)))) + 2
    n = side - 2 * margin
    if n < 32:
        raise ValueError(f"shifted by ({dy:.1f}, {dx:.1f}) px the two overlap by {max(n, 0)} px")
    inner = slice(margin, side - margin)
    exclude = None if raster is None else near_vectors(n, raster, 3.0)
    k, frc, count = ring_correlation(
        a[inner, inner], fourier_shift(b, dy, dx)[inner, inner], exclude
    )
    k = k / dx_a
    d = np.divide(1.0, k, out=np.full_like(k, np.inf), where=k > 0)
    bands = []
    for hi, lo in itertools.pairwise(BAND_EDGES_A):
        sel = (d <= hi) & (d > lo) & (count > 0)
        sel[0] = False
        if sel.any():
            bands.append(
                {
                    "d_max_a": None if np.isinf(hi) else hi,
                    "d_min_a": lo,
                    "frc": float(frc[sel].mean()),
                }
            )

    def resolution(threshold: Array | float) -> float | None:
        q = first_below(frc, threshold)
        return None if q is None else float(d[q])

    return {
        "shift_px": [dy, dx],
        "kept_px": n,
        "kept_a": n * dx_a,
        "raster_masked": raster is not None,
        "bands": bands,
        "below_one_seventh_a": resolution(1 / 7),
        "below_half_bit_a": resolution(half_bit(count)),
        "k_per_a": k.tolist(),
        "frc": frc.tolist(),
    }
