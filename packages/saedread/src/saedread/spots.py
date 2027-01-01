"""The direct beam and the spots of one frame."""

from __future__ import annotations

import math

import numpy as np

from .errors import NoReading
from .filters import box_max, box_median, gaussian, robust_sigma

Point = tuple[float, float]


def find_direct_beam(image: np.ndarray, blur_px: float = 2.0, window: int = 7) -> Point:
    """The 000 (row, column): the brightest point of the blurred frame, refined by a centroid."""
    a = np.asarray(image, dtype=float)
    r, c = np.unravel_index(int(np.argmax(gaussian(a, blur_px))), a.shape)
    return _centroid(a - np.median(a), int(r), int(c), window)


def _centroid(a: np.ndarray, r: int, c: int, half: int) -> Point:
    top, left = max(r - half, 0), max(c - half, 0)
    w = np.clip(a[top:r + half + 1, left:c + half + 1], 0, None)
    total = float(w.sum())
    if total <= 0:
        raise NoReading("nothing above the background where the spot should be")
    rows, cols = np.indices(w.shape)
    return top + float((rows * w).sum()) / total, left + float((cols * w).sum()) / total


def find_spots(image: np.ndarray, centre: Point, *, threshold: float = 5.0, sigma_px: float = 1.5,
               r_min_px: float = 6.0, background_px: int = 15, most: int = 400) -> np.ndarray:
    """Spots as rows (row, column, height, sum, signal to noise), the highest first.

    A blur of the spot's own width, less the local median; local maxima above `threshold` robust
    sigmas of the whole frame, outside `r_min_px` of the direct beam.
    """
    a = np.asarray(image, dtype=float)
    smooth = gaussian(a, sigma_px)
    background = box_median(smooth, background_px)
    signal = smooth - background
    noise = robust_sigma(signal) + 1e-9
    peak = (signal == box_max(signal, max(3, 2 * int(sigma_px) + 1))) & (signal > threshold * noise)
    half = math.ceil(2 * sigma_px)
    above = a - background
    rows = []
    for r, c in zip(*np.nonzero(peak), strict=True):
        if math.hypot(r - centre[0], c - centre[1]) < r_min_px:
            continue
        box = above[max(r - half, 0):r + half + 1, max(c - half, 0):c + half + 1]
        total = float(np.clip(box, 0, None).sum())
        if total > 0:
            rows.append((*_centroid(above, int(r), int(c), half), signal[r, c], total,
                         signal[r, c] / noise))
    rows.sort(key=lambda s: -s[2])
    return np.array(rows[:most], dtype=float).reshape(-1, 5)
