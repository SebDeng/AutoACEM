"""The direct beam's shape: the diffraction focus and stigmator read from a focused 000."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from .errors import NoReading
from .filters import gaussian
from .spots import Point


@dataclass(frozen=True)
class BeamShape:
    centre: Point
    major_px: float     # rms widths along and across the long axis
    minor_px: float
    ellipticity: float  # 1 - minor/major
    axis_deg: float     # the long axis, -90 to 90 deg, from the columns' direction to the rows'
    peak: float
    near_peak_px: int   # pixels within 2 % of the peak: many of them means the camera clipped

    @property
    def clipped(self) -> bool:
        """More flat top than a Gaussian of this size has."""
        gaussian_top = 2 * math.pi * self.major_px * self.minor_px * 0.02
        return self.near_peak_px > max(4.0, 5 * gaussian_top)


def beam_shape(image: np.ndarray, half_window: int = 80, floor: float = 0.05) -> BeamShape:
    """Second moments of the 000 over the pixels above `floor` of its peak."""
    a = np.asarray(image, dtype=float)
    a = a - np.median(a)
    r, c = (int(x) for x in np.unravel_index(int(np.argmax(gaussian(a, 1.0))), a.shape))
    top, left = max(r - half_window, 0), max(c - half_window, 0)
    w = a[top:r + half_window + 1, left:c + half_window + 1]
    peak = float(w.max())
    if peak <= 0:
        raise NoReading("no direct beam in this frame")
    near = int((w >= 0.98 * peak).sum())
    w = np.where(w >= floor * peak, w, 0.0)
    rows, cols = np.indices(w.shape)
    total = w.sum()
    row, col = float((w * rows).sum() / total), float((w * cols).sum() / total)
    dr, dc = rows - row, cols - col
    cross = (w * dr * dc).sum()
    moments = np.array([[(w * dc * dc).sum(), cross], [cross, (w * dr * dr).sum()]]) / total
    values, vectors = np.linalg.eigh(moments)
    minor, major = (math.sqrt(max(float(v), 0.0)) for v in values)
    if major == 0:
        raise NoReading("the brightest thing in this frame is one pixel: no direct beam")
    axis = math.degrees(math.atan2(vectors[1, 1], vectors[0, 1]))
    return BeamShape((top + row, left + col), major, minor, 1 - minor / major,
                     (axis + 90) % 180 - 90, peak, near)


def stigmator_zero(points: list[tuple[float, float, float]]) -> float:
    """Where one stigmator component makes the 000 round.

    `points` are (stigmator value, ellipticity, axis in deg) of frames taken at one line focus. The
    long axis turns by 90 deg where the astigmatism along this component crosses zero: the
    ellipticity gets a sign by the side its axis is on, and the crossing is interpolated.
    """
    ordered = sorted(points)
    if len(ordered) < 2:
        raise NoReading("two or more stigmator values are needed")
    first = ordered[0][2]
    signed = [(v, e if abs((axis - first + 90) % 180 - 90) <= 45 else -e)
              for v, e, axis in ordered]
    for (v1, e1), (v2, e2) in itertools.pairwise(signed):
        if e1 == 0:
            return v1
        if e1 * e2 <= 0:
            return v1 + (v2 - v1) * e1 / (e1 - e2)
    raise NoReading("the long axis never turns: extend the scan")
