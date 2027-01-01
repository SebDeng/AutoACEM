"""The scan's geometry and the defocus, read from the Ronchigrams in seconds, before any fit.

Every frame of a defocused scan is a Ronchigram: a shadow image of the specimen. One scan step
``dp`` moves the shadow by ``u`` on the detector with ``C10 u = dp`` near the axis. The mean
cross-power of a central patch over all neighbouring frames gives ``u`` for the fast and the slow
step, and from them the scan's rotation against the detector, its handedness and |C10|.

The sign of C10 is not read here: ``u`` turns by 180 deg with it, as it does with a 180 deg scan
rotation. The fit has the same ambiguity, so the rotation must come from a set of known defocus.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .data import find_disc, mean_pattern

#: The patch shift per scan step the fit was tested with, in detector pixels.
WORKABLE_PX = (1.5, 9.0)


@dataclass(frozen=True)
class Geometry:
    """What the two patch shifts say. ``fast_px`` and ``slow_px`` are (x, y), detector pixels."""

    fast_px: tuple[float, float]
    slow_px: tuple[float, float]
    rotation_deg: float
    flipped: bool
    #: The slow step over the fast one, if C12 were zero (a real C12 changes it: see TOOL-CARD).
    slow_over_fast: float
    defocus_m: float

    @property
    def shift_px(self) -> float:
        return math.hypot(*self.fast_px)

    @property
    def workable(self) -> bool:
        return WORKABLE_PX[0] <= self.shift_px <= WORKABLE_PX[1]


def peak_offset(c: np.ndarray, i: int, j: int) -> tuple[float, float]:
    """The sub-pixel offset (row, column) of a maximum at (i, j), by a parabola along each axis."""

    def vertex(a: float, b: float, d: float) -> float:
        curvature = a - 2 * b + d
        return 0.0 if curvature >= 0 else float(np.clip(0.5 * (a - d) / curvature, -0.5, 0.5))

    return vertex(c[i - 1, j], c[i, j], c[i + 1, j]), vertex(c[i, j - 1], c[i, j], c[i, j + 1])


def read_geometry(
    data: np.ndarray, *, step_m: float, rad_per_px: float, patch_px: int = 24
) -> Geometry:
    """The scan geometry of ``data`` (slow, fast, rows, columns) from its central patch."""
    disc = find_disc(mean_pattern(data))
    half = patch_px // 2
    cy, cx = round(disc.y), round(disc.x)
    patch = np.asarray(data[:, :, cy - half : cy + half, cx - half : cx + half], dtype=float)
    patch = patch / patch.mean((2, 3), keepdims=True) - 1.0
    # What does not move with the probe (the detector's own pattern) would correlate at zero.
    patch -= patch.mean((0, 1), keepdims=True)
    window = np.outer(np.hanning(2 * half), np.hanning(2 * half))
    f = np.fft.fft2(patch * window)

    def shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        c = np.fft.fftshift(np.fft.ifft2((b * np.conj(a)).sum((0, 1))).real)
        i, j = np.unravel_index(int(np.argmax(c[1:-1, 1:-1])), (2 * half - 2, 2 * half - 2))
        di, dj = peak_offset(c, i + 1, j + 1)
        return float(j + 1 + dj - half), float(i + 1 + di - half)

    fast, slow = shift(f[:, :-1], f[:, 1:]), shift(f[:-1], f[1:])
    uf, us = math.hypot(*fast), math.hypot(*slow)
    cross = fast[0] * slow[1] - fast[1] * slow[0]
    return Geometry(
        fast_px=fast,
        slow_px=slow,
        rotation_deg=math.degrees(math.atan2(fast[1], fast[0])),
        flipped=bool(cross > 0),
        slow_over_fast=us / uf if uf else math.nan,
        defocus_m=step_m / (uf * rad_per_px) if uf else math.inf,
    )
