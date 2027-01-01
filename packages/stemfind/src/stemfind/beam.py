"""The edge of a TEM beam on a camera frame: whether it shows, where it is, how big, how sharp.

A beam spread far past the field hides where it is and whether it is parallel. With its round edge
in the frame both can be read: outside the beam the camera reads next to nothing, and even thick
specimen inside reads well above a tenth of the lit level, so the beam is what lies above a tenth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .image import Circle, NotFound, filled, fit_circle, gaussian, regions, rim

BAND_PX = 60  # the profile runs this far to each side of the edge


@dataclass(frozen=True)
class Beam:
    circle: Circle | None  # where the cut is crossed; None: the beam fills the frame
    lit: float  # the share of the frame inside the beam
    lit_counts: float  # the level the cut is a share of
    radius_px: float | None  # where the edge is half way down; None when the profile shows no edge
    width_px: float | None  # from 90 to 10 % of its height

    @property
    def round_edge(self) -> bool:
        """Whether what was fitted is a circle: its points lie within 2 % of the radius."""
        return self.circle is not None and self.circle.rms_px < max(2.0, 0.02 * self.circle.r)


def find_beam(a: np.ndarray, *, cut: float = 0.1, blur_px: float = 4.0) -> Beam:
    """The beam's disc and edge. `cut` is the share of the lit level that counts as inside."""
    a = np.asarray(a, float)
    s = gaussian(a, blur_px)
    p90, top = np.percentile(s, [90, 99.9])
    lit_counts = float(max(p90, 0.5 * top))  # the second when the beam is a small part of the frame
    inside = s > cut * lit_counts
    lit = float(inside.mean())
    if lit > 0.995:
        return Beam(None, lit, lit_counts, None, None)
    parts = regions(inside, 100)
    if not parts:
        raise NotFound("nothing in the frame is lit")
    disc = filled(max(parts, key=np.count_nonzero))
    x, y = rim(disc)
    if len(x) < 30:
        return Beam(None, lit, lit_counts, None, None)
    c = fit_circle(x, y, a.shape)
    return Beam(c, lit, lit_counts, *_fall(a, c))


def _fall(a: np.ndarray, c: Circle) -> tuple[float, float] | tuple[None, None]:
    """(half-way radius, 90 to 10 % width) from the radial profile of the part that shows."""
    h, w = a.shape
    yy, xx = np.ogrid[:h, :w]
    dx, dy = xx - c.x, yy - c.y
    r = np.hypot(dx, dy)
    # only directions in which the edge is in the frame, or the corners weigh on one side of it
    ex, ey = (c.r * q / np.maximum(r, 1e-9) for q in (dx, dy))
    shown = (abs(c.x + ex - (w - 1) / 2) < (w - 1) / 2 - 5) & \
            (abs(c.y + ey - (h - 1) / 2) < (h - 1) / 2 - 5)
    band = shown & (np.abs(r - c.r) < BAND_PX + 0.5)
    step = np.rint(r[band] - c.r).astype(int) + BAND_PX
    order = np.argsort(step)
    parts = np.split(a[band][order], np.cumsum(np.bincount(step, minlength=2 * BAND_PX + 1))[:-1])
    p = np.array([np.median(q) if len(q) > 5 else np.nan for q in parts])
    if np.isfinite(p).sum() <= 100:
        return None, None
    high, low = np.nanmedian(p[:20]), np.nanmedian(p[-20:])
    if not high > low:
        return None, None
    f = (p - low) / (high - low)
    i90, i50, i10 = (_first_below(f, level) for level in (0.9, 0.5, 0.1))
    if not i90 <= i50 <= i10:  # also when one is not there
        return None, None
    return c.r - BAND_PX + i50, i10 - i90


def _first_below(f: np.ndarray, level: float) -> float:
    below = np.nonzero(f < level)[0]
    if not len(below):
        return math.nan
    i = int(below[0])
    if i == 0 or not math.isfinite(f[i - 1]):
        return float(i)
    return i - 1 + float((f[i - 1] - level) / (f[i - 1] - f[i]))
