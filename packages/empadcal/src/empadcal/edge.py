"""A circle through the bright-field disc's edge: its radius, and whether something clips it.

Along each direction the edge is where the radial profile falls fastest. A least-squares circle goes
through the edge points, and the radius is then read again direction by direction. An aperture or a
detector edge that cuts the disc shows as a few directions that read short of the circle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Disc, find_disc
from .errors import NoAnswer
from .numeric import bilinear

SECTOR_DEG = 30


@dataclass(frozen=True)
class Edge:
    """The fitted disc. Directions run from +x toward +y, in degrees."""

    disc: Disc
    #: Scatter of the points the circle was fitted to.
    rms_px: float
    #: The median edge radius in each 30 deg sector, keyed by where the sector starts.
    radius_by_direction: dict[int, float]

    @property
    def shortest_px(self) -> float:
        """How far the shortest sector falls short of the circle."""
        return self.disc.radius - min(self.radius_by_direction.values())

    @property
    def clipped(self) -> bool:
        """A sector short of the circle by more than 1 px and 4 %."""
        return self.shortest_px > max(1.0, 0.04 * self.disc.radius)


def _edge_points(pattern: np.ndarray, y: float, x: float, reach: float) -> np.ndarray:
    """Rows (y, x, steepness), one for each 2 degrees."""
    r = np.arange(2, reach, 0.5)
    points = []
    for angle in np.linspace(0, 2 * np.pi, 180, endpoint=False):
        profile = bilinear(pattern, y + r * np.sin(angle), x + r * np.cos(angle))
        profile = profile[np.isfinite(profile)]
        if len(profile) < 12:
            continue
        slope = np.gradient(np.convolve(profile, np.ones(5) / 5, mode="same"))
        at = int(np.argmin(slope[3:-3])) + 3
        if slope[at] >= 0:
            continue
        points.append((y + r[at] * np.sin(angle), x + r[at] * np.cos(angle), -slope[at]))
    return np.array(points)


def fit_circle(y: np.ndarray, x: np.ndarray, weight: np.ndarray | float = 1.0) -> Disc:
    """The least-squares circle through points."""
    root = np.sqrt(weight) * np.ones_like(y)
    a = np.column_stack([2 * y, 2 * x, np.ones_like(y)]) * root[:, None]
    (cy, cx, rest), *_ = np.linalg.lstsq(a, (y**2 + x**2) * root, rcond=None)
    return Disc(float(cy), float(cx), float(np.sqrt(rest + cy**2 + cx**2)))


def fit_edge(pattern: np.ndarray, reach_px: float | None = None) -> Edge:
    """The disc's circle in a mean pattern or a camera frame.

    Edges are looked for out to ``reach_px`` from the centre, twice the rough radius by default.
    """
    disc = find_disc(pattern)
    reach = reach_px or 2 * disc.radius
    for _ in range(3):
        points = _edge_points(pattern, disc.y, disc.x, reach)
        if len(points) < 20:
            raise NoAnswer("the disc shows no edge on the detector")
        # The weakest edges are diffuse. A least-absolute fit then ignores a clipped minority, and
        # the circle goes through the points that lie near it.
        strong = points[points[:, 2] > np.percentile(points[:, 2], 20)]
        off = np.zeros(len(strong))
        for _ in range(30):
            disc = fit_circle(strong[:, 0], strong[:, 1], 1 / (np.abs(off) + 0.1))
            off = np.hypot(strong[:, 0] - disc.y, strong[:, 1] - disc.x) - disc.radius
        kept = strong[np.abs(off) < 4 * np.median(np.abs(off)) + 0.5]
        disc = fit_circle(kept[:, 0], kept[:, 1])
    off = np.hypot(kept[:, 0] - disc.y, kept[:, 1] - disc.x) - disc.radius
    # Every point counts here, the dropped ones too: a clipped part is what was dropped.
    dy, dx = points[:, 0] - disc.y, points[:, 1] - disc.x
    sector = np.floor(np.degrees(np.arctan2(dy, dx)) / SECTOR_DEG).astype(int) * SECTOR_DEG
    radius = np.hypot(dy, dx)
    by = {int(s): float(np.median(radius[sector == s])) for s in np.unique(sector)}
    return Edge(disc, float(off.std()), by)
