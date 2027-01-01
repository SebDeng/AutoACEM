"""One frame of one crystal: the direct beam, the spots, the net and the mistilt."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .errors import NoReading
from .filters import destripe
from .net import LaueCircle, Net, fit_net, laue_circle, net_intensities
from .spots import Point, find_direct_beam, find_spots


@dataclass(frozen=True)
class Pattern:
    centre: Point
    spots: np.ndarray  # rows (row, column, height, sum, signal to noise)
    net: Net
    laue: LaueCircle | None  # None: too few net points to look for one


def read_pattern(image: np.ndarray, *, threshold: float = 5.0, r_min_px: float = 6.0,
                 stripes: bool = False) -> Pattern:
    """The whole chain on one frame, in pixels. `stripes` takes column and row noise off first."""
    a = np.asarray(image, dtype=float)
    centre = find_direct_beam(a)
    if stripes:
        a = destripe(a, centre)
    spots = find_spots(a, centre, threshold=threshold, r_min_px=r_min_px)
    g = spots[:, :2] - np.array(centre)
    net = fit_net(g, spots[:, 3])
    shortest = net.lengths_px[0]
    reach = 1.1 * float(np.percentile(np.hypot(*g.T), 95))
    points, counts = net_intensities(a, centre, net.basis, 1.5 * shortest, reach)
    try:
        laue = laue_circle(points, counts, band_px=max(0.5 * shortest, 4.0),
                           extent_px=max(3 * reach, 300.0), step_px=max(0.5 * shortest, 4.0))
    except NoReading:
        laue = None
    return Pattern(centre, spots, net, laue)


def wavelength_a(kv: float) -> float:
    """The electron wavelength (A) at this voltage, relativistic."""
    volts = kv * 1e3
    return 12.2643 / math.sqrt(volts * (1 + 0.978476e-6 * volts))
