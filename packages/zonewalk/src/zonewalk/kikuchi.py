"""Reading a camera frame of the bright-field disc: where the bands' pole is, and whether it is here.

Near a zone, Kikuchi bands fan out from the pole. Off the zone the pole is their vanishing point, found
as the point the band gradients run across the rays of. Line fits of the bands picked one broad band
several times and missed. On the zone the bands form a star about the disc centre, the fan has no point
to aim at, and four-fold symmetry takes over. So a reading holds both, and neither is enough alone.

All pure: a frame in, numbers out. The numbers below are from about 200 SmartCam frames of a bent STO [001]
lamella (300 kV, 30 mrad, 140 mm); ``tests/test_zw_real_kikuchi.py`` pins them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .errors import NoPattern


@dataclass(frozen=True)
class Disc:
    """The bright-field disc, pixels of the frame."""

    x: int
    y: int
    r: int


@dataclass(frozen=True)
class Reading:
    """What one frame says. ``pole_px`` is from the disc centre, or ``None`` when no fan was found."""

    disc: Disc
    #: The share of the band gradient energy that runs across the rays from the pole: 1 for a perfect
    #: fan, 0.5 for no direction.
    fan: float
    fan_at_centre: float
    #: The bands' spread, relative to the disc's mean. The rim counts in it, so it is no test for bands.
    contrast: float
    #: The same with what is round about the disc removed: what is left is bands.
    bands: float
    pole_px: tuple[float, float] | None
    #: Correlation of the bands with themselves turned by 90 and by 180 degrees.
    s90: float
    s180: float

    def pole_mrad(self, mrad_per_px: float) -> tuple[float, float] | None:
        if self.pole_px is None:
            return None
        return (self.pole_px[0] * mrad_per_px, self.pole_px[1] * mrad_per_px)


def blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur through the FFT (so wrapping at the edges), no dependency beyond NumPy."""
    h, w = image.shape
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    gain = np.exp(-2.0 * (np.pi * sigma) ** 2 * (fx**2 + fy**2))
    return np.fft.ifft2(np.fft.fft2(image) * gain).real


def find_disc(panel: np.ndarray) -> Disc:
    """The disc: its centre and radius. A low threshold, since dark bands cross it.

    At half height the disc came out its bright part only, 12 px off centre and r 51 for 61. At 12 to 20 %
    of the height the centre is the same on every frame.
    """
    a = np.asarray(panel, dtype=float)
    if a.mean() < 8.0 and np.percentile(a, 99.5) < 60.0:
        raise NoPattern("the camera shows nothing: the beam blanked, or the camera not live")
    smooth = blur(a, 3.0)
    background = np.median(smooth)
    bright = smooth > background + 0.15 * (np.percentile(smooth, 99.5) - background)
    if bright.sum() < 50:
        raise NoPattern("no bright disc on the camera: the beam blanked, or off the specimen")
    ys, xs = np.nonzero(bright)
    x, y, r = round(float(xs.mean())), round(float(ys.mean())), int(np.sqrt(bright.sum() / np.pi))
    if not (r <= x < a.shape[1] - r and r <= y < a.shape[0] - r):
        raise NoPattern("the disc is at the frame's edge")
    return Disc(x, y, r)


def _band_image(panel: np.ndarray, disc: Disc, inner: float) -> tuple[np.ndarray, np.ndarray]:
    """The bands inside the disc, high-passed, relative to its mean; and the mask that keeps the rim out."""
    r = disc.r
    crop = np.asarray(panel[disc.y - r : disc.y + r + 1, disc.x - r : disc.x + r + 1], dtype=float)
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    mask = np.hypot(yy, xx) < inner * r
    return (blur(crop, 1.5) - blur(crop, 0.25 * r)) / crop[mask].mean(), mask


def _not_round(image: np.ndarray, mask: np.ndarray) -> float:
    """The spread inside ``mask`` once what depends only on the radius is removed."""
    r = (image.shape[0] - 1) // 2
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    bins = np.round(np.hypot(yy, xx)).astype(int)[mask]
    values = image[mask]
    counts = np.bincount(bins)
    round_part = np.bincount(bins, weights=values) / np.maximum(counts, 1)
    return float((values - round_part[bins]).std())


def _correlation(u: np.ndarray, v: np.ndarray) -> float:
    u, v = u - u.mean(), v - v.mean()
    return float((u * v).sum() / max(math.sqrt(float((u * u).sum() * (v * v).sum())), 1e-12))


def read_frame(panel: np.ndarray, *, fan_min: float = 0.7) -> Reading:
    """Read one frame. A pole is reported only when its fan reaches ``fan_min``.

    The search goes out to 3 disc radii, so a pole outside the disc is found too, but only its direction
    is sharp while it is far off: the score is a ridge along the ray.
    """
    disc = find_disc(panel)
    hp, mask = _band_image(panel, disc, 0.85)
    gy, gx = np.gradient(hp)
    jxx, jyy, jxy = (blur(q, 1.0)[mask] for q in (gx * gx, gy * gy, gx * gy))
    yy, xx = np.mgrid[-disc.r : disc.r + 1, -disc.r : disc.r + 1]
    xs, ys = xx[mask].astype(float), yy[mask].astype(float)
    total = float((jxx + jyy).sum())

    def fan_row(px: np.ndarray, py: float) -> np.ndarray:
        dx, dy = xs[None, :] - px[:, None], ys[None, :] - py
        across = dy * dy * jxx + dx * dx * jyy - 2.0 * dx * dy * jxy
        return (across / (dx * dx + dy * dy + 1e-9)).sum(axis=1) / total

    best, bx, by = -1.0, 0.0, 0.0
    for step, half in ((6.0, 3.0 * disc.r), (2.0, 12.0), (0.5, 3.0)):
        x0, y0 = bx, by
        offsets = np.arange(-half, half + 1e-9, step)
        for oy in offsets:
            scores = fan_row(x0 + offsets, y0 + oy)
            k = int(np.argmax(scores))
            if scores[k] > best:
                best, bx, by = float(scores[k]), float(x0 + offsets[k]), float(y0 + oy)

    u = hp[mask]

    def turned(k: int) -> float:
        return _correlation(u, np.rot90(hp, k)[mask])

    return Reading(
        disc=disc,
        fan=best,
        fan_at_centre=float(fan_row(np.zeros(1), 0.0)[0]),
        contrast=float(u.std()),
        bands=_not_round(hp, mask),
        pole_px=(bx, by) if best >= fan_min else None,
        s90=0.5 * (turned(1) + turned(3)),
        s180=turned(2),
    )


__all__ = ["Disc", "Reading", "blur", "find_disc", "read_frame"]
