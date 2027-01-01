"""One tilt's pictures made ready: the background off, centred, two channels joined into one.

Each tilt brings a `shape` picture (a dark field: what it holds grows with the projected mass) and,
if there is one, a `detail` picture (a ptychographic phase: it holds the lattice, but its slow part
is not to be trusted when the scan window is hardly larger than the particle).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .arrays import affine, components, filled, grown, shifted, smooth
from .errors import NoResult

Channel = Literal["hybrid", "shape", "detail"]


@dataclass(frozen=True)
class Tilt:
    """One tilt, centred on the shape picture's centre of mass in an n x n frame."""

    shape: np.ndarray  # the shape picture, its background off
    slow: np.ndarray  # the slow part of that
    fast: np.ndarray | None  # the detail picture without its slow part
    mass: float  # the sum of `shape` over the particle
    centre_px: tuple[float, float]
    radius_px: float  # of the disc of the mask's area
    contrast: float  # peak over background
    background: str  # "plane", or "level" where the particle leaves too little background
    slope: float  # detail per unit of shape, from the slow parts
    corr: float  # how well the two slow parts agree
    touches_edge: bool


def particle_mask(shape: np.ndarray, pixel_a: float) -> tuple[np.ndarray, float, float]:
    """(the particle, the background's level, the peak's) from a shape picture.

    The particle is the piece that holds the maximum, above 0.3 of the way from the background (the
    5th percentile) to the peak (the 99.5th) after a 3 A blur, its holes closed.
    """
    s = smooth(shape, 3.0 / pixel_a)
    lo, hi = float(np.percentile(s, 5)), float(np.percentile(s, 99.5))
    lab = components(s > lo + 0.3 * (hi - lo))
    at = lab.flat[int(np.argmax(s))]
    return (filled(lab == at) if at else np.zeros(s.shape, bool)), lo, hi


def prepare(
    shape: np.ndarray, detail: np.ndarray | None, pixel_a: float, n: int, blur_a: float = 8.0
) -> Tilt:
    """One tilt ready for the reconstruction. `blur_a` is the sigma that splits slow from fast."""
    mask, lo, hi = particle_mask(shape, pixel_a)
    if mask.sum() < 30 or hi < 2.0 * max(lo, 1e-9):
        raise NoResult(f"no particle in the shape picture (peak / background {hi / max(lo, 1e-9):.1f})")

    def px(a: float, least: int) -> int:
        return max(least, round(a / pixel_a))

    yy, xx = np.indices(shape.shape)
    far = ~grown(mask, px(4.0, 2))
    if far.mean() > 0.04:
        basis = np.stack([np.ones(far.sum()), xx[far], yy[far]], 1)
        co = np.linalg.lstsq(basis, shape[far], rcond=None)[0]
        m, background = shape - (co[0] + co[1] * xx + co[2] * yy), "plane"
    else:
        m, background = shape - lo, "level"
    soft = smooth(grown(mask, px(3.0, 1)), 2.0 / pixel_a)
    w = np.clip(m, 0, None) * soft
    mass = float(w.sum())
    cy, cx = float((w * yy).sum() / mass), float((w * xx).sum() / mass)

    def placed(im: np.ndarray) -> np.ndarray:
        big = np.zeros((n, n))
        big[: im.shape[0], : im.shape[1]] = im[:n, :n]
        return shifted(big, ((n - 1) / 2 - cy, (n - 1) / 2 - cx))

    slow = smooth(m, blur_a / pixel_a)
    fast, slope, corr = None, float("nan"), float("nan")
    if detail is not None:
        slow_detail = smooth(detail, blur_a / pixel_a)
        seen = (soft > 0.5) | far
        corr = float(np.corrcoef(slow_detail[seen], slow[seen])[0, 1])
        slope = float(np.polyfit(slow.ravel(), slow_detail.ravel(), 1)[0])
        fast = placed((detail - slow_detail) * soft)
    edge = mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
    return Tilt(
        shape=placed(m * soft), slow=placed(slow * soft), fast=fast, mass=mass, centre_px=(cy, cx),
        radius_px=float(np.sqrt(mask.sum() / np.pi)), contrast=hi / max(lo, 1e-9),
        background=background, slope=slope, corr=corr, touches_edge=bool(edge),
    )


def joined(
    tilts: Sequence[Tilt], channel: Channel, *, mass_norm: bool = True, scale: float | None = None
) -> tuple[np.ndarray, float]:
    """(the pictures to reconstruct from, detail units per shape unit).

    `hybrid` is the shape picture's slow part plus the detail picture's fast part. `scale` brings the
    shape into the detail's units; left out, it is the median of the tilts whose slow parts agree.
    """
    mass = np.array([t.mass for t in tilts])
    gain = np.median(mass) / mass if mass_norm else np.ones(len(mass))
    if channel != "shape" and any(t.fast is None for t in tilts):
        raise NoResult(f"channel {channel!r} needs a detail picture for every tilt")
    if channel == "shape":
        return np.stack([g * t.shape for t, g in zip(tilts, gain, strict=True)]), 1.0
    if channel == "detail":
        return np.stack([t.fast for t in tilts]), 1.0
    if scale is None:
        good = [t.slope / g for t, g in zip(tilts, gain, strict=True) if t.corr > 0.5 and t.slope > 0]
        if len(good) < max(2, len(tilts) // 3):
            raise NoResult(
                f"the slow parts of shape and detail agree in only {len(good)} of {len(tilts)} tilts:"
                " no scale between them; give one, or use the shape channel"
            )
        scale = float(np.median(good))
    return np.stack([scale * g * t.slow + t.fast for t, g in zip(tilts, gain, strict=True)]), scale


def onto_positions(
    scan: np.ndarray, positions_px: np.ndarray, shape: tuple[int, int]
) -> tuple[np.ndarray, float]:
    """A picture with one value per scan position, drawn in the frame of a reconstructed object.

    `positions_px` holds the object pixel (row, column) of every scan position in the scan's raster
    order. Returns the picture and the rms in px of the affine fit it was drawn with.
    """
    i, j = (v.ravel() for v in np.indices(scan.shape))
    basis = np.stack([np.ones(scan.size), i, j], 1)
    co = np.linalg.lstsq(basis, positions_px, rcond=None)[0]
    rms = float(np.sqrt(((basis @ co - positions_px) ** 2).sum(axis=1).mean()))
    back = np.linalg.inv(co[1:].T)
    return affine(np.asarray(scan, float), back, -back @ co[0], shape), rms
