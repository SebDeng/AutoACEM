"""The scan's real steps, from its dark-field image registered to a STEM frame of the same place.

The frame is the ruler: its field of view must be right (``lattice`` checks it). The scan position
(slow i, fast j) lies in the frame at ``R(phi) F [sx (j - c) + tan(shear) v, v = sy (i - c)] + t``,
with F a mirror or not. A coarse search over the turn, the mirror and one scale puts the brightest
feature of one picture on the other's; a simplex then fits both steps, the turn, the shear and the
shift to the correlation of the two pictures. It uses no defocus, no angle per pixel and no lattice.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .errors import NoAnswer
from .numeric import bilinear, blur, simplex


@dataclass(frozen=True)
class Ruler:
    """The scan against the frame, x right and y down in the frame."""

    step_fast_nm: float
    step_slow_nm: float
    #: The fast step's direction in the frame, before the mirror. It is not the detector's.
    turn_deg: float
    shear_deg: float
    mirrored: bool
    shift_nm: tuple[float, float]
    #: The correlation of the two pictures, and what the nominal step reaches at best.
    correlation: float
    correlation_at_nominal: float

    @property
    def ratio(self) -> float:
        """The slow step over the fast one."""
        return self.step_slow_nm / self.step_fast_nm


def _root(image: np.ndarray) -> np.ndarray:
    return np.sqrt(np.clip(image - np.percentile(image, 1), 0, None))


def _places(shape: tuple[int, int], p: np.ndarray, mirrored: bool) -> tuple[np.ndarray, np.ndarray]:
    """Where the scan's positions lie in the frame, (x, y) nm from its centre."""
    fast, slow, turn, shear, tx, ty = p
    i, j = np.indices(shape, dtype=float)
    v = slow * (i - (shape[0] - 1) / 2)
    u = fast * (j - (shape[1] - 1) / 2) + np.tan(shear) * v
    u = -u if mirrored else u
    return np.cos(turn) * u - np.sin(turn) * v + tx, np.sin(turn) * u + np.cos(turn) * v + ty


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Of the part of ``b`` that lies inside the frame; -1 when that is under 60 %."""
    ok = np.isfinite(b)
    if ok.sum() < 0.6 * b.size:
        return -1.0
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    norm = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / norm) if norm > 0 else -1.0


def _brightest(image: np.ndarray) -> np.ndarray:
    """(y, x) of the part above half the smoothed maximum, pixels from the picture's centre."""
    s = blur(image - np.median(image), 1.0)
    weight = np.where(s > 0.5 * s.max(), s, 0.0)
    if not weight.sum() > 0:
        raise NoAnswer("one of the two pictures is flat")
    at = [(grid * weight).sum() / weight.sum() for grid in np.indices(image.shape, dtype=float)]
    return np.array(at) - (np.array(image.shape) - 1) / 2


def register(
    dark: np.ndarray, frame: np.ndarray, *, field_nm: float, nominal_step_nm: float
) -> Ruler:
    """Fit the scan's steps. ``dark`` is the scan's dark-field image, (slow, fast)."""
    if frame.shape[0] != frame.shape[1]:
        raise ValueError(f"the frame must be square, it is {frame.shape}")
    px = field_nm / frame.shape[0]
    moving = _root(dark)
    fixed = blur(_root(frame), max(0.5, 0.4 * nominal_step_nm / px))  # the scan's own sampling
    middle = (frame.shape[0] - 1) / 2

    def score(p: np.ndarray, mirrored: bool) -> float:
        x, y = _places(dark.shape, p, mirrored)
        return _correlation(moving, bilinear(fixed, y / px + middle, x / px + middle))

    ci, cj = _brightest(dark)
    hy, hx = _brightest(fixed) * px
    best, start, mirror = -1.0, None, False
    for mirrored in (False, True):
        for scale in np.arange(0.6, 1.31, 0.05):
            step = scale * nominal_step_nm
            u, v = (-1 if mirrored else 1) * step * cj, step * ci
            for turn in np.radians(np.arange(0, 360, 4.0)):
                p = np.array([step, step, turn, 0.0, hx - np.cos(turn) * u + np.sin(turn) * v,
                              hy - np.sin(turn) * u - np.cos(turn) * v])
                c = score(p, mirrored)
                if c > best:
                    best, start, mirror = c, p, mirrored
    if start is None:
        raise NoAnswer("the scan does not fit in the frame at any angle")
    spread = np.array([0.03 * nominal_step_nm, 0.03 * nominal_step_nm, 0.03, 0.02, 0.4, 0.4])
    spread[4:] = np.minimum(spread[4:], 2 * nominal_step_nm)
    p = start
    for _ in range(2):  # a second start from the answer: one simplex can stall
        p, cost = simplex(lambda q: -score(q, mirror), p, spread)
    fixed_step = np.array([nominal_step_nm, nominal_step_nm])
    _, held = simplex(lambda q: -score(np.r_[fixed_step, q], mirror), p[2:], spread[2:])
    return Ruler(float(p[0]), float(p[1]), float(np.degrees(p[2]) % 360), float(np.degrees(p[3])),
                 mirror, (float(p[4]), float(p[5])), -cost, -held)
