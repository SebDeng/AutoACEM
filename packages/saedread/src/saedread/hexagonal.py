"""A hexagonal layer's pattern: the {100} and {110} rings, their spots and the grain's turn."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .errors import NoReading
from .filters import gaussian, radii, robust_sigma
from .spots import Point

ROOT3 = math.sqrt(3)


@dataclass(frozen=True)
class RingSpot:
    angle_deg: float  # from the columns' direction to the rows', 0 to 360
    counts: float


@dataclass(frozen=True)
class Ring:
    radius_px: float
    spots: tuple[RingSpot, ...]
    on_frame: float  # the share of the ring the frame holds

    @property
    def counts(self) -> float:
        return sum(s.counts for s in self.spots)

    @property
    def six_fold(self) -> tuple[float, float]:
        """How well the spots keep 60 deg apart (1: exactly), and the set's angle, 0 to 60 deg."""
        if not self.spots:
            return 0.0, 0.0
        sixth = np.mean(np.exp(6j * np.radians([s.angle_deg for s in self.spots])))
        return float(abs(sixth)), float(np.degrees(np.angle(sixth)) / 6 % 60)


@dataclass(frozen=True)
class Hexagonal:
    centre: Point
    r100_measured: bool  # False: no ring stood out and the guess was kept
    halo: float          # mean counts between the 000 and {100}: an amorphous layer, or residue
    r100: Ring
    r110: Ring

    @property
    def one_grain(self) -> bool:
        """Four or more spots a ring, each ring one six-fold set, and the two 30 deg apart."""
        (s1, a1), (s2, a2) = self.r100.six_fold, self.r110.six_fold
        apart = abs((a2 - a1) % 60 - 30)
        return min(len(self.r100.spots), len(self.r110.spots)) >= 4 and min(s1, s2) > 0.9 \
            and apart < 4


def core_centre(a: np.ndarray) -> Point:
    """The 000 as the centroid of everything over half the blurred maximum: fit for a clipped one."""
    smooth = gaussian(a, 2.0)
    rows, cols = np.nonzero(smooth > 0.5 * smooth.max())
    return float(rows.mean()), float(cols.mean())


def _blobs(mask: np.ndarray) -> list[np.ndarray]:
    """The connected groups of a mask's pixels (8 neighbours), each as n x 2 (row, column)."""
    left = {(int(r), int(c)) for r, c in zip(*np.nonzero(mask), strict=True)}
    out = []
    while left:
        todo, blob = [left.pop()], []
        while todo:
            r, c = todo.pop()
            blob.append((r, c))
            for p in ((r + i, c + j) for i in (-1, 0, 1) for j in (-1, 0, 1)):
                if p in left:
                    left.remove(p)
                    todo.append(p)
        out.append(np.array(blob))
    return out


def read_ring(a: np.ndarray, centre: Point, radius: float, *, half_px: float = 7.0,
              least_counts: float = 20.0) -> Ring:
    """The spots on one ring, above the median of each 1 px circle.

    The median takes a halo, or a smooth ring of fine grains, away with the background: what is
    left is what single grains put there.
    """
    r = radii(a.shape, centre)
    band = np.abs(r - radius) <= half_px
    circle = np.rint(r).astype(int)
    over = np.zeros_like(a)
    for k in range(int(radius - half_px), int(radius + half_px) + 2):
        on = band & (circle == k)
        if on.sum() > 20:
            over[on] = a[on] - np.median(a[on])
    if not band.any():
        raise NoReading(f"no part of the ring at {radius:.0f} px is on the frame")
    noise = robust_sigma(over[band]) + 1.0
    hot = band & (over > 5 * noise) & (over > least_counts)
    spots = []
    for blob in _blobs(gaussian(hot, 1.5) > 0.24):
        if len(blob) < 6:
            continue
        row, col = blob.mean(axis=0) - centre
        counts = float(np.clip(over[blob[:, 0], blob[:, 1]], 0, None).sum())
        spots.append(RingSpot(math.degrees(math.atan2(row, col)) % 360, counts))
    return Ring(radius, tuple(sorted(spots, key=lambda s: s.angle_deg)),
                min(1.0, float(band.sum()) / (4 * math.pi * radius * half_px)))


def find_r100(a: np.ndarray, centre: Point, guess: float) -> float | None:
    """The {100} radius within 20 % of `guess`: where its spots and those at sqrt(3) times it are
    strongest together. None when no ring stands out."""
    circle = np.rint(radii(a.shape, centre)).astype(int)
    smooth = gaussian(a, 1.0)
    low, high = int(0.8 * guess), int(1.2 * guess)
    peak = {}
    for k in range(low, int(high * ROOT3) + 5):
        v = np.sort(smooth[circle == k])
        if len(v) >= 50:
            peak[k] = float(v[-max(3, len(v) // 100):].mean() - np.median(v))
    if not peak:
        return None
    base = float(np.median(list(peak.values()))) + 1.0

    def at(radius: float) -> float:
        return max(peak.get(k, 0.0) for k in range(round(radius) - 2, round(radius) + 3))

    both = [(at(k) + at(k * ROOT3), k) for k in range(low, high + 1)
            if at(k) > 4 * base and at(k * ROOT3) > 3 * base]
    if not both:
        return None
    top = max(both)[1]
    top = max(range(top - 2, top + 3), key=lambda k: peak.get(k, 0.0))
    near = [k for k in range(top - 3, top + 4) if k in peak]
    weight = np.clip([peak[k] - base for k in near], 0, None)
    return float(np.average(near, weights=weight))


def read_hexagonal(image: np.ndarray, r100_guess_px: float, *, fixed: bool = False,
                   least_counts: float = 20.0) -> Hexagonal:
    """Read one pattern, or the mean of several frames of it. `fixed` keeps the guess as it is."""
    a = np.asarray(image, dtype=float)
    centre = core_centre(a)
    measured = None if fixed else find_r100(a, centre, r100_guess_px)
    radius = r100_guess_px if measured is None else measured
    r = radii(a.shape, centre)
    between = (r > 0.4 * radius) & (r < 0.8 * radius)
    rings = [read_ring(a, centre, x, least_counts=least_counts) for x in (radius, radius * ROOT3)]
    return Hexagonal(centre, measured is not None, float(a[between].mean()), *rings)
