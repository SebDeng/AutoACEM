"""Reflections that are in every frame: the test for weak patterns on a noisy camera.

A hit by an X-ray or a cosmic ray, and a column's noise, are in one frame. A Bragg reflection is in
all of them at the same place, and its Friedel mate is there too.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .errors import NoReading
from .filters import box_max, destripe, gaussian, radii
from .spots import Point, find_direct_beam

# About the centre of an odd square: each changes a net that has the detector's axes as mirrors,
# and none turns a frame by 180 deg, which would lay Friedel mates on each other.
_TURNS = (lambda a: np.rot90(a, 1), np.transpose, lambda a: np.rot90(a, 3),
          lambda a: np.rot90(a, 2).T)


@dataclass(frozen=True)
class Reflection:
    row: int
    column: int
    r_px: float
    azimuth_deg: float
    z: float       # the smallest over the frames
    mate_z: float  # the same for its Friedel mate


@dataclass(frozen=True)
class Repeated:
    centre: Point
    reflections: tuple[Reflection, ...]
    by_chance: tuple[int, int]  # what the same test finds with the frames turned against each other


def z_map(frame: np.ndarray, centre: Point, sigma_px: float = 2.0) -> np.ndarray:
    """The frame in units of its own noise: stripes and rings off, blurred to a spot's width."""
    a = destripe(np.asarray(frame, dtype=float), centre)
    ring = radii(a.shape, centre).astype(int)
    a = a - (np.bincount(ring.ravel(), a.ravel()) / np.maximum(np.bincount(ring.ravel()), 1))[ring]
    a = gaussian(a, sigma_px)
    order = np.argsort(ring, axis=None, kind="stable")
    cuts = np.searchsorted(ring.ravel()[order], np.arange(1, ring.max() + 1))
    noise = np.array([1.4826 * np.median(v) if len(v) else 1.0
                      for v in np.split(np.abs(a).ravel()[order], cuts)])
    noise = gaussian(noise[None], 3.0)[0]
    return a / np.maximum(noise, 1e-9)[ring]


def _turned(z: np.ndarray, centre: Point, frame: int, trial: int) -> np.ndarray:
    """Frame 0 as it is; each other one turned or mirrored exactly about the direct beam."""
    if frame == 0:
        return z
    half = z.shape[0] // 2
    shift = (round(half - centre[0]), round(half - centre[1]))
    turn = _TURNS[(frame - 1 + trial) % len(_TURNS)]
    return np.roll(turn(np.roll(z, shift, axis=(0, 1))), (-shift[0], -shift[1]), axis=(0, 1))


def _detect(z: np.ndarray, centre: Point, least: float, mate_least: float, r_min: float,
            r_max: float) -> list[Reflection]:
    r = radii(z.shape, centre)
    peaks = (z == box_max(z, 9)) & (z > least) & (r > r_min) & (r < r_max)
    out = []
    for row, col in zip(*np.nonzero(peaks), strict=True):
        mr, mc = round(2 * centre[0] - row), round(2 * centre[1] - col)
        if not (4 <= mr < z.shape[0] - 4 and 4 <= mc < z.shape[1] - 4):
            continue
        mate = float(z[mr - 3:mr + 4, mc - 3:mc + 4].max())
        if mate > mate_least:
            azimuth = math.degrees(math.atan2(row - centre[0], col - centre[1]))
            out.append(Reflection(int(row), int(col), float(r[row, col]), azimuth,
                                  float(z[row, col]), mate))
    return sorted(out, key=lambda s: -s.z)


def repeated_reflections(frames: list[np.ndarray], *, least: float = 2.5, mate_least: float = 1.5,
                         r_min_px: float = 12.0, r_max_px: float = 450.0) -> Repeated:
    """Reflections over `least` in every frame, with a mate over `mate_least` in every frame.

    The same test on frames turned against each other says how many of them noise alone makes.
    """
    if len(frames) < 2 or len({np.shape(f) for f in frames}) != 1:
        raise NoReading("two or more frames of one shape are needed")
    stack = [np.asarray(f, dtype=float) for f in frames]
    beam = find_direct_beam(sum(stack), window=8)
    n = min(stack[0].shape)
    n -= 1 - n % 2
    corner = [min(max(round(x - n / 2), 0), size - n)
              for x, size in zip(beam, stack[0].shape, strict=True)]
    centre = (beam[0] - corner[0], beam[1] - corner[1])
    zs = [z_map(f[corner[0]:corner[0] + n, corner[1]:corner[1] + n], centre) for f in stack]

    def test(maps: list[np.ndarray]) -> list[Reflection]:
        return _detect(np.min(maps, axis=0), centre, least, mate_least, r_min_px, r_max_px)

    found = [Reflection(s.row + corner[0], s.column + corner[1], s.r_px, s.azimuth_deg, s.z,
                        s.mate_z) for s in test(zs)]
    chance = [len(test([_turned(z, centre, k, t) for k, z in enumerate(zs)])) for t in (0, 1)]
    return Repeated(beam, tuple(found), (chance[0], chance[1]))
