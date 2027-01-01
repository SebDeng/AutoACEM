"""The lattice of one particle: spacings and angles from its Fourier transform, each against chance.

A square around the particle is Hann-windowed and transformed. Each peak of the power spectrum is
measured against the median of its own ring. Noise alone also has a strongest pixel: in a spectrum
of white noise the power over the ring's median exceeds s with the chance 2^-s, so the strongest of
N pixels has a known law, and only peaks past it are reported. The same spot is then read in the
squares beside the particle: a spot that is there too belongs to the scan or the film.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from .image import NotFound, gaussian


@dataclass(frozen=True)
class Reflection:
    d_nm: float
    angle_deg: float  # of the reflection, from +x towards +y (y down), 0 to 180
    strength: float  # power over the median of its ring
    elsewhere: float | None  # the same spot's strength off the particle; None when there is no room

    def is_local(self, limit: float) -> bool:
        """Whether the squares beside the particle do not show it."""
        return self.elsewhere is None or self.elsewhere < max(limit, 0.1 * self.strength)


@dataclass(frozen=True)
class Lattice:
    x: int
    y: int
    nm_per_px: float
    crop_nm: float
    limit: float  # the strength that noise alone passes with the chance asked for
    reflections: list[Reflection]

    def angles(self) -> list[tuple[int, int, float]]:
        """(i, j, angle between reflections i and j), 0 to 90 deg."""
        out = []
        for i, j in itertools.combinations(range(len(self.reflections)), 2):
            a = abs(self.reflections[i].angle_deg - self.reflections[j].angle_deg)
            out.append((i, j, min(a, 180 - a)))
        return out


def noise_limit(pixels: int, chance: float) -> float:
    """What the strongest of `pixels` independent noise pixels passes with probability `chance`."""
    return -math.log2(-math.expm1(math.log1p(-chance) / pixels))


def fcc_reflections(a_nm: float) -> dict[str, float]:
    """The spacings of the first allowed reflections of a face-centred cubic metal."""
    hkl = ("111", "200", "220", "311", "222", "331", "420")
    return {n: a_nm / math.sqrt(sum(int(c) ** 2 for c in n)) for n in hkl}


def _power(a: np.ndarray, x: int, y: int, half: int) -> np.ndarray:
    c = a[y - half : y + half, x - half : x + half]
    w = np.hanning(2 * half)
    return np.abs(np.fft.fftshift(np.fft.fft2((c - c.mean()) * np.outer(w, w)))) ** 2


def _over_ring(p: np.ndarray, radius: np.ndarray, ring_px: int = 4) -> np.ndarray:
    """Power over the median of the ring `ring_px` wide that each pixel lies in."""
    ring = (radius / ring_px).astype(int)
    order = np.argsort(ring, axis=None)
    parts = np.split(p.ravel()[order], np.cumsum(np.bincount(ring.ravel()))[:-1])
    middle = np.array([np.median(q) if len(q) else np.nan for q in parts])
    # between the rings' mid-radii by interpolation, so a steep background leaves no steps
    at = (np.arange(len(middle)) + 0.5) * ring_px
    ok = middle > 0
    return p / np.exp(np.interp(radius, at[ok], np.log(middle[ok])))


def brightest(a: np.ndarray, blur_px: float) -> tuple[int, int]:
    """(x, y) of the brightest place once blurred."""
    s = gaussian(a, blur_px)
    y, x = np.unravel_index(int(np.argmax(s)), s.shape)
    return int(x), int(y)


def read_lattice(a: np.ndarray, field_nm: float, *, at: tuple[float, float] | None = None,
                 crop_nm: float = 20.0, d_nm: tuple[float, float] = (0.10, 0.40),
                 chance: float = 0.01, most: int = 8) -> Lattice:
    """The reflections of the particle at `at` (default: the brightest place of the frame).

    `field_nm` is the width of the frame. Peaks with spacings inside `d_nm` are reported when noise
    alone would show one that strong with a probability under `chance`.
    """
    a = np.asarray(a, float)
    px = field_nm / a.shape[1]
    if d_nm[0] < 2 * px:
        raise NotFound(f"{px:.4f} nm a pixel cannot show {d_nm[0]} nm: the limit is {2 * px:.4f}")
    half = round(crop_nm / px / 2)
    if 2 * half > min(a.shape):
        raise NotFound(f"a crop of {crop_nm} nm does not fit in the frame")
    x, y = (round(at[0]), round(at[1])) if at else brightest(a, 0.25 * half)
    x = min(max(x, half), a.shape[1] - half)
    y = min(max(y, half), a.shape[0] - half)

    k = np.arange(-half, half)
    kx, ky = np.meshgrid(k, k)
    radius = np.hypot(kx, ky)
    per_nm = 1 / (2 * half * px)
    wanted = (radius * per_nm > 1 / d_nm[1]) & (radius * per_nm < 1 / d_nm[0])
    wanted &= (ky > 0) | ((ky == 0) & (kx > 0))  # one of each pair +g, -g
    limit = noise_limit(int(wanted.sum()), chance)

    ratio = _over_ring(_power(a, x, y, half), radius)
    beside = [_over_ring(_power(a, u, v, half), radius) for u, v in _beside(a.shape, x, y, half)]
    work = np.where(wanted, ratio, 0.0)
    found: list[Reflection] = []
    while len(found) < most:
        j, i = np.unravel_index(int(np.argmax(work)), work.shape)
        if work[j, i] < limit:
            break
        box = np.s_[max(0, j - 2) : j + 3, max(0, i - 2) : i + 3]
        w = ratio[box]
        gx, gy = (float((w * q[box]).sum() / w.sum()) for q in (kx, ky))
        other = float(np.median([b[box].max() for b in beside])) if beside else None
        found.append(Reflection(1 / (math.hypot(gx, gy) * per_nm),
                                math.degrees(math.atan2(gy, gx)) % 180, float(work[j, i]), other))
        for s in (1, -1):  # the Hann window spreads a spot over a few pixels
            work[np.hypot(kx - s * gx, ky - s * gy) < 4] = 0
    return Lattice(x, y, px, 2 * half * px, limit, found)


def _beside(shape: tuple[int, int], x: int, y: int, half: int) -> list[tuple[int, int]]:
    """Centres of up to nine squares of the same size, the particle's middle well outside each."""
    rows, cols = (np.linspace(half, n - half, 3).round().astype(int) for n in shape)
    return [(int(u), int(v)) for v in rows for u in cols
            if max(abs(u - x), abs(v - y)) >= 1.5 * half]
