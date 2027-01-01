"""Lattice peaks in a STEM frame, and from one known spacing the frame's true field of view."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from .errors import NoAnswer
from .numeric import blur


@dataclass(frozen=True)
class LatticePeak:
    #: The spacing, from the frame's nominal field.
    d_nm: float
    #: The direction of the reciprocal vector, x right and y down.
    direction_deg: float
    #: The peak's power over the median power at the same spatial frequency.
    over_ring: float


def lattice_peaks(
    frame: np.ndarray, field_nm: float, *, crop: float = 0.5,
    d_range_nm: tuple[float, float] = (0.11, 0.5), most: int = 12,
) -> list[LatticePeak]:
    """The strongest peaks in the spectrum of the frame's central ``crop``, strongest first."""
    n = frame.shape[0]
    if frame.shape[1] != n:
        raise ValueError(f"the frame must be square, it is {frame.shape}")
    half = int(n * crop / 2)
    cut = frame[n // 2 - half : n // 2 + half, n // 2 - half : n // 2 + half].astype(float)
    cut = cut - blur(cut, 12)
    m = len(cut)
    window = np.outer(np.hanning(m), np.hanning(m))
    power = blur(np.abs(np.fft.fftshift(np.fft.fft2(cut * window))) ** 2, 1.0)
    k = np.fft.fftshift(np.fft.fftfreq(m, d=field_nm / n))
    kx, ky = np.meshgrid(k, k)
    kr = np.hypot(kx, ky)
    low, high = 1 / d_range_nm[1], 1 / d_range_nm[0]
    if not power.any():
        raise NoAnswer("the frame is blank")
    if low > k.max():
        raise NoAnswer("the frame's pixels are too coarse for these spacings")
    edges = np.linspace(0.8 * low, min(1.1 * high, k.max()), 80)
    rings = [power[(kr >= a) & (kr < b)] for a, b in pairwise(edges)]
    filled = [i for i, ring in enumerate(rings) if ring.size]
    middle = 0.5 * (edges[1:] + edges[:-1])
    ground = np.interp(kr, middle[filled], [np.median(rings[i]) for i in filled])
    ratio = np.where((kr > low) & (kr < high) & (ky >= 0), power / ground, 0.0)
    found, taken = [], []
    for i in np.argsort(ratio.ravel())[::-1][:2000]:
        y, x = divmod(int(i), m)
        if ratio[y, x] <= 0 or len(found) >= most:
            break
        if any(abs(y - a) < 6 and abs(x - b) < 6 for a, b in taken):
            continue
        taken.append((y, x))
        box = np.s_[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3]
        weight = power[box] / power[box].sum()
        gy, gx = float((weight * ky[box]).sum()), float((weight * kx[box]).sum())
        found.append(LatticePeak(1 / float(np.hypot(gy, gx)), float(np.degrees(np.arctan2(gy, gx))),
                                 float(ratio[y, x])))
    return found


def true_field(field_nm: float, peak: LatticePeak, d_nm: float) -> float:
    """The field of view that gives ``peak`` the spacing ``d_nm`` it is known to have."""
    return field_nm * d_nm / peak.d_nm
