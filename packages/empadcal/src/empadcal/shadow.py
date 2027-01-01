"""C10 and C12 of one scan from itself, the scan's steps being known.

Two estimates of the defocus matrix D from the scan matrix S (``geometry``):

- ``shadow_shift``: a frame is a shadow image, and one scan step moves it by T detector pixels with
  ``S = theta D T``. Read from a central patch; good far from focus.
- ``phase_slope``: for a thin object the part of the scan at scan frequency q is proportional to
  ``sin(pi lambda q.Dq) exp(2 pi i q.D theta)`` where the disc and its two copies shifted by
  lambda q overlap. Its phase over the detector is a plane of slope 2 pi D q. Every pixel and every
  position counts and nothing is windowed. Near focus the sine is small at low q and the slopes are
  noise: the answer can have the wrong sign, and only the misfit says so. Use ``parallax`` there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import DISC_FRAMES, Disc, find_disc, from_centre, lit_frames, mean_pattern
from .errors import NoAnswer
from .geometry import Defocus, Scan
from .numeric import peak_offset, wavelength_nm

#: The fewer cycles a field that ``phase_slope`` tries when more do not give a trusted answer.
FEWER_CYCLES = (8, 5)


@dataclass(frozen=True)
class PhaseSlope:
    defocus: Defocus
    #: The scan frequencies used.
    frequencies: int
    #: The weighted rms misfit of the slopes over their weighted rms size: 0 is a perfect fit.
    misfit: float

    @property
    def trusted(self) -> bool:
        """A misfit under 0.25 (from synthetic scans) and more C10 than C12."""
        return self.misfit < 0.25 and self.defocus.plausible


def shadow_shift(
    data: np.ndarray, disc: Disc, *, patch_px: int = 32, lags: int = 4
) -> tuple[np.ndarray, dict[str, int]]:
    """T, the (y, x) pixels a step moves the shadow: columns (slow, fast); and the lags used."""
    half = patch_px // 2
    cy, cx = round(disc.y), round(disc.x)
    box = np.s_[:, :, cy - half : cy + half, cx - half : cx + half]
    patch = np.asarray(data[box], dtype=float)
    total = patch.mean((2, 3))
    lit = lit_frames(total)
    patch = patch / np.where(lit, total, 1.0)[:, :, None, None] - 1.0
    patch -= patch[lit].mean(0)  # what does not move with the probe
    patch[~lit] = 0.0
    window = np.outer(np.hanning(2 * half), np.hanning(2 * half))
    f = np.fft.fft2(patch * window)
    # The correlation of two windowed patches is the texture's times the window's own, which pulls
    # the peak toward zero (by 6 % on a synthetic film); the window's is divided out at the peak.
    own = np.fft.fftshift(np.fft.ifft2(np.abs(np.fft.fft2(window)) ** 2).real)
    own = np.maximum(own / own.max(), 0.02)
    yy, xx = np.indices((2 * half, 2 * half)) - half
    shift, used = np.zeros((2, 2)), {}
    for column, name in enumerate(("slow", "fast")):
        g = np.swapaxes(f, 0, 1) if name == "fast" else f
        seen: list[tuple[int, float, float]] = []
        for lag in range(1, lags + 1):
            c = np.fft.fftshift(np.fft.ifft2((g[lag:] * np.conj(g[:-lag])).sum((0, 1))).real)
            if seen:  # a longer lag must continue the shorter one
                _, y, x = seen[-1]
                grow = lag / (lag - 1)
                c = np.where(np.hypot(yy - y * grow, xx - x * grow) <= 2.5, c, -np.inf)
            i, j = np.unravel_index(int(np.argmax(c)), c.shape)
            c = np.where(np.hypot(yy + half - i, xx + half - j) <= 2.5, c / own, -np.inf)
            i, j = np.unravel_index(int(np.argmax(c)), c.shape)
            if not (1 <= i < 2 * half - 1 and 1 <= j < 2 * half - 1):
                break
            if not np.isfinite([c[i - 1, j], c[i + 1, j], c[i, j - 1], c[i, j + 1]]).all():
                break  # no peak of its own here, only the slope of the division
            di, dj = peak_offset(c, i, j)
            y, x = i + di - half, j + dj - half
            if np.hypot(y, x) > half - 3:
                break
            seen.append((lag, y, x))
        if not seen:
            raise NoAnswer(f"the {name} step moves the shadow out of a {2 * half} px patch: "
                           "too near focus for this patch, or no texture")
        lag, y, x = np.array(seen).T
        shift[:, column] = (lag * y).sum() / (lag**2).sum(), (lag * x).sum() / (lag**2).sum()
        used[name] = len(seen)
    return shift, used


def from_shadow(shift: np.ndarray, scan: Scan, mrad_per_px: float) -> Defocus:
    """D from the shadow's shift per step and the scan."""
    if abs(np.linalg.det(shift)) < 1e-6:
        raise NoAnswer("the shadow does not move between scan positions")
    return Defocus.of(scan.matrix() @ np.linalg.inv(shift) / (mrad_per_px * 1e-3))


def phase_slope(
    data: np.ndarray, scan: Scan, *, mrad_per_px: float, ht_kv: float, most_cycles: int = 12,
    edge_px: float = 3.0,
) -> PhaseSlope:
    """D from the phase of the scan frequencies over the disc.

    It starts with the frequencies up to ``most_cycles`` a field, and takes fewer while the answer
    is not trusted: few cycles say nothing near focus, many hold only noise at a fine step. When no
    choice is trusted the one with the most cycles is returned.
    """
    slow, fast = data.shape[:2]
    most = min(most_cycles, (min(slow, fast) - 1) // 2)  # below the scan's Nyquist
    ks = np.array([(a, b) for a in range(most + 1) for b in range(-most, most + 1)
                   if (a > 0 or b > 0) and a * a + b * b <= most * most])
    mean = mean_pattern(data, DISC_FRAMES)
    disc = find_disc(mean)
    # q = S^-T (k / N) for the frequency index k; the copies lie lambda q from the disc.
    cycles = ks / np.array([slow, fast])
    q = cycles @ np.linalg.inv(scan.matrix())
    copy_px = wavelength_nm(ht_kv) * np.hypot(*q.T) / (mrad_per_px * 1e-3)
    slopes, weights = _slopes(_scan_parts(data, ks), from_centre(mean.shape, disc),
                              disc.radius - copy_px - edge_px)
    tried = []
    for limit in (most, *(n for n in FEWER_CYCLES if n < most)):
        used = weights * (np.hypot(*ks.T) <= limit)
        tried.append(_plane(cycles, slopes, used, scan, mrad_per_px))
        if tried[-1].trusted:
            return tried[-1]
    return tried[0]


def _scan_parts(data: np.ndarray, ks: np.ndarray) -> np.ndarray:
    """The part of the scan at each frequency index (slow, fast), over the detector."""
    slow, fast, *frame = data.shape
    wave_i = np.exp(-2j * np.pi * np.outer(ks[:, 0], np.arange(slow)) / slow)
    wave_j = np.exp(-2j * np.pi * np.outer(ks[:, 1], np.arange(fast)) / fast)
    part = np.zeros((len(ks), frame[0] * frame[1]), np.complex64)
    for i, line in enumerate(data):
        frames = np.asarray(line, dtype=np.float32).reshape(fast, -1)
        w = (wave_j * wave_i[:, i, None]).astype(np.complex64)
        part += (w.real @ frames) + 1j * (w.imag @ frames)
    return part.reshape(len(ks), *frame)


def _slopes(
    parts: np.ndarray, away: np.ndarray, reach: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Each part's phase change a pixel, (y, x), where disc and copies overlap; and its weight."""
    slopes, weights = [], []
    for one, far in zip(parts, reach, strict=True):
        inside = away < far
        dy = (one[1:] * np.conj(one[:-1]))[inside[1:] & inside[:-1]].sum()
        dx = (one[:, 1:] * np.conj(one[:, :-1]))[inside[:, 1:] & inside[:, :-1]].sum()
        slopes.append((np.angle(dy), np.angle(dx)))
        weights.append(np.sqrt(abs(dy) * abs(dx)))
    return np.array(slopes), np.array(weights)


def _plane(
    cycles: np.ndarray, slopes: np.ndarray, weights: np.ndarray, scan: Scan, mrad_per_px: float
) -> PhaseSlope:
    """D from the linear map of scan frequency to phase slope."""
    root = np.sqrt(weights)[:, None]
    if np.count_nonzero(root) < 4:
        raise NoAnswer("the disc and its copies do not overlap: the scan step is too fine for "
                       "this convergence angle, or fewer cycles a field are needed")
    line, *_ = np.linalg.lstsq(cycles * root, slopes * root, rcond=None)
    off = slopes - cycles @ line
    size = ((slopes * root) ** 2).sum()
    if not size > 0:
        raise NoAnswer("nothing in the disc changes over the scan")
    misfit = np.sqrt(((off * root) ** 2).sum() / size)
    # The object's exp(2 pi i q.r) gives a fringe exp(-2 pi i q.D theta) over the detector.
    d = -line.T @ scan.matrix().T / (2 * np.pi * mrad_per_px * 1e-3)
    # A wrong scan rotation multiplies D from the right here, from the left in the shadow's estimate.
    return PhaseSlope(Defocus.of(d.T), int(np.count_nonzero(root)), float(misfit))
