"""The scan's real steps AND the probe's defocus from one defocused scan on an amorphous film.

The shadow's shift per step gives only the ratio of step and defocus: ``S = theta D T``. The
wavelength is the missing ruler, and the same scan holds it. The image one bright-field pixel makes
over the scan is a defocused phase-contrast image, and its spectrum has Thon rings,
``sin^2(pi q.Rq)`` with ``R = lambda S^-1 D S^-T`` for q in cycles a step. That is another
combination of the two, so both follow:

    S = (lambda / theta) T^-T R^-1        D = S T^-1 / theta

Only the wavelength and the angle per pixel set the scale. The side of focus cannot be known from
it: S and D change sign together, which is a half turn of the scan.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import DISC_FRAMES, Disc, find_disc, from_centre, lit_frames, mean_pattern
from .errors import NoAnswer
from .geometry import Defocus, Scan
from .numeric import simplex, wavelength_nm
from .shadow import shadow_shift

#: A fit with fewer ring zeros inside the scan's Nyquist, or a lower score, is no calibration.
LEAST_ZEROS, LEAST_SCORE = 1.5, 0.4


@dataclass(frozen=True)
class Thon:
    scan: Scan
    defocus: Defocus
    #: The correlation of the flattened log spectrum with the rings, 1 at best.
    score: float
    #: Ring zeros between the axis and the scan's Nyquist frequency.
    zeros: float

    @property
    def trusted(self) -> bool:
        return self.zeros >= LEAST_ZEROS and self.score >= LEAST_SCORE


def mean_spectrum(data: np.ndarray, disc: Disc, inside: float = 0.8) -> np.ndarray:
    """The mean power spectrum, over the scan, of the images single detector pixels make."""
    slow, fast = data.shape[:2]
    pick = np.flatnonzero(from_centre(data.shape[2:], disc) <= inside * disc.radius)
    images = np.stack([np.asarray(line).reshape(fast, -1)[:, pick] for line in data]).astype(float)
    lit = lit_frames(images.mean(2))
    window = np.outer(np.hanning(slow), np.hanning(fast))[..., None]
    total = np.zeros((slow, fast))
    for first in range(0, len(pick), 400):
        a = images[:, :, first : first + 400]
        a = a / np.maximum(a[lit].mean(0), 1e-12) - 1.0
        a[~lit] = 0.0
        # A slow drift of the counts along the scan is not the specimen.
        a = a - a.mean(1, keepdims=True) - a.mean(0, keepdims=True) + a.mean((0, 1), keepdims=True)
        total += (np.abs(np.fft.fft2(a * window, axes=(0, 1))) ** 2).sum(2)
    return np.fft.fftshift(total / len(pick))


def fit_rings(power: np.ndarray, q_min: float = 0.07) -> tuple[np.ndarray, float]:
    """R (cycles a step) as a symmetric matrix over (slow, fast), and the fit's score."""
    slow, fast = power.shape
    qi = np.fft.fftshift(np.fft.fftfreq(slow))[:, None] * np.ones((1, fast))
    qj = np.fft.fftshift(np.fft.fftfreq(fast))[None, :] * np.ones((slow, 1))
    qr = np.hypot(qi, qj)
    # One half of the symmetric spectrum, without the axes, where the scan's own streaks lie.
    use = (qr >= q_min) & (qr <= 0.5) & (np.abs(qi) > 1.5 / slow) & (qj > 1.5 / fast)
    qi, qj, qr = qi[use], qj[use], qr[use]
    ground, _ = np.linalg.qr(np.stack([qr**k for k in range(5)], axis=1))

    def flat(rows: np.ndarray) -> np.ndarray:
        """Each row without its smooth radial part, at unit length."""
        rows = rows - (rows @ ground) @ ground.T
        return rows / np.maximum(np.linalg.norm(rows, axis=-1, keepdims=True), 1e-9)

    seen = flat(np.log(power[use]))

    def scores(size: np.ndarray, e1: float, e2: float) -> np.ndarray:
        phase = 2 * np.pi * ((1 + e1) * qi**2 + (1 - e1) * qj**2 + 2 * e2 * qi * qj)
        return flat(-np.cos(np.outer(size, phase))) @ seen

    sizes = np.exp(np.linspace(np.log(1.5), np.log(60.0), 260))
    starts = []
    for e1 in np.linspace(-0.3, 0.3, 13):
        for e2 in np.linspace(-0.3, 0.3, 13):
            s = scores(sizes, e1, e2)
            starts.append((float(s.max()), float(sizes[int(np.argmax(s))]), e1, e2))
    starts.sort(reverse=True)
    fits = [simplex(lambda p: -float(scores(p[:1], p[1], p[2])[0]), np.array(s[1:]),
                    np.array([0.05 * s[1], 0.03, 0.03])) for s in starts[:8]]
    (size, e1, e2), cost = min(fits, key=lambda found: found[1])
    return size * np.array([[1 + e1, e2], [e2, 1 - e1]]), -cost


def thon_geometry(
    data: np.ndarray, *, mrad_per_px: float, ht_kv: float, under_focus: bool
) -> Thon:
    """The scan and the defocus of a film scan; ``under_focus`` says which side it was taken on."""
    disc = find_disc(mean_pattern(data, DISC_FRAMES))
    shift, _ = shadow_shift(data, disc)
    rings, score = fit_rings(mean_spectrum(data, disc))
    if min(abs(np.linalg.det(shift)), abs(np.linalg.det(rings))) < 1e-9:
        raise NoAnswer("the shadow shift or the rings have no inverse")
    theta = mrad_per_px * 1e-3
    s = wavelength_nm(ht_kv) / theta * np.linalg.inv(shift).T @ np.linalg.inv(rings)
    d = s @ np.linalg.inv(shift) / theta
    if (np.trace(d) > 0) != under_focus:
        s, d = -s, -d
    zeros = 0.125 * float(np.trace(rings))  # of the mean ring: size / 4
    return Thon(Scan.of(s), Defocus.of(d), float(score), zeros)
