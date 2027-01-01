"""The two {100} reciprocal vectors of a lattice image, for ``fft_resolution.py``: the strongest FFT
peaks at 1/d, 90 degrees apart, refined to the sub-pixel centroid.
"""
from __future__ import annotations

import math

import numpy as np


def peaks_100(a: np.ndarray, px_nm: float, d: float) -> np.ndarray:
    n = a.shape[0]
    f = np.abs(np.fft.fftshift(np.fft.fft2((a - a.mean()) * np.outer(np.hanning(n), np.hanning(n))))) ** 2
    k = np.fft.fftshift(np.fft.fftfreq(n, d=px_nm))
    kx, ky = np.meshgrid(k, k)
    kk = np.hypot(kx, ky)
    ring = np.abs(kk - 1 / d) < 0.08 / d
    ang = np.degrees(np.arctan2(ky, kx)) % 180
    ring &= ~((ang > 86) & (ang < 94))            # the scan-line streak
    g = []
    work = np.where(ring, f, 0.0)
    for _ in range(2):
        i, j = np.unravel_index(np.argmax(work), work.shape)
        w = f[i - 2:i + 3, j - 2:j + 3]
        gy = (w.sum(1) @ k[i - 2:i + 3]) / w.sum()
        gx = (w.sum(0) @ k[j - 2:j + 3]) / w.sum()
        g.append([gx, gy])
        a0 = math.degrees(math.atan2(gy, gx)) % 180
        work[np.abs(((ang - a0 + 90) % 180) - 90) < 20] = 0      # the next one ~90 deg away
    return np.array(g)                               # cycles per nm, rows: g1, g2
