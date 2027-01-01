"""Column roundness with no crystal known: the reference ``autoacem.trial.image.scores`` is checked against.

The image is folded into one unit cell and each column's second moments are taken there. The two
lattice vectors are the frame's own lowest-order strong FFT spots that are not collinear. Two
columns are measured: the brightest and the next brightest in the folded cell.
"""
from __future__ import annotations

import math

import numpy as np


def lattice_vectors(a: np.ndarray, px_nm: float, *, longest_nm: float = 0.8, shortest_nm: float = 0.18) -> np.ndarray:
    """Two reciprocal vectors, cycles per nm, rows g1, g2: the lowest-order strong spots, not collinear, no scan streak."""
    n = a.shape[0]
    f = np.abs(np.fft.fftshift(np.fft.fft2((a - a.mean()) * np.outer(np.hanning(n), np.hanning(n))))) ** 2
    k = np.fft.fftshift(np.fft.fftfreq(n, d=px_nm))
    kx, ky = np.meshgrid(k, k)
    kk = np.hypot(kx, ky)
    # The scan's streak lies along kx = 0, a line a pixel or two wide. A wedge of angles there would also take out a lattice spot near vertical.
    band = (kk >= 1 / longest_nm) & (kk <= 1 / shortest_nm) & (np.abs(kx) > 1.5 / (n * px_nm))
    floor = float(np.median(f[band]))
    # local maxima in the band, well over its background, from the lowest order up
    p = f.copy()
    is_max = (p >= np.roll(p, 1, 0)) & (p >= np.roll(p, -1, 0)) & (p >= np.roll(p, 1, 1)) & (p >= np.roll(p, -1, 1))
    candidates = np.argwhere(band & is_max & (f > 30.0 * floor) & (ky >= 0))
    if len(candidates) < 2:
        raise ValueError("no lattice: fewer than two strong spots")
    strongest = max(float(f[i, j]) for i, j in candidates)
    order = sorted(
        (tuple(c) for c in candidates if f[c[0], c[1]] > 0.02 * strongest),
        key=lambda c: float(kk[c[0], c[1]]),
    )
    g: list[list[float]] = []
    first = None
    for i, j in order:
        if not 2 <= i < n - 2 or not 2 <= j < n - 2:
            continue
        w = f[i - 2 : i + 3, j - 2 : j + 3]
        gy = float((w.sum(1) @ k[i - 2 : i + 3]) / w.sum())
        gx = float((w.sum(0) @ k[j - 2 : j + 3]) / w.sum())
        angle = math.degrees(math.atan2(gy, gx)) % 180
        if first is None:
            first = angle
            g.append([gx, gy])
        elif abs(((angle - first + 90) % 180) - 90) > 30:
            g.append([gx, gy])
            break
    if len(g) < 2:
        raise ValueError("no lattice: the strong spots are collinear")
    return np.array(g)


def reduce_basis(g: np.ndarray) -> np.ndarray:
    """The shortest basis of the same lattice (Lagrange-Gauss). (100) and (110) span what (100) and (010) span, and a nearly square cell is
    what the fold's window can measure: a skewed one cuts the columns off, which reads as stretch."""
    a, b = g[0].astype(float), g[1].astype(float)
    for _ in range(32):
        if a @ a > b @ b:
            a, b = b, a
        m = round(float(a @ b) / float(a @ a))
        if m == 0:
            break
        b = b - m * a
    return np.array([a, b])


def _moments(tiled: np.ndarray, ci: int, cj: int, r: int, to_real: np.ndarray) -> tuple[float, float]:
    """A column's stretch and axis, in real space: the fold's axes are the lattice's, which need not be square or equal.
    ``to_real`` takes a fold offset (along g1's coordinate, along g2's) to real (x, y)."""
    w = tiled[ci - r : ci + r + 1, cj - r : cj + r + 1].copy() - np.median(tiled)
    w[w < w.max() / 2] = 0
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    m = w.sum()
    cy, cx = (w * yy).sum() / m, (w * xx).sum() / m
    myy, mxx = (w * (yy - cy) ** 2).sum() / m, (w * (xx - cx) ** 2).sum() / m
    mxy = (w * (xx - cx) * (yy - cy)).sum() / m
    ev, vec = np.linalg.eigh(to_real @ np.array([[mxx, mxy], [mxy, myy]]) @ to_real.T)
    return float(math.sqrt(ev[1] / max(ev[0], 1e-9))), float(math.degrees(math.atan2(vec[1, 1], vec[0, 1])) % 180)


def column_shape(image: np.ndarray, px_nm: float, *, crop: int = 512, bins: int = 64) -> dict:
    """Stretch and axis of the brightest and next brightest columns, and the lattice it found. Crystal unknown."""
    a = np.asarray(image, dtype=float)
    c0 = (a.shape[0] - crop) // 2
    a = a[c0 : c0 + crop, c0 : c0 + crop]
    g = reduce_basis(lattice_vectors(a, px_nm))
    yy, xx = np.mgrid[: a.shape[0], : a.shape[1]] * px_nm
    u = (xx * g[0, 0] + yy * g[0, 1]) % 1.0
    v = (xx * g[1, 0] + yy * g[1, 1]) % 1.0
    iu, iv = (u * bins).astype(int) % bins, (v * bins).astype(int) % bins
    s, c = np.zeros((bins, bins)), np.zeros((bins, bins))
    np.add.at(s, (iv, iu), a)
    np.add.at(c, (iv, iu), 1)
    cell = s / np.maximum(c, 1)
    pi, pj = np.unravel_index(np.argmax(cell), cell.shape)
    cell = np.roll(np.roll(cell, bins // 2 - pi, 0), bins // 2 - pj, 1)
    tiled = np.tile(cell, (3, 3))
    r = bins // 6
    # (u, v) = G (x, y), so (x, y) = G^-1 (u, v); a bin is 1/bins of u or v. The scale goes with the ratio, and only the shape counts.
    to_real = np.linalg.inv(g) / bins
    first = _moments(tiled, bins + bins // 2, bins + bins // 2, r, to_real)
    # the next column: the brightest place in the cell away from the first
    yy2, xx2 = np.mgrid[: bins, : bins]
    away = np.hypot(((yy2 - bins // 2 + bins // 2) % bins) - bins // 2, ((xx2 - bins // 2 + bins // 2) % bins) - bins // 2)
    masked = np.where(away > 1.5 * r, cell, -np.inf)
    qi, qj = np.unravel_index(np.argmax(masked), masked.shape)
    second = _moments(tiled, bins + qi, bins + qj, r, to_real)
    d = [float(1.0 / np.hypot(*row)) for row in g]
    return {"stretch": [first[0], second[0]], "axis_deg": [first[1], second[1]], "d_nm": d,
            "angle_deg": float(np.degrees(np.arccos(abs(g[0] @ g[1]) / (np.hypot(*g[0]) * np.hypot(*g[1])))))}
