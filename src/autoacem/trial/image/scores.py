"""The image chain's measures, with no crystal known: pure functions of a frame and its scale.

* ``lattice_score``: the low orders;
* ``hi_score``: the high orders;
* ``lattice_vectors``, ``reduce_basis``, ``column_shape``: the lattice and its columns' shape;
* ``peaks_100``: the two {100} vectors, refined.
"""

from __future__ import annotations

import math

import numpy as np

#: The high orders' band, nm: the {310}, {320}, {400}... orders, which only a sharp probe passes.
HI_BAND_NM = (0.09, 0.15)


def _power(a: np.ndarray) -> np.ndarray:
    """The Hann-windowed power spectrum, centred."""
    window = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    return np.abs(np.fft.fftshift(np.fft.fft2((a - a.mean()) * window))) ** 2


def lattice_score(
    a: np.ndarray, px_nm: float, lo_nm: float = 0.15, hi_nm: float = 0.45
) -> tuple[float, list[float]]:
    """How strongly lattice spacings stand out, and the strongest spacings (nm).

    The band's strongest FFT pixels over its median: lattice spots make it large, an amorphous or
    blurred frame keeps it near the noise's.
    """
    a = np.asarray(a).astype(float)
    f = _power(a)
    ky = np.fft.fftshift(np.fft.fftfreq(a.shape[0], d=px_nm))[:, None]
    kx = np.fft.fftshift(np.fft.fftfreq(a.shape[1], d=px_nm))[None, :]
    k = np.hypot(kx, ky)
    band = (k >= 1 / hi_nm) & (k <= 1 / lo_nm)
    # Leave out the scan-line streak along ky (line-to-line jitter makes a
    # 90-degree streak of fake "spacings" that scores like a lattice).
    ang = np.degrees(np.arctan2(np.broadcast_to(ky, k.shape), np.broadcast_to(kx, k.shape))) % 180
    band &= ~((ang > 86) & (ang < 94))
    vals = f[band]
    score = float(np.mean(np.sort(vals)[-20:]) / max(np.median(vals), 1e-12))
    idx = np.argsort(np.where(band, f, 0).ravel())[-12:]
    spacings = sorted({round(1 / k.ravel()[i], 3) for i in idx}, reverse=True)
    return score, spacings


def lattice_only(a: np.ndarray, px_nm: float) -> float:
    """``lattice_score``'s score alone."""
    return lattice_score(a, px_nm)[0]


def hi_score(a: np.ndarray, px_nm: float) -> float:
    """The mean of the 20 strongest FFT pixels in the high orders' band over the band's median."""
    a = np.asarray(a).astype(float)
    n0, n1 = a.shape
    f = _power(a)
    ky = np.fft.fftshift(np.fft.fftfreq(n0, d=px_nm))[:, None]
    kx = np.fft.fftshift(np.fft.fftfreq(n1, d=px_nm))[None, :]
    k = np.hypot(kx, ky)
    ang = np.degrees(np.arctan2(np.broadcast_to(ky, k.shape), np.broadcast_to(kx, k.shape))) % 180
    band = (k >= 1 / HI_BAND_NM[1]) & (k <= 1 / HI_BAND_NM[0]) & ~((ang > 86) & (ang < 94))
    vals = f[band]
    return float(np.mean(np.sort(vals)[-20:]) / max(np.median(vals), 1e-12))


def lattice_vectors(
    a: np.ndarray, px_nm: float, *, longest_nm: float = 0.8, shortest_nm: float = 0.18
) -> np.ndarray:
    """Two reciprocal vectors, cycles per nm, rows g1, g2: the lowest-order strong spots, not
    collinear, no scan streak."""
    n = a.shape[0]
    f = _power(a)
    k = np.fft.fftshift(np.fft.fftfreq(n, d=px_nm))
    kx, ky = np.meshgrid(k, k)
    kk = np.hypot(kx, ky)
    # The scan's streak lies along kx = 0, a line a pixel or two wide. A wedge of angles there
    # would also take out a lattice spot near vertical.
    band = (kk >= 1 / longest_nm) & (kk <= 1 / shortest_nm) & (np.abs(kx) > 1.5 / (n * px_nm))
    floor = float(np.median(f[band]))
    # Local maxima in the band, well over its background, from the lowest order up.
    p = f.copy()
    is_max = (
        (p >= np.roll(p, 1, 0))
        & (p >= np.roll(p, -1, 0))
        & (p >= np.roll(p, 1, 1))
        & (p >= np.roll(p, -1, 1))
    )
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
    """The shortest basis of the same lattice (Lagrange-Gauss).

    (100) and (110) span what (100) and (010) span, and a nearly square cell is what the fold's
    window can measure: a skewed one cuts the columns off, which reads as stretch.
    """
    a, b = g[0].astype(float), g[1].astype(float)
    for _ in range(32):
        if a @ a > b @ b:
            a, b = b, a
        m = round(float(a @ b) / float(a @ a))
        if m == 0:
            break
        b = b - m * a
    return np.array([a, b])


def _moments(
    tiled: np.ndarray, ci: int, cj: int, r: int, to_real: np.ndarray
) -> tuple[float, float]:
    """A column's stretch and axis, in real space.

    The fold's axes are the lattice's, which need not be square or equal: ``to_real`` takes a
    fold offset (along g1's coordinate, along g2's) to real (x, y).
    """
    w = tiled[ci - r : ci + r + 1, cj - r : cj + r + 1].copy() - np.median(tiled)
    w[w < w.max() / 2] = 0
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    m = w.sum()
    cy, cx = (w * yy).sum() / m, (w * xx).sum() / m
    myy, mxx = (w * (yy - cy) ** 2).sum() / m, (w * (xx - cx) ** 2).sum() / m
    mxy = (w * (xx - cx) * (yy - cy)).sum() / m
    ev, vec = np.linalg.eigh(to_real @ np.array([[mxx, mxy], [mxy, myy]]) @ to_real.T)
    stretch = float(math.sqrt(ev[1] / max(ev[0], 1e-9)))
    return stretch, float(math.degrees(math.atan2(vec[1, 1], vec[0, 1])) % 180)


def column_shape(image: np.ndarray, px_nm: float, *, crop: int = 512, bins: int = 64) -> dict:
    """Stretch and axis of the brightest and next brightest columns, and the lattice it found.

    The cell is averaged on the lattice found from the frame's own FFT, so nothing about
    the crystal is told. Raises ``ValueError`` when the frame shows no lattice.
    """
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
    # (u, v) = G (x, y), so (x, y) = G^-1 (u, v); a bin is 1/bins of u or v. The scale goes with
    # the ratio, and only the shape counts.
    to_real = np.linalg.inv(g) / bins
    first = _moments(tiled, bins + bins // 2, bins + bins // 2, r, to_real)
    # The next column: the brightest place in the cell away from the first.
    yy2, xx2 = np.mgrid[:bins, :bins]
    away = np.hypot(
        ((yy2 - bins // 2 + bins // 2) % bins) - bins // 2,
        ((xx2 - bins // 2 + bins // 2) % bins) - bins // 2,
    )
    masked = np.where(away > 1.5 * r, cell, -np.inf)
    qi, qj = np.unravel_index(np.argmax(masked), masked.shape)
    second = _moments(tiled, bins + qi, bins + qj, r, to_real)
    d = [float(1.0 / np.hypot(*row)) for row in g]
    cos = abs(g[0] @ g[1]) / (np.hypot(*g[0]) * np.hypot(*g[1]))
    return {
        "stretch": [first[0], second[0]],
        "axis_deg": [first[1], second[1]],
        "d_nm": d,
        "angle_deg": float(np.degrees(np.arccos(cos))),
    }


def peaks_100(a: np.ndarray, px_nm: float, d: float) -> np.ndarray:
    """The two {100} reciprocal vectors at 1/d, about 90 deg apart, refined to their centroids."""
    n = a.shape[0]
    f = _power(a)
    k = np.fft.fftshift(np.fft.fftfreq(n, d=px_nm))
    kx, ky = np.meshgrid(k, k)
    kk = np.hypot(kx, ky)
    ring = np.abs(kk - 1 / d) < 0.08 / d
    ang = np.degrees(np.arctan2(ky, kx)) % 180
    ring &= ~((ang > 86) & (ang < 94))  # the scan-line streak
    g = []
    work = np.where(ring, f, 0.0)
    for _ in range(2):
        i, j = np.unravel_index(np.argmax(work), work.shape)
        w = f[i - 2 : i + 3, j - 2 : j + 3]
        gy = (w.sum(1) @ k[i - 2 : i + 3]) / w.sum()
        gx = (w.sum(0) @ k[j - 2 : j + 3]) / w.sum()
        g.append([gx, gy])
        a0 = math.degrees(math.atan2(gy, gx)) % 180
        work[np.abs(((ang - a0 + 90) % 180) - 90) < 20] = 0  # the next one ~90 deg away
    return np.array(g)  # cycles per nm, rows: g1, g2


__all__ = [
    "HI_BAND_NM",
    "column_shape",
    "hi_score",
    "lattice_only",
    "lattice_score",
    "lattice_vectors",
    "peaks_100",
    "reduce_basis",
]
