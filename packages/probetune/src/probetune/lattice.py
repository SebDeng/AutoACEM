"""What a lattice image says about the probe. Pure: arrays in, numbers out.

Two rulers, for when the corrector's own measurements break, as they do next to crystal:

* ``high_order_score``: how far the fine lattice spots stand out of their band. It needs no knowledge
  of the crystal, only that it has spots in the band. A1 and C1 blur these first. It is a relative
  number: compare frames of one area, never two samples.
* ``read_shape``: the columns' shape in the averaged unit cell, as angular harmonics about the peak:
  m = 1 a one-sided tail (B2), m = 2 a stretch (A1), m = 3 a triangle (A2).

Each shape is read over patches of the field too, because a probe aberration is the same everywhere
and a local mistilt on a bent lamella is not. An A2 triangle reads the same phase to 2 deg in nine patches
(coherence 1.00); a tail that comes from the place wanders all round (0.6).

**A harmonic is zero for a perfect probe only if the column's site symmetry forbids it.** A square
[001] lattice is four-fold: m = 1, 2, 3 are all clean. A hexagonal lattice can be three-fold: there a
perfect probe can read some m = 3 from the neighbours (small for well-separated columns, more with
closer ones or a probe's tails), and fitting it to zero would use A2 to cancel the crystal. ``trusted``
says which harmonics may be tuned on. ``find_lattice`` infers the symmetry from the lattice alone,
which is an upper bound: a motif can have less, and then the operator says so.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .errors import ProbetuneError

#: Which term makes which harmonic.
TERM_OF_HARMONIC = {1: "B2", 2: "A1", 3: "A2"}


class NoLattice(ProbetuneError):
    """A frame with no lattice this can read."""


def blur(x: np.ndarray, sigma: float) -> np.ndarray:
    h, w = x.shape
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    return np.fft.ifft2(np.fft.fft2(x) * np.exp(-2 * (np.pi * sigma) ** 2 * (fx**2 + fy**2))).real


def _hann(a: np.ndarray) -> np.ndarray:
    return np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))


def shift_px(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """How far ``b`` lies from ``a``, by cross-correlation: (dx, dy, strength)."""

    def prep(x: np.ndarray) -> np.ndarray:
        x = blur(x.astype(float), 1.0)
        x -= x.mean()
        return x * _hann(x)

    corr = np.fft.ifft2(np.fft.fft2(prep(b)) * np.conj(np.fft.fft2(prep(a)))).real
    iy, ix = np.unravel_index(np.argmax(corr), corr.shape)
    h, w = corr.shape
    dy = iy - h if iy > h / 2 else iy
    dx = ix - w if ix > w / 2 else ix
    return float(dx), float(dy), float(corr[iy, ix] / corr.std())


def align(frames: Sequence[np.ndarray]) -> np.ndarray:
    """The frames' mean, each rolled by whole pixels onto the first."""
    ref = np.asarray(frames[0], dtype=float)
    acc = ref.copy()
    for frame in frames[1:]:
        a = np.asarray(frame, dtype=float)
        dx, dy, _ = shift_px(ref, a)
        acc += np.roll(np.roll(a, -round(dy), 0), -round(dx), 1)
    return acc / len(frames)


def _spectrum(a: np.ndarray, px_nm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f = np.abs(np.fft.fftshift(np.fft.fft2((a - a.mean()) * _hann(a)))) ** 2
    ky = np.fft.fftshift(np.fft.fftfreq(a.shape[0], d=px_nm))[:, None]
    kx = np.fft.fftshift(np.fft.fftfreq(a.shape[1], d=px_nm))[None, :]
    return f, np.broadcast_to(kx, f.shape), np.broadcast_to(ky, f.shape)


def _not_streak(kx: np.ndarray, ky: np.ndarray) -> np.ndarray:
    """Leaves out the scan-line streak along ky: line jitter makes fake spacings that score like a
    lattice."""
    ang = np.degrees(np.arctan2(ky, kx)) % 180
    return ~((ang > 86) & (ang < 94))


def lattice_score(
    a: np.ndarray, px_nm: float, lo_nm: float = 0.15, hi_nm: float = 0.45
) -> tuple[float, list[float]]:
    """The band's strongest FFT pixels over its median, and the strongest spacings (nm)."""
    a = a.astype(float)
    f, kx, ky = _spectrum(a, px_nm)
    k = np.hypot(kx, ky)
    band = (k >= 1 / hi_nm) & (k <= 1 / lo_nm) & _not_streak(kx, ky)
    vals = f[band]
    score = float(np.mean(np.sort(vals)[-20:]) / max(np.median(vals), 1e-12))
    idx = np.argsort(np.where(band, f, 0).ravel())[-12:]
    spacings = sorted({round(1 / k.ravel()[i], 3) for i in idx}, reverse=True)
    return score, spacings


def high_order_score(a: np.ndarray, px_nm: float, lo_nm: float = 0.10, hi_nm: float = 0.21) -> float:
    """``lattice_score`` in the band A1 blurs first, as log10."""
    score, _ = lattice_score(a, px_nm, lo_nm=lo_nm, hi_nm=hi_nm)
    return math.log10(max(score, 1e-9))


def vertex(offsets: np.ndarray, scores: np.ndarray) -> tuple[float, str]:
    """The best offset: a parabola's vertex if it is a maximum inside the scan, else the best point."""
    c2, c1, _ = np.polyfit(offsets, scores, 2)
    lo, hi = offsets.min(), offsets.max()
    if c2 < 0:
        v = -c1 / (2 * c2)
        if lo <= v <= hi:
            return float(v), "parabola"
    return float(offsets[int(np.argmax(scores))]), "best point"


def peaks_at_spacing(a: np.ndarray, px_nm: float, d_nm: float) -> np.ndarray:
    """The two reciprocal vectors at a known spacing: rows g1, g2, cycles per nm."""
    n = a.shape[0]
    f = np.abs(np.fft.fftshift(np.fft.fft2((a - a.mean()) * _hann(a)))) ** 2
    k = np.fft.fftshift(np.fft.fftfreq(n, d=px_nm))
    kx, ky = np.meshgrid(k, k)
    kk = np.hypot(kx, ky)
    ring = np.abs(kk - 1 / d_nm) < 0.08 / d_nm
    ang = np.degrees(np.arctan2(ky, kx)) % 180
    ring &= ~((ang > 86) & (ang < 94))
    g = []
    work = np.where(ring, f, 0.0)
    for _ in range(2):
        i, j = np.unravel_index(np.argmax(work), work.shape)
        w = f[i - 2 : i + 3, j - 2 : j + 3]
        gy = (w.sum(1) @ k[i - 2 : i + 3]) / w.sum()
        gx = (w.sum(0) @ k[j - 2 : j + 3]) / w.sum()
        g.append([gx, gy])
        a0 = math.degrees(math.atan2(gy, gx)) % 180
        work[np.abs(((ang - a0 + 90) % 180) - 90) < 20] = 0  # the next one is well away in angle
    return np.array(g)


def _shortest_pair(a: np.ndarray, px_nm: float) -> np.ndarray:
    """Two shortest non-collinear strong spots: the projected lattice's reciprocal basis."""
    n = a.shape[0]
    f, kx, ky = _spectrum(a, px_nm)
    k = np.hypot(kx, ky)
    usable = (k > 0.8) & (k < 0.45 / px_nm) & _not_streak(kx, ky)
    values = f[usable]
    if not values.size:
        raise NoLattice("the frame is too small to hold a lattice spot")
    strongest = float(values.max())
    if strongest < 30.0 * float(np.median(values)):
        raise NoLattice("no spot stands out of the spectrum: is there a lattice in this frame?")
    high = usable & (f > 0.04 * strongest)
    centre = (
        (f >= np.roll(f, 1, 0)) & (f >= np.roll(f, -1, 0))
        & (f >= np.roll(f, 1, 1)) & (f >= np.roll(f, -1, 1))
    )
    rows, cols = np.nonzero(high & centre)
    order = np.argsort(k[rows, cols])
    picked: list[list[float]] = []
    axis = None
    k1d = np.fft.fftshift(np.fft.fftfreq(n, d=px_nm))
    for index in order:
        i, j = int(rows[index]), int(cols[index])
        if not (2 <= i < n - 2 and 2 <= j < n - 2):
            continue
        w = f[i - 2 : i + 3, j - 2 : j + 3]
        gy = float((w.sum(1) @ k1d[i - 2 : i + 3]) / w.sum())
        gx = float((w.sum(0) @ k1d[j - 2 : j + 3]) / w.sum())
        angle = math.degrees(math.atan2(gy, gx)) % 180
        if axis is None:
            axis = angle
            picked.append([gx, gy])
        elif abs(((angle - axis + 90) % 180) - 90) > 20:
            picked.append([gx, gy])
            break
    if len(picked) < 2:
        raise NoLattice("only one direction of lattice spots: off the zone, or a line focus?")
    return np.array(picked)


def _site_fold(g: np.ndarray) -> int:
    """The most symmetry the lattice alone allows a column's site: 4, 3 or 2."""
    l1, l2 = float(np.hypot(*g[0])), float(np.hypot(*g[1]))
    dot = abs(float(g[0] @ g[1])) / (l1 * l2)
    angle = math.degrees(math.acos(min(dot, 1.0)))  # the acute angle between them
    if abs(l1 / l2 - 1) < 0.04:
        if abs(angle - 90) < 5:
            return 4
        if abs(angle - 60) < 5:
            return 3
    return 2


@dataclass(frozen=True)
class Lattice:
    """The projected lattice of one run. Keep it for the run: found afresh, +g or -g turns the cell
    round and flips c_3's sign."""

    g: np.ndarray
    fold: int

    @property
    def spacing_nm(self) -> tuple[float, float]:
        return float(1 / np.hypot(*self.g[0])), float(1 / np.hypot(*self.g[1]))

    @property
    def is_square(self) -> bool:
        return _site_fold(self.g) == 4


def trusted(m: int, fold: int) -> bool:
    """May harmonic ``m`` be tuned to zero? Not if the site's symmetry allows it for a perfect probe."""
    return m % fold != 0


def find_lattice(
    a: np.ndarray, px_nm: float, *, d_nm: float | None = None, site_fold: int | None = None
) -> Lattice:
    """The lattice in a frame's centre. ``d_nm`` to look at a known spacing; else it is found."""
    c8 = a.shape[0] // 8
    crop = a[c8:-c8, c8:-c8] if c8 else a
    g = peaks_at_spacing(crop, px_nm, d_nm) if d_nm else _shortest_pair(crop, px_nm)
    return Lattice(g, _site_fold(g) if site_fold is None else site_fold)


def refine_lattice(
    a: np.ndarray, px_nm: float, lattice: Lattice, *, within: float = 0.03
) -> Lattice:
    """The same lattice on a frame of another field: each g moved to its own spot, close by.

    The scan's calibration differs a little from field to field, about 0.4 % between 11 and 3 Mx on
    one column. That is 0.2 to 0.3 of a cell across the region read, and a cell folded by the
    wrong g smears: a real m = 3 of 0.042 read 0.016 that way.
    """
    c8 = a.shape[0] // 8
    crop = a[c8:-c8, c8:-c8] if c8 else a
    n = crop.shape[0]
    f = np.abs(np.fft.fftshift(np.fft.fft2((crop - crop.mean()) * _hann(crop)))) ** 2
    k = np.fft.fftshift(np.fft.fftfreq(n, d=px_nm))
    dk = 1.0 / (n * px_nm)
    kx, ky = np.meshgrid(k, k)
    refined = []
    for gx, gy in lattice.g:
        reach = max(within * float(np.hypot(gx, gy)), 2.5 * dk)
        near = np.hypot(kx - gx, ky - gy) <= reach
        i, j = np.unravel_index(np.argmax(np.where(near, f, 0.0)), f.shape)
        if not (2 <= i < n - 2 and 2 <= j < n - 2):
            refined.append([gx, gy])  # past the frame's own reach: keep what is known
            continue
        w = f[i - 2 : i + 3, j - 2 : j + 3]
        refined.append(
            [(w.sum(0) @ k[j - 2 : j + 3]) / w.sum(), (w.sum(1) @ k[i - 2 : i + 3]) / w.sum()]
        )
    return Lattice(np.array(refined), lattice.fold)


def fold_cell(a: np.ndarray, px_nm: float, g: np.ndarray, b: int = 64) -> np.ndarray:
    """The image folded into one cell by its fractional coordinates, brightest column in the middle."""
    yy, xx = np.mgrid[: a.shape[0], : a.shape[1]] * px_nm
    u = (xx * g[0, 0] + yy * g[0, 1]) % 1.0
    v = (xx * g[1, 0] + yy * g[1, 1]) % 1.0
    iu, iv = (u * b).astype(int) % b, (v * b).astype(int) % b
    s, c = np.zeros((b, b)), np.zeros((b, b))
    np.add.at(s, (iv, iu), a)
    np.add.at(c, (iv, iu), 1)
    cell = s / np.maximum(c, 1)
    pi, pj = np.unravel_index(np.argmax(cell), cell.shape)
    return np.roll(np.roll(cell, b // 2 - pi, 0), b // 2 - pj, 1)


def _window(cell: np.ndarray, g: np.ndarray, b: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The brightest column's weights, and their angle and radius about its peak.

    The window stops short of the next column. In a square cell the angles are the bins'; in any
    other a bin is not square in the image, so they are taken in real space.
    """
    r = b // 6
    w = np.clip(cell[b // 2 - r : b // 2 + r + 1, b // 2 - r : b // 2 + r + 1] - np.median(cell), 0, None)
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    limit = float(r)
    if _site_fold(g) != 4:
        cells = np.linalg.inv(g)  # columns: the cell's edges, nm
        unit = float(np.hypot(*cells[:, 0])) / b  # nm per bin along the first edge
        x_bins = (xx * cells[0, 0] + yy * cells[0, 1]) / (b * unit)
        y_bins = (xx * cells[1, 0] + yy * cells[1, 1]) / (b * unit)
        xx, yy = x_bins, y_bins
        # The window is a parallelogram in the image: the circle must fit inside it, or the corners
        # it cuts off read as a stretch that is not there.
        short = min(unit, float(np.hypot(*cells[:, 1])) / b) / unit
        cos = abs(float(cells[:, 0] @ cells[:, 1])) / (
            float(np.hypot(*cells[:, 0])) * float(np.hypot(*cells[:, 1]))
        )
        limit = r * short * math.sqrt(max(1.0 - cos**2, 0.0))
    rr, th = np.hypot(xx, yy), np.arctan2(yy, xx)
    return w * (rr <= limit) * (rr > 0), th, rr


def harmonic(a: np.ndarray, px_nm: float, m: int, g: np.ndarray, b: int = 64) -> np.ndarray:
    """The brightest column's complex m-th harmonic over the frame's centre, as (Re, Im)."""
    n = a.shape[0]
    c0 = n // 8
    cell = fold_cell(a[c0 : n - c0, c0 : n - c0], px_nm, g, b)
    w, th, _ = _window(cell, g, b)
    c = (w * np.exp(1j * m * th)).sum() / w.sum()
    return np.array([c.real, c.imag])


def patches(a: np.ndarray, px_nm: float, m: int, g: np.ndarray, n: int = 3, b: int = 64) -> np.ndarray:
    """The complex m-th harmonic in each of n x n patches of the frame."""
    size = a.shape[0] // n
    out = []
    for i in range(n):
        for j in range(n):
            cell = fold_cell(a[i * size : (i + 1) * size, j * size : (j + 1) * size], px_nm, g, b)
            w, th, _ = _window(cell, g, b)
            out.append((w * np.exp(1j * m * th)).sum() / w.sum())
    return np.array(out)


@dataclass(frozen=True)
class Shape:
    """One harmonic of the columns."""

    m: int
    c: np.ndarray
    #: Over the frame's centre.
    size: float
    #: How much the patches agree: |mean c| / mean |c|. Near 1 is the probe; well under it is local.
    coherence: float
    trusted: bool

    @property
    def term(self) -> str:
        return TERM_OF_HARMONIC[self.m]

    def to_dict(self) -> dict:
        return {
            "m": self.m,
            "c": [float(self.c[0]), float(self.c[1])],
            "size": self.size,
            "coherence": self.coherence,
            "trusted": self.trusted,
            "term": self.term,
        }


def read_shape(a: np.ndarray, px_nm: float, lattice: Lattice, *, b: int = 64, n: int = 3) -> dict[int, Shape]:
    """The columns' m = 1, 2, 3 harmonics, each with how uniform it is over the field."""
    out: dict[int, Shape] = {}
    for m in (1, 2, 3):
        c = harmonic(a, px_nm, m, lattice.g, b)
        each = patches(a, px_nm, m, lattice.g, n, b)
        coherence = float(abs(each.mean()) / max(float(np.mean(abs(each))), 1e-12))
        out[m] = Shape(m, c, float(np.hypot(*c)), coherence, trusted(m, lattice.fold))
    return out


@dataclass(frozen=True)
class Fit:
    """A linear response of a shape to a term: c = c0 + M t."""

    c0: np.ndarray
    matrix: np.ndarray
    #: The offset that cancels it, clipped.
    best: np.ndarray
    #: How far the two references, at the same offset, differ.
    drift: float
    #: How far one kick moves c, along each axis.
    effect: tuple[float, float]
    #: Whether both effects stand clear of the drift, by the ratio asked.
    clear: bool

    def to_dict(self) -> dict:
        return {
            "c0": self.c0.tolist(),
            "M": self.matrix.tolist(),
            "best": self.best.tolist(),
            "drift": self.drift,
            "effect": list(self.effect),
            "clear": self.clear,
        }


def fit_response(
    offsets: Sequence[Sequence[float]],
    readings: Sequence[Sequence[float]],
    *,
    kick: float,
    clip: float | None = None,
    min_ratio: float = 2.0,
) -> Fit:
    """The offset that cancels a reading, from looks at 0, +-k, +-k, 0; the first and last are the
    references, which say how far the measure drifts. A fit within that drift is reported as such."""
    t = np.asarray(offsets, dtype=float)
    c = np.asarray(readings, dtype=float)
    x = np.column_stack([np.ones(len(t)), t])
    coef, *_ = np.linalg.lstsq(x, c, rcond=None)
    c0, matrix = coef[0], coef[1:].T
    best = -np.linalg.solve(matrix, c0)
    if clip is not None:
        best = best * min(1.0, clip / max(float(np.hypot(*best)), 1e-30))
    drift = float(np.hypot(*(c[-1] - c[0])))
    effect = (
        float(np.hypot(*(matrix @ np.array([kick, 0.0])))),
        float(np.hypot(*(matrix @ np.array([0.0, kick])))),
    )
    return Fit(c0, matrix, best, drift, effect, min(effect) > min_ratio * drift)


def fft_limit(a: np.ndarray, px_nm: float, lattice: Lattice, *, snr: float = 5.0) -> float | None:
    """The finest spacing (pm) down to which at least half the Friedel pairs of lattice spots stand
    out, in 4 pm bins, every coarser bin too. The power spectrum's noise is heavy-tailed, so a single
    pair passing by chance says nothing."""
    n = a.shape[0]
    f = np.abs(np.fft.fftshift(np.fft.fft2((a - a.mean()) * _hann(a)))) ** 2
    dk = 1.0 / (n * px_nm)
    c = n // 2
    nyquist = 0.5 / px_nm
    ring_y, ring_x = np.mgrid[-10:11, -10:11]
    ring = (np.hypot(ring_x, ring_y) >= 5) & (np.hypot(ring_x, ring_y) <= 10)
    g = lattice.g
    spots: dict[tuple, list[tuple[float, float]]] = {}
    for h in range(-12, 13):
        for k in range(-12, 13):
            if (h, k) == (0, 0):
                continue
            gv = h * g[0] + k * g[1]
            if abs(gv[0]) > 0.97 * nyquist or abs(gv[1]) > 0.97 * nyquist:
                continue
            if 85 < math.degrees(math.atan2(gv[1], gv[0])) % 180 < 95:
                continue
            i0, j0 = round(c + gv[1] / dk), round(c + gv[0] / dk)
            if not (10 <= i0 < n - 10 and 10 <= j0 < n - 10):
                continue
            peak = float(f[i0 - 1 : i0 + 2, j0 - 1 : j0 + 2].max())
            around = f[i0 - 10 : i0 + 11, j0 - 10 : j0 + 11][ring]
            median = float(np.median(around))
            mad = float(np.median(np.abs(around - median))) * 1.4826
            key = tuple(sorted([(h, k), (-h, -k)]))
            spots.setdefault(key, []).append(
                (1e3 / float(np.hypot(*gv)), (peak - median) / max(mad, 1e-12))
            )
    pairs = [(v[0][0], min(s for _, s in v)) for v in spots.values() if len(v) == 2]
    if not pairs:
        return None
    limit = None
    top = max(d for d, _ in pairs)
    hi = math.ceil(top / 4) * 4.0
    while hi > 0:
        lo = hi - 4.0
        inside = [s for d, s in pairs if lo <= d < hi]
        if inside:
            if sum(s >= snr for s in inside) * 2 >= len(inside):
                limit = lo
            else:
                break
        hi = lo
    return limit


__all__ = [
    "TERM_OF_HARMONIC",
    "Fit",
    "Lattice",
    "NoLattice",
    "Shape",
    "align",
    "blur",
    "fft_limit",
    "find_lattice",
    "fit_response",
    "fold_cell",
    "harmonic",
    "high_order_score",
    "lattice_score",
    "patches",
    "peaks_at_spacing",
    "read_shape",
    "refine_lattice",
    "shift_px",
    "trusted",
    "vertex",
]
