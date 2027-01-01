"""The projector, SIRT with positivity, the scan for the tilt axis, and the picture shifts.

Axes of a volume: 0 along the tilt axis, 1 along the beam at tilt 0, 2 across the axis. A voxel at
(z, x) from the centre of a slice lands at x cos(tilt) + z sin(tilt), shared between two bins. So a
positive tilt is a right-hand turn about the axis direction, and index 1 grows away from someone who
looks at the pictures with their rows running down.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .arrays import binned, rotated, shifted, vertex


@dataclass(frozen=True)
class _View:
    left: np.ndarray  # per voxel, the lower of its two bins
    part: np.ndarray  # per voxel, the share that goes to the upper one
    order: np.ndarray  # the voxels sorted by `left`
    part_sorted: np.ndarray
    starts: np.ndarray  # where each bin of `bins` starts in that order
    bins: np.ndarray


@dataclass(frozen=True)
class Projector:
    n: int
    inside: np.ndarray  # flat indices of the voxels of a slice that every view sees
    views: list[_View]


def projector(n: int, tilts_deg: Sequence[float]) -> Projector:
    """For slices of n x n voxels and pictures n px across the axis."""
    c = (n - 1) / 2
    z, x = ((v - c).ravel() for v in np.indices((n, n)))
    inside = np.flatnonzero(x * x + z * z <= (c - 0.5) ** 2)
    x, z = x[inside], z[inside]
    views = []
    for t in np.radians(tilts_deg):
        s = x * np.cos(t) + z * np.sin(t) + c
        left = np.floor(s).astype(np.intp)
        part = (s - left).astype(np.float32)
        order = np.argsort(left, kind="stable")
        bins, starts = np.unique(left[order], return_index=True)
        views.append(_View(left, part, order, part[order], starts, bins))
    return Projector(n, inside, views)


def _forward(pr: Projector, f: np.ndarray) -> np.ndarray:
    """(slices, voxels) to (views, slices, n)."""
    out = np.zeros((len(pr.views), f.shape[0], pr.n), np.float32)
    for q, v in zip(out, pr.views, strict=True):
        g = f.take(v.order, axis=1)
        q[:, v.bins] = np.add.reduceat(g, v.starts, axis=1)
        g *= v.part_sorted
        upper = np.add.reduceat(g, v.starts, axis=1)
        q[:, v.bins] -= upper
        q[:, v.bins + 1] += upper
    return out


def _backward(pr: Projector, p: np.ndarray) -> np.ndarray:
    """(views, slices, n) to (slices, voxels): the transpose of `_forward`."""
    out = np.zeros((p.shape[1], len(pr.inside)), np.float32)
    for q, v in zip(p, pr.views, strict=True):
        g = np.diff(q, axis=1).take(v.left, axis=1)
        g *= v.part
        out += g
        out += q.take(v.left, axis=1)
    return out


def sirt(pr: Projector, pictures: np.ndarray, iters: int, positive: bool = True) -> np.ndarray:
    """Pictures (tilts, along the axis, across it) to a volume."""
    def inverse(a: np.ndarray) -> np.ndarray:
        return np.where(a > 1e-6, 1 / np.maximum(a, 1e-6), 0).astype(np.float32)

    b = pictures.astype(np.float32)
    rows = inverse(_forward(pr, np.ones((1, len(pr.inside)), np.float32)))
    cols = inverse(_backward(pr, np.ones((len(pr.views), 1, pr.n), np.float32)))
    f = np.zeros((b.shape[1], len(pr.inside)), np.float32)
    for _ in range(iters):
        f += cols * _backward(pr, rows * (b - _forward(pr, f)))
        if positive:
            np.maximum(f, 0, out=f)
    vol = np.zeros((b.shape[1], pr.n**2), np.float32)
    vol[:, pr.inside] = f
    return vol.reshape(-1, pr.n, pr.n)


def reprojected(pr: Projector, vol: np.ndarray) -> np.ndarray:
    return _forward(pr, vol.reshape(len(vol), -1)[:, pr.inside].astype(np.float32))


def mismatch(pictures: np.ndarray, model: np.ndarray) -> tuple[float, list[float]]:
    """The rms of pictures minus model over the rms of the pictures: all together, and per tilt."""
    off = ((pictures - model) ** 2).sum(axis=(1, 2))
    all_of = (pictures**2).sum(axis=(1, 2))
    per = np.sqrt(off / np.maximum(all_of, 1e-12))
    return float(np.sqrt(off.sum() / all_of.sum())), [float(v) for v in per]


def _turned(pictures: np.ndarray, axis_deg: float) -> np.ndarray:
    """The pictures with the tilt axis brought along their first index."""
    return np.stack([rotated(p, axis_deg - 90.0) for p in pictures])


def axis_scan(
    pictures: np.ndarray, tilts_deg: Sequence[float], step: float = 6.0, iters: int = 25
) -> tuple[float, list[tuple[float, float]]]:
    """(the axis direction of least mismatch, the curve): a small reconstruction at each direction."""
    small = np.stack([binned(p, max(1, pictures.shape[-1] // 64)) for p in pictures])
    pr = projector(small.shape[-1], tilts_deg)

    def at(deg: float) -> tuple[float, float]:
        p = _turned(small, deg)
        return float(deg), mismatch(p, reprojected(pr, sirt(pr, p, iters)))[0]

    curve = [at(d) for d in np.arange(0.0, 180.0, step)]
    best = min(curve, key=lambda q: q[1])[0]
    fine = [at(d) for d in best + step * np.linspace(-1, 1, 9)]
    return min(fine, key=lambda q: q[1])[0] % 180.0, sorted(curve + fine)


def _offset(a: np.ndarray, b: np.ndarray, limit_px: float) -> np.ndarray:
    """The shift (row, column) that puts b on a, within +-limit_px, to a fraction of a px."""
    f = np.fft.fft2(a - a.mean()) * np.conj(np.fft.fft2(b - b.mean()))
    c = np.fft.fftshift(np.fft.ifft2(f).real)
    lim = min(int(limit_px), min(c.shape) // 2 - 1)
    cy, cx = c.shape[0] // 2, c.shape[1] // 2
    w = c[cy - lim : cy + lim + 1, cx - lim : cx + lim + 1]
    iy, ix = np.unravel_index(int(np.argmax(w)), w.shape)
    return np.array([
        k + (vertex(*line[k - 1 : k + 2]) if 0 < k < len(line) - 1 else 0.0) - lim
        for k, line in ((iy, w[:, ix]), (ix, w[iy]))
    ])


@dataclass(frozen=True)
class Volume:
    data: np.ndarray
    axis_deg: float  # from the pictures' x towards their y
    mismatch: float
    mismatch_per_tilt: list[float]
    moved_px: np.ndarray  # (tilts, 2): along and across the axis
    curve: list[tuple[float, float]] = field(default_factory=list)  # of the axis scan, if it ran


def reconstruct(
    pictures: np.ndarray,
    tilts_deg: Sequence[float],
    axis_deg: float | None = None,
    *,
    iters: int = 80,
    rounds: int = 2,
    positive: bool = True,
    limit_px: float = 12.0,
) -> Volume:
    """Centred pictures to a volume; each round shifts them onto its reprojections and repeats it."""
    curve: list[tuple[float, float]] = []
    if axis_deg is None:
        axis_deg, curve = axis_scan(pictures, tilts_deg)
    p = _turned(pictures, axis_deg)
    pr = projector(p.shape[-1], tilts_deg)
    moved = np.zeros((len(p), 2))
    vol = sirt(pr, p, iters, positive)
    for _ in range(rounds):
        model = reprojected(pr, vol)
        by = np.array([_offset(q, a, limit_px) for a, q in zip(p, model, strict=True)])
        by -= by.mean(axis=0)  # the series as a whole stays where it is
        p = np.stack([shifted(a, s) for a, s in zip(p, by, strict=True)])
        moved += by
        vol = sirt(pr, p, iters, positive)
    total, per = mismatch(p, reprojected(pr, vol))
    return Volume(vol, float(axis_deg), total, per, moved, curve)
