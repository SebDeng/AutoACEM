"""Where a scan shows crystals: lattice fringes in the defocused bright-field disc.

With the probe out of focus by df the disc is a shadow image of the specimen. Lattice planes of
spacing d draw fringes of period d / (df x angle per pixel) in it; amorphous material draws
isotropic speckle and vacuum only shot noise. So a crystal's disc has isolated peaks in its power
spectrum. The score is the strongest peak over the median of its own ring of equal frequency, which
takes out the noise floor and any isotropic speckle, whatever their level.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from .data import Disc, components, find_disc, polar

#: The disc is binned this many pixels a side before its spectrum, and used to this radius.
BIN, INNER = 2, 0.8
#: The second fringe direction must be at least this far from the first.
APART_DEG = 25.0


@dataclass(frozen=True)
class CrystalMap:
    """Per scan position: the two strongest fringe directions and the counts kept."""

    score: np.ndarray
    period_px: np.ndarray
    angle_deg: np.ndarray
    score2: np.ndarray
    period2_px: np.ndarray
    angle2_deg: np.ndarray
    transmission: np.ndarray
    disc: Disc

    def crystalline(self, smin: float, tmin: float) -> np.ndarray:
        """Where the score and the transmission pass; the outermost positions never do."""
        ok = (self.score >= smin) & (self.transmission >= tmin)
        ok[[0, -1], :] = ok[:, [0, -1]] = False
        return ok


def _box(a: np.ndarray, n: int) -> np.ndarray:
    """The n x n mean over the first two axes, the edges repeated."""
    h = n // 2
    padded = np.pad(a, ((h, h), (h, h)) + ((0, 0),) * (a.ndim - 2), mode="edge")
    out = np.zeros_like(a)
    for i in range(n):
        for j in range(n):
            out += padded[i:i + a.shape[0], j:j + a.shape[1]]
    out /= n * n
    return out


def _vacuum(data: np.ndarray, totals: np.ndarray) -> np.ndarray:
    """The mean pattern of the frames within 3 % of the brightest, or of the brightest 2 %."""
    flat = totals.ravel()
    pick = np.nonzero(flat > 0.97 * np.percentile(flat, 99.5))[0]
    if pick.size < 50:
        pick = np.argsort(flat)[-max(50, flat.size // 50):]
    ref = np.zeros(data.shape[2:])
    for r, c in zip(*np.unravel_index(pick, totals.shape), strict=True):
        ref += data[r, c]
    return ref / pick.size


def crystal_map(data: np.ndarray, period_px: tuple[float, float] = (4.9, 32.0),
                average: int = 3) -> CrystalMap:
    """Score every scan position for lattice fringes with periods in ``period_px`` detector px.

    Each disc is divided by the vacuum's and by its own transmission, tapered and Fourier
    transformed; the power is averaged over ``average`` x ``average`` neighbours, where a crystal
    keeps its peaks' places and noise does not.
    """
    ny, nx, size, _ = data.shape
    m = size // BIN
    totals = np.array([np.asarray(row, dtype=float).sum((1, 2)) for row in data])
    ref = _vacuum(data, totals)
    disc = find_disc(ref)
    if disc.radius < 17:
        raise ValueError(f"a disc of radius {disc.radius:.0f} px is too small to hold fringes")

    def binned(a: np.ndarray) -> np.ndarray:
        return a.reshape(-1, m, BIN, m, BIN).sum((2, 4))

    offset = (BIN - 1) / 2
    r, _ = polar((m, m), (disc.y - offset) / BIN, (disc.x - offset) / BIN)
    rim = INNER * disc.radius / BIN
    taper = 0.5 - 0.5 * np.cos(np.pi * np.clip((rim - r) / (0.25 * rim), 0, 1))
    mask = taper > 0
    flat = binned(ref)[0]

    qy, qx = np.meshgrid(np.fft.fftfreq(m) * m, np.fft.rfftfreq(m) * m, indexing="ij")
    q = np.hypot(qy, qx)
    ring = np.rint(q).astype(int)
    low, high = int(np.ceil(size / period_px[1])), int(size / period_px[0])
    use = (ring >= low) & (ring <= high) & ~((qx == 0) & (qy < 0))
    if not use.any():
        raise ValueError(f"no frequency between periods {period_px} px")
    order = np.argsort(ring[use], kind="stable")
    iy, ix = (v[order] for v in np.nonzero(use))
    ring, q = ring[iy, ix], q[iy, ix]
    angle = np.degrees(np.arctan2(qy[iy, ix], qx[iy, ix])) % 180

    power = np.empty((ny, nx, iy.size), np.float32)
    for i, row in enumerate(data):
        f = binned(np.asarray(row, dtype=float))
        kept = np.maximum((f * mask).sum((1, 2)) / (flat * mask).sum(), 1e-3)
        g = np.where(mask, f / (flat * kept[:, None, None] + 1e-6) - 1, 0.0)
        g -= ((g * taper).sum((1, 2)) / taper.sum())[:, None, None]
        power[i] = np.abs(np.fft.rfft2(g * taper)[:, iy, ix]) ** 2
    power = _box(power, average)
    edges = np.flatnonzero(np.r_[True, np.diff(ring) > 0, True])
    for a, b in pairwise(edges):
        floor = np.median(power[..., a:b], axis=-1, keepdims=True)
        power[..., a:b] /= np.maximum(floor, 1e-12)

    first = power.argmax(-1)
    score = power.max(-1)
    for row, at in zip(power, angle[first], strict=True):
        row[np.abs((angle - at[:, None] + 90) % 180 - 90) < APART_DEG] = 0
    second = power.argmax(-1)
    vacuum = ref.sum()
    return CrystalMap(
        score=score, period_px=size / q[first], angle_deg=angle[first],
        score2=power.max(-1), period2_px=size / q[second], angle2_deg=angle[second],
        transmission=_box(totals, 3) / vacuum, disc=disc)


def crystal_regions(found: CrystalMap, smin: float = 4.0, tmin: float = 0.25,
                    min_positions: int = 2) -> list[dict]:
    """The connected crystalline regions, strongest first, with the fringes at each one's best spot.

    ``two_directions`` counts the positions whose second direction also passes ``smin``: a crystal on
    a zone axis shows two or more at once, a systematic row one. ``tmin`` near 0.9 keeps thin
    places only.
    """
    out = []
    for c in components(found.crystalline(smin, tmin)):
        if len(c) < min_positions:
            continue
        at = c[:, 0], c[:, 1]
        best = tuple(int(v) for v in c[found.score[at].argmax()])
        two = found.score2[at] >= smin
        region = {
            "row": float(c[:, 0].mean()), "col": float(c[:, 1].mean()), "positions": len(c),
            "best": best, "score_max": float(found.score[best]),
            "score_median": float(np.median(found.score[at])),
            "transmission_median": float(np.median(found.transmission[at])),
            "period_px": float(found.period_px[best]), "angle_deg": float(found.angle_deg[best]),
            "two_directions": int(two.sum()), "pair_deg": None}
        if two.any():
            pairs = np.stack([found.angle_deg[at][two], found.angle2_deg[at][two]])
            pairs = np.sort(np.round(pairs / 5) * 5 % 180, axis=0)
            kinds, count = np.unique(pairs, axis=1, return_counts=True)
            region["pair_deg"] = tuple(float(v) for v in kinds[:, count.argmax()])
        out.append(region)
    return sorted(out, key=lambda region: -region["score_max"])
