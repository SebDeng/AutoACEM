"""Where a bent crystal diffracts strongly and evenly: a first guess at its on-zone patch."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Disc, find_disc, polar, summed


@dataclass(frozen=True)
class ZoneMap:
    """Per binned scan position: counts, the diffracted fraction, how one-sided it is, the score."""

    counts: np.ndarray
    fraction: np.ndarray
    dipole: np.ndarray
    score: np.ndarray
    disc: Disc


def zone_map(data: np.ndarray, annulus: tuple[float, float] = (1.15, 2.4),
             scan_bin: int = 2) -> ZoneMap:
    """The counts in an annulus outside the disc (in disc radii) and their first azimuthal moment.

    On a zone axis the diffraction is strong and balanced: a high fraction and a low dipole. Off it,
    it is weak or lies on one side of the Laue circle. The score is fraction x (1 - dipole), not a
    number where a position is opaque (under 0.3 of the median counts) or reads as the emptiest
    5 % of the field do.
    """
    b = scan_bin
    if b < 1:
        raise ValueError(f"cannot bin by {b}")
    my, mx = data.shape[0] // b, data.shape[1] // b
    if min(my, mx) < 1:
        raise ValueError(f"a {data.shape[:2]} scan cannot be binned by {b}")
    disc = find_disc(summed(data))
    size = data.shape[2]
    r, phi = polar(data.shape[2:], disc.y, disc.x)
    ring = (r > annulus[0] * disc.radius) & (r < annulus[1] * disc.radius)
    ring[:2] = ring[-2:] = ring[:, :2] = ring[:, -2:] = False
    if not ring.any():
        raise ValueError(f"the annulus {annulus} lies off the detector at radius {disc.radius:.0f}")
    turn = np.exp(1j * phi[ring])
    counts, fraction, dipole = np.zeros((3, my, mx))
    for i in range(my):
        rows = np.asarray(data[i * b:(i + 1) * b, :mx * b], dtype=float)
        rows = np.clip(rows.reshape(b, mx, b, size, size).sum((0, 2)), 0, None)
        outside = rows[:, ring].sum(1)
        counts[i] = rows.sum((1, 2))
        fraction[i] = outside / np.maximum(counts[i], 1e-9)
        dipole[i] = np.abs(rows[:, ring] @ turn) / np.maximum(outside, 1e-9)
    clear = counts > 0.3 * np.median(counts)
    empty = fraction < 1.05 * np.percentile(fraction[clear], 5)
    score = np.where(clear & ~empty, fraction * (1 - dipole), np.nan)
    return ZoneMap(counts, fraction, dipole, score, disc)


def candidates(found: ZoneMap, most: int = 8) -> list[dict]:
    """The best-scoring places, no two within 3 binned positions, as fractions of the field."""
    picked: list[tuple[int, int]] = []
    flat = np.nan_to_num(found.score.ravel(), nan=-1)
    for k in np.argsort(-flat):
        i, j = (int(v) for v in np.unravel_index(k, found.score.shape))
        if flat[k] < 0 or len(picked) == most:
            break
        if all(abs(i - p) + abs(j - q) >= 3 for p, q in picked):
            picked.append((i, j))
    ny, nx = found.score.shape
    return [{"field_row": (i + 0.5) / ny, "field_col": (j + 0.5) / nx,
             "fraction": float(found.fraction[i, j]), "dipole": float(found.dipole[i, j]),
             "score": float(found.score[i, j])} for i, j in picked]
