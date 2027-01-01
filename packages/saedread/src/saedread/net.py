"""The 2D net through a pattern's spots, and the Laue circle that says how far off zone it is."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from .errors import NoReading
from .filters import box_median, gaussian
from .spots import Point

TOLERANCE = 0.12  # a spot is on the net within this share of the shortest net vector


@dataclass(frozen=True)
class Net:
    basis: np.ndarray    # two rows (d row, d column) in px: the shortest first, the angle acute
    indexed: np.ndarray  # which of the spots given are on it
    rms_px: float        # how far those are from it

    @property
    def lengths_px(self) -> tuple[float, float]:
        return float(np.hypot(*self.basis[0])), float(np.hypot(*self.basis[1]))

    @property
    def angle_deg(self) -> float:
        a, b = self.lengths_px
        return math.degrees(math.acos(min(1.0, float(self.basis[0] @ self.basis[1]) / (a * b))))

    @property
    def by_chance(self) -> float:
        """The share of randomly placed spots that would be on the net too."""
        area = abs(float(np.linalg.det(self.basis)))
        return math.pi * (TOLERANCE * self.lengths_px[0]) ** 2 / area


def reduce_basis(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The two shortest vectors of the same 2D lattice, at an acute angle (Gauss reduction)."""
    for _ in range(50):
        if b @ b < a @ a:
            a, b = b, a
        m = round(float(a @ b) / float(a @ a))
        if m == 0:
            break
        b = b - m * a
    return np.array([a, -b if a @ b < 0 else b])


def _index(g: np.ndarray, basis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hk = np.round(g @ np.linalg.inv(basis))
    off = np.hypot(*(g - hk @ basis).T)
    near = off < TOLERANCE * np.hypot(*basis.T).min()
    return hk, off, near & (np.abs(hk).sum(axis=1) > 0)


def fit_net(g: np.ndarray, weight: np.ndarray, candidates: int = 14) -> Net:
    """The net that indexes the most weight.

    `g` are the spots from the direct beam (px). Pairs of short, not too weak spots are tried as
    the basis; the best is refined by least squares on the spots it indexes, then reduced.
    """
    if len(g) < 3:
        raise NoReading(f"{len(g)} spots do not make a net")
    short = [i for i in np.argsort(np.hypot(*g.T)) if weight[i] >= np.percentile(weight, 30)]
    share, limit = weight / weight.sum(), float((g ** 2).sum(axis=1).max())
    best, basis, on = -1.0, None, None
    for i, j in itertools.combinations(short[:candidates], 2):
        area = abs(g[i, 0] * g[j, 1] - g[i, 1] * g[j, 0])
        if area < 0.2 * math.hypot(*g[i]) * math.hypot(*g[j]):
            continue
        trial = reduce_basis(g[i], g[j])
        near = _index(g, trial)[2]
        score = float(share[near].sum()) - 0.02 * area / limit  # a tie goes to the finer net
        if score > best:
            best, basis, on = score, trial, near
    if basis is None:
        raise NoReading("the spots lie on one line: no net")
    for _ in range(3):
        if on.sum() < 3:
            break
        refined = np.linalg.lstsq(_index(g, basis)[0][on], g[on], rcond=None)[0]
        if abs(np.linalg.det(refined)) < 1e-6:
            break
        basis = refined
        on = _index(g, basis)[2]
    basis = reduce_basis(*basis)
    _, off, on = _index(g, basis)
    return Net(basis, on, float(np.sqrt(np.mean(off[on] ** 2))) if on.any() else math.nan)


def net_intensities(image: np.ndarray, centre: Point, basis: np.ndarray, r_min_px: float,
                    r_max_px: float, half: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Every point of the net in the frame, lit or dark, and its counts above the local median."""
    a = np.asarray(image, dtype=float)
    above = a - box_median(gaussian(a, 1.0), 15)
    n = math.ceil(r_max_px / abs(np.linalg.det(basis)) * np.hypot(*basis.T).max()) + 1
    h, k = np.mgrid[-n:n + 1, -n:n + 1]
    g = np.stack([h.ravel(), k.ravel()], axis=1) @ basis
    r = np.hypot(*g.T)
    at = np.rint(g + np.array(centre)).astype(int)
    inside = ((at >= half) & (at < np.array(a.shape) - half)).all(axis=1)
    use = inside & (r >= max(r_min_px, 1e-6)) & (r <= r_max_px)
    span = np.arange(-half, half + 1)
    boxes = above[at[use, 0][:, None, None] + span[:, None], at[use, 1][:, None, None] + span]
    return g[use], boxes.sum(axis=(1, 2))


@dataclass(frozen=True)
class LaueCircle:
    centre_px: Point       # from the 000, (d row, d column): the zone axis is there
    radius_px: float       # the same as a length: the mistilt
    band_px: float         # how wide a band around the circle was looked at
    score: float           # the mean brightness on the circle, in standard errors
    score_shuffled: float  # the best score with the intensities shuffled among points of like |g|

    @property
    def found(self) -> bool:
        return self.score > 1.15 * self.score_shuffled

    @property
    def finest_px(self) -> float:
        """About the smallest mistilt told from none: two shortest net vectors (synthetic data)."""
        return 4 * self.band_px


def laue_circle(g: np.ndarray, intensity: np.ndarray, band_px: float, extent_px: float,
                step_px: float, shuffles: int = 20) -> LaueCircle:
    """The circle through the 000 whose band holds the brightest net points.

    The zero-order zone's reflections light up where the Ewald sphere cuts their plane: a circle
    through the 000 centred on the zone axis. The centre is searched on a grid out to `extent_px`,
    coarse then fine. A full circle and an arc both work, and dark points count as evidence.

    On zone there is no circle, yet the best small one still scores well because intensities fall
    with |g|. Shuffling them among points of like |g| keeps that fall, and says what it is worth.
    """
    if len(g) < 6:
        raise NoReading(f"{len(g)} net points are too few for a Laue circle")
    level = (intensity - intensity.mean()) / (intensity.std() + 1e-12)
    rng = np.random.default_rng(0)
    shells = np.array_split(np.argsort(np.hypot(*g.T)), max(1, len(g) // 12))
    null = np.tile(level[:, None], (1, shuffles + 1))
    for shell in shells:
        null[shell, 1:] = rng.permuted(null[shell, 1:], axis=0)

    def scores(centres: np.ndarray, values: np.ndarray) -> np.ndarray:
        out = []
        for c in np.array_split(centres, len(centres) // 2000 + 1):
            reach = np.hypot(g[:, 0] - c[:, :1], g[:, 1] - c[:, 1:])
            on = np.exp(-0.5 * ((reach - np.hypot(*c.T)[:, None]) / band_px) ** 2)
            out.append(on @ values / np.sqrt(on.sum(axis=1) + 1e-9)[:, None])
        return np.concatenate(out)

    best = np.zeros(2)
    shuffled = top = 0.0
    for stage, (reach, step) in enumerate(((extent_px, step_px), (3 * step_px, step_px / 4),
                                           (step_px, step_px / 16))):
        axis = np.arange(-reach, reach + step / 2, step)
        centres = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2) + best
        found = scores(centres, null if stage == 0 else level[:, None])
        if stage == 0:
            shuffled = float(found[:, 1:].max())
        best = centres[int(np.argmax(found[:, 0]))]
        top = float(found[:, 0].max())
    return LaueCircle((float(best[0]), float(best[1])), float(np.hypot(*best)), band_px, top,
                      shuffled)
