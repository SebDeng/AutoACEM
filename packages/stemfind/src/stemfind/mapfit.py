"""Where a map's pixels are on the stage, from features seen again at high magnification.

The stage position of an overview, its nominal scale and its orientation put a feature within a
micrometre or two. Features found again at high magnification, each with its stage position, give
the affine map itself. What is left is often one shift per group: a group of holes moves together.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .image import NotFound


@dataclass(frozen=True)
class MapFit:
    matrix: np.ndarray  # 3 x 2: [x y 1] @ matrix = stage position, um
    matched: int
    median_um: float  # of the residuals
    worst_um: float

    @property
    def nm_per_px(self) -> float:
        return math.sqrt(abs(np.linalg.det(self.matrix[:2]))) * 1000

    @property
    def turn_deg(self) -> float:
        """The direction of the map's +x on the stage."""
        return math.degrees(math.atan2(self.matrix[0, 1], self.matrix[0, 0]))


def to_stage(points_px: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    p = np.atleast_2d(points_px).astype(float)
    return np.column_stack([p, np.ones(len(p))]) @ matrix


def start_map(centre_px: tuple[float, float], centre_um: tuple[float, float], nm_per_px: float,
              *, y_up: bool, turn_deg: float = 0.0) -> np.ndarray:
    """The nominal map: `centre_px` lies at `centre_um`; `y_up` when stage y grows up the frame."""
    s, t = nm_per_px / 1000, math.radians(turn_deg)
    x = s * np.array([math.cos(t), math.sin(t)])
    y = s * np.array([-math.sin(t), math.cos(t)]) * (-1 if y_up else 1)
    return np.vstack([x, y, np.array(centre_um) - centre_px[0] * x - centre_px[1] * y])


def fit_map(points_px: np.ndarray, seen_um: np.ndarray, start: np.ndarray,
            tolerances_um: tuple[float, ...] = (2.0, 1.2, 0.8)) -> MapFit:
    """An affine map from the features that were seen again.

    Under the current map each feature takes the mean of the sightings within the tolerance, the
    map is fitted again, and the tolerance shrinks. Give it sure sightings only: a false one
    within reach pulls the scale and the turn.
    """
    points, seen = np.asarray(points_px, float), np.asarray(seen_um, float)
    matrix = start
    for tol in tolerances_um:
        near = np.linalg.norm(to_stage(points, matrix)[:, None] - seen[None], axis=2) < tol
        hit = near.any(axis=1)
        if hit.sum() < 4:
            raise NotFound(f"{hit.sum()} features have a sighting within {tol} um: 4 are needed")
        target = (near[hit] @ seen) / near[hit].sum(axis=1)[:, None]
        rows = np.column_stack([points[hit], np.ones(hit.sum())])
        matrix, _, rank, _ = np.linalg.lstsq(rows, target, rcond=None)
        if rank < 3:
            raise NotFound("the features lie on one line: they do not give a map")
    left = np.linalg.norm(rows @ matrix - target, axis=1)
    return MapFit(matrix, int(hit.sum()), float(np.median(left)), float(left.max()))


def group_shift(where_um: np.ndarray, seen_um: np.ndarray, *, tol_um: float = 0.4,
                search_um: float = 2.5) -> tuple[int, np.ndarray]:
    """(features matched, shift): the one shift that lays most of a group on sightings.

    The smaller shift wins a tie. The group moves as one, so a feature is not paired with its
    neighbour. Believe it when it matches at least half the group, and two.
    """
    where, seen = np.asarray(where_um, float), np.asarray(seen_um, float)
    offsets = (seen[None] - where[:, None]).reshape(-1, 2)
    offsets = offsets[np.linalg.norm(offsets, axis=1) < search_um]
    best, shift = (0, 0.0), np.zeros(2)
    for t in offsets:
        d = np.linalg.norm(where[:, None] + t - seen[None], axis=2)
        hit = d.min(axis=1) < tol_um
        score = (int(hit.sum()), -float(np.hypot(*t)))
        if score[0] and (best[0] == 0 or score > best):
            best, shift = score, (seen[d.argmin(axis=1)] - where)[hit].mean(axis=0)
    return best[0], shift
