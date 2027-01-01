"""Where the zone is from here, from readings at several places: all pure.

On a bent lamella each spot has its own pole, so position and the pole's two tilt components form a map. On
one STO lamella it was invertible, with gradients of 4.1 and 2.2 deg/um from nine readings. Its extrapolated
zero lay 100 to 150 nm from the patch the symmetry scan found: the on-zone spot is the bend centre, not
luck. A 278 nm park test on the same lamella gave 5 to 9 deg/um, so the map is not fully linear.

The walk: two test moves give the slopes, then damped Newton steps toward pole = 0, the slopes updated from
each step (Broyden). Close in, the fan has no point to aim at, and a band through the centre can read as a
pole there at four-fold 0.33. So a walk arrives by the four-fold score, and a small pole only ends
the steps. The last stretch is a grid of looks scored by four-fold symmetry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_DEG_PER_UM = 180.0 / math.pi  # 1 mrad/nm is 1000 mrad per um


@dataclass(frozen=True)
class BendMap:
    """pole(position) = jacobian x position + offset, by least squares over the readings."""

    n: int
    jacobian_mrad_per_nm: tuple[tuple[float, float], tuple[float, float]]
    gradients_deg_per_um: tuple[float, float]
    rms_mrad: float
    #: Where the fit says the pole reaches the disc centre, in the positions' frame; an extrapolation.
    zero_nm: tuple[float, float] | None


def fit_bend(positions_nm: np.ndarray, poles_mrad: np.ndarray) -> BendMap | None:
    """The map from readings, or ``None`` until three places that are not in a line give one."""
    p, q = np.asarray(positions_nm, dtype=float), np.asarray(poles_mrad, dtype=float)
    if len(p) < 3 or np.linalg.matrix_rank(p - p.mean(axis=0), tol=1.0) < 2:
        return None
    design = np.column_stack([p, np.ones(len(p))])
    coefficients, *_ = np.linalg.lstsq(design, q, rcond=None)
    jacobian, offset = coefficients[:2].T, coefficients[2]
    singular = np.linalg.svd(jacobian, compute_uv=False)
    rms = float(np.sqrt(np.mean(np.sum((design @ coefficients - q) ** 2, axis=1))))
    zero = None
    if singular[1] > 1e-9:
        z = np.linalg.solve(jacobian, -offset)
        zero = (float(z[0]), float(z[1]))
    return BendMap(
        n=len(p),
        jacobian_mrad_per_nm=(
            (float(jacobian[0, 0]), float(jacobian[0, 1])),
            (float(jacobian[1, 0]), float(jacobian[1, 1])),
        ),
        gradients_deg_per_um=(float(singular[0] * _DEG_PER_UM), float(singular[1] * _DEG_PER_UM)),
        rms_mrad=rms,
        zero_nm=zero,
    )


def newton_step(
    jacobian: np.ndarray, pole_mrad: np.ndarray, fraction: float, max_step_nm: float
) -> np.ndarray:
    """The next move of the probe, nm: a damped step toward pole = 0, under the cap."""
    step = -fraction * np.linalg.solve(jacobian, pole_mrad)
    return step * min(1.0, max_step_nm / float(np.hypot(*step)))


def broyden(jacobian: np.ndarray, step_nm: np.ndarray, pole_change: np.ndarray) -> np.ndarray:
    """The slopes updated from one step."""
    return jacobian + np.outer(pole_change - jacobian @ step_nm, step_nm) / float(step_nm @ step_nm)


@dataclass(frozen=True)
class Cell:
    """One look of a grid: ``(i, j)`` steps from where the scan began, along the park's x and y."""

    i: int
    j: int
    s90: float
    s180: float = 0.0


@dataclass(frozen=True)
class Target:
    """A place to bring to the field's centre: in the patch, off every look."""

    x_nm: float
    y_nm: float
    how: str
    mean_s90: float
    nearest_look_nm: float


def neighbours(i: int, j: int) -> list[tuple[int, int]]:
    """The eight cells around one, in the order a scan looks at them."""
    return [(i + a, j + b) for b in (-1, 0, 1) for a in (-1, 0, 1) if (a, b) != (0, 0)]


def best_cell(cells: dict[tuple[int, int], Cell]) -> Cell:
    return max(cells.values(), key=lambda c: c.s90)


def patch(cells: dict[tuple[int, int], Cell], s90_min: float) -> list[Cell]:
    """The cells on the zone, joined to the best one side by side."""
    best = best_cell(cells)
    if best.s90 < s90_min:
        return []
    seen, todo = set(), [(best.i, best.j)]
    while todo:
        key = todo.pop()
        if key in seen or key not in cells or cells[key].s90 < s90_min:
            continue
        seen.add(key)
        i, j = key
        todo.extend([(i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)])
    return [cells[k] for k in sorted(seen)]


def _square_target(cells: dict[tuple[int, int], Cell], s90_min: float) -> tuple[float, float, float] | None:
    best: tuple[float, float, float] | None = None
    for i, j in cells:
        corners = [(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)]
        if all(k in cells and cells[k].s90 >= s90_min for k in corners):
            mean = sum(cells[k].s90 for k in corners) / 4.0
            if best is None or mean > best[2]:
                best = (i + 0.5, j + 0.5, mean)
    return best


def has_fresh_square(cells: dict[tuple[int, int], Cell], s90_min: float) -> bool:
    """Whether four looks in a square are all on the zone: its middle is a place no look has touched."""
    return _square_target(cells, s90_min) is not None


def choose_target(
    cells: dict[tuple[int, int], Cell],
    *,
    origin_nm: np.ndarray,
    step_nm: float,
    s90_min: float,
    looks_nm: list[np.ndarray],
) -> Target | None:
    """The place to image: on the zone and off the burns, or ``None`` if nothing was on the zone.

    A parked look burns its spot, and a field centred on the best look has that burn at its centre. So the
    target is the middle of the best square of on-zone looks; failing that, the middle of two neighbours; failing
    that, the best look, and it says so.
    """
    square = _square_target(cells, s90_min)
    if square is not None:
        i, j, mean = square
        how = "the middle of four on-zone looks"
    else:
        pair: tuple[float, float, float] | None = None
        for (a, b), cell in cells.items():
            for key in ((a + 1, b), (a, b + 1)):
                if key in cells and min(cell.s90, cells[key].s90) >= s90_min:
                    mean = (cell.s90 + cells[key].s90) / 2.0
                    if pair is None or mean > pair[2]:
                        pair = ((a + key[0]) / 2.0, (b + key[1]) / 2.0, mean)
        if pair is not None:
            i, j, mean = pair
            how = "the middle of two on-zone looks"
        else:
            top = best_cell(cells)
            if top.s90 < s90_min:
                return None
            i, j, mean = float(top.i), float(top.j), top.s90
            how = "the best look itself, so its burn is at the target: only one look was on the zone"
    x, y = origin_nm + np.array([i, j]) * step_nm
    nearest = min(math.hypot(p[0] - x, p[1] - y) for p in looks_nm)
    return Target(float(x), float(y), how, float(mean), float(nearest))


__all__ = [
    "BendMap",
    "Cell",
    "Target",
    "best_cell",
    "broyden",
    "choose_target",
    "fit_bend",
    "has_fresh_square",
    "neighbours",
    "newton_step",
    "patch",
]
