"""Which zone of a known cell makes a measured net: by the whole net, or by two of its reflections.

Scale is measured d over the cell's d: 1 when the camera constant used for the measured d is right.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass

import numpy as np

_CONDITION = re.compile(r"([h0])([k0])([l0]):([+-]?[hkl](?:[+-][hkl])*)=([2346])n")


@dataclass(frozen=True)
class Cell:
    """A unit cell (A, deg) and its reflection conditions.

    A condition reads as in the International Tables: "h0l:h+l=2n" says that the reflections h0l
    are present only for even h + l, and "hkl:h+k+l=2n" is a body-centred cell.
    """

    a: float
    b: float
    c: float
    alpha: float = 90.0
    beta: float = 90.0
    gamma: float = 90.0
    conditions: tuple[str, ...] = ()

    def reciprocal(self) -> np.ndarray:
        """Rows a*, b*, c* (1/A, without 2 pi): g = (h, k, l) @ reciprocal()."""
        ca, cb, cg = (math.cos(math.radians(x)) for x in (self.alpha, self.beta, self.gamma))
        sg = math.sin(math.radians(self.gamma))
        cy = (ca - cb * cg) / sg
        height = 1 - cb ** 2 - cy ** 2
        if min(self.a, self.b, self.c, height) <= 0:
            raise ValueError("these lengths and angles do not make a cell")
        direct = np.array([[self.a, 0, 0], [self.b * cg, self.b * sg, 0],
                           [self.c * cb, self.c * cy, self.c * math.sqrt(height)]])
        return np.linalg.inv(direct).T

    def allowed(self, hkl: np.ndarray) -> np.ndarray:
        """Which rows of `hkl` the conditions let through."""
        ok = np.ones(len(hkl), dtype=bool)
        for text in self.conditions:
            m = _CONDITION.fullmatch(text.replace(" ", ""))
            if m is None:
                raise ValueError(f"cannot read the condition {text!r}: write it as h0l:h+l=2n")
            zero = [i for i in range(3) if m[i + 1] == "0"]
            total = sum((-1 if sign == "-" else 1) * hkl[:, "hkl".index(index)]
                        for sign, index in re.findall(r"([+-]?)([hkl])", m[4]))
            ok &= (hkl[:, zero] != 0).any(axis=1) | (total % int(m[5]) == 0)
        return ok

    def reflections(self, reach: tuple[int, int, int]) -> np.ndarray:
        """Every allowed (h, k, l) but 000 with the indices within `reach`."""
        hkl = np.stack(np.meshgrid(*(np.arange(-n, n + 1) for n in reach), indexing="ij"),
                       axis=-1).reshape(-1, 3)
        hkl = hkl[hkl.any(axis=1)]
        return hkl[self.allowed(hkl)]


@dataclass(frozen=True)
class ZoneMatch:
    zone: tuple[int, int, int]
    hkl: tuple[tuple[int, ...], tuple[int, ...]]  # the two shortest reflections of the zone
    d_a: tuple[float, float]                      # their spacings in the cell
    angle_deg: float                              # the acute angle between their rows
    ratio_error: float                            # of d1/d2, as a share
    angle_error_deg: float
    scale: float
    fits: bool


def _zones(most: int) -> list[tuple[int, int, int]]:
    every = itertools.product(range(-most, most + 1), repeat=3)
    return [z for z in every if z > (0, 0, 0) and math.gcd(*z) == 1]


def _shortest_two(hkl: np.ndarray, g: np.ndarray) -> tuple[int, int] | None:
    """The rows of the shortest reflection and of the shortest one not along it."""
    if len(g) < 2:
        return None
    order = np.argsort(np.linalg.norm(g, axis=1), kind="stable")
    along = (np.cross(hkl[order[0]], hkl[order]) == 0).all(axis=1)
    return None if along.all() else (int(order[0]), int(order[np.argmin(along)]))


def match_zones(cell: Cell, d1: float, d2: float, angle_deg: float, *, max_index: int = 4,
                ratio_tol: float = 0.06, angle_tol_deg: float = 4.0,
                scale_tol: float | None = None) -> list[ZoneMatch]:
    """Every zone [uvw] up to `max_index`, the best first, against a reduced net.

    The net is its two longest spacings that are not along one row, and the angle between the rows
    (either of the two that add up to 180 deg). The ratio and the angle do not depend on the camera
    constant; `scale_tol` also asks that the scale be within that share of 1.
    """
    d1, d2 = max(d1, d2), min(d1, d2)
    angle_deg = min(angle_deg % 180, -angle_deg % 180)
    hkl = cell.reflections((2 * max_index + 4,) * 3)
    g = hkl @ cell.reciprocal()
    ranked = []
    for zone in _zones(max_index):
        mine = hkl @ np.array(zone) == 0
        pair = _shortest_two(hkl[mine], g[mine])
        if pair is None:
            continue
        one, two = (g[mine][i] for i in pair)
        n1, n2 = float(np.linalg.norm(one)), float(np.linalg.norm(two))
        angle = math.degrees(math.acos(min(1.0, abs(float(one @ two)) / (n1 * n2))))
        ratio_error = abs((n2 / n1) / (d1 / d2) - 1)
        angle_error = abs(angle - angle_deg)
        scale = d1 * n1
        fits = (ratio_error <= ratio_tol and angle_error <= angle_tol_deg
                and (scale_tol is None or abs(scale - 1) <= scale_tol))
        score = ratio_error / ratio_tol + angle_error / angle_tol_deg
        if scale_tol is not None:
            score += abs(scale - 1) / scale_tol
        ranked.append((score, ZoneMatch(
            zone, tuple(tuple(int(x) for x in hkl[mine][i]) for i in pair), (1 / n1, 1 / n2),
            angle, ratio_error, angle_error, scale, fits)))
    return [m for _, m in sorted(ranked, key=lambda r: r[0])]


@dataclass(frozen=True)
class PairMatch:
    a: tuple[int, int, int]
    b: tuple[int, int, int]
    zone: tuple[int, int, int]
    scale: float
    angle_deg: float


def match_pairs(cell: Cell, d_a: float, d_b: float, angle_deg: float, *,
                scale: tuple[float, float] = (0.93, 1.07), tol: float = 0.03,
                angle_tol_deg: float = 3.0,
                checks: tuple[tuple[float, int, int], ...] = ()) -> list[PairMatch]:
    """Every pair of allowed reflections (A, B) with these spacings at this angle, at one scale.

    `match_zones` compares the shortest vectors, so it fails when the zone has weak reflections at
    larger d than any that were seen; here the cell's net may be finer than the one seen. The angle
    is between the two spots, 0 to 180 deg. Each check (d, i, j) asks for an allowed reflection
    i A + j B with that spacing. One of each pair and its Friedel mate is returned.
    """
    recip = cell.reciprocal()
    longest = scale[1] * (1 + tol) / min(d_a, d_b)
    lengths = (cell.a, cell.b, cell.c)
    hkl = cell.reflections(tuple(math.ceil(x * longest) for x in lengths))
    g = hkl @ recip
    size = np.linalg.norm(g, axis=1)
    out = []
    for i in np.flatnonzero((d_a * size >= scale[0]) & (d_a * size <= scale[1])):
        s = d_a * size[i]
        near = np.flatnonzero(np.abs(d_b * size / s - 1) <= tol)
        cosine = np.clip(g[near] @ g[i] / (size[near] * size[i]), -1, 1)
        angle = np.degrees(np.arccos(cosine))
        keep = np.abs(angle - angle_deg) <= angle_tol_deg
        for j, at in zip(near[keep], angle[keep], strict=True):
            if tuple(hkl[i]) > (0, 0, 0) and _passes(cell, recip, hkl[i], hkl[j], s, checks, tol):
                z = np.cross(hkl[i], hkl[j])
                if not z.any():
                    continue
                z = z // math.gcd(*(int(x) for x in z))
                z = z if tuple(z) > (0, 0, 0) else -z
                out.append(PairMatch(*(tuple(int(x) for x in v) for v in (hkl[i], hkl[j], z)),
                                     float(s), float(at)))
    return sorted(out, key=lambda p: abs(p.scale - 1))


def _passes(cell: Cell, recip: np.ndarray, a: np.ndarray, b: np.ndarray, scale: float,
            checks: tuple[tuple[float, int, int], ...], tol: float) -> bool:
    for d, i, j in checks:
        third = i * a + j * b
        if not third.any() or not cell.allowed(third[None])[0]:
            return False
        if abs(d * float(np.linalg.norm(third @ recip)) / scale - 1) > tol:
            return False
    return True
