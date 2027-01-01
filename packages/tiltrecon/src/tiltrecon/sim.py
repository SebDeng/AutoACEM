"""Synthetic data whose answer is known: a tilt series of a phantom, and a pair of lattice pictures."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .arrays import affine, rotated, shifted, smooth


@dataclass(frozen=True)
class Series:
    shapes: list[np.ndarray]
    details: list[np.ndarray]
    tilts_deg: list[float]
    axis_deg: float
    volume: np.ndarray  # its own centre of mass in the middle


def phantom(n: int) -> np.ndarray:
    """An ellipsoid with lattice planes and a denser satellite; axes along, beam, across."""
    u = n / 64
    y, z, x = np.indices((n, n, n)) - (n - 1) / 2
    body = ((x / 20) ** 2 + (y / 14) ** 2 + (z / 10) ** 2 <= u**2).astype(float)
    body *= 1 + 0.5 * np.cos(2 * np.pi * (x + 0.6 * z) / 5.0)
    return body + 1.5 * ((x + 6 * u) ** 2 + (y - 16 * u) ** 2 + (z + 3 * u) ** 2 <= (3 * u) ** 2)


def series(
    n: int = 48, tilts_deg: Sequence[float] | None = None, axis_deg: float = 17.0, seed: int = 3
) -> Series:
    """The phantom turned voxel by voxel (not with the reconstruction's own projector) and summed.

    The dark field lies on a sloping film with noise, the phase has its slow part spoiled, and every
    picture is off centre by up to 4 px.
    """
    rng = np.random.default_rng(seed)
    body = phantom(n)
    mid = np.full(2, (n - 1) / 2)
    tilts = [float(t) for t in (np.linspace(-70, 70, 15) if tilts_deg is None else tilts_deg)]
    yy, xx = np.indices((n, n))
    shapes, details = [], []
    for t in tilts:
        c, s = np.cos(np.radians(t)), np.sin(np.radians(t))
        m = np.array([[c, s], [-s, c]])
        p = affine(body, m, mid - m @ mid, zero_outside=True).sum(axis=1)
        p = shifted(rotated(p, 90.0 - axis_deg), rng.uniform(-4, 4, 2))
        shapes.append(40.0 * p + 3.0 * xx - yy + 300.0 + rng.normal(0, 8.0, p.shape))
        slow = 0.6 * np.sin(xx / 17.0 + yy / 23.0)
        details.append(0.05 * p + slow + rng.normal(0, 0.02, p.shape))
    where = np.indices(body.shape).reshape(3, -1)
    com = (where * body.ravel()).sum(axis=1) / body.sum()
    return Series(shapes, details, tilts, axis_deg, shifted(body, (n - 1) / 2 - com))


def lattice_pair(
    pixel_a: float = 0.25,
    n: int = 336,
    turn_deg: float = 0.8,
    stretch: float = 0.01,
    shift_px: tuple[float, float] = (7.0, -11.0),
    bump_a: float = 0.6,
    spacing_a: float = 2.35,
    seed: int = 1,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Two (detail, shape) pairs of a twinned disc; the second is shifted, turned from x towards y,
    stretched along y as by drift, and has its lattice pushed by `bump_a` in one place."""
    rng = np.random.default_rng(seed)
    y, x = np.indices((n, n)) - n / 2
    a = 0.2 / pixel_a  # the lengths below are in pixels of 0.2 A

    def scene(turn: float, pull: float, by: tuple[float, float], bump: float):
        yy, xx = (y - by[0]) / (1 + pull), x - by[1]
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        u, v = c * xx + s * yy, c * yy - s * xx
        disc = (np.hypot(u, v) < 150 * a).astype(float)
        k = 2 * np.pi * pixel_a / spacing_a
        hit = np.exp(-((u - 60 * a) ** 2 + (v + 40 * a) ** 2) / (2 * (60 * a) ** 2))
        ub = u + bump / pixel_a * hit
        one = np.cos(k * ub) + np.cos(k * (0.5 * ub + 0.866 * v))
        two = np.cos(k * (0.94 * ub + 0.34 * v)) + np.cos(k * (0.94 * v - 0.34 * ub))
        detail = np.where(v > 0.3 * u, one, two) * disc + 3.0 * smooth(disc, 20 * a)
        return detail + rng.normal(0, 0.3, disc.shape), disc + rng.normal(0, 0.05, disc.shape)

    return scene(0.0, 0.0, (0.0, 0.0), 0.0), scene(turn_deg, stretch, shift_px, bump_a)
