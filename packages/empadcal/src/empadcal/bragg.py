"""The detector's angle per pixel from a known crystal's diffracted discs.

In the mean pattern of a scan on a crystal each reflection g adds a copy of the bright-field disc,
of the same radius R, centred at g. Outside the bright-field disc such a copy shows as an arc. For
every trial centre g the score is the mean drop of the log pattern across the circle
``|k - g| = R``, over the part of that circle outside the bright-field disc. Its maxima are the
reflections. The score is flat to about 1.5 px around one, so each centre is then refined on the
arc's own edge. ``|g|`` in pixels against ``wavelength / d`` is the angle per pixel.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Disc, find_disc
from .errors import NoAnswer
from .numeric import bilinear, blur, wavelength_nm

GRID_PX = 0.5


@dataclass(frozen=True)
class Reflection:
    """One diffracted disc's centre, in pixels from the bright-field disc's."""

    gy: float
    gx: float
    #: The arc score above the map's median, in units of the map's spread.
    strength: float

    @property
    def g_px(self) -> float:
        return float(np.hypot(self.gy, self.gx))

    @property
    def direction_deg(self) -> float:
        return float(np.degrees(np.arctan2(self.gy, self.gx)))


def arc_scores(pattern: np.ndarray, disc: Disc, reach_px: float) -> tuple[np.ndarray, np.ndarray]:
    """The score of every trial centre, and the grid (pixels) both of its axes run over."""
    log = np.log(np.maximum(pattern, 1e-6 * pattern.max()))
    angle = np.radians(np.arange(0, 360, 1.5))
    uy, ux = np.sin(angle), np.cos(angle)
    grid = np.arange(-reach_px, reach_px + 0.01, GRID_PX)
    gy, gx = (g[..., None] for g in np.meshgrid(grid, grid, indexing="ij"))
    y, x = gy + disc.radius * uy, gx + disc.radius * ux
    row, col = disc.y + y, disc.x + x
    ok = np.hypot(y, x) > 1.08 * disc.radius
    for at, size in ((row, pattern.shape[0]), (col, pattern.shape[1])):
        ok &= (at > 3) & (at < size - 4)
    drop = (bilinear(log, row - 1.5 * uy, col - 1.5 * ux)
            - bilinear(log, row + 1.5 * uy, col + 1.5 * ux))
    count = ok.sum(-1)
    score = np.where(ok, drop, 0.0).sum(-1) / np.maximum(count, 1)
    far = np.hypot(gy, gx)[..., 0]
    score[(count < 12) | (far < 5.0) | (far > reach_px)] = np.nan
    return score, grid


def _refine(pattern: np.ndarray, disc: Disc, g: np.ndarray) -> np.ndarray:
    """``g`` (y, x) moved so that a circle of the disc's radius fits the arc's steepest fall."""
    angle = np.radians(np.arange(0, 360, 3.0))
    u = np.column_stack([np.sin(angle), np.cos(angle)])
    off = np.arange(-3.5, 3.51, 0.25)
    start = g
    for _ in range(3):
        arc = u[np.hypot(*(g + disc.radius * u).T) > 1.1 * disc.radius]
        y, x = (g[k] + np.outer(arc[:, k], disc.radius + off) for k in (0, 1))
        profile = bilinear(pattern, disc.y + y, disc.x + x)
        whole = np.isfinite(profile).all(1)
        if whole.sum() < 12:
            return start
        fall = profile[whole][:, :-4] - profile[whole][:, 4:]
        edge = off[2:-2][np.argmax(fall, axis=1)]
        near = np.abs(edge - np.median(edge)) < 2.0
        step, *_ = np.linalg.lstsq(arc[whole][near], edge[near], rcond=None)
        g = g + step
    return g if np.hypot(*(g - start)) < 3.0 else start


def find_reflections(
    pattern: np.ndarray, *, reach_px: float = 26.0, most: int = 12
) -> tuple[Disc, list[Reflection]]:
    """The bright-field disc, and the diffracted discs within ``reach_px`` of it, strongest first."""
    disc = find_disc(pattern)
    score, grid = arc_scores(pattern, disc, reach_px)
    if not np.isfinite(score).any():
        raise NoAnswer("no trial disc fits on the detector: the bright-field disc is too large")
    median = float(np.nanmedian(score))
    spread = float(np.nanpercentile(score, 84) - median) or 1.0
    smooth = blur(np.nan_to_num(score, nan=-1.0), 1.0)
    around = np.lib.stride_tricks.sliding_window_view(np.pad(smooth, 3, mode="edge"), (7, 7))
    peak = (smooth == around.max((2, 3))) & (smooth > np.nanpercentile(score, 90))
    found = []
    for i, j in sorted(np.argwhere(peak), key=lambda at: -smooth[tuple(at)])[:most]:
        box = np.s_[max(0, i - 2) : i + 3, max(0, j - 2) : j + 3]
        weight = np.clip(smooth[box] - median, 0, None)
        if not weight.any():
            continue
        gy = float((weight.sum(1) * grid[box[0]]).sum() / weight.sum())
        gx = float((weight.sum(0) * grid[box[1]]).sum() / weight.sum())
        gy, gx = (float(v) for v in _refine(pattern, disc, np.array([gy, gx])))
        found.append(Reflection(gy, gx, float((smooth[i, j] - median) / spread)))
    return disc, found


def mrad_per_px(g_px: float, d_nm: float, ht_kv: float) -> float:
    """The angle per pixel if a reflection ``g_px`` from the centre has the spacing ``d_nm``."""
    return float(wavelength_nm(ht_kv) / d_nm / g_px * 1e3)


def nearest_spacing(g_px: float, d_nm: list[float], ht_kv: float, guess: float) -> float:
    """Which of the spacings ``d_nm`` a reflection is, at a rough angle per pixel ``guess``."""
    seen = wavelength_nm(ht_kv) / (g_px * guess * 1e-3)
    return min(d_nm, key=lambda d: abs(np.log(seen / d)))
