"""Carry a point from one frame to another through the holes of a carbon film.

A change of high tension turns the STEM image by an angle nobody knows beforehand, and round holes
correlate at any angle. Their centres do not: each dark region is fitted with a circle, also when
the frame cuts it, and the holes of the two frames are paired by the turn, scale and shift that
lays the most of them on each other.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from .image import Circle, NotFound, filled, fit_circle, gaussian, regions, rim


@dataclass(frozen=True)
class Match:
    turn_deg: float  # from +x towards +y (y down)
    scale: float
    shift: tuple[float, float]
    rms_px: float
    pairs: tuple[tuple[int, int], ...]  # (hole in the old frame, hole in the new one)
    rival_rms_px: float | None  # the best other pairing of as many holes, which puts things elsewhere
    mirror_rms_px: float | None  # the best pairing of as many holes with the old frame mirrored

    @property
    def clear(self) -> bool:
        """Three holes or more, and no other pairing about as good."""
        rival = self.rival_rms_px
        return len(self.pairs) >= 3 and (rival is None or rival > 3 * max(self.rms_px, 1.0))

    def carry(self, x: float, y: float) -> tuple[float, float]:
        """A point of the old frame, in the new frame's pixels."""
        c, s = (self.scale * f(math.radians(self.turn_deg)) for f in (math.cos, math.sin))
        return c * x - s * y + self.shift[0], s * x + c * y + self.shift[1]


def dark_holes(a: np.ndarray, *, min_area: float = 0.003, blur_px: float = 3.0) -> list[Circle]:
    """The dark round regions of a frame. `min_area` is a share of the frame.

    The cut is half way between the darkest 3 % and the 60th percentile, so the holes must cover a
    few per cent of the frame, and the film at least half of it.
    """
    s = gaussian(a, blur_px)
    low, film = np.percentile(s, [3, 60])
    out = []
    for m in regions(s < 0.5 * (low + film), min_area * a.size):
        x, y = rim(filled(m))
        if len(x) >= 50:
            out.append(fit_circle(x, y, a.shape))
    return out


def _similarity(src: np.ndarray, dst: np.ndarray) -> tuple[complex, complex]:
    """Least-squares dst = g * src + t, points as x + iy: turn and scale in g, never a mirror."""
    ms, md = src.mean(), dst.mean()
    g = np.vdot(src - ms, dst - md) / np.vdot(src - ms, src - ms).real
    return complex(g), complex(md - g * ms)


def _pairings(old: np.ndarray, new: np.ndarray, scales: tuple[float, float], tol: float) -> dict:
    """Every pairing that two holes of each frame suggest: {pairs: (rms, g, t)}."""
    found: dict[tuple[tuple[int, int], ...], tuple[float, complex, complex]] = {}
    for i, j in itertools.combinations(range(len(old)), 2):
        for k, m in itertools.permutations(range(len(new)), 2):
            g, t = _similarity(old[[i, j]], new[[k, m]])
            if not scales[0] < abs(g) < scales[1]:
                continue
            for _ in range(2):  # take in the holes that fall on one, then fit again on all of them
                off = np.abs(g * old[:, None] + t - new[None, :])
                near = off.argmin(axis=1)
                pairs = tuple((a, int(b)) for a, b in enumerate(near)
                              if off[a, b] < tol and off[:, b].argmin() == a)
                if len(pairs) < 2:
                    break
                src, dst = (np.array(q) for q in zip(*pairs, strict=True))
                g, t = _similarity(old[src], new[dst])
            if len(pairs) >= 2 and scales[0] < abs(g) < scales[1]:
                rms = math.sqrt(np.mean(np.abs(g * old[src] + t - new[dst]) ** 2))
                found[pairs] = (rms, g, t)
    return found


def match_holes(old: list[Circle], new: list[Circle], *, scales: tuple[float, float] = (0.85, 1.15),
                tol_px: float | None = None) -> Match:
    """The turn, scale and shift that lay the most holes of `old` on holes of `new`.

    `scales` bounds new pixels per old pixel. Two holes belong together within `tol_px`, by default
    a quarter of the holes' median radius.
    """
    if len(old) < 2 or len(new) < 2:
        raise NotFound(f"{len(old)} and {len(new)} holes found: two or more are needed in each")
    a = np.array([complex(c.x, c.y) for c in old])
    b = np.array([complex(c.x, c.y) for c in new])
    tol = tol_px or float(np.median([c.r for c in [*old, *new]])) / 4
    found = _pairings(a, b, scales, tol)
    if not found:
        raise NotFound(f"no pairing of the holes has a scale of {scales[0]} to {scales[1]}")
    pairs = min(found, key=lambda p: (-len(p), found[p][0]))
    rms, g, t = found[pairs]
    # a rival is a pairing of as many holes that would carry the old holes elsewhere
    rivals = [r for p, (r, g2, t2) in found.items()
              if len(p) == len(pairs) and np.abs(g2 * a + t2 - g * a - t).max() > 2 * tol]
    mirrored = [r for p, (r, *_) in _pairings(-a.conj(), b, scales, tol).items()
                if len(p) == len(pairs)]
    return Match(math.degrees(np.angle(g)), abs(g), (t.real, t.imag), rms, pairs,
                 min(rivals, default=None), min(mirrored, default=None))
