"""Crystal habits the particles-on-film world added for its presets (2026-10-15).

Two shapes beyond ``_particles.SHAPES``' first seven, each lying on the support as such
crystals come to rest, with its volume, projected area, reach and largest thickness in
closed form, and its projected thickness at points of its own frame:

- ``rhombic_dodecahedron`` (code 7): the {110} habit of ZIF-8 and other sodalite-type
  frameworks, resting on a {110} face. The solid |x| + |y|, |y| + |z|, |z| + |x| <= 2 s
  (vertices s (+-1, +-1, +-1) and 2 s along the axes, volume 16 s^3) seen along [110]:
  an elongated hexagon, vertices (0, +-2 s) and (+-sqrt2 s, +-s), with thickness
  2 sqrt2 min(s, 2 s - |v| - |u| / sqrt2) (the central rhombus is the full face-to-face
  2 sqrt2 s; the derivation is the module's test).
- ``coffin`` (code 8): the coffin habit of MFI zeolites (ZSM-5) and, with no taper, a
  rectangular slab (cuboids, MAPbI3 platelets): a prism of thickness T over an elongated
  hexagon of length 2 A and width 2 B whose ends taper to a point over c = taper x A
  (half width B min(1, (A - |u|) / c)). Volume 2 B (2 A - c) T.

``shape_params`` turns volumes and the draw's numbers (an aspect, and two shape numbers)
into the (n, 4) parameter rows ``_particles.Shapes`` holds; ``thickness`` evaluates them.
Nothing here holds state.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

RHOMBIC_DODECAHEDRON, COFFIN = 7, 8
#: The habits' names, in code order after ``_particles.SHAPES``' seven.
NAMES = ("rhombic_dodecahedron", "coffin")

_SQRT2 = math.sqrt(2.0)
#: Rhombic dodecahedron of parameter s: volume 16 s^3, projected area 6 sqrt2 s^2 on a
#: {110} face, reach 2 s, largest thickness 2 sqrt2 s.
_RD_V = 16.0
_RD_AREA = 6.0 * _SQRT2
_RD_T = 2.0 * _SQRT2


def shape_params(code: int, vol: np.ndarray, aspect: np.ndarray, a: np.ndarray, b: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """(p (n, 4), reach, projected area, largest thickness) of particles of one habit.

    ``vol`` their volumes (m^3). Rhombic dodecahedron: p[:, 0] = s; ``aspect``, ``a`` and
    ``b`` unused. Coffin: ``aspect`` its length over its width (>= 1), ``a`` its thickness
    over its width (> 0), ``b`` the share of its half length its ends taper over (0..1);
    p = (half width B, thickness T, half length A, taper length c)."""
    v = np.asarray(vol, dtype=np.float64)
    p = np.zeros((v.size, 4))
    if code == RHOMBIC_DODECAHEDRON:
        s = np.cbrt(v / _RD_V)
        p[:, 0] = s
        return p, 2.0 * s, _RD_AREA * s * s, _RD_T * s
    if code != COFFIN:
        raise ValueError(f"no habit of code {code}")
    r = np.maximum(np.asarray(aspect, dtype=np.float64), 1.0)
    f = np.maximum(np.asarray(a, dtype=np.float64), 1e-6)
    k = np.clip(np.asarray(b, dtype=np.float64), 0.0, 0.999)
    # V = T 2 B (2 A - c) with T = 2 B f, A = r B, c = k A: 4 f r (2 - k) B^3
    big_b = np.cbrt(v / (4.0 * f * r * (2.0 - k)))
    big_a = r * big_b
    c = k * big_a
    t = 2.0 * f * big_b
    p[:, 0], p[:, 1], p[:, 2], p[:, 3] = big_b, t, big_a, c
    reach = np.maximum(big_a, np.hypot(big_a - c, big_b))
    return p, reach, 2.0 * big_b * (2.0 * big_a - c), t


def thickness(code: int, p: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Projected thickness (m) at points (u, v) (n, m) of particles of one habit, rows ``p``
    (n, 4) already scaled (a core inside its shell)."""
    if code == RHOMBIC_DODECAHEDRON:
        s = p[:, :1]
        au, av = np.abs(u), np.abs(v)
        t = np.minimum(s, 2.0 * s - av - au / _SQRT2)
        return np.where(au <= _SQRT2 * s, _RD_T * np.maximum(t, 0.0), 0.0)
    if code != COFFIN:
        raise ValueError(f"no habit of code {code}")
    big_b, t, big_a, c = p[:, :1], p[:, 1:2], p[:, 2:3], p[:, 3:4]
    au, av = np.abs(u), np.abs(v)
    lim = big_a - c * av / np.maximum(big_b, 1e-300)
    return np.where((av <= big_b) & (au <= lim), t, 0.0)


def coffin_numbers(spec: Any, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A coffin's aspect, thickness over width and taper from its hashed uniforms ``u``
    (``ParticlesOnFilm.draw_shapes``' columns: 2 the aspect, 3 the thickness, 4 the taper, 7
    whether its ends are square), each log-uniform over the spec's range."""
    def draw(rng: tuple[float, float], col: np.ndarray) -> np.ndarray:
        lo, hi = rng
        return lo * np.exp(col * math.log(hi / lo))

    taper = draw(spec.coffin_taper, u[:, 4])
    taper = np.where(u[:, 7] < spec.coffin_slab_fraction, 0.0, taper)
    return draw(spec.coffin_aspect, u[:, 2]), draw(spec.coffin_flatness, u[:, 3]), taper


def habit_reach(spec: Any) -> float:
    """The farthest a habit the spec draws reaches, in equivalent-sphere diameters (0 when it
    draws none): a rhombic dodecahedron's 2 s; a coffin at its longest and thinnest, square-
    ended or at its largest taper. A coffin's reach max(A, hypot(A - c, B)) at a fixed volume
    falls and then rises with the taper k (B grows as (2 - k)^(-1/3), the corner's distance
    shrinks), so over [0, k_max] it is largest at an end: both ends are evaluated."""
    out = 0.0
    unit = math.pi / 6.0
    if spec.shape_rhombic_dodecahedron > 0.0:
        _, reach, _, _ = shape_params(RHOMBIC_DODECAHEDRON, np.array([unit]), np.ones(1),
                                      np.ones(1), np.zeros(1))  # fmt: skip
        out = max(out, float(reach[0]))
    if spec.shape_coffin > 0.0:
        k = np.array([0.0, min(float(spec.coffin_taper[1]), 0.999)])
        _, reach, _, _ = shape_params(COFFIN, np.full(2, unit), np.full(2, spec.coffin_aspect[1]),
                                      np.full(2, spec.coffin_flatness[0]), k)  # fmt: skip
        out = max(out, float(reach.max()))
    return out


def outline_ring(code: int, p_row: np.ndarray, c: float, s: float, col: float, row: float,
                 pix: float, mirror: float, ia: int, ib: int, ja: int, jb: int) -> np.ndarray:
    """Whether the pixels of the ring one pixel round the window [ia, ib) x [ja, jb) lie in
    a habit (rows ``p_row`` (1, 4), centre (col, row) in pixels, frame turned by (c, s)),
    as the window's inside mask padded by one pixel each way: the outline pixels at a view's
    cut edge are then found as everywhere else (``_particles.shape_entries_clipped`` pads
    the other shapes with their border, which misses an outline running along the cut)."""
    jj = np.arange(ja - 1, jb + 1)
    ii = np.arange(ia - 1, ib + 1)
    ring_j = np.concatenate([jj, jj, np.full(ii.size - 2, ja - 1), np.full(ii.size - 2, jb)])
    ring_i = np.concatenate([np.full(jj.size, ia - 1), np.full(jj.size, ib), ii[1:-1], ii[1:-1]])
    dx = (ring_j + 0.5 - col) * pix
    dy = (ring_i + 0.5 - row) * (mirror * pix)
    u = (c * dx - s * dy)[None, :]
    v = (s * dx + c * dy)[None, :]
    inside = thickness(code, p_row, u, v)[0] > 0.0
    pad = np.zeros((ii.size, jj.size), dtype=bool)
    pad[ring_i - (ia - 1), ring_j - (ja - 1)] = inside
    return pad


__all__ = ["COFFIN", "NAMES", "RHOMBIC_DODECAHEDRON", "coffin_numbers", "habit_reach",
           "outline_ring", "shape_params", "thickness"]  # fmt: skip
