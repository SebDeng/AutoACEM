"""Rounded cell networks: lacey nets and the void network of island films.

The films world's own lacey net (``texture.cell_network``) runs its strands along the
bisectors of a Voronoi tessellation: straight strands and polygonal openings. Real lacey
carbon has ROUNDED openings and thick
junctions, and an island metal film (Substratek gold) rounded islands between void
channels that widen where three meet. Both follow from one rule: a point lies on the net
when its nearest seed is not much nearer than its second nearest, ``r1 / r2 > k``. On the
segment between two seeds that is a band about the bisector; along it the band widens
(it is bounded by an Apollonius circle), so strands thicken towards the junctions and
the openings round off.

How it is drawn, and why:

- Seeds: one per cell of a world lattice of pitch ``cell_m``, jittered over its cell
  (``texture``'s tables, so a view and a point query agree), with a key of its own.
- Width: the band's half width at an edge's middle is ``w / 2`` with ``w`` from a smooth
  log-normal field (one value-noise octave of the cell's period, +-2 sd spanning
  ``width_lo_m`` .. ``width_hi_m`` at a typical edge), so strands that meet at a junction
  agree there. For the pair of seeds 2 h apart round a pixel, ``a = w / cell``, and at
  distance t along the edge from its middle the band's half width is
  ``hw(t) = a h + R - sqrt(R^2 - t^2)``, ``R = h (1 - a^2) / (2 a)`` (the circle
  ``r1 = k r2`` with ``k = (1 - a) / (1 + a)``; beyond ``t = R`` the whole line is net).
- Area averaging: a pixel's coverage is the box filter of the band [-hw, hw] about the
  bisector across the pixel (``texture.cell_network``'s rule): a strand narrower than a
  pixel keeps its area. Near a junction a pixel also holds part of the other strands,
  which the one band misses: at 4 pixels a cell the net loses 5 % of its area, at 12
  none. So below ``_REF_PX`` pixels a cell the coverage is scaled by the net's measured
  loss at that pixel size (``_calibration``: the same patch at several pixel sizes).
  Cells under ``MIN_CELL_PX`` pixels are not drawn: every pixel gets the net's mean
  coverage, measured once on a resolved patch (a fixed seed; the mean depends only on
  the widths over the cell, the share of edges kept and of cells filled, quantised to
  0.5 %), so the mass does not change with the pixel size.
- Edges: each pair of seeds carries a strand with probability ``keep`` (a missing one
  merges two openings); each cell is filled with film with probability ``filled``
  (lacey carbon's film-filled cells, template 145).
- Cells: a pixel's cell is its nearest seed's absolute index (``cell key``), for
  per-cell draws (a graphene sheet missing from a whole lacey opening, a grain's
  thickness).

API: ``Net`` (frozen parameters), ``coverage(grid, net)`` -> (flat float32 coverage,
flat int64 cell keys or None when unresolved), ``on_net(net, x, y)`` -> (bool, int64 cell
keys) at world points, ``mean_coverage(net)``, ``cell_uniform(keys, salt)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from .. import texture
from ..types import Grid

#: Cells under this many pixels are drawn as the net's mean coverage.
MIN_CELL_PX = 3.0
_SALT = 0x1ACE5
_WIDTH_SALT = 0x51DF
_FILL_SALT = 0x5
#: Mean coverage: measured on this many cells a side, this many pixels a cell (the
#: reference: from it the box filter keeps the area).
_MEAN_CELLS = 40
_MEAN_PX = 12
_REF_PX = 12.0
#: Pixels a cell the box filter's loss is measured at (on ``_CAL_CELLS`` cells a side).
_CAL_PX = (3.0, 4.0, 6.0, 8.0, 12.0)
_CAL_CELLS = 24
#: The mean's parameters are quantised to this relative step (its cache key).
_MEAN_STEP = 0.005
#: A band's half width beyond its Apollonius circle (the whole line is net), lattice units.
_WIDE = 1e3


@dataclass(frozen=True)
class Net:
    """One net: the world key it draws from (31-bit), its cell (metres), the strand width
    at a typical edge's middle (lo, hi: +-2 sd of the width field, metres), the share of
    edges that carry a strand and the share of cells filled with film."""

    seed: int
    cell_m: float
    width_lo_m: float
    width_hi_m: float
    keep: float = 1.0
    filled: float = 0.0

    @property
    def key(self) -> int:
        return texture._lattice_key(self.seed, self.cell_m, _SALT)


def _width_field(net: Net, noise: np.ndarray) -> np.ndarray:
    """``a = w / cell`` from the unit-variance noise (clipped to keep the band finite)."""
    lo, hi = net.width_lo_m, net.width_hi_m
    med = math.sqrt(lo * hi)
    spread = math.log(hi / lo) / 4.0 if hi > lo else 0.0
    w = np.exp(noise * np.float32(spread)) * np.float32(med / net.cell_m)
    return np.clip(w, np.float32(1e-4), np.float32(0.9))


def _half_width(h: Any, a: Any, t2: Any) -> Any:
    """The band's half width at distance sqrt(t2) along an edge of half length h (lattice
    units): ``a h + R - sqrt(R^2 - t^2)`` within the Apollonius circle, wide beyond."""
    big_r = h * (1.0 - a * a) / (2.0 * a)
    rest = big_r * big_r - t2
    inside = rest > 0.0
    hw = a * h + big_r - np.sqrt(np.maximum(rest, 0.0))
    return np.where(inside, hw, _WIDE)


def coverage(g: Grid, net: Net) -> tuple[np.ndarray, np.ndarray | None]:
    """The net's coverage of every pixel (flat float32, 0..1) and each pixel's cell key
    (flat int64; None when the cells are under ``MIN_CELL_PX`` pixels: the mean)."""
    n = g.nx * g.ny
    if net.cell_m < MIN_CELL_PX * g.pixel_m:
        return np.full(n, mean_coverage(net), dtype=np.float32), None
    cov, ka = _raw_coverage(g, net)
    ppc = net.cell_m / g.pixel_m
    if ppc < _REF_PX:
        ratios = _stats(*_qkey(net))[1]
        f = float(np.interp(math.log(ppc), np.log(_CAL_PX), ratios))
        cov = np.minimum(cov * np.float32(f), np.float32(1.0))
    return cov, ka


def _raw_coverage(g: Grid, net: Net) -> tuple[np.ndarray, np.ndarray]:
    """``coverage`` before the junction correction."""
    key = net.key
    frame = texture._Frame(g, net.cell_m, key, lo=1.0)
    tx, ty = texture._network_tables(frame, key)
    x, y = frame.local()
    x, y = (np.ascontiguousarray(v, dtype=np.float32) for v in np.broadcast_arrays(x, y))
    d1, d2, n1, n2, cx, cy = texture._two_nearest_cells(x, y, tx, ty, frame.nbx)
    del x, y
    d1, d2, n1, n2 = d1.ravel(), d2.ravel(), n1.ravel(), n2.ravel()
    cx, cy = cx.ravel(), cy.ravel()
    nb = frame.nbx
    txr, tyr = tx.ravel(), ty.ravel()
    # the seeds' cells: the point's own plus their neighbour offsets
    # (small integers in place of divisions of the table indices; the same values)
    n1, n2 = n1.astype(np.intp), n2.astype(np.intp)
    dx1, dy1 = texture._NEIGHBOUR_DX[n1], texture._NEIGHBOUR_DY[n1]
    dx2, dy2 = texture._NEIGHBOUR_DX[n2], texture._NEIGHBOUR_DY[n2]
    k0 = cy * nb + cx
    i1 = k0 + dy1 * nb + dx1
    i2 = k0 + dy2 * nb + dx2
    sx = (dx1 - dx2).astype(np.float32) + (txr[i1] - txr[i2])
    sy = (dy1 - dy2).astype(np.float32) + (tyr[i1] - tyr[i2])
    sep = np.sqrt(sx * sx + sy * sy)
    del sx, sy
    h = np.float32(0.5) * sep
    e = (d2 - d1) / (np.float32(2.0) * np.maximum(sep, np.float32(1e-6)))
    t2 = d1 - (h - e) ** 2
    np.maximum(t2, np.float32(0.0), out=t2)
    noise = texture._octave(g, net.seed ^ _WIDTH_SALT, net.cell_m, 1.0).ravel()
    a = _width_field(net, noise)
    hw = _half_width(h, a, t2).astype(np.float32)
    scale = np.float32(net.cell_m / g.pixel_m)
    e *= scale
    hw *= scale
    ix1 = cx + dx1 + frame.bx
    iy1 = cy + dy1 + frame.by
    ix2 = cx + dx2 + frame.bx
    iy2 = cy + dy2 + frame.by
    ka = iy1 * np.int64(1 << 32) + ix1
    if net.keep < 1.0:
        kb = iy2 * np.int64(1 << 32) + ix2
        _, u_b = texture._pair_uniforms(ka, kb, key ^ 0x3)
        hw[u_b >= np.float32(net.keep)] = 0.0
    # box filter of the band [-hw, hw] about the bisector across the pixel
    hi = np.minimum(e + np.float32(0.5), hw)
    lo = np.maximum(e - np.float32(0.5), -hw)
    cov = hi - lo
    np.clip(cov, 0.0, 1.0, out=cov)
    if net.filled > 0.0:
        f1 = texture._hash01_f32(ix1, iy1, key ^ _FILL_SALT) < np.float32(net.filled)
        f2 = texture._hash01_f32(ix2, iy2, key ^ _FILL_SALT) < np.float32(net.filled)
        own = np.clip(np.float32(0.5) + e, 0.0, 1.0)  # the share of the pixel on i1's side
        cov = np.maximum(cov, np.where(f1, own, np.float32(0.0)))
        cov = np.maximum(cov, np.where(f2, np.float32(1.0) - own, np.float32(0.0)))
    return cov.astype(np.float32, copy=False), ka


def _noise_at(seed: int, period_m: float, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``texture._octave``'s value noise (unit variance) at world points (float64)."""
    key = texture._lattice_key(seed, period_m, 0x0C7A7E)
    gx = x / period_m + texture._unit(key, 1)
    gy = y / period_m + texture._unit(key, 2)
    ix = np.floor(gx).astype(np.int64)
    iy = np.floor(gy).astype(np.int64)
    fx, fy = gx - ix, gy - iy
    sx = fx * fx * (3.0 - 2.0 * fx)
    sy = fy * fy * (3.0 - 2.0 * fy)
    h00 = texture._hash01_f32(ix, iy, key).astype(np.float64)
    h10 = texture._hash01_f32(ix + 1, iy, key).astype(np.float64)
    h01 = texture._hash01_f32(ix, iy + 1, key).astype(np.float64)
    h11 = texture._hash01_f32(ix + 1, iy + 1, key).astype(np.float64)
    low = h00 + sx * (h10 - h00)
    high = h01 + sx * (h11 - h01)
    return (low + sy * (high - low) - 0.5) * texture._NODE_SCALE


def on_net(net: Net, x_m: Any, y_m: Any) -> tuple[np.ndarray, np.ndarray]:
    """Whether world points lie on the net (a strand or a filled cell), and their cell keys:
    the rule ``coverage`` draws, at points (float64; agrees with a resolved view to the
    float32 rounding of its coordinates)."""
    x = np.atleast_1d(np.asarray(x_m, dtype=np.float64))
    y = np.atleast_1d(np.asarray(y_m, dtype=np.float64))
    key = net.key
    gx = x / net.cell_m + texture._unit(key, 1)
    gy = y / net.cell_m + texture._unit(key, 2)
    bx = np.floor(gx).astype(np.int64)
    by = np.floor(gy).astype(np.int64)
    fx, fy = gx - bx, gy - by
    d1 = np.full(x.shape, np.inf)
    d2 = np.full(x.shape, np.inf)
    a1x = np.zeros(x.shape, np.int64)
    a1y = np.zeros(x.shape, np.int64)
    a2x = np.zeros(x.shape, np.int64)
    a2y = np.zeros(x.shape, np.int64)
    p1x, p1y, p2x, p2y = (np.zeros(x.shape) for _ in range(4))
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            cx, cy = bx + ox, by + oy
            sx = texture._hash01_f32(cx, cy, key ^ 0x1).astype(np.float64) + ox
            sy = texture._hash01_f32(cx, cy, key ^ 0x2).astype(np.float64) + oy
            d = (sx - fx) ** 2 + (sy - fy) ** 2
            first = d < d1
            second = ~first & (d < d2)
            for dst, src1, new in ((d2, d1, d), (p2x, p1x, sx), (p2y, p1y, sy)):
                dst[:] = np.where(first, src1, np.where(second, new, dst))
            a2x = np.where(first, a1x, np.where(second, cx, a2x))
            a2y = np.where(first, a1y, np.where(second, cy, a2y))
            d1 = np.where(first, d, d1)
            p1x, p1y = np.where(first, sx, p1x), np.where(first, sy, p1y)
            a1x, a1y = np.where(first, cx, a1x), np.where(first, cy, a1y)
    sep = np.hypot(p1x - p2x, p1y - p2y)
    h = 0.5 * sep
    e = (d2 - d1) / (2.0 * np.maximum(sep, 1e-6))
    t2 = np.maximum(d1 - (h - e) ** 2, 0.0)
    a = _width_field(net, _noise_at(net.seed ^ _WIDTH_SALT, net.cell_m, x, y))
    hw = _half_width(h, a.astype(np.float64), t2)
    ka = a1y * np.int64(1 << 32) + a1x
    if net.keep < 1.0:
        kb = a2y * np.int64(1 << 32) + a2x
        _, u_b = texture._pair_uniforms(ka, kb, key ^ 0x3)
        hw = np.where(u_b >= np.float32(net.keep), 0.0, hw)
    on = e < hw
    if net.filled > 0.0:
        on |= texture._hash01_f32(a1x, a1y, key ^ _FILL_SALT) < np.float32(net.filled)
    return on, ka


def cell_uniform(keys: np.ndarray, salt: int) -> np.ndarray:
    """A uniform (float64) per cell key, for per-cell draws."""
    k = np.asarray(keys, dtype=np.int64)
    return texture.hash01(k & np.int64(0xFFFFFFFF), k >> np.int64(32), salt)


def mean_coverage(net: Net) -> float:
    """The net's mean coverage (its parameters over the cell, quantised; a fixed seed)."""
    return _stats(*_qkey(net))[0]


def _qkey(net: Net) -> tuple[int, int, int, int]:
    def q(v: float) -> int:
        return round(math.log(v) / _MEAN_STEP) if v > 0.0 else -(10**9)

    return (q(net.width_lo_m / net.cell_m), q(net.width_hi_m / net.cell_m),
            round(net.keep / _MEAN_STEP), round(net.filled / _MEAN_STEP))  # fmt: skip


@lru_cache(maxsize=4096)
def _stats(qlo: int, qhi: int, qkeep: int, qfill: int) -> tuple[float, tuple[float, ...]]:
    """(mean coverage, per ``_CAL_PX`` the box filter's loss: reference mean over the mean
    at that pixel size, on one patch) of a net's quantised parameters."""
    cell = 1e-6
    lo = math.exp(qlo * _MEAN_STEP) * cell
    hi = max(math.exp(qhi * _MEAN_STEP) * cell, lo)
    net = Net(0x5EED, cell, lo, hi, min(qkeep * _MEAN_STEP, 1.0), min(qfill * _MEAN_STEP, 1.0))
    n = _MEAN_CELLS * _MEAN_PX
    cov, _ = _raw_coverage(Grid(n, n, cell / _MEAN_PX, 0.0, 0.0, 0.3), net)
    mean = float(cov.mean(dtype=np.float64))
    side = _CAL_CELLS * cell
    covs = []
    for ppc in _CAL_PX:
        m = round(_CAL_CELLS * ppc)
        c, _ = _raw_coverage(Grid(m, m, side / m, 0.3 * cell, 0.7 * cell, 0.3), net)
        covs.append(c.astype(np.float64))
    ref = float(covs[-1].mean())
    ratios = []
    for c in covs:
        # the scale whose clipped coverage keeps the reference's mean
        f = ref / max(float(c.mean()), 1e-12)
        for _ in range(4):
            f *= ref / max(float(np.minimum(c * f, 1.0).mean()), 1e-12)
        ratios.append(f)
    return mean, tuple(ratios)


__all__ = ["MIN_CELL_PX", "Net", "cell_uniform", "coverage", "mean_coverage", "on_net"]
