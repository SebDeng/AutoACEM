"""Machinery the worlds share: units, spec helpers, geometry, deposits and labels.

Moved verbatim from ``films_on_grid`` (statement order unchanged, so every float
operation and therefore every view of that world is bit-identical) when a second
world arrived. What is here and why:

- Units and level of detail (``_UM``, ``_NM``, ``TILE_M``, ``RESOLVE_PX`` ...): the
  pixel thresholds below which an object is boxed, stamped or labelled.
- Spec helpers (``Range``, ``IntRange``, ``_pair``, ``_plain_number``, ``_is_real``,
  ``_check_field_types``): a world's spec is a frozen dataclass whose ``from_dict``
  takes JSON (lists for pairs, numpy numbers as Python numbers, never bools as
  numbers).
- Small geometry: the trapezoid CDF of a rotated pixel's projection on an axis
  (``_trap_cdf``, ``_trap_cdf_arr``, ``_pixel_projection``) -- the exact box filter of
  a straight edge, which the carriers of both worlds are rendered with -- periodic
  bars and windows, hexagons, polylines, centroids, Poisson inverse CDFs.
- Convex polygons with labelled edges (``_Plane`` ... ``_offset_chains``).
- Rasterising helpers: exact coverage of many small polygons in one pass
  (``_polys_coverage``), view-aligned boxes (``_box_windows``), mass-normalised
  stamps of round objects (``_stamp_windows``), batched polylines (``_LineBatch``,
  ``_deposit_lines``).
- ``_Keyed``: a world's hashed keys and instance ids, namespaced by its ``tag``, which is
  its class's ``TAG`` unless its constructor's ``tag`` keyword names another (the films
  world's ``TAG`` is ``"films_on_grid"``, as its hashes always were).
- ``_RenderBase``: the generic steps of one render -- pixel centres in world metres,
  Poisson features per world tile (``_draw``), polygons and round objects deposited
  exactly or boxed by size, and instances held until the open-share and live maps
  exist (``_defer`` ... ``_flush_deferred``). A subclass sets ``w`` (a ``_Keyed``
  world), ``g`` (the grid), ``p`` (pixel size), ``shape``, ``npix``, ``bounds``,
  ``instances``, ``parent_of``, ``lines``, ``n_lines``, ``deferred`` and, before the
  flush, ``open_flat`` (1 - opaque, flat); ``_coords`` sets ``X``, ``Y`` and ``rho``. A
  world's ``render`` calls ``run_and_release``: the subclass's ``run``, then ``release``,
  which drops the render's state so its reference cycles cannot keep its arrays alive.
- ``mottle``: a thickness factor 1 + cv x fbm anchored in the world.
"""

from __future__ import annotations

import itertools
import math
import numbers
from collections.abc import Callable, Iterable
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from .. import raster, texture
from ..materials import PHASES
from ..types import Grid, Instance, MaterialMap
from .base import hash_ints, hash_key, instance_ids, mix64, poisson_counts, uniform_cols

# ---------------------------------------------------------------------------------------------
# units and level of detail
# ---------------------------------------------------------------------------------------------

_UM = 1e-6
_NM = 1e-9
_PER_100UM2 = 1.0 / (100.0 * _UM * _UM)
#: Side of the world tiles that film features are generated in (metres).
TILE_M = 50e-6
#: Objects at least this many pixels across are drawn geometrically and labelled.
RESOLVE_PX = 4.0
#: Discs (blobs, particles) at least this many pixels across are stamped, not boxed.
_STAMP_PX = 1.0
#: Resolved polygons under this size (pixels) are covered together in vectorised passes.
_VEC_POLY_PX = 32.0
#: Unresolved (boxed) objects at least this many pixels across are still labelled.
_INSTANCE_PX = 1.0
#: At most this many boxed (unresolved) instances per feature kind and view.
_MAX_BOXED_INSTANCES = 1500
#: Line cross-sections get at most this many nodes (bins <= p/4 below it).
_MAX_LINE_NODES = 512
#: Round objects under this radius (pixels) are stamped on 3 x 3 samples per pixel.
_SUPERSAMPLE_PX = 4.0
#: Windows up to this side (pixels) are stamped in one vectorised pass.
_VEC_STAMP_SIDE = 16


# ---------------------------------------------------------------------------------------------
# spec helpers
# ---------------------------------------------------------------------------------------------

Range = tuple[float, float]
IntRange = tuple[int, int]


def _pair(v: Any) -> Any:
    return tuple(v) if isinstance(v, list) else v


def _plain_number(v: Any) -> Any:
    """numpy scalars as Python numbers (a sweep built with np.arange is a valid spec)."""
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, (tuple, list)):
        return type(v)(_plain_number(x) for x in v)
    return v


def _is_real(v: Any) -> bool:
    """A finite real number that is not a bool."""
    return isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(v)


# ---------------------------------------------------------------------------------------------
# small geometry
# ---------------------------------------------------------------------------------------------


def _perimeter(v: np.ndarray) -> np.ndarray:
    """Perimeters of closed polygons (n, m, 2)."""
    d = np.roll(v, -1, axis=1) - v
    return np.hypot(d[..., 0], d[..., 1]).sum(axis=1)


def _trap_cdf(s: np.ndarray, a: float, b: float) -> np.ndarray:
    """CDF of U(-a/2, a/2) + U(-b/2, b/2) (a >= b >= 0): a rotated pixel's projected width."""
    if b <= 1e-9 * a:
        return np.clip(s / a + 0.5, 0.0, 1.0)
    h1, h2 = 0.5 * (a + b), 0.5 * (a - b)

    def r2(x: np.ndarray) -> np.ndarray:
        y = np.maximum(x, 0.0)
        return y * y

    return np.clip((r2(s + h1) - r2(s + h2) - r2(s - h2) + r2(s - h1)) / (2.0 * a * b), 0.0, 1.0)


def _pixel_projection(grid: Grid) -> tuple[float, float]:
    """Widths (a >= b) of the two boxes whose sum is a pixel's projection on a world axis."""
    c = abs(math.cos(grid.rotation_rad)) * grid.pixel_m
    s = abs(math.sin(grid.rotation_rad)) * grid.pixel_m
    return max(c, s), min(c, s)


def _periodic_bar_cov(u: np.ndarray, pitch: float, width: float, a: float, b: float) -> np.ndarray:
    """Coverage of bars of ``width`` centred at k * pitch, for pixels centred at ``u``."""
    half = 0.5 * (a + b)
    if half < 0.5 * min(width, pitch - width):
        d = np.abs(u - pitch * np.round(u / pitch))
        cov = (d < 0.5 * width).astype(np.float64)
        near = np.abs(d - 0.5 * width) < half
        if np.any(near):
            cov[near] = _trap_cdf(0.5 * width - d[near], a, b)
        return cov
    k0 = np.round(u / pitch)
    kk = math.ceil((half + width / 2) / pitch) + 1
    cov = np.zeros_like(u)
    for k in range(-kk, kk + 1):
        c = (k0 + k) * pitch
        cov += _trap_cdf(c + width / 2 - u, a, b) - _trap_cdf(c - width / 2 - u, a, b)
    return np.clip(cov, 0.0, 1.0)


def _window_cov(
    u: np.ndarray, n: int, width: float, pitch: float, a: float, b: float
) -> np.ndarray:
    """Coverage of n windows of ``width`` at ``pitch``, centred on 0, for pixels at ``u``."""
    half = 0.5 * (a + b)
    off = (n - 1) / 2.0
    if half < 0.5 * min(width, pitch - width):
        k = np.clip(np.round(u / pitch + off), 0, n - 1)
        d = np.abs(u - (k - off) * pitch)
        cov = (d < 0.5 * width).astype(np.float64)
        near = np.abs(d - 0.5 * width) < half
        if np.any(near):
            cov[near] = _trap_cdf(0.5 * width - d[near], a, b)
        return cov
    cov = np.zeros_like(u)
    for k in range(n):
        c = (k - off) * pitch
        cov += _trap_cdf(c + width / 2 - u, a, b) - _trap_cdf(c - width / 2 - u, a, b)
    return np.clip(cov, 0.0, 1.0)


#: Interlayer spacing (nm) of the layered phases: a particle of a layered material is
#: counted in layers of it (textbook c/2 of graphite, h-BN, 2H-MoS2 and 2H-WSe2).
_INTERLAYER_NM = {"graphene": 0.335, "hBN": 0.333, "MoS2": 0.615, "WSe2": 0.649}
# --- films on chips and TMD morphologies (worlds/_tmd.py): c / 2 of
# 2H-WS2 (c = 12.3554 A, arXiv 1906.06769) and 2H-MoSe2 (c = 12.938 A, arXiv
# cond-mat/0107541) ---------------------------------------------------------------------------
_INTERLAYER_NM.update({"WS2": 0.6178, "MoSe2": 0.6469})
# --- end of the films-on-chips block ---------------------------------------------------------


def _unit_nm(phase_key: str) -> float:
    """Nanometres per unit amount of a phase (1 for "nm" phases)."""
    if PHASES[phase_key].unit == "nm":
        return 1.0
    if phase_key not in _INTERLAYER_NM:
        raise ValueError(f"no interlayer spacing for layered phase {phase_key!r}")
    return _INTERLAYER_NM[phase_key]


def _trap_cdf_arr(s: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """:func:`_trap_cdf` with per-element widths (a >= b >= 0)."""
    lin = np.clip(s / a + 0.5, 0.0, 1.0)
    wide = b > 1e-9 * a
    if not np.any(wide):
        return lin
    bb = np.where(wide, b, 1.0)
    h1, h2 = 0.5 * (a + bb), 0.5 * (a - bb)

    def r2(x: np.ndarray) -> np.ndarray:
        y = np.maximum(x, 0.0)
        return y * y

    q = (r2(s + h1) - r2(s + h2) - r2(s - h2) + r2(s - h1)) / (2.0 * a * bb)
    return np.where(wide, np.clip(q, 0.0, 1.0), lin)


def _hexagons(
    cx: np.ndarray, cy: np.ndarray, theta: np.ndarray, h: np.ndarray, step: float = math.pi / 3
) -> np.ndarray:
    """Vertices (n, m, 2) of convex polygons cut by m half-planes at theta + k step, offsets h.

    Plane k is n_k . (x - c) <= h_k; vertex k is the meet of planes k and k + 1. All
    planes must be active (the callers draw offsets in ranges that guarantee it).
    """
    m = h.shape[1]
    ang = theta[:, None] + step * np.arange(m)[None, :]
    nx, ny = np.cos(ang), np.sin(ang)
    nx2, ny2 = np.roll(nx, -1, axis=1), np.roll(ny, -1, axis=1)
    h2 = np.roll(h, -1, axis=1)
    det = nx * ny2 - ny * nx2
    vx = (h * ny2 - h2 * ny) / det
    vy = (nx * h2 - nx2 * h) / det
    return np.stack([vx + cx[:, None], vy + cy[:, None]], axis=-1)


def _poisson_vec(u: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """Poisson counts at uniforms ``u`` with per-element means ``lam`` (inverse CDF, int64).

    The same convention as ``base.poisson_counts`` (the count is the number of CDF
    terms <= u), so a count only grows with its mean at a fixed uniform: raising a
    rate adds children and keeps the ones there were.
    """
    u = np.asarray(u, dtype=np.float64)
    lam = np.asarray(lam, dtype=np.float64)
    out = np.zeros(u.shape, dtype=np.int64)
    idx = np.flatnonzero(lam > 0.0)
    if idx.size == 0:
        return out
    lm, uu = lam[idx], u[idx]
    log_l = np.log(lm)
    cdf = np.exp(-lm)
    k = np.zeros(idx.size, dtype=np.int64)
    live = cdf <= uu
    kmax = int(lm.max() + 12.0 * math.sqrt(lm.max()) + 12)
    j = 0
    while np.any(live) and j < kmax:
        k[live] += 1
        j += 1
        cdf = cdf + np.exp(j * log_l - lm - math.lgamma(j + 1.0))
        live &= cdf <= uu
    out[idx] = k
    return out


def _polyline_at(v: np.ndarray, cum: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Points at arc lengths ``s`` (n,) along polylines ``v`` (n, k, 2) with cumulative
    vertex arc lengths ``cum`` (n, k); a parent vertex is returned exactly."""
    k = v.shape[1]
    seg = np.clip(np.sum(cum[:, 1:-1] <= s[:, None], axis=1), 0, k - 2)
    rows = np.arange(v.shape[0])
    a, b = v[rows, seg], v[rows, seg + 1]
    ln = cum[rows, seg + 1] - cum[rows, seg]
    t = np.where(ln > 0.0, (s - cum[rows, seg]) / np.where(ln > 0.0, ln, 1.0), 0.0)
    return a + np.clip(t, 0.0, 1.0)[:, None] * (b - a)


def _shoelace(v: np.ndarray) -> np.ndarray:
    """Signed areas of polygons (..., m, 2) (positive when counter-clockwise)."""
    x, y = v[..., 0], v[..., 1]
    return 0.5 * np.sum(x * np.roll(y, -1, axis=-1) - np.roll(x, -1, axis=-1) * y, axis=-1)


def _centroids(v: np.ndarray) -> np.ndarray:
    """Area centroids (n, 2) of polygons (n, m, 2): where a boxed polygon's mass belongs."""
    x, y = v[..., 0], v[..., 1]
    x2, y2 = np.roll(x, -1, axis=-1), np.roll(y, -1, axis=-1)
    cross = x * y2 - x2 * y
    a6 = 3.0 * np.sum(cross, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cx = np.sum((x + x2) * cross, axis=-1) / a6
        cy = np.sum((y + y2) * cross, axis=-1) / a6
    bad = ~np.isfinite(cx) | ~np.isfinite(cy)
    mean = v.mean(axis=-2)
    return np.stack([np.where(bad, mean[..., 0], cx), np.where(bad, mean[..., 1], cy)], -1)


def _gauss(u1: np.ndarray, u2: np.ndarray) -> np.ndarray:
    """Standard normal draws from two uniforms in (0, 1) (Box-Muller)."""
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * math.pi * u2)


def _int_uniform(u: np.ndarray, lo: int, hi: int) -> np.ndarray:
    return np.minimum(lo + np.floor(u * (hi - lo + 1)), hi).astype(np.int64)


# ---------------------------------------------------------------------------------------------
# convex polygons with labelled edges
# ---------------------------------------------------------------------------------------------


@dataclass
class _Plane:
    nx: float
    ny: float
    h: float  # n . x <= h is inside (the gap); outward n points into the film


def _clip_poly(
    poly: list[tuple[float, float, int]], pl: _Plane, tag: int
) -> list[tuple[float, float, int]]:
    """Sutherland-Hodgman clip of a CCW polygon (vertex k starts edge k, tag k) by one plane."""
    out: list[tuple[float, float, int]] = []
    m = len(poly)
    for k in range(m):
        x1, y1, t1 = poly[k]
        x2, y2, _ = poly[(k + 1) % m]
        d1 = pl.nx * x1 + pl.ny * y1 - pl.h
        d2 = pl.nx * x2 + pl.ny * y2 - pl.h
        in1, in2 = d1 <= 0.0, d2 <= 0.0
        if in1:
            out.append((x1, y1, t1))
        if in1 != in2:
            t = d1 / (d1 - d2)
            xi, yi = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
            out.append((xi, yi, tag) if in1 else (xi, yi, t1))
    return out


def _convex(planes: list[_Plane]) -> list[tuple[float, float, int]]:
    """The polygon cut by ``planes``; planes[:4] must be a box (left, bottom, right, top)."""
    xmin, ymin = -planes[0].h, -planes[1].h
    xmax, ymax = planes[2].h, planes[3].h
    poly = [(xmin, ymin, 1), (xmax, ymin, 2), (xmax, ymax, 3), (xmin, ymax, 0)]
    for k in range(4, len(planes)):
        poly = _clip_poly(poly, planes[k], k)
        if len(poly) < 3:
            return []
    return poly


def _box_planes(x0: float, y0: float, x1: float, y1: float) -> list[_Plane]:
    return [
        _Plane(-1.0, 0.0, -x0),
        _Plane(0.0, -1.0, -y0),
        _Plane(1.0, 0.0, x1),
        _Plane(0.0, 1.0, y1),
    ]


def _poly_area(poly: list[tuple[float, float, int]]) -> float:
    """Signed area of a polygon given as (x, y, tag) vertices (plain Python: a few vertices)."""
    m = len(poly)
    if m < 3:
        return 0.0
    acc = 0.0
    for k in range(m):
        x1, y1, _ = poly[k]
        x2, y2, _ = poly[(k + 1) % m]
        acc += x1 * y2 - x2 * y1
    return 0.5 * acc


def _meet(p1: _Plane, c1: float, p2: _Plane, c2: float) -> tuple[float, float] | None:
    det = p1.nx * p2.ny - p1.ny * p2.nx
    if abs(det) < 1e-9:
        return None
    return (c1 * p2.ny - c2 * p1.ny) / det, (p1.nx * c2 - p2.nx * c1) / det


def _offset_chains(
    poly: list[tuple[float, float, int]], planes: list[_Plane], chain: set[int], delta: float
) -> list[np.ndarray]:
    """Polylines along the polygon's edges whose plane is in ``chain``, moved by ``delta``.

    ``delta`` is along each edge's outward normal (into the film). The ends of an
    open chain meet the neighbouring edges' own (unmoved) lines; a chain round the
    whole polygon is closed. Polylines follow the polygon's CCW order, so the gap
    is on their left.
    """
    m = len(poly)
    tags = [t for _, _, t in poly]
    sel = [t in chain for t in tags]
    if not any(sel):
        return []

    def line(k: int, d: float) -> tuple[_Plane, float]:
        pl = planes[tags[k % m]]
        return pl, pl.h + d

    def meet(k1: int, d1: float, k2: int, d2: float) -> tuple[float, float] | None:
        a, ca = line(k1, d1)
        b, cb = line(k2, d2)
        return _meet(a, ca, b, cb)

    out: list[np.ndarray] = []
    if all(sel):
        pts = [meet(k - 1, delta, k, delta) for k in range(m)]
        if any(p is None for p in pts):
            return []
        pts.append(pts[0])
        return [np.array(pts)]
    start = next(k for k in range(m) if not sel[k])
    k = start
    for _ in range(m):
        k = (k + 1) % m
        if sel[k] and not sel[(k - 1) % m]:
            run = [k]
            j = k
            while sel[(j + 1) % m] and len(run) < m:
                j = (j + 1) % m
                run.append(j)
            pts = [meet(run[0] - 1, 0.0, run[0], delta)]
            for a, b in itertools.pairwise(run):
                pts.append(meet(a, delta, b, delta))
            pts.append(meet(run[-1], delta, run[-1] + 1, 0.0))
            if all(p is not None for p in pts):
                out.append(np.array(pts))
    return out


def _polyline_length(v: np.ndarray) -> float:
    return float(np.sum(np.hypot(*np.diff(v, axis=0).T))) if len(v) > 1 else 0.0


# ---------------------------------------------------------------------------------------------
# rasterising helpers (sparse windows of many small objects at once)
# ---------------------------------------------------------------------------------------------


def _box_windows(
    grid: Grid, x_m: np.ndarray, y_m: np.ndarray, side_m: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact coverage of view-aligned squares of side ``side_m`` (one per object).

    Returns (flat (n, k^2) int64, coverage (n, k^2) float64, valid (n, k^2) bool):
    the square's area share of each pixel; summed it is the square's in-view area
    in pixels, so a mass spread with it is conserved.
    """
    n = x_m.size
    if n == 0:
        z = np.zeros((0, 1))
        return z.astype(np.int64), z, z.astype(bool)
    col, row = grid.world_to_pixel(x_m, y_m)
    s = np.maximum(side_m / grid.pixel_m, 1e-12)
    k = math.ceil(float(s.max())) + 1
    offs = np.arange(k)
    lo_c, hi_c = col - s / 2, col + s / 2
    lo_r, hi_r = row - s / 2, row + s / 2
    jj = np.floor(lo_c)[:, None].astype(np.int64) + offs
    ii = np.floor(lo_r)[:, None].astype(np.int64) + offs
    ox = np.clip(np.minimum(jj + 1, hi_c[:, None]) - np.maximum(jj, lo_c[:, None]), 0.0, None)
    oy = np.clip(np.minimum(ii + 1, hi_r[:, None]) - np.maximum(ii, lo_r[:, None]), 0.0, None)
    cov = (oy[:, :, None] * ox[:, None, :]).reshape(n, k * k)
    vj = (jj >= 0) & (jj < grid.nx)
    vi = (ii >= 0) & (ii < grid.ny)
    valid = (vi[:, :, None] & vj[:, None, :]).reshape(n, k * k) & (cov > 0.0)
    flat = (
        np.clip(ii, 0, grid.ny - 1)[:, :, None] * grid.nx + np.clip(jj, 0, grid.nx - 1)[:, None, :]
    ).reshape(n, k * k)
    return flat, cov, valid


def _point_windows(
    grid: Grid, x_m: np.ndarray, y_m: np.ndarray, side_m: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tiny squares (under half a pixel) whole in the pixel of their centre: (n, 1) windows."""
    col, row = grid.world_to_pixel(x_m, y_m)
    j = np.floor(col).astype(np.int64)
    i = np.floor(row).astype(np.int64)
    valid = (j >= 0) & (j < grid.nx) & (i >= 0) & (i < grid.ny)
    flat = np.where(valid, i * grid.nx + j, 0)
    cov = (side_m / grid.pixel_m) ** 2
    return flat[:, None], cov[:, None], valid[:, None]


def _profile_values(kind: str, rho2: np.ndarray) -> np.ndarray:
    one = np.maximum(1.0 - rho2, 0.0)
    if kind == "paraboloid":
        return one
    if kind == "sphere":
        return np.sqrt(one)
    if kind == "mesa":
        return np.minimum(1.5 * one, 1.0)
    raise ValueError(kind)


def _stamp_windows(
    grid: Grid, x_m: np.ndarray, y_m: np.ndarray, r_m: np.ndarray, kind: str, volume: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mass-normalised stamps of round objects, one window each.

    The profile (``paraboloid`` lens, ``sphere``, ``mesa`` patch) is averaged over
    each pixel of a window round the object -- on 3 x 3 points per pixel while the
    object is under ``_SUPERSAMPLE_PX`` in radius, where one sample per pixel would
    misplace mass between neighbours, at the centre above -- INCLUDING pixels
    outside the view, and scaled so the window sums to the object's exact
    ``volume`` (amount x m^2): a 2-pixel blob keeps its mass whatever its sub-pixel
    phase, and a blob cut by the view's edge keeps the share that falls inside.
    Returns (flat, amount, coverage, valid), each (n, S^2), and ``hit`` (n,):
    whether any sample fell inside the object (one that missed them all must be
    deposited another way). Coverage is the object's share of the pixel area.
    """
    n = x_m.size
    col, row = grid.world_to_pixel(x_m, y_m)
    r = r_m / grid.pixel_m
    side = math.ceil(2.0 * float(r.max())) + 3
    q = 3 if float(r.max()) < _SUPERSAMPLE_PX else 1
    sub = (np.arange(q) + 0.5) / q
    offs = np.arange(side)
    j0 = np.floor(col - r - 1.0).astype(np.int64)
    i0 = np.floor(row - r - 1.0).astype(np.int64)
    jj = j0[:, None] + offs
    ii = i0[:, None] + offs
    # sample coordinates (n, side, q) in units of the radius
    dx = ((jj[:, :, None] + sub) - col[:, None, None]) / r[:, None, None]
    dy = ((ii[:, :, None] + sub) - row[:, None, None]) / r[:, None, None]
    rho2 = dy[:, :, :, None, None] ** 2 + dx[:, None, None, :, :] ** 2  # (n, S, q, S, q)
    val = _profile_values(kind, rho2).mean(axis=(2, 4)).reshape(n, side * side)
    if q > 1:
        cov = (rho2 < 1.0).mean(axis=(2, 4)).reshape(n, side * side)
    else:
        dist_px = np.sqrt(rho2[:, :, 0, :, 0]).reshape(n, side * side) * r[:, None]
        cov = np.clip(r[:, None] - dist_px + 0.5, 0.0, 1.0)
    tot = val.sum(axis=1)
    hit = tot > 0
    norm = np.where(hit, volume / np.maximum(tot, 1e-300) / grid.pixel_m**2, 0.0)
    amount = val * norm[:, None]
    vj = (jj >= 0) & (jj < grid.nx)
    vi = (ii >= 0) & (ii < grid.ny)
    valid = (vi[:, :, None] & vj[:, None, :]).reshape(n, side * side) & ((amount > 0) | (cov > 0))
    valid &= hit[:, None]
    flat = (
        np.clip(ii, 0, grid.ny - 1)[:, :, None] * grid.nx + np.clip(jj, 0, grid.nx - 1)[:, None, :]
    ).reshape(n, side * side)
    return flat, amount, cov, valid, hit


def _polys_coverage(
    grid: Grid, polys: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """EXACT area coverage of many small polygons (world vertices) in one vectorised pass.

    The cover/area accumulation ``raster.polygon_coverage`` runs per polygon, done for
    all of them at once: every edge is cut into pieces inside one pixel of its own
    polygon's window, each piece deposits its signed height into the pixel it crosses
    (weighted by the share of the pixel right of it) and the next one, and a running
    sum along each window row turns that into covered area. Windows are the
    polygons' pixel boxes (a common side, so keep the polygons small: tens of
    pixels); pixels outside the view are dropped. Returns (flat, coverage, valid),
    each (n, S^2).
    """
    n = len(polys)
    m = np.array([len(v) for v in polys])
    xy = np.concatenate(polys)
    col, row = grid.world_to_pixel(xy[:, 0], xy[:, 1])
    poly = np.repeat(np.arange(n), m)
    start = np.cumsum(m) - m
    nxt = np.arange(col.size) + 1
    nxt[start + m - 1] = start  # each loop closes on its first vertex
    j0 = np.floor(np.minimum.reduceat(col, start)).astype(np.int64)
    i0 = np.floor(np.minimum.reduceat(row, start)).astype(np.int64)
    w = int(np.ceil(np.max(np.maximum.reduceat(col, start) - j0))) + 1
    h = int(np.ceil(np.max(np.maximum.reduceat(row, start) - i0))) + 1
    side = max(w, h)
    xa, ya = col - j0[poly], row - i0[poly]
    seg, share, cx, cy, mx = raster._split_cells(xa, ya, xa[nxt], ya[nxt])
    dys = share * (ya[nxt] - ya)[seg]
    fm = mx - cx
    stride = side + 2
    base = poly[seg] * side * stride + cy * stride + cx
    buf = np.bincount(
        np.concatenate([base, base + 1]),
        np.concatenate([dys * (1 - fm), dys * fm]),
        minlength=n * side * stride,
    )
    cov = np.abs(np.cumsum(buf.reshape(n, side, stride), axis=2)[:, :, :side])
    cov = np.minimum(cov, 1.0).reshape(n, side * side)
    offs = np.arange(side)
    jj = j0[:, None] + offs
    ii = i0[:, None] + offs
    vj = (jj >= 0) & (jj < grid.nx)
    vi = (ii >= 0) & (ii < grid.ny)
    valid = (vi[:, :, None] & vj[:, None, :]).reshape(n, side * side) & (cov > 1e-10)
    flat = (
        np.clip(ii, 0, grid.ny - 1)[:, :, None] * grid.nx + np.clip(jj, 0, grid.nx - 1)[:, None, :]
    ).reshape(n, side * side)
    return flat, cov, valid


@dataclass
class _LineBatch:
    """Polylines with one cross-section family: vertices (n, k, 2) world metres.

    ``mass`` is the line mass per unit length (amount x m), ``width`` the
    profile's support and ``centre`` its centre's offset from the polyline (left
    positive); thin lines (width <= p/4) are deposited as one node there. Wider
    lines take ``profile(i)`` (a one-layer :class:`raster.Profile`) times
    ``scale[i]``, binned exactly as ``raster.line_mass`` does.
    """

    verts: np.ndarray
    mass: np.ndarray
    width: np.ndarray
    centre: np.ndarray
    scale: np.ndarray
    profile: Callable[[int], raster.Profile]
    masked: bool
    ids: np.ndarray
    parents: np.ndarray
    label: np.ndarray
    meta: Callable[[int], tuple[str, dict[str, Any]]]
    first: int = 0


def _deposit_lines(grid: Grid, batches: list[_LineBatch]) -> tuple[np.ndarray, ...]:
    """Exact-split deposit of every line of every batch; returns per piece
    (flat pixel, area-averaged amount, band coverage, global line index)."""
    p = grid.pixel_m
    xa_l, ya_l, xb_l, yb_l, mu_l, w_l, li_l = [], [], [], [], [], [], []
    for b in batches:
        n, k = b.verts.shape[:2]
        if n == 0 or k < 2:
            continue
        a = b.verts[:, :-1]
        c = b.verts[:, 1:]
        d = c - a
        ln = np.hypot(d[..., 0], d[..., 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            lx = np.where(ln > 0, -d[..., 1] / ln, 0.0)
            ly = np.where(ln > 0, d[..., 0] / ln, 0.0)
        nodes = np.maximum(1, np.ceil(b.width / (0.25 * p) - 1e-9)).astype(np.int64)
        thin = np.flatnonzero(nodes == 1)
        if thin.size:
            off = b.centre[thin][:, None]
            xa_l.append((a[thin, :, 0] + off * lx[thin]).ravel())
            ya_l.append((a[thin, :, 1] + off * ly[thin]).ravel())
            xb_l.append((c[thin, :, 0] + off * lx[thin]).ravel())
            yb_l.append((c[thin, :, 1] + off * ly[thin]).ravel())
            mu_l.append(np.repeat(b.mass[thin], k - 1))
            w_l.append(np.repeat(b.width[thin], k - 1))
            li_l.append(np.repeat(b.first + thin, k - 1))
        for i in np.flatnonzero(nodes > 1):
            prof = b.profile(int(i))
            m = int(min(nodes[i], _MAX_LINE_NODES))
            centres, integ = prof.bins(m)
            integ = integ * b.scale[i]
            ok = integ != 0.0
            centres, integ = centres[ok], integ[ok]
            bw = (prof.hi_m - prof.lo_m) / m
            off = centres[:, None]
            xa_l.append((a[i, :, 0][None, :] + off * lx[i][None, :]).ravel())
            ya_l.append((a[i, :, 1][None, :] + off * ly[i][None, :]).ravel())
            xb_l.append((c[i, :, 0][None, :] + off * lx[i][None, :]).ravel())
            yb_l.append((c[i, :, 1][None, :] + off * ly[i][None, :]).ravel())
            mu_l.append(np.repeat(integ, k - 1))
            w_l.append(np.full(integ.size * (k - 1), bw))
            li_l.append(np.full(integ.size * (k - 1), b.first + i))
    if not xa_l:
        z = np.zeros(0)
        return z.astype(np.int64), z, z, z.astype(np.int64)
    xa, ya = grid.world_to_pixel(np.concatenate(xa_l), np.concatenate(ya_l))
    xb, yb = grid.world_to_pixel(np.concatenate(xb_l), np.concatenate(yb_l))
    mu, wd, li = np.concatenate(mu_l), np.concatenate(w_l), np.concatenate(li_l)
    keep, qxa, qya, qxb, qyb = raster._clip_segments(xa, ya, xb, yb, float(grid.nx), float(grid.ny))
    if keep.size == 0:
        z = np.zeros(0)
        return z.astype(np.int64), z, z, z.astype(np.int64)
    seg_len_m = np.hypot(qxb - qxa, qyb - qya) * p
    seg, share, col, row, _ = raster._split_cells(qxa, qya, qxb, qyb)
    inside = (col >= 0) & (col < grid.nx) & (row >= 0) & (row < grid.ny)
    seg, share, col, row = seg[inside], share[inside], col[inside], row[inside]
    piece_m = share * seg_len_m[seg]
    src = keep[seg]
    flat = row * grid.nx + col
    return flat, mu[src] * piece_m / (p * p), wd[src] * piece_m / (p * p), li[src]


# ---------------------------------------------------------------------------------------------
# hashed children, instance metadata, points in polygons
# ---------------------------------------------------------------------------------------------

#: A label for object k: (class, attrs), built only for objects that become instances.
Meta = Callable[[int], tuple[str, dict[str, Any]]]

#: What a film-borne feature kind does once it knows where the film is: finish(ok, film_ids).
Finish = Callable[[np.ndarray, np.ndarray], None]


def _child_hash(parent: np.ndarray, slot: np.ndarray) -> np.ndarray:
    """The hash of the slot-th child of a hashed parent (one mix per child)."""
    return mix64(parent + slot.astype(np.int64).view(np.uint64) * np.uint64(0x9E3779B97F4A7C15))


def _in_convex(poly: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Points inside a CCW convex polygon (vertices (m, 2))."""
    if len(poly) < 3:
        return np.zeros(x.shape, dtype=bool)
    nxt = np.roll(poly, -1, axis=0)
    inside = np.ones(x.shape, dtype=bool)
    for (ax, ay), (bx, by) in zip(poly, nxt, strict=True):
        inside &= (bx - ax) * (y - ay) - (by - ay) * (x - ax) >= 0.0
    return inside


def _tagged(v: np.ndarray) -> list[tuple[float, float, int]]:
    return [(float(x), float(y), 0) for x, y in v]


def _verts(poly: list[tuple[float, float, int]]) -> np.ndarray:
    return np.array([(x, y) for x, y, _ in poly], dtype=np.float64).reshape(-1, 2)


_E = np.zeros(0)

_EI = np.zeros(0, dtype=np.int64)


# ---------------------------------------------------------------------------------------------
# spec checks
# ---------------------------------------------------------------------------------------------


def _check_field_types(
    s: Any, str_fields: Iterable[str], int_fields: Iterable[str], skip: Iterable[str] = ()
) -> None:
    """Every field of a spec dataclass a value of its kind: a string, an integer, a
    (lo, hi) pair with 0 < lo <= hi, or a finite number (numpy scalars were made Python
    numbers by ``from_dict``; a bool is never a number). Whether a field is a pair is
    its declared type (``Range`` / ``IntRange``), not its value, so a number given for a
    range or a pair for a number fails here, naming the field, instead of with a
    TypeError where it is used. ValueError names the field."""
    strs, ints, skipped = tuple(str_fields), tuple(int_fields), set(skip)

    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise ValueError(msg)

    # every number a finite real (numpy scalars were made Python numbers), never a bool
    for f in fields(s):
        v = getattr(s, f.name)
        if f.name in skipped:
            continue
        if f.name in strs:
            need(isinstance(v, str), f"{f.name} must be a string, got {v!r}")
        elif f.name in ints:
            need(isinstance(v, int) and not isinstance(v, bool), f"{f.name} must be an integer")
        elif f.type in ("Range", "IntRange") if isinstance(f.type, str) else isinstance(v, tuple):
            need(isinstance(v, tuple) and len(v) == 2, f"{f.name} must be a (lo, hi) pair")
            lo, hi = v
            need(
                _is_real(lo) and _is_real(hi) and 0 < lo <= hi,
                f"{f.name} must satisfy 0 < lo <= hi",
            )
        else:
            need(_is_real(v), f"{f.name} must be a finite number, got {v!r}")


# ---------------------------------------------------------------------------------------------
# hashed keys and ids of a world
# ---------------------------------------------------------------------------------------------


class _Keyed:
    """Hashed keys (``key``) and instance ids (``ids``) of a world, namespaced by its
    ``tag``: a subclass sets its legacy ``TAG`` and, in ``__init__``, ``seed``, ``tag`` (its
    constructor's ``tag`` keyword, ``TAG`` by default) and ``_k = {}`` (the cache of keys by
    purpose). A scene gives two units of one kind different tags, so their draws are
    uncorrelated; the default keeps every legacy key."""

    TAG = ""
    seed: int
    tag: str
    _k: dict[str, int]

    def key(self, purpose: str) -> int:
        k = self._k.get(purpose)
        if k is None:
            k = hash_key(self.seed, self.tag, purpose)
            self._k[purpose] = k
        return k

    def ids(self, purpose: str, *ints: Any) -> np.ndarray:
        return instance_ids(hash_ints(self.key(purpose), *ints))


# ---------------------------------------------------------------------------------------------
# one render: the generic steps
# ---------------------------------------------------------------------------------------------


class _RenderBase:
    """Grid state and the generic deposit and labelling steps of one render (see the
    module docstring for what a subclass sets)."""

    w: Any
    g: Grid
    p: float
    shape: tuple[int, int]
    npix: int
    bounds: tuple[float, float, float, float]
    instances: list[Instance]
    parent_of: dict[int, int]
    lines: list[_LineBatch]
    n_lines: int
    deferred: list[tuple[int, int, str, dict, np.ndarray, np.ndarray, bool, dict | None]]
    open_flat: np.ndarray

    def run_and_release(self) -> MaterialMap:
        """The view's map (the subclass's ``run``), then ``release``: what a world's
        ``render`` returns. A test that reads a render's state after ``run`` calls ``run``."""
        out = self.run()  # type: ignore[attr-defined]
        self.release()
        return out

    def release(self) -> None:
        """Let go of everything this render holds, once its map is made.

        A render keeps callables that read it back (a line batch's ``meta`` and
        ``profile``, a morphology's own-material functions), so its state is a reference
        cycle, which only Python's cyclic collector frees. That collector counts objects,
        not bytes, so a finished render's per-pixel arrays outlived it by many views:
        50-130 MiB a films view at the presets' frames, gigabytes in a long run.
        Clearing the render's attributes breaks every such cycle at its hub, so
        all of it is freed the moment the caller drops the render. The map holds none of it."""
        self.__dict__.clear()

    def _coords(self) -> None:
        g = self.g
        col = np.arange(g.nx, dtype=np.float64) + 0.5
        row = np.arange(g.ny, dtype=np.float64) + 0.5
        x, y = g.pixel_to_world(col[None, :], row[:, None])
        self.X = np.broadcast_to(x, self.shape)
        self.Y = np.broadcast_to(y, self.shape)
        self.rho = np.hypot(self.X, self.Y).ravel()

    def _disc(self, r: float) -> np.ndarray:
        """Coverage of the centred disc of radius r: the exact box filter of its (locally
        straight) rim, a trapezoid along the rim's normal; 1 inside and 0 outside."""
        cov = (self.rho < r).astype(np.float32)
        near = np.flatnonzero(np.abs(self.rho - r) < 0.75 * self.p)
        if near.size:
            phi = np.arctan2(self.Y.ravel()[near], self.X.ravel()[near]) - self.g.rotation_rad
            c, s = np.abs(np.cos(phi)) * self.p, np.abs(np.sin(phi)) * self.p
            cov[near] = _trap_cdf_arr(r - self.rho[near], np.maximum(c, s), np.minimum(c, s))
        return cov.reshape(self.shape)

    def _cover(self, polys: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
        """Exact coverage (pixels, values) of each polygon: small ones in one vectorised
        pass, large ones (more than ``_VEC_POLY_PX`` across) one by one."""
        out: list[tuple[np.ndarray, np.ndarray]] = [(_EI, _E)] * len(polys)
        small = []
        for k, v in enumerate(polys):
            if len(v) < 3:
                continue
            col, row = self.g.world_to_pixel(v[:, 0], v[:, 1])
            if max(np.ptp(col), np.ptp(row)) < _VEC_POLY_PX:
                small.append(k)
            else:
                out[k] = raster.polygon_coverage(self.g, v)
        if small:
            flat, cov, valid = _polys_coverage(self.g, [polys[k] for k in small])
            for q, k in enumerate(small):
                out[k] = (flat[q][valid[q]], cov[q][valid[q]])
        return out

    def _line_batch(
        self,
        verts: np.ndarray,
        mass: np.ndarray,
        width: np.ndarray,
        centre: np.ndarray,
        scale: np.ndarray,
        profile: Callable[[int], raster.Profile],
        masked: bool,
        ids: np.ndarray,
        parents: np.ndarray,
        label: np.ndarray,
        meta: Meta,
    ) -> None:
        self.lines.append(
            _LineBatch(
                verts,
                mass,
                width,
                centre,
                scale,
                profile,
                masked,
                ids,
                parents,
                label,
                meta,
                self.n_lines,
            )
        )
        self.n_lines += verts.shape[0]

    def _draw(
        self,
        purpose: str,
        tx: np.ndarray,
        ty: np.ndarray,
        rate_m2: float,
        n_params: int,
        tile_m: float = TILE_M,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Poisson(rate x tile area) points per tile, uniform in it, with hashed parameters."""
        if rate_m2 <= 0.0 or tx.size == 0:
            return _E, _E, np.zeros((0, n_params)), np.zeros(0, dtype=np.uint64)
        key = self.w.key(purpose)
        cnt = poisson_counts(
            uniform_cols(hash_ints(key, tx, ty), 1)[:, 0], rate_m2 * tile_m * tile_m
        )
        tot = int(cnt.sum())
        if tot == 0:
            return _E, _E, np.zeros((0, n_params)), np.zeros(0, dtype=np.uint64)
        tile = np.repeat(np.arange(tx.size), cnt)
        slot = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        h = _child_hash(hash_ints(key ^ 0x7E57ED, tx, ty)[tile], slot)
        u = uniform_cols(h, n_params + 2)
        return (tx[tile] + u[:, 0]) * tile_m, (ty[tile] + u[:, 1]) * tile_m, u[:, 2:], h

    def _cull(self, x: np.ndarray, y: np.ndarray, reach: np.ndarray | float) -> np.ndarray:
        b = self.bounds
        return (x + reach > b[0]) & (x - reach < b[2]) & (y + reach > b[1]) & (y - reach < b[3])

    def _area_objects(
        self,
        verts: np.ndarray,
        area: np.ndarray,
        extent: np.ndarray,
        amount: np.ndarray,
        ids: np.ndarray,
        parents: np.ndarray,
        meta: Meta,
        target: np.ndarray,
        film_borne: bool,
    ) -> None:
        """Polygons: resolved ones exactly (and labelled), the rest as boxes of their area.

        Resolved polygons up to ``_VEC_POLY_PX`` across are covered in one vectorised
        pass (in groups of similar size), larger ones one by one; both exactly.
        """
        ext_px = extent / self.p
        for k in np.flatnonzero(ext_px >= _VEC_POLY_PX):
            pix, cov = raster.polygon_coverage(self.g, verts[k])
            if pix.size == 0:
                continue
            target[pix] += amount[k] * cov
            self._defer_meta(int(ids[k]), int(parents[k]), meta, k, pix, cov, film_borne)
        mid = np.flatnonzero((ext_px >= RESOLVE_PX) & (ext_px < _VEC_POLY_PX))
        for lo in (RESOLVE_PX, 2 * RESOLVE_PX, 4 * RESOLVE_PX):  # windows of similar size
            grp = mid[(ext_px[mid] >= lo) & (ext_px[mid] < 2 * lo)]
            if grp.size == 0:
                continue
            flat, cov, valid = _polys_coverage(self.g, [verts[k] for k in grp])
            raster.accumulate(target, flat[valid], (cov * amount[grp][:, None])[valid])
            for q in np.flatnonzero(valid.any(axis=1)):
                k = int(grp[q])
                v = valid[q]
                self._defer_meta(
                    int(ids[k]), int(parents[k]), meta, k, flat[q][v], cov[q][v], film_borne
                )
        small = np.flatnonzero(ext_px < RESOLVE_PX)
        if small.size == 0:
            return
        cxy = _centroids(verts[small])
        self._box_deposit(
            small,
            cxy[:, 0],
            cxy[:, 1],
            np.sqrt(np.abs(area[small])),
            amount[small],
            target,
            ext_px[small] >= _INSTANCE_PX,
            ext_px[small],
            ids,
            parents,
            meta,
            film_borne,
        )

    def _box_deposit(
        self,
        which: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        side: np.ndarray,
        amount: np.ndarray,
        target: np.ndarray,
        want: np.ndarray,
        size: np.ndarray,
        ids: np.ndarray,
        parents: np.ndarray,
        meta: Meta,
        film_borne: bool,
        cover: np.ndarray | None = None,
    ) -> None:
        """Unresolved objects as view-aligned squares of their own area holding ``amount``.

        A square under half a pixel goes whole into the pixel holding its centre (its mass
        moves by at most a quarter pixel); a larger one is spread by exact box overlap.
        ``cover`` receives the squares' coverage (their footprints).
        """
        tiny = side < 0.5 * self.p
        for part in (np.flatnonzero(tiny), np.flatnonzero(~tiny)):
            if part.size == 0:
                continue
            if tiny[part[0]]:
                flat, cov, valid = _point_windows(self.g, x[part], y[part], side[part])
            else:
                flat, cov, valid = _box_windows(self.g, x[part], y[part], side[part])
            raster.accumulate(target, flat[valid], (cov * amount[part][:, None])[valid])
            if cover is not None:
                raster.accumulate(cover, flat[valid], cov[valid])
            self._label_boxes(
                want[part],
                size[part],
                which[part],
                flat,
                cov,
                valid,
                ids,
                parents,
                meta,
                film_borne,
            )

    def _label_boxes(
        self,
        want: np.ndarray,
        size: np.ndarray,
        which: np.ndarray,
        flat: np.ndarray,
        cov: np.ndarray,
        valid: np.ndarray,
        ids: np.ndarray,
        parents: np.ndarray,
        meta: Meta,
        film_borne: bool,
    ) -> None:
        """Instances of boxed objects: the largest ``_MAX_BOXED_INSTANCES`` of those wanted."""
        lab = np.flatnonzero(want & valid.any(axis=1))
        if lab.size > _MAX_BOXED_INSTANCES:
            lab = lab[np.argsort(-size[lab], kind="stable")[:_MAX_BOXED_INSTANCES]]
        for q in lab:
            k = int(which[q])
            v = valid[q]
            self._defer_meta(
                int(ids[k]), int(parents[k]), meta, k, flat[q][v], cov[q][v], film_borne
            )

    def _round_objects(
        self,
        lx: np.ndarray,
        ly: np.ndarray,
        lr: np.ndarray,
        vol: np.ndarray,
        profile: str,
        dia: np.ndarray,
        ids: np.ndarray,
        parents: np.ndarray,
        meta: Meta,
        target: np.ndarray,
        film_borne: bool,
        label_px: float = _INSTANCE_PX,
        cover: np.ndarray | None = None,
    ) -> None:
        """Objects made of round lumps (n, m): stamped from 1 px across, else boxed.

        ``cover``, when given, receives each object's footprint coverage
        (``CompactMaterialMap``): the stamp's sampled footprint from 2 px in
        radius, below it the area-averaged amount over the object's mean
        projected thickness (volume over pi r^2), and for boxed objects the box.
        A particle's integrated contrast then stays within ~6 % across pixel
        sizes from 1 to 156 nm (Au, 20-100 nm, TEM at 2.9 mrad).
        """
        m = lr.shape[1]
        dia_px = dia / self.p
        stamp = np.flatnonzero(dia_px >= _STAMP_PX)
        if stamp.size:
            obj = np.repeat(stamp, m)
            x, y = lx[stamp].ravel(), ly[stamp].ravel()
            r, v = lr[stamp].ravel(), vol[stamp].ravel()
            side = np.ceil(2 * r / self.p) + 3
            # one vectorised pass per window size (no padding to the largest), big ones alone
            groups = []
            for sz in np.unique(side[side <= _VEC_STAMP_SIDE]):
                g = np.flatnonzero(side == sz)
                groups += [g[a : a + 2000] for a in range(0, g.size, 2000)]
            groups += [np.array([q]) for q in np.flatnonzero(side > _VEC_STAMP_SIDE)]
            parts_f, parts_c, parts_o = [], [], []
            for gidx in groups:
                if gidx.size == 0:
                    continue
                flat, amt, cov, valid, hit = _stamp_windows(
                    self.g, x[gidx], y[gidx], r[gidx], profile, v[gidx]
                )
                raster.accumulate(target, flat[valid], amt[valid])
                if cover is not None:
                    # from 2 px in radius the stamp's own sampled footprint; below, the
                    # amount over the object's mean thickness (volume / pi r^2), which
                    # sums to its exact projected area however coarse the samples
                    tbar = v[gidx] / (math.pi * r[gidx] ** 2)
                    geo = (r[gidx] / self.p >= 2.0)[:, None]
                    c = np.where(geo, cov, amt / tbar[:, None])
                    raster.accumulate(cover, flat[valid], c[valid])
                parts_f.append(flat[valid])
                parts_c.append(cov[valid])
                parts_o.append(obj[gidx][np.nonzero(valid)[0]])
                miss = gidx[~hit]
                if miss.size:
                    # a lump that fell between the pixel centres: a box of its area instead
                    side_m = np.sqrt(np.pi) * r[miss]
                    bf, bc, bv = _box_windows(self.g, x[miss], y[miss], side_m)
                    amount = v[miss] / (side_m * side_m)
                    raster.accumulate(target, bf[bv], (bc * amount[:, None])[bv])
                    if cover is not None:
                        raster.accumulate(cover, bf[bv], bc[bv])
                    parts_f.append(bf[bv])
                    parts_c.append(bc[bv])
                    parts_o.append(obj[miss][np.nonzero(bv)[0]])
            self._label_pieces(
                np.concatenate(parts_o),
                np.concatenate(parts_f),
                np.concatenate(parts_c),
                ids,
                parents,
                meta,
                film_borne,
            )
        box = np.flatnonzero(dia_px < _STAMP_PX)
        if box.size:
            side = np.sqrt(np.pi) * dia[box] / 2  # a square of the object's projected area
            vb = vol[box]
            tot = vb.sum(axis=1)
            wgt = vb / np.maximum(tot, 1e-300)[:, None]  # at the lumps' centre of mass
            self._box_deposit(
                box,
                (lx[box] * wgt).sum(axis=1),
                (ly[box] * wgt).sum(axis=1),
                side,
                tot / (side * side),
                target,
                dia_px[box] >= label_px,
                dia_px[box],
                ids,
                parents,
                meta,
                film_borne,
                cover,
            )

    def _label_pieces(
        self,
        obj: np.ndarray,
        flat: np.ndarray,
        cov: np.ndarray,
        ids: np.ndarray,
        parents: np.ndarray,
        meta: Meta,
        film_borne: bool,
    ) -> None:
        """Group (object, pixel, coverage) pieces into one instance per object."""
        if obj.size == 0:
            return
        key = obj.astype(np.int64) * self.npix + flat
        uk, inv = np.unique(key, return_inverse=True)
        cv = np.bincount(inv, cov)
        o, f = uk // self.npix, uk % self.npix
        cut = np.flatnonzero(np.diff(o)) + 1
        for a, b in zip(np.concatenate([[0], cut]), np.concatenate([cut, [o.size]]), strict=True):
            k = int(o[a])
            self._defer_meta(int(ids[k]), int(parents[k]), meta, k, f[a:b], cv[a:b], film_borne)

    def _add(
        self,
        iid: int,
        parent: int,
        cls: str,
        attrs: dict[str, Any],
        pixels: np.ndarray,
        weights: np.ndarray,
    ) -> None:
        w = np.asarray(weights, dtype=np.float64)
        keep = np.abs(w) > 1e-6  # signed: a fold's vacated strip is negative
        if not keep.all():
            if not keep.any():
                return
            pixels, w = pixels[keep], w[keep]
        self.instances.append(
            Instance(
                int(iid),
                int(parent),
                cls,
                dict(attrs),  # its own dict: visibility writes per-instance values into it
                np.asarray(pixels, dtype=np.int64),
                np.clip(w, -1.0, 1.0).astype(np.float32),
            )
        )

    def _defer(
        self,
        iid: int,
        parent: int,
        cls: str,
        attrs: dict[str, Any],
        pixels: np.ndarray,
        weights: np.ndarray,
        film_borne: bool = False,
        own: dict[str, np.ndarray] | None = None,
    ) -> None:
        """Hold an instance until the keep map exists (film-borne weights are masked by it);
        ``own``: its own material per phase on ``pixels`` (``types.Instance.own``)."""
        self.deferred.append((iid, parent, cls, attrs, pixels, weights, film_borne, own))

    def _defer_meta(
        self,
        iid: int,
        parent: int,
        meta: Meta,
        k: int,
        pixels: np.ndarray,
        weights: np.ndarray,
        film_borne: bool,
    ) -> None:
        cls, attrs = meta(k)
        self.parent_of[iid] = parent
        self._defer(iid, parent, cls, attrs, pixels, weights, film_borne)

    def _line_instances(
        self,
        flat: np.ndarray,
        cov: np.ndarray,
        sign: np.ndarray,
        li: np.ndarray,
        masked: np.ndarray,
        live: np.ndarray,
    ) -> None:
        """One instance per line id: its pieces' band coverage, signed as its mass (a thin
        fold's vacated strip is a negative line)."""
        if flat.size == 0 or not self.lines:
            return
        label = np.concatenate([b.label for b in self.lines])
        sel = np.flatnonzero(label[li])
        if sel.size == 0:
            return
        ids = np.concatenate([b.ids for b in self.lines]).astype(np.int64)
        parents = np.concatenate([b.parents for b in self.lines]).astype(np.int64)
        firsts = np.array([b.first for b in self.lines])
        # pieces of one instance may come from several lines (a fold's two strips)
        uid, line_inst = np.unique(ids, return_inverse=True)
        f = flat[sel]
        c = cov[sel] * sign[sel] * np.where(masked[li[sel]], live[f], True) * self.open_flat[f]
        key = line_inst[li[sel]].astype(np.int64) * self.npix + f
        uk, inv = np.unique(key, return_inverse=True)
        cv = np.bincount(inv, c)
        o, pf = uk // self.npix, uk % self.npix
        first_line = np.full(uid.size, -1, dtype=np.int64)
        lines_rev = np.arange(ids.size)[::-1]
        first_line[line_inst[lines_rev]] = lines_rev
        cut = np.flatnonzero(np.diff(o)) + 1
        for a, b in zip(np.concatenate([[0], cut]), np.concatenate([cut, [o.size]]), strict=True):
            n = int(first_line[o[a]])
            bi = int(np.searchsorted(firsts, n, side="right")) - 1
            batch = self.lines[bi]
            cls, attrs = batch.meta(n - batch.first)
            self._add(int(ids[n]), int(parents[n]), cls, attrs, pf[a:b], cv[a:b])

    def _flush_deferred(self, live: np.ndarray) -> None:
        """Every held instance's weights times the open share (and a film-borne one's
        times ``live``), masked in one pass and cut back apart."""
        if self.deferred:
            # every held instance's weights masked in one pass, then cut back apart
            sizes = [d[4].size for d in self.deferred]
            pix_all = np.concatenate([d[4] for d in self.deferred]).astype(np.int64)
            w_all = np.concatenate([np.asarray(d[5], dtype=np.float64) for d in self.deferred])
            borne = np.repeat([d[6] for d in self.deferred], sizes)
            w_all = w_all * self.open_flat[pix_all]
            w_all = np.where(borne, w_all * live[pix_all], w_all)
            np.clip(w_all, -1.0, 1.0, out=w_all)
            # what is kept, counted per instance in one pass too
            m_all = np.abs(w_all) > 1e-6
            w32 = w_all.astype(np.float32)
            # the instances below hold slices of these two arrays: read-only, so a caller that
            # wrote one instance's weights in place cannot reach its neighbours'
            # (nothing in the package writes them)
            w32.flags.writeable = False
            pix_all.flags.writeable = False
            ends = np.cumsum(sizes)
            starts = ends - sizes
            kept = np.concatenate([[0], np.cumsum(m_all)])
            n_kept = (kept[ends] - kept[starts]).tolist()
            inst = self.instances
            for (iid, parent, cls, attrs, _, _, _, own), b, e, nk in zip(
                self.deferred, starts.tolist(), ends.tolist(), n_kept, strict=True
            ):
                # each instance gets its own attrs dict: several share one template (the
                # holes of a lattice), and visibility writes per-instance values into it
                if nk == e - b:
                    inst.append(Instance(iid, parent, cls, dict(attrs), pix_all[b:e], w32[b:e]))
                    keep: Any = slice(None)
                elif nk:
                    keep = m_all[b:e]
                    inst.append(
                        Instance(iid, parent, cls, dict(attrs), pix_all[b:e][keep], w32[b:e][keep])
                    )
                else:
                    continue
                if own is not None:
                    inst[-1].own = {
                        k: np.asarray(v, dtype=np.float32)[keep] for k, v in own.items()
                    }


# ---------------------------------------------------------------------------------------------
# texture
# ---------------------------------------------------------------------------------------------


def mottle(grid: Grid, seed: int, period_m: float, cv: float, octaves: int) -> np.ndarray:
    """A thickness factor 1 + cv x fbm (flat, float64, >= 0), anchored in the world.

    ``octaves`` octaves halving down from ``period_m``, weights falling as
    sqrt(period) and normalised to unit variance (``texture.fbm``: only the octaves
    this view resolves are drawn; finer ones average out inside a pixel and are left
    out)."""
    periods = [period_m / 2.0**k for k in range(octaves)]
    weights = np.sqrt(np.array(periods) / periods[0])
    weights /= math.sqrt(float(np.sum(weights**2)))
    field, _ = texture.fbm(grid, seed, periods, weights.tolist())
    return np.maximum(1.0 + cv * field.ravel().astype(np.float64), 0.0)


# ---------------------------------------------------------------------------------------------
# label pieces of discs (added with the particles_on_film world, 2026-10-14)
# ---------------------------------------------------------------------------------------------


def _disc_label_pieces(
    grid: Grid, x_m: np.ndarray, y_m: np.ndarray, r_m: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per disc, the (pixels, coverage) ``_stamp_windows(grid, x, y, r, "paraboloid", 1)``
    marks valid, without its window of the largest disc's side round every disc.

    With every disc under ``_SUPERSAMPLE_PX`` in radius the stamp itself is used (small
    windows). Otherwise the stamp takes one sample per pixel, and a pixel is valid exactly
    where it is in the view and its centre lies within r (the paraboloid's support) or its
    coverage clip(r - dist + 0.5, 0, 1) is positive; the window, the side of the largest
    disc for all of them, adds only pixels that are neither. So each disc is evaluated on
    a window of its own side (all its valid pixels: they lie within r + 0.5 of its centre)
    cut to the view, with the stamp's arithmetic, in the stamp's (row-major) order: a hole
    larger than the view costs the view's pixels, a small one its own square. Bit for bit
    the stamp's for every disc of 1.5 px radius or more (the films world labels holes from
    3 px across); a smaller disc in a batch with large ones may differ in a pixel its
    sub-sampled stamp would weigh.
    """
    n = x_m.size
    if n == 0:
        return []
    col, row = grid.world_to_pixel(x_m, y_m)
    r = r_m / grid.pixel_m
    if float(r.max()) < _SUPERSAMPLE_PX:
        flat, _, cov, valid, _ = _stamp_windows(grid, x_m, y_m, r_m, "paraboloid", np.ones(n))
        return [(flat[k][valid[k]], cov[k][valid[k]]) for k in range(n)]
    sides = np.ceil(2.0 * r).astype(np.int64) + 3
    sub = np.array([0.5])
    j0 = np.floor(col - r - 1.0).astype(np.int64)
    i0 = np.floor(row - r - 1.0).astype(np.int64)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n):
        side = int(sides[k])
        ja, jb = max(int(j0[k]), 0), min(int(j0[k]) + side, grid.nx)
        ia, ib = max(int(i0[k]), 0), min(int(i0[k]) + side, grid.ny)
        if ja >= jb or ia >= ib:
            out.append((np.zeros(0, dtype=np.int64), np.zeros(0)))
            continue
        jj = np.arange(ja, jb, dtype=np.int64)
        ii = np.arange(ia, ib, dtype=np.int64)
        rk = r[k : k + 1]
        dx = ((jj[:, None] + sub) - col[k : k + 1, None]) / rk[:, None]
        dy = ((ii[:, None] + sub) - row[k : k + 1, None]) / rk[:, None]
        rho2 = dy[:, :, None, None] ** 2 + dx[None, None, :, :] ** 2  # (I, 1, J, 1)
        rho2 = rho2[:, 0, :, 0]
        dist_px = np.sqrt(rho2) * rk
        cov = np.clip(rk - dist_px + 0.5, 0.0, 1.0)
        valid = (rho2 < 1.0) | (cov > 0)
        flat = ii[:, None] * grid.nx + jj[None, :]
        out.append((flat[valid], cov[valid]))
    return out
