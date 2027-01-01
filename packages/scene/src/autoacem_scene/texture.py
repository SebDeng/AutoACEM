"""Procedural texture in world coordinates, with level of detail.

Amorphous supports are mottled, metal films grainy, crystalline flakes carry
bend contours. At low magnification only the scales between ~2 pixels and the
field of view can show, so texture is generated per view from the octaves in
that band only, anchored in WORLD units (a zoomed-in and a zoomed-out view of
the same place agree), and evaluated by hashing lattice nodes once and
gathering (cost ~ pixels, independent of the field of view).

Octaves finer than 2 px are not drawn; their variance, area-averaged into the
pixel, is small and is returned as ``residual_std`` so a caller may add it as
white texture if it wants.

API:

- ``hash01(ix, iy, seed)`` -> float array in [0, 1): an integer hash of lattice
  indices (no sin/mod float hashing; it is slow and platform-fragile).
- ``value_noise(grid, seed, period_m)`` -> float32 (ny, nx) zero-mean,
  unit-variance smooth noise of one octave (smoothstep interpolation of lattice
  values), evaluated by node-gather.
- ``fbm(grid, seed, periods_m, weights)`` -> (float32 field, residual_std): the
  weighted sum of the octaves whose period is >= 2 px and <= 4 x FOV.
- ``grain_field(grid, seed, grain_m)`` -> (float32 per-pixel factor, int32 grain
  id): Voronoi-like cells with a hashed brightness factor each, for the cheap
  per-grain diffraction-contrast term; cells below 2 px return the mean factor.
- ``bend_contours(grid, seed, period_m, width_frac)`` -> float32 in [0, 1]:
  thin dark bands following a smooth random field's level sets (a cheap stand-in
  for bend contours on crystalline flakes and lamellae).

Also: ``cell_network(grid, seed, cell_m, width_m, width_spread=0.0,
break_fraction=0.0)`` -> float32 coverage 0..1 of a connected net of strands
along the edges of a random cellular (Voronoi) tessellation, with junctions,
per-edge widths and missing edges (lacey carbon), and
``cell_network_distance(x_m, y_m, seed, cell_m)``, the same net's distance
measure at arbitrary world points (to ask whether a point lies on a strand).

Conventions, and why:

- The hash is splitmix64's finalizer applied twice (row index, then column
  index), on unsigned 64-bit integers: exact on every platform, and cheap
  because the row half is computed once per lattice row.
- One octave's lattice is fixed by ``(seed, period_m)``: its node values and a
  hashed sub-cell offset of its origin both derive from the seed and the period
  (in picometres), so the octaves of one :func:`fbm` call are independent and
  do not share a node at the world origin, and the same octave comes out the
  same in any view and any call that names it.
- Lattice coordinates are split into a float64 integer base and a float32
  in-view offset, so a node index stays exact millimetres from the origin while
  the per-pixel work runs in float32.
- An axis-aligned view (rotation a multiple of 90 degrees, mirrored or not)
  interpolates along its columns on the small node table and then gathers whole
  rows; a rotated view gathers the four nodes of every pixel. Both give the
  same values to float32 rounding.
- Texture is sampled at pixel centres. Octaves of 2 px and more are smooth
  enough there that the area average differs little, and the ones that are not
  are exactly those left to ``residual_std``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np

from .types import Grid

_M64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15
_C1 = 0xBF58476D1CE4E5B9
_C2 = 0x94D049BB133111EB

#: Point variance of smoothstep-interpolated iid node values, per unit node variance, is
#: (26/35)^2: in 1-D the mean of s^2 + (1 - s)^2 over a cell, s = 3t^2 - 2t^3, is 26/35.
_SMOOTH_VAR_1D = 26.0 / 35.0
#: Node values (uniform, variance 1/12) scaled so that the field has unit variance.
_NODE_SCALE = math.sqrt(12.0) / _SMOOTH_VAR_1D

#: Finest and coarsest octave drawn, in pixels and in fields of view.
MIN_PERIOD_PX = 2.0
MAX_PERIOD_FOV = 4.0


# ---------------------------------------------------------------------------------------------
# hashing
# ---------------------------------------------------------------------------------------------


def _mix_int(z: int) -> int:
    """splitmix64 finalizer on a Python int (for seeds and salts, never overflow-warns)."""
    z &= _M64
    z = ((z ^ (z >> 30)) * _C1) & _M64
    z = ((z ^ (z >> 27)) * _C2) & _M64
    return z ^ (z >> 31)


def _mix(z: np.ndarray) -> np.ndarray:
    """splitmix64 finalizer on a uint64 array (wraps modulo 2^64, in place on a copy)."""
    z = z ^ (z >> np.uint64(30))
    z *= np.uint64(_C1)
    z ^= z >> np.uint64(27)
    z *= np.uint64(_C2)
    z ^= z >> np.uint64(31)
    return z


def _u64(a: Any) -> np.ndarray:
    arr = np.asarray(a)
    if arr.dtype.kind == "f" and (not np.all(np.isfinite(arr)) or np.any(arr != np.floor(arr))):
        raise ValueError("lattice indices must be integers")
    return np.asarray(arr, dtype=np.int64).view(np.uint64)


def _seed_key(seed: int) -> int:
    return _mix_int(int(seed) ^ 0x5EED5EED5EED5EED)


def _hash_u64(ix: Any, iy: Any, key: int) -> np.ndarray:
    """64-bit hash of integer lattice indices under a mixed key; broadcasts ix against iy."""
    ux, uy = _u64(ix), _u64(iy)
    shape = np.broadcast_shapes(ux.shape, uy.shape)
    # arrays, never numpy scalars: scalar uint64 arithmetic warns on the intended wrap-around
    hy = _mix(np.atleast_1d(uy) + np.uint64(key))
    h = _mix(hy + np.atleast_1d(ux) * np.uint64(_GOLDEN))
    return h.reshape(shape)


def hash01(ix: Any, iy: Any, seed: int) -> np.ndarray:
    """Uniform float64 in [0, 1) from integer lattice indices (broadcast) and a seed.

    Negative indices are fine (they wrap as 64-bit two's complement); the result
    has 53 random bits and is identical on every platform.
    """
    h = _hash_u64(ix, iy, _seed_key(seed))
    return (h >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))


def _hash01_f32(ix: Any, iy: Any, key: int) -> np.ndarray:
    h = _hash_u64(ix, iy, key)
    return (h >> np.uint64(40)).astype(np.float32) * np.float32(1.0 / (1 << 24))


def _lattice_key(seed: int, scale_m: float, salt: int) -> int:
    """The key of one lattice: a seed, its scale (to the picometre) and what it is for."""
    pm = round(float(scale_m) * 1e12)
    return _mix_int(_mix_int(_seed_key(seed) ^ salt) + pm * _GOLDEN)


def _unit(key: int, k: int) -> float:
    return (_mix_int(key + k * _GOLDEN) >> 11) * (1.0 / (1 << 53))


# ---------------------------------------------------------------------------------------------
# lattice frames
# ---------------------------------------------------------------------------------------------


class _Frame:
    """Lattice coordinates of a view's pixel centres: X = X0 + aj j + ai i (and Y).

    ``bx``/``by`` are the integer lattice indices of the local origin (float64-exact);
    the local coordinates X - bx, Y - by are >= ``lo`` everywhere in the view.
    """

    def __init__(self, grid: Grid, scale_m: float, key: int, lo: float = 0.0) -> None:
        p = grid.pixel_m / scale_m
        c, s = math.cos(grid.rotation_rad), math.sin(grid.rotation_rad)
        m = -1.0 if grid.mirror else 1.0
        # exact zeros for axis-aligned views, so they take the separable path
        if abs(s) < 1e-12:
            s, c = 0.0, math.copysign(1.0, c)
        elif abs(c) < 1e-12:
            c, s = 0.0, math.copysign(1.0, s)
        self.ajx, self.aix = c * p, -s * m * p
        self.ajy, self.aiy = s * p, c * m * p
        ox, oy = _unit(key, 1), _unit(key, 2)
        x00, y00 = grid.pixel_to_world(0.5, 0.5)
        gx = float(x00) / scale_m + ox
        gy = float(y00) / scale_m + oy
        jj = np.array([0.0, grid.nx - 1.0, 0.0, grid.nx - 1.0])
        ii = np.array([0.0, 0.0, grid.ny - 1.0, grid.ny - 1.0])
        cx = gx + self.ajx * jj + self.aix * ii
        cy = gy + self.ajy * jj + self.aiy * ii
        self.bx = math.floor(float(cx.min()) - lo)
        self.by = math.floor(float(cy.min()) - lo)
        self.x0 = gx - self.bx
        self.y0 = gy - self.by
        self.nbx = math.floor(float(cx.max()) - self.bx) + 3
        self.nby = math.floor(float(cy.max()) - self.by) + 3
        self.nx, self.ny = grid.nx, grid.ny
        self.separable = s == 0.0
        self.transposed = c == 0.0

    def local(self) -> tuple[np.ndarray, np.ndarray]:
        """Local lattice coordinates (float32), broadcastable to (ny, nx)."""
        j = np.arange(self.nx, dtype=np.float64)
        i = np.arange(self.ny, dtype=np.float64)[:, None]
        if self.separable:
            return (
                (self.x0 + self.ajx * j).astype(np.float32)[None, :],
                (self.y0 + self.aiy * i).astype(np.float32),
            )
        if self.transposed:
            return (
                (self.x0 + self.aix * i).astype(np.float32),
                (self.y0 + self.ajy * j).astype(np.float32)[None, :],
            )
        xj = (self.x0 + self.ajx * j).astype(np.float32)[None, :]
        yj = (self.y0 + self.ajy * j).astype(np.float32)[None, :]
        xi = (self.aix * i).astype(np.float32)
        yi = (self.aiy * i).astype(np.float32)
        return xj + xi, yj + yi

    def node_values(self, key: int) -> np.ndarray:
        """Hashed uniform [0, 1) value of every node the view needs, (nby, nbx) float32."""
        ix = self.bx + np.arange(self.nbx, dtype=np.int64)[None, :]
        iy = self.by + np.arange(self.nby, dtype=np.int64)[:, None]
        return _hash01_f32(ix, iy, key)


def _smooth(f: np.ndarray) -> np.ndarray:
    """3 f^2 - 2 f^3, in place on ``f`` (float32)."""
    t = f * np.float32(-2.0)
    t += np.float32(3.0)
    t *= f
    t *= f
    return t


def _interp_sep(table: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Smoothstep interpolation of ``table`` at row coordinates x column coordinates.

    ``rows`` (m,) index axis 0 and ``cols`` (n,) axis 1; both local, >= 0. The
    columns are interpolated on the small table first, then whole rows are
    gathered, which is the cheap direction for numpy.
    """
    fc = np.floor(cols)
    kc = fc.astype(np.intp)
    sc = _smooth(cols - fc)
    left = table[:, kc]
    across = left + sc[None, :] * (table[:, kc + 1] - left)
    fr = np.floor(rows)
    kr = fr.astype(np.intp)
    sr = _smooth(rows - fr)
    diff = across[1:] - across[:-1]
    out = across[kr]
    out += sr[:, None] * diff[kr]
    return out


def _interp_gather(table: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Smoothstep interpolation of ``table`` (axis 0: y, axis 1: x) at every pixel."""
    nb = table.shape[1] - 1
    t00 = table[:-1, :-1]
    dx = (table[:-1, 1:] - t00).ravel()
    dy = (table[1:, :-1] - t00).ravel()
    dxy = (table[1:, 1:] - table[1:, :-1]).ravel() - dx
    t00 = np.ascontiguousarray(t00).ravel()
    fx = np.floor(x)
    fy = np.floor(y)
    k = fy.astype(np.intp)
    k *= nb
    k += fx.astype(np.intp)
    sx = _smooth(x - fx)
    sy = _smooth(y - fy)
    out = dxy[k]
    out *= sx
    out += dy[k]
    out *= sy
    tmp = dx[k]
    tmp *= sx
    out += tmp
    out += t00[k]
    return out


def _interp_direct(frame: _Frame, key: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Smoothstep interpolation hashing each pixel's four nodes (no table).

    For lattices finer than the pixels, where a node table would outgrow the
    image; the result is the same as the table paths, just slower per pixel.
    """
    x, y = np.broadcast_arrays(x, y)
    fx = np.floor(x)
    fy = np.floor(y)
    ix = frame.bx + fx.astype(np.int64)
    iy = frame.by + fy.astype(np.int64)
    sx = _smooth(x - fx)
    sy = _smooth(y - fy)
    h00 = _hash01_f32(ix, iy, key)
    h10 = _hash01_f32(ix + 1, iy, key)
    h01 = _hash01_f32(ix, iy + 1, key)
    h11 = _hash01_f32(ix + 1, iy + 1, key)
    low = h00 + sx * (h10 - h00)
    high = h01 + sx * (h11 - h01)
    return low + sy * (high - low)


def _octave(grid: Grid, seed: int, period_m: float, weight: float) -> np.ndarray:
    key = _lattice_key(seed, period_m, 0x0C7A7E)
    frame = _Frame(grid, period_m, key)
    scale = np.float32(_NODE_SCALE * weight)
    if frame.nbx * frame.nby > 4 * grid.nx * grid.ny + 4096:
        x, y = frame.local()
        out = _interp_direct(frame, key, x, y)
        out -= np.float32(0.5)
        out *= scale
        return np.ascontiguousarray(out, dtype=np.float32)
    table = frame.node_values(key)
    table -= np.float32(0.5)
    table *= scale
    x, y = frame.local()
    if frame.separable:
        out = _interp_sep(table, y.ravel(), x.ravel())
    elif frame.transposed:
        # x follows the rows and y the columns: interpolate the transposed table
        out = _interp_sep(np.ascontiguousarray(table.T), x.ravel(), y.ravel())
    else:
        out = _interp_gather(table, x, y)
    return np.ascontiguousarray(out, dtype=np.float32)


def value_noise(grid: Grid, seed: int, period_m: float) -> np.ndarray:
    """One octave of zero-mean, unit-variance value noise of lattice period ``period_m``.

    Node values are hashed from (seed, period, world node index) and interpolated
    with smoothstep weights at the pixel centres, so the same world point has the
    same value in every view. Unit variance holds over many cells (the node values
    are scaled by the exact point variance of smoothstep interpolation). Use
    :func:`fbm` for level of detail: this function draws its octave whatever the
    pixel size, and an octave finer than ~2 px aliases.
    """
    if not (period_m > 0.0 and math.isfinite(period_m)):
        raise ValueError("period_m must be positive and finite")
    return _octave(grid, seed, period_m, 1.0)


# ---------------------------------------------------------------------------------------------
# level of detail
# ---------------------------------------------------------------------------------------------


def _basis_integral(x: np.ndarray) -> np.ndarray:
    """Integral from -1 to x of the 1-D smoothstep basis 1 - S(|x|), S = 3t^2 - 2t^3."""
    x = np.clip(x, -1.0, 1.0)
    neg = 0.5 + x - x**3 - 0.5 * x**4
    pos = 0.5 + x - x**3 + 0.5 * x**4
    return np.where(x < 0.0, neg, pos)


@lru_cache(maxsize=256)
def _box_variance_1d(r: float) -> float:
    """Mean over offsets of sum_a (box average of node a's basis over width r)^2."""
    if r < 1e-6:
        return _SMOOTH_VAR_1D
    o = (np.arange(512) + 0.5) / 512.0
    a = np.arange(-2, math.ceil(r) + 3)[None, :]
    lo = o[:, None] - a
    w = (_basis_integral(lo + r) - _basis_integral(lo)) / r
    return float(np.mean(np.sum(w * w, axis=1)))


def box_variance_factor(period_px: float) -> float:
    """Variance left in unit-variance value noise of period ``period_px`` after a 1 px box.

    The pixel's box average is separable, so the 2-D factor is the square of the
    1-D one (exact for an axis-aligned view, close for a rotated one). It tends to
    1 for periods much longer than a pixel and falls as period^2 (in pixels) for
    much shorter ones, where a pixel averages ~1/period^2 independent cells.
    """
    r = 1.0 / float(period_px)
    return (_box_variance_1d(round(r, 6)) / _SMOOTH_VAR_1D) ** 2


def fbm(
    grid: Grid, seed: int, periods_m: Sequence[float], weights: Sequence[float]
) -> tuple[np.ndarray, float]:
    """Weighted sum of value-noise octaves, drawing only the ones this view can show.

    An octave is drawn when its period is between 2 pixels and 4 fields of view
    (the larger side). Octaves finer than 2 px are left out and their variance
    after area-averaging into a pixel is returned as ``residual_std`` (the std of
    the white texture they would add); octaves coarser than 4 fields are left out
    without a residual (they are a near-constant offset across the view). Returns
    ``(field float32 (ny, nx), residual_std)``.
    """
    periods = [float(p) for p in periods_m]
    ws = [float(w) for w in weights]
    if len(periods) != len(ws):
        raise ValueError("periods_m and weights must have the same length")
    fov = max(grid.fov_x_m, grid.fov_y_m)
    field = np.zeros(grid.shape, dtype=np.float32)
    residual_var = 0.0
    for period, w in zip(periods, ws, strict=True):
        if not (period > 0.0 and math.isfinite(period)):
            raise ValueError("every period must be positive and finite")
        if w == 0.0:
            continue
        period_px = period / grid.pixel_m
        if period_px < MIN_PERIOD_PX:
            residual_var += w * w * box_variance_factor(period_px)
        elif period <= MAX_PERIOD_FOV * fov:
            field += _octave(grid, seed, period, w)
    return field, math.sqrt(residual_var)


# ---------------------------------------------------------------------------------------------
# grains and bend contours
# ---------------------------------------------------------------------------------------------


def grain_field(grid: Grid, seed: int, grain_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Voronoi-like grains of size ``grain_m``: a hashed factor in [0, 1) and an id per pixel.

    Each cell of a world lattice of pitch ``grain_m`` holds one point, jittered
    within the middle half of the cell, and every pixel belongs to the nearest
    point. With that jitter the nearest point is always among the 2 x 2 cells
    around the pixel's nearest lattice corner, so four candidates suffice (a full
    Voronoi search needs nine). The factor is uniform in [0, 1) with mean 0.5;
    the id is a non-negative 31-bit hash of the cell, the same in every view.
    Grains below 2 px are not drawn: the factor is the mean, 0.5, and the id -1.
    """
    if not (grain_m > 0.0 and math.isfinite(grain_m)):
        raise ValueError("grain_m must be positive and finite")
    if grain_m < MIN_PERIOD_PX * grid.pixel_m:
        return (
            np.full(grid.shape, 0.5, dtype=np.float32),
            np.full(grid.shape, -1, dtype=np.int32),
        )
    key = _lattice_key(seed, grain_m, 0x6EA1)
    frame = _Frame(grid, grain_m, key, lo=0.5)
    jx = frame.node_values(key ^ 0x1) * np.float32(0.5) + np.float32(0.25)
    jy = frame.node_values(key ^ 0x2) * np.float32(0.5) + np.float32(0.25)
    nb = frame.nbx
    jx, jy = jx.ravel(), jy.ravel()
    x, y = frame.local()
    fx = np.floor(x - np.float32(0.5))
    fy = np.floor(y - np.float32(0.5))
    gx = x - fx
    gy = y - fy
    k = fy.astype(np.intp) * nb + fx.astype(np.intp)
    k = np.broadcast_to(k, grid.shape)
    best = np.full(grid.shape, np.inf, dtype=np.float32)
    best_k = np.zeros(grid.shape, dtype=np.intp)
    for ox, oy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        kk = k + (oy * nb + ox)
        dx = jx[kk] - (gx - np.float32(ox))
        dy = jy[kk] - (gy - np.float32(oy))
        dx *= dx
        dy *= dy
        dx += dy
        closer = dx < best
        np.copyto(best, dx, where=closer)
        np.copyto(best_k, kk, where=closer)
    cell = frame.node_values(key ^ 0x3).ravel()
    ix = frame.bx + np.arange(frame.nbx, dtype=np.int64)[None, :]
    iy = frame.by + np.arange(frame.nby, dtype=np.int64)[:, None]
    ids = (_hash_u64(ix, iy, key ^ 0x4) >> np.uint64(33)).astype(np.int32).ravel()
    return cell[best_k], ids[best_k]


def bend_contours(grid: Grid, seed: int, period_m: float, width_frac: float) -> np.ndarray:
    """Band strength in [0, 1] along the level sets of a smooth random field.

    The field is unit-variance value noise of period ``period_m`` (plus a weaker
    octave at period / 2.3, when it is resolved, so the bands do not follow the
    lattice); bands sit at every integer level of it (one standard deviation
    apart, at a hashed phase), so they come in nested pairs around the field's
    hills and widen where it is flat, as bend contours do where a foil bends
    gently. ``width_frac`` is the fraction of the area the bands cover (their
    integral), at most 0.5. A band thinner than a pixel is drawn one pixel wide at
    proportionally lower strength, so it keeps its integral instead of aliasing.
    Returns 1 at the centre of a band (dark in bright field, for the caller to
    scale) and 0 away from bands. A field whose period is below 2 px is not
    resolved: every pixel gets the mean, ``width_frac``.
    """
    if not (period_m > 0.0 and math.isfinite(period_m)):
        raise ValueError("period_m must be positive and finite")
    if not (0.0 < width_frac <= 0.5):
        raise ValueError("width_frac must lie in (0, 0.5]")
    if period_m < MIN_PERIOD_PX * grid.pixel_m:
        return np.full(grid.shape, width_frac, dtype=np.float32)
    f = _octave(grid, seed, period_m, 1.0)
    fine = period_m / 2.3
    norm = 1.0
    if fine >= MIN_PERIOD_PX * grid.pixel_m:
        f += _octave(grid, seed, fine, 0.4)
        norm = math.sqrt(1.0 + 0.4**2)
    phase = np.float32(_unit(_lattice_key(seed, period_m, 0xBE4D), 3))
    g = f * np.float32(1.0 / norm) + phase
    # gradient of the level in levels per pixel (central differences, one-sided at the edges)
    gx = np.empty_like(g)
    gy = np.empty_like(g)
    if grid.nx > 1:
        gx[:, 1:-1] = 0.5 * (g[:, 2:] - g[:, :-2])
        gx[:, 0] = g[:, 1] - g[:, 0]
        gx[:, -1] = g[:, -1] - g[:, -2]
    else:
        gx[:] = 0.0
    if grid.ny > 1:
        gy[1:-1] = 0.5 * (g[2:] - g[:-2])
        gy[0] = g[1] - g[0]
        gy[-1] = g[-1] - g[-2]
    else:
        gy[:] = 0.0
    grad = np.sqrt(gx * gx + gy * gy)
    e = np.abs(g - np.round(g))
    half = np.float32(15.0 / 16.0 * width_frac)
    # a band narrower than one pixel each side is widened to one pixel, its strength scaled
    half_eff = np.maximum(half, grad)
    amp = half / half_eff
    u = e / half_eff
    band = 1.0 - u * u
    np.maximum(band, 0.0, out=band)
    band *= band
    band *= amp
    return np.clip(band, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# cellular networks (lacey carbon)
# ---------------------------------------------------------------------------------------------

#: A network whose cells are smaller than this (pixels) is drawn as its mean coverage.
MIN_CELL_PX = 1.5
_NET_SALT = 0xCE11
#: Side (cells) and resolution (pixels per cell) of the patch a network's mean is measured on.
_MEAN_CELLS = 24
_MEAN_PX_PER_CELL = 24


def _pair_uniforms(k1: np.ndarray, k2: np.ndarray, key: int) -> tuple[np.ndarray, np.ndarray]:
    """Two uniforms per unordered pair of cells (an edge of the tessellation)."""
    lo = np.minimum(k1, k2)
    hi = np.maximum(k1, k2)
    h = _hash_u64(lo, hi, key)
    u1 = (h >> np.uint64(40)).astype(np.float32) * np.float32(1.0 / (1 << 24))
    u2 = ((h >> np.uint64(16)) & np.uint64(0xFFFFFF)).astype(np.float32) * np.float32(
        1.0 / (1 << 24)
    )
    return u1, u2


#: The 3 x 3 cells round a point's own, in the order the nearest-seed search visits them
#: (row by row: the order decides which of two equally near seeds counts as nearer).
_NEIGHBOURS = tuple((ox, oy) for oy in (-1, 0, 1) for ox in (-1, 0, 1))
_NEIGHBOUR_DX = np.array([ox for ox, _ in _NEIGHBOURS], dtype=np.int64)
_NEIGHBOUR_DY = np.array([oy for _, oy in _NEIGHBOURS], dtype=np.int64)


def _two_nearest_cells(
    x: np.ndarray, y: np.ndarray, table_x: np.ndarray, table_y: np.ndarray, nb: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Squared distances to the nearest and second-nearest seeds, which of ``_NEIGHBOURS``
    holds each (uint8, 0..8), and every point's own cell (column, row; intp).

    ``x``, ``y`` are local lattice coordinates (>= 1, so the 3 x 3 cells round each
    point are in the table); seed (i, j) sits at (i + table_x[j, i], j + table_y[j, i]).
    The running pair is the first two of a stable sort of the nine squared distances
    (a later seed displaces one only when strictly nearer). It is kept without masked
    copies: where cells are a few pixels wide the masks change
    every few pixels, and their branch mispredictions cost 2-4 times the arithmetic, so
    the distances are min / max and the neighbour numbers a 0 / 1 blend, which gives the
    same values bit for bit.
    """
    fx = np.floor(x)
    fy = np.floor(y)
    gx = x - fx
    gy = y - fy
    cx = fx.astype(np.intp)
    cy = fy.astype(np.intp)
    # the gathers index from the lowest neighbour (k0 >= nb + 1, so every offset is >= 0)
    base = nb + 1
    kb = cy * nb + cx - base
    tx, ty = table_x.ravel(), table_y.ravel()
    d1 = d2 = np.empty(0, dtype=np.float32)
    n1 = np.zeros(x.shape, dtype=np.uint8)
    n2 = n1
    for n, (ox, oy) in enumerate(_NEIGHBOURS):
        at = base + oy * nb + ox
        dx = tx[at:][kb]
        dx -= gx
        if ox:
            dx += np.float32(ox)
        dy = ty[at:][kb]
        dy -= gy
        if oy:
            dy += np.float32(oy)
        dx *= dx
        dy *= dy
        dx += dy  # squared distance to this seed
        if n == 0:
            d1, d2 = dx, np.full(x.shape, np.inf, dtype=np.float32)
            continue
        c1 = (dx < d1).view(np.uint8)
        c2 = (dx < d2).view(np.uint8)
        k = np.uint8(n)
        n2 = n2 + (k - n2) * c2  # this seed is second ...
        n2 = n2 + (n1 - n2) * c1  # ... unless it is first, and the old first is second
        n1 = n1 + (k - n1) * c1
        np.minimum(d2, np.maximum(d1, dx), out=d2)
        np.minimum(d1, dx, out=d1)
    return d1, d2, n1, n2, cx, cy


def _two_nearest(
    x: np.ndarray, y: np.ndarray, table_x: np.ndarray, table_y: np.ndarray, nb: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Squared distances to the nearest and second-nearest seeds, and their cell indices
    (flat into the table): :func:`_two_nearest_cells`, with the cells as table indices.
    """
    d1, d2, n1, n2, cx, cy = _two_nearest_cells(x, y, table_x, table_y, nb)
    k0 = cy * nb + cx
    off = _NEIGHBOUR_DY * nb + _NEIGHBOUR_DX
    return d1, d2, k0 + off[n1], k0 + off[n2]


def _network_tables(frame: _Frame, key: int) -> tuple[np.ndarray, np.ndarray]:
    return frame.node_values(key ^ 0x1), frame.node_values(key ^ 0x2)


def cell_network(
    grid: Grid,
    seed: int,
    cell_m: float,
    width_m: float,
    width_spread: float = 0.0,
    break_fraction: float = 0.0,
) -> np.ndarray:
    """Coverage (float32, 0..1) of strands along the edges of a random cellular tessellation.

    One seed per cell of a world lattice of pitch ``cell_m``, jittered over its
    whole cell (close to a Poisson set); the strands run where the nearest and
    second-nearest seeds are equally far, so they meet three at a time at
    junctions and enclose polygonal openings; the distance to a strand is the
    distance to the bisector of those two seeds (exact; a measure such as the
    difference of the two distances flares into wide cones where two seeds lie
    close together). The
    width varies smoothly along the net, log-normal about ``width_m`` with
    log-sd ``width_spread`` (a value-noise octave of the cell's period, so the
    strands meeting at a junction agree there), and each edge (pair of seeds) is
    missing with probability ``break_fraction`` (two openings merge into one
    larger one, so the openings span several cell sizes). A pixel's value is the box filter of the strand across it (exact for
    a straight strand crossing an axis-aligned pixel): a strand narrower than a
    pixel keeps its area as a lower coverage. Cells under ``MIN_CELL_PX`` pixels
    are not drawn: every pixel gets the network's mean coverage, measured once
    per (seed, parameters) on a resolved patch, so mass does not change with
    the pixel size.
    """
    if not (cell_m > 0.0 and math.isfinite(cell_m) and width_m >= 0.0):
        raise ValueError("cell_m must be positive and finite, width_m >= 0")
    if not (0.0 <= break_fraction < 1.0 and width_spread >= 0.0):
        raise ValueError("break_fraction must lie in [0, 1) and width_spread be >= 0")
    if cell_m < MIN_CELL_PX * grid.pixel_m:
        mean = _network_mean(seed, cell_m, width_m, width_spread, break_fraction)
        return np.full(grid.shape, mean, dtype=np.float32)
    key = _lattice_key(seed, cell_m, _NET_SALT)
    frame = _Frame(grid, cell_m, key, lo=1.0)
    table_x, table_y = _network_tables(frame, key)
    x, y = frame.local()
    x, y = (np.ascontiguousarray(a, dtype=np.float32) for a in np.broadcast_arrays(x, y))
    d1, d2, n1, n2, cx, cy = _two_nearest_cells(x, y, table_x, table_y, frame.nbx)
    del x, y
    # distance to the bisector of the two nearest seeds: (F2^2 - F1^2) / (2 |s1 - s2|)
    nb = frame.nbx
    tx, ty = table_x.ravel(), table_y.ravel()
    # the seeds' cells: the point's own plus their neighbour offsets (small integers in
    # place of divisions of the table indices; the same values)
    n1, n2 = n1.astype(np.intp), n2.astype(np.intp)
    dx1, dy1 = _NEIGHBOUR_DX[n1], _NEIGHBOUR_DY[n1]
    dx2, dy2 = _NEIGHBOUR_DX[n2], _NEIGHBOUR_DY[n2]
    k0 = cy * nb + cx
    i1 = k0 + dy1 * nb + dx1
    i2 = k0 + dy2 * nb + dx2
    sx = (dx1 - dx2).astype(np.float32)
    sx += tx[i1] - tx[i2]
    sy = (dy1 - dy2).astype(np.float32)
    sy += ty[i1] - ty[i2]
    sx *= sx
    sy *= sy
    sx += sy
    np.sqrt(sx, out=sx)
    d2 -= d1
    e = d2
    e /= np.maximum(sx, np.float32(1e-6))
    e *= np.float32(0.5 * cell_m / grid.pixel_m)  # pixels
    # presence per edge, from the pair of cells either side (absolute indices); the width
    # varies smoothly along the net (a value-noise octave of the cell's period), so the
    # strands meeting at a junction match there
    half = np.float32(0.5 * width_m / grid.pixel_m)
    if width_spread > 0.0:
        n = _octave(grid, seed ^ 0x51DE, cell_m, 1.0)
        w = np.exp(n * np.float32(width_spread)) * half  # half width, pixels
    else:
        w = np.full(grid.shape, half, dtype=np.float32)
    if break_fraction > 0.0:  # (the uniforms are >= 0: no edge breaks at 0)
        ka = (cy + dy1 + frame.by) * np.int64(1 << 32) + (cx + dx1 + frame.bx)
        kb = (cy + dy2 + frame.by) * np.int64(1 << 32) + (cx + dx2 + frame.bx)
        _, u_b = _pair_uniforms(ka, kb, key ^ 0x3)
        w[u_b < np.float32(break_fraction)] = 0.0
    # box filter of the band [-w, w] across a pixel centred at distance e
    hi = np.minimum(e + np.float32(0.5), w)
    lo = np.maximum(e - np.float32(0.5), -w)
    cov = hi - lo
    np.maximum(cov, 0.0, out=cov)
    np.minimum(cov, 1.0, out=cov)
    return cov.astype(np.float32, copy=False)


@lru_cache(maxsize=64)
def _network_mean(
    seed: int, cell_m: float, width_m: float, width_spread: float, break_fraction: float
) -> float:
    """Mean coverage of a network, measured on a resolved patch at the world origin."""
    n = _MEAN_CELLS * _MEAN_PX_PER_CELL
    g = Grid(n, n, cell_m / _MEAN_PX_PER_CELL)
    cov = cell_network(g, seed, cell_m, width_m, width_spread, break_fraction)
    return float(cov.mean(dtype=np.float64))


def cell_network_distance(x_m: Any, y_m: Any, seed: int, cell_m: float) -> np.ndarray:
    """Distance measure (metres) from world points to the nearest strand of the network.

    The quantity :func:`cell_network` thresholds against the strands' half
    widths, at any points (float64, no view): a point is on a strand of half
    width w when this is below w. Per-edge widths and breaks are not applied.
    """
    x = np.atleast_1d(np.asarray(x_m, dtype=np.float64))
    y = np.atleast_1d(np.asarray(y_m, dtype=np.float64))
    key = _lattice_key(seed, cell_m, _NET_SALT)
    # the origin offset of the lattice, as _Frame applies it
    gx = x / cell_m + _unit(key, 1)
    gy = y / cell_m + _unit(key, 2)
    ix = np.floor(gx).astype(np.int64)
    iy = np.floor(gy).astype(np.int64)
    fx, fy = gx - ix, gy - iy
    d1 = np.full(x.shape, np.inf)
    d2 = np.full(x.shape, np.inf)
    p1x, p1y, p2x, p2y = (np.zeros(x.shape) for _ in range(4))
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            jx = _hash01_f32(ix + ox, iy + oy, key ^ 0x1).astype(np.float64)
            jy = _hash01_f32(ix + ox, iy + oy, key ^ 0x2).astype(np.float64)
            sx, sy = jx + ox, jy + oy  # the seed, relative to the point's cell corner
            d = (sx - fx) ** 2 + (sy - fy) ** 2
            closer = d < d1
            second = ~closer & (d < d2)
            p2x = np.where(closer, p1x, np.where(second, sx, p2x))
            p2y = np.where(closer, p1y, np.where(second, sy, p2y))
            d2 = np.where(closer, d1, np.where(second, d, d2))
            p1x, p1y = np.where(closer, sx, p1x), np.where(closer, sy, p1y)
            d1 = np.where(closer, d, d1)
    sep = np.maximum(np.hypot(p1x - p2x, p1y - p2y), 1e-6)
    return 0.5 * (d2 - d1) / sep * cell_m


__all__ = [
    "MAX_PERIOD_FOV",
    "MIN_CELL_PX",
    "MIN_PERIOD_PX",
    "bend_contours",
    "box_variance_factor",
    "cell_network",
    "cell_network_distance",
    "fbm",
    "grain_field",
    "hash01",
    "value_noise",
]
