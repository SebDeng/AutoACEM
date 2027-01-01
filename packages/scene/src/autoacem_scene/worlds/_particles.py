"""Building blocks of the particles-on-film world (``worlds.particles_on_film``).

Kept apart from the world so each piece can be read and tested on its own:

- statistics: the inverse normal CDF (numpy has none and scipy is not a dependency),
  draws from a normal truncated to an interval, and a Poisson draw per pixel whose
  cost is one pass over the pixels whatever the mean;
- value noise at arbitrary world points: the field ``texture.value_noise`` evaluates
  at pixel centres, so a density sampled at an object and the same density
  rendered per pixel agree;
- shapes: the projected thickness of a particle lying on the support (sphere, cube on
  a face, octahedron on a face, decahedron along its five-fold axis, rod, triangular
  or hexagonal plate, irregular fragment) in its own frame, with its volume,
  projected area and reach;
- stamps: a particle's projected thickness averaged over the pixels of a window and
  normalised to its exact volume, so mass never depends on the pixel;
- fractal trees: a cluster of n units built by halving -- tunable cluster-cluster
  aggregation with a prescribed fractal dimension (the radius of gyration of every
  sub-cluster of m units is a (m / k_f)^(1 / D_f)) -- expanded top-down only as far as
  a view's pixels need, with the volume divided top-down so every level of detail
  holds the same mass;
- nearest neighbours through a bucket grid.

Every draw is a hash (``worlds.base``): nothing here holds state.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np

from ..texture import _NODE_SCALE, _hash01_f32, _lattice_key, _unit
from ..types import Grid
from . import _habits
from ._common import _box_windows, _child_hash
from .base import hash_ints, uniform_cols

# ---------------------------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------------------------

_SQRT2 = math.sqrt(2.0)

# Acklam's rational approximation of the inverse normal CDF (relative error < 1.2e-9).
_A = (-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.3577518672690,
      -30.66479806614716, 2.506628277459239)  # fmt: skip
_B = (-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972,
      -13.28068155288572)  # fmt: skip
_C = (-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734,
      4.374664141464968, 2.938163982698783)  # fmt: skip
_D = (0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416)
_P_LOW = 0.02425


def norm_cdf(z: float) -> float:
    """The standard normal CDF of a scalar (math.erf: exact to rounding)."""
    if z == math.inf:
        return 1.0
    if z == -math.inf:
        return 0.0
    return 0.5 * math.erfc(-z / _SQRT2)


def norm_ppf(u: np.ndarray) -> np.ndarray:
    """The inverse standard normal CDF of uniforms in (0, 1), float64 (Acklam)."""
    p = np.clip(np.asarray(u, dtype=np.float64), 1e-300, 1.0 - 1e-16)
    out = np.empty(p.shape)
    lo = p < _P_LOW
    hi = p > 1.0 - _P_LOW
    mid = ~(lo | hi)
    if np.any(mid):
        q = p[mid] - 0.5
        r = q * q
        num = ((((_A[0] * r + _A[1]) * r + _A[2]) * r + _A[3]) * r + _A[4]) * r + _A[5]
        den = ((((_B[0] * r + _B[1]) * r + _B[2]) * r + _B[3]) * r + _B[4]) * r + 1.0
        out[mid] = num * q / den
    for sel, sign, x in ((lo, 1.0, p), (hi, -1.0, 1.0 - p)):
        if np.any(sel):
            q = np.sqrt(-2.0 * np.log(x[sel]))
            num = ((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5]
            den = (((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1.0
            out[sel] = sign * num / den
    return out


def truncated_normal(u: np.ndarray, a: float, b: float) -> np.ndarray:
    """Standard normal draws restricted to [a, b] (a < b, either may be infinite)."""
    fa, fb = norm_cdf(a), norm_cdf(b)
    z = norm_ppf(fa + np.asarray(u, dtype=np.float64) * (fb - fa))
    lo = -math.inf if a == -math.inf else a
    hi = math.inf if b == math.inf else b
    return np.clip(z, lo, hi)


def poisson_draw(u: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """Poisson counts at uniforms ``u`` with per-element means ``lam``, int64.

    Means of 12 and more take the normal approximation with a continuity correction
    (counts of a few percent error in their spread, none in their mean); smaller ones
    the exact inverse CDF, iterated on a shrinking set of elements, so a pass over a
    whole image costs a few full-array operations however the means are spread.
    """
    u = np.asarray(u, dtype=np.float64).ravel()
    lam = np.asarray(lam, dtype=np.float64).ravel()
    out = np.zeros(u.size, dtype=np.int64)
    big = np.flatnonzero(lam >= 12.0)
    if big.size:
        z = norm_ppf(u[big])
        out[big] = np.maximum(np.floor(lam[big] + np.sqrt(lam[big]) * z + 0.5), 0.0)
    idx = np.flatnonzero((lam > 0.0) & (lam < 12.0))
    if idx.size:
        lm, uu = lam[idx], u[idx]
        term = np.exp(-lm)
        cdf = term.copy()
        k = 0
        live = np.flatnonzero(cdf <= uu)
        while live.size and k < 80:
            k += 1
            idx_l = idx[live]
            out[idx_l] = k
            term = term[live] * lm[live] / k
            cdf = cdf[live] + term
            lm, uu, idx = lm[live], uu[live], idx_l
            live = np.flatnonzero(cdf <= uu)
    return out


# ---------------------------------------------------------------------------------------------
# value noise at points (the field texture.value_noise renders at pixel centres)
# ---------------------------------------------------------------------------------------------

_OCTAVE_SALT = 0x0C7A7E


def noise_at(x_m: np.ndarray, y_m: np.ndarray, seed: int, period_m: float) -> np.ndarray:
    """Zero-mean, unit-variance value noise of lattice period ``period_m`` at world points.

    The same lattice, node values, origin offset and smoothstep weights as
    ``texture.value_noise(grid, seed, period_m)`` (which evaluates it at pixel centres
    in float32), so the two agree to float32 rounding.
    """
    key = _lattice_key(seed, period_m, _OCTAVE_SALT)
    gx = np.asarray(x_m, dtype=np.float64) / period_m + _unit(key, 1)
    gy = np.asarray(y_m, dtype=np.float64) / period_m + _unit(key, 2)
    fx, fy = np.floor(gx), np.floor(gy)
    tx, ty = gx - fx, gy - fy
    sx = tx * tx * (3.0 - 2.0 * tx)
    sy = ty * ty * (3.0 - 2.0 * ty)
    ix, iy = fx.astype(np.int64), fy.astype(np.int64)
    h00 = _hash01_f32(ix, iy, key).astype(np.float64)
    h10 = _hash01_f32(ix + 1, iy, key).astype(np.float64)
    h01 = _hash01_f32(ix, iy + 1, key).astype(np.float64)
    h11 = _hash01_f32(ix + 1, iy + 1, key).astype(np.float64)
    low = h00 + sx * (h10 - h00)
    high = h01 + sx * (h11 - h01)
    return (low + sy * (high - low) - 0.5) * _NODE_SCALE


def fbm_octaves(seed: int, octaves: int, gain: float) -> tuple[np.ndarray, np.ndarray]:
    """The amplitudes (unit total variance) and lattice angles of :func:`fbm_at`'s octaves;
    octave k's lattice is the seed's ``seed ^ (k + 1)`` one turned by the angle, period
    halving each octave (a grid rendering it per pixel turns the view by the same angle)."""
    amp = gain ** np.arange(octaves, dtype=np.float64)
    amp /= math.sqrt(float(np.sum(amp * amp)))
    ang = 2.0 * math.pi * uniform_cols(hash_ints(seed, np.arange(octaves)), 1)[:, 0]
    return amp, ang


def fbm_at(x_m: np.ndarray, y_m: np.ndarray, seed: int, period_m: float, octaves: int,
           gain: float, min_period_m: float = 0.0) -> np.ndarray:  # fmt: skip
    """Zero-mean, about unit-variance fractal value noise at world points.

    ``octaves`` octaves of :func:`noise_at` halving from ``period_m``, amplitudes falling
    by ``gain`` an octave (normalised to unit variance over all of them), each on a lattice
    turned by its own hashed angle: one octave alone is aligned with the world axes and
    its thresholded blobs are square-cornered. Octaves under ``min_period_m`` are left out
    (a view whose pixels average them away).
    """
    x = np.asarray(x_m, dtype=np.float64)
    y = np.asarray(y_m, dtype=np.float64)
    out = np.zeros(np.broadcast_shapes(x.shape, y.shape))
    amp, ang = fbm_octaves(seed, octaves, gain)
    for k in range(octaves):
        per = period_m / 2.0**k
        if per < min_period_m or amp[k] == 0.0:
            continue
        c, s = math.cos(float(ang[k])), math.sin(float(ang[k]))
        out += amp[k] * noise_at(c * x - s * y, s * x + c * y, seed ^ (k + 1), per)
    return out


# ---------------------------------------------------------------------------------------------
# shapes
# ---------------------------------------------------------------------------------------------

SPHERE, CUBE, OCTAHEDRON, DECAHEDRON, ROD, PLATE, FRAGMENT = range(7)
#: Shape names, in code order (``ParticlesOnFilmSpec.shape_<name>`` weights them).
SHAPES = ("sphere", "cube", "octahedron", "decahedron", "rod", "plate", "fragment")
# particles_on_film presets (2026-10-15): two habits appended, codes 7 and 8 (geometry in
# ``_habits``): a rhombic dodecahedron on a {110} face and a coffin-shaped prism (a slab
# with no taper). Appended with zero default weight, the cumulative shape draw is unchanged.
RHOMBIC_DODECAHEDRON, COFFIN = _habits.RHOMBIC_DODECAHEDRON, _habits.COFFIN
SHAPES = SHAPES + _habits.NAMES

_TRI_K = math.sqrt(3.0) / 4.0  # triangle area / edge^2
_HEX_K = 1.5 * math.sqrt(3.0)  # hexagon area / edge^2
_SIN36, _COS36 = math.sin(math.pi / 5), math.cos(math.pi / 5)
#: A decahedron along its five-fold axis: the waist pentagon's circumradius R = e / (2 sin 36)
#: and the axis e (five tetrahedra round a common edge), so V = A_pentagon e / 3.
_PENT_AREA = 2.5 * math.sin(2 * math.pi / 5)  # pentagon area / R^2
_DECA_V = _PENT_AREA / (4 * _SIN36 * _SIN36) / 3.0  # volume / e^3
_OCTA_V = math.sqrt(2.0) / 3.0  # volume / e^3
#: Fragment outlines: this many vertices, star-shaped (radii jittered about 1).
FRAGMENT_VERTICES = 7


class Shapes(NamedTuple):
    """Per-particle geometry (arrays of n) of particles lying flat, in metres.

    ``code`` (``SPHERE`` ... ``FRAGMENT``); ``p`` (n, 4) the shape's own numbers:
    sphere (r); cube (half edge); octahedron (inradius of its face triangle, height
    between the faces); decahedron (inradius of the waist pentagon, axis); rod (radius,
    half length of the cylinder); plate (inradius of its polygon, thickness, sides 3 or
    6); fragment (scale R, thickness t0, sqrt of its elongation, bevel); ``radii`` (n, m) the
    fragment outline's vertex radii in units of R (ones for the others); ``ext`` the
    reach from the centre (circumradius); ``area`` the projected area; ``tmax`` the
    largest projected thickness.
    """

    code: np.ndarray
    p: np.ndarray
    radii: np.ndarray
    ext: np.ndarray
    area: np.ndarray
    tmax: np.ndarray


def fragment_volume_factor(bevel: float) -> float:
    """A fragment's volume over (projected area x largest thickness): its profile is flat
    on top and thins linearly to 0 over the outer ``bevel`` of every ray (a cut, milled
    grain), so the factor is int_0^1 2 g min(1, (1 - g) / b) dg = 1 - b + b^2 / 3."""
    b = min(max(float(bevel), 1e-6), 1.0)
    return 1.0 - b + b * b / 3.0


def shapes_from_volume(
    code: np.ndarray,
    vol_m3: np.ndarray,
    aspect: np.ndarray,
    u: np.ndarray,
    jitter: float = 0.3,
    bevel: float = 0.3,
) -> Shapes:
    """The geometry of particles of volume ``vol_m3`` (equivalent-sphere volume).

    ``aspect`` is a rod's length over its diameter, a plate's edge over its thickness, a
    fragment's elongation (>= 1), and a fragment's thickness over its size in ``u[:, 0]``
    (already scaled to the spec's range); ``u[:, 1]`` picks a plate's sides (< 0.5:
    triangle) given as the triangle share already compared; ``u[:, 2:]`` the fragment's
    vertex jitter in [-1, 1], its radii 1 +- ``jitter``; ``bevel`` the share of a
    fragment's radius over which its edge thins (see :func:`fragment_volume_factor`).
    """
    n = code.size
    v = np.asarray(vol_m3, dtype=np.float64)
    p = np.zeros((n, 4))
    radii = np.ones((n, FRAGMENT_VERTICES))
    ext = np.zeros(n)
    area = np.zeros(n)
    tmax = np.zeros(n)
    s = code == SPHERE
    r = np.cbrt(3.0 * v[s] / (4.0 * math.pi))
    p[s, 0], ext[s], area[s], tmax[s] = r, r, math.pi * r * r, 2.0 * r
    s = code == CUBE
    a = np.cbrt(v[s])
    p[s, 0], ext[s], area[s], tmax[s] = a / 2, a / math.sqrt(2.0), a * a, a
    s = code == OCTAHEDRON
    e = np.cbrt(v[s] / _OCTA_V)
    p[s, 0] = e / (2.0 * math.sqrt(3.0))
    p[s, 1] = e * math.sqrt(2.0 / 3.0)
    ext[s], area[s], tmax[s] = e / math.sqrt(3.0), math.sqrt(3.0) / 2.0 * e * e, p[s, 1]
    s = code == DECAHEDRON
    e = np.cbrt(v[s] / _DECA_V)
    big_r = e / (2.0 * _SIN36)
    p[s, 0], p[s, 1] = big_r * _COS36, e
    ext[s], area[s], tmax[s] = big_r, _PENT_AREA * big_r * big_r, e
    s = code == ROD
    asp = np.maximum(aspect[s], 1.0)
    r = np.cbrt(v[s] / (math.pi * (2.0 * asp - 2.0 / 3.0)))
    p[s, 0], p[s, 1] = r, (asp - 1.0) * r
    ext[s], area[s], tmax[s] = asp * r, 4.0 * r * (asp - 1.0) * r + math.pi * r * r, 2.0 * r
    s = code == PLATE
    asp = np.maximum(aspect[s], 1.0)
    tri = u[s, 1] < 0.5
    k = np.where(tri, _TRI_K, _HEX_K)
    e = np.cbrt(v[s] * asp / k)
    sides = np.where(tri, 3.0, 6.0)
    p[s, 0] = e / (2.0 * np.tan(math.pi / sides))
    p[s, 1], p[s, 2] = e / asp, sides
    ext[s], area[s], tmax[s] = e / (2.0 * np.sin(math.pi / sides)), k * e * e, e / asp
    s = code == FRAGMENT
    if np.any(s):
        jit = u[s, 2 : 2 + FRAGMENT_VERTICES]
        rad = np.maximum(1.0 + jitter * jit, 0.05)  # star-shaped about the scale
        radii[s] = rad
        a1 = 0.5 * math.sin(2 * math.pi / FRAGMENT_VERTICES) * np.sum(
            rad * np.roll(rad, -1, axis=1), axis=1
        )
        flat = u[s, 0]
        asp = np.maximum(aspect[s], 1.0)
        kb = fragment_volume_factor(bevel)
        big_r = np.cbrt(v[s] / (2.0 * flat * a1 * kb))
        p[s, 0], p[s, 1], p[s, 2] = big_r, 2.0 * flat * big_r, np.sqrt(asp)
        p[s, 3] = min(max(float(bevel), 1e-6), 1.0)
        ext[s] = big_r * rad.max(axis=1) * np.sqrt(asp)
        area[s], tmax[s] = a1 * big_r * big_r, 2.0 * flat * big_r
    # particles_on_film presets: the habits (u[:, 0] a coffin's thickness over its width,
    # u[:, 1] its taper)
    for c in (RHOMBIC_DODECAHEDRON, COFFIN):
        s = code == c
        if np.any(s):
            p[s], ext[s], area[s], tmax[s] = _habits.shape_params(c, v[s], aspect[s], u[s, 0],
                                                                  u[s, 1])  # fmt: skip
    return Shapes(code, p, radii, ext, area, tmax)


def _polygon_gauge(u: np.ndarray, v: np.ndarray, sides: int, offset: float) -> np.ndarray:
    """max_k n_k . (u, v) over a regular polygon's edge normals (angles offset + 2 pi k / sides)."""
    g = None
    for k in range(sides):
        ang = offset + 2.0 * math.pi * k / sides
        d = math.cos(ang) * u + math.sin(ang) * v
        g = d if g is None else np.maximum(g, d)
    assert g is not None
    return g


def thickness(sh: Shapes, rows: np.ndarray, u: np.ndarray, v: np.ndarray, scale: float = 1.0
              ) -> np.ndarray:  # fmt: skip
    """Projected thickness (m) at points (u, v) (n, m) of the particles ``rows`` of ``sh``,
    in each particle's own frame (all rows of one shape code). ``scale`` shrinks the shape
    about its centre (a core inside its shell): thickness scale x t(p / scale)."""
    code = int(sh.code[rows[0]])
    p = sh.p[rows] * scale
    if code >= RHOMBIC_DODECAHEDRON:  # particles_on_film presets: the habits (p all lengths)
        return _habits.thickness(code, p, u, v)
    if code == SPHERE:
        r = p[:, :1]
        return 2.0 * np.sqrt(np.maximum(r * r - u * u - v * v, 0.0))
    if code == CUBE:
        h = p[:, :1]
        return np.where((np.abs(u) <= h) & (np.abs(v) <= h), 2.0 * h, 0.0)
    if code == OCTAHEDRON:
        ri, hh = p[:, :1], p[:, 1:2]
        gp = _polygon_gauge(u, v, 3, math.pi / 2) / ri
        gm = _polygon_gauge(-u, -v, 3, math.pi / 2) / ri
        t = np.minimum(1.0, 2.0 - gm) - np.maximum(0.0, gp - 1.0)
        return hh * np.maximum(t, 0.0)
    if code == DECAHEDRON:
        ri, hh = p[:, :1], p[:, 1:2]
        return hh * np.maximum(1.0 - _polygon_gauge(u, v, 5, math.pi / 2) / ri, 0.0)
    if code == ROD:
        r, c = p[:, :1], p[:, 1:2]
        du = np.maximum(np.abs(u) - c, 0.0)
        return 2.0 * np.sqrt(np.maximum(r * r - du * du - v * v, 0.0))
    if code == PLATE:
        ri, t, sides = p[:, :1], p[:, 1:2], sh.p[rows, 2:3]
        g3 = _polygon_gauge(u, v, 3, math.pi / 2)
        g6 = np.maximum(g3, _polygon_gauge(u, v, 3, -math.pi / 2))
        g = np.where(sides < 4.5, g3, g6) / ri
        return np.where(g <= 1.0, t, 0.0)
    # fragment: a flat top t0 thinning linearly over the outer ``bevel`` of every ray (a
    # cut grain's facets, not a pillow) over a star-shaped polygon (vertex k at angle
    # k 2 pi / m and radius R rad_k), stretched by sqrt(elongation); g is a point's radius
    # over the outline's along its ray, which on sector k's edge line a x + b y = 1 (units of
    # R) is a x + b y. Only points inside the outline's circumscribed disc are evaluated.
    big_r, t0, sq, bev = p[:, 0], p[:, 1], sh.p[rows, 2], sh.p[rows, 3]
    up, vp = u / sq[:, None], v * sq[:, None]
    m = FRAGMENT_VERTICES
    step = 2.0 * math.pi / m
    rad = sh.radii[rows]
    r2 = up * up + vp * vp
    out = np.zeros(r2.shape)
    lim = (big_r * rad.max(axis=1)) ** 2
    sel = np.flatnonzero(r2 < lim[:, None])
    if sel.size == 0:
        return out
    row = sel // r2.shape[1]
    us, vs = up.reshape(-1)[sel], vp.reshape(-1)[sel]
    k = np.floor(np.arctan2(vs, us) * (1.0 / step)).astype(np.int64) % m
    th = np.arange(m + 1) * step
    c, s = np.cos(th), np.sin(th)
    ra, rb = rad[row, k], rad[row, (k + 1) % m]
    x0, y0, x1, y1 = ra * c[k], ra * s[k], rb * c[k + 1], rb * s[k + 1]
    g = ((y1 - y0) * us + (x0 - x1) * vs) / ((x0 * y1 - x1 * y0) * big_r[row])
    out.reshape(-1)[sel] = t0[row] * np.clip((1.0 - g) / bev[row], 0.0, 1.0)
    return out


# ---------------------------------------------------------------------------------------------
# stamps
# ---------------------------------------------------------------------------------------------


class Stamp(NamedTuple):
    """Windows of n objects: ``flat`` (n, k) pixel indices (clipped into the view),
    ``valid`` (n, k) whether the pixel is in the view and touched, ``weight`` (n, k) the
    share of the object's volume on each pixel (rows sum to 1 over the whole window,
    pixels outside the view included), ``cover`` (n, k) the share of each pixel the
    object covers, and, for a core-shell object, ``core`` (n, k) the core's own shares."""

    flat: np.ndarray
    valid: np.ndarray
    weight: np.ndarray
    cover: np.ndarray
    core: np.ndarray | None = None


def _window(grid: Grid, col: np.ndarray, row: np.ndarray, ext_px: np.ndarray) -> tuple:
    """Square windows of pixels round objects reaching ``ext_px``: every pixel a point within
    the reach lies in (columns floor(col - ext) .. floor(col + ext), at most ceil(2 ext) + 1
    of them), one common side for all."""
    side = math.ceil(2.0 * float(ext_px.max())) + 2
    j0 = np.floor(col - ext_px).astype(np.int64)
    i0 = np.floor(row - ext_px).astype(np.int64)
    offs = np.arange(side)
    jj = j0[:, None] + offs
    ii = i0[:, None] + offs
    vj = (jj >= 0) & (jj < grid.nx)
    vi = (ii >= 0) & (ii < grid.ny)
    inview = (vi[:, :, None] & vj[:, None, :]).reshape(col.size, side * side)
    flat = (
        np.clip(ii, 0, grid.ny - 1)[:, :, None] * grid.nx + np.clip(jj, 0, grid.nx - 1)[:, None, :]
    ).reshape(col.size, side * side)
    return side, jj, ii, flat, inview


def box_stamp(grid: Grid, x: np.ndarray, y: np.ndarray, area_m2: np.ndarray) -> Stamp:
    """Unresolved objects as view-aligned squares of their projected area (exact overlap):
    up to a pixel across in a 2 x 2 window, larger ones in their own."""
    side = np.sqrt(np.maximum(area_m2, 1e-40))
    if float(side.max(initial=0.0)) <= grid.pixel_m:
        return _box2(grid, x, y, side)
    flat, cov, valid = _box_windows(grid, x, y, side)
    tot = (side / grid.pixel_m) ** 2
    return Stamp(flat, valid, cov / tot[:, None], cov)


def _box2(grid: Grid, x: np.ndarray, y: np.ndarray, side_m: np.ndarray) -> Stamp:
    """Squares at most a pixel across: their exact overlap with the 2 x 2 pixels round them."""
    col, row = grid.world_to_pixel(x, y)
    s = side_m / grid.pixel_m
    c0, r0 = col - 0.5 * s, row - 0.5 * s
    j = np.floor(c0).astype(np.int64)
    i = np.floor(r0).astype(np.int64)
    fx = np.clip(j + 1.0 - c0, 0.0, s)  # the part of the square in column j
    fy = np.clip(i + 1.0 - r0, 0.0, s)
    ox = np.stack([fx, s - fx], 1)
    oy = np.stack([fy, s - fy], 1)
    cov = (oy[:, :, None] * ox[:, None, :]).reshape(-1, 4)
    jj = j[:, None] + np.array([0, 1, 0, 1])
    ii = i[:, None] + np.array([0, 0, 1, 1])
    valid = (jj >= 0) & (jj < grid.nx) & (ii >= 0) & (ii < grid.ny) & (cov > 0.0)
    flat = np.clip(ii, 0, grid.ny - 1) * grid.nx + np.clip(jj, 0, grid.nx - 1)
    tot = np.maximum(s * s, 1e-300)
    return Stamp(flat, valid, cov / tot[:, None], cov)


def round_stamp(
    grid: Grid, x: np.ndarray, y: np.ndarray, r_m: np.ndarray
) -> tuple[Stamp, np.ndarray]:
    """Small resolved objects (a few pixels) as spheres of their projected area, sampled at
    the pixel centres; the cover is the pixel's area within the disc (a one-pixel ramp).
    Returns the stamp and whether any pixel centre fell inside (else box it)."""
    col, row = grid.world_to_pixel(x, y)
    r = r_m / grid.pixel_m
    side, jj, ii, flat, inview = _window(grid, col, row, r)
    dx = (jj + 0.5) - col[:, None]
    dy = (ii + 0.5) - row[:, None]
    d2 = dy[:, :, None] ** 2 + dx[:, None, :] ** 2
    rr = r[:, None, None]
    t = np.sqrt(np.maximum(rr * rr - d2, 0.0)).reshape(col.size, side * side)
    cov = np.clip(rr - np.sqrt(d2) + 0.5, 0.0, 1.0).reshape(col.size, side * side)
    tot = t.sum(axis=1)
    w = t / np.maximum(tot, 1e-300)[:, None]
    valid = inview & (t > 0.0)
    return Stamp(flat, valid, w, cov), tot > 0.0


def shape_stamp(
    grid: Grid,
    x: np.ndarray,
    y: np.ndarray,
    theta: np.ndarray,
    sh: Shapes,
    rows: np.ndarray,
    core_scale: np.ndarray | None = None,
    fine: bool = True,
    edges: bool = False,
) -> tuple[Stamp, np.ndarray]:
    """Resolved particles of ONE shape code: thickness on q x q samples per pixel (q = 2 below
    5 px of reach while ``fine``, 1 otherwise), averaged per pixel, normalised to the
    volume; with ``edges`` (and one sample a pixel) the pixels the outline crosses take
    the mean of 4 x 4 samples instead (an area average there, the large particles'
    path). With ``core_scale`` the core (the shape scaled about its centre) gets its own
    shares and ``weight`` holds the shell's. Returns the stamp and whether any sample hit
    (one that missed every sample must be deposited another way)."""
    col, row = grid.world_to_pixel(x, y)
    p = grid.pixel_m
    ext = sh.ext[rows] / p
    q = 2 if fine and float(ext.max()) < 5.0 else 1
    side, jj, ii, flat, inview = _window(grid, col, row, ext)
    sub = (np.arange(q) + 0.5) / q
    n = rows.size
    sx = ((jj[:, :, None] + sub) - col[:, None, None]).reshape(n, side * q)  # (n, side q)
    sy = ((ii[:, :, None] + sub) - row[:, None, None]).reshape(n, side * q)
    # pixel offsets -> world (rotation, mirror) -> particle frame: angle rot - theta
    m = -1.0 if grid.mirror else 1.0
    phi = grid.rotation_rad - theta
    c, s = np.cos(phi)[:, None, None], np.sin(phi)[:, None, None]
    dx = sx[:, None, :] * p
    dy = sy[:, :, None] * (m * p)
    u = (c * dx - s * dy).reshape(n, -1)
    v = (s * dx + c * dy).reshape(n, -1)
    t = thickness(sh, rows, u, v)
    hit_s = t > 0.0
    t = t.reshape(n, side, q, side, q).sum(axis=(2, 4)).reshape(n, side * side)
    cover = hit_s.reshape(n, side, q, side, q).mean(axis=(2, 4)).reshape(n, side * side)
    if edges and q == 1:
        inside = hit_s.reshape(n, side, side)
        pad = np.pad(inside, ((0, 0), (1, 1), (1, 1)))
        ring = ((pad[:, 1:-1, 1:-1] != pad[:, :-2, 1:-1]) | (pad[:, 1:-1, 1:-1] != pad[:, 2:, 1:-1])
                | (pad[:, 1:-1, 1:-1] != pad[:, 1:-1, :-2])
                | (pad[:, 1:-1, 1:-1] != pad[:, 1:-1, 2:]))  # fmt: skip
        k, a = np.nonzero(ring.reshape(n, side * side))
        if k.size:
            o = (np.arange(4) + 0.5) / 4.0 - 0.5
            ox = np.tile(o, 4)[None, :] * p
            oy = np.repeat(o, 4)[None, :] * (m * p)
            ck, sk = np.cos(phi[k])[:, None], np.sin(phi[k])[:, None]
            eu = u[k, a][:, None] + ck * ox - sk * oy
            ev = v[k, a][:, None] + sk * ox + ck * oy
            te = thickness(sh, rows[k], eu, ev)
            t[k, a] = te.mean(axis=1)
            cover[k, a] = (te > 0.0).mean(axis=1)
    tot = t.sum(axis=1)
    hit = tot > 0.0
    core = None
    if core_scale is not None:
        tc = np.zeros_like(u)
        sel = np.flatnonzero(core_scale > 0.0)
        if sel.size:
            sc = core_scale[sel][:, None]
            tc[sel] = sc * thickness(sh, rows[sel], u[sel] / sc, v[sel] / sc)
        tc = tc.reshape(n, side, q, side, q).sum(axis=(2, 4)).reshape(n, side * side)
        tot_c = tc.sum(axis=1)
        core = tc / np.maximum(tot_c, 1e-300)[:, None]
        shell = np.maximum(t - tc, 0.0)
        tot_s = shell.sum(axis=1)
        w = shell / np.maximum(tot_s, 1e-300)[:, None]
    else:
        w = t / np.maximum(tot, 1e-300)[:, None]
    valid = inview & (t > 0.0)
    return Stamp(flat, valid, w, cover, core), hit


class Entries(NamedTuple):
    """Sparse stamp entries of several objects: the object (row) of each entry, its pixel,
    its share of the object's volume (``weight``), the share of the pixel it covers, and a
    core-shell object's core share (``core``, or None)."""

    row: np.ndarray
    flat: np.ndarray
    weight: np.ndarray
    cover: np.ndarray
    core: np.ndarray | None = None


def stamp_rows(st: Stamp, keep: np.ndarray) -> Stamp:
    """The stamp of the objects ``keep`` selects (a boolean or index array)."""
    return Stamp(st.flat[keep], st.valid[keep], st.weight[keep], st.cover[keep],
                 None if st.core is None else st.core[keep])  # fmt: skip


def stamp_entries(st: Stamp) -> Entries:
    """A window stamp's valid entries."""
    rows = np.nonzero(st.valid)[0]
    core = None if st.core is None else st.core[st.valid]
    return Entries(rows, st.flat[st.valid], st.weight[st.valid], st.cover[st.valid], core)


def shape_entries_clipped(
    grid: Grid,
    x: np.ndarray,
    y: np.ndarray,
    theta: np.ndarray,
    sh: Shapes,
    rows: np.ndarray,
    vol: np.ndarray,
    core_scale: np.ndarray | None = None,
) -> Entries:
    """Large particles (many pixels across), each on its window cut to the view: thickness
    at the pixel centres, normalised by the shape's exact volume (the integral of its
    thickness), so a particle larger than the view costs the view's pixels, not its square,
    and its mass in the view is its own to the sampling error of a pixel at its rim."""
    p = grid.pixel_m
    m = -1.0 if grid.mirror else 1.0
    col, row = grid.world_to_pixel(x, y)
    out_r, out_f, out_w, out_c, out_k = [], [], [], [], []
    for q in range(rows.size):
        ext = sh.ext[rows[q]] / p
        ja = max(math.floor(col[q] - ext) - 1, 0)
        jb = min(math.ceil(col[q] + ext) + 2, grid.nx)
        ia = max(math.floor(row[q] - ext) - 1, 0)
        ib = min(math.ceil(row[q] + ext) + 2, grid.ny)
        if ja >= jb or ia >= ib:
            continue
        dx = (np.arange(ja, jb) + 0.5 - col[q]) * p
        dy = (np.arange(ia, ib) + 0.5 - row[q]) * (m * p)
        phi = grid.rotation_rad - theta[q]
        c, s = math.cos(phi), math.sin(phi)
        u = (c * dx[None, :] - s * dy[:, None]).reshape(1, -1)
        v = (s * dx[None, :] + c * dy[:, None]).reshape(1, -1)
        r1 = rows[q : q + 1]
        t = thickness(sh, r1, u, v)[0]
        if not np.any(t > 0.0):
            continue
        # the pixels the outline crosses: their mean over 4 x 4 samples (an area average,
        # the outline's partial coverage), the rest at their centres
        inside = (t > 0.0).reshape(ib - ia, jb - ja)
        code = int(sh.code[rows[q]])
        if code >= RHOMBIC_DODECAHEDRON:  # particles_on_film presets: a habit's true ring
            pad = _habits.outline_ring(code, sh.p[r1], c, s, float(col[q]), float(row[q]), p, m,
                                       ia, ib, ja, jb)  # fmt: skip
            pad[1:-1, 1:-1] = inside
        else:
            pad = np.pad(inside, 1, mode="edge")
        edge = ((pad[1:-1, 1:-1] != pad[:-2, 1:-1]) | (pad[1:-1, 1:-1] != pad[2:, 1:-1])
                | (pad[1:-1, 1:-1] != pad[1:-1, :-2]) | (pad[1:-1, 1:-1] != pad[1:-1, 2:])).ravel()
        cover = (t > 0.0).astype(np.float64)
        e_idx = np.flatnonzero(edge)
        if e_idx.size:
            sub = (np.arange(4) + 0.5) / 4.0 - 0.5
            sx = (sub[None, :, None] * np.ones(4)[None, None, :]).reshape(1, 16) * p
            sy = (np.ones(4)[None, :, None] * sub[None, None, :]).reshape(1, 16) * (m * p)
            eu = u[0, e_idx][:, None] + c * sx - s * sy
            ev = v[0, e_idx][:, None] + s * sx + c * sy
            te = thickness(sh, np.repeat(r1, e_idx.size), eu, ev)
            t[e_idx] = te.mean(axis=1)
            cover[e_idx] = (te > 0.0).mean(axis=1)
        hit = t > 0.0
        flat = (np.arange(ia, ib)[:, None] * grid.nx + np.arange(ja, jb)[None, :]).ravel()
        k = None
        if core_scale is not None and core_scale[q] > 0.0:
            sc = float(core_scale[q])
            tc = sc * thickness(sh, r1, u / sc, v / sc)[0]
            v_core = sc**3 * vol[q]
            shell = np.maximum(t - tc, 0.0)
            w = shell * (p * p) / max(vol[q] - v_core, 1e-300)
            k = tc[hit] * (p * p) / max(v_core, 1e-300)
        else:
            w = t * (p * p) / max(vol[q], 1e-300)
        out_r.append(np.full(int(hit.sum()), q, dtype=np.int64))
        out_f.append(flat[hit])
        out_w.append(w[hit])
        out_c.append(cover[hit])
        out_k.append(k if k is not None else np.zeros(int(hit.sum())))
    if not out_r:
        z = np.zeros(0)
        return Entries(z.astype(np.int64), z.astype(np.int64), z, z, None)
    core = np.concatenate(out_k) if core_scale is not None else None
    return Entries(np.concatenate(out_r), np.concatenate(out_f), np.concatenate(out_w),
                   np.concatenate(out_c), core)  # fmt: skip


# ---------------------------------------------------------------------------------------------
# fractal trees
# ---------------------------------------------------------------------------------------------


def rg(n: np.ndarray, a: np.ndarray, df: float, kf: float) -> np.ndarray:
    """Radius of gyration of a cluster of n units of radius a: a (n / k_f)^(1 / D_f), and
    sqrt(3/5) a for one unit (a sphere's own)."""
    n = np.asarray(n, dtype=np.float64)
    return np.where(n > 1.5, a * (np.maximum(n, 1.0) / kf) ** (1.0 / df), math.sqrt(0.6) * a)


def _separation(df: float) -> float:
    """The separation of an even split's halves, in the node's radii of gyration."""
    return 2.0 * math.sqrt(max(1.0 - 2.0 ** (-2.0 / df), 1e-6))


def extent_factor(df: float) -> float:
    """An upper bound of a halving tree's reach from its centre of mass, in radii of
    gyration: the children of a node lie at most 2/3 of an even split's separation from it
    (``expand`` holds an uneven split there), the radii of gyration fall by about
    2^(-1/D_f) a level, and the sum of the series, with a margin of 1.1, is this (fully
    expanded trees of 2-3000 units, D_f 1-3, split sd 0-2: at most 0.88 of the series)."""
    return 1.1 * (2.0 / 3.0) * _separation(df) / (1.0 - 2.0 ** (-1.0 / df))


class Nodes(NamedTuple):
    """The nodes a tree expansion stopped at: centre of mass (x, y), number of units n,
    volume, hash, the root they belong to, and their first unit's index (``lo``: a unit's
    index within its tree, which a leaf is identified by)."""

    x: np.ndarray
    y: np.ndarray
    n: np.ndarray
    vol: np.ndarray
    h: np.ndarray
    root: np.ndarray
    lo: np.ndarray


def _take(arrays: tuple[Any, ...], sel: np.ndarray) -> list[Any]:
    """The same selection of several arrays."""
    return [a[sel] for a in arrays]


def expand(
    x: np.ndarray,
    y: np.ndarray,
    n: np.ndarray,
    vol: np.ndarray,
    h: np.ndarray,
    a: np.ndarray,
    df: float,
    kf: float,
    split_sd: np.ndarray,
    stop_rg: float | np.ndarray,
    bounds: tuple[float, float, float, float] | None,
    leaf_reach: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> Nodes:
    """Expand halving trees from their roots down to the nodes a view needs.

    A node of n units splits into n // 2 and n - n // 2; the two halves' centres of mass
    lie a separation d apart along a hashed 3D direction (projected), d set so that the
    node's radius of gyration is ``rg(n)`` (the unit-mass formula, with the halves'
    volumes as masses), and the volume divides as n1 e^e : n2 e^-e, e normal with
    ``split_sd`` (so units differ in size while every level holds the node's volume). A
    node stops when it is one unit or its radius of gyration is at most ``stop_rg`` (a
    number, or one per root); a
    node whose reach (``extent_factor`` radii of gyration plus ``leaf_reach(volume, root)``,
    a bound on how far a unit of that node's volume reaches from its own centre) misses
    ``bounds`` is dropped. Every number of a node comes from its own hash and its
    parent's numbers, so two views expanding the same tree agree on every node they share.
    """
    ef = extent_factor(df)
    lim = (2.0 / 3.0) * _separation(df)
    root = np.arange(x.size)
    lo = np.zeros(x.size, dtype=np.int64)
    n = np.asarray(n, dtype=np.int64)
    out: list[tuple[np.ndarray, ...]] = []
    cur: tuple[Any, ...] = (np.asarray(x, np.float64), np.asarray(y, np.float64), n,
           np.asarray(vol, np.float64), np.asarray(h, np.uint64), root, lo)  # fmt: skip
    for _ in range(64):
        cx, cy, cn, cv, ch, cr, cl = cur
        if cx.size == 0:
            break
        g = rg(cn, a[cr], df, kf)
        if bounds is not None:
            reach = np.where(cn > 1, ef * g, 0.0) + leaf_reach(cv, cr)
            keep = (cx + reach > bounds[0]) & (cx - reach < bounds[2])
            keep &= (cy + reach > bounds[1]) & (cy - reach < bounds[3])
            if not keep.all():
                cx, cy, cn, cv, ch, cr, cl, g = _take((cx, cy, cn, cv, ch, cr, cl, g), keep)
        stop = (cn <= 1) | (g <= (stop_rg[cr] if isinstance(stop_rg, np.ndarray) else stop_rg))
        if np.any(stop):
            out.append(tuple(z[stop] for z in (cx, cy, cn, cv, ch, cr, cl)))
        go = ~stop
        if not np.any(go):
            break
        cx, cy, cn, cv, ch, cr, cl, g = _take((cx, cy, cn, cv, ch, cr, cl, g), go)
        n1 = cn // 2
        n2 = cn - n1
        u = uniform_cols(ch ^ np.uint64(0x5917), 3)
        eps = split_sd[cr] * norm_ppf(u[:, 2])
        e1, e2 = n1 * np.exp(eps), n2 * np.exp(-eps)
        w1 = e1 / (e1 + e2)
        aa = a[cr]
        g1, g2 = rg(n1, aa, df, kf), rg(n2, aa, df, kf)
        # Rg(n)^2 = (V1 g1^2 + V2 g2^2) / V + w1 w2 d^2 (masses as volume shares)
        d2 = (g * g - (w1 * g1 * g1 + (1.0 - w1) * g2 * g2)) / np.maximum(w1 * (1.0 - w1), 1e-12)
        # neither child lies farther than 2/3 of an even split's separation from the node's
        # centre (what extent_factor sums): an uneven split, whose light half would sit
        # ~1 / sqrt(w1) farther out, keeps its spread within the bound views cull by
        d = np.minimum(np.sqrt(np.maximum(d2, 0.0)), lim * g / np.maximum(w1, 1.0 - w1))
        cost = 2.0 * u[:, 0] - 1.0
        sint = np.sqrt(np.maximum(1.0 - cost * cost, 0.0))
        phi = 2.0 * math.pi * u[:, 1]
        ox, oy = d * sint * np.cos(phi), d * sint * np.sin(phi)
        left = (cx - (1.0 - w1) * ox, cy - (1.0 - w1) * oy, n1, cv * w1,
                _child_hash(ch, np.ones(ch.size, np.int64)), cr, cl)  # fmt: skip
        right = (cx + w1 * ox, cy + w1 * oy, n2, cv * (1.0 - w1),
                 _child_hash(ch, np.full(ch.size, 2, np.int64)), cr, cl + n1)  # fmt: skip
        cur = tuple(np.concatenate([lz, rz]) for lz, rz in zip(left, right, strict=True))
    if not out:
        z = np.zeros(0)
        return Nodes(z, z, z.astype(np.int64), z, z.astype(np.uint64), z.astype(np.int64),
                     z.astype(np.int64))  # fmt: skip
    cols = [np.concatenate([o[k] for o in out]) for k in range(7)]
    return Nodes(*cols)


# ---------------------------------------------------------------------------------------------
# nearest neighbours
# ---------------------------------------------------------------------------------------------


def nearest(px: np.ndarray, py: np.ndarray, query: np.ndarray, cell: float,
            max_rings: int = 3) -> np.ndarray:  # fmt: skip
    """Distance from each point ``query`` (indices into px, py) to its nearest OTHER point,
    exact, through bucket grids.

    Ring R of buckets round a query's bucket lies at least (R - 1) cells away, so rings
    are searched outward while they can still hold a nearer point, up to ``max_rings``;
    a query whose best distance is still ``max_rings`` cells or more goes on to a grid
    four times coarser, until one cell spans every point. The first grid's cell is the
    points' mean spacing (at most ``cell``, a hint), so a dense cloud (thousands of
    catalyst particles on a support) costs a few points per bucket and an isolated
    particle a few coarse grids, not a scan of everything round it. Only one point
    gives inf (no other point)."""
    out = np.full(query.size, np.inf)
    if px.size < 2 or query.size == 0:
        return out
    span = max(float(np.ptp(px)), float(np.ptp(py)), 1e-30)
    c = min(float(cell), span / math.sqrt(px.size))
    c = max(c, span * 1e-6)
    qx, qy = px[query], py[query]
    todo_all = np.arange(query.size)
    off = 1 << 30
    while todo_all.size:
        bx = np.floor(px / c).astype(np.int64)
        by = np.floor(py / c).astype(np.int64)
        key = (bx + off) * (1 << 31) + (by + off)
        order = np.argsort(key, kind="stable")
        ks = key[order]
        qbx, qby = bx[query], by[query]
        last = c >= span
        for ring in range(max_rings + 1):
            todo = todo_all[out[todo_all] > (ring - 1) * c]
            if todo.size == 0:
                break
            rng = range(-ring, ring + 1)
            cells = np.array(
                [(ox, oy) for ox in rng for oy in rng if max(abs(ox), abs(oy)) == ring]
            )
            qq = np.repeat(todo, cells.shape[0])
            ox = np.tile(cells[:, 0], todo.size)
            oy = np.tile(cells[:, 1], todo.size)
            kk = (qbx[qq] + ox + off) * (1 << 31) + (qby[qq] + oy + off)
            a = np.searchsorted(ks, kk, side="left")
            cnt = np.searchsorted(ks, kk, side="right") - a
            tot = int(cnt.sum())
            if tot == 0:
                continue
            # candidates grouped by query (qq is sorted by query): one reduction per query
            qi = np.repeat(qq, cnt)
            pos = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt) + np.repeat(a, cnt)
            pj = order[pos]
            d = np.hypot(px[pj] - qx[qi], py[pj] - qy[qi])
            d[pj == query[qi]] = np.inf
            starts = np.flatnonzero(np.r_[True, qi[1:] != qi[:-1]])
            q_u = qi[starts]
            out[q_u] = np.minimum(out[q_u], np.minimum.reduceat(d, starts))
        if last:
            break
        # still open: nothing nearer than max_rings cells was seen; a coarser grid decides
        todo_all = todo_all[out[todo_all] >= max_rings * c]
        c *= 4.0
    return out


__all__ = [
    "FRAGMENT_VERTICES",
    "SHAPES",
    "Entries",
    "Nodes",
    "Shapes",
    "Stamp",
    "box_stamp",
    "expand",
    "extent_factor",
    "fbm_at",
    "fbm_octaves",
    "fragment_volume_factor",
    "nearest",
    "noise_at",
    "norm_cdf",
    "norm_ppf",
    "poisson_draw",
    "rg",
    "round_stamp",
    "shape_entries_clipped",
    "shape_stamp",
    "shapes_from_volume",
    "stamp_entries",
    "stamp_rows",
    "thickness",
    "truncated_normal",
]
