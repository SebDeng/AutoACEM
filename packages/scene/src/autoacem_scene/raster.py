"""Area-averaged rasterisation: geometry in world metres -> per-pixel amounts.

Nothing here point-samples. A pixel's value is the integral of the feature over
the pixel's area, so a feature narrower than a pixel keeps its projected mass
(a 5 nm line in a 44 nm pixel keeps ~11% of its mass, it does not vanish or
alias). Point sampling at pixel centres was measured to lose 164 of 174 visible
particles and to invent moire on hole arrays at survey pixel sizes.

Every function takes a :class:`~autoacem_scene.types.Grid` and returns SPARSE
results ``(pixels, values)``: ``pixels`` int64 flat indices ``i * nx + j`` of
the touched pixels, ``values`` float32 of the same length. Callers accumulate
into dense arrays with :func:`accumulate` and keep the sparse pair on the
instance (``Instance.pixels`` / ``Instance.weights``). Work is culled to the
feature's bounding box, so cost scales with the pixels a feature touches, not
with the view or the world.

API:

- ``polygon_coverage(grid, verts_xy_m)`` -> (pixels, coverage 0..1) for a
  simple polygon given as a (k, 2) array of world metres: the exact fraction
  of each pixel's area inside the polygon. Polygons much larger than the view
  cost their in-view perimeter (only in-view pixels are returned); one smaller
  than a pixel keeps its area (coverage = area / pixel area).
- ``disc_coverage(grid, cx_m, cy_m, r_m)`` -> (pixels, coverage), same rules.
- ``discs_coverage(grid, cx_m, cy_m, r_m)`` -> dense float32 coverage of many
  discs at once (hole arrays, particles); overlapping discs clip at 1.
  Discs below 1 px DIAMETER (0.5 px radius) are deposited as conserved area
  (no aliasing).
- ``line_mass(grid, verts_xy_m, profile)`` -> (pixels, mass): a polyline with a
  cross-section ``profile`` (callable or tabulated: excess amount as a
  function of the signed distance across the line, metres -> amount), deposited
  exactly-conserving into pixels (an "exact split" rasteriser:
  segments cut at pixel boundaries, nodes across the width at <= p/4);
  ``mass`` is amount x pixel-area fraction, so dividing by 1 pixel gives the
  area-averaged amount. Mass error <= 1e-6 relative.
- ``splat_points(grid, x_m, y_m, amount_area_m2)`` -> dense float32: conserved
  deposition of many sub-pixel objects (particles, dust) by area-weighted
  (bilinear) splatting; amount_area is amount x area in m^2.
- ``accumulate(dense, pixels, values)`` -> None, in place (np.add.at or bincount).
- ``ramp_profile(width_m, height)`` and ``scroll_profile(diameter_m, turns,
  layer_spacing_m=0.335e-9)``, ``curl_profile(diameter_m)``,
  ``wrinkle_profile(height_m, width_m=3e-9)`` helpers returning profiles in
  layer-equivalents (projected extra layers along the beam) vs distance.
  A scroll of N shells has line mass 2 pi sum r_k (layer . length); a standing
  wrinkle of height h has 2 h; a 180-degree curl of diameter b has pi b / 2.

How it is done, and why:

- Polygons and discs use EXACT area coverage, not a distance ramp: every edge is
  cut into pieces that each lie inside one pixel, each piece deposits its signed
  height into the pixel it crosses (weighted by the share of that pixel to its
  right) and the next one, and a running sum along each row turns those deposits
  into the covered area of every pixel (the cover/area accumulation of glyph
  rasterisers). It is exact for straight edges, conserves area to rounding for
  shapes of any size, and costs one pass over the edge pieces plus one cumulative
  sum over the bounding box. Edges outside the view are clipped first, so a
  polygon a million pixels across costs no more than its in-view perimeter.
- A disc is the polygon whose chords stay within 0.01 px of the circle, with its
  radius scaled so that its area is exactly pi r^2. A disc far larger than the
  view becomes the wedge from its centre over the arc that reaches the view.
- Discs below 1 px diameter (0.5 px radius) are splatted bilinearly as their
  exact area in both :func:`disc_coverage` and :func:`discs_coverage`, so an
  instance's pixels and the dense map it was drawn into agree. The threshold is
  a diameter, not a radius, because a splat puts up to the whole area into one
  pixel: above 1 px^2 it would overfill that pixel and the clip at 1 would
  destroy area (measured: 20% lost for 0.9 px radius holes).
- Lines are deposited by exact chord length along the line and by a quadrature
  across it; the per-bin weights are exact integrals of
  the profile, so the line mass is exact whatever the node count.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .types import Grid

#: Graphite interlayer spacing (m): the shell spacing of scrolls and the wall of a curl.
LAYER_SPACING_M = 0.335e-9

#: Largest chord-to-arc gap (pixels) when a disc becomes a polygon.
_DISC_SAGITTA_PX = 0.01
#: Below this radius (pixels; area < 1 px^2) a disc is splatted as conserved area.
_SPLAT_RADIUS_PX = 0.5
#: Pixels with |coverage| below this are rounding residue of the running sum, not coverage.
_COVERAGE_FLOOR = 1e-10
#: Fewest vertices of a disc polygon, and the most for a disc that is not a wedge.
_DISC_MIN_VERTS = 8
_DISC_MAX_VERTS = 4096


# ---------------------------------------------------------------------------------------------
# profiles
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Profile:
    """A line's cross-section: excess amount vs the signed distance across it (metres).

    The distance is positive on the LEFT of the polyline's direction of travel,
    in world coordinates (the side its normal (-t_y, t_x) points to). The profile
    is zero outside ``[lo_m, hi_m]``. ``cumulative(s)`` is the exact integral of
    the density from ``lo_m`` to ``s`` (amount x metres): the rasteriser weights
    its nodes with differences of it, so the line mass comes out exact whatever
    the node count.
    """

    lo_m: float
    hi_m: float
    density: Callable[[np.ndarray], np.ndarray]
    cumulative: Callable[[np.ndarray], np.ndarray]
    name: str = ""

    def __call__(self, s_m: Any) -> np.ndarray:
        return self.density(np.asarray(s_m, dtype=np.float64))

    @property
    def line_mass(self) -> float:
        """Excess amount per unit length (amount x metres), e.g. layer . m."""
        return float(self.cumulative(np.array([self.hi_m]))[0])

    def bins(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """``n`` equal bins over the support: (bin centres m, exact bin integrals)."""
        edges = np.linspace(self.lo_m, self.hi_m, n + 1)
        c = self.cumulative(edges)
        return 0.5 * (edges[1:] + edges[:-1]), np.diff(c)


def _trapezoid(half_plateau: float, half_foot: float, height: float, name: str) -> Profile:
    """Height ``height`` for |s| <= half_plateau, falling linearly to 0 at half_foot."""
    a, b, h = float(half_plateau), float(half_foot), float(height)
    if b - a <= 1e-15 * max(b, 1e-30):

        def density(s: np.ndarray) -> np.ndarray:
            return np.where(np.abs(s) <= b, h, 0.0)

        def cumulative(s: np.ndarray) -> np.ndarray:
            return h * np.clip(np.asarray(s, dtype=np.float64) + b, 0.0, 2.0 * b)

        return Profile(-b, b, density, cumulative, name)

    k = h / (b - a)

    def ramp(x: np.ndarray) -> np.ndarray:
        return np.maximum(x, 0.0)

    def density(s: np.ndarray) -> np.ndarray:
        return h * np.clip((b - np.abs(s)) / (b - a), 0.0, 1.0)

    def cumulative(s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)

        def q(x: np.ndarray) -> np.ndarray:
            return 0.5 * ramp(x) ** 2

        return k * (q(s + b) - q(s + a) - q(s - a) + q(s - b))

    return Profile(-b, b, density, cumulative, name)


def ramp_profile(width_m: float, height: float, ramp_m: float = 0.0) -> Profile:
    """A flat strip of ``height`` (amount) over the full width at half maximum ``width_m``.

    With ``ramp_m`` > 0 the strip's edges fall linearly over ``ramp_m`` (centred on
    the half-maximum points), so the line mass stays ``height * width_m``: a fold's
    doubled strip, a collapsed wrinkle, a narrow residue line.
    """
    if not (width_m > 0.0 and math.isfinite(width_m)):
        raise ValueError("width_m must be positive and finite")
    if not (0.0 <= ramp_m <= width_m):
        raise ValueError("ramp_m must lie in [0, width_m]")
    return _trapezoid((width_m - ramp_m) / 2.0, (width_m + ramp_m) / 2.0, height, "ramp")


def wrinkle_profile(height_m: float, width_m: float = 3e-9) -> Profile:
    """A standing wrinkle of height h: 2 h of extra film (layer . m) in a ``width_m`` line.

    Both walls of the wrinkle stand along the beam, so in projection they are a
    narrow line whose mass is the film they hold, 2 h per unit length.
    """
    if not (height_m > 0.0 and math.isfinite(height_m)):
        raise ValueError("height_m must be positive and finite")
    if not (width_m > 0.0 and math.isfinite(width_m)):
        raise ValueError("width_m must be positive and finite")
    p = _trapezoid(width_m / 2.0, width_m / 2.0, 2.0 * height_m / width_m, "wrinkle")
    return p


def _chord_integral(s: np.ndarray, r: float) -> np.ndarray:
    """Integral from -inf to s of the chord 2 sqrt(r^2 - x^2) of a disc of radius r."""
    if r <= 0.0:
        return np.zeros_like(s)
    x = np.clip(s, -r, r)
    return x * np.sqrt(np.maximum(r * r - x * x, 0.0)) + r * r * (np.arcsin(x / r) + math.pi / 2)


def scroll_profile(
    diameter_m: float, turns: int, layer_spacing_m: float = LAYER_SPACING_M
) -> Profile:
    """A scroll of ``turns`` concentric shells, outer diameter ``diameter_m``, seen end-on.

    Shell k (k = 0 outermost) is an annulus of the film's thickness ``t`` centred
    at radius r_k = d / 2 - (k + 1/2) t; the profile is the exact projected chord
    through all shells divided by t (layers), centred on the line, and its line
    mass is 2 pi sum r_k (layer . m).
    """
    t = float(layer_spacing_m)
    n = int(turns)
    if n < 1:
        raise ValueError("a scroll needs at least one turn")
    if not (t > 0.0 and diameter_m > 0.0):
        raise ValueError("diameter_m and layer_spacing_m must be positive")
    if n * t > diameter_m / 2.0 + 1e-15:
        raise ValueError(f"{n} shells of {t:.3g} m do not fit in a {diameter_m:.3g} m scroll")
    radii = [diameter_m / 2.0 - (k + 0.5) * t for k in range(n)]

    def density(s: np.ndarray) -> np.ndarray:
        s2 = np.asarray(s, dtype=np.float64) ** 2
        out = np.zeros_like(s2)
        for r in radii:
            ro, ri = r + t / 2.0, max(r - t / 2.0, 0.0)
            out += np.sqrt(np.maximum(ro * ro - s2, 0.0)) - np.sqrt(np.maximum(ri * ri - s2, 0.0))
        return 2.0 * out / t

    def cumulative(s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        out = np.zeros_like(s)
        for r in radii:
            out += _chord_integral(s, r + t / 2.0) - _chord_integral(s, max(r - t / 2.0, 0.0))
        return out / t

    r0 = diameter_m / 2.0
    return Profile(-r0, r0, density, cumulative, "scroll")


def curl_profile(
    diameter_m: float, layer_spacing_m: float = LAYER_SPACING_M, side: int = 1
) -> Profile:
    """A 180-degree curled edge of diameter b: a half annulus seen from above.

    The film turns up and back over itself through a semicircle of radius b / 2;
    in projection the upper and lower quarter arcs overlap over 0 <= s <= b / 2 on
    the ``side`` (+1: left of the line's direction in world coordinates, -1:
    right), with the exact projected chord / t layers. The line is the curl's
    spine (where the semicircle leaves the flat film) and the line mass is
    pi b / 2 (layer . m). The film that comes back over the top is the world's
    to draw.
    """
    t = float(layer_spacing_m)
    if not (t > 0.0 and diameter_m > 0.0):
        raise ValueError("diameter_m and layer_spacing_m must be positive")
    if side not in (1, -1):
        raise ValueError("side must be +1 or -1")
    r = diameter_m / 2.0
    ro, ri = r + t / 2.0, max(r - t / 2.0, 0.0)
    total = math.pi * (ro * ro - ri * ri) / (2.0 * t)

    def half_density(u: np.ndarray) -> np.ndarray:
        u2 = u * u
        val = np.sqrt(np.maximum(ro * ro - u2, 0.0)) - np.sqrt(np.maximum(ri * ri - u2, 0.0))
        return np.where(u >= 0.0, 2.0 * val / t, 0.0)

    def half_cumulative(u: np.ndarray) -> np.ndarray:
        # the whole annulus up to u, less its left half (whose mass equals the curl's)
        u = np.maximum(u, 0.0)
        return (_chord_integral(u, ro) - _chord_integral(u, ri)) / t - total

    if side == 1:

        def density(s: np.ndarray) -> np.ndarray:
            return half_density(np.asarray(s, dtype=np.float64))

        def cumulative(s: np.ndarray) -> np.ndarray:
            return half_cumulative(np.asarray(s, dtype=np.float64))

        return Profile(0.0, ro, density, cumulative, "curl")

    def density(s: np.ndarray) -> np.ndarray:
        return half_density(-np.asarray(s, dtype=np.float64))

    def cumulative(s: np.ndarray) -> np.ndarray:
        return total - half_cumulative(-np.asarray(s, dtype=np.float64))

    return Profile(-ro, 0.0, density, cumulative, "curl")


def gauss_profile(fwhm_m: float, line_mass: float, cut: float = 2.5) -> Profile:
    """A Gaussian cross-section of full width at half maximum ``fwhm_m`` cut at ``cut`` sd,
    holding ``line_mass`` (amount x m) exactly: a ridge or a fold seen edge on (2026-10-15)."""
    if not (fwhm_m > 0.0 and math.isfinite(fwhm_m)):
        raise ValueError("fwhm_m must be positive and finite")
    sd = fwhm_m / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    half = cut * sd
    norm = math.erf(cut / math.sqrt(2.0))

    def _erf(x: np.ndarray) -> np.ndarray:
        # Abramowitz-Stegun 7.1.26 (|error| < 1.5e-7), vectorised
        a = np.abs(x)
        t = 1.0 / (1.0 + 0.3275911 * a)
        poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
                + 0.254829592) * t  # fmt: skip
        return np.sign(x) * (1.0 - poly * np.exp(-a * a))

    def density(s: np.ndarray) -> np.ndarray:
        inside = np.abs(s) <= half
        g = np.exp(-0.5 * (s / sd) ** 2) / (math.sqrt(2.0 * math.pi) * sd * norm)
        return np.where(inside, line_mass * g, 0.0)

    lo = float(_erf(np.array([-cut / math.sqrt(2.0)]))[0])
    hi = float(_erf(np.array([cut / math.sqrt(2.0)]))[0])

    def cumulative(s: np.ndarray) -> np.ndarray:
        s = np.clip(np.asarray(s, dtype=np.float64), -half, half)
        return line_mass * (_erf(s / (math.sqrt(2.0) * sd)) - lo) / (hi - lo)

    return Profile(-half, half, density, cumulative, "gauss")


def tabulated_profile(s_m: Any, amount: Any) -> Profile:
    """A piecewise-linear profile through the points (s_m, amount), zero outside them.

    Its cumulative integral is exact for the piecewise-linear shape, so a
    tabulated profile is deposited with its own line mass to rounding.
    """
    xs = np.asarray(s_m, dtype=np.float64).ravel()
    ys = np.asarray(amount, dtype=np.float64).ravel()
    if xs.size < 2 or xs.size != ys.size:
        raise ValueError("a tabulated profile needs at least two (s, amount) points")
    if np.any(np.diff(xs) <= 0.0):
        raise ValueError("tabulated profile distances must increase strictly")
    seg = np.diff(xs) * 0.5 * (ys[1:] + ys[:-1])
    cum = np.concatenate([[0.0], np.cumsum(seg)])

    def density(s: np.ndarray) -> np.ndarray:
        return np.interp(s, xs, ys, left=0.0, right=0.0)

    def cumulative(s: np.ndarray) -> np.ndarray:
        s = np.clip(np.asarray(s, dtype=np.float64), xs[0], xs[-1])
        k = np.clip(np.searchsorted(xs, s, side="right") - 1, 0, xs.size - 2)
        ys_s = np.interp(s, xs, ys)
        return cum[k] + (s - xs[k]) * 0.5 * (ys[k] + ys_s)

    return Profile(float(xs[0]), float(xs[-1]), density, cumulative, "tabulated")


def _as_profile(profile: Any, half_width_m: float | None) -> Profile:
    if isinstance(profile, Profile):
        return profile
    if isinstance(profile, tuple) and len(profile) == 2 and not callable(profile[0]):
        return tabulated_profile(*profile)
    if callable(profile):
        hw = half_width_m if half_width_m is not None else getattr(profile, "half_width_m", None)
        if hw is None or not (hw > 0.0):
            raise ValueError(
                "a plain callable profile needs its support: pass half_width_m, or use a "
                "Profile (ramp_profile, scroll_profile, ...) or a tabulated (s_m, amount) pair"
            )
        xs = np.linspace(-hw, hw, 4097)
        return tabulated_profile(xs, np.asarray(profile(xs), dtype=np.float64))
    raise TypeError(f"cannot use {type(profile).__name__} as a line profile")


# ---------------------------------------------------------------------------------------------
# shared geometry
# ---------------------------------------------------------------------------------------------


def _empty() -> tuple[np.ndarray, np.ndarray]:
    return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)


def _to_px(grid: Grid, xy_m: Any) -> tuple[np.ndarray, np.ndarray]:
    xy = np.asarray(xy_m, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("vertices must be a (k, 2) array of world metres")
    if not np.all(np.isfinite(xy)):
        raise ValueError("vertices must be finite")
    return grid.world_to_pixel(xy[:, 0], xy[:, 1])


def _split_cells(
    xa: np.ndarray, ya: np.ndarray, xb: np.ndarray, yb: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cut segments (pixel coordinates) into sub-pieces that each lie inside one pixel.

    Each segment is first cut into k equal pieces no longer than a pixel in x or
    y, so each piece crosses at most one vertical and one horizontal grid line;
    those two crossings split it into at most three sub-pieces (an
    exact, sort-free split). Returns, per non-empty sub-piece: the segment index,
    its share of the segment's parameter range, its pixel column and row, and the
    x of its midpoint (pixel units).
    """
    dx = xb - xa
    dy = yb - ya
    n = xa.size
    if n == 0:
        z = np.zeros(0)
        return np.zeros(0, dtype=np.int64), z, z.astype(np.int64), z.astype(np.int64), z
    k = np.maximum(1.0, np.ceil(np.maximum(np.abs(dx), np.abs(dy)))).astype(np.int64)
    if int(k.max()) == 1:
        seg = np.arange(n)
        sx, sy, ex, ey = xa, ya, xb, yb
        inv_k = np.ones(n)
    else:
        seg = np.repeat(np.arange(n), k)
        j = np.arange(seg.size) - np.repeat(np.cumsum(k) - k, k)
        kk = k[seg].astype(np.float64)
        ta = j / kk
        tb = (j + 1) / kk
        inv_k = 1.0 / kk
        dxs, dys = dx[seg], dy[seg]
        sx = xa[seg] + ta * dxs
        sy = ya[seg] + ta * dys
        ex = xa[seg] + tb * dxs
        ey = ya[seg] + tb * dys
    fsx, fex = np.floor(sx), np.floor(ex)
    fsy, fey = np.floor(sy), np.floor(ey)
    xcross = fsx != fex
    ycross = fsy != fey
    # pieces inside one pixel stay whole
    one = np.flatnonzero(~(xcross | ycross))
    seg_1 = seg[one]
    share_1 = inv_k[one]
    cx_1 = fsx[one]
    cy_1 = fsy[one]
    mx_1 = 0.5 * (sx[one] + ex[one])
    # the rest split at their (at most one) vertical and (at most one) horizontal crossing
    two = np.flatnonzero(xcross | ycross)
    sx2, sy2 = sx[two], sy[two]
    ddx = ex[two] - sx2
    ddy = ey[two] - sy2
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(xcross[two], (np.maximum(fsx[two], fex[two]) - sx2) / ddx, 1.0)
        ty = np.where(ycross[two], (np.maximum(fsy[two], fey[two]) - sy2) / ddy, 1.0)
    c1 = np.clip(np.minimum(tx, ty), 0.0, 1.0)
    c2 = np.clip(np.maximum(tx, ty), 0.0, 1.0)
    t0 = np.concatenate([np.zeros_like(c1), c1, c2])
    t1 = np.concatenate([c1, c2, np.ones_like(c1)])
    keep = t1 > t0
    t0, t1 = t0[keep], t1[keep]
    tm = 0.5 * (t0 + t1)
    mx_2 = np.tile(sx2, 3)[keep] + tm * np.tile(ddx, 3)[keep]
    my_2 = np.tile(sy2, 3)[keep] + tm * np.tile(ddy, 3)[keep]
    share_2 = (t1 - t0) * np.tile(inv_k[two], 3)[keep]
    seg_2 = np.tile(seg[two], 3)[keep]
    return (
        np.concatenate([seg_1, seg_2]),
        np.concatenate([share_1, share_2]),
        np.concatenate([cx_1, np.floor(mx_2)]).astype(np.int64),
        np.concatenate([cy_1, np.floor(my_2)]).astype(np.int64),
        np.concatenate([mx_1, mx_2]),
    )


def _signed_coverage(
    xa: np.ndarray, ya: np.ndarray, xb: np.ndarray, yb: np.ndarray, w: int, h: int
) -> np.ndarray:
    """Signed area coverage (h, w) float64 of closed edge sets, in window pixel coordinates.

    The window is columns [0, w) and rows [0, h). Edges are clipped to the window's
    rows; whatever lies left of it collapses onto its left side (it still covers
    everything to its right), whatever lies right of it is dropped. Each closed
    loop adds +-1 per unit area it encloses, with the sign of its orientation.
    """
    dy = yb - ya
    keep = (dy != 0.0) & (np.maximum(ya, yb) > 0.0) & (np.minimum(ya, yb) < h)
    keep &= np.minimum(xa, xb) < w
    xa, ya, xb, yb, dy = xa[keep], ya[keep], xb[keep], yb[keep], dy[keep]
    if xa.size == 0:
        return np.zeros((h, w))
    # clip to the window's rows (only the edges that leave them)
    out = np.flatnonzero((np.minimum(ya, yb) < 0.0) | (np.maximum(ya, yb) > h))
    if out.size:
        xa, ya, xb, yb = xa.copy(), ya.copy(), xb.copy(), yb.copy()
        oxa, oya, odx, ody = xa[out], ya[out], xb[out] - xa[out], dy[out]
        t_a = (0.0 - oya) / ody
        t_b = (h - oya) / ody
        lo = np.clip(np.minimum(t_a, t_b), 0.0, 1.0)
        hi = np.clip(np.maximum(t_a, t_b), 0.0, 1.0)
        xa[out], ya[out] = oxa + lo * odx, np.clip(oya + lo * ody, 0.0, h)
        xb[out], yb[out] = oxa + hi * odx, np.clip(oya + hi * ody, 0.0, h)
    # split at the window's sides; parts outside are clamped onto them (only where needed)
    side = (np.minimum(xa, xb) < 0.0) | (np.maximum(xa, xb) > w)
    if np.any(side):
        sel = np.flatnonzero(side)
        px0, py0 = xa[sel], ya[sel]
        ex, ey = xb[sel] - px0, yb[sel] - py0
        with np.errstate(divide="ignore", invalid="ignore"):
            s0 = (0.0 - px0) / ex
            s1 = (w - px0) / ex
        moving = ex != 0.0
        u1 = np.where(moving, np.clip(np.nan_to_num(np.minimum(s0, s1)), 0.0, 1.0), 1.0)
        u2 = np.where(moving, np.clip(np.nan_to_num(np.maximum(s0, s1)), 0.0, 1.0), 1.0)
        u_0 = np.concatenate([np.zeros_like(u1), u1, u2])
        u_1 = np.concatenate([u1, u2, np.ones_like(u1)])
        bx, by = np.tile(px0, 3), np.tile(py0, 3)
        vx, vy = np.tile(ex, 3), np.tile(ey, 3)
        sx0 = np.clip(bx + u_0 * vx, 0.0, float(w))
        sx1 = np.clip(bx + u_1 * vx, 0.0, float(w))
        sy0 = by + u_0 * vy
        sy1 = by + u_1 * vy
        ok = (u_1 > u_0) & (sy1 != sy0) & ((sx0 < w) | (sx1 < w))
        rest = np.flatnonzero(~side)
        xa = np.concatenate([xa[rest], sx0[ok]])
        ya = np.concatenate([ya[rest], sy0[ok]])
        xb = np.concatenate([xb[rest], sx1[ok]])
        yb = np.concatenate([yb[rest], sy1[ok]])
    x0, y0, x1, y1 = xa, ya, xb, yb
    seg, share, cx, cy, mx = _split_cells(x0, y0, x1, y1)
    dys = share * (y1 - y0)[seg]
    fm = mx - cx
    stride = w + 2
    np.clip(cy, 0, h - 1, out=cy)
    np.clip(cx, 0, w, out=cx)
    flat = cy * stride + cx
    buf = np.bincount(
        np.concatenate([flat, flat + 1]),
        np.concatenate([dys * (1.0 - fm), dys * fm]),
        minlength=h * stride,
    )
    return np.cumsum(buf.reshape(h, stride), axis=1)[:, :w]


def _loop_edges(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, ...]:
    return x, y, np.roll(x, -1), np.roll(y, -1)


def _window(
    grid: Grid, xmin: float, xmax: float, ymin: float, ymax: float
) -> tuple[int, int, int, int] | None:
    """Pixel window [x0, x1) x [y0, y1) of a bounding box, clipped to the view."""
    if not (xmax > 0.0 and ymax > 0.0 and xmin < grid.nx and ymin < grid.ny):
        return None
    x0 = max(0, math.floor(xmin))
    y0 = max(0, math.floor(ymin))
    x1 = min(grid.nx, math.ceil(xmax))
    y1 = min(grid.ny, math.ceil(ymax))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _sparse_from_window(
    cov: np.ndarray, x0: int, y0: int, nx: int
) -> tuple[np.ndarray, np.ndarray]:
    a = np.abs(cov)
    rows, cols = np.nonzero(a > _COVERAGE_FLOOR)
    vals = np.minimum(a[rows, cols], 1.0).astype(np.float32)
    return (rows + y0).astype(np.int64) * nx + (cols + x0), vals


def _edges_coverage(
    grid: Grid, xa: np.ndarray, ya: np.ndarray, xb: np.ndarray, yb: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    xs = np.concatenate([xa, xb])
    ys = np.concatenate([ya, yb])
    win = _window(grid, float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max()))
    if win is None:
        return _empty()
    x0, y0, x1, y1 = win
    cov = _signed_coverage(xa - x0, ya - y0, xb - x0, yb - y0, x1 - x0, y1 - y0)
    return _sparse_from_window(cov, x0, y0, grid.nx)


# ---------------------------------------------------------------------------------------------
# polygons and discs
# ---------------------------------------------------------------------------------------------


def polygon_coverage(grid: Grid, verts_xy_m: Any) -> tuple[np.ndarray, np.ndarray]:
    """Exact fraction of each pixel's area inside a simple polygon of world vertices.

    The polygon is closed implicitly (last vertex to first); either orientation
    works. Pixels outside the view are never returned, and the in-view coverage of
    a polygon much larger than the view costs its in-view perimeter plus one pass
    over the covered window. A sub-pixel polygon keeps its area exactly.
    """
    col, row = _to_px(grid, verts_xy_m)
    if col.size < 3:
        return _empty()
    return _edges_coverage(grid, *_loop_edges(col, row))


def _disc_vertex_count(r_px: np.ndarray) -> np.ndarray:
    """Vertices that keep every chord within the sagitta tolerance of the circle."""
    ratio = np.clip(1.0 - _DISC_SAGITTA_PX / np.maximum(r_px, 1e-12), -1.0, 1.0)
    n = np.ceil(math.pi / np.maximum(np.arccos(ratio), 1e-12))
    return np.clip(n, _DISC_MIN_VERTS, _DISC_MAX_VERTS).astype(np.int64)


def _area_radius(r: np.ndarray, step: np.ndarray) -> np.ndarray:
    """Vertex radius at which a regular polygon of angular step ``step`` has area pi r^2."""
    return r * np.sqrt(step / np.sin(step))


def _discs_polygons(
    cx: np.ndarray, cy: np.ndarray, r: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Edges of the area-preserving polygons of many discs (pixel units), all CCW."""
    nv = _disc_vertex_count(r)
    disc = np.repeat(np.arange(r.size), nv)
    start = np.cumsum(nv) - nv
    j = np.arange(disc.size) - start[disc]
    step = 2.0 * math.pi / nv
    rv = _area_radius(r, step)[disc]
    ang = j * step[disc]
    x = cx[disc] + rv * np.cos(ang)
    y = cy[disc] + rv * np.sin(ang)
    nxt = start[disc] + (j + 1) % nv[disc]
    return x, y, x[nxt], y[nxt]


def _wedge_polygon(
    cx: float, cy: float, r: float, nx: int, ny: int, margin: float = 2.0
) -> tuple[np.ndarray, np.ndarray] | None:
    """The part of a large disc that can reach the view, as a CCW polygon (pixel units).

    Returns None when the disc misses the view. When its centre lies inside the
    view (expanded by ``margin``) the whole disc is returned; otherwise the
    wedge from the centre over the arc between the rays that bound the view.
    """
    bx0, by0, bx1, by1 = -margin, -margin, nx + margin, ny + margin
    ddx = max(bx0 - cx, 0.0, cx - bx1)
    ddy = max(by0 - cy, 0.0, cy - by1)
    if math.hypot(ddx, ddy) >= r:
        return None
    inside = ddx == 0.0 and ddy == 0.0
    if inside:
        n = int(_disc_vertex_count(np.array([r]))[0])
        step = 2.0 * math.pi / n
        rv = float(_area_radius(np.array(r), np.array(step)))
        ang = np.arange(n) * step
        return cx + rv * np.cos(ang), cy + rv * np.sin(ang)
    corners_x = np.array([bx0, bx1, bx1, bx0])
    corners_y = np.array([by0, by0, by1, by1])
    mid = math.atan2((by0 + by1) / 2.0 - cy, (bx0 + bx1) / 2.0 - cx)
    rel = np.angle(np.exp(1j * (np.arctan2(corners_y - cy, corners_x - cx) - mid)))
    a0, a1 = float(rel.min()), float(rel.max())
    ratio = max(-1.0, min(1.0, 1.0 - _DISC_SAGITTA_PX / r))
    max_step = max(2.0 * math.acos(ratio), 1e-12)
    m = max(1, math.ceil((a1 - a0) / max_step))
    step = (a1 - a0) / m
    rv = float(_area_radius(np.array(r), np.array(step))) if step > 1e-9 else r
    ang = mid + a0 + np.arange(m + 1) * step
    xs = np.concatenate([[cx], cx + rv * np.cos(ang)])
    ys = np.concatenate([[cy], cy + rv * np.sin(ang)])
    return xs, ys


def _view_covered(cx: float, cy: float, r: float, nx: int, ny: int) -> bool:
    far_x = max(abs(cx), abs(cx - nx))
    far_y = max(abs(cy), abs(cy - ny))
    return math.hypot(far_x, far_y) <= r


def _splat_px(
    grid: Grid, col: np.ndarray, row: np.ndarray, mass: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear (tent) deposits of point masses (pixel units of area) at pixel coordinates.

    Points outside the view deposit nothing; the share of an in-view point that
    would fall off the edge is folded back into the edge pixel, so every in-view
    point keeps its whole mass. Returns flat indices and weights (unreduced).
    """
    nx, ny = grid.nx, grid.ny
    ok = (col >= 0.0) & (col < nx) & (row >= 0.0) & (row < ny)
    col, row, mass = col[ok], row[ok], mass[ok]
    u = col - 0.5
    v = row - 0.5
    j0 = np.floor(u)
    i0 = np.floor(v)
    fu = u - j0
    fv = v - i0
    j0 = j0.astype(np.int64)
    i0 = i0.astype(np.int64)
    ja = np.clip(j0, 0, nx - 1)
    jb = np.clip(j0 + 1, 0, nx - 1)
    ia = np.clip(i0, 0, ny - 1)
    ib = np.clip(i0 + 1, 0, ny - 1)
    flat = np.concatenate([ia * nx + ja, ia * nx + jb, ib * nx + ja, ib * nx + jb])
    w = np.concatenate(
        [(1 - fu) * (1 - fv) * mass, fu * (1 - fv) * mass, (1 - fu) * fv * mass, fu * fv * mass]
    )
    return flat, w


def _reduce(flat: np.ndarray, vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sum values that share a pixel: sorted unique pixels and their totals."""
    if flat.size == 0:
        return _empty()
    lo, hi = int(flat.min()), int(flat.max())
    span = hi - lo + 1
    if span <= 8 * flat.size + 1024:
        dense = np.bincount(flat - lo, vals, minlength=span)
        idx = np.flatnonzero(dense)
        return (idx + lo).astype(np.int64), dense[idx]
    uniq, inv = np.unique(flat, return_inverse=True)
    return uniq.astype(np.int64), np.bincount(inv, vals)


def disc_coverage(
    grid: Grid, cx_m: float, cy_m: float, r_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """Fraction of each pixel's area inside a disc of world centre and radius.

    Discs of 1 px diameter and above are covered exactly as area-preserving
    polygons (chords within 0.01 px of the circle); smaller ones are splatted as
    their exact area pi r^2 into the 2 x 2 pixels around the centre.
    """
    if not (r_m > 0.0 and math.isfinite(r_m)):
        return _empty()
    col, row = grid.world_to_pixel(cx_m, cy_m)
    c, rw, r = float(col), float(row), float(r_m) / grid.pixel_m
    if r < _SPLAT_RADIUS_PX:
        flat, w = _splat_px(grid, np.array([c]), np.array([rw]), np.array([math.pi * r * r]))
        pix, val = _reduce(flat, w)
        keep = val > 0.0
        return pix[keep], np.minimum(val[keep], 1.0).astype(np.float32)
    if _view_covered(c, rw, r, grid.nx, grid.ny):
        return np.arange(grid.nx * grid.ny, dtype=np.int64), np.ones(
            grid.nx * grid.ny, dtype=np.float32
        )
    if r <= max(grid.nx, grid.ny):
        # the same polygon discs_coverage draws, so an instance matches its dense map
        edges = _discs_polygons(np.array([c]), np.array([rw]), np.array([r]))
        return _edges_coverage(grid, *edges)
    poly = _wedge_polygon(c, rw, r, grid.nx, grid.ny)
    if poly is None:
        return _empty()
    return _edges_coverage(grid, *_loop_edges(*poly))


def discs_coverage(grid: Grid, cx_m: Any, cy_m: Any, r_m: Any) -> np.ndarray:
    """Dense float32 coverage of many discs (hole arrays, particles); overlaps clip at 1.

    Discs below 1 px diameter are splatted as conserved area; the rest are covered
    exactly as area-preserving polygons, all of them in one vectorised pass and one
    running sum over the view. A disc larger than the view is reduced to the
    wedge that reaches it.
    """
    cx, cy, r = np.broadcast_arrays(
        np.asarray(cx_m, dtype=np.float64),
        np.asarray(cy_m, dtype=np.float64),
        np.asarray(r_m, dtype=np.float64),
    )
    cx, cy, r = cx.ravel(), cy.ravel(), r.ravel()
    nx, ny = grid.nx, grid.ny
    out = np.zeros(ny * nx, dtype=np.float64)
    ok = (r > 0.0) & np.isfinite(r) & np.isfinite(cx) & np.isfinite(cy)
    col, row = grid.world_to_pixel(cx[ok], cy[ok])
    rp = r[ok] / grid.pixel_m
    # cull discs whose box misses the view
    vis = (col + rp > 0.0) & (col - rp < nx) & (row + rp > 0.0) & (row - rp < ny)
    col, row, rp = col[vis], row[vis], rp[vis]
    small = rp < _SPLAT_RADIUS_PX
    if np.any(small):
        flat, w = _splat_px(grid, col[small], row[small], math.pi * rp[small] ** 2)
        out += np.bincount(flat, w, minlength=out.size)
    big = ~small
    if np.any(big):
        huge = big & (rp > max(nx, ny))
        reg = big & ~huge
        parts = [_discs_polygons(col[reg], row[reg], rp[reg])] if np.any(reg) else []
        for c, rw, rr in zip(col[huge], row[huge], rp[huge], strict=True):
            if _view_covered(float(c), float(rw), float(rr), nx, ny):
                out += 1.0
                continue
            poly = _wedge_polygon(float(c), float(rw), float(rr), nx, ny)
            if poly is not None:
                parts.append(_loop_edges(*poly))
        if parts:
            xa, ya, xb, yb = (np.concatenate([p[k] for p in parts]) for k in range(4))
            out += np.abs(_signed_coverage(xa, ya, xb, yb, nx, ny)).ravel()
    np.minimum(out, 1.0, out=out)
    return out.reshape(ny, nx).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# lines and points
# ---------------------------------------------------------------------------------------------


def _clip_segments(
    xa: np.ndarray, ya: np.ndarray, xb: np.ndarray, yb: np.ndarray, w: float, h: float
) -> tuple[np.ndarray, ...]:
    """Liang-Barsky clip of segments to [0, w] x [0, h]; returns kept index and endpoints."""
    dx = xb - xa
    dy = yb - ya
    t0 = np.zeros_like(xa)
    t1 = np.ones_like(xa)
    out = np.zeros(xa.shape, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        for p, q in ((-dx, xa), (dx, w - xa), (-dy, ya), (dy, h - ya)):
            r = q / p
            t0 = np.where(p < 0.0, np.maximum(t0, r), t0)
            t1 = np.where(p > 0.0, np.minimum(t1, r), t1)
            out |= (p == 0.0) & (q < 0.0)
    keep = np.flatnonzero(~out & (t1 > t0))
    t0, t1 = t0[keep], t1[keep]
    return (
        keep,
        xa[keep] + t0 * dx[keep],
        ya[keep] + t0 * dy[keep],
        xa[keep] + t1 * dx[keep],
        ya[keep] + t1 * dy[keep],
    )


def line_mass(
    grid: Grid, verts_xy_m: Any, profile: Any, *, half_width_m: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Deposit a polyline with a cross-section profile, conserving its mass exactly.

    ``profile`` is a :class:`Profile` (``ramp_profile``, ``scroll_profile``, ...),
    a tabulated ``(s_m, amount)`` pair, or a plain callable together with
    ``half_width_m`` (its support). Across the line the profile is integrated
    exactly over bins no wider than a quarter pixel, one parallel copy of the
    polyline per bin centre; along the line each copy is cut at the pixel
    boundaries and every piece lands in its pixel with its exact length. Returns
    the touched pixels and the area-averaged amount each received (amount x the
    share of the pixel's area: the profile's line mass x length in the pixel /
    pixel area). Parts outside the view deposit nothing.
    """
    prof = _as_profile(profile, half_width_m)
    col, row = _to_px(grid, verts_xy_m)
    if col.size < 2:
        return _empty()
    p = grid.pixel_m
    width = prof.hi_m - prof.lo_m
    nodes = max(1, math.ceil(width / (0.25 * p) - 1e-9))
    off_m, wts = prof.bins(nodes)
    sel = wts != 0.0
    off_px, wts = off_m[sel] / p, wts[sel]
    if wts.size == 0:
        return _empty()
    xa, ya, xb, yb = col[:-1], row[:-1], col[1:], row[1:]
    dx, dy = xb - xa, yb - ya
    length = np.hypot(dx, dy)
    good = length > 0.0
    xa, ya, xb, yb, dx, dy, length = (v[good] for v in (xa, ya, xb, yb, dx, dy, length))
    if xa.size == 0:
        return _empty()
    # the world's left normal in pixel coordinates; a mirrored view reverses it
    sign = -1.0 if grid.mirror else 1.0
    nxp = sign * -dy / length
    nyp = sign * dx / length
    # one copy of every segment per node across the line
    nn, ns = off_px.size, xa.size
    o = np.repeat(off_px, ns)
    seg_of = np.tile(np.arange(ns), nn)
    w_of = np.repeat(wts, ns)
    cxa = xa[seg_of] + o * nxp[seg_of]
    cya = ya[seg_of] + o * nyp[seg_of]
    cxb = xb[seg_of] + o * nxp[seg_of]
    cyb = yb[seg_of] + o * nyp[seg_of]
    keep, qxa, qya, qxb, qyb = _clip_segments(cxa, cya, cxb, cyb, float(grid.nx), float(grid.ny))
    if keep.size == 0:
        return _empty()
    # mass of a whole clipped copy, per pixel area: weight x length / p
    clip_len = np.hypot(qxb - qxa, qyb - qya)
    copy_mass = w_of[keep] * clip_len / p
    seg, share, cx, cy, _ = _split_cells(qxa, qya, qxb, qyb)
    m = share * copy_mass[seg]
    inside = (cx >= 0) & (cx < grid.nx) & (cy >= 0) & (cy < grid.ny) & (m != 0.0)
    flat = cy[inside] * grid.nx + cx[inside]
    pix, val = _reduce(flat, m[inside])
    return pix, val.astype(np.float32)


def splat_points(grid: Grid, x_m: Any, y_m: Any, amount_area_m2: Any) -> np.ndarray:
    """Dense float32 deposit of many sub-pixel objects, each conserving its amount x area.

    Each object's ``amount_area_m2`` (amount x m^2) is spread bilinearly over the
    four pixel centres around it, as the area-averaged amount it adds there
    (amount x area / pixel area). Objects outside the view deposit nothing; an
    in-view object at the edge keeps its whole deposit (the share past the edge
    is folded back).
    """
    x, y, a = np.broadcast_arrays(
        np.asarray(x_m, dtype=np.float64),
        np.asarray(y_m, dtype=np.float64),
        np.asarray(amount_area_m2, dtype=np.float64),
    )
    col, row = grid.world_to_pixel(x.ravel(), y.ravel())
    mass = a.ravel() / (grid.pixel_m * grid.pixel_m)
    flat, w = _splat_px(grid, col, row, mass)
    dense = np.bincount(flat, w, minlength=grid.nx * grid.ny)
    return dense.reshape(grid.ny, grid.nx).astype(np.float32)


def accumulate(dense: np.ndarray, pixels: np.ndarray, values: Any) -> None:
    """Add sparse (pixels, values) into ``dense`` in place; repeated pixels add up."""
    if not dense.flags.c_contiguous:
        raise ValueError("accumulate needs a C-contiguous dense array")
    flat = dense.reshape(-1)
    pixels = np.asarray(pixels, dtype=np.int64)
    vals = np.broadcast_to(np.asarray(values, dtype=np.float64), pixels.shape)
    if pixels.size == 0:
        return
    if pixels.size * 8 >= flat.size:
        flat += np.bincount(pixels, vals, minlength=flat.size).astype(flat.dtype)
    else:
        np.add.at(flat, pixels, vals.astype(flat.dtype))


__all__ = [
    "LAYER_SPACING_M",
    "Profile",
    "accumulate",
    "curl_profile",
    "disc_coverage",
    "discs_coverage",
    "line_mass",
    "polygon_coverage",
    "ramp_profile",
    "scroll_profile",
    "splat_points",
    "tabulated_profile",
    "wrinkle_profile",
]


# ---------------------------------------------------------------------------------------------
# cross-sections of 1D objects (tubes, rods, wires, belts)
# ---------------------------------------------------------------------------------------------


def _chord_integrals(s: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Integral from -inf to s of the chord 2 sqrt(r^2 - x^2), one radius per element (r >= 0).

    The same value as :func:`_chord_integral`, written r^2 theta + x sqrt((r - x)(r + x))
    with theta = atan2(sqrt(...), -x), which keeps full precision at |s| -> r (the arcsin
    form loses about half the digits there, 1e-8 of r^2).
    """
    s = np.asarray(s, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    x = np.clip(s, -r, r)
    y = np.sqrt(np.maximum((r - x) * (r + x), 0.0))
    return r * r * np.arctan2(y, -x) + x * y


def _check_section(name: str, value: float, *, zero: bool = False) -> float:
    v = float(value)
    if not math.isfinite(v) or v < 0.0 or (v == 0.0 and not zero):
        raise ValueError(f"{name} must be {'non-negative' if zero else 'positive'} and finite")
    return v


def annulus_profile(outer_m: float, inner_m: float, unit_m: float) -> Profile:
    """A hollow cylinder lying across the beam: outer and inner RADII, seen end-on.

    The amount is the projected chord through the wall divided by ``unit_m``: with
    the interlayer spacing it is layers (N contiguous walls of a tube are one
    annulus from R_out to R_out - N s, so this equals ``scroll_profile(2 R_out, N,
    s)``), with 1e-9 it is nm of the wall's phase. ``inner_m`` = 0 is a solid rod.
    Line mass pi (R_out^2 - R_in^2) / unit_m.
    """
    ro = _check_section("outer_m", outer_m)
    ri = _check_section("inner_m", inner_m, zero=True)
    u = _check_section("unit_m", unit_m)
    if ri >= ro:
        raise ValueError("inner_m must be smaller than outer_m")

    def density(s: np.ndarray) -> np.ndarray:
        s2 = np.asarray(s, dtype=np.float64) ** 2
        out = np.sqrt(np.maximum(ro * ro - s2, 0.0)) - np.sqrt(np.maximum(ri * ri - s2, 0.0))
        return 2.0 * out / u

    def cumulative(s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        return (_chord_integrals(s, ro) - _chord_integrals(s, ri)) / u

    return Profile(-ro, ro, density, cumulative, "annulus")


def _polygon_chords(x: np.ndarray, a: float, n: int, roll: float) -> np.ndarray:
    """Projected chord at offsets ``x`` of a regular n-gon of circumradius ``a`` centred on 0,
    lying on a face when ``roll`` is 0 and turned counter-clockwise by ``roll``."""
    ang = -0.5 * math.pi + math.pi / n + 2.0 * math.pi * np.arange(n) / n + roll
    s0, z0 = a * np.cos(ang), a * np.sin(ang)
    s1, z1 = np.roll(s0, -1), np.roll(z0, -1)
    lo_s, hi_s = np.minimum(s0, s1), np.maximum(s0, s1)
    xx = x[:, None]
    tol = 1e-12 * a
    on = (xx >= lo_s - tol) & (xx <= hi_s + tol)
    ds = s1 - s0
    vertical = np.abs(ds) <= tol
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.clip((xx - s0) / np.where(vertical, 1.0, ds), 0.0, 1.0)
    z_at = z0 + t * (z1 - z0)
    top = np.where(on, np.where(vertical, np.maximum(z0, z1), z_at), -np.inf).max(axis=1)
    bot = np.where(on, np.where(vertical, np.minimum(z0, z1), z_at), np.inf).min(axis=1)
    return np.maximum(top - bot, 0.0)


def prism_profile(
    circumradius_m: float,
    sides: int,
    unit_m: float,
    roll_rad: float = 0.0,
    *,
    inner_circumradius_m: float = 0.0,
) -> Profile:
    """A regular prism (faceted rod) lying across the beam, by default on one face.

    The cross-section is a regular polygon of ``sides`` sides and circumradius
    ``circumradius_m``; ``roll_rad`` turns it counter-clockwise about the rod's
    axis (the section seen with the profile's offset to the right and the beam
    travelling down) away from lying on a face. ``inner_circumradius_m`` > 0
    hollows it by the concentric polygon of that circumradius, the same way up:
    the shell of a faceted core-shell wire (its core is a second prism). A convex
    polygon's projected chord is piecewise linear between its vertices, and so is
    the difference of two, so the profile is tabulated there and exact. A
    hexagon on a face (ZnO) is a trapezoid: plateau of half width a/2 and height
    sqrt(3) a, feet at +-a. Amount = chord / ``unit_m``; line mass = the
    section's area / ``unit_m``.
    """
    a = _check_section("circumradius_m", circumradius_m)
    b = _check_section("inner_circumradius_m", inner_circumradius_m, zero=True)
    u = _check_section("unit_m", unit_m)
    n = int(sides)
    if n < 3:
        raise ValueError("a prism needs at least three sides")
    if b >= a:
        raise ValueError("inner_circumradius_m must be smaller than circumradius_m")
    roll = float(roll_rad)
    if not math.isfinite(roll):
        raise ValueError("roll_rad must be finite")
    ang = -0.5 * math.pi + math.pi / n + 2.0 * math.pi * np.arange(n) / n + roll
    knots = [a * np.cos(ang)] + ([b * np.cos(ang)] if b > 0.0 else [])
    xs = np.sort(np.concatenate(knots))
    xs = xs[np.concatenate([[True], np.diff(xs) > 1e-12 * a])]
    # the chord is linear between knots but may jump at one (a vertical face): take each
    # interval's two ends from two interior points
    h = np.diff(xs)
    q = np.concatenate([xs[:-1] + 0.25 * h, xs[:-1] + 0.75 * h])
    chord = _polygon_chords(q, a, n, roll)
    if b > 0.0:
        chord = np.maximum(chord - _polygon_chords(q, b, n, roll), 0.0)
    c1, c3 = chord[: h.size] / u, chord[h.size :] / u
    return _linear_pieces(xs, 1.5 * c1 - 0.5 * c3, 1.5 * c3 - 0.5 * c1, "prism")


def _linear_pieces(xs: np.ndarray, start: np.ndarray, end: np.ndarray, name: str) -> Profile:
    """A profile linear on each interval [xs[k], xs[k + 1]] from ``start[k]`` to ``end[k]``
    (so it may jump at a knot), zero outside; its cumulative integral is exact."""
    h = np.diff(xs)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * h * (start + end))])

    def piece(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = np.clip(np.searchsorted(xs, s, side="right") - 1, 0, h.size - 1)
        t = np.clip((s - xs[k]) / h[k], 0.0, 1.0)
        return k, start[k] + t * (end[k] - start[k])

    def density(s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        _, v = piece(s)
        return np.where((s >= xs[0]) & (s <= xs[-1]), v, 0.0)

    def cumulative(s: np.ndarray) -> np.ndarray:
        s = np.clip(np.asarray(s, dtype=np.float64), xs[0], xs[-1])
        k, v = piece(s)
        return cum[k] + (s - xs[k]) * 0.5 * (start[k] + v)

    return Profile(float(xs[0]), float(xs[-1]), density, cumulative, name)


def ribbon_profile(width_m: float, thickness_m: float, unit_m: float) -> Profile:
    """A flat ribbon (nanobelt) lying across the beam: ``thickness_m`` / ``unit_m`` over its
    width. Line mass width x thickness / unit_m."""
    w = _check_section("width_m", width_m)
    t = _check_section("thickness_m", thickness_m)
    u = _check_section("unit_m", unit_m)
    return _trapezoid(w / 2.0, w / 2.0, t / u, "ribbon")


__all__ += ["annulus_profile", "prism_profile", "ribbon_profile"]
