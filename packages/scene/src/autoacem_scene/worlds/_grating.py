"""A shadowed carbon grating replica on the particles-on-film world's support.

The magnification standard: a carbon replica of a ruled master, 2160 lines/mm both ways
(a "waffle": square blocks between crossed grooves, period 462.9 nm) or one way (parallel
lines), shadowed obliquely with Au/Pd (or Ge) so the relief shows, on a 400-mesh grid.
Every number is a spec field
(``grating_*``); the support it lies on is the world's (a continuous a-C film, mostly).

What a pixel holds, in the lattice frame (U, V) (the world turned by ``grating_angle_deg``,
displaced by ``grating_waviness_nm`` of smooth noise of ``grating_waviness_um``):

- carbon: the replica is the support film (``support_nm``) following a relief of height h.
  A conformal film adds its walls, a line of h x t per unit length of block edge; solid
  lands (``grating_relief_fill`` 1) add h over the lands instead (a mix between);
- metal: ``grating_shadow_nm`` on every lit flat; none in the shadow a block casts on the
  groove behind it, of length h / tan(elevation) along the flux (each in-plane component
  held to the groove); the wall facing the flux takes what its shadow misses, a line of
  that length times the thickness. The metal's mean is the shadowing thickness, exactly.
  Lines ("lines") have the V terms alone.

Every term is an indicator (or a comb of edges) periodic along U or V, averaged over a
square of the pixel's side in the lattice frame (exact for a lattice at the view's own
angle; the mean is exact at any angle), so a pixel larger than a period holds the area
average and its moire, never a point sample.

The waviness is a sum of ``_WAVE_TERMS`` cosines per axis with hashed wave vectors (their
length 2 pi / ``grating_waviness_um`` within a factor 2 either way) and phases: an exact
function of the world point, evaluated per pixel as one small matrix product, so views
that share pixels displace them alike (a wall's whole line moves pixel when its position
moves by a hair, so an interpolated field would split overlapping views).

Missing blocks (``grating_missing_fraction``, hashed per lattice cell; for lines a period-
long piece of a line) take away their own relief, walls, lit-wall metal and the shadow they
cast, wherever those fall: while a period spans two pixels each missing block's terms are
evaluated on the pixels round it and subtracted; beyond, the lattice keeps the expected
share. A pixel straddling a missing and a present block keeps the present one's walls.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ._common import _NM, _UM
from .base import hash_ints, uniform_cols

#: Cosine terms per axis of the waviness.
_WAVE_TERMS = 6


def _rect(t: np.ndarray, period: float, start: float, length: float, w: float) -> np.ndarray:
    """The mean over [t - w/2, t + w/2] of the indicator of [start, start + length) modulo
    the period."""
    if length <= 0.0:
        return np.zeros(np.shape(t))

    def cum(s: np.ndarray) -> np.ndarray:  # the indicator's integral from 0 to s
        q = np.floor(s / period)
        return q * length + np.minimum(s - q * period, length)

    return (cum(t + 0.5 * w - start) - cum(t - 0.5 * w - start)) / w


def _comb(t: np.ndarray, period: float, at: float, w: float) -> np.ndarray:
    """The mean over [t - w/2, t + w/2] of a comb of unit impulses at ``at`` modulo the
    period (impulses per metre)."""
    a = np.floor((t + 0.5 * w - at) / period)
    b = np.floor((t - 0.5 * w - at) / period)
    return (a - b) / w


def _seg(t: np.ndarray, a: np.ndarray, length: float, w: float) -> np.ndarray:
    """The mean over [t - w/2, t + w/2] of the indicator of [a, a + length) (one copy)."""
    if length <= 0.0:
        return np.zeros(np.shape(t))
    lo = np.maximum(a, t - 0.5 * w)
    hi = np.minimum(a + length, t + 0.5 * w)
    return np.clip(hi - lo, 0.0, None) / w


def _imp(t: np.ndarray, a: np.ndarray, w: float) -> np.ndarray:
    """The mean over (t - w/2, t + w/2] of one unit impulse at ``a`` (``_comb``'s copy)."""
    return ((a > t - 0.5 * w) & (a <= t + 0.5 * w)) / w


def _wave(r: Any) -> tuple[np.ndarray, np.ndarray]:
    """The waviness' displacements along U and V per pixel (flat): ``_WAVE_TERMS`` cosines
    each, amplitude ``grating_waviness_nm`` in all (rms), as sums cos(alpha_j + beta_i) over
    the view's columns j and rows i (its pixel map is affine)."""
    s, g = r.s, r.g
    p = g.pixel_m
    m = -1.0 if g.mirror else 1.0
    uc = (np.arange(g.nx) + 0.5 - g.nx / 2.0) * p  # a column's offset along the view's x
    vr = m * (np.arange(g.ny) + 0.5 - g.ny / 2.0) * p
    c, sn = math.cos(g.rotation_rad), math.sin(g.rotation_rad)
    nt = _WAVE_TERMS
    u = uniform_cols(hash_ints(r.w.key("grating_wave"), np.arange(2 * nt)), 3)
    kk = 2.0 * math.pi / (s.grating_waviness_um * _UM) * 2.0 ** (2.0 * u[:, 0] - 1.0)
    th = 2.0 * math.pi * u[:, 1]
    kx, ky = kk * np.cos(th), kk * np.sin(th)
    alpha = (2.0 * math.pi * u[:, 2] + kx * g.center_x_m + ky * g.center_y_m)[:, None] + (
        kx * c + ky * sn)[:, None] * uc[None, :]  # fmt: skip
    beta = (ky * c - kx * sn)[:, None] * vr[None, :]  # (2 nt, ny)
    amp = s.grating_waviness_nm * _NM * math.sqrt(2.0 / nt)
    out = []
    for part in (slice(0, nt), slice(nt, 2 * nt)):
        cols = np.concatenate([np.cos(alpha[part]), np.sin(alpha[part])])  # (2 nt', nx)
        rows = np.concatenate([np.cos(beta[part]), -np.sin(beta[part])]).T  # (ny, 2 nt')
        out.append((amp * (rows @ cols)).ravel())
    return out[0], out[1]


def amounts(r: Any) -> dict[str, np.ndarray]:
    """The grating's extra carbon and its shadowing metal per pixel (nm, area-averaged over
    the view's pixels, on the supported part of each), keyed by phase; what it shows of the
    lattice (pixels a period, the modulation) is left on ``r.grating_view``."""
    s, g = r.s, r.g
    period = s.grating_period_nm * _NM
    p = r.p
    col = np.arange(g.nx) + 0.5
    row = np.arange(g.ny) + 0.5
    x, y = g.pixel_to_world(col[None, :], row[:, None])
    x, y = (a.ravel() for a in np.broadcast_arrays(x, y))
    ang = math.radians(s.grating_angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    u = ca * x + sa * y
    v = -sa * x + ca * y
    if s.grating_waviness_nm > 0.0:
        du, dv = _wave(r)
        u, v = u + du, v + dv
    land = s.grating_land_fraction * period
    gap = period - land
    lu = _rect(u, period, 0.0, land, p)
    lv = _rect(v, period, 0.0, land, p)
    waffle = s.grating_kind == "waffle"
    h = s.grating_relief_nm * _NM
    t_film = s.lacey_nm if s.support == "lacey" else s.support_nm
    fill = s.grating_relief_fill
    # carbon: walls of a conformal film (a line of h x t per edge), or solid lands
    cv = _comb(v, period, 0.0, p) + _comb(v, period, land, p)
    if waffle:
        cu = _comb(u, period, 0.0, p) + _comb(u, period, land, p)
        walls = cu * lv + lu * cv
        lands = lu * lv
    else:
        walls, lands = cv, lv
    k_wall, k_land = (1.0 - fill) * h * t_film, fill * s.grating_relief_nm
    carbon = k_wall * walls + k_land * lands
    metal = None
    sl = _shadow_lengths(s, gap)
    if s.grating_shadow_material and s.grating_shadow_nm > 0.0:
        dev = np.zeros(x.size)  # the metal's deviation from its flat thickness, in units of it
        for along, across, (length, forward), use in ((u, lv, sl[0], waffle),
                                                      (v, lu, sl[1], True)):  # fmt: skip
            if not use or length <= 0.0:
                continue
            if forward:  # the flux runs toward +U: shadow beyond the block, wall at 0
                sh, wall = _rect(along, period, land, length, p), _comb(along, period, 0.0, p)
            else:
                sh = _rect(along, period, period - length, length, p)
                wall = _comb(along, period, land, p)
            cross = across if waffle else 1.0
            dev += (length * wall - sh) * cross
        metal = s.grating_shadow_nm * dev
    missing = s.grating_missing_fraction
    if missing > 0.0:
        if p < 0.5 * period:
            gone = _missing_blocks(r, u, v, period, land, sl, k_wall, k_land, metal is not None)
            if gone is not None:
                carbon = carbon - gone[0]
                if metal is not None:
                    metal = metal - s.grating_shadow_nm * gone[1]
        else:
            carbon = carbon * (1.0 - missing)
            if metal is not None:
                metal = metal * (1.0 - missing)
    share = r.sup_frac * r.sq_share  # the supported part of each pixel
    out = {"a-C": carbon * share}
    on = share > 0.0
    r.grating_view = {
        "grating_px_per_period": float(period / p),
        "grating_carbon_sd_nm": float(np.std(carbon[on])) if np.any(on) else 0.0,
        "grating_metal_sd_nm": float(np.std(metal[on])) if (metal is not None
                                                            and np.any(on)) else 0.0,
    }  # fmt: skip
    if metal is not None:
        out[s.grating_shadow_material] = s.grating_shadow_nm * share + metal * share
    return out


def _shadow_lengths(s: Any, gap: float) -> tuple[tuple[float, bool], tuple[float, bool]]:
    """Per lattice axis (U, V): the shadow's length on the groove floor (the flux's in-plane
    component times h / tan(elevation), held to the groove) and whether the flux runs
    toward + (shadow beyond a block, lit wall at its start)."""
    h = s.grating_relief_nm * _NM
    shade = h / math.tan(math.radians(s.grating_shadow_angle_deg))
    az = math.radians(s.grating_shadow_azimuth_deg)
    out = []
    for comp in (math.cos(az), math.sin(az)):
        out.append((min(abs(comp) * shade, gap), comp > 0.0))
    return out[0], out[1]


def _missing_blocks(r: Any, u: np.ndarray, v: np.ndarray, period: float, land: float,
                    sl: tuple[tuple[float, bool], tuple[float, bool]], k_wall: float,
                    k_land: float, metal: bool) -> tuple[np.ndarray, np.ndarray] | None:  # fmt: skip
    """The carbon (nm) and the metal's deviation (in shadowing thicknesses) the view's
    missing blocks would have held, per pixel, or None when none reach the view: each
    block's own terms (lands, walls, the shadow it casts, its lit wall) on the pixels round
    it. Blocks are cells (mu, mv) of the lattice (for lines, a period-long piece of line mv);
    a cell is missing when its hash falls under ``grating_missing_fraction``."""
    s, g, p = r.s, r.g, r.p
    waffle = s.grating_kind == "waffle"
    # a block's terms lie in [m P - gap, m P + P] along each axis (its shadow cast back into
    # the groove before it, its land, its shadow beyond), plus half a pixel
    gap = period - land
    reach = period + p
    iu0 = math.floor((float(u.min()) - reach) / period)
    iu1 = math.floor((float(u.max()) + reach) / period)
    iv0 = math.floor((float(v.min()) - reach) / period)
    iv1 = math.floor((float(v.max()) + reach) / period)
    mu, mv = np.meshgrid(np.arange(iu0, iu1 + 1), np.arange(iv0, iv1 + 1), indexing="ij")
    mu, mv = mu.ravel(), mv.ravel()
    hit = uniform_cols(hash_ints(r.w.key("grating_missing"), mu, mv), 1)[:, 0]
    gone = np.flatnonzero(hit < s.grating_missing_fraction)
    if gone.size == 0:
        return None
    mu, mv = mu[gone], mv[gone]
    # each block's pixels: the box of its cell grown by a period and a pixel, in the view
    ang = math.radians(s.grating_angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    margin = (s.grating_waviness_nm * _NM * math.sqrt(2.0 * _WAVE_TERMS) if
              s.grating_waviness_nm > 0.0 else 0.0) + p  # fmt: skip
    ua, ub = mu * period - gap, (mu + 1) * period
    va, vb = mv * period - gap, (mv + 1) * period
    cu = np.stack([ua, ub, ua, ub], 1).astype(np.float64)
    cv = np.stack([va, va, vb, vb], 1).astype(np.float64)
    cx, cy = ca * cu - sa * cv, sa * cu + ca * cv
    pc, pr = g.world_to_pixel(cx, cy)
    mpx = margin / p
    c0 = np.maximum(np.floor(pc.min(axis=1) - mpx).astype(np.int64), 0)
    c1 = np.minimum(np.ceil(pc.max(axis=1) + mpx).astype(np.int64), g.nx)
    r0 = np.maximum(np.floor(pr.min(axis=1) - mpx).astype(np.int64), 0)
    r1 = np.minimum(np.ceil(pr.max(axis=1) + mpx).astype(np.int64), g.ny)
    ok = (c1 > c0) & (r1 > r0)
    if not np.any(ok):
        return None
    mu, mv, c0, c1, r0, r1 = (a[ok] for a in (mu, mv, c0, c1, r0, r1))
    wc, wr = int((c1 - c0).max()), int((r1 - r0).max())
    jj = c0[:, None, None] + np.arange(wc)[None, None, :]
    ii = r0[:, None, None] + np.arange(wr)[None, :, None]
    inside = (jj < c1[:, None, None]) & (ii < r1[:, None, None])
    blk = np.broadcast_to(np.arange(mu.size)[:, None, None], inside.shape)[inside]
    pix = (np.broadcast_to(ii, inside.shape) * g.nx + np.broadcast_to(jj, inside.shape))[inside]
    tu, tv = u[pix], v[pix]
    u0, v0 = mu[blk] * period, mv[blk] * period
    # along U a block's land (a line's piece: a whole period), along V its land
    lu = _seg(tu, u0, land if waffle else period, p)
    lv = _seg(tv, v0, land, p)
    walls = (_imp(tv, v0, p) + _imp(tv, v0 + land, p)) * lu
    if waffle:
        walls = walls + (_imp(tu, u0, p) + _imp(tu, u0 + land, p)) * lv
    carbon = k_wall * walls + k_land * lv * lu
    dev = np.zeros(pix.size)
    if metal:
        for along, a0, across, (length, forward), use in ((tu, u0, lv, sl[0], waffle),
                                                          (tv, v0, lu, sl[1], True)):  # fmt: skip
            if not use or length <= 0.0:
                continue
            if forward:
                sh, wall = _seg(along, a0 + land, length, p), _imp(along, a0, p)
            else:
                sh, wall = _seg(along, a0 - length, length, p), _imp(along, a0 + land, p)
            dev += (length * wall - sh) * across
    n = g.nx * g.ny
    return np.bincount(pix, carbon, minlength=n), np.bincount(pix, dev, minlength=n)


def instance_attrs(s: Any) -> dict[str, float | str]:
    """What a support instance under the grating records of it."""
    return {"grating_period_nm": s.grating_period_nm, "grating_kind": s.grating_kind,
            "grating_angle_deg": s.grating_angle_deg,
            "grating_shadow_material": s.grating_shadow_material}  # fmt: skip


__all__ = ["amounts", "instance_attrs"]
