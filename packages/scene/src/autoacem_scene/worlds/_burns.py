"""Burn craters on the particles-on-film world's deposit.

What laser (or long beam) exposure leaves on a metal deposit on thin carbon, such as sputtered
Au: holes of 0.5 to ~10 um, asymmetric and roughly triangular, their core gone,
ringed by an impact zone of coarsened metal, made in series a few micrometres apart, away
from the bars. Every number is a spec field (``burn_*``); none are made unless
``burn_series_per_square`` > 0.

Each square (or chip window) holds a Poisson number of series, hashed by its indices: a
series is a row of burns along a heading (``burn_row_fraction`` of them) or a scatter on a
jittered square lattice round its start, neighbours ``burn_gap_um`` apart rim to rim (the
gap is drawn per series; a row's centres step by the two burns' outer radii plus the gap,
a scatter's lattice pitch is twice its largest burn's plus the gap, jittered by at most the
gap, so no two burns of a series overlap), its burns kept at least ``burn_min_bar_um`` from
the bars. A burn is a lobed ellipse (radius R (1 + L cos k phi), k ``burn_lobes``,
stretched by its aspect at its own angle) with:

- a core where the deposit (particles, residue, a metal film) loses ``burn_core_loss`` of
  its matter, and, in ``burn_support_loss_fraction`` of the burns, the support film goes
  too and with it everything it held (the core loses all);
- a rim ``burn_rim_width`` R wide, raised (displaced matter: the deposit's amount times
  1 + excess) in ``burn_rim_raised_fraction`` of them, thinned (times 1 - excess) in the rest;
- a heat-affected zone out to ``burn_haz_ratio`` R where the deposit keeps its matter but
  covers ``burn_haz_coverage_drop`` less of the support: particles' cover drops, and a
  metal island film's islands coarsen ``burn_haz_coarsening`` times (to the nearest half
  octave) into fewer, thicker ones (``_island_film``), its mass kept.

Nanosheets on the same deposit lose their layers by the amount factor, as the deposit's
matter, and their labels with them (``apply_to_films``); the heat-affected zone leaves them
whole. Both rules are assumed and are no spec fields.

A view evaluates them as per-pixel factors on what the world deposited: on the support's
amounts, on the deposit's amounts and on its covered share, each the mean of the burn's
profile over the pixel (an edge ramp a pixel wide; a burn under half a pixel by its areas), so
the matter a burn removes is the same at every pixel size. Each burn reaching the view is a
``burn_crater`` instance (``labels.VOCABULARY`` v9) under its square's support, its weights
negative where it removes matter and positive on a raised rim (the labels take the sign as
the contrast); the zone, which keeps the mass, is in its attributes. Nothing here holds
state.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np

from ..types import Instance
from ._common import _UM
from .base import hash_ints, instance_ids, poisson_counts, uniform_cols

#: Weights under this magnitude are left out of a burn's instance.
_MIN_WEIGHT = 1e-3
#: A view draws at most this many burns (a cap for safety), and labels at most this many
#: (the largest a pixel or more across).
_MAX_BURNS = 50000
_MAX_LABELS = 200
#: Burns whose windows span at most this many pixels take this many samples a pixel each way.
_SUB_SIDE = 16
_SUB = 4
#: Burns reaching under this many pixels are squares of their areas (``_boxes``); those whose
#: windows span more than _CLIP_SIDE pixels are evaluated on their windows cut to the view.
_BOX_PX = 2.0
_CLIP_SIDE = 96


class Burns(NamedTuple):
    """A view's burn factors (flat, per pixel) and instances, and the heat-affected zones
    per pixel: the share of the pixel in one (``haz``), and the coverage drop and the
    coarsening of the burn whose zone holds most of it (``haz_drop``, ``haz_coarse``)."""

    f_sup: np.ndarray
    f_dep: np.ndarray
    f_cov: np.ndarray
    instances: list[Instance]
    haz: np.ndarray
    haz_drop: np.ndarray
    haz_coarse: np.ndarray


def _log_draw(rng: tuple[float, float], u: np.ndarray) -> np.ndarray:
    lo, hi = rng
    return lo * np.exp(u * math.log(hi / lo))


def draw(world: Any, i: np.ndarray, j: np.ndarray) -> dict[str, np.ndarray]:
    """Every burn of cells (i, j) (indices of squares or chip windows), as arrays: centre,
    radius, aspect, angle, lobes and their phase, support lost, core loss, rim width and
    signed excess, heat-affected radius ratio, coverage drop and coarsening, the cell and
    the series."""
    s = world.spec
    i = np.asarray(i, dtype=np.int64)
    j = np.asarray(j, dtype=np.int64)
    key = world.key("burns")
    lam = s.burn_series_per_square
    cnt = poisson_counts(uniform_cols(hash_ints(key, i, j), 1)[:, 0], lam)
    cnt = np.where(world.cell_valid(i, j), cnt, 0)
    tot = int(cnt.sum())
    names = ("x", "y", "r", "aspect", "angle", "lobe", "lobes", "lobe_phase", "support_lost",
             "loss", "rim_w", "rim_excess", "haz", "haz_drop", "coarse", "ci", "cj", "series",
             "slot", "h")  # fmt: skip
    if tot == 0:
        return {k: np.zeros(0) for k in names}
    cell = np.repeat(np.arange(i.size), cnt)
    sslot = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    hs = hash_ints(key ^ 0x5E21E5, i[cell], j[cell], sslot)
    us = uniform_cols(hs, 7)
    nb = np.maximum(1, np.round(_log_draw(s.burn_per_series, us[:, 0]))).astype(np.int64)
    gap = _log_draw(s.burn_gap_um, us[:, 1]) * _UM
    row = us[:, 2] < s.burn_row_fraction
    head = 2.0 * math.pi * us[:, 3]
    x0, y0, x1, y1 = (np.asarray(a, dtype=np.float64) for a in world.base._carrier.open_box(i, j))
    margin = s.burn_min_bar_um * _UM
    bx0, by0 = x0[cell] + margin, y0[cell] + margin
    bx1, by1 = x1[cell] - margin, y1[cell] - margin
    sx = bx0 + us[:, 4] * np.maximum(bx1 - bx0, 0.0)
    sy = by0 + us[:, 5] * np.maximum(by1 - by0, 0.0)
    # burns of each series (contiguous by series)
    ser = np.repeat(np.arange(tot), nb)
    first = np.cumsum(nb) - nb
    k = np.arange(ser.size) - first[ser]
    hb = hash_ints(key ^ 0xB0B, i[cell[ser]], j[cell[ser]], sslot[ser], k)
    ub = uniform_cols(hb, 15)
    rim_sign = np.where(ub[:, 10] < s.burn_rim_raised_fraction, 1.0, -1.0)
    excess = _log_draw(s.burn_rim_excess, ub[:, 11])
    lost = (ub[:, 7] < s.burn_support_loss_fraction).astype(np.float64)
    # the islands' coarsening, to the nearest half octave (a few lattices per view)
    coarse = 2.0 ** (0.5 * np.round(2.0 * np.log2(_log_draw(s.burn_haz_coarsening, ub[:, 14]))))
    out = {
        "r": 0.5 * _log_draw(s.burn_diameter_um, ub[:, 2]) * _UM,
        "aspect": _log_draw(s.burn_aspect, ub[:, 3]),
        "angle": math.pi * ub[:, 4],
        "lobe": _log_draw(s.burn_lobe_strength, ub[:, 5]),
        "lobe_phase": 2.0 * math.pi * ub[:, 6],
        "lobes": np.full(ser.size, float(s.burn_lobes)),
        "support_lost": lost,
        # the support gone, nothing it held stays
        "loss": np.where(lost > 0.0, 1.0, _log_draw(s.burn_core_loss, ub[:, 8])),
        "rim_w": _log_draw(s.burn_rim_width, ub[:, 9]),
        "rim_excess": np.where(rim_sign > 0.0, excess, -np.minimum(excess, 1.0)),
        "haz": _log_draw(s.burn_haz_ratio, ub[:, 12]),
        "haz_drop": _log_draw(s.burn_haz_coverage_drop, ub[:, 13]),
        "coarse": coarse,
        "ci": i[cell[ser]].astype(np.float64), "cj": j[cell[ser]].astype(np.float64),
        "series": sslot[ser].astype(np.float64), "slot": k.astype(np.float64),
    }  # fmt: skip
    # the outer rim's bound, and the positions: a row steps by both burns' bounds plus the
    # gap; a scatter sits on a lattice of pitch twice the series' largest bound plus the gap,
    # each burn jittered by at most half the gap each way
    ext = out["r"] * (1.0 + out["lobe"]) * np.sqrt(out["aspect"]) * (1.0 + out["rim_w"])
    cum = np.cumsum(ext) - ext
    before = cum - cum[first][ser]  # the series' bounds before this burn
    along = 2.0 * before + ext - ext[first][ser] + k * gap[ser]
    side = np.ceil(np.sqrt(nb)).astype(np.int64)
    pitch = 2.0 * np.maximum.reduceat(ext, first) + gap
    gx = (k % side[ser] - 0.5 * (side[ser] - 1)) * pitch[ser] + (ub[:, 0] - 0.5) * gap[ser]
    gy = (k // side[ser] - 0.5 * (side[ser] - 1)) * pitch[ser] + (ub[:, 1] - 0.5) * gap[ser]
    ch, sh = np.cos(head[ser]), np.sin(head[ser])
    bx = np.where(row[ser], sx[ser] + along * ch, sx[ser] + ch * gx - sh * gy)
    by = np.where(row[ser], sy[ser] + along * sh, sy[ser] + sh * gx + ch * gy)
    inside = (bx >= bx0[ser]) & (bx <= bx1[ser]) & (by >= by0[ser]) & (by <= by1[ser])
    out["x"], out["y"] = bx, by
    out = {name: a[inside] for name, a in out.items()}
    out["h"] = hb[inside]
    return out


def _reach(b: dict[str, np.ndarray]) -> np.ndarray:
    """How far a burn's heat-affected zone reaches from its centre (a bound)."""
    hz = np.maximum(b["haz"], 1.0 + b["rim_w"])
    return b["r"] * (1.0 + b["lobe"]) * np.sqrt(b["aspect"]) * hz


def _areas(b: dict[str, np.ndarray], q: np.ndarray) -> tuple[np.ndarray, ...]:
    """The core's, the rim's and the heat-affected zone's (beyond the rim) areas."""
    core = math.pi * b["r"][q] ** 2 * (1.0 + 0.5 * b["lobe"][q] ** 2)
    rim_o = (1.0 + b["rim_w"][q]) ** 2
    haz_o = np.maximum(b["haz"][q], 1.0 + b["rim_w"][q]) ** 2
    return core, core * (rim_o - 1.0), core * (haz_o - rim_o)


def render(r: Any) -> Burns | None:
    """The burns reaching a view (``_Render``): per-pixel factors and instances, or None
    when none reach it."""
    w, s, g = r.w, r.s, r.g
    reach_max = 0.5 * s.burn_diameter_um[1] * _UM * (1.0 + s.burn_lobe_strength[1]) * math.sqrt(
        s.burn_aspect[1]) * max(s.burn_haz_ratio[1], 1.0 + s.burn_rim_width[1])  # fmt: skip
    x0, y0, x1, y1 = g.world_bounds(reach_max)
    ci, cj = w.cell_of(np.array([x0, x1, x0, x1]), np.array([y0, y0, y1, y1]))
    ia, ib, ja, jb = int(ci.min()), int(ci.max()), int(cj.min()), int(cj.max())
    if (ib - ia + 1) * (jb - ja + 1) > 1_000_000:
        return None
    ii, jj = np.meshgrid(np.arange(ia, ib + 1), np.arange(ja, jb + 1), indexing="ij")
    b = draw(w, ii.ravel(), jj.ravel())
    if b["x"].size == 0:
        return None
    reach = _reach(b)
    vis = np.flatnonzero(r._cull(b["x"], b["y"], reach))[:_MAX_BURNS]
    if vis.size == 0:
        return None
    n = r.npix
    p = r.p
    # every burn's (pixel, core, rim, heat-affected) entries: under _BOX_PX pixels of reach
    # as nested squares of its areas, the rest on windows of a common side per size group
    parts = []
    small = vis[reach[vis] < _BOX_PX * p]
    if small.size:
        parts.append(_boxes(r, b, small))
    rest = vis[reach[vis] >= _BOX_PX * p]
    if rest.size:
        side = np.ceil(2.0 * reach[rest] / p).astype(np.int64) + 3
        group = np.minimum(np.ceil(np.log2(side)).astype(np.int64), 30)
        for q in rest[side > _CLIP_SIDE]:  # large burns: their windows cut to the view
            parts.append(_clipped(r, b, int(q), float(reach[q])))
        keep = side <= _CLIP_SIDE
        rest, side, group = rest[keep], side[keep], group[keep]
        for gk in np.unique(group):
            sel = rest[group == gk]
            big = int(side[group == gk].max())
            sub = _SUB if big <= _SUB_SIDE else 1  # small burns: 4 x 4 samples a pixel
            step = max(1, int(2e6 // (big * big * sub * sub)))
            for a in range(0, sel.size, step):
                parts.append(_windows(r, b, sel[a : a + step], big, sub))
    row = np.concatenate([q for q, _, _, _, _ in parts])
    pix = np.concatenate([x for _, x, _, _, _ in parts])
    core = np.concatenate([c for _, _, c, _, _ in parts])
    rim = np.concatenate([c for _, _, _, c, _ in parts])
    haz = np.concatenate([c for _, _, _, _, c in parts])
    loss, exc = b["loss"][row], b["rim_excess"][row]
    once = np.bincount(pix, minlength=n)[pix] == 1  # pixels a single burn reaches
    f_sup = _product(n, pix, 1.0 - b["support_lost"][row] * core, once)
    f_dep = _product(n, pix, np.maximum(1.0 - loss * core + exc * rim, 0.0), once)
    thin = np.minimum(exc, 0.0)  # a thinned rim covers less; a raised one as much, thicker
    f_cov = _product(n, pix, np.maximum((1.0 - loss * core) * (1.0 + thin * rim)
                                        * (1.0 - b["haz_drop"][row] * haz), 0.0), once)  # fmt: skip
    # the heat-affected zones per pixel: their share, and the drop and coarsening of the
    # burn whose zone holds most of the pixel
    z_share = np.minimum(np.bincount(pix, haz, minlength=n), 1.0)
    z_drop, z_coarse = np.zeros(n), np.ones(n)
    inz = np.flatnonzero(haz > 0.0)
    if inz.size:
        order = inz[np.lexsort((haz[inz], pix[inz]))]
        ps = pix[order]
        last = np.r_[ps[1:] != ps[:-1], True]
        z_drop[ps[last]] = b["haz_drop"][row[order][last]]
        z_coarse[ps[last]] = b["coarse"][row[order][last]]
    # instances: the largest burns a pixel or more across, removed matter negative
    wt = np.where(exc > 0.0, 1.0, -1.0) * rim - core
    keep = np.abs(wt) >= _MIN_WEIGHT
    row, pix, wt = row[keep], pix[keep], wt[keep]
    labelled = vis[2.0 * b["r"][vis] >= p]
    labelled = labelled[np.argsort(-b["r"][labelled], kind="stable")][:_MAX_LABELS]
    insts: list[Instance] = []
    if labelled.size and row.size:
        order = np.argsort(row, kind="stable")
        row, pix, wt = row[order], pix[order], wt[order]
        lo = np.searchsorted(row, labelled, side="left")
        hi = np.searchsorted(row, labelled, side="right")
        ids = instance_ids(b["h"][labelled])
        sup_ids = r._support_ids(b["x"][labelled], b["y"][labelled])
        for k, q in enumerate(labelled):
            if hi[k] <= lo[k]:
                continue
            iid, par = int(ids[k]), int(sup_ids[k])
            r.parent_of[iid] = par
            insts.append(Instance(iid, par, "burn_crater", _attrs(b, int(q)),
                                  pix[lo[k]:hi[k]].astype(np.int64),
                                  wt[lo[k]:hi[k]].astype(np.float32)))  # fmt: skip
    return Burns(f_sup, f_dep, f_cov, insts, z_share, z_drop, z_coarse)


def _product(n: int, pix: np.ndarray, fac: np.ndarray, once: np.ndarray) -> np.ndarray:
    """Per pixel, the product of the factors of the entries on it (1 where none): set where
    one entry lies on a pixel, multiplied in where several do (``np.multiply.at``, slow on
    a whole view, only for those)."""
    out = np.ones(n)
    out[pix[once]] = fac[once]
    if not np.all(once):
        np.multiply.at(out, pix[~once], fac[~once])
    return out


def _attrs(b: dict[str, np.ndarray], q: int) -> dict[str, float | int]:
    return {
        "diameter_um": float(2.0 * b["r"][q] / _UM), "aspect": float(b["aspect"][q]),
        "orientation_deg": float(math.degrees(b["angle"][q])),
        "lobe_strength": float(b["lobe"][q]), "lobes": int(b["lobes"][q]),
        "support_lost": int(b["support_lost"][q]),
        "core_loss": float(b["loss"][q]), "rim_excess": float(b["rim_excess"][q]),
        "rim_width_um": float(b["rim_w"][q] * b["r"][q] / _UM),
        "haz_radius_um": float(b["haz"][q] * b["r"][q] / _UM),
        "haz_coverage_drop": float(b["haz_drop"][q]), "haz_coarsening": float(b["coarse"][q]),
        "series": int(b["series"][q]), "index_in_series": int(b["slot"][q]),
        "square_ix": int(b["ci"][q]), "square_iy": int(b["cj"][q]),
    }  # fmt: skip


def _boxes(r: Any, b: dict[str, np.ndarray], q: np.ndarray) -> tuple[np.ndarray, ...]:
    """Burns of a pixel or two: the core, the core with its rim and with its heat-affected zone
    as view-aligned squares of their exact areas round the centre, their overlaps with the
    pixels (exact areas, so the matter removed does not depend on the pixel)."""
    g, p = r.g, r.p
    col, row = g.world_to_pixel(b["x"][q], b["y"][q])
    core, rim, haz = _areas(b, q)
    sides = np.sqrt(np.stack([core, core + rim, core + rim + haz], 1)) / p  # (n, 3) in pixels
    w = math.ceil(float(sides[:, 2].max())) + 2
    j0 = np.floor(col - 0.5 * w + 0.5).astype(np.int64)
    i0 = np.floor(row - 0.5 * w + 0.5).astype(np.int64)
    off = np.arange(w)
    jj, ii = j0[:, None] + off[None, :], i0[:, None] + off[None, :]

    def overlap(lo: np.ndarray, centre: np.ndarray, half: np.ndarray) -> np.ndarray:
        a = np.maximum(lo, (centre - half)[:, None])
        bb = np.minimum(lo + 1.0, (centre + half)[:, None])
        return np.clip(bb - a, 0.0, None)

    cov = []
    for k in range(3):
        ox = overlap(jj.astype(np.float64), col, 0.5 * sides[:, k])
        oy = overlap(ii.astype(np.float64), row, 0.5 * sides[:, k])
        cov.append((oy[:, :, None] * ox[:, None, :]).reshape(q.size, -1))
    pix_j = np.broadcast_to(jj[:, None, :], (q.size, w, w)).reshape(q.size, -1)
    pix_i = np.broadcast_to(ii[:, :, None], (q.size, w, w)).reshape(q.size, -1)
    c0, c1, c2 = cov
    ok = (c2 > 0.0) & (pix_j >= 0) & (pix_j < g.nx) & (pix_i >= 0) & (pix_i < g.ny)
    rows = np.broadcast_to(q[:, None], ok.shape)[ok]
    return rows, (pix_i * g.nx + pix_j)[ok], c0[ok], (c1 - c0)[ok], (c2 - c1)[ok]


def _clipped(r: Any, b: dict[str, np.ndarray], q: int, reach: float) -> tuple[np.ndarray, ...]:
    """A large burn on its window cut to the view (one sample a pixel)."""
    g, p = r.g, r.p
    col, row = g.world_to_pixel(b["x"][q : q + 1], b["y"][q : q + 1])
    c0, r0, rp = float(col[0]), float(row[0]), reach / p
    ja, jb = max(math.floor(c0 - rp - 1.0), 0), min(math.ceil(c0 + rp + 1.0), g.nx)
    ia, ib = max(math.floor(r0 - rp - 1.0), 0), min(math.ceil(r0 + rp + 1.0), g.ny)
    if ja >= jb or ia >= ib:
        z = np.zeros(0)
        return z.astype(np.int64), z.astype(np.int64), z, z, z
    jj, ii = np.meshgrid(np.arange(ja, jb), np.arange(ia, ib))
    # a window wholly in the core, or wholly in the zone beyond the rim (a view inside a
    # large burn): its shares are 1 and 0 at every pixel, as _shares would give them
    pc = np.array([ja + 0.5, jb - 0.5])
    pr = np.array([ia + 0.5, ib - 0.5])
    far = p * math.hypot(float(np.abs(pc - c0).max()), float(np.abs(pr - r0).max()))
    near = p * math.hypot(max(pc[0] - c0, 0.0, c0 - pc[1]), max(pr[0] - r0, 0.0, r0 - pr[1]))
    st, rr, lobe = math.sqrt(float(b["aspect"][q])), float(b["r"][q]), float(b["lobe"][q])
    hz = max(float(b["haz"][q]), 1.0 + float(b["rim_w"][q]))
    full = np.ones(jj.size)
    zero = np.zeros(jj.size)
    if far * st <= rr * (1.0 - lobe) - p:
        core, rim, haz = full[None, :], zero[None, :], zero[None, :]
    elif (near / st >= (1.0 + float(b["rim_w"][q])) * rr * (1.0 + lobe) + p
          and far * st <= hz * rr * (1.0 - lobe) - p):  # fmt: skip
        core, rim, haz = zero[None, :], zero[None, :], full[None, :]
    else:
        core, rim, haz = _shares(r, b, np.array([q]), jj.reshape(1, -1), ii.reshape(1, -1), 1)
    ok = (core > 0.0) | (rim > 0.0) | (haz > 0.0)
    pix = (ii * g.nx + jj).reshape(1, -1)
    return np.full(int(ok.sum()), q, dtype=np.int64), pix[ok], core[ok], rim[ok], haz[ok]


def _windows(r: Any, b: dict[str, np.ndarray], q: np.ndarray, side: int, sub: int
             ) -> tuple[np.ndarray, ...]:  # fmt: skip
    """Burns of half a pixel or more: their core, rim and heat-affected shares at the pixels
    of windows of ``side`` round them (cut to the view), by the signed distance to the
    outline at ``sub`` x ``sub`` samples a pixel (a ramp a sample wide), averaged."""
    g = r.g
    col, row = g.world_to_pixel(b["x"][q], b["y"][q])
    j0 = np.floor(col - 0.5 * side + 0.5).astype(np.int64)
    i0 = np.floor(row - 0.5 * side + 0.5).astype(np.int64)
    off = np.arange(side)
    jj = (j0[:, None, None] + off[None, None, :]) + np.zeros((1, side, 1), np.int64)
    ii = (i0[:, None, None] + off[None, :, None]) + np.zeros((1, 1, side), np.int64)
    jj, ii = jj.reshape(q.size, -1), ii.reshape(q.size, -1)
    inview = (jj >= 0) & (jj < g.nx) & (ii >= 0) & (ii < g.ny)
    core, rim, haz = _shares(r, b, q, jj, ii, sub)
    ok = inview & ((core > 0.0) | (rim > 0.0) | (haz > 0.0))
    rows = np.broadcast_to(q[:, None], ok.shape)[ok]
    return rows, (ii * g.nx + jj)[ok], core[ok], rim[ok], haz[ok]


def _shares(r: Any, b: dict[str, np.ndarray], q: np.ndarray, jj: np.ndarray, ii: np.ndarray,
            sub: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """The core's, rim's and heat-affected zone's shares of pixels (jj, ii) (n, k) of burns
    ``q``, by the signed distance to the outline at ``sub`` x ``sub`` samples a pixel (a ramp
    a sample wide), averaged."""
    g, p = r.g, r.p
    o = (np.arange(sub) + 0.5) / sub
    oj, oi = np.tile(o, sub), np.repeat(o, sub)  # the samples' offsets in a pixel
    x, y = g.pixel_to_world(jj[:, :, None] + oj, ii[:, :, None] + oi)
    dx, dy = x - b["x"][q][:, None, None], y - b["y"][q][:, None, None]
    ca, sa = np.cos(b["angle"][q])[:, None, None], np.sin(b["angle"][q])[:, None, None]
    st = np.sqrt(b["aspect"][q])[:, None, None]
    a = (ca * dx + sa * dy) / st  # the burn's frame, its stretch undone
    c = (-sa * dx + ca * dy) * st
    rad = np.hypot(a, c)
    phi = np.arctan2(c, a)
    big_r = b["r"][q][:, None, None] * (1.0 + b["lobe"][q][:, None, None] * np.cos(
        b["lobes"][q][:, None, None] * (phi - b["lobe_phase"][q][:, None, None])))  # fmt: skip
    d = (rad - big_r) * (sub / p)  # signed distance to the outline, in samples (+ outside)
    rim_s = b["rim_w"][q][:, None, None] * big_r * (sub / p)
    haz_s = (np.maximum(b["haz"][q], 1.0 + b["rim_w"][q])[:, None, None] - 1.0) * big_r * (
        sub / p)  # fmt: skip
    core = np.clip(0.5 - d, 0.0, 1.0).mean(axis=2)
    rim = (np.clip(0.5 + d, 0.0, 1.0) - np.clip(0.5 + d - rim_s, 0.0, 1.0)).mean(axis=2)
    haz = (np.clip(0.5 + d - rim_s, 0.0, 1.0) - np.clip(0.5 + d - haz_s, 0.0, 1.0)).mean(axis=2)
    return core, rim, haz


#: Classes whose weights a burn's covered-share factor scales: what lies on the deposit and
#: is labelled from its own stamp (aggregates, agglomerates, islands and the crowd take
#: their weights from the view's covered share, which the burns already scaled).
DEPOSIT_CLASSES = frozenset({"particle", "residue", "salt_crystal", "dust"})


def apply_to_instances(instances: list[Instance], burns: Burns) -> None:
    """Scale the deposit's instances by the share of them the burns leave (in place, before
    the world's crowd instance is made): their weights by the covered-share factor, a
    residue's own material by the amount factor."""
    for inst in instances:
        if (inst.cls not in DEPOSIT_CLASSES or inst.pixels.size == 0
                or inst.attrs.get("crowd")):  # fmt: skip
            continue
        f = np.minimum(burns.f_cov[inst.pixels], 1.0)
        if np.all(f >= 1.0):
            continue
        wt = inst.weights * f.astype(np.float32)
        keep = np.abs(wt) >= _MIN_WEIGHT
        if inst.own is not None:
            fd = burns.f_dep[inst.pixels]
            inst.own = {k: (v * fd)[keep].astype(v.dtype) for k, v in inst.own.items()}
        inst.pixels, inst.weights = inst.pixels[keep], wt[keep]


def apply_to_films(instances: list[Instance], burns: Burns) -> None:
    """Scale a film's instances on the deposit (the nanosheets': sheets, clusters, their
    features, layer-class children and crowds; the deposit's own classes are
    ``apply_to_instances``') by what the burns leave of it (in place): their own material by
    the amount factor, as the map's layers, and their weights by it up to 1 -- a film of set
    thickness covers as much less as it holds; a raised rim piles it thicker over what it
    covered; the heat-affected zone leaves it whole (otherwise the
    layers went, the labels stayed). Pixels the burns leave under ``_MIN_WEIGHT`` go."""
    for inst in instances:
        if inst.cls in DEPOSIT_CLASSES or inst.pixels.size == 0:
            continue
        fd = burns.f_dep[inst.pixels]
        if np.all(fd == 1.0):
            continue
        f = np.minimum(fd, 1.0)
        wt = inst.weights * f.astype(np.float32)
        keep = (f >= 1.0) | (np.abs(wt) >= _MIN_WEIGHT)
        if inst.own is not None:
            inst.own = {k: (v * fd)[keep].astype(v.dtype) for k, v in inst.own.items()}
        inst.pixels, inst.weights = inst.pixels[keep], wt[keep]


__all__ = ["DEPOSIT_CLASSES", "Burns", "apply_to_films", "apply_to_instances", "draw", "render"]
