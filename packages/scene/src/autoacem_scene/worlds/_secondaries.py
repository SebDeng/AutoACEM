"""Dense spherical agglomerates for the particles-on-film world (2026-10-15).

A battery cathode's secondary particle (NMC: spheres of 5-15 um packed with 0.2-1 um
primaries; spray-dried LFP) is not a fractal cluster with a soft halo of members but a
ball with a crisp outline whose core stops the beam. ``agglomerate_sphere_fraction`` of
the agglomerates are such balls: the same members (aggregates of the agglomerate's count
and the aggregates' mass distribution), packed at ``agglomerate_packing``, so the ball's
radius is R = (3 V / (4 pi phi))^(1/3) for their total volume V.

A view draws a ball by its size at the pixel, and every way holds its exact volume:

- under a pixel in radius: a box of its projected area (as the fractal trees' smallest
  nodes);
- larger, with members under ``_MEMBER_PX`` pixels in radius (or more members in its
  outline band than ``_BALL_BAND_CAP``): one round stamp of a sphere's chord profile (the
  projection of a uniformly filled ball; its radius sqrt((R - a)^2 + a^2) gives the
  members' spread, centres within R - a and each a member radius a round its centre, the
  same second moment, so the stamp and the members hold the same mass inside and outside
  0.8 R to a few per cent), covered 1 - exp(-particle area / its disc) (opaque inside, a
  rim where one layer remains), with its members' expected residue halos;
- otherwise its outline band's members are drawn one by one (the members whose projected
  centre lies within ``_BAND_MEMBERS`` member radii of the outline: their number is the
  ball's count times the band's share of a uniform ball's projection, rounded by a hash of
  the ball, and their positions follow that projection beyond the core), handed to the
  world's aggregates as the members of a fractal agglomerate are, so the outline shows its
  primaries, their shapes, halos and labels; the rest, over a core that stops the beam,
  are one deposit of their volume with the projection they have, the chord of the members'
  ball (radius R - a) cut at the core's radius (a 10 um secondary of 0.5 um primaries
  holds ~5,000 of them; ~10-15 % lie in the band).

Which way a ball is drawn depends on the pixel size and on the ball alone (never on the
view's extent or the other balls in it), so overlapping views on one pixel lattice draw it
alike. The band's members are hashed per ball and slot (the same members in every view
that draws them).

Labels: each ball is an ``agglomerate`` with ``habit`` "sphere", its ``packing`` and
``diameter_nm`` the ball's (not the sphere of a radius of gyration). Functions take the
world's ``_Render``; nothing here holds state.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import _particles as P
from ._common import _NM, _child_hash
from .base import instance_ids, uniform_cols

#: Members are drawn one by one from this radius (px) on: those of the outline band (the
#: members whose projected centre lies within this many member radii of the outline), for
#: a ball whose band holds at most _BALL_BAND_CAP of them; otherwise a ball is one stamp.
_MEMBER_PX = 1.5
_BAND_MEMBERS = 3.0
_BALL_BAND_CAP = 20000
#: A ball deposited whole is a round stamp up to this radius (px), beyond it its window is
#: cut to the view.
_CLIP_PX = 24.0
#: Salt of the hash stream deciding which agglomerates are balls (their own stream: the
#: fractal ones keep every draw they had), and of a ball's band count's rounding.
_SALT = 0x5FE2E
_SALT_BAND = 0xBA2D
#: Labelled balls a view holds at most (the largest first).
_MAX_LABELS = 200


def radius(world: Any, n: np.ndarray) -> np.ndarray:
    """The radius of a ball of n member aggregates at the spec's packing."""
    vol = np.asarray(n, dtype=np.float64) * world.mean_agg_mass
    return np.cbrt(3.0 * vol / (4.0 * math.pi * world.spec.agglomerate_packing))


def is_ball(h: np.ndarray, fraction: float) -> np.ndarray:
    """Which agglomerates (hashes ``h``) are balls."""
    if fraction <= 0.0:
        return np.zeros(np.shape(h), dtype=bool)
    return uniform_cols(np.asarray(h, dtype=np.uint64) ^ np.uint64(_SALT), 1)[:, 0] < fraction


def split_off(r: Any, roots: Any) -> Any:
    """Render the balls among a view's agglomerate ``roots`` and return the rest (fractal
    agglomerates, drawn by the world as before)."""
    ball = is_ball(roots.h, r.s.agglomerate_sphere_fraction)
    if not np.any(ball):
        return roots
    _render(r, roots.x[ball], roots.y[ball], roots.h[ball], roots.k[ball], roots.u[ball])
    keep = ~ball
    return type(roots)(roots.x[keep], roots.y[keep], roots.h[keep], roots.k[keep],
                       roots.u[keep])  # fmt: skip


def merge(members: dict[str, Any] | None, extra: dict[str, Any] | None) -> dict[str, Any] | None:
    """The fractal agglomerates' members and the balls' members, one table."""
    if extra is None:
        return members
    if members is None:
        return extra
    return {k: np.concatenate([members[k], extra[k]]) for k in members}


def _render(r: Any, x: np.ndarray, y: np.ndarray, h: np.ndarray, k: np.ndarray,
            u: np.ndarray) -> None:  # fmt: skip
    from .particles_on_film import _truncated_by_class

    w, s = r.w, r.s
    z = _truncated_by_class(u[:, 0], k, w.agl)
    n = np.maximum(1.0, np.round(np.exp(w.mu_agl + w.sig_agl * z)))
    mass = n * w.mean_agg_mass
    big_r = radius(w, n)
    ok, x, y, over = r._settle(x, y, big_r, h)
    x, y, n, mass, big_r, h, over = (a[ok] for a in (x, y, n, mass, big_r, h, over))
    reach = big_r + w.r_mem_hi
    hm = r.halo_margin
    vis = r._cull(x, y, reach + hm)
    x, y, n, mass, big_r, h, over, reach = (a[vis] for a in (x, y, n, mass, big_r, h, over,
                                                              reach))  # fmt: skip
    if x.size == 0:
        return
    ids = instance_ids(h)
    sup = r._support_ids(x, y)
    lab = np.full(x.size, -1, dtype=np.int64)
    big = np.flatnonzero(2.0 * reach >= r.p)
    big = big[np.argsort(-reach[big], kind="stable")][:_MAX_LABELS]
    for q in big:
        lab[q] = len(r.lab_agl)
        r.lab_agl.append({
            "id": int(ids[q]), "parent": int(sup[q]),
            "attrs": {"n_aggregates": int(n[q]), "diameter_nm": float(2.0 * big_r[q] / _NM),
                      "reach_nm": float(reach[q] / _NM),
                      "rg_nm": float(math.sqrt(0.6) * big_r[q] / _NM),
                      "fractal_dimension": 3.0, "habit": "sphere",
                      "packing": s.agglomerate_packing, "material": s.material,
                      "over_hole": int(over[q])},
        })  # fmt: skip
    r.parent_of.update(zip(ids.tolist(), sup.tolist(), strict=True))
    area = mass * (w.mean_agg_area / max(w.mean_agg_mass, 1e-60))  # the members' projected area
    # members drawn one by one where they span _MEMBER_PX px and the ball's band is within
    # its cap (a decision of the pixel size and the ball alone); the rest deposited whole
    enum = np.zeros(x.size, dtype=bool)
    if w.a_mem >= _MEMBER_PX * r.p:
        rp, rc = _radii(big_r, w.a_mem)
        enum = n * _band_share(rc, rp) <= _BALL_BAND_CAP
    whole = np.flatnonzero(~enum)
    if whole.size:
        # one stamp of the members' spread: centres uniform within R - a, each a around its
        # centre, the sphere of the same second moment, radius sqrt((R - a)^2 + a^2)
        rs = np.hypot(np.maximum(big_r[whole] - w.a_mem, 0.0), w.a_mem)
        _deposit_whole(r, x[whole], y[whole], mass[whole], rs, area[whole], lab[whole])
        _halos(r, x[whole], y[whole], n[whole], big_r[whole])
    q = np.flatnonzero(enum)
    if q.size:
        _members(r, x[q], y[q], n[q], mass[q], big_r[q], h[q], ids[q], lab[q], over[q])


def _radii(big_r: np.ndarray, a: float) -> tuple[np.ndarray, np.ndarray]:
    """The radius the members' centres fill (R - a) and the core's projected radius (the
    band's inner edge, R - _BAND_MEMBERS a, at most the first)."""
    rp = np.maximum(big_r - a, 0.0)
    return rp, np.clip(big_r - _BAND_MEMBERS * a, 0.0, rp)


def _band_share(rc: np.ndarray, rp: np.ndarray) -> np.ndarray:
    """The share of a uniform ball's (radius ``rp``) members whose projected centre lies
    beyond ``rc``: (1 - (rc / rp)^2)^(3/2) (1 where the ball has no room)."""
    q = np.where(rp > 0.0, rc / np.maximum(rp, 1e-300), 0.0)
    return (1.0 - np.minimum(q, 1.0) ** 2) ** 1.5


def _deposit_whole(r: Any, x: np.ndarray, y: np.ndarray, mass: np.ndarray, big_r: np.ndarray,
                   area: np.ndarray, lab: np.ndarray) -> None:  # fmt: skip
    """Balls (or a ball's inner members) deposited whole: a box under a pixel of radius,
    else a sphere's chord profile, normalised to the volume: a round stamp up to
    ``_CLIP_PX`` px of radius, beyond that on its window cut to the view (normalised by the
    sphere's exact volume, so the view holds its share)."""
    none = np.full(x.size, -1, dtype=np.int64)
    small = np.flatnonzero(big_r < r.p)
    if small.size:
        # a box of the ball's projected area (at most a pixel), covered by its particles
        side = math.sqrt(math.pi) * big_r[small]
        st = P.box_stamp(r.g, x[small], y[small], side * side)
        r._mix(st, mass[small], "sub", none[small], lab[small],
               cover_scale=area[small] / (side * side))  # fmt: skip
    mid = np.flatnonzero((big_r >= r.p) & (big_r < _CLIP_PX * r.p))
    if mid.size:
        key = np.ceil(2.0 * big_r[mid] / r.p).astype(np.int64)
        for kk in np.unique(key):
            grp = mid[key == kk]
            st, hit = P.round_stamp(r.g, x[grp], y[grp], big_r[grp])
            if not hit.all():  # cannot happen at a pixel of radius; kept for safety
                st = P.stamp_rows(st, hit)
                grp = grp[hit]
            if grp.size:
                r._mix(st, mass[grp], "sub", none[grp], lab[grp],
                       cover_scale=area[grp] / (math.pi * big_r[grp] ** 2))  # fmt: skip
    huge = np.flatnonzero(big_r >= _CLIP_PX * r.p)
    if huge.size:
        sph = P.shapes_from_volume(np.zeros(huge.size, dtype=np.int64),
                                   4.0 / 3.0 * math.pi * big_r[huge] ** 3, np.ones(huge.size),
                                   np.zeros((huge.size, 2 + P.FRAGMENT_VERTICES)))  # fmt: skip
        e = P.shape_entries_clipped(r.g, x[huge], y[huge], np.zeros(huge.size), sph,
                                    np.arange(huge.size), sph_volume(big_r[huge]))  # fmt: skip
        if e.row.size:
            cover = area[huge] / (math.pi * big_r[huge] ** 2)
            r._mix(e, mass[huge], "sub", none[huge], lab[huge], cover_scale=cover)


def sph_volume(radius_m: np.ndarray) -> np.ndarray:
    """A sphere's volume."""
    return 4.0 / 3.0 * math.pi * np.asarray(radius_m, dtype=np.float64) ** 3


def _halos(r: Any, x: np.ndarray, y: np.ndarray, n: np.ndarray, big_r: np.ndarray) -> None:
    """The residue halos of balls deposited whole: their members' expected halos, over the
    ball and a halo's reach."""
    w = r.w
    if w.halo_member <= 0.0 or x.size == 0:
        return
    vol_h = n * w.halo_member * w.halo_keep(w.halo_overlap_agl(n))
    vol_h = vol_h * w.halo_keep(w.halo_overlap_free(w._factor(x, y)))
    r_px = (big_r + w.halo_reach) / r.p
    one = r_px < 1.0
    if np.any(one):
        r._point_hydro(x[one], y[one], vol_h[one])
    if not np.all(one):
        r._halo_field(x[~one], y[~one], vol_h[~one], r_px[~one])


def _members(r: Any, x: np.ndarray, y: np.ndarray, n: np.ndarray, mass: np.ndarray,
             big_r: np.ndarray, h: np.ndarray, ids: np.ndarray, lab: np.ndarray,
             over: np.ndarray) -> None:  # fmt: skip
    """Balls' outline bands drawn member by member, their cores whole.

    Members are uniform in a ball of radius R' = R - a, so their projected centres have the
    density 2 sqrt(R'^2 - rho^2) and the share beyond the core's radius rc is
    (1 - rc^2 / R'^2)^(3/2). The band holds n times that share (rounded by a hash of the
    ball), each member at a radius drawn from that density beyond rc and a uniform azimuth,
    volumes log-normal with the aggregates' mass spread, the band's total the ball's volume
    times its count's share; they become members for ``_Render._aggregates``. The core holds
    the rest of the volume with its own projection: the chord 2 sqrt(R'^2 - rho^2) cut at rc
    (``_core``). Members' halos are the aggregates'; the core's, its members'."""
    w = r.w
    rp, rc = _radii(big_r, w.a_mem)
    share = _band_share(rc, rp)
    ub = uniform_cols(np.asarray(h, dtype=np.uint64) ^ np.uint64(_SALT_BAND), 1)[:, 0]
    nb = np.minimum(np.floor(n * share + ub), n).astype(np.int64)
    v_band = mass * nb / np.maximum(n, 1.0)
    v_core = mass - v_band
    core = np.flatnonzero((v_core > 0.0) & (rc > 0.0))
    if core.size:
        _core(r, x[core], y[core], v_core[core], rp[core], rc[core], lab[core])
        _halos(r, x[core], y[core], (n - nb)[core].astype(np.float64), rc[core])
    if int(nb.sum()) == 0:
        return
    ball = np.repeat(np.arange(x.size), nb)
    slot = np.arange(ball.size) - np.repeat(np.cumsum(nb) - nb, nb)
    hc = _child_hash(h[ball], slot)
    u = uniform_cols(hc ^ np.uint64(0xBA11), 3)
    wts = np.exp(w.sig_m * P.norm_ppf(u[:, 2]))
    vol = v_band[ball] * wts / np.bincount(ball, wts, minlength=x.size)[ball]
    rho = rp[ball] * np.sqrt(np.maximum(1.0 - (share[ball] * (1.0 - u[:, 0])) ** (2.0 / 3.0),
                                        0.0))  # fmt: skip
    phi = 2.0 * math.pi * u[:, 1]
    mx = x[ball] + rho * np.cos(phi)
    my = y[ball] + rho * np.sin(phi)
    vis = r._cull(mx, my, w.member_reach(vol) + r.halo_margin)
    if not np.any(vis):
        return
    b = ball[vis]
    extra = {
        "x": mx[vis], "y": my[vis], "mass": vol[vis], "h": hc[vis], "parent": ids[b],
        "agl": lab[b], "agl_id": ids[b], "over": over[b], "agl_n": n[b],
    }  # fmt: skip
    r.sphere_members = merge(getattr(r, "sphere_members", None), extra)


def _core(r: Any, x: np.ndarray, y: np.ndarray, vol: np.ndarray, rp: np.ndarray,
          rc: np.ndarray, lab: np.ndarray) -> None:  # fmt: skip
    """Balls' cores: volume ``vol`` with the projection of members uniform in a ball of
    radius ``rp`` whose projected centres lie within ``rc``, the chord 2 sqrt(rp^2 - rho^2)
    cut at rc, normalised by its exact integral (4 pi / 3) (rp^3 - (rp^2 - rc^2)^(3/2)), so a
    view holds its share; on each core's window cut to the view, at pixel centres, the
    pixels its edge crosses at 4 x 4 samples. A core under a pixel is a box of its area.
    Covered 1 - exp(-its members' projected area over its disc)."""
    w, g, p = r.w, r.g, r.p
    area = vol * (w.mean_agg_area / max(w.mean_agg_mass, 1e-60))
    none = np.full(x.size, -1, dtype=np.int64)
    small = np.flatnonzero(rc < p)
    if small.size:
        side = math.sqrt(math.pi) * rc[small]
        st = P.box_stamp(g, x[small], y[small], side * side)
        r._mix(st, vol[small], "sub", none[small], lab[small],
               cover_scale=area[small] / (side * side))  # fmt: skip
    big = np.flatnonzero(rc >= p)
    if big.size == 0:
        return
    col, row = g.world_to_pixel(x[big], y[big])
    o = (np.arange(4) + 0.5) / 4.0 - 0.5
    ox, oy = np.tile(o, 4)[None, :], np.repeat(o, 4)[None, :]
    rows, flats, wts, covs = [], [], [], []
    for k, q in enumerate(big):
        c0, r0, a, b = float(col[k]), float(row[k]), float(rc[q]) / p, float(rp[q]) / p
        ja, jb = max(math.floor(c0 - a) - 1, 0), min(math.ceil(c0 + a) + 2, g.nx)
        ia, ib = max(math.floor(r0 - a) - 1, 0), min(math.ceil(r0 + a) + 2, g.ny)
        if ja >= jb or ia >= ib:
            continue
        # the inside mask a pixel beyond the window (the view's cut edges included)
        dj = np.arange(ja - 1, jb + 1) + 0.5 - c0
        di = np.arange(ia - 1, ib + 1) + 0.5 - r0
        d2 = di[:, None] ** 2 + dj[None, :] ** 2
        pad = d2 < a * a
        inside = pad[1:-1, 1:-1]
        edge = ((inside != pad[:-2, 1:-1]) | (inside != pad[2:, 1:-1])
                | (inside != pad[1:-1, :-2]) | (inside != pad[1:-1, 2:]))  # fmt: skip
        dd = d2[1:-1, 1:-1]
        t = np.where(inside, 2.0 * np.sqrt(np.maximum(b * b - dd, 0.0)), 0.0).ravel()
        cov = inside.astype(np.float64).ravel()
        e = np.flatnonzero(edge.ravel())
        if e.size:
            ei, ej = np.divmod(e, jb - ja)
            sj = dj[1:-1][ej][:, None] + ox
            si = di[1:-1][ei][:, None] + oy
            s2 = si * si + sj * sj
            ins = s2 < a * a
            t[e] = np.where(ins, 2.0 * np.sqrt(np.maximum(b * b - s2, 0.0)), 0.0).mean(axis=1)
            cov[e] = ins.mean(axis=1)
        hit = np.flatnonzero(cov > 0.0)
        if hit.size == 0:
            continue
        v_prof = 4.0 * math.pi / 3.0 * (b**3 - max(b * b - a * a, 0.0) ** 1.5)  # in px^3
        flat = (np.arange(ia, ib)[:, None] * g.nx + np.arange(ja, jb)[None, :]).ravel()
        rows.append(np.full(hit.size, k, dtype=np.int64))
        flats.append(flat[hit])
        wts.append(t[hit] / max(v_prof, 1e-300))
        covs.append(cov[hit])
    if not rows:
        return
    e = P.Entries(np.concatenate(rows), np.concatenate(flats), np.concatenate(wts),
                  np.concatenate(covs))  # fmt: skip
    r._mix(e, vol[big], "sub", none[big], lab[big],
           cover_scale=area[big] / (math.pi * rc[big] ** 2))  # fmt: skip


__all__ = ["is_ball", "merge", "radius", "split_off"]
