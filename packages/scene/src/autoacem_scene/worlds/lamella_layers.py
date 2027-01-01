"""Rendering a layered lamella's stack into a view (feature "layered lamellae").

The half grid draws a lamella's regions (frame, windows, their walls, the cap) and each
region's thickness t per pixel, area-averaged (``fib_half_grid``); a layered lamella
(``layer_stacks``) holds, in its frame, windows and walls, its stack instead of one phase.
This module turns the stack into amounts, footprints and labels, per pixel:

- **Bands.** The share of the pixel's part of the region each band holds: the pixel's
  projection on the slab's depth axis (a trapezoid, the pixel's box filter) against the
  band's two interfaces, each displaced by its waviness at the pixel (its harmonics damped
  by the pixel's own box transfer along s, as the curtains are) and blurred by the part
  of the waviness the pixel averages out (its variance added to the trapezoid's): exact
  for flat interfaces, mass-conserving across pixel sizes for wavy ones. The shares are
  normalised over the bands, so a pixel cut by the cap holds the stack's top in the part
  of it that is the region.
- **Lines.** Cut across, the share of the pixel inside the lines of a periodic array is
  the closed form E[bar(s + X)] of the box filter against the bars' second antiderivative
  (one floor and a few products per pixel, exact at any pitch and pixel, rotated pixels
  included); cut along, the column holds metal over G(y + t/2) - G(y - t/2) of the local
  thickness t (G the bars' antiderivative across the beam), so a stripe's metal follows
  the window's wedge, terraces and curtains, quantised to 0 or the line width when t is
  under the pitch.
- **Objects.** Rectangles as products of the trapezoid filters along s and depth, clipped
  to the slab (exact for unrotated pixels, as the lamella's own regions); turned strips
  (cracks' segments) as products along their own axes; ellipses by their signed distance
  through the trapezoid along their normal, ones thinner than a pixel as a strip of their
  mean thickness over the pixel (the ellipse's area function: mass-conserving), and ones
  under half a pixel as a square of their area (exact coverage). An object's coverage is
  of the stack regions' part of the pixel (what lies past the lamella's end or in the cap
  is not the object's), spread over the pixel's regions. Each holds its fill over its
  chord's overlap with the slab and its host's composition (the band's matrix and lines,
  or its parent object's) in the rest of the column; one whose chord misses the slab is
  not there. It takes its area from its host; where a host's objects want more than it
  has (columns that overlap in projection), their areas shrink and their fill's share of
  the column grows, so the fill's volume is kept (they stack along the beam).
- **Amounts and footprints.** Each piece (a band's matrix or the space between its lines,
  the lines, an object) is a region of the pixel with its own composition (up to three
  parts: an object's fill and its host's matrix and lines) at the region's thickness, the
  damage layers as the homogeneous lamella's (amorphous with implanted Ga on both faces, Ga
  by each phase's atom density); pieces become ``Footprint`` s (packed one per pixel per
  footprint, so their count is the most pieces a pixel holds, not the number of bands), so
  imaging takes a pixel's line and dielectric at their own thicknesses (an area average of
  Cu and SiCOH at 100 nm was 2.4x too dark in TEM). The band matrix of a crystalline band,
  where the half grid computes contours (windows and walls by default), is a footprint of
  its own with a ``contours.CrystalPatch`` of its crystal, oriented by the stack's epitaxy
  and tilted by the lamella's solved bending (``lamella_bending``: the substrate's plate),
  so substrate and epitaxial films show contours and amorphous bands none. A polycrystal
  (``layer_stacks.Grains``: cathode particles' primary grains, foils, electrodes, the TCO
  and the absorber) is a footprint with a ``bragg`` share per pixel: its grain's (the
  nearest seed of a jittered lattice; grains finer than 2 pixels take the mean), its
  TEM grain contrast. Over the post's metal (the weld overlap) the amounts are
  area-averaged, as the homogeneous lamella's. A lamella off the focal plane registers
  every amount that is not in a footprint with its out-of-focus layer, so STEM blurs it
  all.
- **Labels** (lamella > window > layer > feature): a ``layer`` per band per region group
  (each window, and the rest of the lamella) where the band is at least a pixel thick
  (its amount stays when thinner); an ``interface`` (a line: +1 on the pixel-wide strip
  above it, -1 below, so its contrast is the step across it and needs no ring) where both
  bands it divides are at least ``interface_min_px`` pixels thick (``roi`` 1 on a 2DEG, a
  film-substrate, a buried or a device interface); a ``metal_line`` or ``gate`` per line
  cut across that is a pixel wide, one stripe per band and window of lines cut along
  (where the column holds their metal), a ``via`` or ``contact`` per post, a ``particle``
  per cathode particle and a ``pore`` per void, inner pore or crack that is a pixel
  across, each only where the slab holds it. Visibility is the labels' own (against their
  parent's ring; interfaces by their step).

API: ``STACK_KINDS``, :func:`attach` (draws a lamella's stack at world construction),
:func:`lamella_attrs`, :func:`deposit` and :func:`instances` (one view).
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from ..contours import CrystalPatch
from ..diffraction import orientation_in_view
from ..materials import atoms_per_nm
from ._common import (
    _INSTANCE_PX,
    _MAX_BOXED_INSTANCES,
    _NM,
    _SUPERSAMPLE_PX,
    _box_windows,
    _trap_cdf,
    _trap_cdf_arr,
)
from .base import Footprint, hash_ints, uniform_cols
from .layer_stacks import (
    Band,
    Geometry,
    Grains,
    Objects,
    crystal_axes,
    displacement,
    draw_stack,
    epitaxial_orientation,
    grain_seeds,
    plate_crystal,
)

#: The lamella regions that hold the stack (the cap's regions hold the cap).
STACK_KINDS = ("frame", "window", "ramp")
#: A piece covering less of its pixel than this is left out of the footprints (its amount
#: stays in the area average).
_MIN_PIECE = 1e-7
#: Objects whose window spans at most this many pixels a side are covered in one pass.
_VEC_SIDE = 24
#: Footprints a pixel's pieces take at most: beyond, its smallest pieces are one together.
_MAX_SLOTS = 6
#: Slices across a rotated pixel (Gauss-Legendre) where a band's lines or a rectangle cover
#: part of it: exact along each slice, so the box filter holds for any rotation (a product
#: of the two axes' filters, exact only for unrotated pixels, put 15% per-pixel errors into
#: line arrays near the pixel's pitch, 2026-10-15).
_SLICES = 4
_GX, _GW = np.polynomial.legendre.leggauss(_SLICES)
#: Harmonics of an interface's waviness whose amplitude, damped by the pixel, is under this
#: share of a pixel are left out of its displacement (their variance stays).
_DISP_TOL_PX = 1e-3
#: Grains of a polycrystal finer than this many pixels take their mean contrast.
_GRAIN_MIN_PX = 2.0
#: An interface's tabulated displacement takes at most this many nodes along s, and is
#: interpolated to within this share of a pixel.
_DISP_TABLE_MAX = 200_000
_DISP_TABLE_TOL_PX = 0.01


# ---------------------------------------------------------------------------------------------
# world construction
# ---------------------------------------------------------------------------------------------


def attach(world: Any, lam: Any, i: int) -> None:
    """Draw lamella ``i``'s stack (``layer_stacks.draw_stack``) and orient its crystals.

    Sets ``lam.stack`` (None: not layered), and for a layered lamella its ``crystal`` (the
    substrate's, when the plate can be solved: ``layer_stacks.plate_crystal``; else None,
    no contours), ``plate_phase`` and no painted contours. The misorientation is the
    spec's ``crystal_misorientation_deg``, drawn from a stream of its own."""
    s = world.spec
    ls = s.layered
    if ls.fraction <= 0.0:
        return
    _, qv, s0, s1, depth = lam.slab()
    geo = Geometry(s0, s1, depth - lam.cap_band, lam.frame_nm,
                   [(w["s0"], w["s1"], w["length"]) for w in lam.windows])  # fmt: skip
    st = draw_stack(world.key("layered"), i, ls, geo)
    if st is None:
        return
    lam.stack = st
    u = uniform_cols(hash_ints(world.key("layered_crystal"), i), 2)[0]
    lo, hi = s.crystal_misorientation_deg
    mis = math.radians(lo + float(u[0]) * (hi - lo))
    azimuth = 2.0 * math.pi * float(u[1])
    for b in st.bands:
        if b.crystal is not None and b.crystal not in st.crystals:
            zone, growth = crystal_axes(ls, b.crystal, st.archetype)
            st.crystals[b.crystal] = epitaxial_orientation(
                b.crystal, zone, growth, qv, mis, azimuth
            )
    lam.bend = None
    lam.crystal = None
    lam.plate_phase = None
    sub = st.bands[-1].crystal
    if sub is not None and plate_crystal(st.substrate) == sub:
        zone, _ = crystal_axes(ls, sub, st.archetype)
        lam.plate_phase = st.substrate
        lam.crystal = {
            "name": sub, "U": st.crystals[sub], "zone": "".join(str(int(c)) for c in zone),
            "misorientation_rad": mis, "inplane_rad": 0.0,
        }  # fmt: skip


def lamella_attrs(lam: Any) -> dict[str, Any]:
    """A layered lamella's label attributes beyond the homogeneous one's."""
    st = lam.stack
    out = {"phase": st.substrate, "layered": 1, "layers": len(st.bands)}
    out.update({k: v for k, v in st.attrs.items() if isinstance(v, (int, float, str))})
    return out


# ---------------------------------------------------------------------------------------------
# closed forms
# ---------------------------------------------------------------------------------------------


def _g(x: np.ndarray, pitch: float, width: float) -> np.ndarray:
    """The bars' antiderivative: metal in [0, x) of bars [k pitch, k pitch + width)."""
    n = np.floor(x / pitch)
    r = x - n * pitch
    return n * width + np.minimum(r, width)


def _h(x: np.ndarray, pitch: float, width: float) -> np.ndarray:
    """The bars' second antiderivative, H' = G, H(0) = 0 (a polynomial identity in the
    period index, valid for negative x as well)."""
    n = np.floor(x / pitch)
    r = x - n * pitch
    inner = np.where(r <= width, 0.5 * r * r, 0.5 * width * width + width * (r - width))
    return width * pitch * n * (n - 1.0) / 2.0 + n * (width * pitch - 0.5 * width * width) + (
        n * width * r + inner
    )


def periodic_cover(
    s: np.ndarray, pitch: float, width: float, offset: float, a: float, b: float
) -> np.ndarray:
    """The share of pixels centred at ``s`` (their projection on s: the sum of boxes a >= b)
    inside bars of ``width`` centred at ``offset`` + k ``pitch``: exact at any pitch."""
    u = np.mod(s - offset + 0.5 * width, pitch)  # the pixel's centre from a bar's start
    if width >= pitch:
        return np.ones_like(u)
    if b <= 1e-6 * a:
        return np.clip((_g(u + 0.5 * a, pitch, width) - _g(u - 0.5 * a, pitch, width)) / a, 0, 1)
    h1, h2 = 0.5 * (a + b), 0.5 * (a - b)
    acc = (_h(u + h1, pitch, width) - _h(u + h2, pitch, width)
           - _h(u - h2, pitch, width) + _h(u - h1, pitch, width))  # fmt: skip
    return np.clip(acc / (a * b), 0.0, 1.0)


def along_share(t_m: np.ndarray, pitch: float, width: float, y_mid: float) -> np.ndarray:
    """The share of a column of thickness ``t_m`` (centred on the slab's mid-plane, at
    ``y_mid`` in the array's coordinate) inside lines that run in the slab's plane."""
    t = np.maximum(t_m, 1e-15)
    return np.clip((_g(y_mid + 0.5 * t, pitch, width) - _g(y_mid - 0.5 * t, pitch, width)) / t,
                   0.0, 1.0)  # fmt: skip


def ellipse_area_below(x: np.ndarray, major: np.ndarray, minor: np.ndarray) -> np.ndarray:
    """The area of an ellipse (semi-axes ``major`` along x, ``minor``) at abscissae < x."""
    xi = np.clip(x / major, -1.0, 1.0)
    return major * minor * (np.arcsin(xi) + xi * np.sqrt(1.0 - xi * xi) + 0.5 * math.pi)


# ---------------------------------------------------------------------------------------------
# one view
# ---------------------------------------------------------------------------------------------


class _Ctx:
    """One layered lamella in one view: the rows (a region's share of a pixel), their
    bands and pieces, and what the labels need (set by :func:`deposit`)."""

    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)


def _small_ints(keys: np.ndarray) -> np.ndarray:
    """``keys`` (>= 0) as the narrowest unsigned type: a stable sort of 16-bit keys is a
    radix sort (linear), of wider ones a merge sort."""
    top = int(keys.max(initial=0))
    if top < (1 << 16):
        return keys.astype(np.uint16)
    return keys.astype(np.uint32 if top < (1 << 32) else np.int64)


def _segments(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(order, unique keys, segment starts) of non-negative integer keys (stable)."""
    order = np.argsort(_small_ints(keys), kind="stable")
    k = keys[order]
    head = np.flatnonzero(np.r_[True, k[1:] != k[:-1]]) if k.size else np.zeros(0, np.int64)
    return order, k[head], np.r_[head, k.size]


def _rank(keys: np.ndarray, n_keys: int) -> np.ndarray:
    """Each element's rank among the earlier elements of its key (0 for the first): one
    pass per rank, over what is left (a pixel holds few pieces)."""
    rank = np.zeros(keys.size, dtype=np.int64)
    rem = np.arange(keys.size)
    owner = np.empty(n_keys, dtype=np.int64)
    k = 0
    while rem.size:
        kk = keys[rem]
        owner[kk[::-1]] = rem[::-1]  # the earliest element of each key wins
        first = owner[kk] == rem
        rank[rem[first]] = k
        rem = rem[~first]
        k += 1
    return rank


def deposit(
    R: Any,
    L: Any,
    sub: tuple[np.ndarray, ...],
    ps: tuple[float, float],
    pq: tuple[float, float],
    chunks: list[tuple[int, str, int, np.ndarray, np.ndarray, np.ndarray]],
    tilt_field: Any,
    shows: set[str],
) -> _Ctx:
    """Amounts and footprints of a layered lamella's stack regions (module docstring).

    ``sub`` is (flat, X, Y, sc, qc, stacked) of the lamella's sub-image (view flat indices,
    world and slab coordinates of its pixel centres, whether the post's metal lies under
    them); ``ps`` / ``pq`` a pixel's projection widths on the slab's s and depth axes;
    ``chunks`` the stack regions (region index, kind, window, positions in the sub-image,
    coverage, thickness nm), as ``fib_half_grid`` computes them. Returns the context
    :func:`instances` labels from."""
    flat, X, Y, sc, qc, stacked = sub
    st = L.stack
    bands: list[Band] = st.bands
    nb = len(bands)
    rows = np.concatenate([ch[3] for ch in chunks]).astype(np.int64)
    chunk = np.repeat(np.arange(len(chunks)), [ch[3].size for ch in chunks])
    ck = np.concatenate([ch[4] for ch in chunks]).astype(np.float64)
    t_nm = np.concatenate([ch[5] for ch in chunks]).astype(np.float64)
    n_rows, n_sub = rows.size, sc.size
    s = sc[rows]
    z = qc[rows] - L.cap_band
    kinds = [ch[1] for ch in chunks]
    group = np.array([ch[2] if ch[1] == "window" else -1 for ch in chunks], dtype=np.int64)
    a_q, b_q = pq
    tol = _DISP_TOL_PX * R.p
    tops = np.array([b.top for b in bands])
    s_range = (float(sc.min()), float(sc.max())) if sc.size else (0.0, 0.0)
    disp_at = _DispTables(bands, s_range, ps, tol, _DISP_TABLE_TOL_PX * R.p)

    # --- bands: the share of each row each band holds (only bands within reach) ---------
    half = 0.5 * (a_q + b_q)
    zi = tops[1:]
    blur, reach = _blurs(bands, zi, a_q, b_q, ps)
    reach = reach + R.p  # and a pixel more: an interface's label strips reach that far
    up_env = np.maximum.accumulate(zi + reach)
    lo_env = np.minimum.accumulate((zi - reach)[::-1])[::-1]
    lo = np.searchsorted(up_env, z, side="left")
    hi = np.searchsorted(lo_env, z, side="right")
    cnt = hi - lo + 1
    poff = np.cumsum(cnt) - cnt
    n_pairs = int(cnt.sum())
    if n_pairs == n_rows:  # one band per row (no interface within reach of any)
        prow = np.arange(n_rows)
        pband = lo.copy()
    else:
        prow = np.repeat(np.arange(n_rows), cnt)
        pband = lo[prow] + (np.arange(n_pairs) - poff[prow])
    # rows that see an interface or the top surface: their bands' shares; the rest hold one
    # band whole. off_top / off_bot: each pair's band's interfaces' depths less the row's
    # centre (-inf / inf: out of reach)
    edge = (lo == 0) & (z < half)  # the top surface (flat) crosses these pixels
    mr = np.flatnonzero((cnt > 1) | edge)
    pcov = np.ones(n_pairs)
    region_share = np.ones(n_rows)  # the share of each pixel below the top surface
    off_top = np.full(n_pairs, -np.inf)
    off_bot = np.full(n_pairs, np.inf)
    nr = j = x = fx = np.zeros(0, dtype=np.int64)
    if mr.size:
        cm, lm, zm = cnt[mr], lo[mr], z[mr]
        nF = cm + 1
        oF = np.cumsum(nF) - nF
        F = np.zeros(int(nF.sum()))
        em = np.flatnonzero(edge[mr])
        F[oF[em]] = _trap_cdf(0.0 - zm[em], a_q, b_q)
        F[oF + cm] = 1.0
        off = np.full(F.size, -np.inf)
        t0 = np.flatnonzero(lm == 0)
        off[oF[t0]] = -zm[t0]
        off[oF + cm] = np.inf
        near = cm - 1
        if int(near.sum()):
            nr_m = np.repeat(np.arange(mr.size), near)
            k = np.arange(nr_m.size) - np.repeat(np.cumsum(near) - near, near)
            j = lm[nr_m] + k + 1  # the band whose top this interface is
            fpos = oF[nr_m] + k + 1
            nr = mr[nr_m]
            x = np.empty(nr.size)
            order, keys, cuts = _segments(j)
            for jj, a_, b_ in zip(keys, cuts[:-1], cuts[1:], strict=True):
                sel = order[a_:b_]
                rr = nr[sel]
                x[sel] = tops[jj] + disp_at(int(jj), s[rr]) - z[rr]
            # each interface's blur is its cluster's widest (interfaces within reach of
            # each other: a row sees one cluster's), the same in every row: a column's
            # amounts stay exact (a symmetric blur fixed per interface conserves) and a
            # row's order is kept
            fx = _step(x, a_q, b_q, blur[j - 1]) if np.any(blur > 0.0) else _trap_cdf(x, a_q, b_q)
            F[fpos] = fx
            off[fpos] = x
        # the interfaces' order within a row (the flat top surface beside a blurred
        # interface may cross it): a running maximum, row by row, on the rows it cuts
        if em.size and np.any(blur > 0.0):
            is_e = np.zeros(mr.size, dtype=bool)
            is_e[em] = True
            idx_e = np.flatnonzero(np.repeat(is_e, nF))
            lift = 2.0 * np.repeat(np.arange(em.size), nF[em])
            F[idx_e] = np.maximum.accumulate(F[idx_e] + lift) - lift
        kk = np.arange(int(cm.sum())) - np.repeat(np.cumsum(cm) - cm, cm)
        prm = np.repeat(np.arange(mr.size), cm)
        base = oF[prm] + kk
        gpair = poff[mr][prm] + kk  # the pairs these are
        pc_m = np.clip(F[base + 1] - F[base], 0.0, None)
        tot = np.bincount(prm, pc_m, minlength=mr.size)
        region_share[mr] = tot
        empty = tot <= 1e-12
        if np.any(empty):  # a row wholly above the top surface: give it the top band
            first = np.cumsum(cm) - cm
            pc_m[first[empty]] = 1.0
            tot[empty] = 1.0
        pcov[gpair] = pc_m / tot[prm]
        off_top[gpair] = off[base]
        off_bot[gpair] = off[base + 1]
    # --- pieces: each pair's matrix (or the space between its lines), lines, objects -----
    comps: list[dict[str, float]] = [{}]
    comp_index: dict[tuple, int] = {(): 0}

    def comp_id(cmp: dict[str, float]) -> int:
        key = tuple(sorted((k_, float(v)) for k_, v in cmp.items() if v > 0.0))
        if key not in comp_index:
            comp_index[key] = len(comps)
            comps.append(dict(key))
        return comp_index[key]

    matrix_id = np.array([comp_id(b.matrix) for b in bands])
    fill_id = np.array([comp_id(b.lines.fill) if b.lines else 0 for b in bands])
    pidx = np.flatnonzero(pcov > 1e-12)
    host_of_pair = np.full(pcov.size, -1, dtype=np.int64)
    host_of_pair[pidx] = np.arange(pidx.size)
    pieces = _Pieces(pidx, pcov[pidx], matrix_id[pband[pidx]], 0, pband[pidx])
    pshare = np.zeros(pcov.size)  # the share of a column inside lines cut along, per pair
    has_lines = np.array([b.lines is not None for b in bands])
    axes = _pixel_axes(R, L)
    lined = pidx[has_lines[pband[pidx]]]
    if lined.size:
        order, keys, cuts = _segments(pband[lined])
        for b_i, a_, b_ in zip(keys, cuts[:-1], cuts[1:], strict=True):
            ln = bands[int(b_i)].lines
            assert ln is not None
            sel = lined[order[a_:b_]]
            m = host_of_pair[sel]
            if ln.along:  # one piece: the column holds metal over part of its thickness
                share = along_share(t_nm[prow[sel]] * _NM, ln.pitch, ln.width, ln.y_mid)
                pieces.b[0][m] = fill_id[b_i]
                pieces.w[0][m] = 1.0 - share
                pieces.wb[0][m] = share
                pshare[sel] = share
            else:  # two: the lines' share of the pixel, and the space between them
                whole = pieces.cov[0][m]
                line = whole * periodic_cover(s[prow[sel]], ln.pitch, ln.width, ln.offset, *ps)
                part = np.flatnonzero(whole < 1.0 - 1e-9)  # the band covers part: slices
                if part.size:
                    sp, rp = sel[part], prow[sel[part]]
                    raw = _lines_slices(s[rp] - ln.offset + 0.5 * ln.width, off_top[sp],
                                        off_bot[sp], ln.pitch, ln.width, axes, R.p)  # fmt: skip
                    line[part] = np.minimum(raw / np.maximum(region_share[rp], 1e-12), whole[part])
                pieces.cov[0][m] = whole - line
                pieces.add(sel, line, np.full(sel.size, fill_id[b_i]), 1,
                           src=np.full(sel.size, nb + int(b_i)))  # fmt: skip
    # objects, each batch hosted by its band's pieces or by its parent's
    rank_rows = _rank(rows, n_sub)
    first_row = np.full(n_sub, -1, dtype=np.int64)
    first_row[rows[rank_rows == 0]] = np.flatnonzero(rank_rows == 0)
    next_row = np.full(n_rows, -1, dtype=np.int64)
    cur = first_row.copy()
    for rk in range(1, int(rank_rows.max(initial=0)) + 1):
        later = np.flatnonzero(rank_rows == rk)
        next_row[cur[rows[later]]] = later
        cur[rows[later]] = later
    # the stack regions' share of each pixel: an object's coverage is of that part of it
    stack_share = np.bincount(rows, ck, minlength=n_sub)
    code = np.array([STACK_KINDS.index(k_) for k_ in kinds], dtype=np.int64)
    wk = np.array([ch[2] for ch in chunks], dtype=np.int64)
    _, _, s_lo, s_hi, depth = L.slab()
    slab = (s_lo, s_hi, L.cap_band, depth)
    sub_shape = _sub_shape(flat, R.g.nx)
    objects: list[tuple[int, int, np.ndarray, np.ndarray, bool]] = []
    batch_src: list[Objects] = []  # source code 2 nb + k: the batch k (its grains)
    parents: dict[tuple[int, int], tuple[Any, ...]] = {}
    for b_i, band in enumerate(bands):
        for o_i, obj in enumerate(band.objects):
            src_code = 2 * nb + len(batch_src)
            batch_src.append(obj)
            o, spos, cov, cross = _object_pixels(R, L, band.top, obj, sub_shape, sc, qc, ps, slab)
            if o.size == 0:
                continue
            # where it crosses the slab's edge, at most the stack regions' part of the pixel
            if np.any(cross):
                cov = np.where(cross[o], np.minimum(cov, stack_share[spos]), cov)
            r = first_row[spos]  # every row of those pixels (a pixel may hold two regions)
            o, cov, r = _keep(r >= 0, o, cov, r)
            nxt = next_row[r]
            if np.any(nxt >= 0):
                parts = [(o, cov, r)]
                while np.any(nxt >= 0):
                    more = nxt >= 0
                    parts.append((parts[-1][0][more], parts[-1][1][more], nxt[more]))
                    nxt = next_row[parts[-1][2]]
                o, cov, r = (np.concatenate([q[i] for q in parts]) for i in range(3))
            o, cov, r = _keep((b_i >= lo[r]) & (b_i <= hi[r]), o, cov, r)
            # the chord's overlap with the slab: the object's fill there, its host's beside;
            # one whose chord misses the slab is not in it
            finite = not bool(np.all(np.isinf(obj.chord)))
            if finite:
                t_m = t_nm[r] * _NM
                yc, ch = obj.y[o], obj.chord[o]
                ov = np.clip(np.minimum(yc + ch, 0.5 * t_m) - np.maximum(yc - ch, -0.5 * t_m),
                             0.0, None) / np.maximum(t_m, 1e-15)  # fmt: skip
                ov = np.minimum(np.where(np.isinf(ch), 1.0, ov), 1.0)
                o, cov, r, ov = _keep(ov > 1e-9, o, cov, r, ov)
            else:
                ov = np.ones(o.size)
            pair = poff[r] + b_i - lo[r]
            if obj.parent < 0:
                host = host_of_pair[pair]
            else:  # the parent object's piece in the same row (a pixel may hold two)
                host = np.full(o.size, -1, dtype=np.int64)
                pm = parents.get((b_i, obj.parent))
                if pm is not None and obj.parent_slot is not None:
                    d_idx, d_obj, keys_p, idx_p, n_par = pm
                    want_o = obj.parent_slot[o]
                    host = np.where(d_obj[r] == want_o, d_idx[r], -1)
                    miss = np.flatnonzero(host < 0)
                    if miss.size and keys_p.size:  # rows holding two parents
                        want = r[miss] * n_par + want_o[miss]
                        at = np.minimum(np.searchsorted(keys_p, want), keys_p.size - 1)
                        host[miss] = np.where(keys_p[at] == want, idx_p[at], -1)
            o, cov, r, pair, host, ov = _keep(host >= 0, o, cov, r, pair, host, ov)
            if o.size == 0:
                continue
            # coverage of the row's region: a rectangle's exactly (cut by the windows and
            # their walls), another's its share of the pixel's stack part, spread over it
            t_obj = None
            if obj.shape == "rect":  # (a pixel wholly in one region: its coverage already)
                split = np.flatnonzero(ck[r] < 1.0 - 1e-9)
                if split.size:
                    rs_ = r[split]
                    cov[split] = _rect_in_regions(
                        L, obj, o[split], band.top, slab, axes, R.p, sc[rows[rs_]],
                        qc[rows[rs_]], code[chunk[rs_]], wk[chunk[rs_]],
                    ) / np.maximum(ck[rs_], 1e-12)  # fmt: skip
                # in a window's wall (a ramp of thickness), its part's own thickness: the
                # wall's at that part's centroid (its host keeps the row's volume)
                walled = np.flatnonzero(code[chunk[r]] == 2)
                if walled.size:
                    t_obj = np.full(o.size, np.nan)
                    t_obj[walled] = _wall_nm(R, L, obj, o[walled], band.top, slab,
                                             sc[rows[r[walled]]], qc[rows[r[walled]]],
                                             wk[chunk[r[walled]]], ps)  # fmt: skip
                    if finite:
                        t_m = t_obj[walled] * _NM
                        yc, ch = obj.y[o[walled]], obj.chord[o[walled]]
                        ov[walled] = np.clip((np.minimum(yc + ch, 0.5 * t_m)
                                              - np.maximum(yc - ch, -0.5 * t_m))
                                             / np.maximum(t_m, 1e-15), 0.0, 1.0)  # fmt: skip
            else:
                cov = cov / np.maximum(stack_share[rows[r]], 1e-12)
            cov = np.minimum(cov, pieces.get("cov", host))
            fill_c = comp_id(obj.fill)
            # an object filling its host matrix piece whole, through the column, becomes it
            # (no second piece for the pixels inside a particle): pieces of block 0 only
            n0 = pieces.cov[0].size
            whole = (host < n0) & (ov >= 1.0)
            if np.any(whole):
                hw = host[whole]
                whole[whole] = ((pieces.kind[0][hw] == 0) & (pieces.w[0][hw] >= 1.0)
                                & (cov[whole] >= pieces.cov[0][hw] - 1e-12))  # fmt: skip
            idx = np.empty(o.size, dtype=np.int64)
            if np.any(whole):
                hw = host[whole]
                pieces.a[0][hw] = fill_c
                pieces.b[0][hw] = 0
                pieces.c[0][hw] = 0
                pieces.w[0][hw] = 1.0
                pieces.wb[0][hw] = 0.0
                pieces.kind[0][hw] = 2
                pieces.obj[0][hw] = o[whole]
                pieces.src[0][hw] = src_code
                idx[whole] = hw
            part = ~whole
            if np.any(part):
                hp = host[part]
                ovp = ov[part]
                idx[part] = pieces.add(
                    pair[part], cov[part], np.full(int(part.sum()), fill_c), 2,
                    b=pieces.get("a", hp), c=pieces.get("b", hp), w=ovp,
                    wb=(1.0 - ovp) * pieces.get("w", hp), obj=o[part], host=hp,
                    src=np.full(hp.size, src_code), ov=ovp if finite else None,
                    t=None if t_obj is None else t_obj[part],
                )  # fmt: skip
            if any(other.parent == o_i for other in band.objects):  # it hosts objects
                d_idx = np.full(n_rows, -1, dtype=np.int64)
                d_obj = np.full(n_rows, -1, dtype=np.int64)
                d_idx[r], d_obj[r] = idx, o
                two = np.flatnonzero(np.bincount(r, minlength=n_rows)[r] > 1)
                key = r[two] * len(obj) + o[two]
                order_k = np.argsort(key, kind="stable")
                parents[(b_i, o_i)] = (d_idx, d_obj, key[order_k], idx[two][order_k], len(obj))
            objects.append((b_i, o_i, o, idx, finite))
    pp, cov_all, pa, pb, pc, pw, pwb, pk, pobj, phost, psrc, pov, pt = pieces.done()
    # each host gives its objects their share; where they want more than it has (columns
    # that overlap in projection), their areas shrink and their fill's share of the column
    # grows (they stack along the beam: the fill's volume is kept while the column has room)
    for *_, idx, finite in objects:
        idx = idx[phost[idx] >= 0]  # those that became their host take nothing from it
        if idx.size == 0:
            continue
        host = phost[idx]
        h0, h1 = int(host.min()), int(host.max()) + 1
        hc = cov_all[h0:h1]  # a view: the hosts' range only
        want = np.bincount(host - h0, cov_all[idx], minlength=h1 - h0)
        scale = np.where(want > hc, hc / np.maximum(want, 1e-30), 1.0)
        sc_ = scale[host - h0]
        cov_all[idx] *= sc_
        if finite:
            shrunk = sc_ < 1.0
            if np.any(shrunk):
                ii, hh = idx[shrunk], host[shrunk]
                ov_new = np.minimum(pov[ii] / np.maximum(sc_[shrunk], 1e-30), 1.0)
                pov[ii] = ov_new
                pw[ii] = ov_new
                pwb[ii] = (1.0 - ov_new) * pw[hh]
        hc -= np.bincount(host - h0, cov_all[idx], minlength=h1 - h0)
        np.maximum(hc, 0.0, out=hc)
    # objects in a wall at their own thickness: their hosts keep the row's volume
    own_t = np.flatnonzero(np.isfinite(pt))
    if own_t.size:
        hosts = phost[own_t]
        t_row = t_nm[prow[pp]]
        dv = np.bincount(hosts, cov_all[own_t] * (pt[own_t] - t_row[own_t]),
                         minlength=pp.size)  # fmt: skip
        hh = np.flatnonzero((dv != 0.0) & (cov_all > 1e-9))
        pt[hh] = np.maximum(t_row[hh] - dv[hh] / cov_all[hh], 0.0)
    live = cov_all > 0.0  # pieces their objects took whole are gone (when they are many)
    if np.count_nonzero(live) < 0.8 * live.size:
        remap = np.cumsum(live) - 1
        objects = [(b_, o_, oo[live[ii]], remap[ii[live[ii]]], f_)
                   for b_, o_, oo, ii, f_ in objects]  # fmt: skip
        pp, cov_all, pa, pb, pc, pw, pwb, pk, pobj, psrc, pt = (
            x[live] for x in (pp, cov_all, pa, pb, pc, pw, pwb, pk, pobj, psrc, pt))  # fmt: skip
    pwc = np.clip(1.0 - pw - pwb, 0.0, None)
    prow_p = prow[pp]
    pos = rows[prow_p]
    t = np.where(np.isfinite(pt), pt, t_nm[prow_p])
    dmg = 2.0 * np.minimum(L.damage_nm, 0.5 * t)
    eff = cov_all * ck[prow_p]
    # --- which pieces are footprints: crystals that show contours, polycrystals, pieces
    # that share their pixel (the rest are area averages)
    own = ~stacked[pos] & (eff > _MIN_PIECE)
    crystal_piece = np.zeros(pp.size, dtype=bool)
    if tilt_field is not None:
        band_cr = np.array([b.crystal is not None for b in bands])
        shows_chunk = np.array([k_ in shows for k_ in kinds])
        crystal_piece = (pk == 0) & band_cr[pband[pp]] & shows_chunk[chunk[prow_p]] & own
        crystal_piece &= pw >= 1.0  # a pure matrix: the band's crystal through the column
    grain_of = [b.grains for b in bands] + [None] * nb + [o.grains for o in batch_src]
    grained = np.array([g is not None for g in grain_of])
    grain_piece = own & ~crystal_piece & grained[psrc] & (pw >= 1.0)
    shared = own & ~crystal_piece & ~grain_piece & (eff < 1.0 - 1e-6)
    in_fp = crystal_piece | grain_piece | shared
    # --- amounts: per phase, only over the pieces holding it -----------------------------
    phases = sorted({ph for cmp in comps for ph in cmp})
    table = np.array([[cmp.get(ph, 0.0) for ph in phases] for cmp in comps]).reshape(
        len(comps), len(phases)
    )
    solid = eff * (t - dmg * L.ga_fraction)
    ga_per = np.array([L.ga_fraction * atoms_per_nm(ph) / atoms_per_nm("Ga") for ph in phases])
    ga_comp = table @ ga_per if phases else np.zeros(len(comps))
    mixed_b = np.flatnonzero(pwb > 0.0)
    mixed_c = np.flatnonzero(pwc > 0.0)
    order_a, keys_a, cuts_a = _segments(pa)
    seg_a = {int(c_): order_a[a_:b_] for c_, a_, b_ in zip(keys_a, cuts_a[:-1], cuts_a[1:],
                                                            strict=True)}  # fmt: skip
    i0, j0, n_r, n_c = sub_shape
    layer_open = R._layer is not None
    loose = ~in_fp  # what an out-of-focus layer holds besides its footprints
    totals: dict[str, np.ndarray] = {}
    lay: dict[str, np.ndarray] = {}

    def add(ph: str, ii: np.ndarray, ww: np.ndarray) -> None:
        totals[ph] = totals.get(ph, 0.0) + np.bincount(pos[ii], ww, minlength=n_sub)
        if layer_open:
            m_ = loose[ii]
            if np.any(m_):
                lay[ph] = lay.get(ph, 0.0) + np.bincount(pos[ii[m_]], ww[m_], minlength=n_sub)

    for jp, ph in enumerate(phases):
        idx_l, w_l = [], []
        for c_, sel in seg_a.items():
            if table[c_, jp] > 0.0:
                idx_l.append(sel)
                w_l.append(solid[sel] * pw[sel] * table[c_, jp])
        for mixed, comp_arr, share_arr in ((mixed_b, pb, pwb), (mixed_c, pc, pwc)):
            mb = mixed[table[comp_arr[mixed], jp] > 0.0]
            if mb.size:
                idx_l.append(mb)
                w_l.append(solid[mb] * share_arr[mb] * table[comp_arr[mb], jp])
        if idx_l:
            add(ph, np.concatenate(idx_l), np.concatenate(w_l))
    ga = eff * dmg * (pw * ga_comp[pa] + pwb * ga_comp[pb] + pwc * ga_comp[pc])
    if np.any(ga > 0.0):
        add("Ga", np.arange(ga.size), ga)
    for ph, dense in totals.items():
        _add_dense(R, ph, dense, flat, (i0, j0, n_r, n_c), lay.get(ph))
    # --- footprints ----------------------------------------------------------------------

    def amounts_of(sel: np.ndarray, comp: int | None = None) -> dict[str, np.ndarray]:
        """The pieces' amounts per phase (``comp``: they are all that pure composition)."""
        out: dict[str, np.ndarray] = {}
        if comp is not None:
            for jp in np.flatnonzero(table[comp] > 0.0):
                out[phases[jp]] = solid[sel] * table[comp, jp]
        else:
            mb, mc = pwb[sel] > 0.0, pwc[sel] > 0.0
            cs = np.union1d(np.union1d(pa[sel], pb[sel[mb]]), pc[sel[mc]])
            for jp in np.flatnonzero(table[cs].sum(axis=0) > 0.0):
                col = pw[sel] * table[pa[sel], jp]
                if np.any(mb):
                    col = col + pwb[sel] * table[pb[sel], jp]
                if np.any(mc):
                    col = col + pwc[sel] * table[pc[sel], jp]
                if np.any(col > 0.0):
                    out[phases[jp]] = solid[sel] * col
        g = ga[sel]
        if np.any(g > 0.0):
            out["Ga"] = out.get("Ga", 0.0) + g
        return out

    grp = np.flatnonzero(crystal_piece)
    if grp.size:  # one footprint per region chunk, crystal and rank within the pixel
        names = sorted({b.crystal for b in bands if b.crystal is not None})
        cr_of = np.array([names.index(b.crystal) if b.crystal is not None else 0 for b in bands])
        key0 = chunk[prow_p[grp]] * len(names) + cr_of[pband[pp[grp]]]
        order = np.argsort(key0 * n_sub + pos[grp], kind="stable")
        k_s = (key0 * n_sub + pos[grp])[order]
        head = np.r_[True, k_s[1:] != k_s[:-1]]
        first = np.maximum.accumulate(np.where(head, np.arange(k_s.size), 0))
        rank = np.empty(grp.size, dtype=np.int64)
        rank[order] = np.arange(k_s.size) - first
        n_rank = int(rank.max()) + 1
        order, keys, cuts = _segments(key0 * n_rank + rank)
        for key, a_, b_ in zip(keys, cuts[:-1], cuts[1:], strict=True):
            sel = grp[order[a_:b_]]
            band = bands[int(pband[pp[sel[0]]])]
            patch = _patch(R, L, band, tilt_field, X[pos[sel]], Y[pos[sel]], t[sel], dmg[sel],
                           flat[pos[sel]])  # fmt: skip
            same = bool(np.all(pa[sel] == pa[sel[0]]))
            _footprint(R, flat[pos[sel]], eff[sel],
                       amounts_of(sel, int(pa[sel[0]]) if same else None), patch)  # fmt: skip
    grp = np.flatnonzero(grain_piece)
    if grp.size:  # polycrystals: one footprint per source and slot, with its grains' shares
        open_share = float(getattr(R.s, "bend_open_fraction", 0.5))
        f_all = np.empty(grp.size)
        order, keys, cuts = _segments(psrc[grp])
        for src_, a_, b_ in zip(keys, cuts[:-1], cuts[1:], strict=True):  # a pass per source
            loc = order[a_:b_]
            sel = grp[loc]
            g = grain_of[int(src_)]
            assert g is not None
            which = pobj[sel] if src_ >= 2 * nb else np.zeros(sel.size, dtype=np.int64)
            f_all[loc] = g.strength * _grain_factor(g, sc[pos[sel]], qc[pos[sel]] - L.cap_band,
                                                    which, R.p)  # fmt: skip
        slot = _rank(pos[grp], n_sub)
        n_slot = int(slot.max()) + 1
        order, keys, cuts = _segments(psrc[grp] * n_slot + slot)
        for key, a_, b_ in zip(keys, cuts[:-1], cuts[1:], strict=True):
            loc = order[a_:b_]
            sel = grp[loc]
            g = grain_of[int(key // n_slot)]
            assert g is not None
            bragg = (f_all[loc].astype(np.float32), g.d_m, open_share)
            _footprint(R, flat[pos[sel]], eff[sel], amounts_of(sel, int(pa[sel[0]])), None,
                       bragg)  # fmt: skip
    rest = np.flatnonzero(shared)
    if rest.size:
        # one footprint per piece of a pixel, largest first, up to _MAX_SLOTS: the rest of a
        # pixel's pieces (a whole stack inside a coarse pixel) are one footprint together,
        # their amounts and areas added (each is a sliver of the pixel)
        if int(np.bincount(pos[rest], minlength=n_sub).max()) >= _MAX_SLOTS:
            rest = rest[np.argsort(-eff[rest], kind="stable")]
        slot = np.minimum(_rank(pos[rest], n_sub), _MAX_SLOTS - 1)
        # every shared piece's amounts at once (phases x pieces), then split by slot
        used = np.flatnonzero(table[np.unique(np.r_[pa[rest], pb[rest], pc[rest]])].sum(axis=0)
                              > 0.0)  # fmt: skip
        tab = table[:, used]
        amt = (pw[rest, None] * tab[pa[rest]] + pwb[rest, None] * tab[pb[rest]]
               + pwc[rest, None] * tab[pc[rest]]) * solid[rest, None]  # fmt: skip
        names = [phases[k_] for k_ in used]
        ga_r = ga[rest]
        order, keys, cuts = _segments(slot)
        for key, a_, b_ in zip(keys, cuts[:-1], cuts[1:], strict=True):
            loc = order[a_:b_]
            sel = rest[loc]
            amounts = {ph: amt[loc, k_] for k_, ph in enumerate(names) if np.any(amt[loc, k_] > 0)}
            if np.any(ga_r[loc] > 0.0):
                amounts["Ga"] = amounts.get("Ga", 0.0) + ga_r[loc]
            if key < _MAX_SLOTS - 1:
                _footprint(R, flat[pos[sel]], eff[sel], amounts, None)
                continue
            upos, inv = np.unique(pos[sel], return_inverse=True)
            merged = {ph: np.bincount(inv, v, minlength=upos.size) for ph, v in amounts.items()}
            _footprint(R, flat[upos], np.bincount(inv, eff[sel], minlength=upos.size), merged,
                       None)  # fmt: skip
    # --- what the labels need: rows that share a pixel within a group are one -----------
    lrow = np.arange(n_rows)
    dirty = np.zeros(n_rows, dtype=bool)
    rg = group[chunk]
    for rk in range(1, int(rank_rows.max(initial=0)) + 1):
        later = np.flatnonzero(rank_rows == rk)
        r0 = first_row[rows[later]]
        while True:  # the earliest row of the same pixel in the same group
            same = rg[r0] == rg[later]
            nxt = np.where(same, -1, next_row[r0])
            if not np.any((nxt >= 0) & (nxt < later)):
                break
            r0 = np.where((nxt >= 0) & (nxt < later), nxt, r0)
        merge = rg[r0] == rg[later]
        lrow[later[merge]] = lrow[r0[merge]]
        dirty[later[merge]] = True
        dirty[r0[merge]] = True
    return _Ctx(
        R=R, L=L, ps=ps, pq=pq, flat=flat, rows=rows, ck=ck, s=s, z=z, group=rg, tops=tops,
        reach=reach, prow=prow, pband=pband, pcov=pcov, pshare=pshare, objects=objects,
        pp=pp, cov=cov_all, phost=phost, lrow=lrow, dirty=dirty, blur=blur, pair_row=nr,
        pair_iface=j, pair_x=x, pair_f=fx,
        shared=np.bincount(rows, minlength=n_sub)[rows] > 1, first_of=first_row[rows],
    )  # fmt: skip


class _Pieces:
    """Pieces as parallel lists of arrays: pair, coverage, compositions a, b and c (shares
    w and wb of a and b, c the rest), kind (0 matrix, 1 lines, 2 object), object, host
    piece, source (band b's matrix: b; its lines: nb + b; object batch k: 2 nb + k), an
    object's chord overlap and a piece's own thickness, nm (NaN: its row's)."""

    def __init__(self, pair: np.ndarray, cov: np.ndarray, a: np.ndarray, kind: int,
                 src: np.ndarray) -> None:  # fmt: skip
        n = pair.size
        self.pair, self.cov, self.a = [pair], [cov], [np.asarray(a, dtype=np.int64)]
        self.b = [np.zeros(n, dtype=np.int64)]
        self.c = [np.zeros(n, dtype=np.int64)]
        self.w = [np.ones(n)]
        self.wb = [np.zeros(n)]
        self.kind = [np.full(n, kind, dtype=np.int8)]
        self.obj = [np.full(n, -1, dtype=np.int64)]
        self.host = [np.full(n, -1, dtype=np.int64)]
        self.src = [np.asarray(src, dtype=np.int64)]
        self.ov = [np.full(n, np.nan)]
        self.t = [np.full(n, np.nan)]
        self.n = n

    def add(self, pair: np.ndarray, cov: np.ndarray, a: np.ndarray, kind: int,
            b: np.ndarray | None = None, c: np.ndarray | None = None,
            w: np.ndarray | None = None, wb: np.ndarray | None = None,
            obj: np.ndarray | None = None, host: np.ndarray | None = None,
            src: np.ndarray | None = None, ov: np.ndarray | None = None,
            t: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
        n = pair.size

        def ints(v: np.ndarray | None, fill: int) -> np.ndarray:
            return np.full(n, fill, dtype=np.int64) if v is None else np.asarray(v, np.int64)

        self.pair.append(pair)
        self.cov.append(cov)
        self.a.append(np.asarray(a, dtype=np.int64))
        self.b.append(ints(b, 0))
        self.c.append(ints(c, 0))
        self.w.append(np.ones(n) if w is None else np.asarray(w, dtype=np.float64))
        self.wb.append(np.zeros(n) if wb is None else np.asarray(wb, dtype=np.float64))
        self.kind.append(np.full(n, kind, dtype=np.int8))
        self.obj.append(ints(obj, -1))
        self.host.append(ints(host, -1))
        self.src.append(ints(src, -1))
        self.ov.append(np.full(n, np.nan) if ov is None else np.asarray(ov, dtype=np.float64))
        self.t.append(np.full(n, np.nan) if t is None else np.asarray(t, dtype=np.float64))
        idx = np.arange(self.n, self.n + n)
        self.n += n
        return idx

    def get(self, name: str, idx: np.ndarray) -> np.ndarray:
        """Field ``name`` of the pieces ``idx`` (gathered block by block)."""
        blocks = getattr(self, name)
        starts = np.cumsum([0] + [b.size for b in blocks])
        if idx.size and int(idx.max()) < starts[1]:
            return blocks[0][idx]
        which = np.searchsorted(starts, idx, side="right") - 1
        out = np.empty(idx.size, dtype=blocks[0].dtype)
        for k in np.unique(which):
            m = which == k
            out[m] = blocks[k][idx[m] - starts[k]]
        return out

    def done(self) -> tuple[np.ndarray, ...]:
        fields_ = (self.pair, self.cov, self.a, self.b, self.c, self.w, self.wb, self.kind,
                   self.obj, self.host, self.src, self.ov, self.t)  # fmt: skip
        if len(self.pair) == 1:
            return tuple(x[0] for x in fields_)
        return tuple(np.concatenate(x) for x in fields_)


def _pixel_axes(R: Any, L: Any) -> tuple[float, float, float, float]:
    """The view's column and row directions in the slab frame: (s, depth) of each."""
    sv, qv, *_ = L.slab()
    return (R.ucol[0] * sv[0] + R.ucol[1] * sv[1], R.ucol[0] * qv[0] + R.ucol[1] * qv[1],
            R.urow[0] * sv[0] + R.urow[1] * sv[1], R.urow[0] * qv[0] + R.urow[1] * qv[1])


def _axis_widths(R: Any, L: Any, ang: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A pixel's projection widths (a >= b) on the slab-frame direction ``ang`` (rad from
    the s axis)."""
    cs, cq, rs, rq = _pixel_axes(R, L)
    c, s = np.cos(ang), np.sin(ang)
    pa = np.abs(c * cs + s * cq) * R.p
    pb = np.abs(c * rs + s * rq) * R.p
    return np.maximum(np.maximum(pa, pb), 1e-30), np.minimum(pa, pb)


def _span(lo: Any, hi: Any, at: Any, slope: float, bound: float) -> tuple[Any, Any]:
    """Where ``at`` + x ``slope`` lies in [lo, hi), for x in [-bound, bound]."""
    if abs(slope) > 1e-12:
        a0, a1 = (lo - at) / slope, (hi - at) / slope
        a, b = np.minimum(a0, a1), np.maximum(a0, a1)
    else:
        inside = (at >= lo) & (at < hi)
        a, b = np.where(inside, -bound, bound), np.where(inside, bound, -bound)
    return np.clip(a, -bound, bound), np.clip(b, -bound, bound)


def _depth_slices(
    z0: np.ndarray, z1: np.ndarray, axes: tuple[float, float, float, float], p: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Slices of pixels at constant depth, between depths ``z0`` and ``z1`` (from their
    centres): (depths (n, k), weights (n, k), and each slice's s range from the centre,
    e0, e1). The integral is split at the pixel's corners' depths, where a slice's ends
    turn a corner, so it is smooth within each part (Gauss-Legendre points there)."""
    cs, cq, rs, rq = axes
    half = 0.5 * p
    knots = sorted({sa * half * cq + sb * half * rq for sa in (-1, 1) for sb in (-1, 1)})
    zs, ws = [], []
    for k0, k1 in itertools.pairwise(knots):
        lo = np.clip(z0, k0, k1)
        hi = np.clip(z1, k0, k1)
        mid, rad = 0.5 * (lo + hi), 0.5 * np.maximum(hi - lo, 0.0)
        for xg, wg in zip(_GX, _GW, strict=True):
            zs.append(mid + xg * rad)
            ws.append(wg * rad)
    zeta = np.stack(zs, axis=-1)
    w = np.stack(ws, axis=-1)
    # the slice's ends: inside both pairs of the pixel's edges (alpha and beta in +-half)
    a0, a1 = _span(-half, half, zeta * cq, cs, p)
    b0, b1 = _span(-half, half, zeta * rq, rs, p)
    return zeta, w, np.maximum(a0, b0), np.minimum(a1, b1)


def _lines_slices(
    u: np.ndarray, xt: np.ndarray, xb: np.ndarray, pitch: float, width: float,
    axes: tuple[float, float, float, float], p: float,
) -> np.ndarray:  # fmt: skip
    """The share of pixels inside both a band (depths ``xt`` .. ``xb`` from their centres)
    and its lines (``u``: their centres in the array's coordinate, lines on [k pitch,
    k pitch + width)): along each slice of constant depth, the lines' measure is G's
    difference (exact), and the depths are Gauss points."""
    _, w, e0, e1 = _depth_slices(xt, xb, axes, p)
    uu = np.asarray(u)[..., None]
    f = np.where(e1 > e0, _g(uu + e1, pitch, width) - _g(uu + np.minimum(e0, e1), pitch, width),
                 0.0)  # fmt: skip
    return np.clip(np.sum(w * f, axis=-1) / (p * p), 0.0, 1.0)


def _rect_slices(
    s0: np.ndarray, s1: np.ndarray, z0: np.ndarray, z1: np.ndarray,
    axes: tuple[float, float, float, float], p: float,
) -> np.ndarray:  # fmt: skip
    """The share of pixels inside a rectangle [s0, s1] x [z0, z1] (from their centres):
    slices of constant depth, exact along each."""
    shape = np.broadcast(s0, s1, z0, z1).shape
    z0b, z1b = np.broadcast_to(z0, shape), np.broadcast_to(z1, shape)
    _, w, e0, e1 = _depth_slices(z0b, z1b, axes, p)
    s0b = np.broadcast_to(s0, shape)[..., None]
    s1b = np.broadcast_to(s1, shape)[..., None]
    f = np.maximum(np.minimum(e1, s1b) - np.maximum(e0, s0b), 0.0)
    return np.clip(np.sum(w * f, axis=-1) / (p * p), 0.0, 1.0)


def _keep(mask: np.ndarray, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    """The arrays where ``mask`` holds (themselves when it holds everywhere)."""
    if np.all(mask):
        return arrays
    return tuple(a[mask] for a in arrays)


def _add_dense(
    R: Any, phase: str, dense: np.ndarray, flat: np.ndarray, shape: tuple[int, int, int, int],
    loose: np.ndarray | None,
) -> None:  # fmt: skip
    """Add a phase's amounts over the lamella's sub-image (a block of the view): straight
    into the block, or, while an out-of-focus layer is open, through the render's adder,
    registering with the layer the part not in footprints (``loose``)."""
    if R._layer is not None:
        nz = np.flatnonzero(dense > 0.0)
        if nz.size:
            R._add_amount(phase, flat[nz], dense[nz], layer=False)
        if loose is not None:
            nl = np.flatnonzero(loose > 0.0)
            if nl.size:
                R._layer["parts"].append((phase, flat[nl], loose[nl]))
        return
    if phase not in R.amt:
        R.amt[phase] = np.zeros(R.npix)
    i0, j0, n_r, n_c = shape
    R.amt[phase].reshape(R.shape)[i0 : i0 + n_r, j0 : j0 + n_c] += dense.reshape(n_r, n_c)


def _footprint(
    R: Any, pix: np.ndarray, cov: np.ndarray, amounts: dict[str, np.ndarray], patch: Any,
    bragg: Any = None,
) -> None:  # fmt: skip
    kept = {k: v.astype(np.float32) for k, v in amounts.items() if np.any(v > 0.0)}
    if not kept:
        return
    R.footprints.append(Footprint(pix, np.minimum(cov, 1.0).astype(np.float32), kept, bragg,
                                  patch))  # fmt: skip


def _patch(
    R: Any, L: Any, band: Band, field: Any, xs: np.ndarray, ys: np.ndarray, t: np.ndarray,
    dmg: np.ndarray, pixels: np.ndarray,
) -> CrystalPatch:  # fmt: skip
    """A crystalline band's footprint's diffraction inputs: its crystal, oriented by the
    stack's epitaxy in the view, the lamella's tilt field, its crystalline core."""
    st = L.stack
    name = band.crystal
    assert name is not None
    cache = R.__dict__.setdefault("_layered_orientations", {})
    u_world = st.crystals[name]
    u_view = cache.get((L.index, name))
    if u_view is None:
        u_view = cache[(L.index, name)] = orientation_in_view(u_world, R.g)
    rank = sorted(st.crystals).index(name)
    sub = st.bands[-1].crystal
    key = L.index if name == sub else L.index + (rank + 1) * (1 << 20)
    return CrystalPatch(
        key=key,
        crystal=name,
        phase=band.phase,
        orientation=u_view,
        orientation_world=u_world,
        thickness_nm=np.maximum(t - dmg, 0.0).astype(np.float32),
        params=R.w.diffraction_params,
        source=field,
        x_m=np.asarray(xs, dtype=np.float64),
        y_m=np.asarray(ys, dtype=np.float64),
        pixels=np.asarray(pixels, dtype=np.int64),
        view=(R.g.ny, R.g.nx, R.p),
    )


def _grain_factor(g: Grains, s: np.ndarray, z: np.ndarray, slot: np.ndarray, p: float
                  ) -> np.ndarray:  # fmt: skip
    """Each point's grain's factor in (0, 1): the grain is the nearest seed of the
    polycrystal's lattice (one of the 2 x 2 cells around the nearest lattice corner,
    ``layer_stacks.grain_seeds``), its factor hashed per seed and shifted per object
    (``slot``: a particle's grains are its own); a monolithic object is one grain; grains
    finer than ``_GRAIN_MIN_PX`` pixels take the mean, 1/2."""
    if g.mono:
        return uniform_cols(hash_ints(g.key ^ 0x6A1, slot), 1)[:, 0]
    if g.size < _GRAIN_MIN_PX * p or s.size == 0:
        return np.full(s.size, 0.5)
    fx = s * (1.0 / g.size) - 0.5
    fy = z * (1.0 / g.size) - 0.5
    ix, iy = np.floor(fx), np.floor(fy)
    tx = (fx - ix).astype(np.float32)  # the point within its corner's cell, 0..1
    ty = (fy - iy).astype(np.float32)
    i0, j0 = int(ix.min()), int(iy.min())
    ni, nj = int(ix.max()) - i0 + 2, int(iy.max()) - j0 + 2
    ii, jj = np.meshgrid(np.arange(i0, i0 + ni), np.arange(j0, j0 + nj), indexing="ij")
    ss, zz = grain_seeds(g.key, ii.ravel(), jj.ravel(), 1.0)  # in cells
    jx = (ss - ii.ravel()).astype(np.float32) - np.float32(0.5)  # seed - cell - 1/2
    jy = (zz - jj.ravel()).astype(np.float32) - np.float32(0.5)
    base = ((ix - i0) * nj + (iy - j0)).astype(np.int64)
    best = np.full(s.size, np.inf, dtype=np.float32)
    best_k = base.copy()
    for di in (0, 1):
        for dj in (0, 1):
            k = base + (di * nj + dj)
            dx = jx[k] + np.float32(di) - tx
            dy = jy[k] + np.float32(dj) - ty
            d = dx * dx + dy * dy
            closer = d < best
            np.copyto(best, d, where=closer)
            np.copyto(best_k, k, where=closer)
    u = uniform_cols(hash_ints(g.key ^ 0x6A2, ii.ravel(), jj.ravel()), 1)[:, 0]
    return np.mod(u[best_k] + 0.6180339887498949 * slot, 1.0)


def _blurs(
    bands: list[Band], zi: np.ndarray, a: float, b: float, ps: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Per interface (1 .. nb - 1): the variance of its blur, and its reach (how far from
    it a pixel's centre may lie and still see it: its blurred projection's half support
    plus its waviness's bound). Each interface's waviness, averaged out by the pixel, is a
    variance; interfaces whose reaches overlap (chained) form a cluster and all take its
    widest, so that a row sees one blur (its interfaces keep their order) and each
    interface the same blur in every row (a column's amounts stay exact)."""
    n = zi.size
    own = np.zeros(n)
    bound = np.zeros(n)
    for k in range(n):
        r = bands[k + 1].rough
        if r is not None and r.terms is not None:
            amp, wl, _ = r.terms
            damp = np.sinc(ps[0] / wl) * np.sinc(ps[1] / wl)
            own[k] = float(np.sum(amp * amp * 0.5 * (1.0 - damp * damp)))
            bound[k] = r.bound
    var = own.copy()
    for _ in range(8):
        reach = 0.5 * (a + b + np.sqrt(12.0 * var)) + bound
        if not np.any(own > 0.0):
            return var, reach
        lo, hi = zi - reach, zi + reach
        cid = np.empty(n, dtype=np.int64)
        c, end = -1, -math.inf
        for k in np.argsort(lo, kind="stable"):
            if lo[k] > end:
                c += 1
                end = hi[k]
            else:
                end = max(end, hi[k])
            cid[k] = c
        widest = np.zeros(c + 1)
        np.maximum.at(widest, cid, own)
        new = widest[cid]
        if np.array_equal(new, var):
            break
        var = new
    return var, 0.5 * (a + b + np.sqrt(12.0 * var)) + bound


def _step(x: np.ndarray, a: float, b: float, var: np.ndarray | float) -> np.ndarray:
    """The share of a pixel above a depth ``x`` ahead of its centre: its projection (the
    trapezoid of boxes a and b) convolved with a third box of the variance of the
    waviness it averages out. Convolving keeps the zeros of the pixel's own transfer, so
    the sum over a column of pixels stays exactly linear in x (widening the pixel's box
    instead put a ripple of a few per cent of a pixel into every interface's column)."""
    if np.isscalar(var) and var == 0.0:
        return _trap_cdf(x, a, b)
    c = np.broadcast_to(np.sqrt(12.0 * np.asarray(var, dtype=np.float64)), np.shape(x))
    if b <= 1e-9 * a:
        return _trap_cdf_arr(x, np.maximum(c, a), np.minimum(c, a))
    x = np.asarray(x, dtype=np.float64)
    out = (x > 0.0).astype(np.float64)  # outside every support: 0 or 1
    near = np.flatnonzero(np.abs(x) < 0.5 * (a + b + c))
    if near.size:
        xn, cn = x.ravel()[near], c.ravel()[near]
        wide = cn > 1e-9 * a
        val = _trap_cdf(xn, a, b)
        if np.any(wide):
            val = np.array(val, dtype=np.float64)
            val[wide] = _box3_cdf(xn[wide], a, b, cn[wide])
        out.ravel()[near] = val
    return out


def _waves(amp: np.ndarray, wl: np.ndarray, ph: np.ndarray, s: np.ndarray,
           ps: tuple[float, float], tol: float) -> np.ndarray:  # fmt: skip
    """A sum of harmonics at ``s``, each damped by the pixel's box transfer along s (left
    out under ``tol``)."""
    seen = amp * (np.sinc(ps[0] / wl) * np.sinc(ps[1] / wl))
    out = np.zeros(np.shape(s))
    for k in np.flatnonzero(np.abs(seen) > tol):
        out += seen[k] * np.sin((2.0 * math.pi / wl[k]) * s + ph[k])
    return out


class _DispTables:
    """Every interface's displacement as the view's pixels see it
    (``layer_stacks.displacement``), tabulated once per view on one grid along s over the
    lamella's sub-image and interpolated linearly. An interface that follows the one
    below it is its own harmonics plus rho times that one's table. The step keeps the
    interpolation error (at most h^2 / 8 sum(A k^2) over the seen harmonics) under
    ``err``; past ``_DISP_TABLE_MAX`` nodes the displacement is evaluated directly."""

    def __init__(self, bands: list[Band], s_range: tuple[float, float],
                 ps: tuple[float, float], tol: float, err: float) -> None:  # fmt: skip
        self.bands, self.ps, self.tol = bands, ps, tol
        self.cache: dict[int, np.ndarray | None] = {}
        curv = 0.0
        for b in bands[1:]:
            r = b.rough
            if r is None or r.terms is None:
                continue
            amp, wl, _ = r.terms
            seen = np.abs(amp * np.sinc(ps[0] / wl) * np.sinc(ps[1] / wl))
            keep = seen > tol
            curv = max(curv, float(np.sum(seen[keep] * (2.0 * math.pi / wl[keep]) ** 2)))
        lo, hi = s_range
        span = max(hi - lo, 0.0)
        h = math.sqrt(8.0 * err / curv) if curv > 0.0 and err > 0.0 else max(span, 1e-9)
        n = math.ceil(span / h) + 3
        self.direct = n > _DISP_TABLE_MAX
        self.lo, self.h = lo - h, h
        self.s = self.lo + h * np.arange(n) if not self.direct else np.zeros(0)

    def table(self, j: int) -> np.ndarray | None:
        if j not in self.cache:
            r = self.bands[j].rough
            out = None
            if r is not None:
                out = _waves(r.amp, r.wl, r.ph, self.s, self.ps, self.tol)
                if r.rho > 0.0 and j + 1 < len(self.bands):
                    below = self.table(j + 1)
                    if below is not None:
                        out = out + r.rho * below
            self.cache[j] = out
        return self.cache[j]

    def __call__(self, j: int, s: np.ndarray) -> np.ndarray:
        if self.direct:
            return displacement(self.bands, j, s, self.ps, self.tol)[0]
        g = self.table(j)
        if g is None:
            return np.zeros(np.shape(s))
        u = np.clip((np.asarray(s) - self.lo) / self.h, 0.0, g.size - 1.000001)
        i = u.astype(np.int64)
        return g[i] + (u - i) * (g[i + 1] - g[i])


def _box3_cdf(x: np.ndarray, a: float, b: float, c: np.ndarray) -> np.ndarray:
    """CDF of U(-a/2, a/2) + U(-b/2, b/2) + U(-c/2, c/2) (all widths > 0): the third
    finite difference of r^3 / 6, r the ramp."""
    acc = np.zeros(np.shape(x))
    for ea in (1.0, -1.0):
        for eb in (1.0, -1.0):
            for ec in (1.0, -1.0):
                y = np.maximum(x + 0.5 * (ea * a + eb * b + ec * c), 0.0)
                acc += (ea * eb * ec) * y * y * y
    half = 0.5 * (a + b + c)
    out = acc / (6.0 * a * b * c)
    return np.clip(np.where(x >= half, 1.0, np.where(x <= -half, 0.0, out)), 0.0, 1.0)


def _sub_shape(flat: np.ndarray, nx: int) -> tuple[int, int, int, int]:
    """(i0, j0, rows, cols) of the lamella's rectangular sub-image."""
    i0, j0 = int(flat[0] // nx), int(flat[0] % nx)
    i1, j1 = int(flat[-1] // nx), int(flat[-1] % nx)
    return i0, j0, i1 - i0 + 1, j1 - j0 + 1


def _slab_origin(L: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The world point at slab (0, 0) and the slab's s and depth axes (world unit vectors)."""
    sv, qv, *_ = L.slab()
    ax, ay = L.anchor
    s_a, q_a = L.slab_coords(np.array([ax]), np.array([ay]))
    o = np.array([ax, ay]) - float(s_a[0]) * np.array(sv) - float(q_a[0]) * np.array(qv)
    return o, np.array(sv), np.array(qv)


def _extents(obj: Objects, ang: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Half extents along s and depth of a batch's objects."""
    if obj.shape == "rect":
        return obj.hs, obj.hz
    ca, sa = np.abs(np.cos(ang)), np.abs(np.sin(ang))
    if obj.shape == "strip":
        return obj.hs * ca + obj.hz * sa, obj.hs * sa + obj.hz * ca
    return np.hypot(obj.hs * ca, obj.hz * sa), np.hypot(obj.hs * sa, obj.hz * ca)


def _object_pixels(
    R: Any, L: Any, top: float, obj: Objects, sub_shape: tuple[int, int, int, int],
    sc: np.ndarray, qc: np.ndarray, ps: tuple[float, float],
    slab: tuple[float, float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """(object, sub-image position, coverage of the pixel) of a batch's objects in the
    lamella's sub-image (module docstring), and per object whether it crosses the slab's
    edge (rectangles are clipped to it exactly; the others are flagged). Objects wholly
    outside the slab are left out."""
    i0, j0, nr, nc = sub_shape
    g = R.g
    s_c = obj.s
    q_c = L.cap_band + top + obj.z
    ang = obj.ang if obj.ang is not None else np.zeros(s_c.size)
    ext_s, ext_q = _extents(obj, ang)
    s_lo, s_hi, q_lo, q_hi = slab
    inside = (s_c + ext_s > s_lo) & (s_c - ext_s < s_hi) & (q_c + ext_q > q_lo) & (
        q_c - ext_q < q_hi)  # fmt: skip
    cross = (s_c - ext_s < s_lo) | (s_c + ext_s > s_hi) | (q_c - ext_q < q_lo) | (
        q_c + ext_q > q_hi)  # fmt: skip
    if obj.shape == "rect":
        cross = np.zeros(s_c.size, dtype=bool)  # clipped exactly (``_cover``)
    o, sv, qv = _slab_origin(L)
    lo_col = np.full(s_c.size, np.inf)
    hi_col = np.full(s_c.size, -np.inf)
    lo_row, hi_row = lo_col.copy(), hi_col.copy()
    for ds, dq in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        ss = s_c + ds * ext_s
        qq = q_c + dq * ext_q
        col, row = g.world_to_pixel(o[0] + ss * sv[0] + qq * qv[0], o[1] + ss * sv[1] + qq * qv[1])
        lo_col, hi_col = np.minimum(lo_col, col), np.maximum(hi_col, col)
        lo_row, hi_row = np.minimum(lo_row, row), np.maximum(hi_row, row)
    jl = np.maximum(np.floor(lo_col).astype(np.int64) - 1, j0)
    jh = np.minimum(np.ceil(hi_col).astype(np.int64) + 1, j0 + nc)
    il = np.maximum(np.floor(lo_row).astype(np.int64) - 1, i0)
    ih = np.minimum(np.ceil(hi_row).astype(np.int64) + 1, i0 + nr)
    live = np.flatnonzero((jh > jl) & (ih > il) & inside)
    e = np.zeros(0)
    if live.size == 0:
        return e.astype(np.int64), e.astype(np.int64), e, cross
    p = R.p
    small = np.zeros(s_c.size, dtype=bool)
    if obj.shape != "rect":
        small = np.maximum(obj.hs, obj.hz) < 0.5 * p
    out_o, out_p, out_c = [], [], []
    # objects under half a pixel: a square of their area, exactly covered
    tiny = live[small[live]]
    if tiny.size:
        cx = o[0] + s_c[tiny] * sv[0] + q_c[tiny] * qv[0]
        cy = o[1] + s_c[tiny] * sv[1] + q_c[tiny] * qv[1]
        area = (math.pi if obj.shape == "ellipse" else 4.0) * obj.hs[tiny] * obj.hz[tiny]
        fl, cov, valid = _box_windows(g, cx, cy, np.sqrt(area))
        ii, jj = fl // g.nx, fl % g.nx
        inside_v = valid & (ii >= i0) & (ii < i0 + nr) & (jj >= j0) & (jj < j0 + nc)
        oo = np.broadcast_to(tiny[:, None], fl.shape)
        out_o.append(oo[inside_v])
        out_p.append(((ii - i0) * nc + (jj - j0))[inside_v])
        out_c.append(cov[inside_v])
    rest = live[~small[live]]
    side = np.maximum(jh[rest] - jl[rest], ih[rest] - il[rest])
    # how an ellipse is covered: along its rim's normal (0), as a thin strip (1), or, a few
    # pixels across, on samples of each pixel (2)
    how = np.zeros(s_c.size, dtype=np.int64)
    if obj.shape == "ellipse":
        least = np.minimum(obj.hs, obj.hz)
        how = np.where(least < p, 1, np.where(least < _SUPERSAMPLE_PX * p, 2, 0))
    for mode in (0, 1, 2):
        sub_rest = rest[how[rest] == mode]
        sub_side = side[how[rest] == mode]
        for lo_s, hi_s in ((0, 4), (4, 8), (8, 16), (16, _VEC_SIDE)):  # small windows by size
            vec = sub_rest[(sub_side > lo_s) & (sub_side <= hi_s)]
            if vec.size == 0:
                continue
            sd = int(max(np.max(jh[vec] - jl[vec]), np.max(ih[vec] - il[vec])))
            offs = np.arange(sd)
            jj = jl[vec][:, None] + offs
            ii = il[vec][:, None] + offs
            okm = (ii < ih[vec][:, None])[:, :, None] & (jj < jh[vec][:, None])[:, None, :]
            posm = np.where(okm, (ii - i0)[:, :, None] * nc + (jj - j0)[:, None, :], 0)
            cov = np.where(okm, _cover(obj, vec, sc[posm], qc[posm], L, R, top, slab, mode),
                           0.0)  # fmt: skip
            keep = cov > 1e-9
            out_o.append(np.broadcast_to(vec[:, None, None], cov.shape)[keep])
            out_p.append(posm[keep])
            out_c.append(cov[keep])
        sc2, qc2 = sc.reshape(nr, nc), qc.reshape(nr, nc)
        for k in sub_rest[sub_side > _VEC_SIDE]:  # large ones alone, on views of the sub-image
            a_i, b_i, a_j, b_j = il[k] - i0, ih[k] - i0, jl[k] - j0, jh[k] - j0
            grp = np.array([k])
            cov = _cover(obj, grp, sc2[None, a_i:b_i, a_j:b_j], qc2[None, a_i:b_i, a_j:b_j], L,
                         R, top, slab, mode)[0]  # fmt: skip
            ki, kj = np.nonzero(cov > 1e-9)
            out_o.append(np.full(ki.size, k, dtype=np.int64))
            out_p.append((ki + a_i) * nc + (kj + a_j))
            out_c.append(cov[ki, kj])
    if not out_o:
        return e.astype(np.int64), e.astype(np.int64), e, cross
    return (np.concatenate(out_o).astype(np.int64), np.concatenate(out_p).astype(np.int64),
            np.concatenate(out_c), cross)  # fmt: skip


def _wall_nm(
    R: Any, L: Any, obj: Objects, o: np.ndarray, top: float,
    slab: tuple[float, float, float, float], so: np.ndarray, qo: np.ndarray, wk: np.ndarray,
    ps: tuple[float, float],
) -> np.ndarray:  # fmt: skip
    """The thickness (nm) of window ``wk``'s wall at the centroid of each rectangle's part
    in its pixel's share of the wall (the pixel as a box of its side; the wall the
    window's outer rectangle less its column)."""
    s_lo, s_hi, q_lo, q_hi = slab
    hp = 0.5 * R.p
    q_c = L.cap_band + top + obj.z[o]
    r0 = np.maximum(np.maximum(obj.s[o] - obj.hs[o], s_lo), so - hp)
    r1 = np.minimum(np.minimum(obj.s[o] + obj.hs[o], s_hi), so + hp)
    z0 = np.maximum(np.maximum(q_c - obj.hz[o], q_lo), qo - hp)
    z1 = np.minimum(np.minimum(q_c + obj.hz[o], q_hi), qo + hp)
    out = np.zeros(o.size)
    for k in np.unique(wk):
        m = np.flatnonzero(wk == k)
        w = L.windows[int(k)]
        bottom = L.cap_band + w["length"]
        boxes = []
        for a0, a1, b0, b1 in ((w["s0"] - w["ramp"], w["s1"] + w["ramp"], L.cap_band,
                                bottom + w["ramp"]), (w["s0"], w["s1"], L.cap_band, bottom)):
            c0, c1 = np.maximum(r0[m], a0), np.minimum(r1[m], a1)
            d0, d1 = np.maximum(z0[m], b0), np.minimum(z1[m], b1)
            area = np.clip(c1 - c0, 0.0, None) * np.clip(d1 - d0, 0.0, None)
            boxes.append((area, 0.5 * (c0 + c1), 0.5 * (d0 + d1)))
        (aa, sa, qa), (ab, sb, qb) = boxes
        rest = aa - ab
        ok = rest > 1e-6 * np.maximum(aa, 1e-300)
        cs = np.where(ok, (aa * sa - ab * sb) / np.where(ok, rest, 1.0), sa)
        cq = np.where(ok, (aa * qa - ab * qb) / np.where(ok, rest, 1.0), qa)
        out[m] = R._region_nm(L, "ramp", int(k), cs, cq, ps)
    return out


def _rect_in_regions(
    L: Any, obj: Objects, o: np.ndarray, top: float, slab: tuple[float, float, float, float],
    axes: tuple[float, float, float, float], p: float, so: np.ndarray, qo: np.ndarray,
    code: np.ndarray, wk: np.ndarray,
) -> np.ndarray:  # fmt: skip
    """Coverage of pixels (centres ``so``, ``qo``, slab frame) by rectangles ``o`` of a
    batch (less their seams), clipped to the slab, within each pixel's row region (``code``
    0 the frame, 1 window ``wk``, 2 its wall): the windows' and walls' rectangles are cut
    from them exactly, so an object at a window's edge lies in the region it lies in."""
    s_lo, s_hi, q_lo, q_hi = slab
    q_c = L.cap_band + top + obj.z[o]
    q0, q1 = np.maximum(q_c - obj.hz[o], q_lo), np.minimum(q_c + obj.hz[o], q_hi)
    out = _rect_region_cov(L, np.maximum(obj.s[o] - obj.hs[o], s_lo),
                           np.minimum(obj.s[o] + obj.hs[o], s_hi), q0, q1, so, qo, code, wk,
                           axes, p)  # fmt: skip
    if obj.seam is not None and np.any(obj.seam[o] > 0.0):
        e = obj.seam[o]
        out = out - _rect_region_cov(L, np.maximum(obj.s[o] - e, s_lo),
                                     np.minimum(obj.s[o] + e, s_hi), q0, q1, so, qo, code, wk,
                                     axes, p) * (e > 0.0)  # fmt: skip
    return np.clip(out, 0.0, 1.0)


def _rect_region_cov(
    L: Any, s0: np.ndarray, s1: np.ndarray, q0: np.ndarray, q1: np.ndarray, so: np.ndarray,
    qo: np.ndarray, code: np.ndarray, wk: np.ndarray, axes: tuple[float, float, float, float],
    p: float,
) -> np.ndarray:  # fmt: skip
    """``_rect_in_regions`` for rectangles [s0, s1] x [q0, q1] (one per element)."""

    def part(m: np.ndarray, a0: float, a1: float, b0: float, b1: float) -> np.ndarray:
        return _rect_slices(np.maximum(s0[m], a0) - so[m], np.minimum(s1[m], a1) - so[m],
                            np.maximum(q0[m], b0) - qo[m], np.minimum(q1[m], b1) - qo[m],
                            axes, p)  # fmt: skip

    live = np.flatnonzero((s1 > s0) & (q1 > q0))
    cov = np.zeros(s0.size)
    fr = live[code[live] == 0]
    cov[fr] = part(fr, -np.inf, np.inf, -np.inf, np.inf)
    cap = L.cap_band
    for k, w in enumerate(L.windows):
        bottom = cap + w["length"]
        a0, a1, b1 = w["s0"] - w["ramp"], w["s1"] + w["ramp"], bottom + w["ramp"]
        hit = live[(s1[live] > a0) & (s0[live] < a1) & (q1[live] > cap) & (q0[live] < b1)]
        m = hit[code[hit] == 0]
        if m.size:  # the frame less the window's outer rectangle
            cov[m] -= part(m, a0, a1, cap, b1)
        m = hit[(code[hit] == 1) & (wk[hit] == k)]
        if m.size:
            cov[m] = part(m, w["s0"], w["s1"], max(cap, w["hole"]), bottom)
        m = hit[(code[hit] == 2) & (wk[hit] == k)]
        if m.size:  # the outer rectangle less the window's column
            cov[m] = part(m, a0, a1, cap, b1) - part(m, w["s0"], w["s1"], cap, bottom)
    return cov


def _cover(
    obj: Objects, group: np.ndarray, so: np.ndarray, qo: np.ndarray, L: Any, R: Any,
    top: float, slab: tuple[float, float, float, float], how: int,
) -> np.ndarray:  # fmt: skip
    """Coverage of the pixels at slab points (so, qo) (n, a, b) by objects ``group`` of a
    band whose top lies ``top`` below the top surface (ellipses: ``how`` 0 along the rim's
    normal, 1 as a thin strip, 2 on 4 x 4 samples of each pixel, 8 x 8 under 2 pixels)."""
    sh = (-1, 1, 1)
    s_c = obj.s[group].reshape(sh)
    q_c = L.cap_band + top + obj.z[group].reshape(sh)
    hs, hz = obj.hs[group].reshape(sh), obj.hz[group].reshape(sh)
    if obj.shape == "rect":  # clipped to the slab: what lies past it is not there
        s_lo, s_hi, q_lo, q_hi = slab
        axes = _pixel_axes(R, L)
        z0 = np.maximum(q_c - hz, q_lo) - qo
        z1 = np.minimum(q_c + hz, q_hi) - qo
        a0, a1 = np.maximum(s_c - hs, s_lo), np.minimum(s_c + hs, s_hi)
        cov = _rect_slices(a0 - so, a1 - so, z0, z1, axes, R.p)
        if obj.seam is not None:
            e = obj.seam[group].reshape(sh)
            if np.any(e > 0.0):
                e0, e1 = np.maximum(s_c - e, s_lo), np.minimum(s_c + e, s_hi)
                cov = cov - _rect_slices(e0 - so, e1 - so, z0, z1, axes, R.p) * (e > 0)
        return np.clip(cov, 0.0, 1.0)
    ang = obj.ang[group].reshape(sh) if obj.ang is not None else np.zeros(sh)
    ca, sa = np.cos(ang), np.sin(ang)
    ds, dq = so - s_c, qo - q_c
    u = ds * ca + dq * sa
    v = -ds * sa + dq * ca
    if obj.shape == "strip":  # a turned rectangle: the product of its two axes' filters
        au, bu = _axis_widths(R, L, ang)
        av, bv = _axis_widths(R, L, ang + 0.5 * math.pi)
        fu = _trap_cdf_arr(hs - u, au, bu) - _trap_cdf_arr(-hs - u, au, bu)
        fv = _trap_cdf_arr(hz - v, av, bv) - _trap_cdf_arr(-hz - v, av, bv)
        return np.clip(fu * fv, 0.0, 1.0)
    if how == 2:  # a few pixels across: k x k samples of each pixel (8 under 2 pixels)
        cs, cq, rs, rq = _pixel_axes(R, L)
        k = 8 if float(np.min(np.minimum(hs, hz))) < 2.0 * R.p else 4
        sub = ((np.arange(k) + 0.5) / k - 0.5) * R.p
        acc = np.zeros(np.broadcast(u, v).shape)
        for da in sub:
            for db in sub:
                ds_, dq_ = da * cs + db * rs, da * cq + db * rq  # the sample in the slab frame
                uu = u + ds_ * ca + dq_ * sa
                vv = v - ds_ * sa + dq_ * ca
                acc += (uu / hs) ** 2 + (vv / hz) ** 2 < 1.0
        return acc / (k * k)
    if how == 1:  # thinner than a pixel: its mean thickness over the pixel's span, across it
        major_s = hs >= hz  # the major axis along ang, else across it
        x_maj = np.where(major_s, u, v)
        x_min = np.where(major_s, v, u)
        big, small_ = np.maximum(hs, hz), np.minimum(hs, hz)
        a_min, b_min = _axis_widths(R, L, np.where(major_s, ang + 0.5 * math.pi, ang))
        p = R.p
        mean_half = 0.5 * (ellipse_area_below(x_maj + 0.5 * p, big, small_)
                           - ellipse_area_below(x_maj - 0.5 * p, big, small_)) / p  # fmt: skip
        cov = (_trap_cdf_arr(mean_half - x_min, a_min, b_min)
               - _trap_cdf_arr(-mean_half - x_min, a_min, b_min))  # fmt: skip
        return np.clip(cov, 0.0, 1.0)
    rho = np.sqrt((u / hs) ** 2 + (v / hz) ** 2)
    cov = (rho < 1.0).astype(np.float64)
    # within a pixel of the rim (in units of the radius): the trapezoid along the normal
    m = 0.75 * R.p / np.minimum(hs, hz)
    rim = (rho > 1.0 - m) & (rho < 1.0 + 2.0 * m)
    if not np.any(rim):
        return cov
    shape = rho.shape
    u, v, rho = u[rim], v[rim], rho[rim]
    hs_, hz_ = np.broadcast_to(hs, shape)[rim], np.broadcast_to(hz, shape)[rim]
    ca_, sa_ = np.broadcast_to(ca, shape)[rim], np.broadcast_to(sa, shape)[rim]
    gu, gv = u / (hs_ * hs_), v / (hz_ * hz_)
    gn = np.hypot(gu, gv)
    with np.errstate(divide="ignore", invalid="ignore"):
        dist = np.where(gn > 0.0, (1.0 - rho) * rho / gn, np.minimum(hs_, hz_))
        nu = np.where(gn > 0.0, gu / gn, 1.0)
        nv = np.where(gn > 0.0, gv / gn, 0.0)
    # the normal in the slab frame, then on the view's pixel axes
    n_s = nu * ca_ - nv * sa_
    n_q = nu * sa_ + nv * ca_
    sv, qv, *_ = L.slab()
    wx = n_s * sv[0] + n_q * qv[0]
    wy = n_s * sv[1] + n_q * qv[1]
    pa = np.abs(wx * R.ucol[0] + wy * R.ucol[1]) * R.p
    pb = np.abs(wx * R.urow[0] + wy * R.urow[1]) * R.p
    cov[rim] = _trap_cdf_arr(dist, np.maximum(np.maximum(pa, pb), 1e-30), np.minimum(pa, pb))
    return cov


# ---------------------------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------------------------


def _groups_of(L: Any, s: np.ndarray, q: np.ndarray) -> np.ndarray:
    """The window (index) a slab point lies in, -1 for the rest of the lamella."""
    out = np.full(np.shape(s), -1, dtype=np.int64)
    for k, w in enumerate(L.windows):
        inside = (s > w["s0"]) & (s < w["s1"]) & (q >= L.cap_band) & (q < L.cap_band + w["length"])
        inside &= q >= w["hole"]
        out[inside] = k
    return out


def instances(c: _Ctx) -> None:
    """Defer the layered lamella's instances (module docstring): call after the lamella's
    own instances, so parents come first."""
    R, L = c.R, c.L
    st = L.stack
    ls = R.s.layered
    bands = st.bands
    nb = len(bands)
    nw = len(L.windows)
    w = R.w
    p = R.p
    lid = int(w.ids("lamella", L.index)[0])
    extra = {"dz_um": L.dz / 1e-6} if L.dz > 0.0 else {}
    n_rows = c.rows.size
    thick = np.array([b.thick for b in bands])
    labelled = thick >= _INSTANCE_PX * p  # inf for the substrate
    resolved = thick >= ls.interface_min_px * p
    window_ids = {k: int(i) for k, i in enumerate(w.ids("window", L.index, np.arange(nw)))}
    for wid in window_ids.values():
        R.parent_of.setdefault(wid, lid)
    layer_ids = w.ids("layer", L.index, np.arange(nb)[:, None], np.arange(nw + 1)[None, :])

    def layer_id(b: int, grp: int) -> int:
        iid = int(layer_ids[b, grp + 1])
        R.parent_of.setdefault(iid, window_ids.get(grp, lid))
        return iid

    def grouped(inst: np.ndarray, row: np.ndarray, wt: np.ndarray, by_pixel: bool = False,
                pieces: bool = False):  # fmt: skip
        """(instance key, view pixels, weights) per key, the rows that share a pixel merged:
        within a group (layers, interfaces), or all of them (``by_pixel``: features, which
        are one instance whatever region they cross). ``pieces``: several entries of a key
        may hold one row (a crack's segments, one label, meet in a pixel): those are merged
        too (not once per pixel)."""
        if by_pixel:
            d = c.shared[row]
            if pieces and row.size:
                key = inst.astype(np.int64) * n_rows + c.first_of[row]
                _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
                d = d | (cnt[inv] > 1)
        else:
            row = c.lrow[row]
            d = c.dirty[row]
        if np.any(d):
            key = inst[d].astype(np.int64) * n_rows + (c.first_of[row[d]] if by_pixel else row[d])
            uk, inv = np.unique(key, return_inverse=True)
            inst = np.concatenate([inst[~d], uk // n_rows])
            row = np.concatenate([row[~d], uk % n_rows])
            wt = np.concatenate([wt[~d], np.bincount(inv, wt[d])])
        order, keys, cuts = _segments(inst)
        for key, a_, b_ in zip(keys, cuts[:-1], cuts[1:], strict=True):
            sel = order[a_:b_]
            yield int(key), c.flat[c.rows[row[sel]]], wt[sel]

    prow, pband, pcov = c.prow, c.pband, c.pcov
    # layers: per band per group (each window, the rest of the lamella)
    sel = np.flatnonzero((pcov > 1e-9) & labelled[pband])
    if sel.size:
        inst = pband[sel] * (nw + 1) + (c.group[prow[sel]] + 1)
        for key, pix, wt in grouped(inst, prow[sel], c.ck[prow[sel]] * pcov[sel]):
            b, g1 = divmod(key, nw + 1)
            band = bands[b]
            attrs = {
                "phase": band.phase, "material": band.label_material, "index": int(b),
                "thickness_nm": _nm(band.thick), "crystalline": int(band.crystal is not None),
                "kind": band.kind, "name": band.name, "archetype": st.archetype,
                "depth_nm": band.top / _NM, "region": "window" if g1 > 0 else "lamella",
                "roi": int(band.roi), **_plain(band.attrs), **extra,
            }  # fmt: skip
            if band.lines is not None:
                attrs.update(line_phase=next(iter(band.lines.fill), ""),
                             **_plain(band.lines.attrs))  # fmt: skip
            iid = layer_id(int(b), int(g1) - 1)
            R._defer(iid, R.parent_of[iid], "layer", attrs, pix, wt)
    # interfaces: a strip above (+) and below (-), where both bands it divides are resolved
    # (and differ), from the deposit's (row, interface) pairs
    a_q, b_q = c.pq
    differ = np.array([True] + [not (bands[k].matrix == bands[k - 1].matrix
                                     and bands[k].lines is None and bands[k - 1].lines is None)
                                for k in range(1, nb)])  # fmt: skip
    show = resolved[1:] & resolved[:-1] & differ[1:]
    m = np.flatnonzero(show[c.pair_iface - 1]) if c.pair_iface.size else np.zeros(0, np.int64)
    if m.size:
        rr, jj, x0, f0 = c.pair_row[m], c.pair_iface[m], c.pair_x[m], c.pair_f[m]
        var = c.blur[jj - 1]
        wt = c.ck[rr] * ((f0 - _step(x0 - p, a_q, b_q, var)) - (_step(x0 + p, a_q, b_q, var) - f0))
        keep = np.abs(wt) > 1e-6
        rr, jj, wt = rr[keep], jj[keep], wt[keep]
        ids_all = w.ids("interface", L.index, np.arange(nb)[:, None], np.arange(nw + 1)[None, :])
        for key, pix, ww in grouped(jj * (nw + 1) + c.group[rr] + 1, rr, wt):
            j, g1 = divmod(key, nw + 1)
            band, above = bands[j], bands[j - 1]
            iid = int(ids_all[j, g1])
            # a sibling of the layers it divides (its ring then holds both), its strips
            # balanced so its template sums to 0: its contrast is the step, whatever the level
            parent = window_ids.get(g1 - 1, lid)
            up, dn = float(ww[ww > 0.0].sum()), float(-ww[ww < 0.0].sum())
            if up > 0.0 and dn > 0.0:
                ww = np.where(ww < 0.0, ww * (up / dn), ww)
            R.parent_of[iid] = parent
            rough = band.rough.rms / _NM if band.rough is not None else 0.0
            attrs = {"upper": above.label_material, "lower": band.label_material,
                     "upper_phase": above.phase, "lower_phase": band.phase,
                     "depth_nm": band.top / _NM, "rough_nm": rough, "roi": int(band.roi),
                     "geometry": "line", "archetype": st.archetype, "index": j, **extra}
            R._defer(iid, parent, "interface", attrs, pix, ww)
    # lines cut across, a pixel wide or more
    for b, band in enumerate(bands):
        ln = band.lines
        if (ln is None or ln.along or not ln.cls or ln.width < _INSTANCE_PX * p
                or not labelled[b]):  # fmt: skip
            continue
        sel = np.flatnonzero((pband == b) & (pcov > 1e-9))
        if sel.size == 0:
            continue
        rs = prow[sel]
        k0 = np.floor((c.s[rs] - ln.offset) / ln.pitch + 0.5).astype(np.int64)
        ks, ws, rr_ = [], [], []
        for dk in (-1, 0, 1):
            kk = k0 + dk
            centre = ln.offset + kk * ln.pitch
            cov = (_trap_cdf(centre + 0.5 * ln.width - c.s[rs], *c.ps)
                   - _trap_cdf(centre - 0.5 * ln.width - c.s[rs], *c.ps))  # fmt: skip
            m = cov > 1e-6
            ks.append(kk[m])
            ws.append((c.ck[rs] * pcov[sel] * cov)[m])
            rr_.append(rs[m])
        kk, wt, rr = np.concatenate(ks), np.concatenate(ws), np.concatenate(rr_)
        if kk.size == 0:
            continue
        kmin = int(kk.min())
        local = kk - kmin
        mass = np.bincount(local, wt)
        if np.count_nonzero(mass) > _MAX_BOXED_INSTANCES:  # the heaviest, as boxed features
            top = np.argsort(-mass, kind="stable")[:_MAX_BOXED_INSTANCES]
            m = np.isin(local, top)
            local, wt, rr = local[m], wt[m], rr[m]
        uk = np.flatnonzero(mass > 0.0)
        ids = w.ids("line", L.index, b, uk + kmin)
        q_mid = L.cap_band + band.top + 0.5 * band.thick
        grp = _groups_of(L, ln.offset + (uk + kmin) * ln.pitch, np.full(uk.size, q_mid))
        at = {int(k_): n_ for n_, k_ in enumerate(uk)}
        for key, pix, ww in grouped(local, rr, wt, by_pixel=True):
            n_ = at[key]
            iid = int(ids[n_])
            parent = layer_id(b, int(grp[n_]))
            R.parent_of[iid] = parent
            attrs = {**_plain(ln.attrs), "index": int(key + kmin), "archetype": st.archetype,
                     "height_nm": band.thick / _NM, **extra}  # fmt: skip
            R._defer(iid, parent, ln.cls, attrs, pix, ww)
    # lines cut along: one stripe per (tag or band) and group, where the column holds them
    stripes: dict[tuple[str, int], list[Any]] = {}
    for b, band in enumerate(bands):
        ln = band.lines
        if ln is None or not ln.along or not ln.cls or not labelled[b]:
            continue
        sel = np.flatnonzero((pband == b) & (pcov > 1e-9) & (c.pshare > 1e-6))
        if sel.size == 0:
            continue
        tag = ln.tag or f"band{b}"
        for g1, pix, ww in grouped(c.group[prow[sel]] + 1, prow[sel],
                                   c.ck[prow[sel]] * pcov[sel]):  # fmt: skip
            key_s = (tag, int(g1))
            if key_s not in stripes:
                iid = int(w.ids("stripe", L.index, _tag_code(tag), int(g1))[0])
                parent = layer_id(b, int(g1) - 1)
                attrs = {**_plain(ln.attrs), "along": 1, "archetype": st.archetype, **extra}
                stripes[key_s] = [iid, parent, ln.cls, attrs, [], []]
            stripes[key_s][4].append(pix)
            stripes[key_s][5].append(ww)
    # objects a pixel across, one instance per (tag, label slot) over every batch, only
    # where the slab holds them (their pieces: the chord's overlap > 0)
    found: dict[int, list[Any]] = {}
    obj_iid: dict[tuple[str, int], int] = {}
    for b, o_i, o, idx, _ in c.objects:
        obj = bands[b].objects[o_i]
        if not obj.cls:
            continue
        lab_all = obj.label_slot if obj.label_slot is not None else obj.slot
        big = 2.0 * np.minimum(obj.hs[o], obj.hz[o]) >= _INSTANCE_PX * p
        if obj.shape == "strip":  # a crack: its width, whatever its segments' lengths
            big = 2.0 * obj.hz[o] >= _INSTANCE_PX * p
        live = big & (c.cov[idx] > 0.0)
        o_, idx_ = o[live], idx[live]
        if o_.size == 0:
            continue
        lab = lab_all[o_]
        r_ = prow[c.pp[idx_]]
        wt = np.minimum(c.cov[idx_], 1.0) * c.ck[r_]
        present = np.bincount(lab, minlength=int(lab.max()) + 1) > 0
        ul = np.flatnonzero(present)
        lab_i = (np.cumsum(present) - 1)[lab]
        mass = np.bincount(lab_i, wt)
        if ul.size > _MAX_BOXED_INSTANCES:  # the largest, as boxed features
            top = np.argsort(-mass, kind="stable")[:_MAX_BOXED_INSTANCES]
            m = np.isin(lab_i, top)
            o_, lab_i, wt, r_ = o_[m], lab_i[m], wt[m], r_[m]
        ids = w.ids("object", L.index, _tag_code(obj.tag), ul)
        first = np.full(ul.size, -1, dtype=np.int64)
        first[lab_i[::-1]] = o_[::-1]  # an object of each label (its attributes, position)
        grp = _groups_of(L, obj.s[first], L.cap_band + bands[b].top + obj.z[first])
        for li, pix, ww in grouped(lab_i, r_, wt, by_pixel=True,
                                   pieces=obj.label_slot is not None):  # fmt: skip
            oo = int(first[li])
            iid = int(ids[li])
            obj_iid[(obj.tag, int(ul[li]))] = iid
            if iid in found:  # the same object in another band (a contact)
                found[iid][4].append(pix)
                found[iid][5].append(ww)
                continue
            if obj.parent >= 0 and obj.parent_slot is not None:
                host = bands[b].objects[obj.parent]
                host_lab = (host.label_slot if host.label_slot is not None else host.slot)
                parent = obj_iid.get((host.tag, int(host_lab[obj.parent_slot[oo]])),
                                     layer_id(b, int(grp[li])))  # fmt: skip
            else:
                parent = layer_id(b, int(grp[li]))
            attrs = dict(obj.attrs(oo)) if obj.attrs is not None else {}
            attrs.update(archetype=st.archetype, **extra)
            if obj.shape != "strip":
                attrs.update(width_nm=2.0 * float(obj.hs[oo]) / _NM,
                             height_nm=2.0 * float(obj.hz[oo]) / _NM)  # fmt: skip
            else:
                attrs.update(width_nm=2.0 * float(obj.hz[oo]) / _NM)
            found[iid] = [iid, parent, obj.cls, attrs, [pix], [ww]]
    for iid, parent, cls, attrs, pix_l, wt_l in list(stripes.values()) + list(found.values()):
        pix = np.concatenate(pix_l)
        wts = np.concatenate(wt_l)
        if len(pix_l) > 1:
            pix, inv = np.unique(pix, return_inverse=True)
            wts = np.bincount(inv, wts)
        R.parent_of[iid] = parent
        R._defer(iid, parent, cls, attrs, pix, wts)


def _tag_code(tag: str) -> int:
    h = 0
    for ch in tag.encode():
        h = (h * 131 + ch) % (1 << 31)
    return h


def _nm(v: float) -> float:
    return v / _NM if math.isfinite(v) else -1.0


def _plain(d: dict[str, Any]) -> dict[str, Any]:
    return {k: (float(v) if isinstance(v, (np.floating, float)) else
                int(v) if isinstance(v, (np.integer, int)) else str(v)) for k, v in d.items()}


__all__ = ["STACK_KINDS", "along_share", "attach", "deposit", "ellipse_area_below",
           "instances", "lamella_attrs", "periodic_cover"]  # fmt: skip
