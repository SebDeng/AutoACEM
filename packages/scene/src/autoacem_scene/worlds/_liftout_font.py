"""A small stroke font, and the union of convex polygons, for the lettering of lift-out grids.

Lift-out grids carry post letters (A-J), post numbers (1-8), grid
numerals and marks cut through their 25-100 um sheet, or engraved into it.
This module turns a string into the polygons the carrier is cut by, with NumPy only:

- ``GLYPHS``: each glyph a few strokes (polylines) in a cell whose cap height is 1 (baseline
  0; lowercase x-height 0.62, descenders to -0.32), drawn as the bold sans-serif block
  letters common on such grids. ``GLYPH_WIDTH`` is each glyph's stroke-centre width.
- ``text_strokes(text, ...)``: the strokes of a line of text centred at a point, in metres.
- ``stroke_quads(strokes, stroke_m)``: the convex pieces of the strokes at their width: each
  segment a quadrilateral with butt ends, each vertex an octagon (a round join or cap) a
  little wider than the stroke, so the pieces overlap at every joint and a letter is the
  union of its pieces.
- ``union_boundary(polys)``: the boundary of a union of convex polygons as segments (each
  polygon's edges less the parts strictly inside another): the edges a carrier's wedge is
  drawn along. A quad's own edges inside a neighbour are no edge of the letter, and drawing
  them would put a rim of metal inside the cut.
- ``offset_convex(poly, delta)``: a convex polygon grown by ``delta`` (a label's reach).
- ``glyph_cut(strokes, stroke_m, counters, bridge_m)``: one glyph cut through a sheet, with
  its counters (the holes of "A", "B", "o", "4", "8") as ``COUNTERS`` says: ``fill`` (cut
  away with the letter: a solid hole, as most letters and
  numerals are made), ``bridge`` (kept, held by a stencil bridge ``bridge_m`` wide across the
  stroke above each counter, or below it where another stroke blocks that) or
  ``island`` (kept as a floating island: a sheet cannot hold one, but a drawing can).
  ``boundary_loops`` chains a union's boundary into closed loops (outer ones counter-
  clockwise, counters clockwise) and ``triangulate`` cuts a counter into triangles.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Sequence

import numpy as np

Stroke = tuple[tuple[float, float], ...]


def _arc(cx: float, cy: float, rx: float, ry: float, a0: float, a1: float, n: int) -> Stroke:
    """Points on an elliptical arc from angle a0 to a1 (degrees, counter-clockwise)."""
    t = np.radians(np.linspace(a0, a1, n + 1))
    return tuple((float(cx + rx * math.cos(v)), float(cy + ry * math.sin(v))) for v in t)


def _bowl(x0: float, x1: float, y0: float, y1: float) -> Stroke:
    """A closed oval (a lowercase bowl, an O) in the box, as a polyline back to its start."""
    pts = _arc(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (x1 - x0), 0.5 * (y1 - y0), 0, 360, 14)
    return pts


#: Strokes per glyph (cap height 1). Arcs are a few chords: a letter is 0.1-0.25 mm tall and
#: drawn at 1-7 um per pixel, where a chord's sagitta (under 2 % of the height) is sub-pixel.
GLYPHS: dict[str, tuple[Stroke, ...]] = {
    "A": (((0.0, 0.0), (0.31, 1.0), (0.62, 0.0)), ((0.13, 0.38), (0.49, 0.38))),
    "B": (((0.0, 0.0), (0.0, 1.0)),
          ((0.0, 1.0), (0.4, 1.0), (0.54, 0.88), (0.54, 0.64), (0.4, 0.53), (0.0, 0.53)),
          ((0.4, 0.53), (0.6, 0.41), (0.6, 0.13), (0.45, 0.0), (0.0, 0.0))),
    "C": (_arc(0.31, 0.5, 0.31, 0.5, 40, 320, 9),),
    "D": (((0.0, 0.0), (0.0, 1.0)),
          ((0.0, 1.0), (0.32, 1.0), (0.6, 0.76), (0.6, 0.24), (0.32, 0.0), (0.0, 0.0))),
    "E": (((0.56, 1.0), (0.0, 1.0), (0.0, 0.0), (0.56, 0.0)), ((0.0, 0.52), (0.46, 0.52))),
    "F": (((0.56, 1.0), (0.0, 1.0), (0.0, 0.0)), ((0.0, 0.52), (0.46, 0.52))),
    "G": (_arc(0.31, 0.5, 0.31, 0.5, 40, 320, 9) + ((0.62, 0.42), (0.36, 0.42)),),
    "H": (((0.0, 0.0), (0.0, 1.0)), ((0.6, 0.0), (0.6, 1.0)), ((0.0, 0.52), (0.6, 0.52))),
    "I": (((0.0, 0.0), (0.0, 1.0)),),
    "J": (((0.52, 1.0), (0.52, 0.22), (0.38, 0.0), (0.14, 0.0), (0.0, 0.18)),),
    "O": (_bowl(0.0, 0.66, 0.0, 1.0),),
    "0": (_bowl(0.0, 0.6, 0.0, 1.0),),
    "1": (((0.06, 0.8), (0.28, 1.0), (0.28, 0.0)),),
    "2": (((0.0, 0.8), (0.14, 1.0), (0.44, 1.0), (0.6, 0.82), (0.6, 0.62), (0.0, 0.0),
           (0.62, 0.0)),),
    "3": (((0.0, 0.88), (0.15, 1.0), (0.44, 1.0), (0.58, 0.86), (0.58, 0.66), (0.44, 0.53),
           (0.2, 0.53)),
          ((0.44, 0.53), (0.6, 0.4), (0.6, 0.14), (0.45, 0.0), (0.14, 0.0), (0.0, 0.12))),
    "4": (((0.46, 0.0), (0.46, 1.0), (0.0, 0.32), (0.64, 0.32)),),
    "5": (((0.58, 1.0), (0.06, 1.0), (0.02, 0.56), (0.4, 0.6), (0.6, 0.42), (0.6, 0.15),
           (0.45, 0.0), (0.14, 0.0), (0.0, 0.12)),),
    "6": (((0.56, 0.94), (0.42, 1.0), (0.16, 1.0), (0.0, 0.76), (0.0, 0.2), (0.16, 0.0),
           (0.45, 0.0), (0.6, 0.16), (0.6, 0.4), (0.45, 0.56), (0.15, 0.56), (0.0, 0.4)),),
    "7": (((0.0, 1.0), (0.6, 1.0), (0.2, 0.0)),),
    "8": (((0.3, 0.54), (0.08, 0.64), (0.05, 0.86), (0.18, 1.0), (0.42, 1.0), (0.55, 0.86),
           (0.52, 0.64), (0.3, 0.54)),
          ((0.3, 0.54), (0.6, 0.4), (0.6, 0.13), (0.45, 0.0), (0.15, 0.0), (0.0, 0.13),
           (0.0, 0.4), (0.3, 0.54))),
    "9": (((0.04, 0.06), (0.18, 0.0), (0.44, 0.0), (0.6, 0.24), (0.6, 0.8), (0.44, 1.0),
           (0.16, 1.0), (0.0, 0.84), (0.0, 0.6), (0.15, 0.44), (0.45, 0.44), (0.6, 0.6)),),
    "a": (((0.5, 0.62), (0.5, 0.0)), _bowl(0.0, 0.5, 0.0, 0.62)),
    "b": (((0.0, 1.0), (0.0, 0.0)), _bowl(0.0, 0.5, 0.0, 0.62)),
    "e": (((0.0, 0.31), (0.5, 0.31), (0.5, 0.45), (0.35, 0.62), (0.15, 0.62), (0.0, 0.45),
           (0.0, 0.17), (0.15, 0.0), (0.35, 0.0), (0.5, 0.1)),),
    "g": (((0.5, 0.62), (0.5, -0.16), (0.35, -0.32), (0.08, -0.32)), _bowl(0.0, 0.5, 0.0, 0.62)),
    "i": (((0.0, 0.0), (0.0, 0.62)), ((0.0, 0.9), (0.0, 0.95))),
    "m": (((0.0, 0.0), (0.0, 0.62)),
          ((0.0, 0.44), (0.12, 0.62), (0.25, 0.62), (0.32, 0.5), (0.32, 0.0)),
          ((0.32, 0.5), (0.4, 0.62), (0.53, 0.62), (0.64, 0.48), (0.64, 0.0))),
    "n": (((0.0, 0.0), (0.0, 0.62)),
          ((0.0, 0.44), (0.15, 0.62), (0.35, 0.62), (0.5, 0.48), (0.5, 0.0))),
    "o": (_bowl(0.0, 0.52, 0.0, 0.62),),
    "p": (((0.0, 0.62), (0.0, -0.32)), _bowl(0.0, 0.5, 0.0, 0.62)),
    "r": (((0.0, 0.0), (0.0, 0.62)), ((0.0, 0.4), (0.15, 0.58), (0.36, 0.62))),
}  # fmt: skip
#: Each glyph's width between its outermost stroke centres (the advance adds the spacing).
GLYPH_WIDTH: dict[str, float] = {
    ch: float(max(x for s in st for x, _ in s) - min(x for s in st for x, _ in s))
    for ch, st in GLYPHS.items()
}
#: A space advances by this share of the height (plus the spacing).
_SPACE = 0.4


def text_problem(text: str) -> str | None:
    """Why ``text`` cannot be drawn (a glyph the font lacks), or None."""
    missing = sorted({c for c in text if c != " " and c not in GLYPHS})
    return f"no glyph for {missing}; the font has {''.join(sorted(GLYPHS))}" if missing else None


def text_strokes(
    text: str,
    x_m: float,
    y_m: float,
    height_m: float,
    stroke_m: float,
    width_scale: float = 1.0,
    spacing: float = 0.3,
) -> list[list[np.ndarray]]:
    """The strokes of each character of ``text`` (one list per character, spaces empty), in
    world metres: the line centred on (x_m, y_m), cap height ``height_m``, widths scaled by
    ``width_scale``, glyphs ``spacing`` x height apart (between the stroke edges)."""
    sx = height_m * width_scale
    advances = []
    for ch in text:
        w = _SPACE if ch == " " else GLYPH_WIDTH[ch]
        advances.append(w * sx)
    gap = spacing * height_m + stroke_m
    total = sum(advances) + gap * max(len(text) - 1, 0)
    x = x_m - 0.5 * total
    base = y_m - 0.5 * height_m
    out: list[list[np.ndarray]] = []
    for ch, adv in zip(text, advances, strict=True):
        strokes = []
        if ch != " ":
            x0 = min(px for s in GLYPHS[ch] for px, _ in s)
            for s in GLYPHS[ch]:
                a = np.array(s, dtype=np.float64)
                strokes.append(np.stack([x + (a[:, 0] - x0) * sx, base + a[:, 1] * height_m], -1))
        out.append(strokes)
        x += adv + gap
    return out


#: A join or cap is an octagon whose inscribed radius is this much over half the stroke, so
#: it covers the ends of the segments it joins strictly (their union then has no edge there).
_JOIN_SIDES = 8
_JOIN_SLACK = 1.02
#: How far a stroke's pieces reach from its centre line, over half its width (an octagon's
#: corner): every point of the pieces lies within this many half widths of the line.
JOIN_REACH = _JOIN_SLACK / math.cos(math.pi / _JOIN_SIDES)


def stroke_segments(strokes: Iterable[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The centre lines of strokes as segments: starts (k, 2) and ends (k, 2) (a single
    point is a segment of length 0)."""
    a, b = [], []
    for s in strokes:
        pts = np.asarray(s, dtype=np.float64).reshape(-1, 2)
        if pts.shape[0] == 1:
            pts = np.concatenate([pts, pts])
        a.append(pts[:-1])
        b.append(pts[1:])
    if not a:
        return np.zeros((0, 2)), np.zeros((0, 2))
    return np.concatenate(a), np.concatenate(b)


def stroke_quads(strokes: Iterable[np.ndarray], stroke_m: float, grow_m: float = 0.0) -> list:
    """The convex pieces of strokes of width ``stroke_m``, grown by ``grow_m`` on every side:
    each segment a counter-clockwise quad with butt ends, each vertex an octagon (a round
    join, and a round cap at a stroke's ends; a single point is one octagon)."""
    h = 0.5 * stroke_m + grow_m
    r = _JOIN_SLACK * h / math.cos(math.pi / _JOIN_SIDES)
    a = (np.arange(_JOIN_SIDES) + 0.5) * 2.0 * math.pi / _JOIN_SIDES
    octo = np.stack([np.cos(a), np.sin(a)], -1) * r
    out = []
    for s in strokes:
        pts = np.asarray(s, dtype=np.float64).reshape(-1, 2)
        keep = np.concatenate([[True], np.hypot(*np.diff(pts, axis=0).T) > 0.0])
        pts = pts[keep]
        closed = pts.shape[0] > 2 and bool(np.all(pts[0] == pts[-1]))
        for p, q in itertools.pairwise(pts):
            d = (q - p) / float(np.hypot(*(q - p)))
            n = np.array([-d[1], d[0]])
            out.append(np.array([p + n * h, p - n * h, q - n * h, q + n * h]))
        for v in pts[:-1] if closed else pts:
            out.append(v + octo)
    return out


def _planes(poly: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Outward unit normals (m, 2) and offsets (m,) of a CCW convex polygon: inside n.x < c."""
    e = np.roll(poly, -1, axis=0) - poly
    ln = np.hypot(e[:, 0], e[:, 1])
    ok = ln > 0.0
    n = np.stack([e[ok, 1], -e[ok, 0]], -1) / ln[ok, None]
    return n, np.sum(n * poly[ok], axis=1)


def union_boundary(polys: Sequence[np.ndarray], eps_m: float = 1e-12) -> list[np.ndarray]:
    """The boundary of the union of convex CCW polygons, as segments (2, 2): every edge less
    the parts strictly inside another polygon (Cyrus-Beck clipping, each edge against the
    polygons whose boxes meet its own). Exact for overlapping polygons; an edge lying
    exactly on another's edge is kept by both (avoided by design: a stroke's joins overlap
    its segments' ends)."""
    polys = [np.asarray(p, dtype=np.float64) for p in polys]
    planes = [_planes(p) for p in polys]
    lo_b = np.array([p.min(axis=0) for p in polys]).reshape(-1, 2)
    hi_b = np.array([p.max(axis=0) for p in polys]).reshape(-1, 2)
    out: list[np.ndarray] = []
    for i, poly in enumerate(polys):
        a = poly
        d = np.roll(poly, -1, axis=0) - poly
        meet = np.flatnonzero(np.all(lo_b <= hi_b[i], axis=1) & np.all(hi_b >= lo_b[i], axis=1))
        cuts: list[np.ndarray] = []  # (edges, 2) covered [lo, hi] per other polygon
        for j in meet:
            if j == i:
                continue
            n, c = planes[j]
            na = a @ n.T  # (edges, planes)
            nd = d @ n.T
            lim = c[None, :] - eps_m - na
            # an edge parallel to a plane is inside it everywhere or nowhere (lim > 0)
            par = np.abs(nd) <= 1e-12 * np.hypot(d[:, 0], d[:, 1])[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.where(par, 0.0, lim / np.where(par, 1.0, nd))
            lo = np.max(np.where((nd < 0.0) & ~par, t, 0.0), axis=1, initial=0.0)
            hi = np.min(np.where((nd > 0.0) & ~par, t, 1.0), axis=1, initial=1.0)
            dead = np.any(par & (lim <= 0.0), axis=1)
            lo = np.where(dead, 1.0, np.maximum(lo, 0.0))
            hi = np.where(dead, 0.0, np.minimum(hi, 1.0))
            cuts.append(np.stack([lo, hi], -1))
        for e in range(poly.shape[0]):
            if float(np.hypot(*d[e])) <= 0.0:
                continue
            spans = sorted((float(c[e, 0]), float(c[e, 1])) for c in cuts if c[e, 0] < c[e, 1])
            t0 = 0.0
            for lo, hi in spans:
                if lo > t0:
                    out.append(np.array([a[e] + t0 * d[e], a[e] + lo * d[e]]))
                t0 = max(t0, hi)
            if t0 < 1.0:
                out.append(np.array([a[e] + t0 * d[e], a[e] + d[e]]))
    return [s for s in out if float(np.hypot(*(s[1] - s[0]))) > 1e-15]


def offset_convex(poly: np.ndarray, delta: float) -> np.ndarray:
    """A convex CCW polygon with every edge moved out by ``delta`` (vertices where the moved
    edges meet; a near-straight vertex keeps its own normal offset)."""
    poly = np.asarray(poly, dtype=np.float64)
    if delta == 0.0:
        return poly.copy()
    step = np.hypot(*(np.roll(poly, -1, axis=0) - poly).T)
    poly = poly[step > 0.0]  # no zero-length edges
    n, c = _planes(poly)
    c = c + delta
    n2, c2 = np.roll(n, -1, axis=0), np.roll(c, -1)
    det = n[:, 0] * n2[:, 1] - n[:, 1] * n2[:, 0]
    out = np.empty((n.shape[0], 2))
    ok = np.abs(det) > 1e-9
    out[ok, 0] = (c[ok] * n2[ok, 1] - c2[ok] * n[ok, 1]) / det[ok]
    out[ok, 1] = (n[ok, 0] * c2[ok] - n2[ok, 0] * c[ok]) / det[ok]
    # vertex k joins edge k and edge k + 1 (poly[k + 1]); between (nearly) parallel edges it
    # is that vertex pushed out along the edge's normal
    nxt = np.roll(poly, -1, axis=0)
    out[~ok] = nxt[~ok] + delta * n[~ok]
    return out


def ellipse(cx: float, cy: float, rx: float, ry: float, angle_rad: float = 0.0, n: int = 24):
    """A CCW polygon (n, 2) inscribed in an ellipse, area-matched (radii scaled so the
    polygon's area is the ellipse's)."""
    k = math.sqrt(2.0 * math.pi / (n * math.sin(2.0 * math.pi / n)))
    t = 2.0 * math.pi * np.arange(n) / n
    x, y = k * rx * np.cos(t), k * ry * np.sin(t)
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.stack([cx + c * x - s * y, cy + s * x + c * y], -1)


#: What a cut glyph's counters become (module docstring).
COUNTERS = ("fill", "bridge", "island")


def _shoelace(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def boundary_loops(segs: Sequence[np.ndarray], tol: float) -> list[np.ndarray]:
    """The boundary segments of a union (``union_boundary``) chained into closed loops,
    each an (n, 2) polygon (its first point not repeated) with collinear and repeated
    points dropped: an outer boundary counter-clockwise (positive area), a counter
    clockwise. A segment's end meets the next one's start within ``tol``."""
    if not segs:
        return []
    s = np.asarray(segs, dtype=np.float64).reshape(-1, 2, 2)
    a, b = s[:, 0], s[:, 1]
    gap = np.hypot(b[:, None, 0] - a[None, :, 0], b[:, None, 1] - a[None, :, 1])
    nxt = np.argmin(gap, axis=1)
    if float(gap[np.arange(nxt.size), nxt].max()) > tol:
        raise ValueError("union boundary is not closed")
    seen = np.zeros(nxt.size, dtype=bool)
    loops = []
    for i0 in range(nxt.size):
        if seen[i0]:
            continue
        idx, i = [], i0
        while not seen[i]:
            seen[i] = True
            idx.append(i)
            i = int(nxt[i])
        pts = a[idx]
        loops.append(_simplify(pts, tol))
    return [p for p in loops if p.shape[0] >= 3]


def _simplify(pts: np.ndarray, tol: float) -> np.ndarray:
    """A closed polyline without repeated points and with collinear points dropped."""
    changed = True
    while changed and pts.shape[0] >= 3:
        changed = False
        prev, nxt = np.roll(pts, 1, axis=0), np.roll(pts, -1, axis=0)
        d1, d2 = pts - prev, nxt - pts
        cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        ln = np.hypot(*d1.T) * np.hypot(*d2.T)
        drop = (np.hypot(*d1.T) <= tol) | (np.abs(cross) <= 1e-9 * np.maximum(ln, 1e-300))
        if np.any(drop):
            k = int(np.flatnonzero(drop)[0])  # one at a time: neighbours change
            pts = np.delete(pts, k, axis=0)
            changed = True
    return pts


def triangulate(poly: np.ndarray) -> list[np.ndarray]:
    """A simple CCW polygon cut into CCW triangles (ear clipping; a polygon with no ear
    left, which only rounding can make, is finished as a fan)."""
    pts = np.asarray(poly, dtype=np.float64)
    idx = list(range(pts.shape[0]))
    out: list[np.ndarray] = []
    scale = float(np.ptp(pts, axis=0).max()) or 1.0
    eps = 1e-12 * scale * scale
    while len(idx) > 3:
        n = len(idx)
        for k in range(n):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % n]
            p0, p1, p2 = pts[i0], pts[i1], pts[i2]
            cross = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
            if cross <= eps:
                continue  # a reflex (or straight) corner is no ear
            others = pts[[j for j in idx if j not in (i0, i1, i2)]]
            if others.size:
                c0 = _side(p0, p1, others)
                c1 = _side(p1, p2, others)
                c2 = _side(p2, p0, others)
                if np.any((c0 > -eps) & (c1 > -eps) & (c2 > -eps)):
                    continue  # another corner lies in it
            out.append(np.array([p0, p1, p2]))
            del idx[k]
            break
        else:  # no ear: rounding; a fan of what is left
            out += [np.array([pts[idx[0]], pts[idx[j]], pts[idx[j + 1]]])
                    for j in range(1, len(idx) - 1)]  # fmt: skip
            return out
    out.append(pts[idx])
    return out


def _side(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> np.ndarray:
    return (b[0] - a[0]) * (p[:, 1] - a[1]) - (b[1] - a[1]) * (p[:, 0] - a[0])


def _clip(poly: np.ndarray, n: tuple[float, float], c: float) -> np.ndarray:
    """A convex polygon clipped to the half plane n . x <= c (Sutherland-Hodgman)."""
    v = poly @ np.asarray(n, dtype=np.float64) - c
    out = []
    k = poly.shape[0]
    for i in range(k):
        j = (i + 1) % k
        if v[i] <= 0.0:
            out.append(poly[i])
        if (v[i] < 0.0 < v[j]) or (v[j] < 0.0 < v[i]):
            t = v[i] / (v[i] - v[j])
            out.append(poly[i] + t * (poly[j] - poly[i]))
    return np.array(out).reshape(-1, 2)


def _minus_box(poly: np.ndarray, box: tuple[float, float, float, float]) -> list[np.ndarray]:
    """A convex polygon less an axis-aligned box, as up to four convex parts (beside,
    below and above the box)."""
    x0, y0, x1, y1 = box
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    if hi[0] <= x0 or lo[0] >= x1 or hi[1] <= y0 or lo[1] >= y1:
        return [poly]
    mid = _clip(_clip(poly, (-1.0, 0.0), -x0), (1.0, 0.0), x1)
    parts = [_clip(poly, (1.0, 0.0), x0), _clip(poly, (-1.0, 0.0), -x1),
             _clip(mid, (0.0, 1.0), y0), _clip(mid, (0.0, -1.0), -y1)]  # fmt: skip
    return [q for q in parts if q.shape[0] >= 3 and abs(_shoelace(q)) > 0.0]


def _spans(a: np.ndarray, b: np.ndarray, polys: Sequence[np.ndarray],
           eps: float) -> list[tuple[float, float]]:  # fmt: skip
    """The parameter intervals of segment a -> b strictly inside each convex CCW polygon,
    merged."""
    d = b - a
    ln = float(np.hypot(*d))
    out = []
    for poly in polys:
        n, c = _planes(poly)
        na, nd = n @ a, n @ d
        lim = c - eps - na
        par = np.abs(nd) <= 1e-12 * ln
        if np.any(par & (lim <= 0.0)):
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            t = lim / np.where(par, 1.0, nd)
        lo = float(np.max(t[(nd < 0.0) & ~par], initial=0.0))
        hi = float(np.min(t[(nd > 0.0) & ~par], initial=1.0))
        if max(lo, 0.0) < min(hi, 1.0):
            out.append((max(lo, 0.0), min(hi, 1.0)))
    out.sort()
    merged: list[tuple[float, float]] = []
    for lo, hi in out:
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def clip_segments(segs: Sequence[np.ndarray], polys: Sequence[np.ndarray], inside: bool,
                  eps_m: float = 1e-12) -> list[np.ndarray]:  # fmt: skip
    """The parts of segments (2, 2) strictly inside the union of convex CCW polygons
    (``inside``), or the parts outside it."""
    out = []
    for seg in segs:
        a, b = np.asarray(seg[0], dtype=np.float64), np.asarray(seg[1], dtype=np.float64)
        spans = _spans(a, b, polys, eps_m) if polys else []
        if inside:
            keep = spans
        else:
            keep, t0 = [], 0.0
            for lo, hi in spans:
                if lo > t0:
                    keep.append((t0, lo))
                t0 = max(t0, hi)
            if t0 < 1.0:
                keep.append((t0, 1.0))
        d = b - a
        out += [np.array([a + lo * d, a + hi * d]) for lo, hi in keep if hi > lo]
    return [s for s in out if float(np.hypot(*(s[1] - s[0]))) > 1e-15]


def _cover(pieces: list[np.ndarray], x: float) -> list[tuple[float, float]]:
    """The intervals of y where the vertical line at x lies in the union of the pieces."""
    spans = []
    for p in pieces:
        if not (p[:, 0].min() < x < p[:, 0].max()):
            continue
        ys = []
        for i in range(p.shape[0]):
            a, b = p[i], p[(i + 1) % p.shape[0]]
            if (a[0] - x) * (b[0] - x) <= 0.0 and a[0] != b[0]:
                ys.append(a[1] + (x - a[0]) / (b[0] - a[0]) * (b[1] - a[1]))
        if len(ys) >= 2:
            spans.append((min(ys), max(ys)))
    spans.sort()
    out: list[tuple[float, float]] = []
    for a, b in spans:
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _bridges(pieces: list[np.ndarray], holes: list[np.ndarray], stroke_m: float,
             bridge_m: float) -> list[tuple[float, float, float, float]]:  # fmt: skip
    """A stencil bridge per counter: a band ``bridge_m`` wide, up from the middle of the
    counter's top through the cut above it and half a stroke beyond (short of any further
    cut), so the counter's metal stays joined to the sheet."""
    out = []
    for hole in holes:
        top = float(hole[:, 1].max())
        near = hole[:, 1] >= top - 1e-3 * stroke_m
        x = float(hole[near, 0].mean())
        spans = _cover(pieces, x)
        above = [s for s in spans if s[1] > top + 1e-6 * stroke_m]
        if not above:
            continue
        exit_y = above[0][1]
        stop = exit_y + 0.5 * stroke_m
        if len(above) > 1:
            stop = min(stop, 0.5 * (exit_y + above[1][0]))
        out.append((x - 0.5 * bridge_m, top - 0.5 * stroke_m, x + 0.5 * bridge_m, stop))
    return out


def glyph_cut(
    strokes: list[np.ndarray], stroke_m: float, counters: str = "fill", bridge_m: float = 0.0
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """One glyph cut through a sheet: (strokes -- bridged ones cut --, convex pieces of the
    strokes, triangles of the filled counters, the cut's boundary as segments). The cut is
    the union of the pieces and the triangles; its boundary is that union's (a filled
    counter's loop is no edge)."""
    if counters not in COUNTERS:
        raise ValueError(f"counters must be one of {COUNTERS}")
    tol = 1e-4 * stroke_m
    pieces = [_ccw_poly(q) for q in stroke_quads(strokes, stroke_m)]
    edges = union_boundary(pieces)
    if counters == "island":
        return list(strokes), pieces, [], edges
    loops = boundary_loops(edges, tol)
    holes = [p for p in loops if _shoelace(p) < 0.0]
    if not holes:
        return list(strokes), pieces, [], edges
    if counters == "bridge":
        boxes = _bridges(pieces, holes, stroke_m, bridge_m)
        rects = [np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) for x0, y0, x1, y1 in boxes]
        edges = clip_segments(edges, rects, inside=False)
        for i, r in enumerate(rects):  # a band's sides within the cut, clockwise (cut left)
            ring = [np.array([r[k], r[k - 1]]) for k in range(4)]
            ring = clip_segments(ring, pieces, inside=True)
            edges += clip_segments(ring, rects[:i] + rects[i + 1:], inside=False)
        for box in boxes:
            pieces = [q for p in pieces for q in _minus_box(p, box)]
        return list(strokes), pieces, [], edges
    fill = [t for h in holes for t in triangulate(h[::-1])]
    outer = [p for p in loops if _shoelace(p) > 0.0]
    edges = [np.array([p[i], p[(i + 1) % p.shape[0]]]) for p in outer for i in range(p.shape[0])]
    return list(strokes), pieces, fill, edges


def _ccw_poly(poly: np.ndarray) -> np.ndarray:
    poly = np.asarray(poly, dtype=np.float64)
    return poly if _shoelace(poly) >= 0.0 else poly[::-1].copy()


def regular_polygon(
    cx: float, cy: float, size: float, sides: int, angle_rad: float = 0.0, aspect: float = 1.0
) -> np.ndarray:
    """A CCW regular polygon of circumradius ``size`` / 2 (a triangle points along +y at
    angle 0; a square has its sides along the axes at 0), stretched along y by ``aspect``."""
    start = math.pi / 2 if sides % 2 else math.pi / sides
    t = start + 2.0 * math.pi * np.arange(sides) / sides
    x, y = 0.5 * size * np.cos(t), 0.5 * size * aspect * np.sin(t)
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.stack([cx + c * x - s * y, cy + s * x + c * y], -1)


__all__ = [
    "COUNTERS",
    "GLYPHS",
    "GLYPH_WIDTH",
    "JOIN_REACH",
    "boundary_loops",
    "clip_segments",
    "ellipse",
    "glyph_cut",
    "offset_convex",
    "regular_polygon",
    "stroke_quads",
    "stroke_segments",
    "text_problem",
    "text_strokes",
    "triangulate",
    "union_boundary",
]
