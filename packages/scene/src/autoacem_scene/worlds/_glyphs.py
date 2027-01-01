"""A small stroke font for the letters, numerals and symbols on TEM grids (grid catalogue).

Finder and index grids carry letters, numbers and symbols cut through their bars and
rims or standing as metal in their squares; orientation marks are flags, stars,
diamonds and rings. This module draws them as exact areas, so a glyph keeps its mass
at every pixel size and a view of it agrees with any other view.

A glyph is defined on a centreline box 6 units wide and 10 tall (y up) as strokes:

- ``L x,y x,y ...``: a polyline, each segment a rectangle of the stroke's width with
  square caps (half a stroke beyond each end);
- ``A cx,cy,rx,ry,a0,a1[,n]``: an elliptical arc from angle a0 to a1 (degrees), drawn as
  annular-sector quads (n of them, or 4 per 90 degrees) between the ellipses half a
  stroke inside and outside it;
- ``F x,y x,y ...``: a filled convex polygon (symbols).

Every piece is convex. Pieces overlap where strokes meet, so the glyph is their union,
computed exactly by inclusion-exclusion over the pieces' intersections (convex
clipping, once per glyph and stroke width; ``glyph``): a list of convex polygons with
signs whose signed coverage is 1 inside the glyph and 0 outside, everywhere. A view
deposits them with the exact area rasteriser of ``_grids`` (``raster``'s cover/area
accumulation), so a letter 2 px tall keeps the area of its strokes, not the sum of
their overlapping rectangles. (``raster.line_mass`` would deposit a stroke exactly
too, but it cuts a stroke into width / (p / 4) parallel copies, which costs ~40
copies a segment at LM 320x; the polygon form costs one pass over the outline.)

API (all lengths in font units unless noted):

- ``CHARS``: the characters and symbol names the font draws (A-Z, 0-9, ``-``, ``.``
  and the symbols ``{diamond}``, ``{triangle}``, ``{square}``, ``{dot}``, ``{ring}``,
  ``{star}``, ``{star4}``, ``{cross}``, ``{flag}``, ``{arrow}``, ``{mu}``, ``{logo}``,
  ``{bowtie}``, ``{hexagon}``, ``{pointer}``, and the outlines ``{osquare}``,
  ``{otriangle}``, ``{otriangle_down}``, ``{odiamond}`` and the ticked ring ``{tring}``;
  "0" is narrower than "O").
- ``tokens(text)`` -> list of characters and ``{symbol}`` names.
- ``glyph(char, stroke, stencil=False)`` -> ``Glyph``: the signed convex polygons (each
  (k, 2), CCW when its sign is +1), the union's area and centroid, and the ink box;
  ``stroke`` is the stroke width as a fraction of the centreline height (10 units).
  ``stencil`` takes the character's bridges out of it (``_BRIDGES``): a glyph cut
  through metal then leaves no metal island in its counters.
- ``layout(text, stroke)`` -> per token (char, x offset) and the ink box of the
  string, centred on (0, 0); the advance is 8 units a character (6 wide + 2 apart).
- ``string_loops(text, height_m, stroke, x, y, angle)`` -> signed world polygons of a
  string whose ink is ``height_m`` tall, centred at (x, y), its baseline turned by
  ``angle`` (radians, counter-clockwise).

Smooth strokes (finder; all off at the defaults, so every glyph is as
before): ``glyph(..., seg90=, corner=, variant=)`` draws arcs with ``seg90`` segments per 90
degrees (the default 4 leaves corners ~21 degrees apart, a sag of ~1 % of the radius: plain at
low magnification, facets in a STEM view of a 40 um character), rounds the strokes' outer
corners (the square caps of ``L`` strokes and the ends of arcs) to ``corner`` font units (an
arc's end segments grow to hold the rounding), and draws a character as ``_VARIANTS[variant]``
gives it (``"smooth"``: a "3" whose middle arm reaches left past the bowls' junction rather
than ending flat on it). The union stays exact: every piece is still convex.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

#: Centreline box of one character (font units) and the advance between characters.
BOX_W = 6.0
BOX_H = 10.0
ADVANCE = 8.0
#: Segments per 90 degrees of an arc.
_ARC_SEG_90 = 4
#: Chords per quarter turn of a rounded corner (``corner``): a 1 um rounding sags < 0.02 um.
_CORNER_SEG = 4
#: Intersections smaller than this (font units^2) are rounding, not area.
_AREA_EPS = 1e-9
#: Inclusion-exclusion stops at intersections of this many pieces (none of the font's reach it).
_MAX_ORDER = 6

# The strokes of each character (see the module docstring).
_FONT: dict[str, str] = {
    "A": "L 0,0 3,10 6,0; L 1.3,3.6 4.7,3.6",
    "B": "L 0,0 0,10 3.8,10; A 3.8,7.5,2,2.5,90,-90; L 3.8,5 0,5; L 0,5 4,5; "
    "A 4,2.5,2,2.5,90,-90; L 4,0 0,0",
    "C": "A 3,5,3,5,40,320",
    "D": "L 0,0 0,10 2.6,10; A 2.6,5,3.4,5,90,-90; L 2.6,0 0,0",
    "E": "L 6,10 0,10 0,0 6,0; L 0,5 4.4,5",
    "F": "L 6,10 0,10 0,0; L 0,5 4.4,5",
    "G": "A 3,5,3,5,45,360; L 6,5 6,0; L 6,5 3.4,5",
    "H": "L 0,0 0,10; L 6,0 6,10; L 0,5 6,5",
    "I": "L 3,0 3,10; L 1,10 5,10; L 1,0 5,0",
    "J": "L 1.5,10 6,10; L 6,10 6,3; A 3,3,3,3,0,-180",
    "K": "L 0,0 0,10; L 6,10 0,3.6; L 2.2,6.2 6,0",
    "L": "L 0,10 0,0 6,0",
    "M": "L 0,0 0,10 3,4 6,10 6,0",
    "N": "L 0,0 0,10 6,0 6,10",
    "O": "A 3,5,3,5,0,360",
    "P": "L 0,0 0,10 3.8,10; A 3.8,7.25,2.2,2.75,90,-90; L 3.8,4.5 0,4.5",
    "Q": "A 3,5,3,5,0,360; L 3.6,3 6,0",
    "R": "L 0,0 0,10 3.8,10; A 3.8,7.25,2.2,2.75,90,-90; L 3.8,4.5 0,4.5; L 3,4.5 6,0",
    "S": "A 3,7.5,3,2.5,15,270; A 3,2.5,3,2.5,90,-165",
    "T": "L 0,10 6,10; L 3,10 3,0",
    "U": "L 0,10 0,3; A 3,3,3,3,180,360; L 6,3 6,10",
    "V": "L 0,10 3,0 6,10",
    "W": "L 0,10 1.5,0 3,6 4.5,0 6,10",
    "X": "L 0,0 6,10; L 0,10 6,0",
    "Y": "L 0,10 3,5 6,10; L 3,5 3,0",
    "Z": "L 0,10 6,10 0,0 6,0",
    "0": "A 3,5,2.4,5,0,360",
    "1": "L 0.8,7.8 3,10 3,0; L 0.8,0 5.2,0",
    "2": "A 3,7,3,3,165,-15; L 5.9,6.2 0,0 6,0",
    "3": "A 3,7.5,2.8,2.5,150,-90; A 3,2.5,3,2.5,90,-150",
    "4": "L 4.5,0 4.5,10 0,3 6,3",
    "5": "L 6,10 0.6,10 0.2,5.6; A 3,3.2,3,3.2,125,-150",
    "6": "A 3,3,3,3,0,360; L 0.1,3.8 1.6,7.8 4.4,10",
    "7": "L 0,10 6,10 2,0",
    "8": "A 3,7.6,2.5,2.4,0,360; A 3,2.6,3,2.6,0,360",
    "9": "A 3,7,3,3,0,360; L 5.9,6.2 4.4,2.2 1.6,0",
    "-": "L 1,5 5,5",
    ".": "F 2.2,0 3.8,0 3.8,1.6 2.2,1.6",
    "{diamond}": "F 3,0 6,5 3,10 0,5",
    "{triangle}": "F 0,0.6 6,0.6 3,9.4",
    "{pointer}": "F 0,0 6,0 3,10",
    "{square}": "F 0,2 6,2 6,8 0,8",
    "{dot}": "D 3,5,5",
    "{ring}": "A 3,5,4.3,4.3,0,360",
    "{star}": "S 3,5,5,2",
    "{star4}": "F 2,3 4,3 4,7 2,7; F 2,7 4,7 3,10; F 2,3 3,0 4,3; F 0,5 2,3 2,7; F 4,3 6,5 4,7",
    "{cross}": "L 3,0 3,10; L 0,5 6,5",
    "{flag}": "L 1,0 1,10; F 1,10 6,8 1,6",
    "{arrow}": "L 3,0 3,6; F 0,6 6,6 3,10",
    "{mu}": "L 0,-2 0,7; A 2.6,3,2.6,3,180,360; L 5.2,3 5.2,7",
    "{logo}": "A 3,5,3,3,0,360; L 3,3 3,7; L 1,5 5,5",
    "{bowtie}": "F 0,2 3,5 0,8; F 6,2 6,8 3,5",
    "{hexagon}": "A 3,5,3,3.4,30,390,6",
    "{osquare}": "L 0.5,2 5.5,2 5.5,8 0.5,8 0.5,2",
    "{otriangle}": "L 0,1 6,1 3,9.4 0,1",
    "{otriangle_down}": "L 0,9 6,9 3,0.6 0,9",
    "{odiamond}": "L 3,0 6,5 3,10 0,5 3,0",
    "{tring}": "A 3,5,4.3,4.3,0,360; L 6.973,6.646 8.174,7.143; L 4.646,8.973 5.143,10.174; "
    "L 1.354,8.973 0.857,10.174; L -0.973,6.646 -2.174,7.143; L -0.973,3.354 -2.174,2.857; "
    "L 1.354,1.027 0.857,-0.174; L 4.646,1.027 5.143,-0.174; L 6.973,3.354 8.174,2.857",
}

CHARS: tuple[str, ...] = tuple(_FONT)

#: Font variants (``glyph(..., variant=)``): characters drawn otherwise in a variant.
_VARIANTS: dict[str, dict[str, str]] = {
    # electroformed metal codes (finder): the "3"'s bowls meet in a short
    # middle arm reaching left, not in a flat end on the junction
    "smooth": {"3": "A 3,7.5,2.8,2.5,150,-90; A 3,2.5,3,2.5,90,-150; L 3,5 2.5,5"},
}

#: Stencil bridges (font units, x0, y0, x1, y1): where a glyph cut through metal would
#: leave a metal island (the counters of A, B, D, O, ...), metal bridges cross its strokes
#: and tie the island to the metal round the glyph, as a stencil font's gaps do.
_BRIDGES: dict[str, tuple[tuple[float, float, float, float], ...]] = {
    "A": ((2.5, 2.4, 3.5, 4.8),),
    "B": ((-1.2, 7.0, 1.2, 8.0), (-1.2, 2.0, 1.2, 3.0)),
    "D": ((-1.2, 4.5, 1.2, 5.5),),
    "O": ((2.5, 8.6, 3.5, 11.0), (2.5, -1.0, 3.5, 1.4)),
    "Q": ((2.5, 8.6, 3.5, 11.0), (2.5, -1.0, 3.5, 1.4)),
    "P": ((-1.2, 6.75, 1.2, 7.75),),
    "R": ((-1.2, 6.75, 1.2, 7.75),),
    "0": ((2.5, 8.6, 3.5, 11.0), (2.5, -1.0, 3.5, 1.4)),
    "4": ((3.3, 4.5, 5.7, 5.5),),
    "6": ((4.6, 2.5, 7.2, 3.5),),
    "8": ((4.2, 7.1, 6.8, 8.1), (4.6, 2.1, 7.2, 3.1)),
    "9": ((-1.2, 6.5, 1.4, 7.5),),
    "{ring}": ((2.5, 8.1, 3.5, 10.6), (2.5, -0.6, 3.5, 1.9)),
    "{tring}": ((2.5, 8.1, 3.5, 10.6), (2.5, -0.6, 3.5, 1.9)),
    # the logo's cross meets its ring: a bridge in each quadrant, across the ring
    "{logo}": ((4.37, 6.37, 5.87, 7.87), (0.13, 6.37, 1.63, 7.87), (0.13, 2.13, 1.63, 3.63),
               (4.37, 2.13, 5.87, 3.63)),
    "{osquare}": ((2.5, 7.0, 3.5, 9.0),),
    "{odiamond}": ((2.5, 8.4, 3.5, 11.0),),
    "{otriangle}": ((2.5, -0.2, 3.5, 2.2),),
    "{otriangle_down}": ((2.5, 7.8, 3.5, 10.2),),
}


def tokens(text: str) -> list[str]:
    """The characters of ``text``, with ``{name}`` symbols as one token each."""
    out: list[str] = []
    k = 0
    while k < len(text):
        if text[k] == "{":
            e = text.find("}", k)
            if e < 0:
                raise ValueError(f"unclosed symbol name in {text!r}")
            out.append(text[k : e + 1])
            k = e + 1
        else:
            out.append(text[k])
            k += 1
    return out


def check_text(text: str) -> str | None:
    """Why ``text`` cannot be drawn (a character the font lacks), or None."""
    try:
        toks = tokens(text)
    except ValueError as e:
        return str(e)
    missing = sorted({t for t in toks if t != " " and t not in _FONT})
    return f"the grid font has no {missing}; it draws {', '.join(CHARS)}" if missing else None


# ---------------------------------------------------------------------------------------------
# pieces
# ---------------------------------------------------------------------------------------------


def _ccw(p: np.ndarray) -> np.ndarray:
    return p if _area(p) >= 0.0 else p[::-1].copy()


def _area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _nums(s: str) -> list[float]:
    return [float(v) for v in s.replace(",", " ").split()]


def _segment(a: tuple[float, float], b: tuple[float, float], s: float) -> np.ndarray | None:
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = math.hypot(dx, dy)
    if n == 0.0:
        return None
    tx, ty = dx / n * s / 2, dy / n * s / 2
    nx, ny = -ty, tx
    return np.array(
        [
            (a[0] - tx - nx, a[1] - ty - ny),
            (b[0] + tx - nx, b[1] + ty - ny),
            (b[0] + tx + nx, b[1] + ty + ny),
            (a[0] - tx + nx, a[1] - ty + ny),
        ]
    )


def _arc(
    cx: float, cy: float, rx: float, ry: float, a0: float, a1: float, *rest: float,
    seg90: int = _ARC_SEG_90, corner: float = 0.0,
) -> list:
    """Annular-sector quads (convex) of an elliptical arc stroke; ``rest``: [segments,]
    stroke width (the stroke always comes last); ``seg90`` segments per 90 degrees, and with
    ``corner`` its two ends' outer corners rounded (the end segments made long enough)."""
    s = rest[-1]
    n = int(rest[0]) if len(rest) == 2 else max(2, math.ceil(abs(a1 - a0) / 90.0 * seg90))
    h = s / 2
    open_ = abs(a1 - a0) < 360.0 - 1e-9
    if corner > 0.0 and open_ and len(rest) == 1:
        # each end segment long enough for its inner edge to hold the rounding
        ri = max(min(rx, ry) - h, 1e-6)
        span = math.degrees(2.0 * math.asin(min(1.0, 1.1 * corner / ri)))
        step = abs(a1 - a0) / n
        if span > step and abs(a1 - a0) > 2.0 * span:
            sg = 1.0 if a1 > a0 else -1.0
            inner = abs(a1 - a0) - 2.0 * span
            k = max(1, math.ceil(inner / 90.0 * seg90))
            ang = [a0, *(a0 + sg * (span + inner * j / k) for j in range(k + 1)), a1]
            th = np.radians(np.array(ang))
            n = th.size - 1
        else:
            th = np.radians(np.linspace(a0, a1, n + 1))
    else:
        th = np.radians(np.linspace(a0, a1, n + 1))
    ox, oy = cx + (rx + h) * np.cos(th), cy + (ry + h) * np.sin(th)
    ix, iy = cx + max(rx - h, 0.0) * np.cos(th), cy + max(ry - h, 0.0) * np.sin(th)
    out = []
    for k in range(n):
        q = np.array([(ix[k], iy[k]), (ox[k], oy[k]), (ox[k + 1], oy[k + 1]), (ix[k + 1], iy[k + 1])])
        if abs(_area(q)) > _AREA_EPS:
            if corner > 0.0 and open_ and k in (0, n - 1):
                # the end's two corners: vertices 0, 1 (start) or 2, 3 (end) of the quad
                ends = ((0, 1) if k == 0 else ()) + ((2, 3) if k == n - 1 else ())
                flip = _area(q) < 0.0
                qq = q[::-1].copy() if flip else q
                idx = tuple(3 - e for e in ends) if flip else ends
                out.append(_round(qq, idx, corner))
            else:
                out.append(_ccw(q))
    return out


def _round(poly: np.ndarray, corners: tuple[int, ...], r: float) -> np.ndarray:
    """Convex polygon ``poly`` (CCW) with the vertices ``corners`` rounded to radius ``r``
    (less where an adjacent edge is short: a rounding takes at most half an edge), each by
    ``_CORNER_SEG`` chords per quarter turn; it stays convex."""
    if r <= 0.0 or not corners:
        return poly
    m = len(poly)
    out: list[tuple[float, float]] = []
    for k in range(m):
        p = poly[k]
        if k not in corners:
            out.append((float(p[0]), float(p[1])))
            continue
        a, b = poly[k - 1], poly[(k + 1) % m]
        la, lb = float(np.hypot(*(a - p))), float(np.hypot(*(b - p)))
        u1, u2 = (a - p) / la, (b - p) / lb
        th = math.acos(max(-1.0, min(1.0, float(u1 @ u2))))  # the interior angle
        if th <= 1e-6 or th >= math.pi - 1e-6:
            out.append((float(p[0]), float(p[1])))
            continue
        d = min(r / math.tan(th / 2), 0.5 * min(la, lb))
        rr = d * math.tan(th / 2)
        bis = (u1 + u2) / float(np.hypot(*(u1 + u2)))
        c = p + bis * (rr / math.sin(th / 2))
        t1, t2 = p + u1 * d, p + u2 * d
        a1 = math.atan2(t1[1] - c[1], t1[0] - c[0])
        a2 = math.atan2(t2[1] - c[1], t2[0] - c[0])
        sweep = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi  # the short way round
        n = max(1, math.ceil(abs(sweep) / (math.pi / 2) * _CORNER_SEG))
        for j in range(n + 1):
            ang = a1 + sweep * j / n
            out.append((float(c[0] + rr * math.cos(ang)), float(c[1] + rr * math.sin(ang))))
    return np.array(out)


def _star(cx: float, cy: float, r: float, ri: float) -> list:
    """A five-pointed star as its inner pentagon and five disjoint point triangles."""
    out = []
    ang = [math.pi / 2 + k * 2 * math.pi / 5 for k in range(5)]
    inner = [
        (cx + ri * math.cos(a + math.pi / 5), cy + ri * math.sin(a + math.pi / 5)) for a in ang
    ]
    out.append(_ccw(np.array(inner)))
    for k, a in enumerate(ang):
        tip = (cx + r * math.cos(a), cy + r * math.sin(a))
        out.append(_ccw(np.array([inner[k - 1], tip, inner[k]])))
    return out


def _disc(cx: float, cy: float, r: float, n: int = 24) -> list:
    th = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    return [np.stack([cx + r * np.cos(th), cy + r * np.sin(th)], axis=1)]


def _pieces(
    char: str, s: float, seg90: int = _ARC_SEG_90, corner: float = 0.0, variant: str = ""
) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for part in _VARIANTS.get(variant, {}).get(char, _FONT[char]).split(";"):
        part = part.strip()
        op, args = part[0], part[1:].strip()
        if op == "L":
            pts = [tuple(_nums(p)) for p in args.split()]
            for a, b in itertools.pairwise(pts):
                q = _segment(a, b, s)  # type: ignore[arg-type]
                if q is not None:
                    out.append(_round(_ccw(q), (0, 1, 2, 3), corner) if corner > 0 else _ccw(q))
        elif op == "A":
            out.extend(_arc(*_nums(args), s, seg90=seg90, corner=corner))
        elif op == "F":
            out.append(_ccw(np.array([_nums(p) for p in args.split()])))
        elif op == "S":
            out.extend(_star(*_nums(args)))
        elif op == "D":
            out.extend(_disc(*_nums(args)))
        else:  # pragma: no cover - a font typo
            raise ValueError(f"bad stroke {part!r} in glyph {char!r}")
    return out


# ---------------------------------------------------------------------------------------------
# the exact union: inclusion-exclusion over convex intersections
# ---------------------------------------------------------------------------------------------


def _clip(poly: np.ndarray, by: np.ndarray) -> np.ndarray | None:
    """Sutherland-Hodgman: ``poly`` clipped to the convex CCW polygon ``by``."""
    out = [tuple(p) for p in poly]
    m = len(by)
    for k in range(m):
        ax, ay = by[k]
        bx, by_ = by[(k + 1) % m]
        ex, ey = bx - ax, by_ - ay
        if not out:
            return None
        src, out = out, []
        for q in range(len(src)):
            px, py = src[q]
            nx_, ny_ = src[(q + 1) % len(src)]
            dp = ex * (py - ay) - ey * (px - ax)
            dn = ex * (ny_ - ay) - ey * (nx_ - ax)
            if dp >= 0.0:
                out.append((px, py))
            if (dp >= 0.0) != (dn >= 0.0):
                t = dp / (dp - dn)
                out.append((px + t * (nx_ - px), py + t * (ny_ - py)))
    if len(out) < 3:
        return None
    p = np.array(out)
    return p if _area(p) > _AREA_EPS else None


def _union(pieces: list[np.ndarray]) -> list[tuple[np.ndarray, int]]:
    """Signed convex polygons whose signed indicator sum is the union's indicator."""
    n = len(pieces)
    box = np.array([[p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()] for p in pieces])
    out: list[tuple[np.ndarray, int]] = []
    for k in range(n):
        _grow(out, pieces, box, (k,), pieces[k], 1)
    return out


def _grow(out: list[tuple[np.ndarray, int]], pieces: list[np.ndarray], box: np.ndarray,
          members: tuple[int, ...], poly: np.ndarray, sign: int) -> None:  # fmt: skip
    """``_union``'s step: ``poly`` (the overlap of ``members``) with ``sign``, then its
    overlaps with each later piece, signs flipped. A function of its own, not a closure that
    calls itself: that is a reference cycle, left for the collector at every new glyph."""
    out.append((poly, sign))
    if len(members) >= _MAX_ORDER:
        raise ValueError("glyph pieces overlap too deeply for the font's inclusion-exclusion")
    b = (poly[:, 0].min(), poly[:, 1].min(), poly[:, 0].max(), poly[:, 1].max())
    for k in range(members[-1] + 1, len(pieces)):
        if box[k, 0] > b[2] or box[k, 2] < b[0] or box[k, 1] > b[3] or box[k, 3] < b[1]:
            continue
        q = _clip(poly, pieces[k])
        if q is not None:
            _grow(out, pieces, box, (*members, k), q, -sign)


@dataclass(frozen=True)
class Glyph:
    """One character as signed convex polygons (font units; see the module docstring)."""

    polys: tuple[np.ndarray, ...]
    signs: tuple[int, ...]
    area: float
    centroid: tuple[float, float]
    #: Ink box (x0, y0, x1, y1).
    box: tuple[float, float, float, float]


@lru_cache(maxsize=1024)
def glyph(
    char: str, stroke: float, stencil: bool = False, seg90: int = _ARC_SEG_90,
    corner: float = 0.0, variant: str = "",
) -> Glyph:
    """The exact union of ``char``'s strokes at ``stroke`` x 10 units wide (cached); with
    ``stencil``, less its bridges (each bridge's intersection with every signed term of
    the union is a convex polygon of the opposite sign, so the result stays exact);
    ``seg90``, ``corner`` (font units, at most half a stroke) and ``variant``: the smooth
    strokes of the module docstring."""
    if char not in _FONT:
        raise ValueError(f"the grid font has no {char!r}")
    if variant and variant not in _VARIANTS:
        raise ValueError(f"the grid font has no variant {variant!r}; it has {sorted(_VARIANTS)}")
    s = stroke * BOX_H
    terms = _union(_pieces(char, s, int(seg90), min(float(corner), 0.5 * s), variant))
    if stencil and char in _BRIDGES:
        cut: list[tuple[np.ndarray, int]] = []
        for x0, y0, x1, y1 in _BRIDGES[char]:
            box = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], dtype=np.float64)
            for p, sg in terms:
                q = _clip(p, box)
                if q is not None:
                    cut.append((q, -sg))
        terms = terms + cut
    polys = tuple(p if sg > 0 else p[::-1].copy() for p, sg in terms)
    signs = tuple(sg for _, sg in terms)
    area = 0.0
    mx = my = 0.0
    for p, sg in terms:
        a = _area(p)
        c = p.mean(axis=0) if len(p) < 3 else _poly_centroid(p)
        area += sg * a
        mx += sg * a * c[0]
        my += sg * a * c[1]
    pts = np.concatenate([p for p, _ in terms])
    box = (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()),
           float(pts[:, 1].max()))  # fmt: skip
    return Glyph(polys, signs, area, (mx / area, my / area), box)


def _poly_centroid(p: np.ndarray) -> tuple[float, float]:
    x, y = p[:, 0], p[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    a = cr.sum() / 2.0
    return float(((x + x1) * cr).sum() / (6 * a)), float(((y + y1) * cr).sum() / (6 * a))


# ---------------------------------------------------------------------------------------------
# strings
# ---------------------------------------------------------------------------------------------


def has_bridges(char: str) -> bool:
    """Whether ``char`` has stencil bridges."""
    return char in _BRIDGES


def layout(text: str, stroke: float) -> tuple[list[tuple[str, float]], tuple[float, ...]]:
    """Tokens of ``text`` with their x offsets, centred on (0, 0), and the ink box."""
    toks = tokens(text)
    if not toks:
        return [], (0.0, 0.0, 0.0, 0.0)
    s = stroke * BOX_H
    width = (len(toks) - 1) * ADVANCE + BOX_W
    x0 = -width / 2
    out = [(t, x0 + k * ADVANCE) for k, t in enumerate(toks)]
    y0 = -BOX_H / 2
    lo = min((glyph(t, stroke).box[1] for t, _ in out if t != " "), default=-s / 2)
    hi = max((glyph(t, stroke).box[3] for t, _ in out if t != " "), default=BOX_H + s / 2)
    return [(t, x) for t, x in out], (x0 - s / 2, y0 + lo, -x0 + s / 2, y0 + hi)


def scale_for(height_m: float, stroke: float) -> float:
    """Metres per font unit for a string whose centreline box plus a stroke is ``height_m``."""
    return height_m / (BOX_H * (1.0 + stroke))


def string_loops(
    text: str, height_m: float, stroke: float, x: float, y: float, angle: float,
    seg90: int = _ARC_SEG_90, corner_m: float = 0.0, variant: str = "",
) -> list[np.ndarray]:
    """Signed world polygons (CCW +, CW -) of ``text``, ink ``height_m`` tall, centred at
    (x, y), its baseline turned by ``angle`` radians; ``seg90``, ``corner_m`` (metres) and
    ``variant``: the smooth strokes of the module docstring."""
    k = scale_for(height_m, stroke)
    c, s_ = math.cos(angle), math.sin(angle)
    out = []
    toks, _ = layout(text, stroke)
    for t, ox in toks:
        if t == " ":
            continue
        g = glyph(t, stroke, False, seg90, round(corner_m / k, 12), variant)
        for p in g.polys:
            u = (p[:, 0] + ox) * k
            v = (p[:, 1] - BOX_H / 2) * k
            out.append(np.stack([x + c * u - s_ * v, y + s_ * u + c * v], axis=1))
    return out


def string_area(text: str, stroke: float, stencil: bool = False) -> float:
    """The ink area of ``text`` in font units^2 (its glyphs' exact unions)."""
    return sum(glyph(t, stroke, stencil).area for t in tokens(text) if t != " ")


__all__ = [
    "ADVANCE",
    "BOX_H",
    "BOX_W",
    "CHARS",
    "Glyph",
    "check_text",
    "glyph",
    "has_bridges",
    "layout",
    "scale_for",
    "string_area",
    "string_loops",
    "tokens",
]
