"""Finder layouts: where a finder carrier's blocks and index glyphs lie, and the labels they
give a view.

A finder carrier names its regions: the Norcada NH050D2 window grid labels its 6 x 6 hole
blocks with row letters A-F and column numerals I-VI drawn as holes in the membrane
(``worlds/_hole_glyphs.py``), and a Gilder G200F1 finder grid carries a
letter-digit code in metal on one cell of each 3 x 2 block of its mesh (``worlds/_grids.py``,
the template ``gilder_g200f1``). The world that draws such a carrier builds its
:class:`FinderLayout` once, from its own geometry: the blocks, every glyph (its identity and
its exact ink: hole discs or stroke polygons), and a READING FRAME -- u to the right and v
down as a person reads the glyphs upright, in metres from the layout's origin -- so labels
never depend on how a view is turned or mirrored. A world exposes it with
``finder_layout()`` (None: no finder), and ``render.render_view`` adds, after the
visibility labels:

- on each ``finder_mark`` instance of the layout's glyphs (``annotate``), what the view shows
  of it: ``dots_in_view`` / ``dots_cut`` / ``dots_total`` and ``parts_mask`` (hole glyphs:
  per dot in font order, 1 wholly in the frame -- its drawn rim too, graded wall and rough
  edge (``FinderGlyph.dot_reach_m``) --, c cut by the frame's edge, 0 out of it),
  ``dots_intact`` (the dots in the frame whose membrane is not broken out; geometry, so a
  dot under a deposit counts), ``dots_visible_<channel>`` (dots whose ``hole`` instance is
  visible on that channel, where the view labels holes one by one; ``dots_resolved`` says
  whether it does: they are the only counts that see deposits), ``ink_in_frame`` (the
  glyph's ink inside the frame over its whole ink, exact for strokes, to ~1e-4 for discs;
  not a visibility verdict, which ``visible_<channel>`` is), ``box_u`` / ``box_v`` (the
  view centre in the glyph's box, 0 at its top left and 1 at its bottom right as read) and
  ``box_du_um`` / ``box_dv_um`` (the view centre minus the box centre, um along the reading
  axes); the identity attributes (``char``, ``kind``, ``address``, ``addr_row``,
  ``addr_col``, ``glyph_id``, ...) are the world's own;
- ``meta["address"]`` (``view_address``), present in every view of a finder carrier, a glyph
  in it or not: the block holding the view centre or, outside every block, the nearest one
  (``inside`` 0 and ``distance_um``; ``outside_array`` 1 beyond the blocks' bounding box),
  the offset of the view centre from the block's centre (um as read, metres in the world,
  pixels, the carrier's units), on a mesh finder the cell holding it (``cell``,
  ``cell_col``, ``cell_row``, ``on_bar``) and the offset from that cell's centre
  (``cell_offset_um``) -- the mesh's own cell, beyond the named blocks too --, what lies
  under the centre (``where``: a window's "block", "lane", "glyph_zone", "margin" or
  "frame"; a mesh finder's "mark" (an orientation mark's outline), "glyph" (a code's ink),
  "rim", "open" or "bar"), the vectors from the view centre to the nearest glyph (by
  distance to its box; to the box's centre) and to the nearest block corner, the glyphs
  with ink in the frame, and how the reading frame lies in the view (``read_angle_deg``:
  the angle of the reading +u axis in pixels, from +column towards +row;
  ``read_mirrored``: 1 when the view shows the glyphs mirrored).

Everything here is geometry: no draw, no pixel of the image is read, so every view of one
world agrees on it (``tests/test_finder.py`` checks two overlapping views). A ``finder_mark``
of a hole glyph is the union of its dots, a sibling of its dot ``hole`` instances; where the
holes are labelled one by one its dots win their pixels in the label maps (the smaller area
wins at equal depth), at low magnification it paints them itself.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .types import Grid, Instance

#: The format of ``meta["address"]``.
FORMAT = "autoacem_scene-address/1"
#: What a glyph encodes: a block row, a block column, or a block's whole code.
GLYPH_KINDS = ("row_letter", "column_numeral", "square_code")
#: Integration steps across a disc cut by the frame's edge (``ink_in_frame``).
_DISC_STEPS = 256
_UM = 1e-6


@dataclass
class FinderGlyph:
    """One index glyph: what it is and where its ink lies.

    ``char`` what is drawn ("C", "IV", or one character of a split code, "B" or "3");
    ``kind`` one of ``GLYPH_KINDS``; ``address`` what it decodes to ("row C", "col IV", the
    code "B3"); ``addr_row`` / ``addr_col`` the block row and column it names, counted from
    the top and the left as read (-1: none); ``code_pos`` a split code's character (0 the
    letter, 1 the digit); ``drawn_as`` "holes" or "strokes". Ink: ``dots_m`` (n, 2) world
    centres of radius ``dot_r_m`` (holes), or ``polys_m`` world polygons with ``signs``
    (strokes: convex, CCW, whose signed sum is the ink). ``box`` (u0, v0, u1, v1): its ink box
    in the layout's reading frame (metres)."""

    glyph_id: int
    char: str
    kind: str
    address: str
    addr_row: int
    addr_col: int
    drawn_as: str
    box: tuple[float, float, float, float]
    code_pos: int = 0
    dots_m: np.ndarray | None = None
    dot_r_m: float = 0.0
    #: How far a dot's drawn rim reaches past ``dot_r_m`` (its graded wall and rough
    #: rim): ``parts_mask`` calls a dot whole only with it in the frame.
    dot_reach_m: float = 0.0
    polys_m: tuple[np.ndarray, ...] = ()
    signs: tuple[int, ...] = ()

    def identity(self) -> dict[str, Any]:
        """The attributes a world puts on the glyph's ``finder_mark``."""
        out: dict[str, Any] = {
            "glyph_id": int(self.glyph_id), "char": self.char, "kind": self.kind,
            "address": self.address, "addr_row": int(self.addr_row),
            "addr_col": int(self.addr_col), "code_pos": int(self.code_pos),
            "drawn_as": self.drawn_as,
        }  # fmt: skip
        if self.dots_m is not None:
            out["dots_total"] = int(self.dots_m.shape[0])
        return out


@dataclass
class FinderBlock:
    """One addressed block: ``name`` ("C-IV", "B3"), its row and column (from the top and the
    left as read) and their names, ``box`` (u0, v0, u1, v1) in the reading frame (metres),
    ``coded`` whether it carries its index (a mesh finder's corner blocks do not)."""

    name: str
    row: int
    col: int
    row_name: str
    col_name: str
    box: tuple[float, float, float, float]
    coded: int = 1


@dataclass
class FinderLayout:
    """A finder carrier's layout (see the module docstring).

    ``origin_m`` and ``angle_rad`` place the reading frame in the world (its +u axis at
    ``angle_rad`` from world +x); ``y_up``: the reading frame's v (down as read) runs along
    world -y turned by the angle (a carrier written y-up), else along +y. ``unit_m``: the
    carrier's own length unit (the hole pitch of a perforated membrane, the cell pitch of a
    mesh), for offsets in it. ``cells`` (cols, rows): a block's cells as read (a mesh
    finder's 3 x 2), with ``bar_m`` (between blocks, inside a block) the bars' widths;
    ``window`` and ``field_r_m``: the carrier's open window (reading-frame box) or its open
    field's radius about the world origin, when it has one."""

    name: str
    origin_m: tuple[float, float]
    blocks: list[FinderBlock]
    glyphs: list[FinderGlyph]
    angle_rad: float = 0.0
    y_up: bool = True
    unit_m: float = 1e-6
    cells: tuple[int, int] = (1, 1)
    bar_m: tuple[float, float] = (0.0, 0.0)
    window: tuple[float, float, float, float] | None = None
    field_r_m: float = 0.0
    #: How close to a glyph's box a view centre counts as at the glyph (NH050D2 ``where``).
    glyph_zone_m: float = 0.0
    #: A mesh finder's block period (u, v; m): its bars run on past the named blocks to the
    #: field's edge, so a point beyond the array lies in a cell of the same lattice.
    block_pitch_m: tuple[float, float] | None = None
    #: Orientation marks: (kind, world outline polygon), a point inside is ``where`` "mark".
    marks: list[tuple[str, np.ndarray]] = field(default_factory=list)
    #: Whether the membrane holding the hole glyphs is there at world points (a callable
    #: (x, y) -> bool array; None: always): a dot in a broken-out part is no hole.
    intact: Any = None
    _bx: np.ndarray = field(init=False, repr=False)
    _gx: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        c, s = math.cos(self.angle_rad), math.sin(self.angle_rad)
        self.eu = (c, s)
        self.ev = (s, -c) if self.y_up else (-s, c)
        self._bx = np.array([b.box for b in self.blocks], dtype=np.float64).reshape(-1, 4)
        self._gx = np.array([g.box for g in self.glyphs], dtype=np.float64).reshape(-1, 4)
        if self._bx.size:
            self.array = (float(self._bx[:, 0].min()), float(self._bx[:, 1].min()),
                          float(self._bx[:, 2].max()), float(self._bx[:, 3].max()))  # fmt: skip
        else:
            self.array = (0.0, 0.0, 0.0, 0.0)

    # --- the reading frame ---------------------------------------------------------------

    def to_read(self, x: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
        dx = np.asarray(x, dtype=np.float64) - self.origin_m[0]
        dy = np.asarray(y, dtype=np.float64) - self.origin_m[1]
        return dx * self.eu[0] + dy * self.eu[1], dx * self.ev[0] + dy * self.ev[1]

    def from_read(self, u: Any, v: Any) -> tuple[np.ndarray, np.ndarray]:
        u = np.asarray(u, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        return (self.origin_m[0] + u * self.eu[0] + v * self.ev[0],
                self.origin_m[1] + u * self.eu[1] + v * self.ev[1])  # fmt: skip

    def glyph(self, glyph_id: int) -> FinderGlyph:
        return self.glyphs[int(glyph_id)]

    def placement_boxes(self) -> np.ndarray:
        """Where a share of the sampled views is centred (``placement_glyph_weight``): each
        glyph's box grown by half its size each way, as a world box (n, 4)."""
        out = []
        for g in self.glyphs:
            u0, v0, u1, v1 = g.box
            hu, hv = 0.5 * (u1 - u0), 0.5 * (v1 - v0)
            xs, ys = self.from_read(np.array([u0 - hu, u1 + hu, u0 - hu, u1 + hu]),
                                    np.array([v0 - hv, v0 - hv, v1 + hv, v1 + hv]))  # fmt: skip
            out.append((float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())))
        return np.array(out, dtype=np.float64).reshape(-1, 4)

    # --- where a point lies --------------------------------------------------------------

    def block_at(self, u: float, v: float) -> tuple[int, float]:
        """The block holding reading-frame point (u, v), or the nearest: (index, distance to
        its box in metres, 0 inside)."""
        b = self._bx
        du = np.maximum(np.maximum(b[:, 0] - u, u - b[:, 2]), 0.0)
        dv = np.maximum(np.maximum(b[:, 1] - v, v - b[:, 3]), 0.0)
        d = np.hypot(du, dv)
        k = int(np.argmin(d))
        return k, float(d[k])

    def nearest_glyph(self, u: float, v: float) -> tuple[int, float]:
        """The glyph whose box is nearest (u, v): (glyph id, distance to its box, 0 inside)."""
        g = self._gx
        du = np.maximum(np.maximum(g[:, 0] - u, u - g[:, 2]), 0.0)
        dv = np.maximum(np.maximum(g[:, 1] - v, v - g[:, 3]), 0.0)
        d = np.hypot(du, dv)
        k = int(np.argmin(d))
        return k, float(d[k])

    def where(self, u: float, v: float, inside: bool) -> str:
        """What lies under (u, v): a perforated window's "block", "lane" (between blocks),
        "glyph_zone" (within ``glyph_zone_m`` of a glyph's box), "margin" (the rest of the
        window) or "frame" (off it); a mesh finder's "mark" (inside an orientation mark's
        outline), "glyph" (on a code's ink), "rim" (beyond its field), else "open" or "bar"
        (from the mesh's own bars, beyond the named blocks too)."""
        if self.window is not None:
            w = self.window
            if not (w[0] <= u <= w[2] and w[1] <= v <= w[3]):
                return "frame"
            if inside:
                return "block"
            a = self.array
            if a[0] <= u <= a[2] and a[1] <= v <= a[3]:
                return "lane"
            if self.glyphs and self.nearest_glyph(u, v)[1] <= self.glyph_zone_m:
                return "glyph_zone"
            return "margin"
        x, y = (float(t) for t in self.from_read(u, v))
        for _, poly in self.marks:
            if _in_polygon(x, y, poly):
                return "mark"
        if self.on_ink(u, v) is not None:
            return "glyph"
        if self.field_r_m > 0.0 and math.hypot(x, y) > self.field_r_m:
            return "rim"
        return "open" if self._cell(u, v)[2] else "bar"

    def on_ink(self, u: float, v: float) -> int | None:
        """The stroke glyph whose ink holds reading-frame point (u, v), or None."""
        if not self.glyphs:
            return None
        g = self._gx
        near = np.flatnonzero((g[:, 0] <= u) & (u <= g[:, 2]) & (g[:, 1] <= v) & (v <= g[:, 3]))
        x, y = (float(t) for t in self.from_read(u, v))
        for k in near:
            gl = self.glyphs[int(k)]
            if gl.drawn_as == "strokes" and sum(
                    s for p, s in zip(gl.polys_m, gl.signs, strict=True)
                    if _in_polygon(x, y, p)) >= 1:  # fmt: skip
                return int(k)
        return None

    def _cell(self, u: float, v: float) -> tuple[int, int, bool, tuple[float, float]]:
        """The cell holding (u, v) (column from the left, row from the top as read, within
        its block), whether (u, v) lies in its open part (not on a bar), and the cell's
        centre (u, v). With ``block_pitch_m`` the block is the lattice's own, beyond the
        named array too; without, the block holding (u, v) or the nearest."""
        nc, nr = self.cells
        if self.block_pitch_m is not None:
            bw, bh = self.block_pitch_m
            a0, b0 = self.array[0], self.array[1]
            u0 = a0 + math.floor((u - a0) / bw) * bw
            v0 = b0 + math.floor((v - b0) / bh) * bh
            u1, v1 = u0 + bw, v0 + bh
        else:
            k, _ = self.block_at(u, v)
            u0, v0, u1, v1 = self.blocks[k].box
        cw, ch = (u1 - u0) / nc, (v1 - v0) / nr
        ci = int(min(max(math.floor((u - u0) / cw), 0), nc - 1))
        cj = int(min(max(math.floor((v - v0) / ch), 0), nr - 1))
        outer, inner = self.bar_m
        left = 0.5 * (outer if ci == 0 else inner)
        right = 0.5 * (outer if ci == nc - 1 else inner)
        top = 0.5 * (outer if cj == 0 else inner)
        bottom = 0.5 * (outer if cj == nr - 1 else inner)
        a0, b0 = u0 + ci * cw, v0 + cj * ch
        open_ = (a0 + left <= u <= a0 + cw - right) and (b0 + top <= v <= b0 + ch - bottom)
        return ci, cj, bool(open_), (a0 + 0.5 * cw, b0 + 0.5 * ch)


def _in_polygon(x: float, y: float, p: np.ndarray) -> bool:
    """Whether (x, y) lies inside the simple polygon ``p`` (either orientation; even-odd)."""
    px, py = p[:, 0], p[:, 1]
    qx, qy = np.roll(px, -1), np.roll(py, -1)
    cross = (py > y) != (qy > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xs = px + (y - py) * (qx - px) / (qy - py)
    return bool(np.count_nonzero(cross & (x < xs)) % 2)


# ---------------------------------------------------------------------------------------------
# what a view shows of a glyph
# ---------------------------------------------------------------------------------------------


def _px(grid: Grid, x: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
    return grid.world_to_pixel(x, y)


def _disc_in_rect(c: float, r: float, rad: float, nx: float, ny: float) -> float:
    """Area of the disc (centre (c, r), radius ``rad``, pixels) inside [0, nx] x [0, ny]."""
    a, b = max(c - rad, 0.0), min(c + rad, nx)
    if b <= a:
        return 0.0
    xs = a + (np.arange(_DISC_STEPS) + 0.5) * (b - a) / _DISC_STEPS
    h = np.sqrt(np.maximum(rad * rad - (xs - c) ** 2, 0.0))
    lo, hi = np.maximum(r - h, 0.0), np.minimum(r + h, ny)
    return float(np.sum(np.maximum(hi - lo, 0.0)) * (b - a) / _DISC_STEPS)


def _clip_rect(p: np.ndarray, nx: float, ny: float) -> np.ndarray:
    """Sutherland-Hodgman: polygon ``p`` (pixels) clipped to [0, nx] x [0, ny]."""
    pts = [tuple(q) for q in p]
    for axis, lim, keep_lo in ((0, 0.0, True), (0, nx, False), (1, 0.0, True), (1, ny, False)):
        if not pts:
            break
        src, pts = pts, []
        for k in range(len(src)):
            a, b = src[k], src[(k + 1) % len(src)]
            ina = a[axis] >= lim if keep_lo else a[axis] <= lim
            inb = b[axis] >= lim if keep_lo else b[axis] <= lim
            if ina:
                pts.append(a)
            if ina != inb:
                t = (lim - a[axis]) / (b[axis] - a[axis])
                pts.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return np.array(pts, dtype=np.float64).reshape(-1, 2)


def _area(p: np.ndarray) -> float:
    if p.shape[0] < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)))


def glyph_view(g: FinderGlyph, grid: Grid, intact: Any = None) -> dict[str, Any]:
    """What a view shows of glyph ``g``: the frame's share of its ink (``ink_in_frame``)
    and, for a hole glyph, the per-dot mask and counts (module docstring); ``intact`` (the
    layout's) counts the dots whose membrane is there (``dots_intact``)."""
    nx, ny = float(grid.nx), float(grid.ny)
    out: dict[str, Any] = {}
    if g.drawn_as == "holes" and g.dots_m is not None:
        c, r = _px(grid, g.dots_m[:, 0], g.dots_m[:, 1])
        rad = g.dot_r_m / grid.pixel_m
        reach = (g.dot_r_m + g.dot_reach_m) / grid.pixel_m  # the drawn rim's outer edge
        whole = (c - reach >= 0.0) & (c + reach <= nx) & (r - reach >= 0.0) & (r + reach <= ny)
        dc = np.maximum(np.maximum(-c, c - nx), 0.0)
        dr = np.maximum(np.maximum(-r, r - ny), 0.0)
        touch = np.hypot(dc, dr) < reach
        mask = np.where(whole, "1", np.where(touch, "c", "0"))
        full = math.pi * rad * rad
        seen = 0.0
        for k in range(c.size):
            if whole[k]:
                seen += full
            elif touch[k]:
                seen += _disc_in_rect(float(c[k]), float(r[k]), rad, nx, ny)
        n = int(c.size)
        out.update(
            parts_mask="".join(mask.tolist()), dots_in_view=int(np.count_nonzero(whole)),
            dots_cut=int(np.count_nonzero(touch & ~whole)), dots_total=n,
            ink_in_frame=float(min(seen / (n * full), 1.0)) if n else 0.0,
        )  # fmt: skip
        if intact is not None:  # the dots in the frame whose membrane is there
            ok = np.asarray(intact(g.dots_m[:, 0], g.dots_m[:, 1]), dtype=bool)
            out["dots_intact"] = int(np.count_nonzero(touch & ok))
        return out
    tot = seen = 0.0
    for p, sg in zip(g.polys_m, g.signs, strict=True):
        c, r = _px(grid, p[:, 0], p[:, 1])
        q = np.stack([c, r], axis=1)
        tot += sg * _area(q)
        seen += sg * _area(_clip_rect(q, nx, ny))
    out["ink_in_frame"] = float(min(max(seen / tot, 0.0), 1.0)) if tot > 0.0 else 0.0
    return out


def _box_offsets(layout: FinderLayout, g: FinderGlyph, grid: Grid) -> dict[str, float]:
    u, v = layout.to_read(grid.center_x_m, grid.center_y_m)
    u0, v0, u1, v1 = g.box
    return {
        "box_u": float((u - u0) / (u1 - u0)) if u1 > u0 else 0.5,
        "box_v": float((v - v0) / (v1 - v0)) if v1 > v0 else 0.5,
        "box_du_um": float((u - 0.5 * (u0 + u1)) / _UM),
        "box_dv_um": float((v - 0.5 * (v0 + v1)) / _UM),
    }


def _reading(layout: FinderLayout, grid: Grid) -> tuple[float, int, np.ndarray, np.ndarray]:
    """The reading frame's axes in pixels: (angle of +u from +column towards +row in degrees,
    whether the view shows it mirrored, unit +u and +v in pixels)."""
    cx, cy = grid.center_x_m, grid.center_y_m
    c0, r0 = _px(grid, cx, cy)
    cu, ru = _px(grid, cx + layout.eu[0] * grid.pixel_m, cy + layout.eu[1] * grid.pixel_m)
    cv, rv = _px(grid, cx + layout.ev[0] * grid.pixel_m, cy + layout.ev[1] * grid.pixel_m)
    eu = np.array([float(cu - c0), float(ru - r0)])
    ev = np.array([float(cv - c0), float(rv - r0)])
    mirrored = int(eu[0] * ev[1] - eu[1] * ev[0] < 0.0)
    return math.degrees(math.atan2(eu[1], eu[0])), mirrored, eu, ev


def annotate(instances: Sequence[Instance], layout: FinderLayout, grid: Grid) -> None:
    """Write what the view shows of each of the layout's glyphs on its ``finder_mark``
    (module docstring); call after the visibility labels (it counts visible dots)."""
    marks = [i for i in instances if i.cls == "finder_mark"
             and i.attrs.get("finder_layout") == layout.name and "glyph_id" in i.attrs]  # fmt: skip
    if not marks:
        return
    seen: dict[int, dict[str, int]] = {}
    resolved: set[int] = set()
    for h in instances:
        if h.cls != "hole" or h.attrs.get("finder_layout") != layout.name:
            continue
        gid = int(h.attrs["glyph_id"])
        resolved.add(gid)
        cnt = seen.setdefault(gid, {})
        for key, val in h.attrs.items():
            if key.startswith("visible_"):
                cnt[key] = cnt.get(key, 0) + int(val == 1)
    for m in marks:
        gid = int(m.attrs["glyph_id"])
        g = layout.glyph(gid)
        m.attrs.update(glyph_view(g, grid, layout.intact))
        m.attrs.update(_box_offsets(layout, g, grid))
        if g.drawn_as == "holes":
            m.attrs["dots_resolved"] = int(gid in resolved)
            for key, n in seen.get(gid, {}).items():
                m.attrs["dots_" + key] = int(n)


def _vectors(layout: FinderLayout, grid: Grid, x: float, y: float) -> dict[str, Any]:
    """The vector from the view centre to world point (x, y): reading frame (um), world (m),
    view pixels, and its length (um)."""
    cx, cy = grid.center_x_m, grid.center_y_m
    u0, v0 = layout.to_read(cx, cy)
    u1, v1 = layout.to_read(x, y)
    c0, r0 = _px(grid, cx, cy)
    c1, r1 = _px(grid, x, y)
    du, dv = float(u1 - u0), float(v1 - v0)
    return {
        "vector_um": [du / _UM, dv / _UM],
        "vector_m": [float(x - cx), float(y - cy)],
        "vector_px": [float(c1 - c0), float(r1 - r0)],
        "distance_um": math.hypot(du, dv) / _UM,
    }


_CELL_U = {1: ("",), 2: ("left", "right"), 3: ("left", "centre", "right")}
_CELL_V = {1: ("",), 2: ("top", "bottom"), 3: ("top", "middle", "bottom")}
_CORNERS = ("top_left", "top_right", "bottom_right", "bottom_left")


def view_address(layout: FinderLayout, grid: Grid) -> dict[str, Any]:
    """The view's ``meta["address"]`` (module docstring): a plain, JSON-serialisable dict."""
    cx, cy = grid.center_x_m, grid.center_y_m
    u, v = (float(t) for t in layout.to_read(cx, cy))
    k, dist = layout.block_at(u, v)
    b = layout.blocks[k]
    u0, v0, u1, v1 = b.box
    bu, bv = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    bx, by = (float(t) for t in layout.from_read(bu, bv))
    off = _vectors(layout, grid, bx, by)
    angle, mirrored, _, _ = _reading(layout, grid)
    out: dict[str, Any] = {
        "format": FORMAT,
        "layout": layout.name,
        "centre_m": [float(cx), float(cy)],
        "centre_read_um": [u / _UM, v / _UM],
        "block": b.name, "row": int(b.row), "col": int(b.col), "row_name": b.row_name,
        "col_name": b.col_name, "coded": int(b.coded),
        "inside": int(dist == 0.0), "distance_um": dist / _UM,
        "outside_array": int(not (layout.array[0] <= u <= layout.array[2]
                                  and layout.array[1] <= v <= layout.array[3])),
        # the view centre minus the block's centre (the vector from the centre to the block's
        # centre, negated)
        "offset_um": [-off["vector_um"][0], -off["vector_um"][1]],
        "offset_m": [-off["vector_m"][0], -off["vector_m"][1]],
        "offset_px": [-off["vector_px"][0], -off["vector_px"][1]],
        "offset_units": [(u - bu) / layout.unit_m, (v - bv) / layout.unit_m],
        "where": layout.where(u, v, dist == 0.0),
        "read_angle_deg": angle,
        "read_mirrored": mirrored,
    }  # fmt: skip
    if layout.cells != (1, 1):
        ci, cj, open_, (cu, cv) = layout._cell(u, v)
        nc, nr = layout.cells
        names_u = _CELL_U.get(nc, tuple(str(i) for i in range(nc)))
        names_v = _CELL_V.get(nr, tuple(str(i) for i in range(nr)))
        out.update(cell=f"{names_u[ci]}-{names_v[cj]}".strip("-"), cell_col=ci, cell_row=cj,
                   on_bar=int(not open_), cell_offset_um=[(u - cu) / _UM, (v - cv) / _UM],
                   cell_offset_units=[(u - cu) / layout.unit_m, (v - cv) / layout.unit_m])  # fmt: skip
    if layout.glyphs:
        gk, gd = layout.nearest_glyph(u, v)
        g = layout.glyph(gk)
        gu, gv = 0.5 * (g.box[0] + g.box[2]), 0.5 * (g.box[1] + g.box[3])
        gx, gy = (float(t) for t in layout.from_read(gu, gv))
        rec = {"glyph_id": int(g.glyph_id), "char": g.char, "kind": g.kind,
               "address": g.address, "box_distance_um": gd / _UM}  # fmt: skip
        rec.update(_vectors(layout, grid, gx, gy))
        rec["ink_in_frame"] = glyph_view(g, grid)["ink_in_frame"]
        out["nearest_glyph"] = rec
        # the glyphs reaching the frame (a disc round the frame, then exactly)
        half = 0.5 * math.hypot(grid.fov_x_m, grid.fov_y_m)
        gb = layout._gx
        near = np.flatnonzero((gb[:, 0] <= u + half) & (gb[:, 2] >= u - half)
                              & (gb[:, 1] <= v + half) & (gb[:, 3] >= v - half))  # fmt: skip
        out["glyphs_in_view"] = [
            int(j) for j in near if glyph_view(layout.glyph(int(j)), grid)["ink_in_frame"] > 0
        ]
    corners = np.array([[(bb[0], bb[1]), (bb[2], bb[1]), (bb[2], bb[3]), (bb[0], bb[3])]
                        for bb in (blk.box for blk in layout.blocks)],
                       dtype=np.float64).reshape(-1, 2)  # fmt: skip
    j = int(np.argmin(np.hypot(corners[:, 0] - u, corners[:, 1] - v)))
    cb = layout.blocks[j // 4]
    x, y = (float(t) for t in layout.from_read(corners[j, 0], corners[j, 1]))
    rec = {"block": cb.name, "corner": _CORNERS[j % 4]}
    rec.update(_vectors(layout, grid, x, y))
    out["nearest_corner"] = rec
    return out


def finder_layout(world: Any) -> FinderLayout | None:
    """A world's finder layout (its ``finder_layout()`` hook), or None."""
    hook = getattr(world, "finder_layout", None)
    return hook() if callable(hook) else None


__all__ = [
    "FORMAT",
    "GLYPH_KINDS",
    "FinderBlock",
    "FinderGlyph",
    "FinderLayout",
    "annotate",
    "finder_layout",
    "glyph_view",
    "view_address",
]
