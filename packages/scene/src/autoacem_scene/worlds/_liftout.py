"""Lift-out grid templates: the half-grid world on any carrier layout.

FIB lift-out grids come in many layouts: half grids with 3, 4, 5, 8 and 10 lettered posts (one
with a low side for side access), dot-labelled grids, an eight-post grid with an "F" and
fiducial holes, carbon posts, four narrow Si posts, the half grid with a notched edge, the Be
half ring without posts, numbered lamella carriers, the indicator grid whose posts carry
fiducial holes (the one ``fib_half_grid`` draws by default), a SiN lift-out grid with
electrodes, and single and two wide posts. ``FibHalfGridSpec.liftout`` (``worlds._liftout_spec``)
names one of the templates it holds; ``FibHalfGrid(seed, spec)`` then returns a
:class:`TemplateFibHalfGrid`, which draws that template's carrier with every other part of
the half grid unchanged: the edges' wedge, roughness, notches and leak, the lamellae (flag
or top mounted, homogeneous or layered, bent, with their contours), debris and the labels.
With ``liftout.template`` "" the half grid is the one of before, bit for bit.

What a template adds to the half grid, and how:

- the carrier: a disc of any diameter and chord offset, a bottom cut with a notch in it,
  end walls set apart left and right (a side-access grid has one low, a shoulder without a
  face) whose faces meet the floor in fillets of any radius (drawn as the exact arc), and
  any carrier phase (Cu, Mo, Be, Si, a-C); a lighter carrier turns opaque at copper's mass
  thickness (``opaque_by_mass``: Be is opaque at ~4.8x the spec's ``opaque_um``);
- posts of any count, pitch or explicit centres, with wider or taller end posts, each flat,
  round-tipped, V-notched or stepped (a finger on a wider base: its flanks are two faces,
  and a lamella sits on one of them, never across the step); all go into the carrier's
  profile, the top of the metal as a function of x (``fib_half_grid._Profile``);
- a window in the flat edge spanned by a membrane whose top edge is free (a SiN lift-out
  grid), with Au electrodes leading onto it from pads on the frame: the membrane, and the
  leads where they lie on it, are footprints at their own thickness; on the opaque frame
  they add nothing a transmitted beam sees, but they are labelled there too;
- marks cut through the sheet or engraved in it: glyphs (``worlds._liftout_font``, a stroke
  font: post letters, post numbers, numerals, logos), circles, ellipses, triangles, squares,
  diamonds and slots, and dot patterns under the posts. A through mark is a hole: its edge
  is the exact boundary of its cut (the union of its strokes' convex pieces, with its
  counters filled, bridged or left as islands: ``Mark.counters``), drawn with the
  carrier's wedge like every other edge; an engraved mark leaves more metal than
  ``opaque_um`` and is labelled by its geometry alone (it is invisible in transmission).
  One label (a ``group``) may hold both: a mark with a hole "O" and engraved letters;
- where lamellae go (``mount``): the posts (both flanks and, with ``lamella_top_fraction``,
  the tip); the recess's side faces, along their fillets down to the floor, and the floor
  of a grid without posts; or the free edge of the window's membrane (top mounted, welded
  onto the membrane). A template holds at most its mount sites x ``lamellae_per_post_max``
  lamellae (``lamella_capacity``): a ``lamella_count`` drawn above that draws that many.

Labels (``labels.VOCABULARY`` version 13 appends ``post_label`` and ``fiducial``;
``electrode`` and ``lead`` are version 5's classes, the MEMS chips', and substrate):
carrier (with ``template``) > post (``shape``; posts a lamella may go on
only: the shoulders by a window are carrier), label_mark (``kind`` "dot", "logo" or
"numeral", with ``glyph``), post_label (``glyph``, ``post``; a post's dot pattern is one
post_label with ``dots``, over its dots), fiducial (``shape``, ``glyph``), support_SiNx
(``kind`` "liftout_window": the membrane), electrode and lead (each strip split as the
MEMS chips split theirs: its part on the membrane is the ``electrode``, with its own gold,
its run over the frame and its pad the ``lead``, ``of`` "electrode"); lamellae as in the
half grid, under the post (or, mounted on a face or a window, the carrier). A mark's
``through`` says whether it is (partly) a hole; a mark both cut and engraved also has
``engraved`` 1.

The template's numbers are data (``data/liftout_templates.json``); the code's defaults are generic
placeholders.

API (besides the half grid's): ``TemplateFibHalfGrid(seed, spec)`` (or ``FibHalfGrid`` with
a template named); ``template_name`` and ``template`` (the ``LiftoutTemplate``); ``drawn``
(the posts drawn: x, w, h, draft, hw0, hw1, notch, step_h, step_w, shape, metres);
``posts`` (the mount sites lamellae are drawn on: the drawn posts, or a recess's faces and
floor, or the window's free edge, with their ``sides``); ``lamella_capacity``; ``dots``
(label dots and circle marks); ``groups`` (each labelled mark: class, attributes, its cut
and engraved parts); ``cut_segments`` (the boundary of every through cut); ``window``
(membrane and electrodes). The spec's own carrier fields (posts, dots, numeral, walls) are
not used by a template world, nor checked against the template: its ``spec`` is the given
spec with the template's disc, cut, phase, thickness and opaque thickness put in and its
walls, dots and numeral cleared. ``effective_spec()`` gives the carrier the world shows in
the spec's terms (a view sampler records it as ``meta["world_spec_effective"]``, its
``world_spec`` being the drawn spec, which rebuilds the world).

How it is done, and why: the template only changes what the half grid's carrier is made of
(profile, holes, edges), so every other part and every speed-up of the half grid is
inherited. Its render overrides three steps: the inside test and the edges (through cuts
are convex pieces, filled row by row -- each piece's span of columns per pixel row, all
pieces at once, summed into one block -- and their boundaries, found once per glyph and
cached per template, go to the wedge as one batch of segments per mark), and the
carrier's labels. A through mark is labelled over its open share (1 - metal) on the pixels
its pieces cut and the pixels whose nearest edge is its own (the wedge's owner); an
engraved glyph by the box filter of the edge of each stroke segment's band, row by row:
the pixels within the band's inner rectangle are covered whole, only those between it and
the outer one are computed. A 512^2 view takes 5-18 ms at 20 um - 3 mm and 2-13 ms on a
close-up of lettering (``test_liftout_grids`` times them).
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import itertools
import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from .. import raster
from ..types import Grid, MaterialMap
from ._common import _UM, _trap_cdf_arr
from ._liftout_font import (
    clip_segments,
    ellipse,
    glyph_cut,
    stroke_quads,
    stroke_segments,
    text_strokes,
)
from ._liftout_spec import LiftoutTemplate, Mark, mass_ratio_to_cu
from .base import Footprint, hash_ints, uniform_cols
from .fib_half_grid import (
    _ARC_TOL_PX,
    _MIN_OPEN,
    FibHalfGrid,
    FibHalfGridSpec,
    _near_circle,
    _near_segments,
    _Profile,
    _Render,
)

#: Sides a lamella may take at a mount site (a bitmask).
LEFT, RIGHT, TOP = 1, 2, 4
#: A mark's cut keeps this far inside the carrier's outline (metres; validated).
_MARK_MARGIN = 2e-6
#: At most this many rounded corners draw a wall's fillet (``_fillet``).
_FILLET_CORNERS_MAX = 64
#: The spec's carrier fields a template puts in (``TemplateFibHalfGrid.__init__``), and those
#: it replaces by something of another form (``effective_spec``: None).
_CARRIER_FIELDS = ("carrier_phase", "carrier_thickness_um", "opaque_um", "disc_diameter_um",
                   "chord_offset_um", "bottom_cut_um")  # fmt: skip
_NO_SPEC_FORM = ("wall_inner_x_um", "wall_height_um", "wall_top_slope_deg",
                 "post_notch_depth_um", "post_notch_min_width_um", "label_dot_residual_um",
                 "numeral", "numeral_box_um", "numeral_stroke_um")  # fmt: skip


def _ccw(poly: np.ndarray) -> np.ndarray:
    poly = np.asarray(poly, dtype=np.float64)
    x, y = poly[:, 0], poly[:, 1]
    area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return poly if area >= 0.0 else poly[::-1].copy()


def _rotate(poly: np.ndarray, cx: float, cy: float, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    dx, dy = poly[:, 0] - cx, poly[:, 1] - cy
    return np.stack([cx + c * dx - s * dy, cy + s * dx + c * dy], -1)


def _mark_polygon(m: Mark) -> np.ndarray:
    """A polygon mark's outline (CCW, world metres)."""
    cx, cy = m.x_um * _UM, m.y_um * _UM
    h = m.size_um * _UM
    w = (m.width_um or m.size_um) * _UM
    if m.kind == "ellipse":
        return _ccw(ellipse(cx, cy, 0.5 * w, 0.5 * h, math.radians(m.angle_deg)))
    if m.kind in ("square", "slot"):
        poly = np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                         [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]])  # fmt: skip
    elif m.kind == "diamond":
        poly = np.array([[cx, cy - h / 2], [cx + w / 2, cy], [cx, cy + h / 2], [cx - w / 2, cy]])
    elif m.kind == "triangle":
        base = (m.width_um or 2.0 * m.size_um / math.sqrt(3.0)) * _UM
        poly = np.array([[cx - base / 2, cy - h / 3], [cx + base / 2, cy - h / 3],
                         [cx, cy + 2 * h / 3]])  # fmt: skip
    else:
        raise ValueError(f"no polygon for mark kind {m.kind!r}")
    return _ccw(_rotate(poly, cx, cy, math.radians(m.angle_deg)))


def _seg_array(segs: list[np.ndarray]) -> np.ndarray:
    return np.array(segs, dtype=np.float64).reshape(-1, 2, 2)


def _convex_parts(polys: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Convex polygons as one array of their vertices (n, K, 2; a shorter one padded with
    its last vertex) and their boxes (n, 4)."""
    k = max((q.shape[0] for q in polys), default=0)
    verts = np.zeros((len(polys), k, 2))
    boxes = np.zeros((len(polys), 4))
    for i, q in enumerate(polys):
        verts[i, : q.shape[0]] = q
        verts[i, q.shape[0]:] = q[-1]
        boxes[i] = (*q.min(axis=0), *q.max(axis=0))
    return verts, boxes


def _seg_dist(
    x: np.ndarray, y: np.ndarray, a: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distance of points (x, y) to segments a -> b (one per point), and the vector from
    the nearest point."""
    dx, dy = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
    l2 = np.maximum(dx * dx + dy * dy, 1e-300)
    t = np.clip(((x - a[:, 0]) * dx + (y - a[:, 1]) * dy) / l2, 0.0, 1.0)
    qx, qy = x - (a[:, 0] + t * dx), y - (a[:, 1] + t * dy)
    return np.hypot(qx, qy), qx, qy


def _facet_planes(t: LiftoutTemplate) -> np.ndarray:
    """The template's facets as half planes (nx, ny, c) of the metal, n . p <= c (metres,
    carrier frame), mirrored ones included."""
    rows = []
    cy = t.chord_offset_um * _UM
    for ang, dist in t.facets:
        a = math.radians(ang)
        for nx in ((math.cos(a), -math.cos(a)) if t.facets_mirrored else (math.cos(a),)):
            ny = math.sin(a)
            rows.append((nx, ny, dist * _UM + ny * cy))
    return np.array(rows, dtype=np.float64).reshape(-1, 3)


def _clip_seg(
    a: np.ndarray, b: np.ndarray, planes: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """The part of segment a -> b inside half planes (nx, ny, c): n . p <= c; None if
    empty."""
    t0, t1 = 0.0, 1.0
    d = b - a
    for nx, ny, c in planes:
        fa = nx * a[0] + ny * a[1] - c
        fd = nx * d[0] + ny * d[1]
        if abs(fd) < 1e-300:
            if fa > 0.0:
                return None
            continue
        t = -fa / fd
        if fd > 0.0:
            t1 = min(t1, t)
        else:
            t0 = max(t0, t)
        if t1 <= t0:
            return None
    return a + t0 * d, a + t1 * d


@dataclasses.dataclass
class _Unit:
    """One cut glyph or polygon: its convex parts (stroke pieces and filled counters) and
    its boundary segments."""

    shapes: list[np.ndarray]
    edges: list[np.ndarray]

    def box(self) -> tuple[float, float, float, float]:
        pts = np.concatenate(self.shapes)
        return (float(pts[:, 0].min()), float(pts[:, 1].min()),
                float(pts[:, 0].max()), float(pts[:, 1].max()))  # fmt: skip


@dataclasses.dataclass
class _Group:
    """One labelled mark: its class and attributes, its cut parts (``units``; after the
    world is built, ``edges``: their boundary), its engraved parts (polygons, and glyphs as
    their pieces and their strokes' centre lines with the stroke's width), its circles
    (indices into ``TemplateFibHalfGrid.dots``) and its world box."""

    cls: str
    attrs: dict[str, Any]
    key: tuple[str, int]
    units: list[_Unit] = dataclasses.field(default_factory=list)
    eng_polys: list[np.ndarray] = dataclasses.field(default_factory=list)
    eng_shapes: list[np.ndarray] = dataclasses.field(default_factory=list)
    eng_segs: list[tuple[np.ndarray, np.ndarray, float]] = dataclasses.field(
        default_factory=list
    )
    circles: list[int] = dataclasses.field(default_factory=list)
    box: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    edges: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros((0, 2, 2)))
    #: The cut parts as vertices and boxes (``_convex_parts``), for the inside test.
    verts: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros((0, 0, 2)))
    boxes: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros((0, 4)))
    cut_any: bool = False
    eng_any: bool = False

    @property
    def cut_shapes(self) -> list[np.ndarray]:
        return [q for u in self.units for q in u.shapes]


def _mark_class(m: Mark) -> tuple[str, dict[str, Any]]:
    glyph = m.text
    if m.role == "post_label":
        return "post_label", {"glyph": glyph, "post": m.post}
    if m.role == "fiducial":
        return "fiducial", {"shape": m.kind, "glyph": glyph}
    return "label_mark", {"kind": m.role, "glyph": glyph}


class TemplateFibHalfGrid(FibHalfGrid):
    """The half grid on a lift-out template's carrier (see the module docstring)."""

    def __init__(
        self, seed: int, spec: FibHalfGridSpec | Mapping[str, Any] | None = None, *,
        tag: str = FibHalfGrid.TAG,
    ) -> None:  # fmt: skip
        if spec is None:
            spec = FibHalfGridSpec()
        elif isinstance(spec, Mapping):
            spec = FibHalfGridSpec.from_dict(spec)
        t = spec.liftout.selected()
        if t is None:
            raise ValueError("a TemplateFibHalfGrid draws a lift-out template: name one in "
                             "liftout.template")  # fmt: skip
        self.template_name = spec.liftout.template
        self.template: LiftoutTemplate = t
        ratio = mass_ratio_to_cu(t.carrier_phase)
        scale = 1.0 + t.opaque_by_mass * (ratio - 1.0)
        # the spec the half grid's steps read: the template's carrier put in, its own carrier
        # cleared; not checked again (its own posts are not the template's, and the
        # template was checked when it was made)
        eff = copy.copy(spec)
        for name, v in {
            "carrier_phase": t.carrier_phase,
            "carrier_thickness_um": t.carrier_thickness_um,
            "opaque_um": min(spec.opaque_um * scale, t.carrier_thickness_um),
            "disc_diameter_um": t.disc_diameter_um,
            "chord_offset_um": t.chord_offset_um,
            "bottom_cut_um": t.bottom_cut_um,
            "wall_inner_x_um": 0.0,
            "label_dots": (),
            "numeral": "",
        }.items():
            object.__setattr__(eff, name, v)
        self._bottom = self._bottom_line(t)
        self._planes = _facet_planes(t)
        #: Face sites (index -> sign, wall x, fillet radius, outline length), set by _sites.
        self._faces: dict[int, tuple[float, float, float, float]] = {}
        super().__init__(seed, eff, tag=tag)
        self._outline = self._outline_segments()
        self._check_marks()

    # --- the geometry (called by FibHalfGrid.__init__ in this order) ---------------------

    @staticmethod
    def _bottom_line(t: LiftoutTemplate) -> tuple[np.ndarray, np.ndarray] | None:
        """The bottom cut with its notch as a polyline (x, y), or None without a notch."""
        if t.bottom_cut_um <= 0.0 or t.bottom_notch_width_um <= 0.0:
            return None
        cut, d = t.bottom_cut_um * _UM, t.bottom_notch_depth_um * _UM
        wb = 0.5 * t.bottom_notch_width_um * _UM
        wt = 0.5 * (t.bottom_notch_top_um or t.bottom_notch_width_um) * _UM
        big = t.disc_diameter_um * _UM
        return (np.array([-big, -wb, -wt, wt, wb, big]),
                np.array([-cut, -cut, -cut + d, -cut + d, -cut, -cut]))  # fmt: skip

    def _wall(self, i: int) -> tuple[float, float, float]:
        """Wall i (0 left, 1 right): inner |x|, height there, tan of its top's slope (m)."""
        t = self.template
        return (t.wall_x_um[i] * _UM, t.wall_height_um[i] * _UM,
                math.tan(math.radians(t.wall_slope_deg[i])))  # fmt: skip

    def _wall_height_at(self, i: int, ax: float) -> float:
        wx, h, tn = self._wall(i)
        return h + max(ax - wx, 0.0) * tn

    def _draw_posts(self) -> dict[str, np.ndarray]:
        """The drawn posts (``self.drawn``, jittered as the half grid's) and the mount sites
        lamellae are drawn on (returned: the half grid's ``posts`` table, plus ``sides``,
        ``step_h``, ``step_w``, ``top_y`` and ``real``)."""
        t, s = self.template, self.spec
        xs = t.post_centres_um()
        n = len(xs)
        u = uniform_cols(hash_ints(self.key("post"), np.arange(max(n, 1))), 4)[:n]
        end = np.zeros(n, dtype=bool)
        if n >= 2:
            end[[0, -1]] = True
        base = np.array(xs, dtype=np.float64)
        w0 = np.where(end & (t.end_post_width_um > 0), t.end_post_width_um, t.post_width_um)
        h0 = np.where(end & (t.end_post_height_um > 0), t.end_post_height_um, t.post_height_um)
        shapes = [t.end_post_shape if (e and t.end_post_shape) else t.post_shape for e in end]
        notch = np.array([(t.end_post_notch_um if (e and t.end_post_notch_um) else t.post_notch_um)
                          if sh in ("v", "stepped") else 0.0
                          for e, sh in zip(end, shapes, strict=True)]) * _UM  # fmt: skip
        #: The template's posts before their jitter, as the spec's ``posts`` (effective_spec).
        self.nominal_posts = tuple((float(a), float(b), float(c))
                                   for a, b, c in zip(base, w0, h0, strict=True))  # fmt: skip
        x = (base + s.post_x_jitter_um * (2 * u[:, 0] - 1)) * _UM
        w = (w0 + s.post_width_jitter_um * (2 * u[:, 1] - 1)) * _UM
        h = (h0 + s.post_height_jitter_um * (2 * u[:, 2] - 1)) * _UM
        jit = s.post_draft_jitter_deg * (2 * u[:, 3] - 1)
        draft = np.maximum(np.radians(t.post_draft_deg + jit), 0.0)
        tan = np.tan(draft)
        is_step = np.array([sh == "stepped" for sh in shapes], dtype=bool)
        step_h = np.where(is_step, t.post_step_height_um, 0.0) * _UM
        step_w = np.where(is_step, t.post_step_width_um, 0.0) * _UM
        stepped = step_h > 0.0
        # root and tip half widths (a stepped post: its base's root, its finger's tip)
        hw0 = np.where(stepped, 0.5 * step_w + 0.5 * step_h * tan, 0.5 * w + 0.5 * h * tan)
        hw1 = np.where(stepped, 0.5 * w - 0.5 * (h - step_h) * tan, 0.5 * w - 0.5 * h * tan)
        notch = np.minimum(notch, 0.5 * (h - step_h))
        # a post the template stands on the floor between the walls stays there whatever its
        # jitter: its root fillet is held at the floor's end (a large jitter can
        # otherwise bring the first post of a ten-post grid too close to it). A post the jitter
        # leaves on the floor keeps its draw, and one the template itself puts off the floor is
        # left for _check_posts to refuse.
        lo, hi = self._floor_span()
        rf = t.post_root_fillet_um * _UM
        tan0 = math.tan(max(math.radians(t.post_draft_deg), 0.0))
        hw0_nom = np.where(stepped, 0.5 * step_w + 0.5 * step_h * tan0,
                           0.5 * w0 * _UM + 0.5 * h0 * _UM * tan0)  # fmt: skip
        on_floor = (base * _UM - hw0_nom - rf >= lo) & (base * _UM + hw0_nom + rf <= hi)
        held = np.minimum(np.maximum(x, lo + hw0 + rf), hi - hw0 - rf)
        x = np.where(on_floor, held, x)
        self.drawn = {
            "x": x, "w": w, "h": h, "draft": draft, "hw0": hw0, "hw1": hw1, "notch": notch,
            "step_h": step_h, "step_w": step_w, "shape": np.array(shapes, dtype=object),
        }  # fmt: skip
        self._check_posts()
        if t.mount == "posts":
            k = x.size
            sites = {**{q: self.drawn[q] for q in ("x", "w", "h", "draft", "hw0", "hw1",
                                                     "notch", "step_h", "step_w")},
                     "sides": np.full(k, LEFT | RIGHT | TOP), "top_y": np.full(k, np.nan),
                     "real": np.ones(k, dtype=bool)}  # fmt: skip
        else:
            sites = self._sites()
        self.lamella_capacity = int(sites["x"].size) * s.lamellae_per_post_max
        return sites

    def _sites(self) -> dict[str, np.ndarray]:
        """Mount sites of a grid whose lamellae do not go on posts: each recess side's
        outline, from the floor up its fillet and face to the top's round (a site of height
        that outline's length: a lamella's place on it is its arc length), and the floor
        between the fillets; or the membrane's free edge."""
        t = self.template
        rows: list[tuple[float, float, float, float, int, float]] = []  # x, w, h, hw1, sides, top
        self._faces.clear()
        if t.mount == "faces":
            rf, rr = t.wall_fillet_um * _UM, t.wall_round_um * _UM
            for i, sign in ((0, -1.0), (1, 1.0)):
                wx, hin, _ = self._wall(i)
                if wx <= 0.0 or hin <= 0.0:
                    continue
                length = 0.5 * math.pi * rf + max(hin - rr - rf, 0.0)
                self._faces[len(rows)] = (sign, wx, rf, length)
                rows.append((sign * wx, 0.0, length, 0.0, RIGHT if sign < 0 else LEFT,
                             math.nan))  # fmt: skip
            lo, hi = self._floor_span()
            if hi > lo:
                rows.append((0.5 * (lo + hi), hi - lo, 0.0, 0.5 * (hi - lo), TOP, 0.0))
        else:  # the membrane's free edge
            half = 0.5 * t.window_width_um * _UM
            rows.append((0.0, 2 * half, 0.0, half, TOP, 0.0))
        a = np.array(rows, dtype=np.float64).reshape(-1, 6)
        k = a.shape[0]
        return {"x": a[:, 0], "w": a[:, 1], "h": a[:, 2], "draft": np.zeros(k), "hw0": a[:, 3],
                "hw1": a[:, 3], "notch": np.zeros(k), "step_h": np.zeros(k),
                "step_w": np.zeros(k), "sides": a[:, 4].astype(np.int64), "top_y": a[:, 5],
                "real": np.zeros(k, dtype=bool)}  # fmt: skip

    def _floor_span(self) -> tuple[float, float]:
        """The flat floor between the walls' fillets, within the disc's chord."""
        t = self.template
        rf = t.wall_fillet_um * _UM
        half_chord = math.sqrt(max(self.r_disc**2 - self.c_disc**2, 0.0))
        lo = -self._wall(0)[0] + rf if self._wall(0)[0] > 0 else -half_chord
        hi = self._wall(1)[0] - rf if self._wall(1)[0] > 0 else half_chord
        for nx, _, c in getattr(self, "_planes", ()):  # a facet across the flat edge
            if nx > 1e-12:
                hi = min(hi, c / nx)
            elif nx < -1e-12:
                lo = max(lo, c / nx)
        return max(lo, -half_chord), min(hi, half_chord)

    def _check_posts(self) -> None:
        """Posts and the window on the floor between the walls, apart, within the disc."""
        t, D = self.template, self.drawn
        name = self.template_name
        lo, hi = self._floor_span()
        rf = t.post_root_fillet_um * _UM
        spans = []
        for k in range(D["x"].size):
            # the drawn posts, their jitter in: no slack for it on top (it counted the x
            # jitter twice)
            reach = float(D["hw0"][k]) + rf
            spans.append((float(D["x"][k]) - reach, float(D["x"][k]) + reach, f"post {k}"))
            if D["hw1"][k] <= 1.5 * t.post_tip_round_um * _UM:
                raise ValueError(f"liftout template {name!r}: post {k}'s tip is narrower than "
                                 "its rounding")  # fmt: skip
            if D["h"][k] - D["step_h"][k] <= 2.0 * rf:
                raise ValueError(f"liftout template {name!r}: post {k} is too short")
        if t.window_width_um > 0.0:
            half = 0.5 * t.window_width_um * _UM
            spans.append((-half, half, "the window"))
        spans.sort()
        for a, b, what in spans:
            if a < lo or b > hi:
                raise ValueError(f"liftout template {name!r}: {what} lies off the floor "
                                 "between the walls")  # fmt: skip
        for (_, b, wa), (a, _, wb) in itertools.pairwise(spans):
            if b >= a:
                raise ValueError(f"liftout template {name!r}: {wa} and {wb} overlap")
        if self._bottom is not None:
            bx, by = self._bottom
            y = float(by[1])
            half = math.sqrt(max(self.r_disc**2 - (y - self.c_disc) ** 2, 0.0))
            if float(bx[1]) <= -half or float(bx[4]) >= half:
                raise ValueError(f"liftout template {name!r}: the bottom notch is wider than "
                                 "the bottom cut")  # fmt: skip

    def _fillet(self, i: int) -> list[tuple[float, float, float]]:
        """Wall i's corner with the floor: one rounded corner, or for a fillet longer than
        the face leaves room for, the polygon circumscribing its quarter arc with each
        corner rounded at the fillet's radius (the arc itself: ``_Profile`` rounds a corner
        within half of each side)."""
        t = self.template
        wx, hin, _ = self._wall(i)
        sign = -1.0 if i == 0 else 1.0
        rf = t.wall_fillet_um * _UM
        if rf <= 0.0 or hin <= 0.0:
            return [(sign * wx, 0.0, rf)]
        room = hin - rf
        if room >= rf:
            return [(sign * wx, 0.0, rf)]
        half = math.atan2(max(room, 1e-3 * rf), rf)  # a corner's half turn that fits
        n = min(max(math.ceil(0.25 * math.pi / half), 1), _FILLET_CORNERS_MAX)
        cx, cy = sign * (wx - rf), rf
        r = rf / math.cos(0.25 * math.pi / n)
        out = []
        for j in range(n):  # from the face to the floor, left to right
            a = math.pi + (j + 0.5) * 0.5 * math.pi / n
            px, py = cx + r * math.cos(a), cy + r * math.sin(a)
            out.append((px if sign < 0 else 2 * cx - px, py, rf))
        return out if sign < 0 else out[::-1]

    def _build_profile(self) -> _Profile:
        """The top of the metal: walls (left and right apart), posts by shape, the window."""
        t, D = self.template, self.drawn
        big = self.r_disc + 2e-3
        rf, rt = t.post_root_fillet_um * _UM, t.post_tip_round_um * _UM
        rr = t.wall_round_um * _UM
        pts: list[tuple[float, float, float]] = []
        wx, hin, _ = self._wall(0)
        if wx > 0.0:
            pts.append((-big, self._wall_height_at(0, big), 0.0))
            if hin > 0.0:
                pts.append((-wx, hin, rr))
            pts += self._fillet(0)
        else:
            pts.append((-big, 0.0, 0.0))
        items: list[tuple[float, list[tuple[float, float, float]]]] = []
        for k in range(D["x"].size):
            items.append((float(D["x"][k]), self._post_points(k, rf, rt)))
        if t.window_width_um > 0.0:
            a, d = 0.5 * t.window_width_um * _UM, t.window_depth_um * _UM
            items.append((0.0, [(-a, 0.0, 0.0), (-a, -d, 0.0), (a, -d, 0.0), (a, 0.0, 0.0)]))
        for _, p in sorted(items, key=lambda it: it[0]):
            pts += p
        wx, hin, _ = self._wall(1)
        if wx > 0.0:
            pts += self._fillet(1)
            if hin > 0.0:
                pts.append((wx, hin, rr))
            pts.append((big, self._wall_height_at(1, big), 0.0))
        else:
            pts.append((big, 0.0, 0.0))
        return _Profile(pts)

    def _post_points(self, k: int, rf: float, rt: float) -> list[tuple[float, float, float]]:
        D = self.drawn
        x, w, h = float(D["x"][k]), float(D["w"][k]), float(D["h"][k])
        tan = math.tan(float(D["draft"][k]))
        shape, nd = str(D["shape"][k]), float(D["notch"][k])
        sh, sw = float(D["step_h"][k]), float(D["step_w"][k])
        tip = rt
        if shape == "round":
            tip = 0.5 * w  # the _Profile caps it to what fits: a half-round tip
        if sh > 0.0:
            b0, b1 = 0.5 * sw + 0.5 * sh * tan, 0.5 * sw - 0.5 * sh * tan
            f0, f1 = 0.5 * w + 0.5 * (h - sh) * tan, 0.5 * w - 0.5 * (h - sh) * tan
            left = [(x - b0, 0.0, rf), (x - b1, sh, rt), (x - f0, sh, rf), (x - f1, h, tip)]
        else:
            h0, h1 = 0.5 * w + 0.5 * h * tan, 0.5 * w - 0.5 * h * tan
            left = [(x - h0, 0.0, rf), (x - h1, h, tip)]
        right = [(2 * x - px, py, r) for px, py, r in reversed(left)]
        mid = [(x, h - nd, 0.0)] if nd > 0.0 else []
        return left + mid + right

    def _build_dots(self) -> dict[str, np.ndarray]:
        """The label dots under the posts and the circular marks, as the half grid's dots
        table (``hole``: cut through), plus ``kind`` and ``group`` (a mark's group, -1)."""
        t, D = self.template, self.drawn
        xs, ys, rs, post, slot, through, kind = [], [], [], [], [], [], []
        pitch = t.label_dot_pitch_um * _UM
        for k, lay in zip(range(D["x"].size), t.label_dots, strict=False):
            for j, (dx, dy) in enumerate(lay):
                xs.append(float(D["x"][k]) + dx * pitch)
                ys.append(-(t.label_dot_first_row_um * _UM + dy * pitch))
                rs.append(0.5 * t.label_dot_diameter_um * _UM)
                post.append(k)
                slot.append(j)
                through.append(bool(t.label_dot_through))
                kind.append("dot")
        self._circle_of: dict[int, int] = {}
        for m_i, m in enumerate(t.marks):
            if m.kind != "circle":
                continue
            self._circle_of[m_i] = len(xs)
            xs.append(m.x_um * _UM)
            ys.append(m.y_um * _UM)
            rs.append(0.5 * m.size_um * _UM)
            post.append(m.post)
            slot.append(m_i)
            through.append(bool(m.through))
            kind.append("mark")
        n = len(xs)
        return {
            "x": np.array(xs, dtype=np.float64), "y": np.array(ys, dtype=np.float64),
            "r": np.array(rs, dtype=np.float64), "post": np.array(post, dtype=np.int64),
            "slot": np.array(slot, dtype=np.int64), "hole": np.array(through, dtype=bool),
            "through": np.array(through, dtype=bool), "floor_nm": np.zeros(n),
            "kind": np.array(kind, dtype=object), "group": np.full(n, -1, dtype=np.int64),
        }  # fmt: skip

    def _build_numeral(self) -> list[np.ndarray]:
        """The marks: post labels and the template's marks as labelled groups
        (``self.groups``); returns the through cuts' convex polygons (the half grid's
        ``strokes``, which its inside test cuts) and keeps each group's cut boundary
        (``_Group.edges``; all of them: ``self.cut_segments``) for the edges."""
        t, D = self.template, self.drawn
        groups: list[_Group] = []
        for k, ch in enumerate(t.post_labels):
            if ch == " " or k >= D["x"].size:
                continue
            m = Mark(kind="text", role="post_label", x_um=float(D["x"][k]) / _UM,
                     y_um=t.post_label_y_um, size_um=t.post_label_height_um,
                     stroke_um=t.post_label_stroke_um, width_scale=t.post_label_width_scale,
                     text=ch, through=t.post_label_through, post=k,
                     counters=t.post_label_counters,
                     bridge_um=t.post_label_bridge_um)  # fmt: skip
            g = _Group("post_label", {"glyph": ch, "post": k}, ("post_label", k))
            self._add_mark(g, m, -1)
            groups.append(g)
        named: dict[str, _Group] = {}
        for m_i, m in enumerate(t.marks):
            cls, attrs = _mark_class(m)
            if m.group and m.group in named:
                g = named[m.group]  # one label: its glyphs read in the marks' order
                g.attrs["glyph"] = g.attrs.get("glyph", "") + attrs.get("glyph", "")
            else:
                g = _Group(cls, dict(attrs), ("mark", m_i))
                if m.group:
                    named[m.group] = g
                    g.attrs["group"] = m.group
                groups.append(g)
            self._add_mark(g, m, m_i)
        d = self.dots
        for gi, g in enumerate(groups):
            g.attrs["through"] = int(g.cut_any)
            if g.cut_any and g.eng_any:
                g.attrs["engraved"] = 1
            for c in g.circles:
                self.dots["group"][c] = gi
            pts = g.cut_shapes + g.eng_shapes + [
                np.array([[d["x"][c] - d["r"][c], d["y"][c] - d["r"][c]],
                          [d["x"][c] + d["r"][c], d["y"][c] + d["r"][c]]])
                for c in g.circles
            ]  # fmt: skip
            allp = np.concatenate(pts) if pts else np.zeros((1, 2))
            g.box = (float(allp[:, 0].min()), float(allp[:, 1].min()),
                     float(allp[:, 0].max()), float(allp[:, 1].max()))  # fmt: skip
            g.edges = _seg_array([e for edges in _clusters(g.units) for e in edges])
            g.verts, g.boxes = _convex_parts(g.cut_shapes)
        self.groups = groups
        self.cut_groups = [gi for gi, g in enumerate(groups) if g.units]
        self.cut_segments = (np.concatenate([g.edges for g in groups]) if groups
                             else np.zeros((0, 2, 2)))  # fmt: skip
        return [q for g in groups for q in g.cut_shapes]

    def _add_mark(self, g: _Group, m: Mark, m_i: int) -> None:
        """Put a mark's geometry into its group: a cut glyph or polygon as a unit (its
        convex parts and boundary), an engraved one as its pieces (a glyph also as its
        strokes' centre lines), a circle by its index (already in the dots table)."""
        cut = bool(m.through)
        if cut:
            g.cut_any = True
        else:
            g.eng_any = True
        if m.kind == "text":
            stroke = m.stroke_um * _UM
            off = np.array([m.x_um * _UM, m.y_um * _UM])
            geo = _text_geometry(m.text, m.size_um * _UM, stroke, m.width_scale, m.spacing,
                                 m.angle_deg, cut, m.counters, m.bridge_um * _UM)  # fmt: skip
            for strokes, shapes, edges in geo:
                if cut:
                    g.units.append(_Unit([q + off for q in shapes], [e + off for e in edges]))
                else:
                    g.eng_shapes += [q + off for q in shapes]
                    a, b = stroke_segments([st + off for st in strokes])
                    g.eng_segs.append((a, b, stroke))
        elif m.kind == "circle":
            g.circles.append(self._circle_of[m_i])
        else:
            poly = _mark_polygon(m)
            if cut:
                ring = [np.array([a, b]) for a, b in zip(poly, np.roll(poly, -1, axis=0),
                                                         strict=True)]  # fmt: skip
                g.units.append(_Unit([poly], ring))
            else:
                g.eng_polys.append(poly)
                g.eng_shapes.append(poly)

    def _bottom_at(self, x: np.ndarray) -> np.ndarray:
        """The bottom of the metal at x (the cut line with its notch); -inf without a cut."""
        if self._bottom is not None:
            return np.interp(x, *self._bottom)
        return np.full(np.shape(x), -self.cut if self.cut > 0.0 else -np.inf)

    def _in_facets(self, x: np.ndarray, y: np.ndarray, margin: float = 0.0) -> np.ndarray:
        ok = np.ones(np.shape(x), dtype=bool)
        for nx, ny, c in self._planes:
            ok &= nx * x + ny * y <= c - margin
        return ok

    def _outline_segments(self) -> np.ndarray:
        """The straight parts of the carrier's outline below the flat edge: the bottom cut
        (with its notch) and the facets, each within the disc and the others (k, 2, 2)."""
        r, cy = self.r_disc, self.c_disc
        planes = self._planes
        segs = []
        if self.cut > 0.0:
            half = math.sqrt(max(r * r - (self.cut + cy) ** 2, 0.0))
            if self._bottom is not None:
                bx, by = self._bottom
                xs, ys = np.array([-half, *bx[1:5], half]), np.array([-self.cut, *by[1:5],
                                                                       -self.cut])  # fmt: skip
            else:
                xs, ys = np.array([-half, half]), np.array([-self.cut, -self.cut])
            for i in range(xs.size - 1):
                got = _clip_seg(np.array([xs[i], ys[i]]), np.array([xs[i + 1], ys[i + 1]]),
                                planes)  # fmt: skip
                if got is not None:
                    segs.append(got)
        floor = np.array([[0.0, 1.0, 0.0]])  # below the flat edge
        bottom = np.array([[0.0, -1.0, self.cut]]) if self.cut > 0.0 else np.zeros((0, 3))
        for k, (nx, ny, c) in enumerate(planes):
            dist = c - (ny * cy)  # from the disc's centre
            if dist >= r:
                continue
            beta = math.acos(dist / r)
            ang = math.atan2(ny, nx)
            a = np.array([r * math.cos(ang - beta), cy + r * math.sin(ang - beta)])
            b = np.array([r * math.cos(ang + beta), cy + r * math.sin(ang + beta)])
            others = np.concatenate([np.delete(planes, k, axis=0), floor, bottom])
            got = _clip_seg(a, b, others)
            if got is not None:
                segs.append(got)
        return _seg_array([np.array(sg) for sg in segs])

    def _check_marks(self) -> None:
        """Every mark within the carrier's outline (``_MARK_MARGIN`` inside it) and every
        through cut clear of the others (their boundaries are drawn apart)."""
        name = self.template_name
        px, py = self.profile.polyline(-self.r_disc, self.r_disc, 1e-8)
        m = _MARK_MARGIN
        d = self.dots
        a = np.linspace(0.0, 2 * math.pi, 33)
        xs = [d["x"][k] + d["r"][k] * np.cos(a) for k in range(d["x"].size)]
        ys = [d["y"][k] + d["r"][k] * np.sin(a) for k in range(d["x"].size)]
        for g in self.groups:
            xs += [poly[:, 0] for poly in g.cut_shapes + g.eng_shapes]
            ys += [poly[:, 1] for poly in g.cut_shapes + g.eng_shapes]
        if xs:
            x, y = np.concatenate(xs), np.concatenate(ys)
            ok = np.hypot(x, y - self.c_disc) <= self.r_disc - m
            ok &= y <= np.interp(x, px, py) - m
            ok &= y >= self._bottom_at(x) + m
            ok &= self._in_facets(x, y, m)
            if not np.all(ok):
                raise ValueError(f"liftout template {name!r}: a mark lies off the carrier "
                                 f"(within {m / _UM:g} um of its outline)")  # fmt: skip
        boxes = []
        for g in self.groups:
            if g.units:  # its cut parts' box (its circles are checked apart)
                pts = np.concatenate(g.cut_shapes)
                boxes.append(((pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(),
                               pts[:, 1].max()), f"mark {g.attrs}"))  # fmt: skip
        boxes += [((d["x"][k] - d["r"][k], d["y"][k] - d["r"][k], d["x"][k] + d["r"][k],
                    d["y"][k] + d["r"][k]), f"circle {k}")
                  for k in range(d["x"].size) if d["hole"][k]]  # fmt: skip
        for i, (a, wa) in enumerate(boxes):
            for b, wb in boxes[i + 1:]:
                if a[0] - m < b[2] and b[0] - m < a[2] and a[1] - m < b[3] and b[1] - m < a[3]:
                    raise ValueError(f"liftout template {name!r}: {wa} and {wb} overlap")

    def _inside(self, x: np.ndarray, y: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        ok = super()._inside(x, y, px, py)
        if self._bottom is not None:
            ok &= y >= np.interp(x, *self._bottom)
        return ok & self._in_facets(x, y)

    # --- the window and electrodes ------------------------------------------------------

    @property
    def window(self) -> dict[str, Any] | None:
        """The membrane window (its rectangle, phase and nm) and the electrodes (each a pad
        and a lead polygon), world metres; None without a membrane."""
        if getattr(self, "_window", None) is None:
            self._window = self._build_window()
        return self._window or None

    def _build_window(self) -> dict[str, Any]:
        t = self.template
        if t.window_width_um <= 0.0 or t.membrane_nm <= 0.0:
            return {}
        a, d = 0.5 * t.window_width_um * _UM, t.window_depth_um * _UM
        rect = np.array([[-a, -d], [a, -d], [a, 0.0], [-a, 0.0]])
        el = []
        n = t.electrode_count
        pw, ph = (v * _UM for v in t.electrode_pad_um)
        top = t.electrode_pad_top_um * _UM
        for k in range(n):
            xp = (k - 0.5 * (n - 1)) * t.electrode_pad_pitch_um * _UM
            xt = (k - 0.5 * (n - 1)) * t.electrode_tip_pitch_um * _UM
            yt = -t.electrode_tip_depth_um * _UM
            lw, tw = 0.5 * t.electrode_lead_um * _UM, 0.5 * t.electrode_tip_um * _UM
            pad = np.array([[xp - pw / 2, -top - ph], [xp + pw / 2, -top - ph],
                            [xp + pw / 2, -top], [xp - pw / 2, -top]])  # fmt: skip
            lead = _ccw(np.array([[xp - lw, -top], [xp + lw, -top], [xt + tw, yt], [xt - tw, yt]]))
            el.append({"index": k, "pad": pad, "lead": lead})
        return {"rect": rect, "phase": t.membrane_phase, "nm": t.membrane_nm,
                "electrode_phase": t.electrode_phase, "electrode_nm": t.electrode_nm,
                "electrodes": el}  # fmt: skip

    # --- lamellae on any layout ---------------------------------------------------------

    def _face_point(
        self, k: int, s: float
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """The point of face site k at arc length s from the floor (up its fillet, then its
        face) and the outward normal there (into the recess)."""
        sign, wx, rf, _ = self._faces[k]
        arc = 0.5 * math.pi * rf
        if s < arc and rf > 0.0:
            phi = s / rf
            cx, cy = sign * (wx - rf), rf
            nx, ny = -sign * math.sin(phi), math.cos(phi)  # towards the fillet's centre
            return (cx - rf * nx, cy - rf * ny), (nx, ny)
        return (sign * wx, rf + (s - arc)), (-sign, 0.0)

    def _flank(
        self, k: int, side: float, y: float
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """The flank point of mount site k at height y and its outward normal; a side the
        site does not offer is mirrored to the one it does (a face has one side, and y is
        the arc length along it); a stepped post's flank is its base's below the step and
        its finger's above."""
        P = self.posts
        if not P["real"][k] and k in self._faces:
            return self._face_point(k, y)
        sides = int(P["sides"][k])
        want = RIGHT if side > 0 else LEFT
        if not sides & want and sides & (LEFT | RIGHT):
            side = -side
        d = float(P["draft"][k])
        sh = float(P["step_h"][k])
        if sh > 0.0 and y < sh:
            hw = 0.5 * float(P["step_w"][k]) + (0.5 * sh - y) * math.tan(d)
        elif sh > 0.0:
            hw = 0.5 * float(P["w"][k]) + (0.5 * (float(P["h"][k]) + sh) - y) * math.tan(d)
        else:
            hw = 0.5 * float(P["w"][k]) + (0.5 * float(P["h"][k]) - y) * math.tan(d)
        return (float(P["x"][k]) + side * hw, y), (side * math.cos(d), math.sin(d))

    def _face_range(self, k: int, y: float) -> tuple[float, float]:
        """The stretch (y0, y1) of site k's flank that holds height y: a stepped post's
        base or finger, clear of the fillets and the tip's rounding; a face's whole
        outline (its fillet is smooth)."""
        t, P = self.template, self.posts
        if not P["real"][k]:
            return (0.0, float(P["h"][k]))
        rf, rt = t.post_root_fillet_um * _UM, t.post_tip_round_um * _UM
        h, sh = float(P["h"][k]), float(P["step_h"][k])
        if sh > 0.0:
            return (rf, sh - rt) if y < sh else (sh + rf, h - rt)
        return (rf, h - rt)

    def _place(
        self,
        i: int,
        k: int,
        u: np.ndarray,
        extent: float,
        used: dict[int, list[tuple[str, float, float]]],
    ) -> tuple[str, tuple[float, float], tuple[float, float]] | None:
        """Where lamella ``i`` of ``extent`` sits on mount site ``k``: as the half grid's
        ``_place`` (its drawn face and height, else the other side, else hashed others,
        ``lamella_min_gap_um`` apart), on the sides the site offers, kept on one flat stretch
        of a face (never across a step or a fillet) or on its top."""
        s, P = self.spec, self.posts
        h = float(P["h"][k])
        sides = int(P["sides"][k])
        gap = s.lamella_min_gap_um * _UM
        taken = used.setdefault(k, [])
        retry = uniform_cols(hash_ints(self.key("lamella_place"), i, np.arange(8)), 1)[:, 0]
        can_side = bool(sides & (LEFT | RIGHT))
        top = bool(sides & TOP) and (not can_side or u[50] < s.lamella_top_fraction)
        if top:
            cands = [("top", t) for t in (float(u[2]), *retry.tolist())]
        else:
            first = "right" if u[1] < s.lamella_right_fraction else "left"
            other = "left" if first == "right" else "right"
            ok = [sd for sd in (first, other) if sides & (RIGHT if sd == "right" else LEFT)]
            cands = [(sd, float(u[2])) for sd in ok]
            cands += [(sd, t) for t in retry.tolist() for sd in ok]
        for side, t in cands:
            if side == "top":
                half = max(float(P["hw1"][k]) - 0.5 * extent - gap, 0.0)
                pos = float(P["x"][k]) + (2.0 * t - 1.0) * half
            else:
                pos = (s.lamella_height_frac[0] + t * np.ptp(s.lamella_height_frac)) * h
                y0, y1 = self._face_range(k, pos)
                lo, hi = y0 + 0.5 * extent, y1 - 0.5 * extent
                if hi < lo:
                    continue
                pos = min(max(pos, lo), hi)
            if any(sd == side and abs(p - pos) < 0.5 * (e + extent) + gap for sd, p, e in taken):
                continue
            taken.append((side, pos, extent))
            if side == "top":
                ty = float(P["top_y"][k])
                if math.isnan(ty):
                    px, py = self.profile.polyline(pos - 1e-7, pos + 1e-7, 1e-10)
                    ty = float(np.interp(pos, px, py))
                return side, (pos, ty), (0.0, 1.0)
            anchor, normal = self._flank(k, 1.0 if side == "right" else -1.0, pos)
            return side, anchor, normal
        return None

    def _draw_debris(self) -> list[dict[str, Any]]:
        """Debris wisps hang off the flanks of the mount sites that have flanks."""
        P = self.posts
        return [d for d in super()._draw_debris() if int(P["sides"][d["post"]]) & (LEFT | RIGHT)]

    # --- the World protocol -------------------------------------------------------------

    def phases(self) -> tuple[str, ...]:
        keys = list(super().phases())
        win = self.window
        if win:
            keys.append(win["phase"])
            if win["electrodes"]:
                keys.append(win["electrode_phase"])
        return tuple(dict.fromkeys(keys))

    def extent_m(self) -> tuple[float, float, float, float]:
        r, c = self.r_disc, self.c_disc
        y0 = c - r if self.cut <= 0.0 else max(c - r, -self.cut)
        tops = [0.0] + [float(h) for h in self.drawn["h"]]
        for i in (0, 1):
            if self._wall(i)[0] > 0.0:
                tops.append(self._wall_height_at(i, r))
        reach = max([L.reach for L in self.lamellae] + [self.spec.lamella_reach_um[1] * _UM])
        return (-r, y0, r, min(c + r, max(tops) + reach + 20 * _UM))

    def render(self, grid: Grid) -> MaterialMap:
        return _LiftoutRender(self, grid).run_and_release()

    def effective_spec(self) -> dict[str, Any]:
        """The carrier this world shows in place of the drawn spec's (the optional
        ``effective_spec()`` hook: a view sampler records it as
        ``meta["world_spec_effective"]``, beside the drawn phase, disc and posts of the
        carrier the template replaced). The template's name; the phase,
        thickness, opaque thickness, disc, chord offset and bottom cut the world carries;
        the template's posts (before their jitter, (x_um, width_um, height_um) each, as the
        spec's ``posts``), their draft and roundings, its walls' fillet and its label dots,
        in the spec's own form; and None for the drawn carrier fields the template replaces
        by something of another form (``_NO_SPEC_FORM``: walls set apart left and right,
        post notches by shape, engraved dots, its marks for the numeral).
        ``meta["world_spec"]`` stays the drawn spec, which rebuilds this world exactly (its
        ``liftout`` holds the template)."""
        s, t = self.spec, self.template
        out: dict[str, Any] = {"template": self.template_name}
        out.update({name: getattr(s, name) for name in _CARRIER_FIELDS})
        out.update(
            posts=[list(p) for p in self.nominal_posts],
            post_draft_deg=t.post_draft_deg,
            post_root_fillet_um=t.post_root_fillet_um,
            post_tip_round_um=t.post_tip_round_um,
            wall_fillet_um=t.wall_fillet_um,
            label_dots=[[list(xy) for xy in lay] for lay in t.label_dots],
            label_dot_diameter_um=t.label_dot_diameter_um,
            label_dot_pitch_um=t.label_dot_pitch_um,
            label_dot_first_row_um=t.label_dot_first_row_um,
            label_dot_kind="hole" if t.label_dot_through else None,
        )
        out.update(dict.fromkeys(_NO_SPEC_FORM))
        return out

    def _build_placement(self) -> tuple[np.ndarray, np.ndarray]:
        """Placement boxes: lamellae, the drawn posts' flanks (and the recess's faces), the
        floor between them (and the window), the marks, the carrier."""
        s, D, P = self.spec, self.drawn, self.posts
        boxes: list[tuple[float, float, float, float]] = []
        weights: list[float] = []

        def add(group: list[tuple[float, float, float, float]], total: float) -> None:
            if group and total > 0.0:
                boxes.extend(group)
                weights.extend([total / len(group)] * len(group))

        add([L.box() for L in self.lamellae], s.placement_lamella_weight)
        band = 2 * _UM
        flanks = []
        for k in range(D["x"].size):
            for sign in (-1.0, 1.0):
                xr = D["x"][k] + sign * D["hw0"][k]
                xt = D["x"][k] + sign * D["hw1"][k]
                flanks.append((min(xr, xt) - band, -band, max(xr, xt) + band, D["h"][k] + band))
        for k in self._faces:
            pts = np.array([self._face_point(k, sv)[0]
                            for sv in np.linspace(0.0, float(P["h"][k]), 9)])  # fmt: skip
            flanks.append((pts[:, 0].min() - band, pts[:, 1].min() - band,
                           pts[:, 0].max() + band, pts[:, 1].max() + band))  # fmt: skip
        add(flanks, s.placement_flank_weight)
        lo, hi = self._floor_span()
        stops = [lo]
        for k in np.argsort(D["x"], kind="stable"):
            stops += [D["x"][k] - D["hw0"][k], D["x"][k] + D["hw0"][k]]
        stops.append(hi)
        edges = [(a, -band, b, band) for a, b in zip(stops[0::2], stops[1::2], strict=True)
                 if b - a > 2 * band]  # fmt: skip
        win = self.window
        if win:
            r = win["rect"]
            edges.append((r[:, 0].min(), r[:, 1].min(), r[:, 0].max(), r[:, 1].max()))
        add(edges, s.placement_edge_weight)
        marks = []
        d = self.dots
        for k in range(d["x"].size):
            r = d["r"][k]
            x, y = d["x"][k], d["y"][k]
            marks.append((x - 2 * r, y - 2 * r, x + 2 * r, y + 2 * r))
        marks += [g.box for g in self.groups if g.units or g.eng_shapes]
        add(marks, s.placement_mark_weight)
        x0, y0, x1, y1 = self.extent_m()
        top = max([0.0] + [float(h) for h in D["h"]])
        add([(x0, y0, x1, min(y1, max(top, 0.0) + band))], s.placement_carrier_weight)
        if not boxes:
            boxes, weights = [self.extent_m()], [1.0]
        return np.array(boxes, dtype=np.float64), np.array(weights, dtype=np.float64)


def _clusters(units: list[_Unit]) -> list[list[np.ndarray]]:
    """The boundary segments of a group's cuts, cluster by cluster: a unit whose box meets
    no other keeps its own boundary; units whose boxes meet each keep the parts of theirs
    outside the others' cuts."""
    boxes = [u.box() for u in units]
    parent = list(range(len(units)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(units)):
        for j in range(i + 1, len(units)):
            a, b = boxes[i], boxes[j]
            if a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]:
                parent[root(i)] = root(j)
    members: dict[int, list[int]] = {}
    for i in range(len(units)):
        members.setdefault(root(i), []).append(i)
    out = []
    for idx in members.values():
        for i in idx:
            others = [q for j in idx if j != i for q in units[j].shapes]
            out.append(clip_segments(units[i].edges, others, inside=False) if others
                       else units[i].edges)  # fmt: skip
    return out


@functools.lru_cache(maxsize=512)
def _text_geometry(
    text: str, height: float, stroke: float, width_scale: float, spacing: float,
    angle_deg: float, cut: bool, counters: str, bridge: float,
) -> tuple[tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]], ...]:  # fmt: skip
    """A line of text centred on the origin: per glyph its strokes, its convex parts (cut:
    the pieces and the filled counters; engraved: the pieces) and, cut, its boundary
    (cached: worlds of one template share their lettering; callers translate copies, never
    edit these)."""
    out = []
    ang = math.radians(angle_deg)
    for strokes in text_strokes(text, 0.0, 0.0, height, stroke, width_scale, spacing):
        if not strokes:
            continue
        if cut:
            strokes, pieces, fill, edges = glyph_cut(strokes, stroke, counters, bridge)
            shapes = pieces + fill
        else:
            shapes, edges = [_ccw(q) for q in stroke_quads(strokes, stroke)], []
        if angle_deg:
            strokes = [_rotate(st, 0.0, 0.0, ang) for st in strokes]
            shapes = [_rotate(q, 0.0, 0.0, ang) for q in shapes]
            edges = [_rotate(e, 0.0, 0.0, ang) for e in edges]
        out.append((strokes, shapes, edges))
    return tuple(out)


# ---------------------------------------------------------------------------------------------
# one render
# ---------------------------------------------------------------------------------------------


class _LiftoutRender(_Render):
    """The half grid's render with the template's cuts, window, electrodes and labels."""

    w: TemplateFibHalfGrid

    def _carrier(self) -> None:
        """The half grid's ``_carrier`` with every through cut (dots, circles, the marks'
        polygons) taken out and their boundaries as edges."""
        w, s, p = self.w, self.s, self.p
        x0, y0, x1, y1 = self.bounds
        ex = w.extent_m()
        wall_hi = w.wall_m * (1.0 + 3.0 * s.edge_wall_cv)
        reach = 0.75 * p + wall_hi + w.stray_m
        self._cut_px: dict[int, np.ndarray] = {}
        self._cut_edge_px: dict[int, np.ndarray] = {}
        if x1 < ex[0] - reach or x0 > ex[2] + reach or y1 < ex[1] - reach or y0 > ex[3] + reach:
            return
        px_, py_ = w.profile.polyline(x0 - 2 * reach, x1 + 2 * reach, _ARC_TOL_PX * p)
        X, Y = self.X.ravel(), self.Y.ravel()
        corners = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]])
        dc = np.hypot(corners[:, 0], corners[:, 1] - w.c_disc)
        near_x = min(max(0.0, x0), x1)
        near_y = min(max(w.c_disc, y0), y1)
        dmin = math.hypot(near_x, near_y - w.c_disc)
        inside = np.ones(self.npix, dtype=bool)
        sel = (px_ >= x0 - 2 * reach) & (px_ <= x1 + 2 * reach)
        ends = np.interp([x0 - 2 * reach, x1 + 2 * reach], px_, py_)
        top_lo = float(min(ends.min(), py_[sel].min(initial=np.inf)))
        top_hi = float(max(ends.max(), py_[sel].max(initial=-np.inf)))
        if y0 > top_hi:
            inside[:] = False
        elif y1 >= top_lo:
            inside &= Y <= np.interp(X, px_, py_)
        if dmin > w.r_disc:
            inside[:] = False
        elif float(dc.max()) > w.r_disc:
            inside &= np.hypot(X, Y - w.c_disc) <= w.r_disc
        if w.cut > 0.0:
            if w._bottom is not None:
                if y0 < float(w._bottom[1].max()):
                    inside &= Y >= np.interp(X, *w._bottom)
            elif y0 < -w.cut:
                inside &= Y >= -w.cut
        for nx, ny, c in w._planes:
            if float(np.max(nx * corners[:, 0] + ny * corners[:, 1])) > c:
                inside &= nx * X + ny * Y <= c
        dots, groups = self._cuts_near(reach)
        d = w.dots
        for k in dots:
            r = d["r"][k]
            sub = self._sub((d["x"][k] - r, d["y"][k] - r, d["x"][k] + r, d["y"][k] + r))
            if sub is not None:
                fl, xs, ys = sub
                inside[fl[(xs - d["x"][k]) ** 2 + (ys - d["y"][k]) ** 2 <= r * r]] = False
        for gi in groups:
            fl = self._in_convex(w.groups[gi].verts, w.groups[gi].boxes)
            inside[fl] = False
            self._cut_px[gi] = fl
        self._edges(inside, px_, py_, reach, dots, groups)

    def _rows(self, row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The pixel rows whose centres convex polygons (vertex rows ``row``, (n, K), pixel
        coordinates) reach: each row's polygon and the row."""
        r0 = np.maximum(np.ceil(row.min(axis=1) - 0.5), 0).astype(np.int64)
        r1 = np.minimum(np.floor(row.max(axis=1) - 0.5), self.g.ny - 1).astype(np.int64)
        nr = np.maximum(r1 - r0 + 1, 0)
        pp = np.repeat(np.arange(row.shape[0]), nr)
        return pp, r0[pp] + (np.arange(pp.size) - np.repeat(np.cumsum(nr) - nr, nr))

    @staticmethod
    def _spans(
        col: np.ndarray, row: np.ndarray, pp: np.ndarray, rr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Where row rr's centre line crosses convex polygon pp (vertices ``col``, ``row``,
        pixel coordinates): the span (lo, hi) of x it holds (inf, -inf: none)."""
        yc = rr + 0.5
        lo, hi = np.full(pp.size, np.inf), np.full(pp.size, -np.inf)
        k = col.shape[1]
        for e in range(k):
            ya, yb = row[pp, e], row[pp, (e + 1) % k]
            xa, xb = col[pp, e], col[pp, (e + 1) % k]
            span = (np.minimum(ya, yb) <= yc) & (yc <= np.maximum(ya, yb)) & (ya != yb)
            x = xa + (yc - ya) * (xb - xa) / np.where(span, yb - ya, 1.0)
            lo = np.where(span, np.minimum(lo, x), lo)
            hi = np.where(span, np.maximum(hi, x), hi)
        return lo, hi

    def _cols(self, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The columns (j0, j1, inclusive) whose centres lie in spans [lo, hi], in the view
        (j1 < j0: none)."""
        with np.errstate(invalid="ignore"):
            j0 = np.maximum(np.ceil(lo - 0.5), 0.0)
            j1 = np.minimum(np.floor(hi - 0.5), self.g.nx - 1.0)
        bad = ~(np.isfinite(j0) & np.isfinite(j1))
        j0, j1 = np.where(bad, 0.0, j0).astype(np.int64), np.where(bad, -1.0, j1).astype(np.int64)
        return j0, j1

    def _expand(
        self, rr: np.ndarray, j0: np.ndarray, j1: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The flat pixels of row spans (rr, j0..j1), and each one's span."""
        n = np.maximum(j1 - j0 + 1, 0)
        span = np.repeat(np.arange(rr.size), n)
        off = np.arange(span.size) - np.repeat(np.cumsum(n) - n, n)
        return rr[span] * self.g.nx + j0[span] + off, span

    def _in_convex(self, verts: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """Flat indices (each once) of the pixels whose centres lie in any of these convex
        polygons (``_convex_parts``): per polygon and pixel row, the span of columns it
        holds (the row's crossings with its edges, in pixel coordinates), all polygons at
        once, the spans summed into one block of the view."""
        b, g = self.bounds, self.g
        vis = np.flatnonzero((boxes[:, 2] >= b[0]) & (boxes[:, 0] <= b[2])
                             & (boxes[:, 3] >= b[1]) & (boxes[:, 1] <= b[3]))  # fmt: skip
        none = np.zeros(0, dtype=np.int64)
        if vis.size == 0:
            return none
        col, row = g.world_to_pixel(verts[vis, :, 0], verts[vis, :, 1])
        pp, rr = self._rows(row)
        j0, j1 = self._cols(*self._spans(col, row, pp, rr))
        ok = j1 >= j0
        if not np.any(ok):
            return none
        rr, j0, j1 = rr[ok], j0[ok], j1[ok]
        R0, C0 = int(rr.min()), int(j0.min())
        nrow, wd = int(rr.max()) - R0 + 1, int(j1.max()) - C0 + 2
        base = (rr - R0) * wd
        d = (np.bincount(base + j0 - C0, minlength=nrow * wd)
             - np.bincount(base + j1 + 1 - C0, minlength=nrow * wd))  # fmt: skip
        ii, jj = np.nonzero(np.cumsum(d.reshape(nrow, wd), axis=1)[:, : wd - 1] > 0)
        return (ii + R0) * g.nx + (jj + C0)

    def _cuts_near(self, reach: float) -> tuple[list[int], list[int]]:
        """The through dots and the groups with cut parts within ``reach`` of the view."""
        b, w = self.bounds, self.w
        d = w.dots
        dots = []
        for k in np.flatnonzero(d["hole"]):
            r = d["r"][k] + reach
            if (d["x"][k] + r > b[0] and d["x"][k] - r < b[2] and d["y"][k] + r > b[1]
                    and d["y"][k] - r < b[3]):  # fmt: skip
                dots.append(int(k))
        groups = []
        for gi in w.cut_groups:
            box = w.groups[gi].box
            if (box[2] + reach > b[0] and box[0] - reach < b[2] and box[3] + reach > b[1]
                    and box[1] - reach < b[3]):  # fmt: skip
                groups.append(gi)
        return dots, groups

    def _edges(  # type: ignore[override]
        self,
        inside: np.ndarray,
        px_: np.ndarray,
        py_: np.ndarray,
        reach: float,
        dots: list[int],
        groups: list[int],
    ) -> None:
        """The half grid's ``_edges`` with the bottom's notch and each group's cut boundary
        as a batch of segments (the pixels whose nearest edge is a group's are kept for its
        label)."""
        w, s, g, p = self.w, self.s, self.g, self.p
        reach_px = reach / p
        parts = []
        x0, _, x1, _ = self.bounds
        sa, sb, arcs = w.profile.pieces(x0 - 2 * reach, x1 + 2 * reach)
        keep = (np.maximum(sa[:, 0], sb[:, 0]) >= x0 - reach) & (
            np.minimum(sa[:, 0], sb[:, 0]) <= x1 + reach
        )
        if np.any(keep):
            a, b = self._clip_to_disc(sa[keep], sb[keep])
            if w._planes.size and a.size:
                got = [_clip_seg(p, q, w._planes) for p, q in zip(a, b, strict=True)]
                a = np.array([sg[0] for sg in got if sg is not None]).reshape(-1, 2)
                b = np.array([sg[1] for sg in got if sg is not None]).reshape(-1, 2)
            parts.append(_near_segments(g, a, b, reach_px))
        for c, r, a0, turn in arcs:
            parts.append(self._near_arc(c, r, a0, turn, reach))
        if w._outline.size:
            parts.append(_near_segments(g, w._outline[:, 0], w._outline[:, 1], reach_px))
        flat, dist, nc, nr = _near_circle(g, 0.0, w.c_disc, w.r_disc, reach_px)
        if flat.size:
            xq, yq = self.X.ravel()[flat], self.Y.ravel()[flat]
            rho = np.hypot(xq, yq - w.c_disc)
            rz = np.where(rho > 0, rho, 1.0)
            qx, qy = xq * w.r_disc / rz, w.c_disc + (yq - w.c_disc) * w.r_disc / rz
            ok = qy <= np.interp(qx, px_, py_) + 1e-12
            if w.cut > 0.0:
                ok &= qy >= -w.cut
            for pnx, pny, pc in w._planes:
                ok &= pnx * qx + pny * qy <= pc + 1e-12
            parts.append((flat[ok], dist[ok], nc[ok], nr[ok]))
        d = w.dots
        for kk in dots:
            parts.append(_near_circle(g, d["x"][kk], d["y"][kk], d["r"][kk], reach_px))
        b = self.bounds
        owned: list[tuple[int, int]] = []  # per group in ``groups``: its parts' index
        for gi in groups:
            segs = w.groups[gi].edges
            lo, hi = segs.min(axis=1), segs.max(axis=1)
            sel = ((hi[:, 0] + reach > b[0]) & (lo[:, 0] - reach < b[2])
                   & (hi[:, 1] + reach > b[1]) & (lo[:, 1] - reach < b[3]))  # fmt: skip
            owned.append((gi, len(parts)))
            parts.append(_near_segments(g, segs[sel, 0], segs[sel, 1], reach_px))
        metal = inside.astype(np.float64)
        opq = metal.copy()
        flat = (np.concatenate([q[0] for q in parts]) if parts
                else np.zeros(0, dtype=np.int64))  # fmt: skip
        if flat.size:
            dist = np.concatenate([q[1] for q in parts])
            nc = np.concatenate([q[2] for q in parts])
            nr = np.concatenate([q[3] for q in parts])
            dmin = np.full(self.npix, np.inf)
            np.minimum.at(dmin, flat, dist)
            best = np.flatnonzero(dist <= dmin[flat])
            owner = np.full(self.npix, -1, dtype=np.int64)
            owner[flat[best]] = best
            near = np.flatnonzero(owner >= 0)
            pick = owner[near]
            self._wedge(near, dist[pick], nc[pick], nr[pick], inside, metal, opq)
            starts = np.cumsum([0] + [q[0].size for q in parts])
            for gi, j in owned:
                mine = (pick >= starts[j]) & (pick < starts[j + 1])
                self._cut_edge_px[gi] = near[mine]
        if s.leak_fraction > 0.0 and np.any(opq > 0):
            self._leak(opq)
        self.metal, self.opq = metal, opq
        self._carrier_instances()

    def _carrier_instances(self) -> None:
        """The wedge's footprints, the membrane and electrodes, then the labels: carrier,
        drawn posts, marks, window, electrodes."""
        w, s = self.w, self.s
        metal, opq = self.metal, self.opq
        bands = self._wedge_bands
        if bands is not None:
            near, mat, thick = bands
            open_ = 1.0 - opq[near]
            for j in range(mat.shape[1]):
                c = np.where(open_ > _MIN_OPEN, mat[:, j] / np.maximum(open_, _MIN_OPEN), 0.0)
                keep = c > 1e-7
                if not np.any(keep):
                    continue
                pix = near[keep]
                cj = np.minimum(c[keep], 1.0)
                amount = cj * thick[keep, j]
                f32 = {s.carrier_phase: amount.astype(np.float32)}
                self.footprints.append(Footprint(pix, cj.astype(np.float32), f32))
                self._add_amount(s.carrier_phase, pix, amount)
        self._pit_floors()
        pending = self._window_deposit()
        pix = np.flatnonzero(metal > 1e-6)
        if pix.size:
            self._add(self.carrier_id, 0, "carrier",
                      {"phase": s.carrier_phase, "thickness_um": s.carrier_thickness_um,
                       "disc_diameter_um": s.disc_diameter_um,
                       "chord_offset_um": s.chord_offset_um, "template": w.template_name},
                      pix, metal[pix])  # fmt: skip
            if w.template.mount == "posts":
                self._post_instances(pix)
        self._mark_instances()
        for args in pending:
            self._add_own(*args)

    def _post_instances(self, pix: np.ndarray) -> None:
        w, t = self.w, self.w.template
        X, Y = self.X.ravel(), self.Y.ravel()
        D = w.drawn
        rf = t.post_root_fillet_um * _UM
        b = self.bounds
        up = pix[Y[pix] > 0.0]  # the metal above the flat edge
        xu = X[up]
        for k in range(D["x"].size):
            xa, xb = D["x"][k] - D["hw0"][k] - rf, D["x"][k] + D["hw0"][k] + rf
            if xb < b[0] or xa > b[2] or b[3] < 0.0 or b[1] > D["h"][k] + _UM:
                continue
            m = (xu >= xa) & (xu <= xb)
            if not np.any(m):
                continue
            pid = int(w.ids("post", k)[0])
            self.parent_of[pid] = self.carrier_id
            attrs = {
                "index": k, "x_um": float(D["x"][k]) / _UM, "width_um": float(D["w"][k]) / _UM,
                "height_um": float(D["h"][k]) / _UM,
                "draft_deg": math.degrees(float(D["draft"][k])),
                "notch_depth_um": float(D["notch"][k]) / _UM, "shape": str(D["shape"][k]),
            }  # fmt: skip
            if D["step_h"][k] > 0.0:
                attrs.update(step_height_um=float(D["step_h"][k]) / _UM,
                             step_width_um=float(D["step_w"][k]) / _UM)  # fmt: skip
            self._add(pid, self.carrier_id, "post", attrs, up[m], self.metal[up[m]])

    def _add_own(
        self,
        iid: int,
        parent: int,
        cls: str,
        attrs: dict[str, Any],
        pixels: np.ndarray,
        weights: np.ndarray,
        own: dict[str, np.ndarray] | None,
    ) -> None:
        """``_add`` with the instance's own material (``types.Instance.own``)."""
        n0 = len(self.instances)
        self.parent_of[iid] = parent
        self._add(iid, parent, cls, attrs, pixels, weights)
        if own and len(self.instances) > n0:
            keep = np.abs(np.asarray(weights, dtype=np.float64)) > 1e-6
            self.instances[-1].own = {k: np.asarray(v, dtype=np.float32)[keep]
                                      for k, v in own.items()}  # fmt: skip

    def _window_deposit(self) -> list[tuple[Any, ...]]:
        """The membrane over the window's open part and the electrodes' leads on it, as
        footprints at their own thickness; returns the labels to add after the carrier's
        (membrane, electrodes). Lamella material over the membrane is stacked on it as on
        metal (an area average over its footprint)."""
        w = self.w
        win = w.window
        if not win:
            return []
        out: list[tuple[Any, ...]] = []
        lead_all = np.zeros(self.npix)
        lead_cov = []
        for e in win["electrodes"]:
            pe, ce = raster.polygon_coverage(self.g, e["lead"])
            lead_cov.append((pe, ce))
            if pe.size:
                raster.accumulate(lead_all, pe, ce)
        pm, cm = raster.polygon_coverage(self.g, win["rect"])
        share_all = np.zeros(self.npix)
        if pm.size:
            share = np.minimum(cm, 1.0 - self.metal[pm])
            share_all[pm] = share
            lead = np.minimum(np.clip(lead_all[pm], 0.0, 1.0), share)
            open_ = 1.0 - self.opq[pm]
            mem, el = win["phase"], win["electrode_phase"]
            for part, comp in ((share - lead, {mem: win["nm"]}),
                               (lead, {mem: win["nm"], el: win["electrode_nm"]})):  # fmt: skip
                c = np.where(open_ > _MIN_OPEN, part / np.maximum(open_, _MIN_OPEN), 0.0)
                keep = c > 1e-7
                if not np.any(keep):
                    continue
                cj = np.minimum(c[keep], 1.0)
                amts = {ph: (cj * nm).astype(np.float32) for ph, nm in comp.items()}
                self.footprints.append(Footprint(pm[keep], cj.astype(np.float32), amts))
                for ph, a in amts.items():
                    self._add_amount(ph, pm[keep], a.astype(np.float64))
            on = share > 1e-6
            # a lamella welded onto the membrane is stacked on it (``_lamella_body`` puts
            # material over carrier "metal" into the area average, not into footprints)
            self.metal[pm[share > 0.0]] = np.maximum(self.metal[pm[share > 0.0]], 1e-12)
            if np.any(on):
                iid = int(w.ids("liftout_window", 0)[0])
                out.append((iid, self.carrier_id, "support_SiNx",
                            {"kind": "liftout_window", "phase": mem, "thickness_nm": win["nm"],
                             "width_um": w.template.window_width_um,
                             "depth_um": w.template.window_depth_um, "free_edge": 1},
                            pm[on], share[on], None))  # fmt: skip
        el_nm, el_phase = win["electrode_nm"], win["electrode_phase"]
        # Each strip is split into an electrode and a lead: its
        # part on the membrane, where a lamella is contacted and the only part a
        # transmitted beam sees, is the ``electrode``; its run over the frame and its pad
        # are its ``lead`` (``of`` "electrode").
        for e, (pe, ce) in zip(win["electrodes"], lead_cov, strict=True):
            geo = np.zeros(self.npix)
            if pe.size:
                part = np.minimum(ce, share_all[pe])
                on = part > 1e-6
                if np.any(on):
                    open_ = 1.0 - self.opq[pe[on]]
                    on_mem = np.where(open_ > _MIN_OPEN,
                                      part[on] / np.maximum(open_, _MIN_OPEN), 0.0) * el_nm
                    iid = int(w.ids("electrode", e["index"])[0])
                    out.append((iid, self.carrier_id, "electrode",
                                {"index": e["index"], "phase": el_phase, "thickness_nm": el_nm},
                                pe[on], np.minimum(part[on], 1.0), {el_phase: on_mem}))
                raster.accumulate(geo, pe, ce - part)
            pp, cp = raster.polygon_coverage(self.g, e["pad"])
            raster.accumulate(geo, pp, cp)
            pix = np.flatnonzero(geo > 1e-6)
            if pix.size:
                iid = int(w.ids("lead", e["index"])[0])
                out.append((iid, self.carrier_id, "lead",
                            {"of": "electrode", "index": e["index"], "phase": el_phase,
                             "thickness_nm": el_nm}, pix, np.minimum(geo[pix], 1.0), None))
        return out

    # --- the marks' labels --------------------------------------------------------------

    def _gather(self, parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, ...]:
        """Sparse parts (flat, weight), each pixel once within a part, as one instance's
        pixels and weights: the largest weight a pixel has in any part (no sort: a pixel's
        slot is stamped)."""
        if not hasattr(self, "_acc"):
            self._acc = np.zeros(self.npix)
            self._stamp = np.empty(self.npix, dtype=np.int64)
        acc, stamp = self._acc, self._stamp
        for fl, c in parts:
            acc[fl] = np.maximum(acc[fl], c)
        cand = np.concatenate([fl for fl, _ in parts])
        pos = np.arange(cand.size)
        stamp[cand] = pos
        pix = cand[stamp[cand] == pos]
        wts = acc[pix].copy()
        acc[pix] = 0.0
        return pix, wts

    def _mark_instances(self) -> None:
        """Label dots (a post's dots under its dot-pattern post_label), and each mark group
        (its cut parts over their open share on the pixels they cut and the pixels whose
        nearest edge is theirs, its engraved parts by their geometry, its circles)."""
        w = self.w
        d = w.dots
        reach = 0.75 * self.p + w.wall_m + w.stray_m
        by_post: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = {}
        for k in np.flatnonzero(d["group"] < 0):
            got = self._circle_pixels(int(k), reach)
            if got is not None:
                by_post.setdefault(int(d["post"][k]), []).append((int(k), *got))
        through = int(bool(w.template.label_dot_through))
        for post, dots in by_post.items():
            lid = int(w.ids("dot_label", post)[0])
            n = sum(1 for k in np.flatnonzero(d["group"] < 0) if d["post"][k] == post)
            self.parent_of[lid] = self.carrier_id
            self._add(lid, self.carrier_id, "post_label",
                      {"glyph": "", "post": post, "dots": n, "through": through},
                      np.concatenate([f for _, f, _ in dots]),
                      np.concatenate([c for _, _, c in dots]))  # fmt: skip
            for k, flat, cov in dots:
                iid = int(w.ids("dot", post, int(d["slot"][k]))[0])
                attrs = {"kind": "dot", "post": post, "diameter_um": 2.0 * float(d["r"][k]) / _UM,
                         "through": int(bool(d["through"][k]))}  # fmt: skip
                self.parent_of[iid] = lid
                self._add(iid, lid, "label_mark", attrs, flat, cov)
        for gi, g in enumerate(w.groups):
            x0, y0, x1, y1 = g.box
            if self._misses((x0 - reach, y0 - reach, x1 + reach, y1 + reach)):
                continue
            parts = []
            for c in g.circles:
                got = self._circle_pixels(c, reach)
                if got is not None:
                    parts.append(got)
            cut = [a for a in (self._cut_px.get(gi), self._cut_edge_px.get(gi))
                   if a is not None and a.size]  # fmt: skip
            if cut:
                fl = np.concatenate(cut)
                parts.append((fl, 1.0 - self.metal[fl]))
            for poly in g.eng_polys:
                pp, cp = raster.polygon_coverage(self.g, poly)
                if pp.size:
                    parts.append((pp, cp))
            for a, b, sw in g.eng_segs:
                parts += self._band_cover(a, b, sw)
            if not parts:
                continue
            pix, cv = self._gather(parts)
            m = cv > 1e-6
            if not np.any(m):
                continue
            iid = int(w.ids(g.key[0], g.key[1])[0])
            self.parent_of[iid] = self.carrier_id
            self._add(iid, self.carrier_id, g.cls, dict(g.attrs), pix[m], cv[m])

    def _band_cover(
        self, a: np.ndarray, b: np.ndarray, sw: float
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """An engraved glyph's coverage, segment by segment of its strokes' centre lines
        (a -> b), all at once: the box filter of the edge of the band ``sw`` wide round each
        segment. Row by row (``_spans``), a pixel within the band's inner rectangle (half a
        width less a pixel: covered whole) is 1 without more ado; one within its outer
        rectangle (half a width and a pixel, and as much beyond the ends) but not the inner
        is computed. Parts: the whole pixels (repeats of 1), and the computed ones sorted
        by coverage (``_gather`` keeps a pixel's largest)."""
        half = 0.5 * sw
        rho, inn = half + self.p, half - self.p
        lo, hi = np.minimum(a, b) - rho, np.maximum(a, b) + rho
        bnd = self.bounds
        vis = np.flatnonzero((hi[:, 0] >= bnd[0]) & (lo[:, 0] <= bnd[2])
                             & (hi[:, 1] >= bnd[1]) & (lo[:, 1] <= bnd[3]))  # fmt: skip
        if vis.size == 0:
            return []
        A, B = a[vis], b[vis]
        d = B - A
        ln = np.hypot(d[:, 0], d[:, 1])
        u = np.where(ln[:, None] > 0.0, d / np.where(ln > 0.0, ln, 1.0)[:, None], [1.0, 0.0])
        n = np.stack([-u[:, 1], u[:, 0]], -1)

        def rect(p0: np.ndarray, p1: np.ndarray, w: float) -> tuple[np.ndarray, np.ndarray]:
            v = np.stack([p0 - n * w, p1 - n * w, p1 + n * w, p0 + n * w], 1)
            return self.g.world_to_pixel(v[..., 0], v[..., 1])

        co, ro = rect(A - u * rho, B + u * rho, rho)
        pp, rr = self._rows(ro)
        j0, j1 = self._cols(*self._spans(co, ro, pp, rr))
        if inn > 0.0:
            ci, ri = rect(A, B, inn)
            i0, i1 = self._cols(*self._spans(ci, ri, pp, rr))
            i0, i1 = np.maximum(i0, j0), np.minimum(i1, j1)
        else:
            i0, i1 = np.zeros_like(j0), np.full_like(j1, -1)
        out = []
        whole = i1 >= i0
        fl, _ = self._expand(rr[whole], i0[whole], i1[whole])
        if fl.size:
            out.append((fl, np.ones(fl.size)))
        # the rest of each outer span: one strip left of the inner span, one right of it
        left_end = np.where(whole, i0 - 1, j1)
        right_start = np.where(whole, i1 + 1, j1 + 1)
        fls, segs = [], []
        for s0, s1 in ((j0, left_end), (right_start, j1)):
            f, k = self._expand(rr, s0, s1)
            fls.append(f)
            segs.append(pp[k])
        fl, k = np.concatenate(fls), np.concatenate(segs)
        if fl.size:
            X, Y = self.X.ravel()[fl], self.Y.ravel()[fl]
            fl, cov = self._band(fl, X, Y, A[k], B[k], half)
            order = np.argsort(cov, kind="stable")
            out.append((fl[order], cov[order]))
        return out

    def _band(self, fl: np.ndarray, X: np.ndarray, Y: np.ndarray, a: np.ndarray, b: np.ndarray,
              half: float) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """The box-filtered coverage of pixels (centres X, Y) by the band of half width
        ``half`` round segments a -> b (one per pixel): its pixels with any."""
        r, qx, qy = _seg_dist(X, Y, a, b)
        keep = r < half + self.p
        r, qx, qy, fl = r[keep], qx[keep], qy[keep], fl[keep]
        rz = np.where(r > 0.0, r, 1.0)
        ux, uy = np.where(r > 0.0, qx / rz, 1.0), np.where(r > 0.0, qy / rz, 0.0)
        nc = np.abs(ux * self.ucol[0] + uy * self.ucol[1])
        nr = np.abs(ux * self.urow[0] + uy * self.urow[1])
        wa = np.maximum(np.maximum(nc, nr), 1e-12) * self.p
        cov = _trap_cdf_arr(half - r, wa, np.minimum(nc, nr) * self.p)
        ok = cov > 1e-7
        return fl[ok], cov[ok]

    def _circle_pixels(self, k: int, reach: float) -> tuple[np.ndarray, np.ndarray] | None:
        """A dot's or circle's label pixels: a hole's open share within its reach, an
        engraved one's geometric coverage."""
        d = self.w.dots
        r = d["r"][k] + reach
        sub = self._sub((d["x"][k] - r, d["y"][k] - r, d["x"][k] + r, d["y"][k] + r))
        if sub is None:
            return None
        flat, X, Y = sub
        if d["hole"][k]:
            flat = flat[(X - d["x"][k]) ** 2 + (Y - d["y"][k]) ** 2 <= r * r]
            cov = 1.0 - self.metal[flat]
        else:
            flat, cov = raster.disc_coverage(self.g, d["x"][k], d["y"][k], d["r"][k])
        m = cov > 1e-6
        if not np.any(m):
            return None
        return flat[m], cov[m]


__all__ = ["LEFT", "RIGHT", "TOP", "TemplateFibHalfGrid"]
