"""The grid catalogue: every standard, finder and specialty grid as a films-world carrier.

The films world's ``"mesh"`` carrier is one
square Cu mesh; the grids in use are many more: hexagonal, rectangular,
thick/thin-bar, mixed-pitch and ultra-fine meshes, parallel bars, slots, apertures,
hole arrays, folding grids, tabbed and instrument-specific outlines, and the finder
and index grids whose letters, numbers, symbols and binary pillars are how an
operator (and an agent) navigates. ``FilmsOnGridSpec(carrier="catalogue")`` draws
any of them; particles and the other film features ride on it unchanged. A template whose
openings are too wide for a holey or lacey net (``widest_opening_um`` at least the spec's
``wide_opening_um``: slot, aperture and 50-mesh grids) carries a continuous Formvar or carbon
film (``FilmsOnGridSpec.wide_opening_support``).

What a template is
------------------

``FilmsOnGridSpec.grid_template`` names an entry of the packaged template table
``data/grid_templates.json`` (data, not code: one entry per template), a name the spec's
overrides define, or a ``kind`` with the generic (non-catalogue) defaults below.
An entry is a :class:`GridGeometry`: a ``kind`` (the geometry class this module draws)
and every number of it. ``FilmsOnGridSpec.grid_templates`` holds overrides of entries'
fields as canonical JSON (``from_dict`` folds a mapping and ``grid_templates.<name>.
<field>`` keys into it), so a spec, and a view's meta, carry the template's name and a
few numbers, never the table. The numbers an entry reads from a picture of the grid
(its ``image`` map) are scaled per view by ``grid_layout_scale`` (field layout: pitch,
bars, field, glyphs) or ``grid_mark_scale`` (rim, marks, text), the presets' priors; the
layout factor is lowered where needed so the open field and its index labels keep
``min_rim_um`` of metal inside the disc (no prior draws a rimless grid).

Kinds (``GridGeometry.kind``):

- ``mesh``: a lattice of bars inside a rim. ``lattice`` ``square`` (bars along x at
  ``pitch_um`` / ``bar_um`` and along y at ``pitch_y_um`` / ``bar_y_um``: square,
  rectangular, thick/thin-bar, thin-bar, ultra-fine) or ``hex`` (a honeycomb of
  hexagonal holes, centre spacing ``pitch_um``, bars ``bar_um``); every ``block``-th
  bar ``block_bar_um`` wide (finder blocks), the two bars through the centre
  ``centre_bar_um``; the open field (``field``) a disc inside the rim, whole units
  within ``field_um`` (``stepped``), a ``box`` of ``field_cols`` x ``field_rows`` units,
  or the inside of a rectangular ``frame`` (``frame_length_um`` x ``frame_width_um``).
  ``cell_block`` groups squares into one films cell (ultra-fine meshes).
- ``parallel``: bars along y at ``pitch_um`` / ``bar_um``, with ``cross_bars`` bars
  across them ``cross_bar_gap_um`` apart.
- ``regions``: the disc cut into ``quadrants``, ``halves`` or two ``zones`` (above
  and below ``zone_split_um``), each with its own pitch and bar
  (``region_pitch_k_um``, ``region_bar_k_um``, k = 1..4: quadrants 1 top left,
  2 top right, 3 bottom right, 4 bottom left; halves 1 left, 2 right; zones 1 top,
  2 bottom), square meshes or horizontal parallel bars (``region_bars``), divided
  by bars ``divider_um`` wide; zones take ``cross_bars`` in the bottom zone.
- ``slots``: ``slot_count`` slots side by side along x, each ``slot_width_um`` (or
  the comma list ``slot_widths_um``) by ``slot_length_um`` (0: as long as the field
  circle allows), ``slot_bar_um`` apart, rectangular or rounded (``slot_round``),
  ``slot_offset_um`` off centre along y.
- ``aperture``: one round hole ``hole_um`` across (D-shaped with ``hole_flat_um``).
  ``holes``: round holes ``hole_um`` across at ``hole_pitch_um`` on a square or hex
  ``lattice``, a ``centre_hole_um`` one at the centre. ``ring``: an annular slot (mid
  diameter ``ring_um``, ``ring_width_um`` wide) cut by ``ring_bridges`` bridges.
  ``selective``: ``hex_count`` large hexagonal openings ``hex_um`` across flats.
- ``folding``: two mesh leaves; closed (``fold_open`` 0) the second lies over the
  first, mirrored about the hinge (``hinge_um`` wide) and turned by ``fold_twist_deg``.
- ``wells``: a lift-out carrier outline: the disc, flattened at the top
  (``top_flat_um``), the bottom (``bottom_flat_um``) and the sides (``side_flat_um``),
  with a U cut and ``well_count`` numbered wells on its floor (no films cells).

Add-ons, any kind: a ``tab_length_um`` paddle handle, a ``lug_um`` knob, a
``foot_um`` x ``foot_length_um`` corner (CompuStage), a frame's ``chamfer_um``;
``centre_mark`` (``ring``, ``dot``, ``diamond``, ``cross``, ``star4``, ``bowtie``,
``mu``, ``hex_triangle``, the outlines ``osquare`` / ``odiamond`` / ``otriangle``, a
``pad`` (a rectangle with 45-degree corner cuts ``centre_pad_chamfers`` and a hole
``centre_pad_hole_um`` through it and the bars), or any text) in metal at the centre,
optionally standing in an opening ``centre_clear_um`` across cleared of bars and ringed by
``centre_ring_um`` of metal; ``rim_mark`` (``flag``, ``logo``, ``star`` cut through the
rim, ``notch``, ``round_notch``, ``flat``, ``chord``, ``slit`` cut into the edge, ``dots``,
a metal ``pointer`` wedge ``rim_mark_width_um`` across from the field's edge, a ``poly``
outline ``rim_mark_poly`` cut through the rim); ``rim_marks``
(more edge marks, ``kind@angle_deg@size_um``); ``rim_text`` cut through the rim
(``text_upright``: turned over below the centre); ``label`` (the Identigrid letter in a
hole of the rim). Finder modes (``finder``, '+'-joined): ``cells`` (a glyph on every
``label_every``-th square from ``label_phase``, at its centre, top-left corner, top
bar or top-left bar crossing (``label_anchor``), plain, in a ring or a ticked ring),
``blocks`` (one per block, as ``label_rows`` lists them row by row, or in sequence;
``dot`` style: a metal disc with the letter cut out), ``rim_index`` (column and row
labels cut into the rim beyond the field's outermost cells; a row's and a column's
label meeting at a step stand side by side), ``binary`` (each square's number in
``code_bits`` short and long pillars, the least significant on ``code_lsb``),
``quadrants`` (numerals 1-4 on the rim). Sequences run A-Z less ``label_skip``, then
1-99, and a template whose labels would outrun its sequence is refused.

Labels (vocabulary 11): the squares (``slot`` cells for openings) and the bars
(``grid_bar``) as before, a finder grid's squares with their decoded coordinate
(``finder``, e.g. "F4 C12"); ``finder_mark`` (``text``: what is engraved; ``label``:
the decoded landmark, the template's ``code`` and the text, e.g. "H7 L", "F4 col C",
"F322 Q2", "GVPB quadrant 2") and ``orientation_mark`` (``kind``: centre, flag, notch,
tab, pointer, text, ...), children of the grid. A finder glyph standing in an opening
is drawn, and labelled, only where its ink lies in the open field (and clear of the
pointer and the centre mark); a cut one only inside the outline. An outline mark's
label is the metal it removes (a notch: the notch within the outline it cuts) or adds
(a tab: the tab beyond the disc). Surface marks (``rim_mark_through`` 0) add no
material and are labelled all the same, so their visibility says they cannot be seen.

How it is drawn, and why
------------------------

- Bars of a lattice along one axis: their coverage of a pixel is the bar indicator
  integrated against the pixel's projection on that axis (a trapezoid for a rotated
  pixel), exact for one family; the periodic coverage is tabulated once per view over
  one period (64 samples a pixel half-width or finer) when pixels are wider than the
  bars. The two families combine as a product (exact for an axis-aligned view).
- A honeycomb: the holes reaching both the view and the field disc, up to 8000 (a
  whole 1000-mesh field holds ~6300), each an exact polygon deposited in one pass of
  the area rasteriser; more, the band coverage of the nearest hole's faces per pixel,
  scaled to the open fraction (within 0.1 of a pixel at a Y junction).
- Every other shape -- slots, apertures, ring segments, hexagonal openings, frame and
  field outlines, tabs, notches, pillars, and every glyph -- is a set of signed polygons
  deposited by one vectorised pass of ``raster``'s exact cover/area accumulation,
  each item in a window of its own (so each mark gets its own pixels and weights
  for its label); arcs are chords within 0.02 px of the circle near the view. A glyph
  string under a pixel tall is a square of each character's exact ink at its ink
  centroid: its mass never changes with the pixel. A glyph cut through metal is a
  stencil (``cut_style``): bridges tie the islands its counters would leave to the
  metal round it (``_glyphs``), exact in area.
- Layers combine per pixel: outline = clip(max(disc, added) - removed); a cut opens the
  bars it crosses by its share of them; metal standing in an opening closes the open
  share under it by the mean of the independent and the nested overlap (a whole grid's
  metal holds within ~0.3 % from 2 to 30 um a pixel; a pixel where a mark meets a bar
  is within half the gap between the two of exact); opaque = outline - open.
- The films world's cells: the squares of the lattice (region-coded indices for
  regions and open folding grids), the openings of aperture kinds (the nearest opening
  owns the metal round it), super-cells of ``cell_block`` squares.
- Determinism: the lattice is centred (a bar crossing at the centre, or ``shift``
  and ``shift_y`` pitches off it); only the closed folding grid's second leaf takes a
  hashed offset. Parameters a kind does not draw (``angle_deg`` for slots, apertures,
  rings, regions and wells; ``shift`` for hexagonal lattices) are refused.

Timings: see ``tests/test_grids.py::test_render_cost_at_512``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .. import raster
from ._common import _UM, _is_real, _plain_number, _trap_cdf, _trap_cdf_arr
from ._glyphs import BOX_H, check_text, glyph, layout, scale_for, tokens
from .base import hash_ints, uniform_cols

KINDS = (
    "mesh",
    "parallel",
    "regions",
    "slots",
    "aperture",
    "holes",
    "ring",
    "selective",
    "folding",
    "wells",
)
_LATTICES = ("square", "hex")
_FIELDS = ("disc", "stepped", "box", "frame")
_REGIONS = ("quadrants", "halves", "zones")
_REGION_BARS = ("mesh", "parallel")
_RIM_MARKS = (
    "none", "flag", "logo", "star", "notch", "round_notch", "flat", "chord", "slit", "dots",
    "pointer", "poly",
)  # fmt: skip
_FINDER_MODES = ("cells", "blocks", "rim_index", "binary", "quadrants")
_LABEL_TEXT = ("seq", "coord", "rowcol", "symbols")
_LABEL_STYLE = ("plain", "ring", "tring", "dot")
_LABEL_POS = ("centre", "corner", "top", "bar")
_LABEL_ANCHOR = ("cell", "crossing")
_PILLAR_SIDE = ("bottom", "top")
_CODE_LSB = ("right", "left")
_CODE_FROM = ("top", "bottom")
_CODE_VALUE = ("index", "column")
#: Edge marks ``rim_marks`` may list (``kind@angle_deg@size_um``, ';'-separated).
_EDGE_MARKS = ("notch", "round_notch", "flat", "chord", "slit")
#: Kinds whose lattice or openings are not turned by ``angle_deg``.
_UNTURNED = ("regions", "slots", "aperture", "ring", "wells")
#: Centre-mark names drawn as a symbol of the font; any other value is text.
_SYMBOL_MARKS = {
    "ring": "{ring}",
    "dot": "{dot}",
    "diamond": "{diamond}",
    "cross": "{cross}",
    "star4": "{star4}",
    "star": "{star}",
    "bowtie": "{bowtie}",
    "mu": "{mu}",
    "triangle": "{triangle}",
    "osquare": "{osquare}",
    "odiamond": "{odiamond}",
    "otriangle": "{otriangle}",
}
#: Centre marks drawn as shapes of the lattice, not glyphs: ``hex_triangle``, bars joining
#: alternate corners of the centre hole of a honeycomb.
_SHAPE_MARKS = ("hex_triangle", "pad")
#: Sequence labels: A-Z (less a template's ``label_skip``), then 1-99.
_SEQ_LETTERS = tuple(chr(65 + k) for k in range(26))
_SEQ = _SEQ_LETTERS + tuple(str(k) for k in range(1, 100))
_SYMBOLS = ("{triangle}", "{dot}", "{square}", "{cross}", "{star}", "{diamond}", "{ring}")
#: Tabulated periodic coverage: samples per pixel half-width, and the table's bounds.
_TABLE_PER_H = 64
_TABLE_MIN = 1024
_TABLE_MAX = 65536
#: A honeycomb is drawn hole by hole (up to _HEX_MAX_HOLES in a view), else by face bands
#: fading from _HEX_SHARP to its open fraction at _HEX_FLAT pixel half-widths a pitch.
_HEX_FLAT = 3.0
_HEX_SHARP = 8.0
_HEX_MAX_HOLES = 8000
#: Chords of arcs near the view stay within this many pixels of the circle.
_ARC_TOL_PX = 0.02
#: A glyph string under this many pixels tall is drawn as squares of its characters' ink
#: (exact in mass); taller, as its exact outline.
_GLYPH_RESOLVE_PX = 1.0
#: Values below this are rounding residue of the running sums, not coverage.
_FLOOR = 1e-10
#: A films cell (for the tear-edge reach of the films world's associations) is taken
#: as at most this share of the disc: larger openings (slots) are not square-like.
_CELL_CAP = 0.15

# ---------------------------------------------------------------------------------------------
# the geometry of one template
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GridGeometry:
    """Every number of one catalogue template (generic defaults; see the module docstring).

    Lengths in um (``_um``), angles in degrees (``_deg``, counter-clockwise from +x),
    counts and switches as integers, choices as strings.
    """

    kind: str = "mesh"
    code: str = ""
    # outline
    disc_um: float = 3050.0
    rim_um: float = 250.0
    min_rim_um: float = 50.0
    frame_length_um: float = 0.0
    frame_width_um: float = 0.0
    chamfer_um: float = 0.0
    side_flat_um: float = 0.0
    bottom_flat_um: float = 0.0
    tab_length_um: float = 0.0
    tab_width_um: float = 600.0
    tab_angle_deg: float = 135.0
    tab_neck_um: float = 0.0
    tab_flare_um: float = 0.0
    tab_chamfer_um: float = 0.0
    lug_um: float = 0.0
    lug_angle_deg: float = 45.0
    foot_um: float = 0.0
    foot_length_um: float = 0.0
    foot_angle_deg: float = -45.0
    # lattice
    lattice: str = "square"
    pitch_um: float = 84.7
    bar_um: float = 25.0
    pitch_y_um: float = 0.0
    bar_y_um: float = 0.0
    angle_deg: float = 0.0
    shift: float = 0.0
    shift_y: float = 0.0
    block: int = 1
    block_y: int = 0
    block_bar_um: float = 0.0
    cell_block: int = 1
    field: str = "disc"
    field_um: float = 0.0
    field_cols: int = 0
    field_rows: int = 0
    # regions
    regions: str = "quadrants"
    region_bars: str = "mesh"
    region_pitch_1_um: float = 254.0
    region_pitch_2_um: float = 127.0
    region_pitch_3_um: float = 84.7
    region_pitch_4_um: float = 63.5
    region_bar_1_um: float = 30.0
    region_bar_2_um: float = 25.0
    region_bar_3_um: float = 20.0
    region_bar_4_um: float = 15.0
    divider_um: float = 40.0
    zone_split_um: float = 0.0
    # bars across parallel bars
    cross_bars: int = 0
    cross_bar_um: float = 50.0
    cross_bar_gap_um: float = 600.0
    # openings (generic shapes; every catalogue number is in the presets' table)
    slot_count: int = 1
    slot_width_um: float = 800.0
    slot_widths_um: str = ""
    slot_length_um: float = 400.0
    slot_round: int = 1
    slot_bar_um: float = 100.0
    slot_offset_um: float = 0.0
    hole_um: float = 200.0
    hole_pitch_um: float = 300.0
    centre_hole_um: float = 0.0
    hole_flat_um: float = 0.0
    hole_flat_angle_deg: float = 0.0
    ring_um: float = 1500.0
    ring_width_um: float = 100.0
    ring_bridges: int = 2
    ring_bridge_um: float = 100.0
    ring_angle_deg: float = 0.0
    hex_count: int = 7
    hex_um: float = 600.0
    hex_bar_um: float = 60.0
    # folding grids
    fold_open: int = 0
    fold_twist_deg: float = 0.0
    fold_gap_um: float = 150.0
    fold_angle_deg: float = -45.0
    hinge_um: float = 400.0
    # lift-out wells
    well_count: int = 4
    well_um: float = 100.0
    cut_width_um: float = 1500.0
    cut_depth_um: float = 1000.0
    top_flat_um: float = 500.0
    well_label_um: float = 80.0
    well_label_gap_um: float = 100.0
    # marks
    centre_mark: str = "none"
    centre_mark_um: float = 60.0
    centre_mark_width_um: float = 0.0
    centre_clear_um: float = 0.0
    centre_clear_round: int = 1
    centre_ring_um: float = 0.0
    centre_bar_um: float = 0.0
    rim_mark: str = "none"
    rim_mark_um: float = 150.0
    rim_mark_angle_deg: float = 90.0
    rim_mark_count: int = 1
    rim_mark_spread_deg: float = 0.0
    rim_mark_gap_um: float = 100.0
    rim_mark_depth_um: float = 0.0
    rim_mark_r_um: float = 0.0
    rim_mark_width_um: float = 0.0
    rim_mark_through: int = 1
    notch_angle_deg: float = 60.0
    rim_marks: str = ""
    rim_text: str = ""
    rim_text_um: float = 150.0
    rim_text_angle_deg: float = 90.0
    rim_text_through: int = 1
    text_upright: int = 1
    label: str = ""
    label_um: float = 300.0
    label_glyph_um: float = 180.0
    label_offset_um: float = 90.0
    # finder marks
    finder: str = "none"
    glyph_um: float = 20.0
    stroke: float = 0.14
    label_every: int = 1
    label_phase: int = 0
    label_text: str = "seq"
    label_skip: str = ""
    label_rows: str = ""
    label_style: str = "plain"
    label_pos: str = "centre"
    label_anchor: str = "cell"
    label_ring_um: float = 0.0
    label_ring_stroke: float = 0.06
    cut_style: str = "stencil"
    dot_um: float = 0.0
    index_sides: str = "tblr"
    index_letters: str = "cols"
    index_rows_up: int = 0
    index_glyph_um: float = 0.0
    index_gap_um: float = 0.0
    index_side_angle_deg: float = 0.0
    quadrant_mark_angle_deg: float = 135.0
    pillar_side: str = "bottom"
    pillar_um: float = 6.0
    pillar_short_um: float = 8.0
    pillar_long_um: float = 16.0
    code_bits: int = 6
    code_lsb: str = "right"
    code_from: str = "top"
    code_value: str = "index"
    # finder: block codes on a fixed block array, standing on a bar
    #: "cols,rows": name the blocks over a fixed array centred on the lattice ("": from the
    #: blocks holding open cells, as before); a block's code is its row's letter (from the
    #: top) and its column's number (from the left), ``label_text`` "rowcol" (or "coord": the
    #: column's letter and the row's number).
    block_array: str = ""
    #: The cell of its block a code stands in, "col,row" from the left and the bottom ("":
    #: the middle column's bottom cell).
    label_cell: str = ""
    #: Blocks without a code ("A1,A6"), and codes moved to another cell of their block
    #: ("B1:2,0;I2:1,1": name, then the cell as ``label_cell``).
    label_skip_blocks: str = ""
    label_moves: str = ""
    #: 1: a code is one finder_mark per character (``code_pos`` 0, 1, ...); 0: one a code.
    label_split: int = 0
    #: A code's characters this many font units apart, centre to centre (0: the font's 8).
    glyph_advance: float = 0.0
    #: How far a code standing on its cell's bottom bar (``label_pos`` "bar") reaches into
    #: the bar, a share of its stroke (it is attached to the bar).
    label_bar_overlap: float = 0.5
    #: ``centre_mark`` "pad": a metal rectangle ``centre_mark_width_um`` (0: as tall) x
    #: ``centre_mark_um`` at the centre, its corners cut at 45 degrees by
    #: ``centre_pad_chamfers`` ("tl,tr,br,bl" as read upright, shares of its smaller side; an
    #: asymmetric set shows mirror and turn), with a round hole ``centre_pad_hole_um`` across
    #: through it and the bars (0: none).
    centre_pad_chamfers: str = ""
    centre_pad_hole_um: float = 0.0
    #: ``rim_mark`` "poly": a polygon cut through the rim (or marked on it, as
    #: ``rim_mark_through``), "x,y; x,y; ..." in units of ``rim_mark_um`` about the middle of
    #: the solid band on the ray at ``rim_mark_angle_deg``: x along the rim (to the right as
    #: read with the mark's top outward), y outward.
    rim_mark_poly: str = ""
    #: A block code's strokes smoothed for close views (finder; 0, 0, "":
    #: the font's): arcs of ``glyph_arc_segments`` segments per 90 degrees (the font's 4
    #: facet a 40 um character at a STEM field), outer corners rounded to ``glyph_corner_um``
    #: (electroformed metal is not knife-sharp) and the font variant ``glyph_variant``
    #: ("smooth": a "3" with a middle arm; ``_glyphs._VARIANTS``).
    glyph_arc_segments: int = 0
    glyph_corner_um: float = 0.0
    glyph_variant: str = ""

    def __post_init__(self) -> None:
        for f in fields(self):
            object.__setattr__(self, f.name, _plain_number(getattr(self, f.name)))
        _validate_geometry(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], where: str = "") -> GridGeometry:
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(map(str, d)) - names)
        if unknown:
            raise ValueError(
                f"{where or 'grid template'}: unknown field(s) {', '.join(unknown)}; "
                f"known: {', '.join(sorted(names))}"
            )
        try:
            return cls(**dict(d))
        except ValueError as e:
            raise ValueError(f"{where or 'grid template'}: {e}") from None

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def modes(self) -> tuple[str, ...]:
        return () if self.finder in ("", "none") else tuple(self.finder.split("+"))


_GEOM_STR = (
    "kind", "code", "lattice", "field", "regions", "region_bars", "slot_widths_um",
    "centre_mark", "rim_mark", "rim_text", "label", "finder", "label_text", "label_style",
    "label_pos", "index_sides", "pillar_side", "index_letters", "label_skip", "rim_marks",
    "label_rows", "label_anchor", "code_lsb", "code_from", "code_value", "cut_style",
    "block_array", "label_cell", "label_skip_blocks", "label_moves", "centre_pad_chamfers",
    "rim_mark_poly", "glyph_variant",
)  # fmt: skip
_GEOM_INT = (
    "block", "block_y", "cell_block", "field_cols", "field_rows", "cross_bars", "slot_count",
    "slot_round", "ring_bridges", "hex_count", "fold_open", "well_count",
    "rim_mark_count", "rim_mark_through", "label_every", "code_bits", "index_rows_up",
    "centre_clear_round", "rim_text_through", "text_upright", "label_phase", "label_split",
    "glyph_arc_segments",
)  # fmt: skip


def _validate_geometry(g: GridGeometry) -> None:
    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise ValueError(msg)

    for f in fields(g):
        v = getattr(g, f.name)
        if f.name in _GEOM_STR:
            need(isinstance(v, str), f"{f.name} must be a string, got {v!r}")
        elif f.name in _GEOM_INT:
            need(isinstance(v, int) and not isinstance(v, bool), f"{f.name} must be an integer")
        else:
            need(_is_real(v), f"{f.name} must be a finite number, got {v!r}")
    need(g.kind in KINDS, f"kind must be one of {KINDS}")
    need(g.lattice in _LATTICES, f"lattice must be one of {_LATTICES}")
    need(g.field in _FIELDS, f"field must be one of {_FIELDS}")
    need(g.regions in _REGIONS, f"regions must be one of {_REGIONS}")
    need(g.region_bars in _REGION_BARS, f"region_bars must be one of {_REGION_BARS}")
    need(g.rim_mark in _RIM_MARKS, f"rim_mark must be one of {_RIM_MARKS}")
    need(g.label_text in _LABEL_TEXT, f"label_text must be one of {_LABEL_TEXT}")
    need(g.label_style in _LABEL_STYLE, f"label_style must be one of {_LABEL_STYLE}")
    need(g.label_pos in _LABEL_POS, f"label_pos must be one of {_LABEL_POS}")
    need(g.label_anchor in _LABEL_ANCHOR, f"label_anchor must be one of {_LABEL_ANCHOR}")
    need(g.pillar_side in _PILLAR_SIDE, f"pillar_side must be one of {_PILLAR_SIDE}")
    need(g.code_lsb in _CODE_LSB, f"code_lsb must be one of {_CODE_LSB}")
    need(g.code_from in _CODE_FROM, f"code_from must be one of {_CODE_FROM}")
    need(g.code_value in _CODE_VALUE, f"code_value must be one of {_CODE_VALUE}")
    need(g.cut_style in ("stencil", "plain"), "cut_style must be 'stencil' or 'plain'")
    need(0 < g.label_ring_stroke < 0.5, "label_ring_stroke must lie in (0, 0.5)")
    for m in g.modes():
        need(m in _FINDER_MODES, f"finder mode {m!r} is not one of {_FINDER_MODES}")
    need(set(g.index_sides) <= set("tblr"), "index_sides is a subset of 'tblr'")
    need(g.index_letters in ("cols", "rows"), "index_letters must be 'cols' or 'rows'")
    need(g.index_rows_up in (0, 1), "index_rows_up must be 0 or 1")
    for name in ("pitch_um", "bar_um", "disc_um", "glyph_um", "stroke", "rim_mark_um",
                 "rim_text_um", "centre_mark_um", "label_um", "pillar_um"):  # fmt: skip
        need(getattr(g, name) > 0, f"{name} must be > 0")
    for f in fields(g):
        if f.name.endswith("_um") and f.name in _GEOM_STR:
            continue
        v = getattr(g, f.name)
        if f.name.endswith("_um"):
            need(v >= 0 or f.name in ("slot_offset_um", "zone_split_um"), f"{f.name} must be >= 0")
    need(g.stroke < 0.5, "stroke must be below 0.5 (of the glyph's centreline height)")
    need(g.bar_um < g.pitch_um, "bar_um must be below pitch_um")
    py = g.pitch_y_um or g.pitch_um
    need((g.bar_y_um or g.bar_um) < py, "bar_y_um must be below pitch_y_um")
    need(g.block >= 1 and g.cell_block >= 1, "block and cell_block must be >= 1")
    need(g.block_y >= 0, "block_y must be >= 0 (0: as block)")
    need(g.block_bar_um < g.pitch_um, "block_bar_um must be below pitch_um")
    need(g.label_every >= 1, "label_every must be >= 1")
    need(0 <= g.label_phase < g.label_every, "label_phase must lie in [0, label_every)")
    need(1 <= g.code_bits <= 12, "code_bits must lie in [1, 12]")
    need(g.pillar_short_um < g.pillar_long_um, "pillar_short_um must be below pillar_long_um")
    for k in range(1, 5):
        p, b = getattr(g, f"region_pitch_{k}_um"), getattr(g, f"region_bar_{k}_um")
        need(p > 0 and b < p, f"region_bar_{k}_um must be below region_pitch_{k}_um (> 0)")
    need(g.slot_count >= 1 and g.slot_round in (0, 1), "slot_count >= 1, slot_round 0 or 1")
    need(g.slot_width_um > 0, "slot_width_um must be > 0")
    widths = _slot_widths(g)
    need(len(widths) == g.slot_count, "slot_widths_um must list slot_count widths")
    need(all(w > 0 for w in widths), "slot widths must be > 0")
    need(g.hole_um < g.hole_pitch_um or g.kind != "holes", "hole_um must be below hole_pitch_um")
    need(g.ring_width_um < g.ring_um, "ring_width_um must be below ring_um")
    need(g.ring_bridges >= 0 and g.hex_count >= 1, "ring_bridges >= 0 and hex_count >= 1")
    need(g.well_count >= 0, "well_count must be >= 0")
    for flag in ("fold_open", "rim_mark_through", "centre_clear_round", "rim_text_through",
                 "text_upright"):  # fmt: skip
        need(getattr(g, flag) in (0, 1), f"{flag} must be 0 or 1")
    # parameters a kind does not draw are refused, not silently ignored
    need(g.angle_deg == 0 or g.kind not in _UNTURNED,
         f"angle_deg is not drawn for kind {g.kind!r} (turn the view instead)")  # fmt: skip
    hexagonal = g.lattice == "hex" and g.kind in ("mesh", "holes")
    need(not hexagonal or (g.shift == 0 and g.shift_y == 0),
         "shift and shift_y are not drawn for a hex lattice (its centre is a hole)")  # fmt: skip
    need(g.label_style not in ("ring", "tring") or g.label_ring_um > 0,
         "label_style 'ring' / 'tring' needs label_ring_um")  # fmt: skip
    need(g.label_style != "dot" or g.dot_um > 0, "label_style 'dot' needs dot_um")
    need(not g.label or g.label_glyph_um > 0, "a label needs label_glyph_um")
    for entry in _rim_marks(g):
        need(entry[0] in _EDGE_MARKS, f"rim_marks: {entry[0]!r} is not one of {_EDGE_MARKS}")
        need(entry[2] > 0, "rim_marks: each mark's size must be > 0")
    for row in _label_rows(g):
        for t in row:
            p = None if t == "_" else check_text(t)
            need(p is None, f"label_rows: {p}")
    need(g.rim_mark_count >= 1, "rim_mark_count must be >= 1")
    need(g.rim_mark_depth_um < g.disc_um / 2, "rim_mark_depth_um must be below the radius")
    need(g.centre_mark != "ring" or g.centre_clear_um < g.centre_mark_um,
         "a ring centre mark's hole (centre_clear_um) must be below centre_mark_um")  # fmt: skip
    need(g.centre_hole_um == 0 or g.kind != "holes"
         or 0.5 * (g.centre_hole_um + g.hole_um) < g.hole_pitch_um,
         "the centre hole must not reach its neighbours (centre_hole_um + hole_um below "
         "2 hole_pitch_um)")  # fmt: skip
    need(g.hole_flat_um < g.hole_um / 2, "hole_flat_um must be below the hole's radius")
    need(g.tab_chamfer_um < min(g.tab_width_um / 2, g.tab_length_um)
         or g.tab_length_um == 0, "tab_chamfer_um must be below half the tab's width and "
         "its length")  # fmt: skip
    need(g.tab_flare_um <= g.tab_length_um or g.tab_length_um == 0,
         "tab_flare_um must not exceed tab_length_um")  # fmt: skip
    need(not set(g.label_skip) - set(_SEQ_LETTERS), "label_skip lists letters A-Z")
    frame = g.frame_length_um > 0 or g.frame_width_um > 0
    need(not frame or (g.frame_length_um > 0 and g.frame_width_um > 0),
         "a frame needs frame_length_um and frame_width_um")  # fmt: skip
    need(g.field != "frame" or frame, "field 'frame' needs a frame outline")
    need(g.field != "box" or (g.field_cols >= 1 and g.field_rows >= 1),
         "field 'box' needs field_cols and field_rows")  # fmt: skip
    need(g.field != "stepped" or g.field_um > 0, "field 'stepped' needs field_um")
    need(g.lattice == "square" or g.field == "disc", "a hex lattice takes field 'disc'")
    need(g.rim_um < (min(g.frame_length_um, g.frame_width_um) if frame else g.disc_um) / 2,
         "rim_um must be below half the outline")  # fmt: skip
    for name in ("rim_text", "label"):
        if getattr(g, name):
            p = check_text(getattr(g, name))
            need(p is None, f"{name}: {p}")
    if g.centre_mark not in ("", "none", *_SYMBOL_MARKS, *_SHAPE_MARKS):
        p = check_text(g.centre_mark)
        need(p is None, f"centre_mark: {p}")
    _validate_block_codes(g, need)
    _validate_pad_and_poly(g, need)


def _pair_ints(text: str, what: str) -> tuple[int, int]:
    try:
        a, b = (int(t) for t in text.split(","))
    except ValueError:
        raise ValueError(f"{what} must be two integers 'a,b', got {text!r}") from None
    return a, b


def _block_moves(g: GridGeometry) -> dict[str, tuple[int, int]]:
    """``label_moves`` as {block name: (cell column, cell row)}."""
    out = {}
    for part in g.label_moves.split(";"):
        if not part.strip():
            continue
        name, _, cell = part.partition(":")
        out[name.strip()] = _pair_ints(cell.strip(), f"label_moves {part.strip()!r}")
    return out


def _validate_block_codes(g: GridGeometry, need: Callable) -> None:
    """The block-code fields (all off at their defaults)."""
    need(g.label_split in (0, 1), "label_split must be 0 or 1")
    need(g.glyph_advance >= 0, "glyph_advance must be >= 0")
    need(0 <= g.label_bar_overlap <= 1, "label_bar_overlap must lie in [0, 1]")
    kb, kby = g.block, g.block_y or g.block
    if g.block_array:
        nc, nr = _pair_ints(g.block_array, "block_array")
        need(nc >= 1 and nr >= 1, "block_array must name at least one block each way")
        need("blocks" in g.modes() and g.kind == "mesh" and g.lattice == "square",
             "block_array needs finder 'blocks' on a square mesh")  # fmt: skip
        need(g.label_text in ("rowcol", "coord"), "block_array names codes 'rowcol' or 'coord'")
    if g.block_array:  # the blocks a skip or a move names are blocks of the array
        nc, nr = _pair_ints(g.block_array, "block_array")
        if g.label_text == "coord":
            names = {_col_name(c) + str(r + 1) for c in range(nc) for r in range(nr)}
        else:
            names = {_col_name(r) + str(c + 1) for c in range(nc) for r in range(nr)}
        named = [t.strip() for t in g.label_skip_blocks.split(",") if t.strip()]
        named += list(_block_moves(g))
        for name in named:
            need(name in names, f"label_skip_blocks / label_moves: {name!r} is no block of "
                 f"block_array {g.block_array!r}")  # fmt: skip
    cells = [_pair_ints(g.label_cell, "label_cell")] if g.label_cell else []
    cells += list(_block_moves(g).values())
    for c, r in cells:
        need(0 <= c < kb and 0 <= r < kby, "label_cell / label_moves: a cell of the block")
    need(not (g.label_cell or g.label_moves or g.label_skip_blocks or g.label_pos == "bar")
         or g.block_array, "label_cell, label_moves, label_skip_blocks and label_pos 'bar' "
         "need block_array")  # fmt: skip


def _floats(text: str, what: str) -> list[float]:
    try:
        return [float(t) for t in text.replace(";", ",").split(",") if t.strip()]
    except ValueError:
        raise ValueError(f"{what} must be numbers, got {text!r}") from None


def _pad_chamfers(g: GridGeometry) -> tuple[float, float, float, float]:
    """``centre_pad_chamfers`` (tl, tr, br, bl), shares of the pad's smaller side."""
    v = _floats(g.centre_pad_chamfers, "centre_pad_chamfers") if g.centre_pad_chamfers else []
    return (v[0], v[1], v[2], v[3]) if len(v) == 4 else (0.0, 0.0, 0.0, 0.0)


def _rim_poly(g: GridGeometry) -> np.ndarray:
    """``rim_mark_poly`` as (n, 2) vertices in units of ``rim_mark_um``."""
    v = _floats(g.rim_mark_poly, "rim_mark_poly")
    return np.asarray(v, dtype=np.float64).reshape(-1, 2) if len(v) % 2 == 0 else np.zeros((0, 2))


def _glyph_variants() -> tuple[str, ...]:
    from ._glyphs import _VARIANTS

    return tuple(sorted(_VARIANTS))


def _glyph_style(g: GridGeometry) -> tuple[int, float, str] | None:
    """A block code's stroke style (arc segments per 90 degrees, corner radius in metres,
    variant), or None: the font's own."""
    if not (g.glyph_arc_segments or g.glyph_corner_um > 0.0 or g.glyph_variant):
        return None
    from ._glyphs import _ARC_SEG_90

    return (int(g.glyph_arc_segments or _ARC_SEG_90), float(g.glyph_corner_um) * _UM,
            g.glyph_variant)  # fmt: skip


def _validate_pad_and_poly(g: GridGeometry, need: Callable) -> None:
    """The centre pad and polygon rim mark (both off at their defaults)."""
    if g.centre_pad_chamfers:
        v = _floats(g.centre_pad_chamfers, "centre_pad_chamfers")
        need(len(v) == 4 and all(0.0 <= c <= 1.0 for c in v),
             "centre_pad_chamfers must be four shares 'tl,tr,br,bl' in [0, 1]")  # fmt: skip
        tl, tr, br, bl = v
        need(tl + tr <= 1.0 and tr + br <= 1.0 and br + bl <= 1.0 and bl + tl <= 1.0,
             "centre_pad_chamfers: two chamfers on one side reach past each other")  # fmt: skip
    need(g.centre_pad_hole_um >= 0.0, "centre_pad_hole_um must be >= 0")
    need(0 <= g.glyph_arc_segments <= 64, "glyph_arc_segments must lie in [0, 64]")
    need(g.glyph_corner_um >= 0.0, "glyph_corner_um must be >= 0")
    need(g.glyph_variant in ("", *_glyph_variants()),
         f"glyph_variant must be '' or one of {_glyph_variants()}")  # fmt: skip
    if g.centre_mark == "pad":
        w = g.centre_mark_width_um or g.centre_mark_um
        need(g.centre_pad_hole_um < min(w, g.centre_mark_um),
             "centre_pad_hole_um must be below the pad's sides")  # fmt: skip
    need(not (g.centre_pad_chamfers or g.centre_pad_hole_um) or g.centre_mark == "pad",
         "centre_pad_chamfers and centre_pad_hole_um need centre_mark 'pad'")  # fmt: skip
    if g.rim_mark == "poly" or g.rim_mark_poly:
        poly = _rim_poly(g)
        need(g.rim_mark == "poly" and poly.shape[0] >= 3 and bool(np.all(np.isfinite(poly)))
             and abs(_area(poly)) > 0.0,
             "rim_mark 'poly' needs rim_mark_poly, at least three 'x,y' vertices enclosing an "
             "area (and rim_mark_poly needs rim_mark 'poly')")  # fmt: skip


def _rim_marks(g: GridGeometry) -> list[tuple[str, float, float]]:
    """``rim_marks`` as (kind, angle_deg, size_um) entries ("flat@90@200; round_notch@0@250")."""
    out = []
    for part in g.rim_marks.replace(",", ";").split(";"):
        if not part.strip():
            continue
        bits = [b.strip() for b in part.split("@")]
        try:
            if len(bits) != 3:
                raise ValueError
            out.append((bits[0], float(bits[1]), float(bits[2])))
        except ValueError:
            raise ValueError(
                f"rim_marks: {part.strip()!r} is not kind@angle_deg@size_um"
            ) from None
    return out


def _label_rows(g: GridGeometry) -> list[list[str]]:
    """``label_rows`` as rows (top down) of tokens: '|' between rows, spaces between
    labels, '_' a block left unlabelled ("A B C|{square} M N _ P")."""
    if not g.label_rows.strip():
        return []
    return [row.split() for row in g.label_rows.split("|")]


def _slot_widths(g: GridGeometry) -> list[float]:
    if g.slot_widths_um.strip():
        try:
            return [float(v) for v in g.slot_widths_um.replace(";", ",").split(",") if v.strip()]
        except ValueError:
            raise ValueError("slot_widths_um must be a comma-separated list of numbers") from None
    return [g.slot_width_um] * g.slot_count


# ---------------------------------------------------------------------------------------------
# the template table on FilmsOnGridSpec (hooks of films_on_grid)
# ---------------------------------------------------------------------------------------------

TABLE_KEY = "grid_templates"
#: The packaged template table: one entry per catalogue template (data, not code).
TABLE_PATH = Path(__file__).resolve().parent.parent / "data" / "grid_templates.json"
#: Scale groups of the numbers a table entry reads from a picture of the grid.
SCALE_GROUPS = ("layout", "mark")


@dataclass(frozen=True)
class TableEntry:
    """One template of the packaged table: its geometry fields, the fields read from
    a picture of the grid (field -> scale group)."""

    name: str
    geometry: Mapping[str, Any]
    image: Mapping[str, str]


@lru_cache(maxsize=1)
def table() -> dict[str, TableEntry]:
    """The packaged template table (read and validated once per process)."""
    with TABLE_PATH.open(encoding="utf-8") as f:
        raw = json.load(f)
    out: dict[str, TableEntry] = {}
    names = {f.name for f in fields(GridGeometry)}
    for name, e in raw["templates"].items():
        where = f"{TABLE_PATH.name}: {name}"
        geom = dict(e["geometry"])
        GridGeometry.from_dict(geom, where)
        image = dict(e.get("image", {}))
        for k, grp in image.items():
            if k not in names or not k.endswith("_um") or grp not in SCALE_GROUPS:
                raise ValueError(f"{where}: image field {k!r} -> {grp!r} is not a length "
                                 f"field in a group of {SCALE_GROUPS}")  # fmt: skip
        out[name] = TableEntry(name, geom, image)
    return out


def _canonical(table_overrides: Mapping[str, Mapping[str, Any]]) -> str:
    return json.dumps(
        {str(n): {str(k): _plain_number(v) for k, v in dict(e).items()}
         for n, e in table_overrides.items()},
        sort_keys=True, separators=(",", ":"),
    )  # fmt: skip


@lru_cache(maxsize=256)
def overrides(text: str) -> dict[str, dict[str, Any]]:
    """``FilmsOnGridSpec.grid_templates`` (canonical JSON: template -> {field: value})
    parsed and checked: the fields are ``GridGeometry``'s."""
    if not text:
        return {}
    try:
        v = json.loads(text)
    except ValueError:
        raise ValueError(f"{TABLE_KEY} must be a JSON object of template -> fields") from None
    names = {f.name for f in fields(GridGeometry)}
    if not isinstance(v, dict) or not all(isinstance(e, dict) for e in v.values()):
        raise ValueError(f"{TABLE_KEY} must map template names to geometry fields")
    for name, e in v.items():
        unknown = sorted(set(e) - names)
        if unknown:
            raise ValueError(f"{TABLE_KEY}.{name}: unknown field(s) {', '.join(unknown)}")
    return v


def fold_dotted(d: Mapping[str, Any]) -> Mapping[str, Any]:
    """Fold ``grid_templates`` (a mapping or its canonical JSON) and ``grid_templates.<name>
    [.<field>]`` keys into the canonical JSON string the spec holds.

    A whole entry (``grid_templates.<name>``: a mapping, or None to drop the overrides
    given for it) comes before the fields given for it. Without such keys ``d`` comes
    back as it is."""
    dotted = [(str(k), v) for k, v in d.items() if str(k).startswith(TABLE_KEY + ".")]
    base = d.get(TABLE_KEY, "")
    if not dotted and isinstance(base, str):
        return d
    out = {k: v for k, v in d.items() if not str(k).startswith(TABLE_KEY + ".")}
    if isinstance(base, str):
        tbl = {n: dict(e) for n, e in overrides(base).items()}
    elif isinstance(base, Mapping):
        tbl = {str(n): dict(e) for n, e in base.items()}
    else:
        raise TypeError(f"{TABLE_KEY} must map template names to geometry fields")
    removed: set[str] = set()
    for key, v in sorted(dotted, key=lambda kv: (kv[0].count("."), kv[0])):
        parts = key.split(".")
        if len(parts) not in (2, 3) or not all(parts):
            raise ValueError(f"{key!r}: use {TABLE_KEY}.<template>[.<field>]")
        if len(parts) == 2:
            if v is None:
                tbl.pop(parts[1], None)
                removed.add(parts[1])
            elif isinstance(v, Mapping):
                tbl[parts[1]] = dict(v)
            else:
                raise ValueError(f"{key!r}: a template is a mapping (or None to drop it)")
        elif parts[1] not in removed:
            tbl.setdefault(parts[1], {})[parts[2]] = v
    out[TABLE_KEY] = _canonical(tbl) if tbl else ""
    return out


def key_problem(key: str) -> str | None:
    """Why a ``grid_templates...`` key addresses nothing (None when it is fine)."""
    parts = str(key).split(".")
    if len(parts) == 1:
        return None
    if len(parts) > 3 or not all(parts):
        return f"{key!r}: dotted keys are {TABLE_KEY}.<template>[.<field>]"
    names = {f.name for f in fields(GridGeometry)}
    if len(parts) == 3 and parts[2] not in names:
        return f"{key!r}: no grid template field {parts[2]!r}; known: {', '.join(sorted(names))}"
    return None


def _defaults() -> dict[str, Any]:
    return {f.name: f.default for f in fields(GridGeometry)}


def _reach_um(d: Mapping[str, Any]) -> tuple[float, float]:
    """How far from the centre (um) the open field and its index labels reach: the
    bound the prior fit keeps inside the disc (closed form, per field layout)."""
    g = {**_defaults(), **d}
    if g["frame_length_um"] > 0 or g["kind"] not in ("mesh", "folding"):
        return 0.0, 0.0
    px = g["pitch_um"]
    py = g["pitch_y_um"] or px
    bx = g["block"]
    by = g["block_y"] or bx
    if g["field"] == "stepped":
        fr = 0.5 * g["field_um"]
        hw = hh = fr
    elif g["field"] == "box":
        hw, hh = 0.5 * g["field_cols"] * px * bx, 0.5 * g["field_rows"] * py * by
        fr = math.hypot(hw, hh)
    else:
        fr = 0.5 * g["disc_um"] - g["rim_um"]
        hw = hh = fr
    lr = 0.0
    if "rim_index" in str(g["finder"]).split("+"):
        gh = g["index_glyph_um"] or g["glyph_um"]
        gap = g["index_gap_um"] or 0.5 * gh
        bar = g["bar_um"]
        # a side's label is a row's: one letter, or up to two numerals (~0.8 gh each)
        rows_letters = g["index_letters"] == "rows"
        tw = 0.8 * gh * (1 if rows_letters else 2)
        sides = set(g["index_sides"])
        side = (0.5 * bar + gap + tw) if sides & set("lr") else 0.0
        tb = (0.5 * bar + gap + gh) if sides & set("tb") else 0.0
        if g["field"] == "box":
            lr = max(math.hypot(hw + side, hh - 0.5 * py + 0.5 * gh) if side else 0.0,
                     math.hypot(hw - 0.5 * px + 0.5 * tw, hh + tb) if tb else 0.0)
        else:
            lr = fr + max(side, tb)
    return fr, lr


def _scaled(d: Mapping[str, Any], image: Mapping[str, str], s_layout: float,
            s_mark: float) -> dict[str, Any]:  # fmt: skip
    """``d`` with its image-read numbers scaled by their group's factor; the layout factor
    lowered where needed so the open field and its index labels keep ``min_rim_um`` of
    metal inside the disc (H3: a prior never draws a rimless grid)."""
    radius = 0.5 * float(d.get("disc_um", _defaults()["disc_um"]))
    rim_min = float(d.get("min_rim_um", _defaults()["min_rim_um"]))

    def at(s: float) -> dict[str, Any]:
        out = dict(d)
        for k, grp in image.items():
            if k in out:
                out[k] = float(out[k]) * (s if grp == "layout" else s_mark)
        return out

    def fits(s: float) -> bool:
        fr, lr = _reach_um(at(s))
        return fr <= radius - rim_min and lr <= radius - 0.5 * rim_min

    if fits(s_layout) or not any(g == "layout" for g in image.values()):
        return at(s_layout)
    lo, hi = 0.5 * min(1.0, s_layout), s_layout
    if not fits(lo):
        return at(s_layout)  # nothing a layout factor can fix: the template's own numbers
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if fits(mid) else (lo, mid)
    return at(lo)


@lru_cache(maxsize=512)
def _resolve(name: str, text: str, s_layout: float, s_mark: float) -> GridGeometry:
    tbl = table() if (name not in KINDS or text) else {}
    ov = overrides(text).get(name, {})
    if name in tbl:
        entry = tbl[name]
        d = dict(entry.geometry)
        image = {k: grp for k, grp in entry.image.items() if k not in ov}
    elif name in KINDS or name in overrides(text):
        d = {"kind": name} if name in KINDS else {}
        image = {}
    else:
        known = sorted(set(tbl) | set(KINDS) | set(overrides(text)))
        raise ValueError(f"grid_template {name!r} is neither a template nor a kind; "
                         f"known: {known}")  # fmt: skip
    d.update(ov)
    if image and (s_layout != 1.0 or s_mark != 1.0):
        d = _scaled(d, image, s_layout, s_mark)
    return GridGeometry.from_dict(d, f"{TABLE_KEY}.{name}")


def resolve(s: Any) -> tuple[str, GridGeometry]:
    """The template a spec names (``grid_template``): the packaged table's entry (or a
    kind's generic defaults), with the spec's overrides, its image-read numbers scaled by
    ``grid_layout_scale`` / ``grid_mark_scale`` (fitted inside the disc)."""
    name = s.grid_template
    return name, _resolve(name, s.grid_templates, float(s.grid_layout_scale),
                          float(s.grid_mark_scale))  # fmt: skip


def validate_spec(s: Any) -> None:
    """The catalogue fields of a films spec, for every carrier: the scales, the overrides'
    fields and values (each overridden template is built), and the template's name."""
    for f in ("grid_layout_scale", "grid_mark_scale"):
        if not getattr(s, f) > 0:
            raise ValueError(f"{f} must be > 0")
    for name in overrides(s.grid_templates):
        _resolve(name, s.grid_templates, 1.0, 1.0)
    if s.carrier == "catalogue":
        resolve(s)
    else:
        _resolve(s.grid_template, s.grid_templates, 1.0, 1.0)


def max_cell_m(s: Any) -> float:
    """A bound on a films cell's size (the films world's tear-edge reach), capped at
    ``_CELL_CAP`` of the disc."""
    _, g = resolve(s)
    if g.kind in ("mesh", "folding"):
        cell = max(g.pitch_um, g.pitch_y_um) * g.cell_block * max(1, g.block)
    elif g.kind == "holes":
        cell = g.hole_pitch_um
    elif g.kind == "aperture":
        cell = g.hole_um
    elif g.kind == "selective":
        cell = g.hex_um
    else:
        cell = g.disc_um
    return min(cell, _CELL_CAP * g.disc_um) * _UM


# ---------------------------------------------------------------------------------------------
# coverage engines
# ---------------------------------------------------------------------------------------------


class _View:
    """What a render needs of its view: pixel centres, size, bounds, projections."""

    def __init__(self, r: Any) -> None:
        self.r = r
        self.g = r.g
        self.p = r.p
        self.shape = r.shape
        self.npix = r.npix
        self.X = r.X
        self.Y = r.Y
        self.x = np.ascontiguousarray(r.X).ravel()
        self.y = np.ascontiguousarray(r.Y).ravel()
        self.bounds = r.bounds
        x0, y0, x1, y1 = r.bounds
        self.vc = (0.5 * (x0 + x1), 0.5 * (y0 + y1))
        self.vr = 0.5 * math.hypot(x1 - x0, y1 - y0)
        self._frames: dict[float, tuple[np.ndarray, np.ndarray]] = {}

    def proj(self, angle: float) -> tuple[float, float]:
        """Widths (a >= b) of the pixel's projection on a world axis at ``angle``."""
        d = self.g.rotation_rad - angle
        c, s = abs(math.cos(d)) * self.p, abs(math.sin(d)) * self.p
        return max(c, s), min(c, s)

    def frame(self, angle: float) -> tuple[np.ndarray, np.ndarray]:
        """Pixel centres (flat) in a frame turned by ``angle`` (radians)."""
        if angle not in self._frames:
            x, y = self.x, self.y
            if angle == 0.0:
                self._frames[angle] = (x, y)
            else:
                c, s = math.cos(angle), math.sin(angle)
                self._frames[angle] = (c * x + s * y, -s * x + c * y)
        return self._frames[angle]

    def disc(self, cx: float, cy: float, r: float) -> np.ndarray:
        """Coverage (flat) of a disc: the box filter of its locally straight edge."""
        x, y = self.x, self.y
        rho = np.hypot(x - cx, y - cy) if (cx or cy) else self.r.rho
        cov = (rho < r).astype(np.float64)
        near = np.flatnonzero(np.abs(rho - r) < 0.75 * self.p)
        if near.size:
            phi = np.arctan2(y[near] - cy, x[near] - cx) - self.g.rotation_rad
            c, s = np.abs(np.cos(phi)) * self.p, np.abs(np.sin(phi)) * self.p
            cov[near] = _trap_cdf_arr(r - rho[near], np.maximum(c, s), np.minimum(c, s))
        return cov


def _periodic(
    u: np.ndarray, period: float, centres: np.ndarray, widths: np.ndarray, a: float, b: float
) -> np.ndarray:
    """Coverage of bars (``widths`` at ``centres`` + k ``period``) for pixel centres ``u``."""
    order = np.argsort(centres, kind="stable")
    c, w = np.asarray(centres, float)[order], np.asarray(widths, float)[order]
    h = 0.5 * (a + b)
    gaps = np.roll(c - w / 2, -1) - (c + w / 2)
    gaps[-1] += period
    if h < 0.5 * min(float(w.min()), float(gaps.min())) and c.size == 1:
        t = u - c[0]
        d = np.abs(t - period * np.round(t / period))
        w0 = float(w[0])
        cov = (d < 0.5 * w0).astype(np.float64)
        near = np.flatnonzero(np.abs(d - 0.5 * w0) < h)
        if near.size:
            cov[near] = _trap_cdf(0.5 * w0 - d[near], a, b)
        return cov
    t = np.mod(u, period)
    if h < 0.5 * min(float(w.min()), float(gaps.min())):
        if c.size == 1:  # pragma: no cover - handled above
            d = np.abs(t - c[0])
            d = np.minimum(d, period - d)
            w0 = float(w[0])
            cov = (d < 0.5 * w0).astype(np.float64)
            near = np.flatnonzero(np.abs(d - 0.5 * w0) < h)
            if near.size:
                cov[near] = _trap_cdf(0.5 * w0 - d[near], a, b)
            return cov
        ext_c = np.concatenate([c - period, c, c + period])
        ext_w = np.tile(w, 3)
        k = np.searchsorted(ext_c, t)
        dl = t - ext_c[k - 1] - 0.5 * ext_w[k - 1]
        dr = ext_c[k] - 0.5 * ext_w[k] - t
        left = dl < dr
        cc = np.where(left, ext_c[k - 1], ext_c[k])
        ww = np.where(left, ext_w[k - 1], ext_w[k])
        d = np.abs(t - cc)
        cov = (d < 0.5 * ww).astype(np.float64)
        near = np.flatnonzero(np.abs(d - 0.5 * ww) < h)
        if near.size:
            cov[near] = _trap_cdf(0.5 * ww[near] - d[near], a, b)
        return cov
    n = int(min(_TABLE_MAX, max(_TABLE_MIN, math.ceil(_TABLE_PER_H * period / h))))
    ut = np.linspace(0.0, period, n + 1)
    table = np.zeros(n + 1)
    kk = math.ceil((h + float(w.max()) / 2) / period) + 1
    for ci, wi in zip(c, w, strict=True):
        for m in range(-kk, kk + 1):
            cc = ci + m * period
            table += _trap_cdf(cc + wi / 2 - ut, a, b) - _trap_cdf(cc - wi / 2 - ut, a, b)
    np.clip(table, 0.0, 1.0, out=table)
    f = t * (n / period)
    i0 = np.minimum(f.astype(np.int64), n - 1)
    fr = f - i0
    return table[i0] + fr * (table[i0 + 1] - table[i0])


def _explicit(u: np.ndarray, centres: Any, widths: Any, a: float, b: float) -> np.ndarray:
    """Coverage of a few bars at given centres and widths along one axis."""
    cov = np.zeros(u.shape)
    h = 0.5 * (a + b)
    for c, w in zip(np.atleast_1d(centres), np.atleast_1d(widths), strict=True):
        d = np.abs(u - c)
        cov[d <= 0.5 * w - h] += 1.0
        near = np.flatnonzero((d < 0.5 * w + h) & (d > 0.5 * w - h))
        if near.size:
            un = u[near]
            cov[near] += _trap_cdf(c + w / 2 - un, a, b) - _trap_cdf(c - w / 2 - un, a, b)
    return np.clip(cov, 0.0, 1.0)


def _half(d: np.ndarray, a: float, b: float) -> np.ndarray:
    """Share of each pixel on the positive side of a line at signed distance ``d``."""
    return _trap_cdf(d, a, b)


def _hex_round(s: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest triangular-lattice point (axial i, j) of fractional coordinates (cube rounding)."""
    x, z = s, t
    y = -s - t
    rx, ry, rz = np.round(x), np.round(y), np.round(z)
    dx, dy, dz = np.abs(rx - x), np.abs(ry - y), np.abs(rz - z)
    fx = (dx > dy) & (dx > dz)
    fz = ~fx & ~(dy > dz)
    rx = np.where(fx, -ry - rz, rx)
    rz = np.where(fz, -rx - ry, rz)
    return rx.astype(np.int64), rz.astype(np.int64)


_S3 = math.sqrt(3.0)


def _hex_open(
    view: _View,
    angle: float,
    ox: float,
    oy: float,
    pitch: float,
    bar: float,
    idx: np.ndarray | None = None,
    r_lim: float = math.inf,
) -> np.ndarray:
    """Open share of a honeycomb: hexagonal holes at a triangular lattice of spacing
    ``pitch`` in a frame turned by ``angle`` about (ox, oy), bars ``bar`` wide, holes
    beyond ``r_lim`` of the origin left out (a field mask cuts them anyway).

    Up to ``_HEX_MAX_HOLES`` holes reaching the view: each an exact polygon, one pass of
    the area rasteriser (they do not overlap). More (a fine honeycomb at a wide field):
    per pixel, the band coverage of the bars on the nearest hole's three pairs of faces,
    united as a product and scaled so its mean over a cell is the honeycomb's (within 0.1
    of a pixel at a Y junction), fading into the open fraction below ``_HEX_SHARP``
    pixel half-widths a pitch; the open fraction alone below ``_HEX_FLAT``."""
    a0, b0 = view.proj(angle)
    h = 0.5 * (a0 + b0)
    mean = ((pitch - bar) / pitch) ** 2
    n_out = view.npix if idx is None else idx.size
    if pitch < _HEX_FLAT * h:
        return np.full(n_out, mean)
    c, s_ = math.cos(angle), math.sin(angle)
    x0, y0, x1, y1 = view.bounds
    rc = (pitch - bar) / _S3  # a hole's circumradius
    # the holes that can reach the view: its box, clipped to the field disc's box
    if math.isfinite(r_lim):
        lim = r_lim + rc
        x0, y0 = max(x0, ox - lim), max(y0, oy - lim)
        x1, y1 = min(x1, ox + lim), min(y1, oy + lim)
        if x1 <= x0 or y1 <= y0:
            return np.zeros(n_out)
    xs = np.array([x0, x1, x1, x0]) - ox
    ys = np.array([y0, y0, y1, y1]) - oy
    u, v = c * xs + s_ * ys, -s_ * xs + c * ys
    t = v / (pitch * _S3 / 2)
    sv = u / pitch - t / 2
    j0, j1 = math.floor(t.min()) - 1, math.ceil(t.max()) + 1
    i0, i1 = math.floor(sv.min()) - 1, math.ceil(sv.max()) + 1
    if (i1 - i0 + 1) * (j1 - j0 + 1) <= 4 * _HEX_MAX_HOLES:
        ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1))
        hu = pitch * (ii.ravel() + jj.ravel() / 2)
        hv = pitch * _S3 / 2 * jj.ravel()
        keep = np.hypot(hu, hv) < r_lim + rc
        cx, cy = ox + c * hu[keep] - s_ * hv[keep], oy + s_ * hu[keep] + c * hv[keep]
        keep = np.hypot(cx - view.vc[0], cy - view.vc[1]) < view.vr + rc
        cx, cy = cx[keep], cy[keep]
        if cx.size == 0:
            return np.zeros(n_out)
        if cx.size <= _HEX_MAX_HOLES:
            th = angle + math.pi / 6 + np.arange(6) * math.pi / 3  # corners: faces at angle + k 60
            px = cx[:, None] + rc * np.cos(th)[None]
            py = cy[:, None] + rc * np.sin(th)[None]
            xa, ya = px.ravel(), py.ravel()
            xb, yb = np.roll(px, -1, axis=1).ravel(), np.roll(py, -1, axis=1).ravel()
            _it, pix, val = _cover_items(view.g, xa, ya, xb, yb, np.zeros(xa.size, np.int64), 1)
            out = np.clip(np.bincount(pix, val, minlength=view.npix), 0.0, 1.0)
            return out if idx is None else out[idx]
    blend = min(max((pitch / h - _HEX_FLAT) / (_HEX_SHARP - _HEX_FLAT), 0.0), 1.0)
    u, v = view.frame(angle)
    if idx is not None:
        u, v = u[idx], v[idx]
    u = u - (c * ox + s_ * oy)
    v = v - (-s_ * ox + c * oy)
    proj = [view.proj(angle + q * math.pi / 3) for q in range(3)]
    bars = _hex_band_bars(u, v, pitch, bar, h, proj)
    # the band union's mean over a cell (uniform samples of the unit rhombus), scaled to
    # the honeycomb's: the fallback keeps the open fraction exactly
    a_, b_ = np.meshgrid((np.arange(48) + 0.5) / 48, (np.arange(48) + 0.5) / 48)
    su, sv_ = pitch * (a_ + b_ / 2).ravel(), pitch * _S3 / 2 * b_.ravel()
    m = float(_hex_band_bars(su, sv_, pitch, bar, h, proj).mean())
    if m > 0.0:
        bars = np.clip(bars * ((1.0 - mean) / m), 0.0, 1.0)
    open_ = 1.0 - bars
    return open_ if blend >= 1.0 else blend * open_ + (1.0 - blend) * mean


def _hex_band_bars(
    u: np.ndarray, v: np.ndarray, pitch: float, bar: float, h: float, proj: list
) -> np.ndarray:
    """Bar share of pixels at lattice-frame (u, v): the band coverage of the bars on the
    nearest hole's three pairs of faces (projections ``proj``), united as a product."""
    t = v / (pitch * _S3 / 2)
    i, j = _hex_round(u / pitch - t / 2, t)
    du = u - pitch * (i + j / 2)
    dv = v - pitch * _S3 / 2 * j
    e = pitch / 2 - np.stack(
        [np.abs(du), np.abs(0.5 * du + _S3 / 2 * dv), np.abs(-0.5 * du + _S3 / 2 * dv)]
    )
    out = np.zeros(u.shape)
    near = np.flatnonzero(e.min(axis=0) < 0.5 * bar + h)
    if near.size:
        kept = np.ones(near.size)
        for q in range(3):
            a, b = proj[q]
            eq = e[q, near]
            cov = _trap_cdf(0.5 * bar - eq, a, b) - _trap_cdf(-0.5 * bar - eq, a, b)
            kept *= 1.0 - np.clip(cov, 0.0, 1.0)
        out[near] = 1.0 - kept
    return out


def _cover_items(
    grid: Any,
    xa: np.ndarray,
    ya: np.ndarray,
    xb: np.ndarray,
    yb: np.ndarray,
    item: np.ndarray,
    n_items: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact signed area coverage of closed edge sets, one window per item.

    Edges in world metres, ``item`` the item each belongs to; returns (item, flat pixel,
    value) of every touched pixel, value +1 per unit area a counter-clockwise (world)
    loop encloses. ``raster``'s cover/area accumulation, vectorised over windows: each
    item's edges are clipped to its window's rows, parts left of it collapse onto its
    left side, parts right of it are dropped, the pieces deposit into a buffer of all
    windows' rows, and one segmented running sum turns them into coverage.
    """
    e = np.zeros(0)
    ei = np.zeros(0, dtype=np.int64)
    if xa.size == 0 or n_items == 0:
        return ei, ei, e
    nx, ny = grid.nx, grid.ny
    ca, ra = grid.world_to_pixel(xa, ya)
    cb, rb = grid.world_to_pixel(xb, yb)
    order = np.argsort(item, kind="stable")
    item, ca, ra, cb, rb = item[order], ca[order], ra[order], cb[order], rb[order]
    starts = np.flatnonzero(np.r_[True, item[1:] != item[:-1]])
    present = item[starts]
    lo_c = np.minimum.reduceat(np.minimum(ca, cb), starts)
    hi_c = np.maximum.reduceat(np.maximum(ca, cb), starts)
    lo_r = np.minimum.reduceat(np.minimum(ra, rb), starts)
    hi_r = np.maximum.reduceat(np.maximum(ra, rb), starts)
    c0 = np.full(n_items, 0, dtype=np.int64)
    c1 = np.full(n_items, 0, dtype=np.int64)
    r0 = np.full(n_items, 0, dtype=np.int64)
    r1 = np.full(n_items, 0, dtype=np.int64)
    with np.errstate(invalid="ignore"):
        c0[present] = np.clip(np.floor(lo_c), 0, nx).astype(np.int64)
        c1[present] = np.clip(np.ceil(hi_c), 0, nx).astype(np.int64)
        r0[present] = np.clip(np.floor(lo_r), 0, ny).astype(np.int64)
        r1[present] = np.clip(np.ceil(hi_r), 0, ny).astype(np.int64)
    w_it = np.maximum(c1 - c0, 0)
    h_it = np.maximum(r1 - r0, 0)
    live = (w_it > 0) & (h_it > 0)
    keep = live[item]
    if not np.any(keep):
        return ei, ei, e
    item, ca, ra, cb, rb = item[keep], ca[keep], ra[keep], cb[keep], rb[keep]
    xa_, ya_ = ca - c0[item], ra - r0[item]
    xb_, yb_ = cb - c0[item], rb - r0[item]
    W = w_it[item].astype(np.float64)
    H = h_it[item].astype(np.float64)
    dy = yb_ - ya_
    k = (dy != 0.0) & (np.maximum(ya_, yb_) > 0.0) & (np.minimum(ya_, yb_) < H)
    k &= np.minimum(xa_, xb_) < W
    xa_, ya_, xb_, yb_, dy, W, H, item = (v[k] for v in (xa_, ya_, xb_, yb_, dy, W, H, item))
    if xa_.size == 0:
        return ei, ei, e
    out = np.flatnonzero((np.minimum(ya_, yb_) < 0.0) | (np.maximum(ya_, yb_) > H))
    if out.size:
        oxa, oya, odx, ody, oh = xa_[out], ya_[out], xb_[out] - xa_[out], dy[out], H[out]
        t_a = (0.0 - oya) / ody
        t_b = (oh - oya) / ody
        lo = np.clip(np.minimum(t_a, t_b), 0.0, 1.0)
        hi = np.clip(np.maximum(t_a, t_b), 0.0, 1.0)
        xa_[out], ya_[out] = oxa + lo * odx, np.clip(oya + lo * ody, 0.0, oh)
        xb_[out], yb_[out] = oxa + hi * odx, np.clip(oya + hi * ody, 0.0, oh)
    side = (np.minimum(xa_, xb_) < 0.0) | (np.maximum(xa_, xb_) > W)
    if np.any(side):
        sel = np.flatnonzero(side)
        px0, py0 = xa_[sel], ya_[sel]
        ex, ey = xb_[sel] - px0, yb_[sel] - py0
        ws = W[sel]
        with np.errstate(divide="ignore", invalid="ignore"):
            s0 = (0.0 - px0) / ex
            s1 = (ws - px0) / ex
        moving = ex != 0.0
        u1 = np.where(moving, np.clip(np.nan_to_num(np.minimum(s0, s1)), 0.0, 1.0), 1.0)
        u2 = np.where(moving, np.clip(np.nan_to_num(np.maximum(s0, s1)), 0.0, 1.0), 1.0)
        u_0 = np.concatenate([np.zeros_like(u1), u1, u2])
        u_1 = np.concatenate([u1, u2, np.ones_like(u1)])
        bx, by = np.tile(px0, 3), np.tile(py0, 3)
        vx, vy = np.tile(ex, 3), np.tile(ey, 3)
        w3 = np.tile(ws, 3)
        sx0 = np.clip(bx + u_0 * vx, 0.0, w3)
        sx1 = np.clip(bx + u_1 * vx, 0.0, w3)
        sy0 = by + u_0 * vy
        sy1 = by + u_1 * vy
        ok = (u_1 > u_0) & (sy1 != sy0) & ((sx0 < w3) | (sx1 < w3))
        rest = np.flatnonzero(~side)
        it3 = np.tile(item[sel], 3)
        xa_ = np.concatenate([xa_[rest], sx0[ok]])
        ya_ = np.concatenate([ya_[rest], sy0[ok]])
        xb_ = np.concatenate([xb_[rest], sx1[ok]])
        yb_ = np.concatenate([yb_[rest], sy1[ok]])
        item = np.concatenate([item[rest], it3[ok]])
    seg, share, cx, cy, mx = raster._split_cells(xa_, ya_, xb_, yb_)
    dys = share * (yb_ - ya_)[seg]
    fm = mx - cx
    it = item[seg]
    stride = w_it + 2
    base = np.zeros(n_items, dtype=np.int64)
    sizes = h_it * stride * live
    base[1:] = np.cumsum(sizes)[:-1]
    total = int(sizes.sum())
    cy = np.clip(cy, 0, h_it[it] - 1)
    cx = np.clip(cx, 0, w_it[it])
    flat = base[it] + cy * stride[it] + cx
    buf = np.bincount(
        np.concatenate([flat, flat + 1]),
        np.concatenate([dys * (1.0 - fm), dys * fm]),
        minlength=total,
    )[:total]
    # one running sum over every window row, restarted at each row
    rows_item = np.repeat(np.arange(n_items), h_it * live)
    row_len = stride[rows_item]
    row_start = np.zeros(rows_item.size, dtype=np.int64)
    row_start[1:] = np.cumsum(row_len)[:-1]
    cs = np.cumsum(buf)
    cs0 = np.concatenate([[0.0], cs])
    elem_row = np.repeat(np.arange(rows_item.size), row_len)
    cov = cs - cs0[row_start[elem_row]]
    col = np.arange(total) - row_start[elem_row]
    good = (col < w_it[rows_item][elem_row]) & (np.abs(cov) > _FLOOR)
    idx = np.flatnonzero(good)
    er = elem_row[idx]
    ri = rows_item[er]
    first_row = np.zeros(n_items, dtype=np.int64)
    first_row[1:] = np.cumsum(h_it * live)[:-1]
    row_local = er - first_row[ri]
    pix = (r0[ri] + row_local) * nx + c0[ri] + col[idx]
    # raster's accumulation counts a counter-clockwise PIXEL loop negative; a mirror
    # turns the world's orientation over
    sign = 1.0 if grid.mirror else -1.0
    return ri, pix.astype(np.int64), sign * cov[idx]


def _view_relation(view: _View, edges: tuple[np.ndarray, ...]) -> int:
    """How closed loops lie against the view: -1 when an edge's box meets the view's box
    (the engine draws them), else their winding number at the view's centre (0: they miss
    the view, 1: they cover all of it)."""
    xa, ya, xb, yb = edges
    x0, y0, x1, y1 = view.bounds
    m = view.p
    if np.any((np.maximum(xa, xb) >= x0 - m) & (np.minimum(xa, xb) <= x1 + m)
              & (np.maximum(ya, yb) >= y0 - m) & (np.minimum(ya, yb) <= y1 + m)):  # fmt: skip
        return -1
    px, py = view.vc
    up = (ya <= py) & (yb > py)
    down = (ya > py) & (yb <= py)
    with np.errstate(divide="ignore", invalid="ignore"):
        xc = xa + (py - ya) * (xb - xa) / (yb - ya)
    return int(np.sum(up & (xc > px)) - np.sum(down & (xc > px)))


def _arc(
    cx: float, cy: float, r: float, a0: float, a1: float, view: _View
) -> np.ndarray:
    """Points (k, 2) of an arc from a0 to a1 (radians, either way round), endpoints
    included: chords within ``_ARC_TOL_PX`` near the view, 64 a turn far from it."""
    span = a1 - a0
    big = abs(span)
    if big == 0.0 or r <= 0.0:
        return np.array([[cx + r * math.cos(a0), cy + r * math.sin(a0)]])
    sg = 1.0 if span > 0 else -1.0
    far = 2 * math.pi / 64
    ts = [np.linspace(0.0, big, max(2, math.ceil(big / far)) + 1)]
    tol = _ARC_TOL_PX * view.p
    near_step = 2 * math.acos(max(-1.0, 1.0 - tol / r)) if tol < 2 * r else math.pi
    near_step = max(near_step, 1e-7)
    vx, vy = view.vc
    reach = view.vr + 2 * r * (1 - math.cos(far / 2)) + 2 * view.p
    d = math.hypot(vx - cx, vy - cy)
    if d < 1e-12 * max(r, 1e-12):
        intervals = [(0.0, big)] if r < reach else []
    else:
        kappa = (d * d + r * r - reach * reach) / (2 * r * d)
        if kappa <= -1.0:
            intervals = [(0.0, big)]
        elif kappa >= 1.0:
            intervals = []
        else:
            beta = math.acos(kappa)
            phi = math.atan2(vy - cy, vx - cx)
            intervals = []
            for m in range(-2, 3):
                tc = (phi + 2 * math.pi * m - a0) * sg
                lo, hi = max(tc - beta, 0.0), min(tc + beta, big)
                if hi > lo:
                    intervals.append((lo, hi))
    for lo, hi in intervals:
        n = min(200000, max(2, math.ceil((hi - lo) / near_step)))
        ts.append(np.linspace(lo, hi, n + 1))
    t = np.unique(np.concatenate(ts))
    th = a0 + sg * t
    return np.stack([cx + r * np.cos(th), cy + r * np.sin(th)], axis=1)


def _rot(pts: np.ndarray, angle: float, cx: float = 0.0, cy: float = 0.0) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    x, y = pts[:, 0], pts[:, 1]
    return np.stack([cx + c * x - s * y, cy + s * x + c * y], axis=1)


def _rect(cx: float, cy: float, hx: float, hy: float, angle: float = 0.0) -> np.ndarray:
    p = np.array([(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)], dtype=np.float64)
    return _rot(p, angle, cx, cy)


def _stadium(
    cx: float, cy: float, hx: float, hy: float, angle: float, view: _View
) -> np.ndarray:
    """A rectangle 2 hx by 2 hy with the ends of its longer side rounded (CCW)."""
    if hx >= hy:
        e = hx - hy
        right = _arc(e, 0.0, hy, -math.pi / 2, math.pi / 2, view_local(view, cx, cy, angle))
        left = _arc(-e, 0.0, hy, math.pi / 2, 3 * math.pi / 2, view_local(view, cx, cy, angle))
    else:
        e = hy - hx
        right = _arc(0.0, e, hx, 0.0, math.pi, view_local(view, cx, cy, angle))
        left = _arc(0.0, -e, hx, math.pi, 2 * math.pi, view_local(view, cx, cy, angle))
    return _rot(np.concatenate([right, left]), angle, cx, cy)


class _LocalView:
    """A view seen from a shape's own frame (for arcs built in local coordinates)."""

    def __init__(self, view: _View, cx: float, cy: float, angle: float) -> None:
        c, s = math.cos(angle), math.sin(angle)
        dx, dy = view.vc[0] - cx, view.vc[1] - cy
        self.vc = (c * dx + s * dy, -s * dx + c * dy)
        self.vr = view.vr
        self.p = view.p


def view_local(view: _View, cx: float, cy: float, angle: float) -> Any:
    return _LocalView(view, cx, cy, angle)


def _disc_poly(cx: float, cy: float, r: float, view: Any) -> np.ndarray:
    return _arc(cx, cy, r, 0.0, 2 * math.pi, view)[:-1]


def _hexagon(cx: float, cy: float, apothem: float, angle: float) -> np.ndarray:
    """A hexagon whose faces face angle + k 60 degrees (CCW)."""
    rc = apothem / math.cos(math.pi / 6)
    th = angle + math.pi / 6 + np.arange(6) * math.pi / 3
    return np.stack([cx + rc * np.cos(th), cy + rc * np.sin(th)], axis=1)


def _loops_edges(loops: list[np.ndarray]) -> tuple[np.ndarray, ...]:
    if not loops:
        z = np.zeros(0)
        return z, z, z, z
    xa = np.concatenate([lp[:, 0] for lp in loops])
    ya = np.concatenate([lp[:, 1] for lp in loops])
    xb = np.concatenate([np.roll(lp[:, 0], -1) for lp in loops])
    yb = np.concatenate([np.roll(lp[:, 1], -1) for lp in loops])
    return xa, ya, xb, yb


@lru_cache(maxsize=1024)
def _glyph_edges(char: str, stroke: float, stencil: bool = False, *style: Any
                 ) -> tuple[np.ndarray, float, float, float]:  # fmt: skip
    """A character's signed edges (E, 4) in font units, its ink area and centroid; ``style``:
    (arc segments per 90 degrees, corner radius in font units, variant) or none."""
    g = glyph(char, stroke, stencil, *style)
    loops = list(g.polys)
    xa, ya, xb, yb = _loops_edges(loops)
    return np.stack([xa, ya, xb, yb], axis=1), g.area, g.centroid[0], g.centroid[1]


# ---------------------------------------------------------------------------------------------
# lattices
# ---------------------------------------------------------------------------------------------


class _Axis:
    """Bars along one frame axis: periodic (a lattice, every ``block``-th bar ``wb`` wide),
    explicit (a few bars at given centres) or none; cells are the gaps between bars
    (``cb`` periods of a periodic axis to a cell)."""

    def __init__(
        self,
        kind: str,
        L: float,
        p: float = 1.0,
        o: float = 0.0,
        w: float = 0.0,
        block: int = 1,
        wb: float = 0.0,
        cb: int = 1,
        centres: Any = (),
        widths: Any = (),
    ) -> None:
        self.kind, self.L = kind, L
        self.p, self.o, self.w, self.block, self.wb, self.cb = p, o, w, block, wb, cb
        order = np.argsort(np.asarray(centres, dtype=np.float64), kind="stable")
        self.c = np.asarray(centres, dtype=np.float64)[order]
        self.ws = np.asarray(widths, dtype=np.float64)[order]

    def bar_w(self, n: Any) -> Any:
        if self.block > 1:
            return np.where(np.mod(n, self.block) == 0, self.wb, self.w)
        return np.full(np.shape(n), self.w) if np.ndim(n) else self.w

    def index(self, u: np.ndarray) -> np.ndarray:
        if self.kind == "periodic":
            return np.floor((u - self.o) / (self.p * self.cb)).astype(np.int64)
        if self.kind == "explicit":
            return np.searchsorted(self.c, u).astype(np.int64)
        return np.zeros(np.shape(u), dtype=np.int64)

    def full_iv(self, n: Any) -> tuple[Any, Any]:
        n = np.asarray(n)
        if self.kind == "periodic":
            q = self.p * self.cb
            return self.o + n * q, self.o + (n + 1) * q
        if self.kind == "explicit":
            ext = np.concatenate([[-self.L], self.c, [self.L]])
            nn = np.clip(n, 0, self.c.size)
            return ext[nn], ext[nn + 1]
        return np.full(n.shape, -self.L), np.full(n.shape, self.L)

    def open_iv(self, n: Any) -> tuple[Any, Any]:
        n = np.asarray(n)
        if self.kind == "periodic":
            q = self.p * self.cb
            lo = self.o + n * q + 0.5 * self.bar_w(n * self.cb)
            hi = self.o + (n + 1) * q - 0.5 * self.bar_w((n + 1) * self.cb)
            return lo, hi
        if self.kind == "explicit":
            nn = np.clip(n, 0, self.c.size)
            cl = np.concatenate([[-self.L], self.c + self.ws / 2])
            ch = np.concatenate([self.c - self.ws / 2, [self.L]])
            return cl[nn], ch[nn]
        return np.full(n.shape, -self.L), np.full(n.shape, self.L)

    def span(self, lo: float, hi: float) -> tuple[int, int]:
        """Cell indices meeting [lo, hi]."""
        a = self.index(np.array([lo]))[0]
        b = self.index(np.array([hi]))[0]
        return int(a), int(b)

    def cov(self, u: np.ndarray, a: float, b: float) -> np.ndarray | None:
        if self.kind == "periodic":
            k = max(1, self.block)
            centres = np.arange(k) * self.p
            widths = np.array([self.bar_w(j) for j in range(k)], dtype=np.float64)
            return _periodic(u - self.o, k * self.p, centres, widths, a, b)
        if self.kind == "explicit" and self.c.size:
            return _explicit(u, self.c, self.ws, a, b)
        return None


class _RectLattice:
    """Two axes of bars in a frame turned by ``angle`` (radians) about the world origin."""

    def __init__(self, angle: float, ax: _Axis, ay: _Axis) -> None:
        self.angle, self.ax, self.ay = angle, ax, ay
        self.c, self.s = math.cos(angle), math.sin(angle)

    def to_frame(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.c * x + self.s * y, -self.s * x + self.c * y

    def to_world(self, u: Any, v: Any) -> tuple[Any, Any]:
        return self.c * u - self.s * v, self.s * u + self.c * v

    def cell_of(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u, v = self.to_frame(x, y)
        return self.ax.index(u), self.ay.index(v)

    def frame_box(self, i: Any, j: Any, full: bool = False) -> tuple[Any, Any, Any, Any]:
        iv = self.ax.full_iv if full else self.ax.open_iv
        jv = self.ay.full_iv if full else self.ay.open_iv
        u0, u1 = iv(i)
        v0, v1 = jv(j)
        return u0, v0, u1, v1

    def world_box(self, u0: Any, v0: Any, u1: Any, v1: Any) -> tuple[Any, Any, Any, Any]:
        if self.angle == 0.0:
            return u0, v0, u1, v1
        xs, ys = [], []
        for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1)):
            x, y = self.to_world(u, v)
            xs.append(x)
            ys.append(y)
        return (np.minimum.reduce(xs), np.minimum.reduce(ys), np.maximum.reduce(xs),
                np.maximum.reduce(ys))  # fmt: skip

    def range(self, b: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
        xs = np.array([b[0], b[2], b[2], b[0]])
        ys = np.array([b[1], b[1], b[3], b[3]])
        u, v = self.to_frame(xs, ys)
        i0, i1 = self.ax.span(float(u.min()), float(u.max()))
        j0, j1 = self.ay.span(float(v.min()), float(v.max()))
        return i0, j0, i1, j1

    def open_cov(self, view: _View, idx: np.ndarray | None = None) -> np.ndarray:
        u, v = view.frame(self.angle)
        if idx is not None:
            u, v = u[idx], v[idx]
        a, b = view.proj(self.angle)
        out = np.ones(u.shape)
        cx = self.ax.cov(u, a, b)
        if cx is not None:
            out *= 1.0 - cx
        cy = self.ay.cov(v, a, b)
        if cy is not None:
            out *= 1.0 - cy
        return out


class _HexLattice:
    """Hexagonal holes at a triangular lattice (centre spacing ``pitch``, bars ``bar``)."""

    def __init__(self, angle: float, pitch: float, bar: float, cb: int = 1,
                 r_lim: float = math.inf) -> None:  # fmt: skip
        self.angle, self.P, self.bar, self.cb = angle, pitch, bar, cb
        self.c, self.s = math.cos(angle), math.sin(angle)
        self.r_lim = r_lim  # holes beyond it are masked anyway: not drawn

    def to_frame(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.c * x + self.s * y, -self.s * x + self.c * y

    def cell_of(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = self.c * x + self.s * y
        v = -self.s * x + self.c * y
        P = self.P * self.cb
        t = v / (P * _S3 / 2)
        return _hex_round(u / P - t / 2, t)

    def centre(self, i: Any, j: Any) -> tuple[Any, Any]:
        P = self.P * self.cb
        u = P * (np.asarray(i) + np.asarray(j) / 2)
        v = P * _S3 / 2 * np.asarray(j)
        return self.c * u - self.s * v, self.s * u + self.c * v

    def box(self, i: Any, j: Any, full: bool = False) -> tuple[Any, Any, Any, Any]:
        cx, cy = self.centre(i, j)
        P = self.P * self.cb
        rc = (P if full else P - self.bar) / _S3  # circumradius
        return cx - rc, cy - rc, cx + rc, cy + rc

    def range(self, b: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
        xs = np.array([b[0], b[2], b[2], b[0]])
        ys = np.array([b[1], b[1], b[3], b[3]])
        u = self.c * xs + self.s * ys
        v = -self.s * xs + self.c * ys
        P = self.P * self.cb
        t = v / (P * _S3 / 2)
        s = u / P - t / 2
        return (math.floor(s.min()) - 1, math.floor(t.min()) - 1,
                math.ceil(s.max()) + 1, math.ceil(t.max()) + 1)  # fmt: skip

    def open_cov(self, view: _View, idx: np.ndarray | None = None) -> np.ndarray:
        return _hex_open(view, self.angle, 0.0, 0.0, self.P, self.bar, idx, self.r_lim)


# ---------------------------------------------------------------------------------------------
# marks and openings: items drawn as signed polygons
# ---------------------------------------------------------------------------------------------

#: Layers an item can lie in (see the module docstring).
_LAYERS = ("field", "cut", "metal", "metal2", "add", "sub", "add2", "mark")


@dataclass
class _Shape:
    """One item drawn from polygons built per view (they may hold arcs)."""

    layer: str
    cls: str  # "" (no label of its own), "orientation_mark", "finder_mark"
    attrs: dict[str, Any]
    box: tuple[float, float, float, float]
    build: Callable[[Any], list[np.ndarray]]


class _Glyphs:
    """Glyph strings, as columns: centre, ink height, angle, layer, text, label, stroke
    (None: the template's) and whether a cut string is a stencil."""

    def __init__(self) -> None:
        self.x: list[float] = []
        self.y: list[float] = []
        self.h: list[float] = []
        self.a: list[float] = []
        self.layer: list[str] = []
        self.text: list[str] = []
        self.cls: list[str] = []
        self.attrs: list[dict[str, Any]] = []
        self.st: list[float | None] = []
        #: a string's stroke style (``_glyph_style``; None: the font's)
        self.style: list[tuple[int, float, str] | None] = []

    def add(self, text: str, x: float, y: float, h: float, angle: float, layer: str, cls: str,
            attrs: dict[str, Any], stroke: float | None = None,
            style: tuple[int, float, str] | None = None) -> None:  # fmt: skip
        self.x.append(x)
        self.y.append(y)
        self.h.append(h)
        self.a.append(angle)
        self.layer.append(layer)
        self.text.append(text)
        self.cls.append(cls)
        self.attrs.append(attrs)
        self.st.append(stroke)
        self.style.append(style)

    def freeze(self, stroke: float, stencil: bool) -> None:
        self.stroke = stroke
        n = len(self.x)
        self.n = n
        self.X = np.asarray(self.x, dtype=np.float64)
        self.Y = np.asarray(self.y, dtype=np.float64)
        self.H = np.asarray(self.h, dtype=np.float64)
        self.A = np.asarray(self.a, dtype=np.float64)
        self.strokes = [stroke if v is None else v for v in self.st]
        # a cut string with counters is a stencil (bridges tie its islands to the metal)
        self.stencil = [stencil and lay == "cut" for lay in self.layer]
        # a box round each string: half its ink width and height, turned
        hw = np.zeros(n)
        hh = np.zeros(n)
        for k in range(n):
            _, box = layout(self.text[k], self.strokes[k])
            sc = scale_for(self.h[k], self.strokes[k])
            hw[k] = 0.5 * (box[2] - box[0]) * sc
            hh[k] = 0.5 * (box[3] - box[1]) * sc + 0.2 * self.h[k]
        rr = np.hypot(hw, hh)
        self.box = np.stack([self.X - rr, self.Y - rr, self.X + rr, self.Y + rr], axis=1)
        self.toks = [tokens(t) for t in self.text]


# ---------------------------------------------------------------------------------------------
# the carrier
# ---------------------------------------------------------------------------------------------


class CatalogueCarrier:
    """A catalogue grid as a films-world carrier (the ``_Mesh`` interface plus the
    ``carrier_view`` hook that draws a view's outline, bars, openings and marks)."""

    kind = "catalogue"
    #: The finder layout of a template with a fixed block array (``block_array``), else None.
    finder: Any = None

    def __init__(self, s: Any, key: int) -> None:
        self.name, g = resolve(s)
        self.geom = g
        self.key = key
        um = _UM
        self.R = g.disc_um * um / 2
        self.frame = g.frame_length_um > 0
        self.FL = g.frame_length_um * um / 2
        self.FW = g.frame_width_um * um / 2
        self.rim = g.rim_um * um
        self.angle = math.radians(g.angle_deg)
        self.cell_cls = "square"
        self.cell_kind = "square"
        self.shapes: list[_Shape] = []
        self.glyphs = _Glyphs()
        # outline extent (r_out: the films world's extent and placement span)
        r_ext = math.hypot(self.FL, self.FW) if self.frame else self.R
        if g.tab_length_um > 0:
            r_ext = max(r_ext, self.R + g.tab_length_um * um + g.tab_width_um * um)
        if g.lug_um > 0:
            r_ext = max(r_ext, self.R + g.lug_um * um)
        if g.foot_um > 0:
            r_ext = max(r_ext, math.hypot(g.foot_um, g.foot_length_um or g.foot_um) * um)
        if g.kind == "folding":
            if g.fold_open:
                r_ext = max(r_ext, 2 * self.R + g.fold_gap_um * um)
            r_ext = max(r_ext, self.R + g.fold_gap_um * um + 0.5 * g.tab_width_um * um)
        self.r_out = r_ext
        build = getattr(self, "_build_" + g.kind)
        build(g)
        self._outline_marks(g)
        self._marks(g)
        self.glyphs.freeze(g.stroke, g.cut_style == "stencil")
        self._placement: np.ndarray | None = None

    # --- the films world's carrier interface (delegated to the field) ----------------------

    def cell_of(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.f_cell_of(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))

    def open_box(self, i: Any, j: Any) -> tuple[Any, Any, Any, Any]:
        return self.f_box(i, j, False)

    def full_box(self, i: Any, j: Any) -> tuple[Any, Any, Any, Any]:
        return self.f_box(i, j, True)

    def cell_valid(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        return self.f_valid(np.asarray(i, dtype=np.int64), np.asarray(j, dtype=np.int64))

    def cell_range(self, b: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
        return self.f_range(b)

    def coverage(self, *args: Any) -> np.ndarray:  # pragma: no cover - the hook draws views
        raise NotImplementedError("a catalogue carrier draws its views in carrier_view")

    # --- lattices ------------------------------------------------------------------------

    def _axes(self, g: GridGeometry, L: float) -> tuple[_Axis, _Axis]:
        um = _UM
        px, py = g.pitch_um * um, (g.pitch_y_um or g.pitch_um) * um
        bx, by = g.bar_um * um, (g.bar_y_um or g.bar_um) * um
        wb = (g.block_bar_um or g.bar_um) * um
        ox, oy = g.shift * px, g.shift_y * py
        ky = g.block_y or g.block
        if g.field == "box":
            ox = -0.5 * g.field_cols * px * g.block
            oy = -0.5 * g.field_rows * py * ky
        ax = _Axis("periodic", L, px, ox, bx, g.block, wb, g.cell_block)
        wby = (g.block_bar_um or g.bar_y_um or g.bar_um) * um
        ay = _Axis("periodic", L, py, oy, by, ky, wby, g.cell_block)
        return ax, ay

    def _field_radius(self, g: GridGeometry) -> float:
        if self.frame:
            return math.hypot(self.FL - self.rim, self.FW - self.rim)
        return self.R - self.rim

    def _set_lattice(self, lat: _RectLattice | _HexLattice, g: GridGeometry) -> None:
        self.lat = lat
        self.r_in = self._field_radius(g)
        if g.field == "stepped":
            self.r_in = min(self.r_in, g.field_um * _UM / 2)
        if g.field == "box" and isinstance(lat, _RectLattice):
            w = g.field_cols * lat.ax.p * lat.ax.block
            h = g.field_rows * lat.ay.p * lat.ay.block
            self.r_in = min(self.r_in, 0.5 * math.hypot(w, h))
        if isinstance(lat, _HexLattice):
            self.f_cell_of = lat.cell_of
            self.f_box = lambda i, j, full: lat.box(i, j, full)
            self.f_range = lat.range
            r_in = self.r_in

            def valid_hex(i: np.ndarray, j: np.ndarray) -> np.ndarray:
                cx, cy = lat.centre(i, j)
                rc = (lat.P * lat.cb - lat.bar) / _S3
                return np.hypot(cx, cy) - rc < r_in

            self.f_valid = valid_hex
            return
        self.f_cell_of = lat.cell_of
        self.f_box = lambda i, j, full: lat.world_box(*lat.frame_box(i, j, full))
        self.f_range = lat.range
        self.f_valid = self._layout_valid(lat, g)

    def _layout_valid(self, lat: _RectLattice, g: GridGeometry) -> Callable:
        r_in = self.r_in
        um = _UM
        if g.field == "disc":

            def valid(i: np.ndarray, j: np.ndarray) -> np.ndarray:
                u0, v0, u1, v1 = lat.frame_box(i, j)
                du = np.maximum(np.maximum(u0, -u1), 0.0)
                dv = np.maximum(np.maximum(v0, -v1), 0.0)
                return (np.hypot(du, dv) < r_in) & (u1 > u0) & (v1 > v0)

            return valid
        if g.field == "frame":
            hx, hy = self.FL - self.rim, self.FW - self.rim

            def valid_f(i: np.ndarray, j: np.ndarray) -> np.ndarray:
                u0, v0, u1, v1 = lat.frame_box(i, j)
                return (u1 > -hx) & (u0 < hx) & (v1 > -hy) & (v0 < hy) & (u1 > u0) & (v1 > v0)

            return valid_f
        cb = max(1, g.cell_block)
        ax, ay = lat.ax, lat.ay
        kx, ky = ax.block, ay.block
        if g.field == "box":

            def valid_b(i: np.ndarray, j: np.ndarray) -> np.ndarray:
                n = i * cb
                m = j * cb
                return (n >= 0) & (n < g.field_cols * kx) & (m >= 0) & (m < g.field_rows * ky)

            return valid_b
        rf = g.field_um * um / 2

        def valid_s(i: np.ndarray, j: np.ndarray) -> np.ndarray:
            # a whole unit (block, or square) inside the field circle
            n = np.floor_divide(i * cb, kx) * kx
            m = np.floor_divide(j * cb, ky) * ky
            u0 = ax.o + n * ax.p + 0.5 * ax.bar_w(n)
            u1 = ax.o + (n + kx) * ax.p - 0.5 * ax.bar_w(n + kx)
            v0 = ay.o + m * ay.p + 0.5 * ay.bar_w(m)
            v1 = ay.o + (m + ky) * ay.p - 0.5 * ay.bar_w(m + ky)
            du = np.maximum(np.abs(u0), np.abs(u1))
            dv = np.maximum(np.abs(v0), np.abs(v1))
            return np.hypot(du, dv) <= rf

        return valid_s

    def _field_mask_shape(self, g: GridGeometry, lat: _RectLattice) -> None:
        """The open field of a stepped or box layout: its units' full boxes, row by row."""
        ax, ay = lat.ax, lat.ay
        k, ky = ax.block, ay.block
        R = self.r_out
        n_lo = math.floor((-R - ax.o) / ax.p) - k
        n_hi = math.ceil((R - ax.o) / ax.p) + k
        m_lo = math.floor((-R - ay.o) / ay.p) - ky
        m_hi = math.ceil((R - ay.o) / ay.p) + ky
        ns = np.arange(n_lo - (n_lo % k), n_hi + 1, k)
        ms = np.arange(m_lo - (m_lo % ky), m_hi + 1, ky)
        cb = max(1, g.cell_block)
        rects = []
        for m in ms:
            ok = self.f_valid(ns // cb, np.full(ns.size, m // cb))
            if not np.any(ok):
                continue
            sel = ns[ok]
            u0 = ax.o + sel.min() * ax.p
            u1 = ax.o + (sel.max() + k) * ax.p
            v0 = ay.o + m * ay.p
            v1 = ay.o + (m + ky) * ay.p
            rects.append((u0, v0, u1, v1))
        ang = lat.angle

        def build(view: Any) -> list[np.ndarray]:
            out = []
            for u0, v0, u1, v1 in rects:
                p = np.array([(u0, v0), (u1, v0), (u1, v1), (u0, v1)], dtype=np.float64)
                out.append(_rot(p, ang))
            return out

        if rects:
            ext = max(max(abs(r[0]), abs(r[2]), abs(r[1]), abs(r[3])) for r in rects) * 1.5
            self.shapes.append(_Shape("field", "", {}, (-ext, -ext, ext, ext), build))
        self.field_rects = rects

    def _build_mesh(self, g: GridGeometry) -> None:
        if g.cell_block > 1:
            self.cell_kind = "block"
        if g.lattice == "hex":
            self._set_lattice(_HexLattice(self.angle, g.pitch_um * _UM, g.bar_um * _UM,
                                          g.cell_block, self._field_radius(g)), g)  # fmt: skip
            self.field_rects = []
            self.mask = "disc"
            return
        ax, ay = self._axes(g, self.r_out)
        lat = _RectLattice(self.angle, ax, ay)
        self._set_lattice(lat, g)
        self.mask = g.field
        self.field_rects = []
        if g.field in ("stepped", "box"):
            self._field_mask_shape(g, lat)
        elif g.field == "frame":
            hx, hy = self.FL - self.rim, self.FW - self.rim
            self.shapes.append(_Shape("field", "", {}, (-hx, -hy, hx, hy),
                                      lambda view: [_rect(0.0, 0.0, hx, hy)]))  # fmt: skip

    def _build_parallel(self, g: GridGeometry) -> None:
        um = _UM
        L = self.r_out
        ax = _Axis("periodic", L, g.pitch_um * um, g.shift * g.pitch_um * um, g.bar_um * um)
        n = g.cross_bars
        if n > 0:
            c = (np.arange(n) - (n - 1) / 2) * g.cross_bar_gap_um * um
            ay = _Axis("explicit", L, centres=c, widths=np.full(n, g.cross_bar_um * um))
        else:
            ay = _Axis("none", L)
        lat = _RectLattice(self.angle, ax, ay)
        self._set_lattice(lat, dataclass_replace(g, field="disc"))
        self.mask = "disc"
        self.field_rects = []

    # --- regions ---------------------------------------------------------------------------

    def _region_lattice(self, g: GridGeometry, k: int, zone_bottom: bool = False) -> _RectLattice:
        um = _UM
        L = self.r_out
        p = getattr(g, f"region_pitch_{k}_um") * um
        w = getattr(g, f"region_bar_{k}_um") * um
        oy = g.zone_split_um * um if g.regions == "zones" else 0.0
        ay = _Axis("periodic", L, p, oy, w)
        if g.region_bars == "parallel" or g.regions == "zones":
            if zone_bottom and g.cross_bars > 0:
                n = g.cross_bars
                c = (np.arange(n) - (n - 1) / 2) * g.cross_bar_gap_um * um
                ax = _Axis("explicit", L, centres=c, widths=np.full(n, g.cross_bar_um * um))
            else:
                ax = _Axis("none", L)
        else:
            ax = _Axis("periodic", L, p, 0.0, w)
        return _RectLattice(0.0, ax, ay)

    def _build_regions(self, g: GridGeometry) -> None:
        um = _UM
        R = self.r_out
        dv = g.divider_um * um / 2
        split = g.zone_split_um * um
        if g.regions == "quadrants":
            # 1 top left, 2 top right, 3 bottom right, 4 bottom left
            boxes = [(-R, dv, -dv, R), (dv, dv, R, R), (dv, -R, R, -dv), (-R, -R, -dv, -dv)]
            lats = [self._region_lattice(g, k) for k in (1, 2, 3, 4)]
            dividers = [("x", 0.0), ("y", 0.0)]
        elif g.regions == "halves":
            boxes = [(-R, -R, -dv, R), (dv, -R, R, R)]
            lats = [self._region_lattice(g, k) for k in (1, 2)]
            dividers = [("x", 0.0)]
        else:
            boxes = [(-R, split + dv, R, R), (-R, -R, R, split - dv)]
            lats = [self._region_lattice(g, 1), self._region_lattice(g, 2, zone_bottom=True)]
            dividers = [("y", split)]
        self._regions_setup(g, boxes, lats, dividers)

    def _regions_setup(self, g: GridGeometry, boxes: list, lats: list, dividers: list) -> None:
        R = self.r_out
        self.r_in = self._field_radius(g)
        self.regions = []
        off = 0
        for box, lat in zip(boxes, lats, strict=True):
            i0, j0, i1, j1 = lat.range((max(box[0], -R), max(box[1], -R),
                                        min(box[2], R), min(box[3], R)))  # fmt: skip
            self.regions.append((box, lat, i0, i1, j0, j1, off))
            off += i1 - i0 + 1
        self.offsets = np.array([r[6] for r in self.regions], dtype=np.int64)
        self.dividers = dividers
        self.f_cell_of = self._r_cell_of
        self.f_box = self._r_box
        self.f_valid = self._r_valid
        self.f_range = self._r_range
        self.mask = "disc"
        self.field_rects = []

    def _r_which(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        g = self.geom
        if self.kind_regions == "quadrants":
            right, top = x >= 0, y >= 0
            q = np.where(top, np.where(right, 1, 0), np.where(right, 2, 3))
        elif self.kind_regions == "halves":
            q = (x >= 0).astype(np.int64)
        elif self.kind_regions == "zones":
            q = (y < g.zone_split_um * _UM).astype(np.int64)
        else:  # the two leaves of an open folding grid: the nearer centre
            (ax_, ay_), (bx_, by_) = self.leaf_centres
            q = ((x - bx_) ** 2 + (y - by_) ** 2 < (x - ax_) ** 2 + (y - ay_) ** 2).astype(np.int64)
        return q

    @property
    def kind_regions(self) -> str:
        return self.geom.regions if self.geom.kind == "regions" else "leaves"

    def _r_cell_of(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = self._r_which(x, y)
        i = np.zeros(x.shape, dtype=np.int64)
        j = np.zeros(x.shape, dtype=np.int64)
        for k, (_box, lat, i0, i1, _j0, _j1, off) in enumerate(self.regions):
            sel = q == k
            if np.any(sel):
                a, b = lat.cell_of(x[sel], y[sel])
                i[sel] = np.clip(a, i0, i1) - i0 + off
                j[sel] = b
        return i, j

    def _r_decode(self, i: np.ndarray) -> np.ndarray:
        return np.clip(np.searchsorted(self.offsets, i, side="right") - 1, 0, len(self.regions) - 1)

    def _r_box(self, i: Any, j: Any, full: bool) -> tuple[Any, Any, Any, Any]:
        i = np.asarray(i, dtype=np.int64)
        j = np.asarray(j, dtype=np.int64)
        scalar = i.ndim == 0
        i, j = np.atleast_1d(i), np.atleast_1d(j)
        out = [np.zeros(i.shape) for _ in range(4)]
        r = self._r_decode(i)
        for k, (box, lat, i0, _i1, _j0, _j1, off) in enumerate(self.regions):
            sel = r == k
            if not np.any(sel):
                continue
            n = i[sel] - off + i0
            bx = lat.world_box(*lat.frame_box(n, j[sel], full))
            out[0][sel] = np.maximum(bx[0], box[0])
            out[1][sel] = np.maximum(bx[1], box[1])
            out[2][sel] = np.minimum(bx[2], box[2])
            out[3][sel] = np.minimum(bx[3], box[3])
        if scalar:
            return tuple(float(v[0]) for v in out)  # type: ignore[return-value]
        return out[0], out[1], out[2], out[3]

    def _r_valid(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        r = self._r_decode(i)
        ok = np.zeros(i.shape, dtype=bool)
        for k, (_box, _lat, i0, i1, j0, j1, off) in enumerate(self.regions):
            sel = r == k
            n = i - off + i0
            ok |= sel & (n >= i0) & (n <= i1) & (j >= j0) & (j <= j1)
        x0, y0, x1, y1 = self._r_box(i, j, False)
        ok &= (x1 > x0) & (y1 > y0)
        du = np.maximum(np.maximum(x0, -x1), 0.0)
        dv = np.maximum(np.maximum(y0, -y1), 0.0)
        if self.kind_regions == "leaves":
            cx = np.array([c[0] for c in self.leaf_centres])[r]
            cy = np.array([c[1] for c in self.leaf_centres])[r]
            du = np.maximum(np.maximum(x0 - cx, cx - x1), 0.0)
            dv = np.maximum(np.maximum(y0 - cy, cy - y1), 0.0)
        return ok & (np.hypot(du, dv) < self.r_in_leaf if self.kind_regions == "leaves"
                     else np.hypot(du, dv) < self.r_in)  # fmt: skip

    def _r_range(self, b: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
        lo_i, lo_j, hi_i, hi_j = None, None, None, None
        for box, lat, i0, i1, j0, j1, off in self.regions:
            if box[0] > b[2] or box[2] < b[0] or box[1] > b[3] or box[3] < b[1]:
                continue
            a0, c0, a1, c1 = lat.range(b)
            a0, a1 = max(a0, i0), min(a1, i1)
            c0, c1 = max(c0, j0), min(c1, j1)
            if a1 < a0 or c1 < c0:
                continue
            ii0, ii1 = a0 - i0 + off, a1 - i0 + off
            lo_i = ii0 if lo_i is None else min(lo_i, ii0)
            hi_i = ii1 if hi_i is None else max(hi_i, ii1)
            lo_j = c0 if lo_j is None else min(lo_j, c0)
            hi_j = c1 if hi_j is None else max(hi_j, c1)
        if lo_i is None:
            return 0, 0, -1, -1
        return lo_i, lo_j, hi_i, hi_j  # type: ignore[return-value]

    def _regions_open(self, view: _View) -> np.ndarray:
        x, y = view.x, view.y
        a, b = view.proj(0.0)
        out = np.zeros(x.shape)
        if self.kind_regions == "leaves":
            for k, (_box, lat, *_r) in enumerate(self.regions):
                cx, cy = self.leaf_centres[k]
                m = view.disc(cx, cy, self.r_in_leaf)
                sel = np.flatnonzero(m > 0.0)
                if sel.size:
                    out[sel] += m[sel] * lat.open_cov(view, sel)
            return out
        # each pixel to the region its centre lies in; the pixels a region boundary crosses
        # take every region by its share of them
        h = 0.5 * (a + b)
        split = self.geom.zone_split_um * _UM
        q = self._r_which(x, y)
        if self.kind_regions == "quadrants":
            near = np.flatnonzero((np.abs(x) < h) | (np.abs(y) < h))
        elif self.kind_regions == "halves":
            near = np.flatnonzero(np.abs(x) < h)
        else:
            near = np.flatnonzero(np.abs(y - split) < h)
        q[near] = -1
        for k, (_box, lat, *_r) in enumerate(self.regions):
            sel = np.flatnonzero(q == k)
            if sel.size:
                out[sel] = lat.open_cov(view, sel)
        if near.size:
            xn, yn = x[near], y[near]
            if self.kind_regions == "quadrants":
                hx, hy = _half(xn, a, b), _half(yn, a, b)
                q_masks = [(1 - hx) * hy, hx * hy, hx * (1 - hy), (1 - hx) * (1 - hy)]
            elif self.kind_regions == "halves":
                hx = _half(xn, a, b)
                q_masks = [1 - hx, hx]
            else:
                hy = _half(yn - split, a, b)
                q_masks = [hy, 1 - hy]
            for m, (_box, lat, *_r) in zip(q_masks, self.regions, strict=True):
                out[near] += m * lat.open_cov(view, near)
        w = self.geom.divider_um * _UM
        if w > 0:
            for axis, c in self.dividers:
                u = x if axis == "x" else y
                out *= 1.0 - _explicit(u, [c], [w], a, b)
        return out * view.disc(0.0, 0.0, self.r_in)

    # --- folding grids ---------------------------------------------------------------------

    def _build_folding(self, g: GridGeometry) -> None:
        um = _UM
        psi = math.radians(g.fold_angle_deg) + math.pi / 2  # the hinge line's direction
        th2 = 2 * psi - self.angle
        if not g.fold_open:
            self._build_mesh(dataclass_replace(g, kind="mesh", field="disc", lattice="square"))
            u = uniform_cols(hash_ints(self.key, 0x0F01D), 2)[0]
            ax, ay = self._axes(g, self.r_out)
            ax.o += float(u[0]) * ax.p
            ay.o += float(u[1]) * ay.p
            self.leaf2 = _RectLattice(th2 + math.radians(g.fold_twist_deg), ax, ay)
            return
        d = self.R + 0.5 * g.fold_gap_um * um
        fa = math.radians(g.fold_angle_deg)
        c1 = (-d * math.cos(fa), -d * math.sin(fa))
        c2 = (d * math.cos(fa), d * math.sin(fa))
        self.leaf_centres = (c1, c2)
        self.r_in_leaf = self.R - self.rim
        lats = []
        for cx, cy, ang in ((c1[0], c1[1], self.angle), (c2[0], c2[1], th2)):
            ax, ay = self._axes(g, self.r_out)
            # each leaf's lattice centred on its own disc
            c, s = math.cos(ang), math.sin(ang)
            ax.o += c * cx + s * cy
            ay.o += -s * cx + c * cy
            lats.append(_RectLattice(ang, ax, ay))
        boxes = [(c[0] - self.R, c[1] - self.R, c[0] + self.R, c[1] + self.R) for c in (c1, c2)]
        self._regions_setup(g, boxes, lats, [])
        self.r_in = 2 * self.R + g.fold_gap_um * um

    # --- openings --------------------------------------------------------------------------

    def _openings(self, shapes: list[tuple[str, Any, tuple]], kind: str) -> None:
        """Openings as cells (0..n-1, 0): the nearest owns each point."""
        self.cell_cls = "slot"
        self.cell_kind = kind
        self.openings = shapes
        n = len(shapes)
        for k, (_typ, build, box) in enumerate(shapes):
            self.shapes.append(_Shape("field", "", {"opening": k}, box, build))
        cxs = np.array([0.5 * (b[0] + b[2]) for _, _, b in shapes])
        cys = np.array([0.5 * (b[1] + b[3]) for _, _, b in shapes])
        hxs = np.array([0.5 * (b[2] - b[0]) for _, _, b in shapes])
        hys = np.array([0.5 * (b[3] - b[1]) for _, _, b in shapes])
        self.r_in = float(np.max(np.hypot(np.abs(cxs) + hxs, np.abs(cys) + hys)))

        def cell_of(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            if n == 1:
                return np.zeros(x.shape, dtype=np.int64), np.zeros(x.shape, dtype=np.int64)
            best = np.full(x.shape, np.inf)
            idx = np.zeros(x.shape, dtype=np.int64)
            for k in range(n):
                qx = np.abs(x - cxs[k]) - hxs[k]
                qy = np.abs(y - cys[k]) - hys[k]
                dist = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(
                    np.maximum(qx, qy), 0
                )
                better = dist < best
                best = np.where(better, dist, best)
                idx = np.where(better, k, idx)
            return idx, np.zeros(x.shape, dtype=np.int64)

        def box(i: Any, j: Any, full: bool) -> tuple[Any, Any, Any, Any]:
            i = np.clip(np.asarray(i, dtype=np.int64), 0, n - 1)
            return cxs[i] - hxs[i], cys[i] - hys[i], cxs[i] + hxs[i], cys[i] + hys[i]

        self.f_cell_of = cell_of
        self.f_box = box
        self.f_valid = lambda i, j: (i >= 0) & (i < n) & (j == 0)
        self.f_range = lambda b: (0, 0, n - 1, 0)
        self.mask = "none"
        self.field_rects = []

    def _slot_shape(self, cx: float, cy: float, hx: float, hy: float, rounded: bool) -> tuple:
        box = (cx - hx, cy - hy, cx + hx, cy + hy)
        if rounded:
            return ("stadium", lambda view: [_stadium(cx, cy, hx, hy, 0.0, view)], box)
        return ("rect", lambda view: [_rect(cx, cy, hx, hy)], box)

    def _build_slots(self, g: GridGeometry) -> None:
        um = _UM
        widths = [w * um for w in _slot_widths(g)]
        gap = g.slot_bar_um * um
        total = sum(widths) + gap * (len(widths) - 1)
        x = -total / 2
        r_field = self.R - self.rim
        shapes = []
        for w in widths:
            cx = x + w / 2
            x += w + gap
            if g.slot_length_um > 0:
                hy = g.slot_length_um * um / 2
            else:  # as long as the field circle allows at the slot's far edge
                edge = max(abs(cx - w / 2), abs(cx + w / 2))
                hy = math.sqrt(max(r_field * r_field - edge * edge, 0.0))
                if g.slot_round:
                    hy = min(hy + w / 2, math.sqrt(max(r_field**2 - cx**2, 0.0)))
            shapes.append(self._slot_shape(cx, g.slot_offset_um * um, w / 2, hy, bool(g.slot_round)))
        self._openings(shapes, "slot")

    def _build_aperture(self, g: GridGeometry) -> None:
        r = g.hole_um * _UM / 2
        f = g.hole_flat_um * _UM
        if f <= 0:
            self._openings(
                [("disc", lambda view: [_disc_poly(0.0, 0.0, r, view)], (-r, -r, r, r))], "hole"
            )
            return
        # a D-shaped hole: the disc cut by a chord hole_flat_um from the centre
        th = math.radians(g.hole_flat_angle_deg)
        half = math.acos(f / r)

        def build(view: Any) -> list[np.ndarray]:
            return [_arc(0.0, 0.0, r, th + half, th + 2 * math.pi - half, view)]

        self._openings([("hole", build, (-r, -r, r, r))], "hole")

    def _build_ring(self, g: GridGeometry) -> None:
        um = _UM
        rm = g.ring_um * um / 2
        hw = g.ring_width_um * um / 2
        ro, ri = rm + hw, rm - hw
        nb = g.ring_bridges
        wb = g.ring_bridge_um * um / 2
        a0 = math.radians(g.ring_angle_deg)
        shapes = []
        if nb == 0:
            shapes.append(("ring", lambda view: [_disc_poly(0.0, 0.0, ro, view),
                                                 _disc_poly(0.0, 0.0, ri, view)[::-1]],
                           (-ro, -ro, ro, ro)))  # fmt: skip
        else:
            step = 2 * math.pi / nb
            for k in range(nb):
                b0, b1 = a0 + k * step, a0 + (k + 1) * step
                do, di = math.asin(min(wb / ro, 1.0)), math.asin(min(wb / ri, 1.0))

                def build(view: Any, b0: float = b0, b1: float = b1, do: float = do,
                          di: float = di) -> list[np.ndarray]:  # fmt: skip
                    outer = _arc(0.0, 0.0, ro, b0 + do, b1 - do, view)
                    inner = _arc(0.0, 0.0, ri, b1 - di, b0 + di, view)
                    return [np.concatenate([outer, inner])]

                th = np.linspace(b0, b1, 33)
                xs = np.concatenate([ro * np.cos(th), ri * np.cos(th)])
                ys = np.concatenate([ro * np.sin(th), ri * np.sin(th)])
                shapes.append(("ring", build, (xs.min(), ys.min(), xs.max(), ys.max())))
        self._openings(shapes, "ring")

    def _build_selective(self, g: GridGeometry) -> None:
        um = _UM
        a = g.hex_um * um / 2
        P = (g.hex_um + g.hex_bar_um) * um
        lat = _HexLattice(self.angle, P, g.hex_bar_um * um)
        # the first hex_count lattice points by distance from the centre (rings 0, 1, ...)
        rr = 1 + int(math.sqrt(g.hex_count))
        ii, jj = np.meshgrid(np.arange(-rr, rr + 1), np.arange(-rr, rr + 1))
        ii, jj = ii.ravel(), jj.ravel()
        cx, cy = lat.centre(ii, jj)
        d = np.round(np.hypot(cx, cy) / P, 6)
        order = np.lexsort((np.arctan2(cy, cx), d))[: g.hex_count]
        shapes = []
        for k in order:
            x, y = float(cx[k]), float(cy[k])
            rc = a / math.cos(math.pi / 6)
            shapes.append(("hexagon", lambda view, x=x, y=y: [_hexagon(x, y, a, self.angle)],
                           (x - rc, y - rc, x + rc, y + rc)))  # fmt: skip
        self._openings(shapes, "hexagon")
        index = {c: k for k, c in enumerate(zip(ii[order].tolist(), jj[order].tolist(), strict=True))}

        def cell_of(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            i, j = lat.cell_of(x, y)
            out = np.full(x.shape, -1, dtype=np.int64)
            for (a_, b_), k in index.items():
                out[(i == a_) & (j == b_)] = k
            # outside the openings' cells: the nearest opening (metal, hidden)
            miss = out < 0
            if np.any(miss):
                cxs, cys = cx[order], cy[order]
                d2 = (x[miss, None] - cxs[None]) ** 2 + (y[miss, None] - cys[None]) ** 2
                out[miss] = np.argmin(d2, axis=1)
            return out, np.zeros(x.shape, dtype=np.int64)

        self.f_cell_of = cell_of

    def _build_holes(self, g: GridGeometry) -> None:
        um = _UM
        self.cell_cls = "slot"
        self.cell_kind = "hole"
        P = g.hole_pitch_um * um
        r = g.hole_um * um / 2
        self.hole_r = r
        r_field = self.R - self.rim
        self.r_in = r_field
        if g.lattice == "hex":
            lat: Any = _HexLattice(self.angle, P, 0.0)
        else:
            ax = _Axis("periodic", self.r_out, P, g.shift * P - P / 2, 0.0)
            ay = _Axis("periodic", self.r_out, P, g.shift_y * P - P / 2, 0.0)
            lat = _RectLattice(self.angle, ax, ay)
        self.hlat = lat

        def centres(i: Any, j: Any) -> tuple[Any, Any]:
            if isinstance(lat, _HexLattice):
                return lat.centre(i, j)
            u = lat.ax.o + (np.asarray(i) + 0.5) * P
            v = lat.ay.o + (np.asarray(j) + 0.5) * P
            return lat.to_world(u, v)

        self.hole_centres = centres
        # the hole nearest the centre may be larger (centre_hole_um: a centre marker)
        ic, jc = (int(v[0]) for v in lat.cell_of(np.zeros(1), np.zeros(1)))
        rc = g.centre_hole_um * um / 2 if g.centre_hole_um > 0 else r
        self.hole_r = max(r, rc)

        def radius(i: Any, j: Any) -> Any:
            return np.where((np.asarray(i) == ic) & (np.asarray(j) == jc), rc, r)

        self.hole_radius = radius

        def valid(i: np.ndarray, j: np.ndarray) -> np.ndarray:
            cx, cy = centres(i, j)
            return np.hypot(cx, cy) + radius(i, j) <= r_field

        def box(i: Any, j: Any, full: bool) -> tuple[Any, Any, Any, Any]:
            cx, cy = centres(i, j)
            h = np.maximum(P / 2, radius(i, j)) if full else radius(i, j)
            return cx - h, cy - h, cx + h, cy + h

        self.f_cell_of = lat.cell_of
        self.f_valid = valid
        self.f_box = box
        self.f_range = lat.range
        self.mask = "none"
        self.field_rects = []

    def _build_wells(self, g: GridGeometry) -> None:
        um = _UM
        self.r_in = 0.0
        self.f_cell_of = lambda x, y: (np.zeros(x.shape, np.int64), np.zeros(x.shape, np.int64))
        self.f_box = lambda i, j, full: (np.zeros(np.shape(i)),) * 4
        self.f_valid = lambda i, j: np.zeros(np.shape(i), dtype=bool)
        self.f_range = lambda b: (0, 0, 0, 0)
        self.mask = "none"
        self.field_rects = []
        R = self.R
        cw, cd = g.cut_width_um * um / 2, g.cut_depth_um * um
        top = R - g.top_flat_um * um
        m = 0.2 * R
        # the flattened top and the U cut (removed), the wells on its floor (added)
        self.shapes.append(_Shape("sub", "", {}, (-R - m, top, R + m, R + m),
                                  lambda view: [_rect(0.0, 0.5 * (top + R + m), R + m,
                                                      0.5 * (R + m - top))]))  # fmt: skip
        floor = top - cd
        self.shapes.append(_Shape("sub", "", {}, (-cw, floor, cw, R + m),
                                  lambda view: [_rect(0.0, 0.5 * (floor + R + m), cw,
                                                      0.5 * (R + m - floor))]))  # fmt: skip
        n = g.well_count
        wr = g.well_um * um / 2
        for k in range(n):
            x = -cw + (k + 0.5) * 2 * cw / n
            self.shapes.append(_Shape(
                "add2", "orientation_mark", {"kind": "well", "well": k + 1},
                (x - wr, floor - wr, x + wr, floor + wr),
                lambda view, x=x: [_disc_poly(x, floor, wr, view)]))  # fmt: skip
            hl = g.well_label_um * um
            self.glyphs.add(str(k + 1), x, floor - wr - g.well_label_gap_um * um - hl / 2, hl,
                            0.0, "cut" if g.rim_mark_through else "mark", "finder_mark",
                            {"text": str(k + 1), "label": f"{g.code} well {k + 1}".strip()})  # fmt: skip

    # --- outline add-ons -------------------------------------------------------------------

    def _outline_marks(self, g: GridGeometry) -> None:
        um = _UM
        R = self.R
        m = 0.25 * R  # how far a removed shape overhangs the outline (any amount will do)
        if g.side_flat_um > 0:  # the disc cut by vertical chords side_flat_um from the centre
            xf = g.side_flat_um * um
            for sg in (-1.0, 1.0):
                cxs = sg * (xf + 0.5 * (R + m - xf))
                rect = _rect(cxs, 0.0, 0.5 * (R + m - xf), R + m)
                self.shapes.append(_Shape("sub", "", {}, (cxs - R, -R - m, cxs + R, R + m),
                                          lambda view, rect=rect: [rect]))  # fmt: skip
        if g.bottom_flat_um > 0:  # and by a horizontal chord bottom_flat_um above its bottom
            yb = -R + g.bottom_flat_um * um
            rect = _rect(0.0, 0.5 * (yb - R - m), R + m, 0.5 * (R + m + yb))
            self.shapes.append(_Shape("sub", "", {}, (-R - m, -R - m, R + m, yb),
                                      lambda view: [rect]))  # fmt: skip
        if self.frame:
            FL, FW = self.FL, self.FW
            self.shapes.append(_Shape("add", "", {}, (-FL, -FW, FL, FW),
                                      lambda view: [_rect(0.0, 0.0, FL, FW)]))  # fmt: skip
            if g.chamfer_um > 0:
                c = g.chamfer_um * um
                m = 0.5 * c
                tri = np.array([(FL - c - m, -FW - m), (FL + m, -FW - m), (FL + m, -FW + c + m)])
                self.shapes.append(_Shape("sub", "orientation_mark", {"kind": "chamfer"},
                                          (FL - c, -FW - c, FL + c, -FW + c),
                                          lambda view: [tri]))  # fmt: skip
        if g.tab_length_um > 0:
            # a paddle along tab_angle_deg: tab_neck_um wide at the disc's edge (0: as
            # wide as the tab), widening over tab_flare_um to tab_width_um, reaching
            # tab_length_um beyond the edge, its end's corners cut by tab_chamfer_um
            a = math.radians(g.tab_angle_deg)
            L, W = g.tab_length_um * um, g.tab_width_um * um / 2
            n = (g.tab_neck_um * um / 2) if g.tab_neck_um > 0 else W
            u0 = R - min(n, 0.9 * R)  # inside the disc wherever the neck meets it
            u1 = R + g.tab_flare_um * um
            uL = R + L
            c = g.tab_chamfer_um * um
            loc = np.array([(u0, -n), (R, -n), (u1, -W), (uL - c, -W), (uL, -W + c),
                            (uL, W - c), (uL - c, W), (u1, W), (R, n), (u0, n)])  # fmt: skip
            ox, oy = self.leaf_centres[0] if g.kind == "folding" and g.fold_open else (0.0, 0.0)
            poly = _rot(loc, a, ox, oy)
            b = (poly[:, 0].min(), poly[:, 1].min(), poly[:, 0].max(), poly[:, 1].max())
            self.shapes.append(_Shape("add", "orientation_mark", {"kind": "tab"}, b,
                                      lambda view, poly=poly: [poly]))  # fmt: skip
        if g.lug_um > 0:
            a = math.radians(g.lug_angle_deg)
            r = g.lug_um * um / 2
            cx, cy = R * math.cos(a), R * math.sin(a)
            self.shapes.append(_Shape("add", "orientation_mark", {"kind": "lug"},
                                      (cx - r, cy - r, cx + r, cy + r),
                                      lambda view: [_disc_poly(cx, cy, r, view)]))  # fmt: skip
        if g.foot_um > 0:
            # a rectangle with a corner at the centre, its diagonal near foot_angle_deg:
            # foot_length_um along foot_angle_deg - 45 degrees (0: square), foot_um along
            # foot_angle_deg + 45 degrees
            s = g.foot_um * um
            sl = (g.foot_length_um or g.foot_um) * um
            fa = math.radians(g.foot_angle_deg)
            ea = np.array([math.cos(fa - math.pi / 4), math.sin(fa - math.pi / 4)]) * sl
            eb = np.array([math.cos(fa + math.pi / 4), math.sin(fa + math.pi / 4)]) * s
            poly = np.array([(0.0, 0.0), ea, ea + eb, eb])
            b = (poly[:, 0].min(), poly[:, 1].min(), poly[:, 0].max(), poly[:, 1].max())
            self.shapes.append(_Shape("add", "orientation_mark", {"kind": "foot"}, b,
                                      lambda view: [poly]))  # fmt: skip
        if g.kind == "folding":
            a = math.radians(g.fold_angle_deg)
            gap = g.fold_gap_um * um
            w = g.hinge_um * um
            if g.fold_open:
                hl = 0.5 * gap + 0.05 * R
                poly = _rect(0.0, 0.0, hl, w / 2, a)
            else:
                mid = R + 0.5 * gap - 0.05 * R
                poly = _rect(mid * math.cos(a), mid * math.sin(a), 0.5 * gap + 0.05 * R, w / 2, a)
            b = (poly[:, 0].min(), poly[:, 1].min(), poly[:, 0].max(), poly[:, 1].max())
            self.shapes.append(_Shape("add", "orientation_mark", {"kind": "hinge"}, b,
                                      lambda view: [poly]))  # fmt: skip
            if g.fold_open:
                for c in self.leaf_centres:
                    self.shapes.append(_Shape(
                        "add", "", {}, (c[0] - R, c[1] - R, c[0] + R, c[1] + R),
                        lambda view, c=c: [_disc_poly(c[0], c[1], R, view)]))  # fmt: skip

    # --- marks -----------------------------------------------------------------------------

    def _band(self, angle: float) -> tuple[float, float]:
        """Where the solid metal lies along the ray at ``angle``: from the open field's
        edge to the outline's (distances from the centre)."""
        c, s = math.cos(angle), math.sin(angle)

        def exit_box(b: tuple[float, float, float, float]) -> float:
            # the ray's last point inside an axis-aligned box (0 when it misses)
            t0, t1 = 0.0, math.inf
            for o, d, lo, hi in ((0.0, c, b[0], b[2]), (0.0, s, b[1], b[3])):
                if abs(d) < 1e-15:
                    if not lo <= o <= hi:
                        return 0.0
                    continue
                a_, b_ = (lo - o) / d, (hi - o) / d
                t0, t1 = max(t0, min(a_, b_)), min(t1, max(a_, b_))
            return t1 if t1 >= t0 else 0.0

        if self.frame:
            hi = exit_box((-self.FL, -self.FW, self.FL, self.FW))
        else:
            hi = self.R
        if self.field_rects:
            lo = max(exit_box(r) for r in self.field_rects)
        elif self.frame and self.geom.field == "frame":
            lo = exit_box((-self.FL + self.rim, -self.FW + self.rim, self.FL - self.rim,
                           self.FW - self.rim))  # fmt: skip
        elif getattr(self, "openings", None):
            lo = max(exit_box(b) for _, _, b in self.openings)
        elif self.geom.kind in ("mesh", "parallel", "regions", "folding"):
            lo = hi - self.rim
        else:
            lo = 0.0
        return lo, hi

    def _rim_point(self, angle: float) -> tuple[float, float]:
        """The middle of the solid metal along the ray at ``angle``."""
        lo, hi = self._band(angle)
        r = 0.5 * (lo + hi)
        return r * math.cos(angle), r * math.sin(angle)

    def _rim_fit(self, angle: float, h: float, text: str = "") -> float:
        """A rim string's height, lowered where needed so the straight string, tangent at
        the middle of the solid band it is cut into, stays inside that band (its outer
        corners inside the outline, its inner edge outside the field)."""
        lo, hi = self._band(angle)
        if hi <= lo:
            return h
        margin = 0.25 * self.geom.min_rim_um * _UM
        r_c = 0.5 * (lo + hi)
        if self.frame or not text:
            return min(h, 0.9 * (hi - lo))
        hw = self._half_ink(text, 1.0, self.geom.stroke)[0]  # half width per metre of height

        def fits(hh: float) -> bool:
            return (math.hypot(r_c + 0.5 * hh, hw * hh) <= hi - margin
                    and r_c - 0.5 * hh >= lo + margin)  # fmt: skip

        if fits(h):
            return h
        a, b = 0.0, h
        for _ in range(40):
            mid = 0.5 * (a + b)
            a, b = (mid, b) if fits(mid) else (a, mid)
        return a

    def _text_angle(self, angle: float, upright: bool = True) -> float:
        """Text tangent to the rim, its top outward; turned over below the centre, so it
        reads upright there too (``upright``)."""
        if self.frame:
            return 0.0
        if upright and math.sin(angle) < -0.2:
            return angle + math.pi / 2
        return angle - math.pi / 2

    def _marks(self, g: GridGeometry) -> None:
        um = _UM
        code = g.code
        self.pointer_poly: np.ndarray | None = None
        #: Orientation marks' outlines, (kind, world polygon), for a finder layout's ``where``.
        self.mark_outlines: list[tuple[str, np.ndarray]] = []
        # centre mark, and the two bars through the centre drawn wider (centre_bar_um)
        if g.centre_mark not in ("", "none"):
            self._centre_mark(g)
        if g.centre_bar_um > 0 and hasattr(self, "lat"):
            half = self.r_in
            w = g.centre_bar_um * um
            bars = [_rect(0.0, 0.0, half, 0.5 * w, self.angle),
                    _rect(0.0, 0.0, 0.5 * w, half, self.angle)]  # fmt: skip
            self.shapes.append(_Shape("metal", "", {}, (-half, -half, half, half),
                                      lambda view: list(bars)))  # fmt: skip
        # rim marks
        a = math.radians(g.rim_mark_angle_deg)
        h = g.rim_mark_um * um
        mk = g.rim_mark
        through = "cut" if g.rim_mark_through else "mark"
        if mk in ("flag", "logo", "star"):
            x, y = self._rim_point(a)
            self.glyphs.add("{" + mk + "}", x, y, self._rim_fit(a, h, "{" + mk + "}"),
                            self._text_angle(a, upright=False), through, "orientation_mark",
                            {"kind": mk})  # fmt: skip
        elif mk in _EDGE_MARKS:
            self._edge_mark(g, mk, a, h)
        elif mk == "poly":  # finder
            self._rim_poly_mark(g, a, h, through)
        elif mk == "dots":
            inner = g.hole_um * um / 2 if g.kind == "aperture" else self.R - self.rim
            rd = 0.5 * (inner + self.R)
            n = g.rim_mark_count
            spread = math.radians(g.rim_mark_spread_deg)
            for k in range(n):
                off = k - (n - 1) / 2
                if spread > 0:  # each on its own radius, spread apart
                    ak = a + off * spread
                    x, y = rd * math.cos(ak), rd * math.sin(ak)
                else:  # side by side across the radius, rim_mark_gap_um apart
                    t = off * (h + g.rim_mark_gap_um * um)
                    x = rd * math.cos(a) - t * math.sin(a)
                    y = rd * math.sin(a) + t * math.cos(a)
                p = _rect(x, y, h / 2, h / 2)
                self.shapes.append(_Shape(through, "orientation_mark", {"kind": "dot", "dot": k},
                                          (x - h, y - h, x + h, y + h),
                                          lambda view, p=p: [p]))  # fmt: skip
        elif mk == "pointer":
            # a metal wedge from the field's edge (or rim_mark_r_um) towards the centre, h
            # long, rim_mark_width_um across its base (0: 0.6 h)
            base = g.rim_mark_r_um * um or self._band(a)[0]
            w = 0.5 * (g.rim_mark_width_um * um or 0.6 * h)
            er, et = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
            tri = np.array([
                (base * er[0] - w * et[0], base * er[1] - w * et[1]),
                (base * er[0] + w * et[0], base * er[1] + w * et[1]),
                ((base - h) * er[0], (base - h) * er[1])])  # fmt: skip
            tri = tri if _area(tri) > 0 else tri[::-1].copy()
            self.pointer_poly = tri
            b = (tri[:, 0].min(), tri[:, 1].min(), tri[:, 0].max(), tri[:, 1].max())
            self.shapes.append(_Shape("metal", "orientation_mark", {"kind": "pointer"}, b,
                                      lambda view: [tri]))  # fmt: skip
        for kind_k, ang_k, size_k in _rim_marks(g):
            self._edge_mark(g, kind_k, math.radians(ang_k), size_k * um)
        # rim text
        if g.rim_text:
            ta = math.radians(g.rim_text_angle_deg)
            x, y = self._rim_point(ta)
            self.glyphs.add(g.rim_text, x, y, self._rim_fit(ta, g.rim_text_um * um, g.rim_text),
                            self._text_angle(ta, bool(g.text_upright)),
                            "cut" if g.rim_text_through else "mark",
                            "orientation_mark", {"kind": "text", "text": g.rim_text})  # fmt: skip
        # the Identigrid label: a letter in a hole of the rim, and at the centre
        if g.label:
            d = g.label_um * um
            r_c = self.R - self.rim + g.label_offset_um * um
            x, y = 0.0, -r_c
            self.shapes.append(_Shape("cut", "orientation_mark", {"kind": "label_hole"},
                                      (x - d, y - d, x + d, y + d),
                                      lambda view: [_disc_poly(x, y, d / 2, view)]))  # fmt: skip
            self.glyphs.add(g.label, x, y, g.label_glyph_um * um, 0.0, "metal2", "finder_mark",
                            {"text": g.label, "label": f"{code} {g.label} rim".strip()})  # fmt: skip
        modes = g.modes()
        if "quadrants" in modes:
            for k in range(4):
                t = math.radians(g.quadrant_mark_angle_deg) - k * math.pi / 2
                x, y = self._rim_point(t)
                self.glyphs.add(str(k + 1), x, y, self._rim_fit(t, g.rim_text_um * um, str(k + 1)),
                                self._text_angle(t, bool(g.text_upright)), "cut", "finder_mark",
                                {"text": str(k + 1), "label": f"{code} quadrant {k + 1}".strip()})
        self.cell_label: dict[tuple[int, int], str] = {}
        if modes and g.kind in ("mesh", "folding") and hasattr(self, "lat"):
            self._finder(g, modes)

    def _centre_pad(self, g: GridGeometry, attrs: dict[str, Any]) -> None:
        """The centre pad (``centre_mark`` "pad"): a metal rectangle
        with 45-degree corner cuts (``centre_pad_chamfers``), turned with the lattice, and a
        round hole through it and the bars (``centre_pad_hole_um``)."""
        um = _UM
        H = g.centre_mark_um * um
        W = (g.centre_mark_width_um or g.centre_mark_um) * um
        m = min(W, H)
        tl, tr, br, bl = (c * m for c in _pad_chamfers(g))
        x0, x1, y0, y1 = -W / 2, W / 2, -H / 2, H / 2  # as read upright: y up
        pts = [(x0 + bl, y0), (x1 - br, y0), (x1, y0 + br), (x1, y1 - tr), (x1 - tr, y1),
               (x0 + tl, y1), (x0, y1 - tl), (x0, y0 + bl)]  # fmt: skip
        keep = [pts[k] for k in range(len(pts))
                if math.hypot(pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1]) > 1e-12]
        pad = _rot(np.array(keep, dtype=np.float64), self.angle)  # CCW
        rr = float(np.hypot(pad[:, 0], pad[:, 1]).max())
        hole = 0.5 * g.centre_pad_hole_um * um
        if hole > 0:  # through the pad and the bars under it
            self.shapes.append(_Shape("cut", "", {}, (-hole, -hole, hole, hole),
                                      lambda view: [_disc_poly(0.0, 0.0, hole, view)]))  # fmt: skip
            self.shapes.append(_Shape(
                "metal2", "orientation_mark", attrs, (-rr, -rr, rr, rr),
                lambda view: [pad, _disc_poly(0.0, 0.0, hole, view)[::-1]]))  # fmt: skip
        else:
            self.shapes.append(_Shape("metal", "orientation_mark", attrs, (-rr, -rr, rr, rr),
                                      lambda view: [pad]))  # fmt: skip
        self.mark_outlines.append(("centre", pad))

    def _rim_poly_mark(self, g: GridGeometry, a: float, h: float, through: str) -> None:
        """A polygon cut through the rim (``rim_mark`` "poly"): its
        vertices in units of its height about the middle of the solid band on the ray at
        ``a``, x along the rim, y outward; lowered to 0.9 of the band where it is narrower."""
        poly = _rim_poly(g)
        span = float(poly[:, 1].max() - poly[:, 1].min())
        h = self._rim_fit(a, h * span) / span
        cx, cy = self._rim_point(a)
        er, et = (math.cos(a), math.sin(a)), (math.sin(a), -math.cos(a))
        pts = np.stack([cx + h * (poly[:, 0] * et[0] + poly[:, 1] * er[0]),
                        cy + h * (poly[:, 0] * et[1] + poly[:, 1] * er[1])], axis=1)  # fmt: skip
        pts = pts if _area(pts) > 0 else pts[::-1].copy()
        b = (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()),
             float(pts[:, 1].max()))  # fmt: skip
        self.shapes.append(_Shape(through, "orientation_mark", {"kind": "poly"}, b,
                                  lambda view: [pts]))  # fmt: skip
        self.mark_outlines.append(("rim", pts))

    def _centre_mark(self, g: GridGeometry) -> None:
        """The centre mark (``centre_mark_um`` tall): a glyph in metal; with
        ``centre_clear_um`` the glyph stands in an opening of that size cleared of bars
        (a disc, or with ``centre_clear_round`` 0 a square along the lattice), ringed by
        ``centre_ring_um`` of metal. ``ring`` with a clearing is an annulus
        ``centre_mark_um`` across round an open hole ``centre_clear_um`` across; ``bowtie``
        is two triangles ``centre_mark_um`` tall meeting at the centre,
        ``centre_mark_width_um`` across (0: as tall)."""
        um = _UM
        h = g.centre_mark_um * um
        clear = g.centre_clear_um * um
        layer = "metal2" if clear > 0 else "metal"
        attrs = {"kind": "centre", "text": g.centre_mark}
        ang = self.angle
        if g.centre_mark == "pad":
            self._centre_pad(g, attrs)
            return
        if clear > 0:
            c = clear / 2
            if g.centre_clear_round or g.centre_mark == "ring":
                self.shapes.append(_Shape("cut", "", {}, (-c, -c, c, c),
                                          lambda view: [_disc_poly(0.0, 0.0, c, view)]))  # fmt: skip
            else:
                sq = _rect(0.0, 0.0, c, c, ang)
                r2 = c * math.sqrt(2.0)
                self.shapes.append(_Shape("cut", "", {}, (-r2, -r2, r2, r2),
                                          lambda view: [sq]))  # fmt: skip
            if g.centre_ring_um > 0 and g.centre_mark != "ring":
                ro = c + g.centre_ring_um * um
                self.shapes.append(_Shape(
                    "metal2", "", {}, (-ro, -ro, ro, ro),
                    lambda view: [_disc_poly(0.0, 0.0, ro, view),
                                  _disc_poly(0.0, 0.0, c, view)[::-1]]))  # fmt: skip
        if g.centre_mark == "ring" and clear > 0:
            ro, ri = h / 2, clear / 2
            self.shapes.append(_Shape(
                layer, "orientation_mark", attrs, (-ro, -ro, ro, ro),
                lambda view: [_disc_poly(0.0, 0.0, ro, view),
                              _disc_poly(0.0, 0.0, ri, view)[::-1]]))  # fmt: skip
            return
        if g.centre_mark == "bowtie":
            w = (g.centre_mark_width_um or g.centre_mark_um) * um
            tris = [
                _rot(np.array([(0.0, 0.0), (-w / 2, h / 2), (-w / 2, -h / 2)]), ang),
                _rot(np.array([(0.0, 0.0), (w / 2, -h / 2), (w / 2, h / 2)]), ang),
            ]
            rr = 0.5 * math.hypot(w, h)
            self.shapes.append(_Shape(layer, "orientation_mark", attrs, (-rr, -rr, rr, rr),
                                      lambda view: list(tris)))  # fmt: skip
            return
        if g.centre_mark == "hex_triangle":
            rc = (g.pitch_um - g.bar_um) * um / _S3  # the centre hole's corners
            w = g.bar_um * um
            th = ang + math.pi / 2 + np.arange(3) * 2 * math.pi / 3
            px, py = rc * np.cos(th), rc * np.sin(th)
            strips = []
            for k in range(3):
                xa, ya, xb, yb = px[k], py[k], px[(k + 1) % 3], py[(k + 1) % 3]
                ln = math.hypot(xb - xa, yb - ya)
                strips.append(_rect(0.5 * (xa + xb), 0.5 * (ya + yb), 0.5 * ln, 0.5 * w,
                                    math.atan2(yb - ya, xb - xa)))  # fmt: skip
            self.shapes.append(_Shape(layer, "orientation_mark", attrs, (-rc, -rc, rc, rc),
                                      lambda view: list(strips)))  # fmt: skip
            return
        text = _SYMBOL_MARKS.get(g.centre_mark, g.centre_mark)
        self.glyphs.add(text, 0.0, 0.0, h, ang, layer, "orientation_mark", attrs)

    def _edge_mark(self, g: GridGeometry, mk: str, a: float, h: float) -> None:
        """A mark cut into the outline's edge at angle ``a``: a ``notch`` (a V
        ``notch_angle_deg`` wide, ``h`` deep), a ``round_notch`` (``h`` across), a ``flat``
        (a chord ``h`` deep on the counter-clockwise side of ``a``) or ``slit`` s (``h`` wide,
        through the rim or ``rim_mark_depth_um`` deep; ``rim_mark_count`` side by side
        ``rim_mark_gap_um`` apart, or radial ``rim_mark_spread_deg`` apart)."""
        R = self.R
        m = 0.25 * R  # the removed shape's overhang beyond the outline (any amount will do)
        er = (math.cos(a), math.sin(a))
        et = (-er[1], er[0])

        def at(rr: float, tt: float) -> tuple[float, float]:
            return rr * er[0] + tt * et[0], rr * er[1] + tt * et[1]

        polys = []
        if mk == "notch":
            half = (h + m) * math.tan(0.5 * math.radians(g.notch_angle_deg))
            polys.append(np.array([at(R - h, 0.0), at(R + m, -half), at(R + m, half)])[::-1])
        elif mk == "round_notch":
            cx, cy = at(R, 0.0)
            self.shapes.append(_Shape("sub", "orientation_mark", {"kind": mk},
                                      (cx - h, cy - h, cx + h, cy + h),
                                      lambda view: [_disc_poly(cx, cy, h / 2, view)]))  # fmt: skip
            return
        elif mk == "flat":
            polys.append(np.array([at(R - h, 0.0), at(R - h, R + m), at(R + m, R + m),
                                   at(R + m, 0.0)])[::-1])  # fmt: skip
        elif mk == "chord":  # a straight cut, symmetric about the mark's angle
            polys.append(np.array([at(R - h, -R - m), at(R + m, -R - m), at(R + m, R + m),
                                   at(R - h, R + m)]))  # fmt: skip
        else:
            inner = g.hole_um * _UM / 2 if g.kind == "aperture" else R - self.rim
            inner -= 0.2 * h
            if g.rim_mark_depth_um > 0:
                inner = R - g.rim_mark_depth_um * _UM
            n = g.rim_mark_count
            spread = math.radians(g.rim_mark_spread_deg)
            for k in range(n):
                off = k - (n - 1) / 2
                if spread > 0:
                    ak = a + off * spread
                    ek, tk = (math.cos(ak), math.sin(ak)), (-math.sin(ak), math.cos(ak))
                    polys.append(np.array([
                        (rr * ek[0] + tt * tk[0], rr * ek[1] + tt * tk[1])
                        for rr, tt in ((inner, -h / 2), (R + m, -h / 2), (R + m, h / 2),
                                       (inner, h / 2))]))  # fmt: skip
                    continue
                t0 = off * (h + g.rim_mark_gap_um * _UM)
                polys.append(np.array([at(inner, t0 - h / 2), at(R + m, t0 - h / 2),
                                       at(R + m, t0 + h / 2), at(inner, t0 + h / 2)]))
        out = []
        for p in polys:
            out.append(p if _area(p) > 0 else p[::-1])
        pts = np.concatenate(out)
        b = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
        self.shapes.append(_Shape("sub", "orientation_mark", {"kind": mk}, b,
                                  lambda view, out=out: list(out)))  # fmt: skip

    # --- finder marks ----------------------------------------------------------------------

    def _valid_cells(self, g: GridGeometry) -> tuple[np.ndarray, np.ndarray]:
        i0, j0, i1, j1 = self.f_range((-self.r_out, -self.r_out, self.r_out, self.r_out))
        ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij")
        ii, jj = ii.ravel(), jj.ravel()
        ok = self.f_valid(ii, jj)
        # raster order from the top left: rows top down, columns left to right
        sel = np.flatnonzero(ok)
        order = np.lexsort((ii[sel], -jj[sel]))
        return ii[sel][order], jj[sel][order]

    def _in_field(self, x: float, y: float, rr: float) -> bool:
        """Whether a disc (centre, radius, m) lies in the open field: a finder glyph
        standing in an opening is drawn, and labelled, only there (no phantom marks)."""
        if self.mask == "disc" or not self.field_rects:
            if self.frame and self.geom.field == "frame":
                hx, hy = self.FL - self.rim, self.FW - self.rim
                return abs(x) + rr <= hx and abs(y) + rr <= hy
            return math.hypot(x, y) + rr <= self.r_in
        u, v = self.lat.to_frame(np.array([x]), np.array([y]))
        u0, v0 = float(u[0]), float(v[0])
        for du, dv in ((-rr, -rr), (rr, -rr), (rr, rr), (-rr, rr)):
            if not any(r[0] <= u0 + du <= r[2] and r[1] <= v0 + dv <= r[3]
                       for r in self.field_rects):  # fmt: skip
                return False
        return True

    def _box_in_field(self, u0: float, v0: float, u1: float, v1: float) -> bool:
        """Whether a box of the lattice frame lies in the open field (its corners)."""
        if self.field_rects and self.mask != "disc":
            return any(r[0] <= u0 + 1e-12 and u1 <= r[2] + 1e-12 and r[1] <= v0 + 1e-12
                       and v1 <= r[3] + 1e-12 for r in self.field_rects)  # fmt: skip
        xs, ys = self.lat.to_world(np.array([u0, u1, u1, u0]), np.array([v0, v0, v1, v1]))
        return all(self._in_field(float(x), float(y), 0.0) for x, y in zip(xs, ys, strict=True))

    def _on_metal(self, x: float, y: float, rr: float) -> bool:
        """Whether a disc lies inside the outline (a glyph cut into the rim)."""
        if self.frame:
            return abs(x) + rr <= self.FL and abs(y) + rr <= self.FW
        return math.hypot(x, y) + rr <= self.R - 0.25 * self.geom.min_rim_um * _UM

    def _under_pointer(self, x: float, y: float, rr: float) -> bool:
        """Whether a label there would touch the pointer or the centre mark."""
        g = self.geom
        if g.centre_mark not in ("", "none"):
            hw, hh = self._centre_half()
            u, v = self.lat.to_frame(np.array([x]), np.array([y])) if hasattr(self, "lat") \
                else (np.array([x]), np.array([y]))
            du = max(abs(float(u[0])) - hw, 0.0)
            dv = max(abs(float(v[0])) - hh, 0.0)
            if math.hypot(du, dv) < rr:
                return True
        p = self.pointer_poly
        if p is None:
            return False
        return _dist_to_poly(x, y, p) < rr

    def _centre_half(self) -> tuple[float, float]:
        """Half extents of the centre mark (its ink, or its clearing) along the lattice."""
        g = self.geom
        um = _UM
        c = 0.5 * g.centre_clear_um * um + g.centre_ring_um * um
        if g.centre_mark in ("bowtie", "pad"):
            hw = 0.5 * (g.centre_mark_width_um or g.centre_mark_um) * um
            return max(hw, c), max(0.5 * g.centre_mark_um * um, c)
        if g.centre_mark in ("ring", "hex_triangle"):
            r = 0.5 * g.centre_mark_um * um if g.centre_mark == "ring" else (
                (g.pitch_um - g.bar_um) * um / _S3)
            return max(r, c), max(r, c)
        hw, hh = self._half_ink(_SYMBOL_MARKS.get(g.centre_mark, g.centre_mark),
                                g.centre_mark_um * um, g.stroke)  # fmt: skip
        return max(hw, c), max(hh, c)

    def _half_ink(self, text: str, h: float, stroke: float) -> tuple[float, float]:
        """Half the width and height of a string's ink (h tall)."""
        box = layout(text, stroke)[1]
        sc = scale_for(h, stroke)
        return 0.5 * (box[2] - box[0]) * sc, 0.5 * (box[3] - box[1]) * sc

    def _glyph_radius(self, text: str, h: float, stroke: float) -> float:
        """The radius of a disc round a string's ink (h tall), centred on it."""
        box = layout(text, stroke)[1]
        sc = scale_for(h, stroke)
        return 0.5 * math.hypot((box[2] - box[0]) * sc, (box[3] - box[1]) * sc)

    def _finder(self, g: GridGeometry, modes: tuple[str, ...]) -> None:
        um = _UM
        lat = self.lat
        code = g.code
        gh = g.glyph_um * um
        st = g.stroke
        ii, jj = self._valid_cells(g)
        if ii.size == 0:
            return
        cols = {v: k for k, v in enumerate(sorted(set(ii.tolist())))}
        rows = {v: k for k, v in enumerate(sorted(set(jj.tolist()), reverse=True))}
        tilt = self.angle
        rect = isinstance(lat, _RectLattice)
        if rect:
            u0, v0, u1, v1 = lat.frame_box(ii, jj)  # open boxes, lattice frame
            fu0, _fv0, _fu1, fv1 = lat.frame_box(ii, jj, full=True)
        else:
            ccx, ccy = lat.centre(ii, jj)

        def world(u: float, v: float) -> tuple[float, float]:
            x, y = lat.to_world(u, v) if rect else (u, v)
            return float(x), float(y)

        seq = tuple(t for t in _SEQ if t not in g.label_skip) if g.label_skip else _SEQ
        label_rows = _label_rows(g)
        used = [0]

        def text_for(col: int, row: int) -> str:
            k = used[0]
            if g.label_text in ("seq", "symbols"):
                pool = seq if g.label_text == "seq" else _SYMBOLS
                if k >= len(pool):
                    raise ValueError(f"{self.name}: more finder labels than its sequence holds "
                                     f"({len(pool)}): labels would repeat")  # fmt: skip
                return pool[k]
            if g.label_text == "coord":
                return _col_name(col) + str(row + 1)
            return _col_name(row) + str(col + 1)  # rowcol: a row letter and a column number

        def size_of(text: str) -> float:
            if g.label_style in ("ring", "tring"):
                return 0.5 * g.label_ring_um * um * 1.25
            if g.label_style == "dot":
                return 0.5 * g.dot_um * um
            return self._glyph_radius(text, gh, st)

        def place(text: str, x: float, y: float, attrs: dict) -> None:
            if g.label_style == "dot":
                self.glyphs.add("{dot}", x, y, g.dot_um * um, tilt, "metal", "", {})
                self.glyphs.add(text, x, y, gh, tilt, "cut", "finder_mark", attrs)
                return
            if g.label_style in ("ring", "tring"):
                sym = "{ring}" if g.label_style == "ring" else "{tring}"
                self.glyphs.add(sym, x, y, g.label_ring_um * um, tilt, "metal", "", {},
                                stroke=g.label_ring_stroke)  # fmt: skip
            self.glyphs.add(text, x, y, gh, tilt, "metal", "finder_mark", attrs)

        def anchor(n: int, text: str) -> tuple[float, float]:
            """Where a cell's glyph stands (world): its centre, its top-left corner, against
            its top bar, or on the bar crossing at its top left (a hex cell's top vertex)."""
            if not rect:
                if g.label_anchor == "crossing":
                    rc = lat.P * lat.cb / _S3
                    return (float(ccx[n]) - rc * math.sin(lat.angle),
                            float(ccy[n]) + rc * math.cos(lat.angle))  # fmt: skip
                return float(ccx[n]), float(ccy[n])
            if g.label_anchor == "crossing":
                return world(float(fu0[n]), float(fv1[n]))
            if g.label_pos == "corner":  # its ink box a stroke into the bars at the corner
                hw, hh = self._half_ink(text, gh, st)
                d = 0.5 * st * gh
                return world(float(u0[n]) + hw - d, float(v1[n]) - hh + d)
            if g.label_pos == "top":  # the glyph's top a stroke into the bar above it
                return world(0.5 * float(u0[n] + u1[n]), float(v1[n]) + st * gh * 0.5 - 0.5 * gh)
            return world(0.5 * float(u0[n] + u1[n]), 0.5 * float(v0[n] + v1[n]))

        def note(i: int, j: int, label: str) -> None:
            self.cell_label.setdefault((int(i), int(j)), label)

        if "rim_index" in modes and rect:
            self._rim_index(g, lat, ii, jj, cols, rows, (u0, v0, u1, v1), note)
        if "cells" in modes:
            for n in range(ii.size):
                c, r = cols[int(ii[n])], rows[int(jj[n])]
                c, r = c - g.label_phase, r - g.label_phase
                if c % g.label_every or r % g.label_every:
                    continue
                probe = text_for(c // g.label_every, r // g.label_every)
                x, y = anchor(n, probe)
                if not self._in_field(x, y, size_of(probe)) or self._under_pointer(
                        x, y, size_of(probe)):  # fmt: skip
                    continue
                used[0] += 1
                label = f"{code} {probe}".strip()
                place(probe, x, y, {"text": probe, "label": label, "cell_ix": int(ii[n]),
                                    "cell_iy": int(jj[n])})  # fmt: skip
                note(ii[n], jj[n], label)
        if "blocks" in modes and rect and g.block_array:  # finder: a fixed block array
            self._block_codes(g, lat, note)
        elif "blocks" in modes and rect:
            ax, ay = lat.ax, lat.ay
            kb, kby = ax.block, ay.block
            cb = max(1, g.cell_block)
            bn = np.floor_divide(ii * cb, kb)
            bm = np.floor_divide(jj * cb, kby)
            keys = sorted(set(zip(bn.tolist(), bm.tolist(), strict=True)), key=lambda t: (-t[1], t[0]))
            bcols = {v: k for k, v in enumerate(sorted({t[0] for t in keys}))}
            row_of = {v: k for k, v in enumerate(sorted({t[1] for t in keys}, reverse=True))}
            per_row: dict[int, list[int]] = {}
            for n, m in keys:
                per_row.setdefault(m, []).append(n)
            cells_of: dict[tuple[int, int], list[int]] = {}
            for q in range(ii.size):
                cells_of.setdefault((int(bn[q]), int(bm[q])), []).append(q)
            for n, m in keys:
                if label_rows:
                    r = row_of[m]
                    row = per_row[m]
                    toks = label_rows[r] if r < len(label_rows) else []
                    k = row.index(n) - (len(row) - len(toks)) // 2
                    text = toks[k] if 0 <= k < len(toks) else "_"
                    if text == "_":
                        continue
                else:
                    text = text_for(bcols[n], row_of[m])
                u = ax.o + (n + 0.5) * kb * ax.p
                v = ay.o + (m + 0.5) * kby * ay.p
                if g.label_pos == "corner":  # its ink box a stroke into the block's corner bars
                    hw, hh = self._half_ink(text, gh, st)
                    d = 0.5 * st * gh
                    u = ax.o + n * kb * ax.p + 0.5 * ax.bar_w(n * kb) + hw - d
                    v = ay.o + (m + 1) * kby * ay.p - 0.5 * ay.bar_w((m + 1) * kby) - hh + d
                x, y = world(u, v)
                rr = size_of(text)
                if not self._in_field(x, y, rr) or self._under_pointer(x, y, rr):
                    continue
                if not label_rows:
                    used[0] += 1
                label = f"{code} {text}".strip()
                place(text, x, y, {"text": text, "label": label, "block_ix": int(n),
                                   "block_iy": int(m)})  # fmt: skip
                for q in cells_of[(n, m)]:
                    note(ii[q], jj[q], label)
        if "binary" in modes and rect:
            self._binary(g, lat, ii, jj, cols, (u0, v0, u1, v1), note)

    def _block_codes(self, g: GridGeometry, lat: _RectLattice, note: Callable) -> None:
        """Block codes over a fixed array (``block_array``): the
        blocks of ``cols`` x ``rows`` centred on the lattice are named from the top left; each
        not in ``label_skip_blocks`` carries its code in metal in its ``label_cell`` (or its
        ``label_moves`` cell), standing on that cell's bottom bar (``label_pos`` "bar",
        reaching ``label_bar_overlap`` of a stroke into it) or centred in it, its characters
        ``glyph_advance`` apart; with ``label_split`` each character is its own finder_mark.
        A code whose ink leaves the open field is not drawn. Sets ``self.finder``, the
        layout of the blocks and codes (``finder.FinderLayout``, reading frame y-up)."""
        from ..finder import FinderBlock, FinderGlyph, FinderLayout
        from ._glyphs import ADVANCE, string_loops

        um = _UM
        ax, ay = lat.ax, lat.ay
        kb, kby = ax.block, ay.block
        bw, bh = kb * ax.p, kby * ay.p
        nc, nr = _pair_ints(g.block_array, "block_array")
        n_lo = round(-ax.o / bw - nc / 2)  # block columns n_lo.. from the left
        m_top = round(-ay.o / bh + nr / 2) - 1  # block rows m_top.. down from the top
        skip = {t.strip() for t in g.label_skip_blocks.split(",") if t.strip()}
        moves = _block_moves(g)
        cell0 = _pair_ints(g.label_cell, "label_cell") if g.label_cell else (kb // 2, 0)
        gh, st = g.glyph_um * um, g.stroke
        k = scale_for(gh, st)
        adv = (g.glyph_advance or ADVANCE) * k
        style = _glyph_style(g)
        sty_fu = _style_units(style, gh, st)
        tilt = self.angle
        u_org, v_org = ax.o + n_lo * bw, ay.o + (m_top + 1) * bh  # the array's top left
        ox, oy = lat.to_world(u_org, v_org)
        frame = FinderLayout(self.name, (float(ox), float(oy)), [], [], angle_rad=tilt,
                             unit_m=ax.p, cells=(kb, kby))  # the reading frame alone
        blocks, glyphs = [], []
        for r in range(nr):
            m = m_top - r
            for c in range(nc):
                n = n_lo + c
                if g.label_text == "coord":
                    rn, cn, text = str(r + 1), _col_name(c), _col_name(c) + str(r + 1)
                else:
                    rn, cn, text = _col_name(r), str(c + 1), _col_name(r) + str(c + 1)
                box = (c * bw, r * bh, (c + 1) * bw, (r + 1) * bh)
                if text in skip:
                    blocks.append(FinderBlock(text, r, c, rn, cn, box, 0))
                    continue
                cc, cr = moves.get(text, cell0)
                ix, iy = n * kb + cc, m * kby + cr
                u0, v0, u1, v1 = (float(t) for t in lat.frame_box(ix, iy))
                toks = tokens(text) if g.label_split else [text]
                chars = []
                for q, t in enumerate(toks):
                    du = (q - 0.5 * (len(toks) - 1)) * adv
                    if g.label_pos == "bar":  # its ink's bottom into the cell's bottom bar
                        bottom = min(glyph(ch, st, False, *sty_fu).box[1]
                                     for ch in tokens(t) if ch != " ")  # fmt: skip
                        vc = v0 - g.label_bar_overlap * st * BOX_H * k - (bottom - BOX_H / 2) * k
                    else:
                        vc = 0.5 * (v0 + v1)
                    x, y = lat.to_world(0.5 * (u0 + u1) + du, vc)
                    chars.append((q, t, float(x), float(y)))
                if any(not self._in_field(x, y, self._glyph_radius(t, gh, st))
                       or self._under_pointer(x, y, self._glyph_radius(t, gh, st))
                       for _, t, x, y in chars):  # fmt: skip
                    blocks.append(FinderBlock(text, r, c, rn, cn, box, 0))
                    continue
                blocks.append(FinderBlock(text, r, c, rn, cn, box, 1))
                label = f"{g.code} {text}".strip()
                for q, t, x, y in chars:
                    gid = len(glyphs)
                    polys = (string_loops(t, gh, st, x, y, tilt) if style is None
                             else string_loops(t, gh, st, x, y, tilt, *style))
                    signs = tuple(1 if _area(p) > 0 else -1 for p in polys)
                    us, vs = frame.to_read(np.concatenate([p[:, 0] for p in polys]),
                                           np.concatenate([p[:, 1] for p in polys]))  # fmt: skip
                    fg = FinderGlyph(gid, t, "square_code", text, r, c, "strokes",
                                     (float(us.min()), float(vs.min()), float(us.max()),
                                      float(vs.max())), code_pos=q if g.label_split else 0,
                                     polys_m=tuple(polys), signs=signs)  # fmt: skip
                    glyphs.append(fg)
                    attrs = {"text": t, "label": label, "block_ix": int(n), "block_iy": int(m),
                             "cell_ix": int(ix), "cell_iy": int(iy), "finder_layout": self.name,
                             **fg.identity()}  # fmt: skip
                    self.glyphs.add(t, x, y, gh, tilt, "metal", "finder_mark", attrs,
                                    style=style)
                for a in range(kb):
                    for b in range(kby):
                        note(n * kb + a, m * kby + b, label)
        outer = (g.block_bar_um or g.bar_um) * um
        self.finder = FinderLayout(self.name, (float(ox), float(oy)), blocks, glyphs,
                                   angle_rad=tilt, unit_m=ax.p, cells=(kb, kby),
                                   bar_m=(outer, g.bar_um * um), field_r_m=self.r_in,
                                   block_pitch_m=(bw, bh),
                                   marks=list(self.mark_outlines))  # fmt: skip

    def _rim_index(self, g: GridGeometry, lat: _RectLattice, ii: np.ndarray, jj: np.ndarray,
                   cols: dict, rows: dict, box: tuple, note: Callable) -> None:  # fmt: skip
        """Column and row labels cut into the rim beyond the field's outermost cells, on
        ``index_sides``; where a row's label and a column's meet at the field's steps they
        stand side by side (as the grids draw them)."""
        um = _UM
        code = g.code
        st = g.stroke
        u0, v0, u1, v1 = box
        gh = (g.index_glyph_um or g.glyph_um) * um
        gap = (g.index_gap_um or 0.5 * (g.index_glyph_um or g.glyph_um)) * um
        n_rows = len(rows)
        side_turn = math.radians(g.index_side_angle_deg)

        def col_text(col: int) -> str:
            return _col_name(col) if g.index_letters == "cols" else str(col + 1)

        def row_text(row: int) -> str:
            k = n_rows - 1 - row if g.index_rows_up else row
            return str(k + 1) if g.index_letters == "cols" else _col_name(k)

        def half_w(text: str, turn: float) -> tuple[float, float]:
            b = layout(text, st)[1]
            sc = scale_for(gh, st)
            w, h = 0.5 * (b[2] - b[0]) * sc, 0.5 * (b[3] - b[1]) * sc
            c, s = abs(math.cos(turn)), abs(math.sin(turn))
            return c * w + s * h, s * w + c * h  # half extents along u and v

        items: list[list] = []  # [u, v, text, turn, kind, attrs, (half u, half v)]
        bar_v = 0.5 * lat.ay.bar_w(0)
        bar_u = 0.5 * lat.ax.bar_w(0)
        for side in g.index_sides:
            if side in "tb":
                for c_i, col in cols.items():
                    sel = np.flatnonzero(ii == c_i)
                    text = col_text(col)
                    hu, hv = half_w(text, 0.0)
                    if side == "t":
                        n = int(sel[np.argmax(jj[sel])])
                        v = float(v1[n]) + bar_v + gap + hv
                    else:
                        n = int(sel[np.argmin(jj[sel])])
                        v = float(v0[n]) - bar_v - gap - hv
                    u = 0.5 * float(u0[n] + u1[n])
                    items.append([u, v, text, 0.0, "col",
                                  {"text": text, "label": f"{code} col {text}".strip(),
                                   "cell_ix": int(c_i)}, (hu, hv)])  # fmt: skip
            else:
                for r_j, row in rows.items():
                    sel = np.flatnonzero(jj == r_j)
                    text = row_text(row)
                    turn = side_turn if side == "l" else -side_turn
                    hu, hv = half_w(text, turn)
                    if side == "l":
                        n = int(sel[np.argmin(ii[sel])])
                        u = float(u0[n]) - bar_u - gap - hu
                    else:
                        n = int(sel[np.argmax(ii[sel])])
                        u = float(u1[n]) + bar_u + gap + hu
                    v = 0.5 * float(v0[n] + v1[n])
                    items.append([u, v, text, turn, "row",
                                  {"text": text, "label": f"{code} row {text}".strip(),
                                   "cell_iy": int(r_j)}, (hu, hv)])  # fmt: skip
        # a row label and a column label that overlap stand side by side: the row's moved
        # away from the field along its row, the column's along its column
        row_items = [a_ for a_ in items if a_[4] == "row"]
        col_items = [b_ for b_ in items if b_[4] == "col"]
        for _ in range(3):
            moved = False
            for a_ in row_items:
                ha = a_[6]
                for b_ in col_items:
                    hb = b_[6]
                    du = ha[0] + hb[0] + 0.25 * gap - abs(a_[0] - b_[0])
                    dv = ha[1] + hb[1] + 0.25 * gap - abs(a_[1] - b_[1])
                    if du > 0 and dv > 0:
                        sa = -1.0 if a_[0] < 0 else 1.0
                        a_[0] += sa * 0.5 * du
                        b_[0] -= sa * 0.5 * du
                        moved = True
            if not moved:
                break
        for u, v, text, turn, _kind, attrs, _half in items:
            x, y = lat.to_world(u, v)
            x, y = float(x), float(y)
            if not self._on_metal(x, y, self._glyph_radius(text, gh, st)):
                continue
            self.glyphs.add(text, x, y, gh, self.angle + turn, "cut", "finder_mark", attrs)
        # every cell's coordinate: its row's and its column's labels
        if set(g.index_sides) & set("tb") and set(g.index_sides) & set("lr"):
            for q in range(ii.size):
                ct, rt = col_text(cols[int(ii[q])]), row_text(rows[int(jj[q])])
                lab = (ct + rt) if g.index_letters == "cols" else (rt + ct)
                note(ii[q], jj[q], f"{code} {lab}".strip())

    def _binary(self, g: GridGeometry, lat: _RectLattice, ii: np.ndarray, jj: np.ndarray,
                cols: dict, box: tuple, note: Callable) -> None:  # fmt: skip
        """Each square's number in ``code_bits`` metal pillars on its bottom (or top) bar:
        a long pillar a 1, a short one a 0, the least significant bit on ``code_lsb``; the
        number is the square's place in raster order from the ``code_from`` row (index) or
        its column from the left (column)."""
        um = _UM
        code = g.code
        u0, v0, u1, v1 = box
        nb = g.code_bits
        pw = g.pillar_um * um
        top = g.pillar_side == "top"
        order = np.arange(ii.size)
        if g.code_from == "bottom":  # rows bottom up, columns left to right
            order = np.lexsort((ii, jj))
        rank = np.empty(ii.size, dtype=np.int64)
        rank[order] = np.arange(ii.size)
        place = np.arange(nb)  # from the left
        bit_of = nb - 1 - place if g.code_lsb == "right" else place
        ca, sa = math.cos(lat.angle), math.sin(lat.angle)
        for n in range(ii.size):
            num = int(rank[n]) + 1 if g.code_value == "index" else cols[int(ii[n])] + 1
            if not self._box_in_field(float(u0[n]), float(v0[n]), float(u1[n]), float(v1[n])):
                continue
            slot = float(u1[n] - u0[n]) / (nb + 1)
            ones = (num >> bit_of) & 1
            bits = "".join("1" if o else "0" for o in ones)
            length = np.where(ones == 1, g.pillar_long_um, g.pillar_short_um) * um
            pu = float(u0[n]) + (place + 1) * slot
            if top:
                pv = float(v1[n]) - length / 2 + 0.25 * pw
            else:
                pv = float(v0[n]) + length / 2 - 0.25 * pw
            hl = length / 2 + 0.25 * pw
            cu = pu[:, None] + np.array([-1.0, 1.0, 1.0, -1.0])[None] * (pw / 2)
            cv = pv[:, None] + np.array([-1.0, -1.0, 1.0, 1.0])[None] * hl[:, None]
            quads = np.stack([ca * cu - sa * cv, sa * cu + ca * cv], axis=2)  # (nb, 4, 2)
            polys = list(quads)
            pts = quads.reshape(-1, 2)
            b = (float(pts[:, 0].min()) - pw, float(pts[:, 1].min()) - pw,
                 float(pts[:, 0].max()) + pw, float(pts[:, 1].max()) + pw)  # fmt: skip
            # with a rim index the number and the row's label are the square's coordinate
            label = self.cell_label.get((int(ii[n]), int(jj[n]))) or f"{code} {num}".strip()
            self.shapes.append(_Shape(
                "metal", "finder_mark",
                {"text": bits, "label": label, "cell_ix": int(ii[n]), "cell_iy": int(jj[n]),
                 "code": "binary", "lsb": g.code_lsb},
                b, lambda view, polys=polys: list(polys)))  # fmt: skip
            note(ii[n], jj[n], label)

    # --- one view (the films world's hook) -------------------------------------------------

    def carrier_view(self, r: Any) -> None:
        """Draw the carrier of one films render ``r``: its outline, bars, openings and
        marks; set ``r.d_out``, ``r.d_in``, ``r.open``, ``r.opaque``, ``r.open_flat`` and
        add the grid and mark instances."""
        g = self.geom
        view = _View(r)
        npix = r.npix
        layers, marks = self._items(view)
        # the outline
        if self.frame or (g.kind == "folding" and g.fold_open):
            disc = np.zeros(npix)
        else:
            disc = view.disc(0.0, 0.0, self.R)
        add = layers.get("add")
        whole = disc if add is None else np.maximum(disc, np.minimum(add, 1.0))
        d_out = whole
        sub = layers.get("sub")
        if sub is not None:
            d_out = d_out - np.minimum(sub, 1.0)
        d_out = np.clip(d_out, 0.0, 1.0)
        before_add2 = d_out
        add2 = layers.get("add2")
        if add2 is not None:
            d_out = np.maximum(d_out, np.minimum(add2, 1.0))
        # the field: a cut opens the bars it crosses by the share of them it covers; metal
        # standing in an opening closes the open share under it, which within a pixel lies
        # between the product (edges independent) and the smaller share (ink nested in the
        # open part): their mean keeps a whole grid's metal within ~0.3 % at any pixel
        field = self._field_open(view, layers)
        metal = layers.get("metal")
        if metal is not None:
            field = _close(field, metal)
        cut = layers.get("cut")
        if cut is not None:
            c = np.minimum(cut, 1.0)
            field = field + c * (1.0 - np.clip(field, 0.0, 1.0))
        metal2 = layers.get("metal2")
        if metal2 is not None:
            field = _close(field, metal2)
        open_ = np.minimum(np.clip(field, 0.0, 1.0), d_out)
        # an outline mark's label is the metal it removes or adds, not its whole polygon
        kept = []
        for iid, cls, at, pix_k, w_k in marks:
            lay = at.get("layer")
            if lay == "sub":
                w_k = np.minimum(w_k, whole[pix_k]).astype(w_k.dtype)
            elif lay == "add":
                w_k = np.minimum(w_k, 1.0 - disc[pix_k]).astype(w_k.dtype)
            elif lay == "add2":
                w_k = np.minimum(w_k, 1.0 - before_add2[pix_k]).astype(w_k.dtype)
            live = w_k > 1e-6
            if float(w_k[live].sum(dtype=np.float64)) < 1e-6:
                continue
            kept.append((iid, cls, at, pix_k[live], w_k[live]))
        marks = kept
        opaque = np.clip(d_out - open_, 0.0, 1.0)
        shape = r.shape
        r.d_out = d_out.reshape(shape).astype(np.float32)
        r.d_in = r.d_out
        r.open = open_.reshape(shape).astype(np.float32)
        r.opaque = opaque.reshape(shape).astype(np.float32)
        r.open_flat = r.open.ravel()
        pix = np.flatnonzero(r.opaque.ravel() > 1e-6)
        attrs: dict[str, Any] = {"kind": "catalogue", "template": self.name, "grid_kind": g.kind}
        if g.kind in ("mesh", "parallel", "folding"):
            attrs.update(pitch_um=g.pitch_um, bar_width_um=g.bar_um)
        if g.code:
            attrs["code"] = g.code
        r._add(r.grid_id, 0, "grid_bar", attrs, pix, r.opaque.ravel()[pix])
        for iid, cls, attrs_k, pix_k, w_k in marks:
            r.parent_of[iid] = r.grid_id
            r._add(iid, r.grid_id, cls, attrs_k, pix_k, w_k)

    def _field_open(self, view: _View, layers: dict[str, np.ndarray]) -> np.ndarray:
        g = self.geom
        if g.kind == "regions" or (g.kind == "folding" and g.fold_open):
            return self._regions_open(view)
        if g.kind in ("mesh", "parallel", "folding"):
            if self.mask == "disc":
                mask = view.disc(0.0, 0.0, self.R - self.rim)
            else:
                mask = np.minimum(layers.get("field", np.zeros(view.npix)), 1.0)
            sel = np.flatnonzero(mask > 0.0)
            out = np.zeros(view.npix)
            if sel.size == 0:
                return out
            whole = sel.size == view.npix
            idx = None if whole else sel
            o = self.lat.open_cov(view, idx)
            if g.kind == "folding":
                o = o * self.leaf2.open_cov(view, idx)
            if whole:
                return o * mask
            out[sel] = o * mask[sel]
            return out
        if g.kind == "holes":
            return self._holes_open(view)
        f = layers.get("field")
        return np.zeros(view.npix) if f is None else np.minimum(f, 1.0)

    def _holes_open(self, view: _View) -> np.ndarray:
        b = view.g.world_bounds(self.hole_r)
        i0, j0, i1, j1 = self.f_range(b)
        ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij")
        ii, jj = ii.ravel(), jj.ravel()
        ok = self.f_valid(ii, jj)
        cx, cy = self.hole_centres(ii[ok], jj[ok])
        if np.size(cx) == 0:
            return np.zeros(view.npix)
        radii = np.broadcast_to(self.hole_radius(ii[ok], jj[ok]), np.shape(cx)).astype(float)
        cov = raster.discs_coverage(view.g, cx, cy, radii)
        return cov.ravel().astype(np.float64)

    def _items(self, view: _View) -> tuple[dict[str, np.ndarray], list]:
        """Every shape and glyph that reaches the view, deposited: per-layer dense maps
        and the (id, class, attrs, pixels, weights) of the labelled ones."""
        x0, y0, x1, y1 = view.bounds
        xs, ys, xe, ye, owner = [], [], [], [], []
        meta: list[tuple[str, str, dict, int]] = []  # (layer, cls, attrs, global index)
        whole: dict[str, float] = {}
        for k, sh in enumerate(self.shapes):
            b = sh.box
            if b[0] > x1 or b[2] < x0 or b[1] > y1 or b[3] < y0:
                continue
            loops = sh.build(view)
            ea = _loops_edges(loops)
            if ea[0].size == 0:
                continue
            rel = _view_relation(view, ea)
            if rel == 0:
                continue  # round the view, not in it
            if rel > 0 and not sh.cls:
                whole[sh.layer] = whole.get(sh.layer, 0.0) + float(rel)
                continue
            q = len(meta)
            meta.append((sh.layer, sh.cls, sh.attrs, k))
            xs.append(ea[0])
            ys.append(ea[1])
            xe.append(ea[2])
            ye.append(ea[3])
            owner.append(np.full(ea[0].size, q, dtype=np.int64))
        gl = self.glyphs
        if gl.n:
            gb = gl.box
            vis = np.flatnonzero((gb[:, 0] <= x1) & (gb[:, 2] >= x0) & (gb[:, 1] <= y1)
                                 & (gb[:, 3] >= y0))  # fmt: skip
            if vis.size:
                self._glyph_items(view, vis, meta, xs, ys, xe, ye, owner)
        layers: dict[str, np.ndarray] = {
            name: np.full(view.npix, v) for name, v in whole.items()
        }
        marks: list = []
        if not meta:
            return layers, marks
        it, flat, val = _cover_items(
            view.g,
            np.concatenate(xs),
            np.concatenate(ys),
            np.concatenate(xe),
            np.concatenate(ye),
            np.concatenate(owner),
            len(meta),
        )
        if it.size == 0:
            return layers, marks
        lay = np.array([_LAYERS.index(m[0]) for m in meta], dtype=np.int64)
        lay_px = lay[it]
        for li, name in enumerate(_LAYERS):
            sel = lay_px == li
            if np.any(sel):
                dense = np.bincount(flat[sel], val[sel], minlength=view.npix)
                layers[name] = layers[name] + dense if name in layers else dense
        # labelled items: one instance each
        order = np.argsort(it, kind="stable")
        it_s, flat_s, val_s = it[order], flat[order], val[order]
        cut = np.flatnonzero(np.r_[True, it_s[1:] != it_s[:-1]])
        ends = np.r_[cut[1:], it_s.size]
        for a, b in zip(cut, ends, strict=True):
            q = int(it_s[a])
            layer, cls, attrs, gidx = meta[q]
            if not cls:
                continue
            w = np.abs(val_s[a:b])
            if float(w.sum()) < 1e-6:
                continue
            iid = int(view.r.w.ids("grid_mark", np.array([gidx]))[0])
            at = dict(attrs)
            at.setdefault("layer", layer)
            if layer == "mark":
                at["surface"] = 1
            marks.append((iid, cls, at, flat_s[a:b], np.minimum(w, 1.0)))
        return layers, marks

    def _glyph_items(self, view: _View, vis: np.ndarray, meta: list, xs: list, ys: list,
                     xe: list, ye: list, owner: list) -> None:  # fmt: skip
        """Edges of the visible glyph strings, vectorised per character; a string under
        ``_GLYPH_RESOLVE_PX`` tall becomes per character a square of its ink area."""
        gl = self.glyphs
        p = view.p
        occ: dict[tuple[str, float, bool], list[tuple[int, float]]] = {}
        boxed_q, boxed_c = [], []
        n_shapes = len(self.shapes)
        for k in vis:
            k = int(k)
            q = len(meta)
            meta.append((gl.layer[k], gl.cls[k], gl.attrs[k], n_shapes + k))
            st = gl.strokes[k]
            toks, _ = layout(gl.text[k], st)
            small = gl.h[k] < _GLYPH_RESOLVE_PX * p
            sty = _style_units(gl.style[k], gl.h[k], st)
            for t, ox in toks:
                if t == " ":
                    continue
                if small:
                    boxed_q.append(q)
                    boxed_c.append((k, t, ox))
                else:
                    occ.setdefault((t, st, gl.stencil[k], *sty), []).append((q, ox))
        q_of = {q: m[3] - n_shapes for q, m in enumerate(meta)}
        for (t, st, sten, *sty), lst in occ.items():
            edges = _glyph_edges(t, st, sten, *sty)[0]
            qs = np.array([q for q, _ in lst], dtype=np.int64)
            ks = np.array([q_of[q] for q in qs], dtype=np.int64)
            oxs = np.array([ox for _, ox in lst])
            sc = np.array([scale_for(gl.h[k], st) for k in ks])
            ca, sa = np.cos(gl.A[ks]), np.sin(gl.A[ks])
            u_a = (edges[None, :, 0] + oxs[:, None]) * sc[:, None]
            v_a = (edges[None, :, 1] - BOX_H / 2) * sc[:, None]
            u_b = (edges[None, :, 2] + oxs[:, None]) * sc[:, None]
            v_b = (edges[None, :, 3] - BOX_H / 2) * sc[:, None]
            X0, Y0 = gl.X[ks][:, None], gl.Y[ks][:, None]
            xs.append((X0 + ca[:, None] * u_a - sa[:, None] * v_a).ravel())
            ys.append((Y0 + sa[:, None] * u_a + ca[:, None] * v_a).ravel())
            xe.append((X0 + ca[:, None] * u_b - sa[:, None] * v_b).ravel())
            ye.append((Y0 + sa[:, None] * u_b + ca[:, None] * v_b).ravel())
            owner.append(np.repeat(qs, edges.shape[0]))
        if boxed_q:
            loops = []
            for (k, t, ox) in boxed_c:
                st = gl.strokes[k]
                _e, area, mx, my = _glyph_edges(t, st, gl.stencil[k],
                                                *_style_units(gl.style[k], gl.h[k], st))
                sc = scale_for(gl.h[k], st)
                half = 0.5 * math.sqrt(area) * sc
                u, v = (mx + ox) * sc, (my - BOX_H / 2) * sc
                c, s = math.cos(gl.A[k]), math.sin(gl.A[k])
                loops.append(_rect(gl.X[k] + c * u - s * v, gl.Y[k] + s * u + c * v, half, half,
                                   gl.A[k]))  # fmt: skip
            ea = _loops_edges(loops)
            xs.append(ea[0])
            ys.append(ea[1])
            xe.append(ea[2])
            ye.append(ea[3])
            owner.append(np.repeat(np.array(boxed_q, dtype=np.int64), 4))


def _style_units(style: tuple[int, float, str] | None, h: float, stroke: float) -> tuple:
    """A string's stroke style in font units (``_glyph_edges``' ``style``; () for None)."""
    if style is None:
        return ()
    seg90, corner_m, variant = style
    return (seg90, round(corner_m / scale_for(h, stroke), 12), variant)


def _area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _close(field: np.ndarray, metal: np.ndarray) -> np.ndarray:
    """The open share left when metal of coverage ``metal`` stands over open share ``field``
    (per pixel): the mean of the independent and the nested overlap."""
    m = np.minimum(metal, 1.0)
    f = np.clip(field, 0.0, 1.0)
    return field - 0.5 * (np.minimum(m, f) + m * f)


def _dist_to_poly(x: float, y: float, p: np.ndarray) -> float:
    """Distance from a point to a closed convex polygon (0 inside it)."""
    xa, ya = p[:, 0], p[:, 1]
    xb, yb = np.roll(xa, -1), np.roll(ya, -1)
    ex, ey = xb - xa, yb - ya
    t = np.clip(((x - xa) * ex + (y - ya) * ey) / np.maximum(ex * ex + ey * ey, 1e-300), 0, 1)
    d = float(np.min(np.hypot(xa + t * ex - x, ya + t * ey - y)))
    cross = ex * (y - ya) - ey * (x - xa)
    inside = bool(np.all(cross >= 0) or np.all(cross <= 0))
    return 0.0 if inside else d


def _col_name(k: int) -> str:
    """Column letters: A..Z, AA, AB, ..."""
    s = ""
    k += 1
    while k > 0:
        k, rem = divmod(k - 1, 26)
        s = chr(65 + rem) + s
    return s


def cell_hook(r: Any, n0: int) -> None:
    """films_on_grid's hook after a render's cell instances (from ``n0`` on): a catalogue
    carrier's cells take its class (``square``, or ``slot`` for openings) and kind, and a
    finder grid's squares their decoded coordinate (``finder``, e.g. "F4 C12")."""
    c = r.w._carrier
    if getattr(c, "kind", "") != "catalogue":
        return
    for inst in r.instances[n0:]:
        if inst.cls != "square" or inst.parent_id != r.grid_id:
            continue
        inst.cls = c.cell_cls
        inst.attrs["kind"] = c.cell_kind
        label = c.cell_label.get((int(inst.attrs["ix"]), int(inst.attrs["iy"])))
        if label:
            inst.attrs["finder"] = label


def dataclass_replace(g: GridGeometry, **kw: Any) -> GridGeometry:
    d = g.to_dict()
    d.update(kw)
    return GridGeometry(**d)


# --- how wide a template's openings are ----------------------


def widest_opening_um(g: GridGeometry) -> float:
    """The narrow side of the largest single opening a template's metal leaves (um): what a
    support film must span there. A slot's width or length, whichever is less (its length 0:
    the field circle's chord, taken as the disc's open diameter); an aperture's, a hole
    array's (or its centre hole's) or a selective grid's opening; an annular slot's width;
    a mesh's, a folding grid's or a region's square less its bar (the shorter side of a
    rectangular mesh's opening; a honeycomb's across its flats); parallel bars' gap. A
    lift-out outline: 0."""
    if g.kind == "slots":
        length = g.slot_length_um if g.slot_length_um > 0 else g.disc_um - 2.0 * g.rim_um
        return max(min(w, length) for w in _slot_widths(g))
    if g.kind == "aperture":
        return g.hole_um
    if g.kind == "holes":
        return max(g.hole_um, g.centre_hole_um)
    if g.kind == "ring":
        return g.ring_width_um
    if g.kind == "selective":
        return g.hex_um
    if g.kind == "wells":
        return 0.0
    if g.kind == "regions":
        gaps = [getattr(g, f"region_pitch_{k}_um") - getattr(g, f"region_bar_{k}_um")
                for k in (1, 2, 3, 4)]  # fmt: skip
        return max(gaps)
    gap_x = g.pitch_um - g.bar_um
    if g.kind == "parallel" or g.lattice == "hex":  # a honeycomb's hole: across its flats
        return gap_x
    gap_y = (g.pitch_y_um - (g.bar_y_um or g.bar_um)) if g.pitch_y_um > 0 else gap_x
    return min(gap_x, gap_y)


# --- end ---


__all__ = [
    "KINDS",
    "SCALE_GROUPS",
    "TABLE_KEY",
    "TABLE_PATH",
    "CatalogueCarrier",
    "GridGeometry",
    "TableEntry",
    "cell_hook",
    "fold_dotted",
    "key_problem",
    "max_cell_m",
    "overrides",
    "resolve",
    "table",
    "validate_spec",
    "widest_opening_um",
]
