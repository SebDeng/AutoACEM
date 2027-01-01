"""Nanosheets drop-cast on a support film: the particles world's ``sheet`` class.

MXene, graphene oxide and reduced GO, layered double hydroxides, g-C3N4 and
liquid-exfoliated graphene, TMDs and hBN: a dispersion of flexible flakes dried on a
grid, searched at low magnification for isolated thin sheets over holes and clean edges
among restacked clusters, folds, scrolls, wrinkles and residue. Every number is a spec
field of ``ParticlesOnFilmSpec`` (``sheet_*``); with ``sheet_coverage`` 0 (the default)
nothing here runs and the world is bit for bit what it was. New draws come from hash
streams of their own (purposes ``sheet``, ``sheet_cluster``, ``sheet_mc``,
``sheet_field`` and ``sheet_rule:<name>``).

What a sheet is:

- an outline: a polygon (``sheet_polygon_vertices`` corners from a random phase), an
  irregular flake (12 jittered vertices, a share ``sheet_tear_fraction`` with a torn notch
  ``sheet_tear_depth`` deep), a disc or a hexagon (``sheet_shape_*`` weights),
  ``sheet_edge_jitter`` radial jitter, spanning exactly L along its length and W across
  (a hexagon keeps its proportions); its length L (longest dimension) log-normal
  (``sheet_length_um``, ``sheet_length_sigma``), L / W log-uniform over ``sheet_lw_ratio``;
- an integer layer count N of its phase's crystallographic unit layer
  (``materials.LAYER_NM``, never an AFM height): ``sheet_layer_model`` "delaminated" (a
  monolayer share ``sheet_monolayer_fraction`` and a geometric tail of ratio
  ``sheet_multilayer_ratio``), "equipartition" (liquid exfoliation, <LW> = D_ML^2 N^alpha:
  N = (L W / D_ML^2)^(1 / alpha) e^(sigma z)) or "platelet" (a thickness log-uniform over
  ``sheet_thickness_nm``), at most ``sheet_layers_max``; terraced sheets
  (``sheet_terrace_*``) carry ``sheet_terrace_edge_fraction`` of their layers to a band at
  the edge;
- bending, all for a monolayer and falling as N^-k (``sheet_bend_layer_exponent``), none
  beyond ``sheet_bend_max_layers``: an edge fold (a flap folded back across a chord, its
  layers doubled, ``sheet_fold_*``; one or two), a scrolled or curled stretch of edge (the
  edge retracted by the film the scroll holds, ``sheet_scroll_*``, ``sheet_curl_*``),
  a sheet rolled whole (``sheet_full_scroll_fraction``), wrinkles (``sheet_wrinkle_*``, a
  line ``sheet_wrinkle_width_ratio`` times as wide as high; the sheet shrinks by the film
  they hold) and crumpling (the projected outline shrunk to ``sheet_crumple_area_ratio`` of
  the sheet, the rest in short ridges, ``sheet_crumple_ridge_*``; also sheets that span an
  opening's rim, ``sheet_overhang_crumple_fraction``, a terraced one excepted);
- restacking: overlapping sheets add their layers wherever they meet; a share
  ``sheet_cluster_fraction`` of the sheets lie in thick clusters of a log-normal count,
  scattered about its centre (``sheet_cluster_*``); unexfoliated chunks
  (``sheet_chunk_*``) are thick and rigid.

Deposition is the particles world's: the drops and their coffee rings (weaker for sheets,
``sheet_coffee_ring_scale``; clusters enriched in them, ``sheet_cluster_ring_enrichment``),
the squares' densities, gradients, bars and patches; over the openings a sheet that
reaches the support from where it lands rests across the rim, one wholly within an
opening is drawn to its rim (``sheet_bridge_fraction``; its centre comes to rest
``sheet_bridge_offset`` of its radius past it, so it bridges or overhangs the opening) or
falls through; broken-out support keeps nothing.

Relations (``SheetRule``, the films world's association rules in this world's terms):
folds bring wrinkles beside them and at their ends, wrinkles branch, and sheets bring
residue -- surfactant or solvent patches along their edges and halos round them --,
crystals (LiF left by an MXene etch, buffer salt) and particles (TiO2 grown on an aged
MXene's edges and faces). Each rule is "a PARENT brings CHILDREN, PLACED so, at a RATE"
with the films world's placement, side, anchor, angle, offset, size and height fields,
times ``sheet_association_scale``; wrinkle children have children for
``sheet_association_generations`` generations. Dotted keys address them:
``sheet_associations.edge_crystal.rate``.

Labels: a sheet is an instance of the layer class its count names (film_1L, film_2L,
film_few, flake_multi) with ``kind`` "nanosheet" (or "chunk", or "rolled_sheet" for a
scroll), ``material``, ``layers``, ``thickness_nm``, ``lateral_um`` (L), ``width_um``,
``shape``, ``over_hole``, ``overhang_fraction``, ``at_rim``, ``isolated``, ``folded``,
``n_folds``, ``scrolled_edge_um``, ``curled_edge_um``, ``wrinkles``, ``crumpled``,
``terraced``, ``residue_nm``, ``edge_particles``, and two ROI flags: ``roi_thin_over_hole``
(an isolated, flat sheet of at most 5 layers across a rim) and ``clean_edge`` (no fold,
scroll, curl, residue or particle at its edge); a cluster is one flake_multi of
``kind`` "restack" holding its sheets. Where what a pixel holds -- every sheet's drawn
layers there over its covered share, rounded -- names another layer class than the unit
claiming it (sheets lying on it, a restack's thin margins, a terrace's edge band), the
unit has a child of that class (``kind`` "overlap"), so a pixel's class is the layers it
holds. ``isolated``: no other unit at least half the sheet's length within its own radius
of it, judged on the world's units of every class the view draws round the sheet itself
(alike in views that draw the same classes; the classes a view leaves to its field are no
neighbours). ``overhang_fraction``, and the flags read from it (``over_hole``, ``at_rim``,
``roi_thin_over_hole``), is the view's: the covered share of the unit's pixels in the view
that lies over an opening, at the view's pixel size, so a view whose edge cuts a sheet
gives the part it holds, and views of other pixel sizes agree to their pixels' resolution
of the rim (a sheet near a flag's threshold can fall either side). Folds, scrolls, curls
and wrinkles are their own classes, children of their sheet. Sheets drawn but not labelled (beyond
``_MAX_SHEET_INSTANCES``) and the field are crowd instances, one per layer class. Every
sheet and feature records the material it adds (``Instance.own``), so its visibility is
its own contrast: a graphene or GO monolayer removes a tenth of a percent of the beam and
is invisible at survey doses by mass-thickness, a Ti3C2Tx or MoS2 one about a percent.
Residue patches and halos are ``residue``, crystals ``salt_crystal`` and particles
``particle``.

How it is done:

- Units (a sheet, or a cluster) are Poisson objects per tile in size classes of L a factor
  2 apart (the particles world's class tables and tiles), thinned by the deposit's factor
  with the sheets' ring. A view decides per class, on the sheets it expects at its own
  deposit density (the particles world's way), what it draws sheet by sheet and in how
  much detail (``_decide``): sheets of ``_FIELD_PX`` and more always while an estimate of
  their cost stays within ``_COST_BUDGET``, the largest first in the most detail it
  allows; classes of a pixel or two when the view expects few of them; in a mat of sheets
  layers deep (a dense drop's ring) the smallest classes beyond the budget, under
  ``_ALWAYS_PX``, are the field (one Poisson count per pixel of the classes' mean layer
  mass, from the world's hash of the pixel's place on the view's lattice, spread over
  their extent; the openings' shares by the same rules in expectation, the rims' share
  moved to the support).
- Drying is settled by the support's own geometry (``support_at``) for every unit drawn,
  whether or not the view draws the holes.
- Level of detail: under ``_POLY_PX`` long (or a class the budget keeps to boxes) a sheet
  is a box of its projected area holding its exact layer mass; to ``_FEATURE_PX`` its
  outline covered exactly; from ``_FEATURE_PX`` with its features (``_common._polys_coverage``
  in size groups, ``raster.polygon_coverage`` from 64 px; lines by
  ``_common._deposit_lines``). Every feature conserves the sheet's matter (a fold mirrors
  area, a scroll's edge retracts by its film, wrinkles shrink the sheet, crumpling moves
  projected area into ridges), so a sheet holds the same layers at every pixel size.
- Children of sheets (residue, crystals, particles) are counted on the sheet's flat
  outline (the same expected number at every pixel size) and placed on the outline it is
  drawn with (crumpled, folded, wrinkled, rolled); grains over a sheet's area in cells of
  its own frame, only those near the view made. Those of a box, and children all under
  ``_CHILD_PX``, are their expected matter at the box or along the outline; wrinkle
  children are drawn where their sheet has its features (they hold its film).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from .. import raster
from ..materials import LAYER_NM, PHASES
from ..types import Instance
from . import _particles as P
from ._common import (
    _NM,
    _UM,
    Range,
    _box_windows,
    _child_hash,
    _deposit_lines,
    _is_real,
    _LineBatch,
    _pair,
    _plain_number,
    _polyline_at,
    _polys_coverage,
    _RenderBase,
    _stamp_windows,
)
from .base import hash_ints, instance_id, instance_ids, log_uniform, tiles_overlapping, uniform_cols
from .films_on_grid import _capped_mean, _layers_class

# ---------------------------------------------------------------------------------------------
# level of detail and caps (implementation, not specimen: no spec field)
# ---------------------------------------------------------------------------------------------

#: Vertices of every outline (a polygon's corners are subdivided to this many).
NV = 12
#: Sheets under this many pixels long are boxes of their area; from it, polygons covered
#: exactly; from _FEATURE_PX, polygons with their features (folds, scrolls, wrinkles ...).
_POLY_PX = 3.0
_FEATURE_PX = 8.0
#: A rule's residue, crystal and particle children all under this many pixels are drawn as
#: their expected matter (along the outline, over the sheet), not one by one.
_CHILD_PX = 0.5
#: Lines (wrinkles, scrolls, curls) and folds are labelled from this many pixels long.
_LABEL_LINE_PX = 4.0
#: Polygons this many pixels across or more are covered one by one; smaller ones in passes
#: of about _VEC_CELLS window pixels.
_VEC_PX = 64.0
_VEC_CELLS = 2**21
#: What a view draws sheet by sheet, decided per class (sizes a factor 2 apart, the largest
#: first) on the sheets the view expects at its own deposit density (the mean of the
#: sheets' factor over an 8 x 8 sample of it: the particles world's ``f_view``; a cluster
#: counts its sheets):
#: - a class whose typical sheet is under _FIELD_PX long (sheets of a pixel or two: a count
#:   in a pixel) is the field's when the view expects more than _SMALL_BUDGET such sheets
#:   (per 512^2 view, in proportion to its pixels);
#: - every other class is drawn while the view's estimated cost of drawing them all at their
#:   least detail (boxes, outlines from _FEATURE_PX) stays within _COST_BUDGET seconds (per
#:   512^2 view, in proportion; beyond it the smallest classes are the field's, those
#:   under _ALWAYS_PX: a mat of sheets layers deep in the densest drop; larger sheets are
#:   always drawn, their cost bounded by the area they cover), then each, the largest
#:   first, at the most detail its size allows (outlines, with features) that keeps the
#:   cost within it. A sheet's cost at
#:   level of detail t is _COST_SHEET[t] + _COST_PX[t] x (L / p + 2)^2 (measured on this
#:   package's code, warm, one core, in crowded views: a fixed part and its window's
#:   pixels), so the cost of a view stays bounded in the densest drop and a sheet of a few
#:   pixels is drawn as itself everywhere else.
_FIELD_PX = 2.0
_SMALL_BUDGET = 2000
_ALWAYS_PX = 16.0
_COST_BUDGET = 0.06
_COST_SHEET = (12.0e-6, 16.0e-6, 24.0e-6)
_COST_PX = (0.04e-6, 0.05e-6, 0.07e-6)
#: Labels per view: sheets and clusters (the largest), features, children.
_MAX_SHEET_INSTANCES = 600
_MAX_FEATURE_INSTANCES = 600
_MAX_CHILD_INSTANCES = 200
#: Sizes are drawn within this many sd of the log-normal (so reach bounds are strict).
_Z_MAX = 3.5
#: Fixed hashed draws per class for the classes' means (once per world).
_MC = 192
#: Polyline vertices of a wrinkle and of a crumple ridge; caps per sheet (a level of detail:
#: free wrinkles at most one per _WRINKLE_PX of the sheet's length in pixels, from
#: _MIN_WRINKLES to _MAX_WRINKLES; the film of those not drawn stays in the sheet).
_WRINKLE_VERTS = 6
_RIDGE_VERTS = 4
_WRINKLE_PX = 8.0
_MIN_WRINKLES = 12
_MAX_WRINKLES = 48
_MAX_RIDGES = 24
#: At most this many sheets per cluster.
_CLUSTER_MAX = 64
#: Candidates per point drawn inside a polygon (rejection).
_CANDIDATES = 8
#: Children over a sheet's area are drawn in cells of its frame holding about this many.
_OVER_PER_CELL = 16.0
#: The field's rim sums over a reach of 2 x this many pixels and more are taken on blocks,
#: this many to the reach.
_RIM_BLOCKS = 16
#: Field cover below this share of a pixel is no crowd instance.
_CROWD_MIN = 0.02
#: A standing wrinkle's narrowest width (the films world's line).
_WRINKLE_WIDTH_M = 3e-9
#: A unit's layer-class child (``_View._class_children``) from this many pixels.
_OVERLAP_MIN_PX = 3
#: The layer classes in order (labels by the rounded layers a pixel holds).
_LAYER_CLASSES = ("film_1L", "film_2L", "film_few", "flake_multi")
#: A layer count taken as a ratio (amount over cover) is a whole number in exact arithmetic
#: wherever whole sheets overlap: within this of one it is that number, so a rounding of the
#: ratio cannot lift its ceiling (a restack's layers_max
#: read 6 or 7, 53 or 54, by the platform).
_LAYERS_TOL = 1e-6


def _whole_layers(ratio: float) -> int:
    """The ceiling of a layer count taken as a ratio, a whole number where whole sheets
    overlap: a rounding just above it is that number (``_LAYERS_TOL``)."""
    return math.ceil(ratio - _LAYERS_TOL)


_SHAPES = ("polygon", "irregular", "disc", "hexagon")
_LAYER_MODELS = ("delaminated", "equipartition", "platelet")

# ---------------------------------------------------------------------------------------------
# relations: the sheet rules
# ---------------------------------------------------------------------------------------------

RULE_PARENTS = ("sheet", "fold", "wrinkle")
RULE_CHILDREN = ("wrinkle", "residue", "crystal", "particle")
_RULE_PLACEMENTS = {
    "ends": ("fold", "wrinkle"),
    "along": ("sheet", "fold", "wrinkle"),
    "around": ("sheet",),
    "over": ("sheet",),
    "halo": ("sheet",),
}
#: Named sides per parent: +1 the side the parent's left normal points to (a sheet's
#: inside, a fold's doubled side, a wrinkle's left), -1 the other, 0 either at random.
_RULE_SIDES: dict[str, dict[str, int]] = {
    "sheet": {"both": 0, "inside": 1, "outside": -1},
    "fold": {"both": 0, "inside": 1, "outside": -1},
    "wrinkle": {"both": 0, "left": 1, "right": -1},
}
_RULE_ANCHORS = ("start", "centre")
_MAX_GENERATIONS = 4
#: A rule's rate times the spec's association scale at most (children per um of line, per
#: um^2 or per parent: one grain every 30 nm of edge, or every 30 nm square of sheet).
_MAX_RATE = 1000.0


@dataclass(frozen=True)
class SheetRule:
    """How one kind of sheet feature brings others: the children of one parent kind.

    The films world's ``AssociationRule`` in this world's terms (its fields mean what they
    mean there): parents are a ``sheet`` (its outline, area or whole), a ``fold`` (its fold
    line) or a ``wrinkle``; children a ``wrinkle`` (on the sheet, holding its film), a
    ``residue`` patch (a hydrocarbon lens ``size`` across, ``height_nm`` thick) or, with
    placement ``halo``, a coat ``offset_um`` beyond the sheet's edge, a ``crystal`` (a cube
    of ``material``, edge ``size_um``) or a ``particle`` (a sphere of ``material``,
    diameter ``size_um``). Placements: ``ends`` (per end), ``along`` (per um of line or
    outline), ``around`` (per sheet, round its outline), ``over`` (per um^2 of sheet),
    ``halo`` (the chance a sheet has one is 1 - exp(-rate)).
    """

    name: str
    parent: str
    child: str
    placement: str
    rate: float
    max_per_parent: int | None = None
    offset_um: Range = (0.0, 0.0)
    angle_deg: float = 0.0
    angle_spread_deg: float = 0.0
    turn_deg: float | None = None
    side: str = "both"
    first_side_fraction: float = 0.5
    anchor: str = "start"
    size_um: Range | None = None
    size_fraction: Range | None = None
    height_nm: Range | None = None
    height_fraction: Range | None = None
    material: str = ""
    min_parent_size_um: float = 0.0

    def __post_init__(self) -> None:
        for f in fields(self):
            v = _plain_number(getattr(self, f.name))
            object.__setattr__(self, f.name, tuple(v) if isinstance(v, list) else v)
        _validate_rule(self)

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> SheetRule:
        """A rule from its mapping; unknown keys are an error, and parent, child, placement
        and rate are required."""
        if not isinstance(d, Mapping):
            raise TypeError(f"sheet rule {name!r}: a rule is a mapping, got {d!r}")
        known = {f.name for f in fields(cls)} - {"name"}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"sheet rule {name!r}: unknown key(s) {', '.join(unknown)}; "
                             f"known: {', '.join(sorted(known))}")  # fmt: skip
        missing = [k for k in ("parent", "child", "placement", "rate") if k not in d]
        if missing:
            raise ValueError(f"sheet rule {name!r}: missing {', '.join(missing)}")
        return cls(name=name, **{k: _pair(v) for k, v in d.items()})

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready values without the name (ranges as lists), the inverse of from_dict."""
        return {
            f.name: (list(v) if isinstance(v, tuple) else v)
            for f in fields(self)
            if f.name != "name" and (v := getattr(self, f.name)) is not None
        }


def _validate_rule(r: SheetRule) -> None:
    where = f"sheet rule {r.name!r}"

    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise ValueError(f"{where}: {msg}")

    def pair(v: Any, name: str, lo_min: float, hi_max: float, zero_ok: bool = False) -> None:
        need(isinstance(v, tuple) and len(v) == 2, f"{name} must be a (lo, hi) pair")
        lo, hi = v
        need(_is_real(lo) and _is_real(hi) and lo_min <= lo <= hi <= hi_max,
             f"{name} needs {lo_min} <= lo <= hi <= {hi_max:g}")  # fmt: skip
        need(zero_ok or lo > 0.0, f"{name} needs lo > 0")

    need(isinstance(r.name, str) and bool(r.name) and "." not in r.name, "a name has no '.'")
    need(r.parent in RULE_PARENTS, f"parent must be one of {RULE_PARENTS}")
    need(r.child in RULE_CHILDREN, f"child must be one of {RULE_CHILDREN}")
    need(r.placement in _RULE_PLACEMENTS, f"placement must be one of {tuple(_RULE_PLACEMENTS)}")
    need(r.parent in _RULE_PLACEMENTS[r.placement],
         f"placement {r.placement!r} takes parents {_RULE_PLACEMENTS[r.placement]}")  # fmt: skip
    need(_is_real(r.rate) and 0.0 <= r.rate <= 1e4, "rate must lie in [0, 1e4]")
    need(r.max_per_parent is None or (isinstance(r.max_per_parent, int)
                                      and not isinstance(r.max_per_parent, bool)
                                      and r.max_per_parent >= 1),
         "max_per_parent must be None or an integer >= 1")  # fmt: skip
    pair(r.offset_um, "offset_um", 0.0, 100.0, zero_ok=True)
    need(_is_real(r.angle_deg) and -180.0 <= r.angle_deg <= 180.0, "angle_deg: [-180, 180]")
    need(_is_real(r.angle_spread_deg) and 0.0 <= r.angle_spread_deg <= 180.0,
         "angle_spread_deg must lie in [0, 180]")  # fmt: skip
    if r.turn_deg is not None:
        need(r.child == "wrinkle" and _is_real(r.turn_deg) and 0.0 <= r.turn_deg <= 90.0,
             "turn_deg is for wrinkle children, in [0, 90]")  # fmt: skip
    need(r.side in _RULE_SIDES[r.parent],
         f"side of a {r.parent} parent must be one of {tuple(_RULE_SIDES[r.parent])}")  # fmt: skip
    need(_is_real(r.first_side_fraction) and 0.0 <= r.first_side_fraction <= 1.0,
         "first_side_fraction must lie in [0, 1]")  # fmt: skip
    need(r.anchor in _RULE_ANCHORS, f"anchor must be one of {_RULE_ANCHORS}")
    need(r.size_um is None or r.size_fraction is None, "give size_um or size_fraction, not both")
    if r.size_um is not None:
        pair(r.size_um, "size_um", 0.0, 100.0)
    if r.size_fraction is not None:
        pair(r.size_fraction, "size_fraction", 0.0, 10.0)
    need(r.height_nm is None or r.height_fraction is None,
         "give height_nm or height_fraction, not both")  # fmt: skip
    if r.height_nm is not None:
        need(r.child in ("wrinkle", "residue"), "height_nm is for wrinkle and residue children")
        pair(r.height_nm, "height_nm", 0.0, 1e4)
    if r.height_fraction is not None:
        need(r.child == "wrinkle" and r.parent in ("fold", "wrinkle"),
             "height_fraction is for wrinkle children of folds and wrinkles")  # fmt: skip
        pair(r.height_fraction, "height_fraction", 0.0, 10.0)
    if r.placement == "halo":
        need(r.child == "residue", "a halo is a residue child")
        need(r.height_nm is not None and r.offset_um[1] > 0.0,
             "a halo needs height_nm (its thickness) and offset_um (its reach) > 0")  # fmt: skip
    if r.child in ("crystal", "particle"):
        need(r.size_um is not None, f"a {r.child} child needs size_um")
        need(r.material in PHASES and PHASES[r.material].unit == "nm",
             f"a {r.child} child's material {r.material!r} must be a thickness phase")  # fmt: skip
    else:
        need(r.material == "", f"material is for crystal and particle children, not {r.child}")
    if r.child == "residue" and r.placement != "halo":
        need(r.height_nm is not None and (r.size_um is not None or r.size_fraction is not None),
             "a residue patch needs height_nm and size_um or size_fraction")  # fmt: skip
    if r.child != "wrinkle":
        need(r.parent == "sheet", f"a {r.child} child takes a sheet parent")
    need(_is_real(r.min_parent_size_um) and r.min_parent_size_um >= 0.0, "min_parent_size_um >= 0")


#: The generic relations (specimen assumptions, not measurements; rates of residue and crystals
#: start at 0).
DEFAULT_RULE_DICTS: dict[str, dict[str, Any]] = {
    "fold_side_wrinkle": {
        "parent": "fold", "child": "wrinkle", "placement": "along", "rate": 0.5,
        "offset_um": [0.02, 0.2], "angle_deg": 0.0, "angle_spread_deg": 10.0, "side": "inside",
        "anchor": "centre", "size_fraction": [0.3, 1.0], "height_nm": [2.0, 20.0],
    },
    "fold_end_wrinkle": {
        "parent": "fold", "child": "wrinkle", "placement": "ends", "rate": 0.7,
        "max_per_parent": 1, "angle_deg": 45.0, "angle_spread_deg": 30.0, "side": "inside",
        "anchor": "start", "size_fraction": [0.2, 0.6], "height_nm": [2.0, 20.0],
    },
    "wrinkle_branch": {
        "parent": "wrinkle", "child": "wrinkle", "placement": "along", "rate": 0.3,
        "angle_deg": 60.0, "angle_spread_deg": 30.0, "anchor": "start",
        "size_fraction": [0.2, 0.6], "height_fraction": [0.3, 1.0],
    },
    "edge_residue": {
        "parent": "sheet", "child": "residue", "placement": "along", "rate": 0.0,
        "offset_um": [0.0, 0.05], "side": "outside", "anchor": "centre",
        "size_um": [0.02, 0.2], "height_nm": [0.5, 3.0],
    },
    "sheet_halo": {
        "parent": "sheet", "child": "residue", "placement": "halo", "rate": 0.0,
        "offset_um": [0.01, 0.1], "height_nm": [0.3, 2.0],
    },
    "edge_crystal": {
        "parent": "sheet", "child": "crystal", "placement": "around", "rate": 0.0,
        "offset_um": [0.0, 0.5], "side": "outside", "size_um": [0.02, 0.3], "material": "NaCl",
    },
    "edge_particle": {
        "parent": "sheet", "child": "particle", "placement": "along", "rate": 0.0,
        "offset_um": [0.0, 0.01], "side": "inside", "size_um": [0.005, 0.04],
        "material": "TiO2",
    },
    "basal_particle": {
        "parent": "sheet", "child": "particle", "placement": "over", "rate": 0.0,
        "size_um": [0.005, 0.03], "material": "TiO2",
    },
}  # fmt: skip


def rules(v: Any) -> tuple[SheetRule, ...]:
    """Rules sorted by name from a mapping name -> rule (or rule mapping), or a sequence."""
    if isinstance(v, Mapping):
        out = []
        for name, r in v.items():
            if isinstance(r, SheetRule):
                if r.name != name:
                    raise ValueError(f"sheet rule {name!r} holds a rule named {r.name!r}")
                out.append(r)
            else:
                out.append(SheetRule.from_dict(str(name), r))
    elif isinstance(v, (list, tuple)) and all(isinstance(r, SheetRule) for r in v):
        out = list(v)
    else:
        raise ValueError("sheet_associations must be a mapping name -> rule, or rules")
    names = [r.name for r in out]
    if len(set(names)) != len(names):
        raise ValueError(f"sheet rule names repeat: {names}")
    return tuple(sorted(out, key=lambda r: r.name))


DEFAULT_RULES = rules(DEFAULT_RULE_DICTS)
#: The spec field holding the rules.
FIELD = "sheet_associations"


def rules_dict(v: tuple[SheetRule, ...]) -> dict[str, dict[str, Any]]:
    """The rules as JSON (name -> mapping), the inverse of ``rules``."""
    return {r.name: r.to_dict() for r in v}


def merge_dotted(d: Mapping[str, Any]) -> dict[str, Any]:
    """A spec mapping with its dotted keys folded into ``sheet_associations``: a plain
    ``sheet_associations`` mapping replaces the rules, then ``sheet_associations.<rule>``
    sets (or, None, removes) a whole rule and ``sheet_associations.<rule>.<field>`` one
    field (a new name starts a rule). Keys without a dot pass unchanged."""
    plain = {k: v for k, v in d.items() if "." not in str(k)}
    dotted = [(str(k), v) for k, v in d.items() if "." in str(k)]
    if not dotted:
        return plain
    bad = [k for k, _ in dotted if key_problem(k) is not None]
    if bad:
        raise ValueError(f"unknown ParticlesOnFilmSpec field(s): {', '.join(sorted(bad))} "
                         f"(dotted keys address {FIELD}.<rule>[.<field>])")  # fmt: skip
    base = plain.get(FIELD, DEFAULT_RULES)
    if isinstance(base, Mapping):
        cur = {k: (v.to_dict() if isinstance(v, SheetRule) else dict(v)) for k, v in base.items()}
    else:
        cur = rules_dict(rules(base))
    removed: set[str] = set()
    for key, v in sorted(dotted, key=lambda kv: (kv[0].count("."), kv[0])):
        parts = key.split(".")
        if len(parts) == 2:
            if v is None:
                cur.pop(parts[1], None)
                removed.add(parts[1])
            elif isinstance(v, Mapping):
                cur[parts[1]] = dict(v)
            else:
                raise ValueError(f"{key!r}: a rule is a mapping (or None to remove it)")
        elif parts[1] not in removed:
            cur.setdefault(parts[1], {})[parts[2]] = v
    plain[FIELD] = cur
    return plain


def key_problem(key: str) -> str | None:
    """Why a dotted key addresses nothing (None when it is a rule or a rule's field)."""
    parts = str(key).split(".")
    if parts[0] != FIELD or len(parts) not in (2, 3) or not all(parts):
        return f"{key!r}: dotted keys are {FIELD}.<rule>[.<field>]"
    known = {f.name for f in fields(SheetRule)} - {"name"}
    if len(parts) == 3 and parts[2] not in known:
        return f"{key!r}: no rule field {parts[2]!r}; known: {', '.join(sorted(known))}"
    return None


# ---------------------------------------------------------------------------------------------
# the spec's sheet fields: types, checks, phases
# ---------------------------------------------------------------------------------------------

STR_FIELDS = ("sheet_material", "sheet_layer_model")
INT_FIELDS = ("sheet_layers_max", "sheet_bend_max_layers", "sheet_association_generations")


def validate(s: Any) -> None:
    """Check the sheet fields of a ParticlesOnFilmSpec (ValueError names the field)."""

    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise ValueError(msg)

    key = s.sheet_material
    need(key in LAYER_NM and key in PHASES and PHASES[key].unit == "layer",
         f"sheet_material {key!r} must be a layer phase with a unit layer; known: "
         f"{sorted(LAYER_NM)}")  # fmt: skip
    need(s.sheet_layer_model in _LAYER_MODELS, f"sheet_layer_model must be one of {_LAYER_MODELS}")
    for name in ("sheet_length_um", "sheet_dml_nm", "sheet_fold_min_um"):
        need(getattr(s, name) > 0.0, f"{name} must be > 0")
    for name in ("sheet_coverage", "sheet_length_sigma", "sheet_layers_sigma",
                 "sheet_edge_jitter", "sheet_bend_layer_exponent", "sheet_wrinkle_per_um2",
                 "sheet_wrinkle_turn_deg", "sheet_association_scale",
                 *(f"sheet_shape_{n}" for n in _SHAPES)):  # fmt: skip
        need(getattr(s, name) >= 0.0, f"{name} must be >= 0")
    for name in ("sheet_monolayer_fraction", "sheet_multilayer_ratio", "sheet_tear_fraction",
                 "sheet_terrace_fraction", "sheet_fold_fraction", "sheet_scroll_fraction",
                 "sheet_curl_fraction", "sheet_full_scroll_fraction", "sheet_crumple_fraction",
                 "sheet_overhang_crumple_fraction", "sheet_cluster_fraction",
                 "sheet_chunk_fraction", "sheet_bridge_fraction"):  # fmt: skip
        need(0.0 <= getattr(s, name) <= 1.0, f"{name} must lie in [0, 1]")
    need(s.sheet_multilayer_ratio < 1.0, "sheet_multilayer_ratio must be < 1")
    need(s.sheet_coverage <= 5.0, "sheet_coverage must be <= 5 (layers of sheets)")
    need(s.sheet_length_um <= 100.0 and s.sheet_length_sigma <= 1.5,
         "sheet_length_um must be <= 100 and sheet_length_sigma <= 1.5")  # fmt: skip
    need(1.0 <= s.sheet_area_exponent <= 4.0, "sheet_area_exponent must lie in [1, 4]")
    need(s.sheet_layers_sigma <= 2.0, "sheet_layers_sigma must be <= 2")
    need(1 <= s.sheet_layers_max <= 5000, "sheet_layers_max must lie in [1, 5000]")
    need(s.sheet_lw_ratio[0] >= 1.0 and s.sheet_lw_ratio[1] <= 20.0,
         "sheet_lw_ratio must lie in [1, 20]")  # fmt: skip
    need(sum(getattr(s, f"sheet_shape_{n}") for n in _SHAPES) > 0.0,
         "the sheet shape weights must not all be 0")  # fmt: skip
    lo, hi = s.sheet_polygon_vertices
    need(isinstance(lo, int) and isinstance(hi, int) and 3 <= lo <= hi <= NV,
         f"sheet_polygon_vertices must be integers in [3, {NV}]")  # fmt: skip
    need(s.sheet_edge_jitter <= 0.5, "sheet_edge_jitter must be <= 0.5")
    need(s.sheet_tear_depth[1] <= 0.9, "sheet_tear_depth must be <= 0.9")
    need(s.sheet_terrace_width_fraction[1] <= 0.5, "sheet_terrace_width_fraction must be <= 0.5")
    need(0.0 < s.sheet_terrace_edge_fraction < 1.0, "sheet_terrace_edge_fraction must lie in (0, 1)")
    need(1 <= s.sheet_bend_max_layers <= 1000, "sheet_bend_max_layers must lie in [1, 1000]")
    need(s.sheet_bend_layer_exponent <= 6.0, "sheet_bend_layer_exponent must be <= 6")
    need(1.0 <= s.sheet_folds_mean <= 2.0, "sheet_folds_mean must lie in [1, 2]")
    need(s.sheet_fold_flap_fraction[1] <= 0.5, "sheet_fold_flap_fraction must be <= 0.5")
    need(s.sheet_scroll_edge_fraction[1] <= 0.8, "sheet_scroll_edge_fraction must be <= 0.8")
    t_lo, t_hi = s.sheet_scroll_turns
    need(isinstance(t_lo, int) and isinstance(t_hi, int) and 1 <= t_lo <= t_hi <= 50,
         "sheet_scroll_turns must be integers in [1, 50]")  # fmt: skip
    for name in ("sheet_scroll_diameter_nm", "sheet_curl_diameter_nm", "sheet_wrinkle_height_nm"):
        need(getattr(s, name)[1] <= 5000.0, f"{name} must be <= 5000")
    need(s.sheet_wrinkle_length_fraction[1] <= 2.0, "sheet_wrinkle_length_fraction must be <= 2")
    need(s.sheet_wrinkle_turn_deg <= 90.0, "sheet_wrinkle_turn_deg must be <= 90")
    need(s.sheet_wrinkle_per_um2 <= 1000.0, "sheet_wrinkle_per_um2 must be <= 1000")
    need(0.0 <= s.sheet_wrinkle_width_ratio <= 10.0, "sheet_wrinkle_width_ratio must lie in [0, 10]")
    need(s.sheet_crumple_area_ratio[1] <= 1.0, "sheet_crumple_area_ratio must be <= 1")
    need(s.sheet_crumple_ridge_fraction[1] <= 1.0, "sheet_crumple_ridge_fraction must be <= 1")
    need(0.0 <= s.sheet_crumple_ridge_turn_deg <= 90.0,
         "sheet_crumple_ridge_turn_deg must lie in [0, 90]")  # fmt: skip
    need(0.1 <= s.sheet_crumple_ridge_density <= 20.0,
         "sheet_crumple_ridge_density must lie in [0.1, 20]")  # fmt: skip
    need(1.0 <= s.sheet_cluster_sheets_median <= _CLUSTER_MAX,
         f"sheet_cluster_sheets_median must lie in [1, {_CLUSTER_MAX}]")  # fmt: skip
    need(s.sheet_cluster_sheets_sigma <= 2.0, "sheet_cluster_sheets_sigma must be <= 2")
    need(s.sheet_cluster_offset_fraction[1] <= 2.0, "sheet_cluster_offset_fraction must be <= 2")
    need(1.0 <= s.sheet_cluster_ring_enrichment <= 10.0,
         "sheet_cluster_ring_enrichment must lie in [1, 10]")  # fmt: skip
    need(s.sheet_chunk_size_factor[0] >= 1.0 and s.sheet_chunk_size_factor[1] <= 20.0,
         "sheet_chunk_size_factor must lie in [1, 20]")  # fmt: skip
    need(s.sheet_chunk_layers[0] >= 1.0 and s.sheet_chunk_layers[1] <= 5000.0,
         "sheet_chunk_layers must lie in [1, 5000]")  # fmt: skip
    need(0.0 <= s.sheet_coffee_ring_scale <= 3.0, "sheet_coffee_ring_scale must lie in [0, 3]")
    need(s.sheet_bridge_offset[1] <= 3.0, "sheet_bridge_offset must be <= 3")
    need(s.sheet_association_scale <= 100.0, "sheet_association_scale must be <= 100")
    need(1 <= s.sheet_association_generations <= _MAX_GENERATIONS,
         f"sheet_association_generations must lie in [1, {_MAX_GENERATIONS}]")  # fmt: skip
    need(isinstance(s.sheet_associations, tuple)
         and all(isinstance(r, SheetRule) for r in s.sheet_associations),
         "sheet_associations must hold SheetRule objects")  # fmt: skip
    for r in s.sheet_associations:
        need(r.rate * s.sheet_association_scale <= _MAX_RATE,
             f"sheet rule {r.name!r}: rate x sheet_association_scale must be <= {_MAX_RATE:g} "
             "(per um, um^2 or parent)")  # fmt: skip


def compact_phases(s: Any) -> list[str]:
    """The thickness phases the sheets' crystal and particle children are made of (none
    while the sheets are off): appended to the world's compact phases."""
    if s.sheet_coverage <= 0.0:
        return []
    return [r.material for r in s.sheet_associations
            if r.child in ("crystal", "particle") and r.rate > 0.0]  # fmt: skip


def phases(s: Any) -> list[str]:
    """Every phase the sheets can emit (none while they are off)."""
    if s.sheet_coverage <= 0.0:
        return []
    out = [s.sheet_material]
    if any(r.child == "residue" and r.rate > 0.0 for r in s.sheet_associations):
        out.append("hydrocarbon")
    return out + compact_phases(s)


# ---------------------------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------------------------


def _shoelace(v: np.ndarray) -> np.ndarray:
    x, y = v[..., 0], v[..., 1]
    return 0.5 * np.sum(x * np.roll(y, -1, axis=-1) - np.roll(x, -1, axis=-1) * y, axis=-1)


def _perimeter(v: np.ndarray) -> np.ndarray:
    d = np.roll(v, -1, axis=-2) - v
    return np.hypot(d[..., 0], d[..., 1]).sum(axis=-1)


def _inside(poly: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Points (n, K) inside polygons (n, m, 2) by the crossing number (any simple polygon;
    repeated vertices are harmless)."""
    x0, y0 = poly[:, None, :, 0], poly[:, None, :, 1]
    x1, y1 = np.roll(x0, -1, axis=-1), np.roll(y0, -1, axis=-1)
    qy = py[..., None]
    straddle = (y0 > qy) != (y1 > qy)
    dy = np.where(straddle, y1 - y0, 1.0)
    xint = x0 + (qy - y0) * (x1 - x0) / dy
    return (np.sum(straddle & (px[..., None] < xint), axis=-1) % 2) == 1


def _clip(v: np.ndarray, nrm: np.ndarray, c: np.ndarray, keep_below: bool
          ) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Polygons (n, m, 2) cut by the lines v . nrm = c: the part below (or above), as
    (n, 2m, 2) polygons whose unused slots repeat a vertex (zero-length edges), and
    whether anything is left. Sutherland-Hodgman, vectorised; exact area for any simple
    polygon (a concave one may leave overlapping edges along the line, which cancel)."""
    n, m, _ = v.shape
    d = np.einsum("nmk,nk->nm", v, nrm) - c[:, None]
    ins = d <= 0.0 if keep_below else d > 0.0
    vn = np.roll(v, -1, axis=1)
    dn = np.roll(d, -1, axis=1)
    insn = np.roll(ins, -1, axis=1)
    cross = ins != insn
    t = np.where(cross, d / np.where(cross, d - dn, 1.0), 0.0)
    pt = v + t[..., None] * (vn - v)
    out = np.empty((n, 2 * m, 2))
    out[:, 0::2] = v
    out[:, 1::2] = pt
    valid = np.empty((n, 2 * m), dtype=bool)
    valid[:, 0::2] = ins
    valid[:, 1::2] = cross
    idx = np.where(valid, np.arange(2 * m)[None, :], -1)
    last = np.maximum.accumulate(idx, axis=1)
    wrap = idx.max(axis=1)
    last = np.where(last < 0, wrap[:, None], last)
    any_left = wrap >= 0
    last = np.maximum(last, 0)
    return np.take_along_axis(out, last[..., None], axis=1), any_left


def _fold_once(v: np.ndarray, u_dir: np.ndarray, frac: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """Fold polygons (n, m, 2) (centred on their sheet) back over a chord: the line normal
    to the angle 2 pi u_dir, ``frac`` of the extent in from the far edge. Returns the part
    that stays (n, 2m, 2), the flap mirrored onto it (n, 2m, 2), the chord's ends (n, 2, 2;
    its left normal toward the part that stays), the flap's depth (m) and whether each
    folded (a chord that misses the polygon leaves it whole)."""
    ang = 2.0 * math.pi * u_dir
    nrm = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    h = np.einsum("nmk,nk->nm", v, nrm)
    hmax, hmin = h.max(axis=1), h.min(axis=1)
    depth = frac * (hmax - hmin)
    c = hmax - depth
    stay, ok1 = _clip(v, nrm, c, True)
    flap, ok2 = _clip(v, nrm, c, False)
    flap = flap - 2.0 * (np.einsum("nmk,nk->nm", flap, nrm) - c[:, None])[..., None] * nrm[:, None]
    # the chord: the crossings' extremes along the line's direction
    tan = np.stack([-nrm[:, 1], nrm[:, 0]], axis=1)
    vn = np.roll(v, -1, axis=1)
    hn = np.roll(h, -1, axis=1)
    cross = (h - c[:, None]) * (hn - c[:, None]) < 0.0
    t = np.where(cross, (c[:, None] - h) / np.where(cross, hn - h, 1.0), 0.0)
    pt = v + t[..., None] * (vn - v)
    s = np.einsum("nmk,nk->nm", pt, tan)
    lo = np.argmin(np.where(cross, s, np.inf), axis=1)
    hi = np.argmax(np.where(cross, s, -np.inf), axis=1)
    rows = np.arange(v.shape[0])
    ends = np.stack([pt[rows, lo], pt[rows, hi]], axis=1)
    return stay, flap, ends, depth, ok1 & ok2 & cross.any(axis=1)


def _compact(v: np.ndarray) -> np.ndarray:
    """Polygons (n, m, 2) without their repeated consecutive vertices (``_clip`` leaves its
    unused slots as repeats), as (n, k, 2) with k the most any keeps, each padded with its
    last vertex: the same polygons, cheaper to test points against."""
    keep = np.any(v != np.roll(v, 1, axis=1), axis=2)
    keep[:, 0] |= ~keep.any(axis=1)
    cnt = keep.sum(axis=1)
    k = int(cnt.max())
    if k == v.shape[1]:
        return v
    order = np.argsort(~keep, axis=1, kind="stable")[:, :k]
    out = np.take_along_axis(v, order[..., None], axis=1)
    last = np.take_along_axis(out, (cnt - 1)[:, None, None], axis=1)
    return np.where((np.arange(k)[None, :] < cnt[:, None])[..., None], out, last)


def _vertex_normals(v: np.ndarray) -> np.ndarray:
    """Inward unit normals at the vertices of CCW polygons (n, m, 2)."""
    e = np.roll(v, -1, axis=1) - v
    ln = np.maximum(np.hypot(e[..., 0], e[..., 1]), 1e-30)[..., None]
    left = np.stack([-e[..., 1], e[..., 0]], axis=-1) / ln
    nv = left + np.roll(left, 1, axis=1)
    return nv / np.maximum(np.hypot(nv[..., 0], nv[..., 1]), 1e-30)[..., None]


def _polyline_lengths(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = np.diff(v, axis=1)
    seg = np.hypot(d[..., 0], d[..., 1])
    cum = np.concatenate([np.zeros((v.shape[0], 1)), np.cumsum(seg, axis=1)], axis=1)
    return cum, cum[:, -1]


def _paths(x: np.ndarray, y: np.ndarray, heading: np.ndarray, length: np.ndarray,
           turn_rad: np.ndarray, u_turn: np.ndarray, centred: np.ndarray
           ) -> np.ndarray:  # fmt: skip
    """Gently turning polylines (n, k, 2): k = u_turn's columns + 2 vertices, starting at (or
    centred on) (x, y)."""
    k = u_turn.shape[1] + 2
    head = heading[:, None] + np.concatenate(
        [np.zeros((x.size, 1)), np.cumsum((2.0 * u_turn - 1.0) * turn_rad[:, None], axis=1)], 1)
    step = (length / (k - 1))[:, None]
    dxy = np.stack([np.cos(head) * step, np.sin(head) * step], axis=-1)
    pts = np.concatenate([np.zeros((x.size, 1, 2)), np.cumsum(dxy, axis=1)], axis=1)
    pts = np.where(centred[:, None, None], pts - pts.mean(axis=1, keepdims=True), pts)
    return pts + np.stack([x, y], axis=1)[:, None, :]


def _fit_inside(pts: np.ndarray, anchor: np.ndarray, poly: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Polylines shrunk about their anchors by 1, 1/2, 1/4 or 1/8 -- the largest that keeps
    every vertex inside its polygon -- and whether one did."""
    best = np.zeros(pts.shape[0])
    todo = np.arange(pts.shape[0])
    for f in (1.0, 0.5, 0.25, 0.125):  # the largest first; each tried on the rest only
        if todo.size == 0:
            break
        q = anchor[todo, None, :] + f * (pts[todo] - anchor[todo, None, :])
        ok = _inside(poly[todo], q[..., 0], q[..., 1]).all(axis=1)
        best[todo[ok]] = f
        todo = todo[~ok]
    out = anchor[:, None, :] + best[:, None, None] * (pts - anchor[:, None, :])
    return out, best > 0.0


def _points_inside(poly: np.ndarray, h: np.ndarray, frame: tuple[np.ndarray, ...]
                   ) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """A hashed point inside each polygon (n, m, 2) (world), drawn in its sheet's frame
    ``(x, y, half length, half width, angle)`` (the box the outline lies in): the first of
    ``_CANDIDATES`` inside (n, 2), and whether one was."""
    cx, cy, hl, hw, th = frame
    u = uniform_cols(h ^ np.uint64(0x1A51DE), 2 * _CANDIDATES).reshape(h.size, _CANDIDATES, 2)
    a = (2.0 * u[..., 0] - 1.0) * hl[:, None]
    b = (2.0 * u[..., 1] - 1.0) * hw[:, None]
    c, s_ = np.cos(th)[:, None], np.sin(th)[:, None]
    q = np.stack([cx[:, None] + c * a - s_ * b, cy[:, None] + s_ * a + c * b], axis=-1)
    ok = _inside(poly, q[..., 0], q[..., 1])
    first = np.argmax(ok, axis=1)
    rows = np.arange(h.size)
    return q[rows, first], ok[rows, first]


def _group_pixels(owner: np.ndarray, flat: np.ndarray, npix: int, *vals: np.ndarray
                  ) -> tuple[np.ndarray, ...]:  # fmt: skip
    """Sums of ``vals`` per (owner, pixel), sorted by owner then pixel: the keys
    owner x npix + pixel and one array per value. A few owners with many pixels each (large
    sheets) take one bincount over the view per owner; many small ones a sort."""
    owners, inv = np.unique(owner, return_inverse=True)
    if owners.size <= 32 and flat.size > 8 * owners.size * 4096:
        keys, sums = [], [[] for _ in vals]
        for k in range(owners.size):
            sel = inv == k
            f = flat[sel]
            got = [np.bincount(f, v[sel], minlength=npix) for v in vals]
            hit = np.flatnonzero(np.bincount(f, minlength=npix))
            keys.append(owners[k] * npix + hit)
            for q, g_ in enumerate(got):
                sums[q].append(g_[hit])
        return (np.concatenate(keys), *(np.concatenate(x) for x in sums))
    key = owner * npix + flat
    uk, kinv = np.unique(key, return_inverse=True)
    return (uk, *(np.bincount(kinv, v) for v in vals))


def _box(a: np.ndarray, lo: int, hi: int, axis: int) -> np.ndarray:
    """``particles_on_film._box_sum`` (sums over [k - lo, k + hi] along ``axis``, zero beyond
    the ends; any number of dimensions) by doubling: window sums of 1, 2, 4 ... elements
    from slices, summed by the window length's bits (2 log2 of it adds, no cumulative sum,
    which numpy runs element by element: faster even for windows of hundreds)."""
    n = a.shape[axis]

    def sl(q: slice) -> tuple[slice, ...]:
        return tuple(q if d == axis else slice(None) for d in range(a.ndim))

    pad = [(0, 0)] * a.ndim
    pad[axis] = (lo, hi)
    run = np.pad(np.asarray(a, dtype=np.float64), pad)  # window sums of m = 1 elements
    rem, m, off = lo + hi + 1, 1, 0
    out: np.ndarray | None = None
    while True:
        if rem & 1:
            part = run[sl(slice(off, off + n))]
            if out is None:
                out = part.copy()
            else:
                out += part
            off += m
        rem >>= 1
        if not rem:
            return out
        k = run.shape[axis]
        run = run[sl(slice(0, k - m))] + run[sl(slice(m, k))]
        m *= 2


def _box2(a: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Box sums over [-lo, hi] along the last two axes."""
    return _box(_box(a, lo, hi, a.ndim - 2), lo, hi, a.ndim - 1)


def _class_index(layers: np.ndarray) -> np.ndarray:
    """The layer class (index into ``_LAYER_CLASSES``) of layer amounts, rounded (at least
    1): ``films_on_grid._layers_class``'s classes."""
    n = np.maximum(1.0, np.round(np.asarray(layers, dtype=np.float64)))
    return np.where(n <= 1, 0, np.where(n == 2, 1, np.where(n <= 5, 2, 3))).astype(np.int64)


# ---------------------------------------------------------------------------------------------
# the world's sheet model: sizes, layers, classes, rates
# ---------------------------------------------------------------------------------------------


def _halo_area(a: np.ndarray, length: np.ndarray, width: np.ndarray, reach: float | np.ndarray
               ) -> np.ndarray:  # fmt: skip
    """The area of a sheet's outline grown by ``reach`` beyond its ends and its sides (scaled
    about its centre along its length and across it, as ``_View._halo`` grows it)."""
    return a * (1.0 + 2.0 * reach / length) * (1.0 + 2.0 * reach / width)


def _log_uniform_moment(a: float, b: float, k: float) -> float:
    if b <= a * (1 + 1e-12):
        return a**k
    return (b**k - a**k) / (k * math.log(b / a))


class SheetModel:
    """The sheets of one world: classes and rates (once per world), and every sheet's
    parameters as a function of its hash (any view, any pixel size)."""

    def __init__(self, world: Any) -> None:
        from . import particles_on_film as pof

        self.w = world
        self.s = s = world.spec
        self.phase = s.sheet_material
        self.t_layer = LAYER_NM[self.phase] * _NM
        self.mu_l = math.log(s.sheet_length_um * _UM)
        self.sig_l = s.sheet_length_sigma
        w_shape = np.array([getattr(s, f"sheet_shape_{n}") for n in _SHAPES], dtype=np.float64)
        self.shape_cdf = np.cumsum(w_shape) / w_shape.sum()
        self.rules = s.sheet_associations
        self.scale = s.sheet_association_scale
        # size classes of L, a factor 2 apart, within +-_Z_MAX sd
        if self.sig_l > 1e-9:
            lo, hi = pof._normal_bounds(self.sig_l, math.log(2.0))
            lo, hi = pof._bounded_classes(lo, hi, _Z_MAX)
        else:
            lo, hi = np.array([-1.0]), np.array([1.0])
        p = np.array([P.norm_cdf(float(b)) - P.norm_cdf(float(a)) for a, b in zip(lo, hi,
                                                                                    strict=True)])
        p = p / p.sum()
        key = world.key("sheet_mc")
        tab = pof._Classes(lo, hi, p, p, p, p, p, p)
        # every class's fixed draws in one parameter pass: single units (chunks allowed),
        # then the same draws as cluster members (no chunks)
        nk = p.size
        kk = np.repeat(np.arange(nk), _MC)
        h = hash_ints(key, np.tile(np.arange(_MC), nk), kk)
        z = pof._truncated_by_class(uniform_cols(h, 1)[:, 0], kk, tab)
        both = self.params(np.concatenate([h, h ^ np.uint64(0x3E3)]), np.concatenate([z, z]),
                           chunks=np.arange(2 * h.size) < h.size)  # fmt: skip
        one = {k_: v[:h.size] for k_, v in both.items()}
        mem = {k_: v[h.size:] for k_, v in both.items()}

        def mean(v: np.ndarray) -> np.ndarray:
            return v.reshape(nk, _MC).mean(axis=1)

        st = {"a": mean(one["a"]), "m": mean(one["mass"]), "am": mean(mem["a"]),
              "mm": mean(mem["mass"]), "per": mean(one["per"]),
              "r": mean(np.sqrt(one["a"] / math.pi))}  # fmt: skip
        self.kids = self._expected_children(one, nk)
        self.kids_m = self._expected_children(mem, nk)
        # sheets in clusters: the count's log-normal, rounded, in [2, _CLUSTER_MAX]
        u = uniform_cols(hash_ints(key, np.arange(4096), 99), 1)[:, 0]
        self.mean_n = float(self.cluster_count(u).mean())
        fc = s.sheet_cluster_fraction
        a1, am = st["a"], st["am"]
        mean_a = (1.0 - fc) * float(np.sum(p * a1)) + fc * float(np.sum(p * am))
        self.rate_sheets = s.sheet_coverage / max(mean_a, 1e-60)
        self.rate_single = (1.0 - fc) * self.rate_sheets
        self.rate_cluster = fc * self.rate_sheets / self.mean_n
        # reach bounds: a sheet's farthest vertex (a fold's flap stays within its frame's
        # bounding box: sqrt 2), a chunk's size, a cluster's spread, the children's reach
        l_hi = np.exp(self.mu_l + self.sig_l * np.minimum(hi, _Z_MAX))
        l_mid = np.exp(self.mu_l + self.sig_l * 0.5 * (np.maximum(lo, -_Z_MAX)
                                                      + np.minimum(hi, _Z_MAX)))  # fmt: skip
        rb = 0.5 * l_hi * (1.0 + s.sheet_edge_jitter) * math.sqrt(2.0)
        chunk = s.sheet_chunk_size_factor[1] if s.sheet_chunk_fraction > 0.0 else 1.0
        self.child_margin = self._child_margin()
        r_single = rb * chunk + self.child_margin
        r_cluster = rb + s.sheet_cluster_offset_fraction[1] * l_hi + self.child_margin
        self.shift_open = self._opening_bound()
        off_hi = s.sheet_bridge_offset[1]
        # isolation's neighbours, per kind and class: the longest a unit counts as (a single
        # sheet's L, a chunk's grown; a cluster's spread, twice its radius), and how far from
        # where it landed its centre may lie once settled, plus its radius (the reach
        # bounds without the children)
        u_single = rb * chunk
        u_cluster = rb + s.sheet_cluster_offset_fraction[1] * l_hi
        self.unit_len = {"single": l_hi * chunk, "cluster": 2.0 * u_cluster}
        self.unit_reach = {"single": u_single * (1.0 + off_hi) + self.shift_open,
                           "cluster": u_cluster * (1.0 + off_hi) + self.shift_open}
        f_max = world._factor_max() * max(1.0, s.sheet_coffee_ring_scale)
        f_max_c = f_max * s.sheet_cluster_ring_enrichment
        self.single = pof._Classes(
            lo, hi, p, st["m"], a1, st["r"],
            r_single + self.shift_open + off_hi * rb * chunk,
            np.array([pof._tile_for(self.rate_single * q * f_max) for q in p]),
        )  # fmt: skip
        self.cluster = pof._Classes(
            lo, hi, p, self.mean_n * st["mm"], self.mean_n * am,
            np.sqrt(self.mean_n * am / math.pi),
            r_cluster + self.shift_open + off_hi * r_cluster,
            np.array([pof._tile_for(self.rate_cluster * q * f_max_c) for q in p]),
        )  # fmt: skip
        self.l_mid = l_mid
        self.l_hi = l_hi
        self.per = st["per"]

    # --- parameters of sheets from their hashes ------------------------------------------

    def cluster_count(self, u: np.ndarray) -> np.ndarray:
        s = self.s
        z = P.norm_ppf(u)
        n = np.round(s.sheet_cluster_sheets_median * np.exp(s.sheet_cluster_sheets_sigma * z))
        return np.clip(n, 2, _CLUSTER_MAX).astype(np.int64)

    def stiffness(self, n_layers: np.ndarray, chunk: np.ndarray) -> np.ndarray:
        """p(N) / p(1) for every bending feature: N^-k, 0 beyond the bending limit."""
        s = self.s
        st = np.power(np.maximum(n_layers, 1.0), -s.sheet_bend_layer_exponent)
        return np.where((n_layers <= s.sheet_bend_max_layers) & ~chunk, st, 0.0)

    def params(self, h: np.ndarray, z: np.ndarray, chunks: bool | np.ndarray
               ) -> dict[str, np.ndarray]:  # fmt: skip
        """Every sheet's own parameters from its hash h and its size's normal z (``chunks``:
        whether, or which, may be unexfoliated chunks -- single sheets, not a cluster's): length,
        width, angle, shape, outline (n, NV, 2, about its centre), area, layers, the
        features it carries (decided here, drawn by a view) and its layer mass."""
        s = self.s
        ua = uniform_cols(h ^ np.uint64(0x5EE701), 9)
        ub = uniform_cols(h ^ np.uint64(0x5EE702), NV)
        uc = uniform_cols(h ^ np.uint64(0x5EE703), NV)
        ud = uniform_cols(h ^ np.uint64(0x5EE704), 12)
        length, width, chunk = self._frame(ua, ud, z, chunks)
        theta = 2.0 * math.pi * ua[:, 1]
        code = np.minimum(np.searchsorted(self.shape_cdf, ua[:, 2], side="right"), 3)
        local = self._outline(code, ub, uc, ua[:, 3:6], ud[:, 7:9], length, width, theta)
        area = _shoelace(local)
        nl = self._layers(length, width, ua[:, 6], ua[:, 7])
        nl = np.where(chunk, np.maximum(1.0, np.round(log_uniform(ud[:, 11],
                                                                  *s.sheet_chunk_layers))), nl)
        stiff = self.stiffness(nl, chunk)
        full = ud[:, 0] < s.sheet_full_scroll_fraction * stiff
        crumple = ~full & (ud[:, 1] < s.sheet_crumple_fraction * stiff)
        pf = s.sheet_fold_fraction * stiff * (length >= s.sheet_fold_min_um * _UM)
        ps = s.sheet_scroll_fraction * stiff
        pc = s.sheet_curl_fraction * stiff
        tot = np.maximum(pf + ps + pc, 1.0)
        u = ud[:, 2] * tot
        treat = np.where(u < pf, 1, np.where(u < pf + ps, 2, np.where(u < pf + ps + pc, 3, 0)))
        treat = np.where(full | crumple, 0, treat)
        n_folds = np.where(treat == 1, 1 + (ud[:, 3] < s.sheet_folds_mean - 1.0), 0)
        terrace = ((ud[:, 4] < s.sheet_terrace_fraction) & (nl >= 2) & ~chunk & ~crumple & ~full
                   & (treat != 1))  # fmt: skip
        tw = log_uniform(ud[:, 5], *s.sheet_terrace_width_fraction)
        n_edge = np.maximum(1.0, np.minimum(np.ceil(nl * s.sheet_terrace_edge_fraction), nl - 1))
        shrink = np.where(terrace, n_edge + (nl - n_edge) * (1.0 - tw) ** 2, nl)
        ratio_c = log_uniform(ud[:, 6], *s.sheet_crumple_area_ratio)
        a_proj = np.where(crumple, area * ratio_c, area)
        return {
            "L": length, "W": width, "theta": theta, "code": code, "local": local, "a": area,
            "N": nl, "chunk": chunk, "full": full, "crumple": crumple, "treat": treat,
            "n_folds": n_folds, "terrace": terrace, "tw": tw, "n_edge": n_edge,
            "ratio_c": ratio_c, "a_proj": a_proj, "mass": shrink * area,
            "per": _perimeter(local), "rb": np.hypot(local[..., 0], local[..., 1]).max(axis=1),
            "stiff": stiff,
        }  # fmt: skip

    def frame(self, h: np.ndarray, z: np.ndarray, chunks: bool | np.ndarray
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
        """Sheets' length L and width W (their outline lies in an L x W frame, so its area
        is at most L W) and which are chunks: ``params``' first draws, no outline."""
        return self._frame(uniform_cols(h ^ np.uint64(0x5EE701), 9),
                           uniform_cols(h ^ np.uint64(0x5EE704), 12), z, chunks)  # fmt: skip

    def _frame(self, ua: np.ndarray, ud: np.ndarray, z: np.ndarray, chunks: bool | np.ndarray
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
        s = self.s
        length = np.exp(self.mu_l + self.sig_l * np.clip(z, -_Z_MAX, _Z_MAX))
        chunk = (ua[:, 8] < s.sheet_chunk_fraction) & np.broadcast_to(
            np.asarray(chunks, dtype=bool), (ua.shape[0],))
        length = np.where(chunk, length * log_uniform(ud[:, 10], *s.sheet_chunk_size_factor),
                          length)  # fmt: skip
        ratio = log_uniform(ua[:, 0], *s.sheet_lw_ratio)
        return length, length / ratio, chunk

    def _outline(self, code: np.ndarray, ub: np.ndarray, uc: np.ndarray, u3: np.ndarray,
                 u2: np.ndarray, length: np.ndarray, width: np.ndarray, theta: np.ndarray
                 ) -> np.ndarray:  # fmt: skip
        """Outlines (n, NV, 2), counter-clockwise about the sheet's centre: radial (always
        simple), a unit shape scaled to L x W and turned by theta. ``u3``: a polygon's
        corner count, whether a torn notch and where; ``u2``: a polygon's corner phase and a
        notch's depth. A polygon's corners start at a random phase (a square is a rhombus,
        a rectangle or between, not always a rhombus); every outline but a hexagon's is
        then scaled to span exactly L along its length and W across (L is the longest
        dimension the size laws count); a hexagon keeps its proportions (L corner to corner,
        ``W`` sqrt 3 / 2 flat to flat: L / W 1 is a regular hexagon)."""
        s = self.s
        j = s.sheet_edge_jitter
        u_k, u_notch, u_pos = u3[:, 0], u3[:, 1], u3[:, 2]
        base = 2.0 * math.pi * (np.arange(NV) + 0.5) / NV
        # (irregular vertices keep within 0.3 of their spacing of their place: always simple)
        ang = base[None, :] + np.where((code == 1)[:, None], 0.6 * (uc - 0.5), 0.0) * (
            2.0 * math.pi / NV)
        rad = 1.0 + np.where((code == 1)[:, None], j, 0.25 * j) * (2.0 * ub - 1.0)
        # a torn notch: one vertex pulled in by the notch's depth, its neighbours by half that
        notch = (code == 1) & (u_notch < s.sheet_tear_fraction)
        if np.any(notch):
            rows = np.flatnonzero(notch)
            jn = np.minimum((u_pos[rows] * NV).astype(np.int64), NV - 1)
            depth = s.sheet_tear_depth[0] + u2[rows, 1] * (s.sheet_tear_depth[1]
                                                           - s.sheet_tear_depth[0])  # fmt: skip
            rad[rows, jn] *= 1.0 - depth
            rad[rows, (jn + 1) % NV] *= 1.0 - 0.5 * depth
            rad[rows, (jn - 1) % NV] *= 1.0 - 0.5 * depth
        uv = np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=-1)
        # polygons and hexagons: k corners, each edge subdivided so the NV vertices hold them
        lo, hi = s.sheet_polygon_vertices
        kk = np.where(code == 3, 6, np.minimum(lo + (u_k * (hi - lo + 1)).astype(np.int64), hi))
        for k in np.unique(kk[(code == 0) | (code == 3)]):
            rows = np.flatnonzero(((code == 0) | (code == 3)) & (kk == k))
            k = int(k)
            hexa = (code[rows] == 3)[:, None]
            jit = np.where(hexa, 0.2 * j, j)
            phase = np.where(hexa, 0.0, u2[rows, :1] + 0.5 * (uc[rows, :k] - 0.5))
            phi = 2.0 * math.pi * (np.arange(k)[None, :] + phase) / k
            r = 1.0 + jit * (2.0 * ub[rows, :k] - 1.0)
            corner = np.stack([r * np.cos(phi), r * np.sin(phi)], axis=-1)
            cnt = np.array([NV // k + (q < NV % k) for q in range(k)])
            edge = np.repeat(np.arange(k), cnt)
            frac = np.concatenate([np.arange(c) / c for c in cnt])
            a, b = corner[:, edge], corner[:, (edge + 1) % k]
            uv[rows] = a + frac[None, :, None] * (b - a)
        # spans of exactly 2 x 2 (a hexagon: 2 corner to corner, its own proportions across)
        span = 0.5 * np.ptp(uv, axis=1)
        span[:, 1] = np.where(code == 3, span[:, 0], span[:, 1])
        uv = uv / np.maximum(span, 1e-12)[:, None, :]
        xy = uv * np.stack([0.5 * length, 0.5 * width], axis=-1)[:, None, :]
        c, sn = np.cos(theta)[:, None], np.sin(theta)[:, None]
        return np.stack([c * xy[..., 0] - sn * xy[..., 1], sn * xy[..., 0] + c * xy[..., 1]], -1)

    def _layers(self, length: np.ndarray, width: np.ndarray, u1: np.ndarray, u2: np.ndarray
                ) -> np.ndarray:  # fmt: skip
        """Integer layer counts (float array) by the spec's layer model."""
        s = self.s
        if s.sheet_layer_model == "delaminated":
            q = s.sheet_multilayer_ratio
            tail = 2.0 + (np.floor(np.log(u2) / math.log(q)) if q > 0.0 else 0.0)
            nl = np.where(u1 < s.sheet_monolayer_fraction, 1.0, tail)
        elif s.sheet_layer_model == "equipartition":
            lw = length * width / (s.sheet_dml_nm * _NM) ** 2
            nl = np.round(lw ** (1.0 / s.sheet_area_exponent)
                          * np.exp(s.sheet_layers_sigma * P.norm_ppf(u1)))  # fmt: skip
        else:
            t = log_uniform(u1, *s.sheet_thickness_nm) * _NM
            nl = np.round(t / self.t_layer)
        return np.clip(nl, 1.0, float(s.sheet_layers_max))

    # --- children of sheets, in expectation (the field) -----------------------------------

    def _expected_children(self, prm: dict[str, np.ndarray], nk: int = 1
                           ) -> list[dict[str, float]]:  # fmt: skip
        """Per class (``prm`` holds ``nk`` classes' draws in equal runs), the mean residue
        per sheet (nm x m^2), and crystal and particle volume (m^3, per material,
        ``vol:<material>``) and projected area (m^2, ``area:<material>``) the sheet rules
        bring."""
        out: dict[str, np.ndarray] = {}

        def mean(v: np.ndarray) -> np.ndarray:
            return np.asarray(v, dtype=np.float64).reshape(nk, -1).mean(axis=1)

        def add(key: str, v: np.ndarray) -> None:
            out[key] = out.get(key, np.zeros(nk)) + v

        per_um = prm["per"] / _UM
        a_um2 = prm["a"] / _UM**2
        for r in self.rules:
            if r.parent != "sheet" or r.child == "wrinkle" or r.rate <= 0.0:
                continue
            ok = prm["L"] >= r.min_parent_size_um * _UM
            if r.placement == "halo":
                p_halo = 1.0 - math.exp(-r.rate * self.scale)
                reach = 0.5 * (r.offset_um[0] + r.offset_um[1]) * _UM
                area = _halo_area(prm["a"], prm["L"], prm["W"], reach)
                t = _log_uniform_moment(*r.height_nm, 1.0)
                add("hydro", mean(ok * p_halo * t * area))
                continue
            lam = r.rate * self.scale * {"along": per_um, "around": np.ones_like(per_um),
                                          "over": a_um2}[r.placement]  # fmt: skip
            cnt = mean(ok * _capped_mean(lam, r.max_per_parent))
            if r.child == "residue":
                size = self._mean_size(r, prm, 2.0, nk)
                add("hydro", cnt * _log_uniform_moment(*r.height_nm, 1.0) * size * (
                    2.0 * math.pi / 3.0) / 4.0)
                continue
            lo, hi = (v * _UM for v in r.size_um)  # crystal or particle: size_um required
            k3 = 1.0 if r.child == "crystal" else math.pi / 6.0
            k2 = 1.0 if r.child == "crystal" else math.pi / 4.0
            add(f"vol:{r.material}", cnt * k3 * _log_uniform_moment(lo, hi, 3.0))
            add(f"area:{r.material}", cnt * k2 * _log_uniform_moment(lo, hi, 2.0))
        return [{key: float(v[k]) for key, v in out.items()} for k in range(nk)]

    @staticmethod
    def _mean_size(r: SheetRule, prm: dict[str, np.ndarray], k: float, nk: int = 1
                   ) -> np.ndarray:  # fmt: skip
        """E[size^k] (m^k) of a sheet child per class: size_um log-uniform, or a fraction of
        L."""
        if r.size_um is not None:
            return np.full(nk, _log_uniform_moment(r.size_um[0] * _UM, r.size_um[1] * _UM, k))
        a, b = r.size_fraction  # type: ignore[misc]
        ef = (b ** (k + 1) - a ** (k + 1)) / ((k + 1) * (b - a)) if b > a else a**k
        return (prm["L"] ** k).reshape(nk, -1).mean(axis=1) * ef

    def _child_margin(self) -> float:
        """How far a sheet's children reach beyond its outline (m); rules at rate 0 bring
        none."""
        out = 0.0
        for r in self.rules:
            if r.parent != "sheet" or r.child == "wrinkle" or r.rate <= 0.0:
                continue
            size = 0.0
            if r.size_um is not None:
                size = r.size_um[1] * _UM
            elif r.size_fraction is not None:
                size = r.size_fraction[1] * math.exp(self.mu_l + self.sig_l * _Z_MAX)
            out = max(out, r.offset_um[1] * _UM + size)
        return out

    def _opening_bound(self) -> float:
        """The farthest a sheet is drawn to a rim: an opening's largest radius."""
        s, w = self.s, self.w
        if s.support == "continuous":
            return 0.0
        if s.support == "holey":
            return float(w.hole_r_max())
        return s.lacey_cell_um * _UM

    # --- where sheets land ---------------------------------------------------------------

    def drop_level(self, x: np.ndarray, y: np.ndarray, ring: float | np.ndarray
                   ) -> np.ndarray:  # fmt: skip
        """The drops' density factor with each ring ``ring`` times as strong (a number, or
        one per point; the particles world's ``drop_level`` at ring 1)."""
        w, s = self.w, self.s
        if s.drop_count == 0:
            return np.ones(np.shape(x))
        d = np.full(np.shape(x), float(s.outside_level))
        for k in range(s.drop_count):
            r = np.hypot(x - w.drop_x[k], y - w.drop_y[k])
            big_r, wd = float(w.drop_r[k]), float(w.drop_w[k])
            strength = s.coffee_ring_strength * ring
            fall = s.coffee_ring_falloff * wd
            inside = w._drop_base(k, r) + strength * np.exp(-0.5 * ((big_r - r) / wd) ** 2)
            out_side = (1.0 + strength) * np.exp(-0.5 * ((r - big_r) / fall) ** 2)
            d = d + np.where(r <= big_r, inside, out_side)
        return d

    def ring(self, kind: str) -> float:
        s = self.s
        e = s.sheet_cluster_ring_enrichment if kind == "cluster" else 1.0
        return s.sheet_coffee_ring_scale * e

    def factor(self, x: np.ndarray, y: np.ndarray, kind: str, thr: np.ndarray | None = None,
               ring: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
        """The sheets' thinning factor: the particles world's F with the sheets' ring (of
        ``kind``, or per point ``ring``). With ``thr`` (the units' thinning thresholds) the
        patch factor (at most 1, the costly part) is evaluated only where the rest exceeds
        the threshold, 0 elsewhere: the same ``thr < F`` decisions."""
        from .particles_on_film import _in_box

        w = self.w
        if x.size == 0:
            return np.zeros(0)
        cf = w.cells_at(x, y)
        grad = 1.0 + cf["gx"] * (x - cf["cx"]) + cf["gy"] * (y - cf["cy"])
        rg = self.ring(kind) if ring is None else ring
        f = self.drop_level(x, y, rg) * cf["q"] * np.clip(grad, 0.0, None)
        f = f * w.bar_level(x, y, cf) * _in_box(x, y, cf)
        r = w.base._carrier.r_in
        f = np.where(x * x + y * y < r * r, f, 0.0)
        if thr is None:
            return f * w.patch_level(x, y)
        live = np.flatnonzero(thr < f)
        out = np.zeros(x.size)
        out[live] = f[live] * w.patch_level(x[live], y[live])
        return out

    def tile_bound(self, r: Any, x0: np.ndarray, y0: np.ndarray, t: np.ndarray) -> np.ndarray:
        """An upper bound of the particles world's F over square tiles (corner x0, y0, side
        t): ``_Render._bound`` (follow "all"), its corner lookups in one ``cells_at``."""
        w = self.w
        x1, y1 = x0 + t, y0 + t
        d = w._drop_bound(x0, y0, x1, y1)
        qmax = np.full(x0.size, w._q_max())
        small = np.flatnonzero((x1 - x0) <= r._pitch())
        if small.size:
            cx = np.concatenate([x0[small], x1[small], x0[small], x1[small]])
            cy = np.concatenate([y0[small], y0[small], y1[small], y1[small]])
            cf = w.cells_at(cx, cy)
            qmax[small] = (cf["q"] * cf["gmax"]).reshape(4, small.size).max(axis=0) * w.bar_max
        return d * qmax

    def density_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Sheets per m^2 at world points, before the support decides."""
        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        y = np.atleast_1d(np.asarray(y, dtype=np.float64))
        return self.rate_sheets * self.factor(x, y, "single")

    def outcomes(self, radius: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Of the sheets of typical radius landing over an opening, in expectation: the share
        that rests where it landed (it reaches the support) and the share drawn to a rim."""
        _, d_all, d_rim = self.w.hole_stats()
        radius = np.asarray(radius, dtype=np.float64)
        if d_all.size == 0:
            return np.zeros(radius.shape), np.zeros(radius.shape)
        n = float(d_all.size)
        held = np.searchsorted(d_all, radius, side="right") / n
        rim = (d_rim.size - np.searchsorted(d_rim, radius, side="right")) / n
        return held, self.s.sheet_bridge_fraction * rim

    def availability(self, radius: np.ndarray) -> np.ndarray:
        share, _, _ = self.w.hole_stats()
        held, rim = self.outcomes(radius)
        return (1.0 - share) + share * (held + rim)


# ---------------------------------------------------------------------------------------------
# one view
# ---------------------------------------------------------------------------------------------


@dataclass
class _Piece:
    """Polygons of sheets: their sheet (row of the view's table), vertices, layers, kind
    (0 outline, 1 a fold's flap, 2 a terrace's top) and fold index."""

    sheet: np.ndarray
    verts: np.ndarray
    layers: np.ndarray
    kind: int
    fold: np.ndarray


@dataclass
class _Parents:
    """Lines children hang from: kind, polylines (n, k, 2), their sheet, hash, size, height
    scale, instance id, generation."""

    kind: str
    verts: np.ndarray
    sheet: np.ndarray
    h: np.ndarray
    size: np.ndarray
    hscale: np.ndarray
    ids: np.ndarray
    gen: int
    #: Sheet parents: their frame (x, y, half length, half width, angle) for "over".
    frame: tuple[np.ndarray, ...] | None = None


@dataclass
class Out:
    """What a view's sheets hand the world's composition: layer amounts per pixel and the
    instances (weights not yet times the open share), in hierarchy order."""

    amounts: dict[str, np.ndarray]
    instances: list[Instance]
    parent_of: dict[int, int]


class _View(_RenderBase):
    """The sheets of one view (``render``)."""

    def __init__(self, r: Any) -> None:
        self.r = r
        self.w = r.w
        self.s = r.s
        self.m: SheetModel = r.w.sheets
        self.g = r.g
        self.p = r.p
        self.shape = r.shape
        self.npix = r.npix
        self.bounds = r.bounds
        #: _RenderBase's state (lines are this view's own; instances are made in ``Out``)
        self.instances: list[Instance] = []
        self.parent_of: dict[int, int] = {}
        self.lines: list[_LineBatch] = []
        self.n_lines = 0
        self.deferred = []
        self.amt = np.zeros(self.npix)
        self.parts: list[tuple[np.ndarray, np.ndarray]] = []
        self.pieces: list[_Piece] = []
        self.line_info: dict[int, dict[str, Any]] = {}
        self.labels: list[tuple[int, int, str, dict[str, Any], np.ndarray, np.ndarray,
                                dict[str, np.ndarray] | None, int]] = []  # fmt: skip

    # ----- driver ---------------------------------------------------------------------------

    def run(self) -> Out:
        r, m = self.r, self.m
        _, self.hol_px = r._open_maps()
        kinds = [(kind, table, rate) for kind, table, rate in (
            ("single", m.single, m.rate_single), ("cluster", m.cluster, m.rate_cluster))
            if rate > 0.0]  # fmt: skip
        self.kinds = kinds
        self.rects: dict[tuple[str, int], tuple[int, ...]] = {}
        self.near = None
        decided = self._decide(kinds)
        field = [(kind, decided[kind][1]) for kind, _, _ in kinds]
        self.caps = {kind: decided[kind][0] for kind, _, _ in kinds}
        plans = [(kind, table, rate, self._tiles(kind, table, sorted(decided[kind][0])))
                 for kind, table, rate in kinds]  # fmt: skip
        # one bound pass over every kind's tiles (the bound is the tile's alone)
        sizes = [t[0].size for *_, t in plans]
        if sum(sizes):
            cat = [np.concatenate([t[q] for *_, t in plans]) for q in (0, 1, 3)]
            bounds = np.split(m.tile_bound(r, cat[0] * cat[2], cat[1] * cat[2], cat[2]),
                              np.cumsum(sizes)[:-1])  # fmt: skip
        else:
            bounds = [np.zeros(0) for _ in plans]
        self.s_pieces = np.zeros(self.npix)
        self.field_mass = np.zeros(self.npix)
        self.field_cover = np.zeros(self.npix)
        sh = self._assemble(self._units(plans, bounds))
        if sh is not None:
            self.sh = sh
            self._boxes(sh)
            self._polygons(sh)
            self._sheet_children(sh)
            self._deposit()
        self._field(field)
        if sh is not None:
            self._sheet_labels(sh)
        else:
            self._crowds(None)
        amounts = {self.m.phase: self.amt} if np.any(self.amt > 0.0) else {}
        return Out(amounts, self.instances_out(), self.parent_of)

    # ----- units: sheets and clusters --------------------------------------------------------

    def _view_factor(self, kind: str) -> float:
        """The sheets' deposit factor (of ``kind``'s ring) over the view: its mean over an
        8 x 8 sample of pixel centres (the particles world's ``f_view``; the factor without
        the drops once, each kind's drops on it)."""
        m = self.m
        if not hasattr(self, "_vf"):
            g = self.g
            c = (np.arange(8) + 0.5) * (g.nx / 8)
            rr = (np.arange(8) + 0.5) * (g.ny / 8)
            x, y = g.pixel_to_world(c[None, :], rr[:, None])
            x, y = (np.asarray(np.broadcast_to(a, (8, 8)), dtype=np.float64).ravel()
                    for a in (x, y))  # fmt: skip
            d0 = m.drop_level(x, y, 1.0)
            f0 = m.factor(x, y, "single", ring=np.ones(x.size))
            self._vf = (x, y, np.where(d0 > 0.0, f0 / np.where(d0 > 0.0, d0, 1.0), 0.0))
        x, y, rest = self._vf
        return float(np.mean(rest * m.drop_level(x, y, m.ring(kind))))

    def _decide(self, kinds: list[tuple[str, Any, float]]
                ) -> dict[str, tuple[dict[int, int], list[int]]]:  # fmt: skip
        """Per kind, the classes drawn sheet by sheet with the most detail each may take (2
        with features, 1 outlines, 0 boxes), and the classes left to the field: on the
        sheets the view expects at its own deposit density (``_view_factor``; a cluster
        counts its sheets), the largest classes first, within ``_SMALL_BUDGET`` and
        ``_COST_BUDGET`` (per 512^2 view, in proportion to its pixels). A view in a dense
        drop draws its smaller sheets with less detail, or as the field, so its cost stays
        bounded; views elsewhere draw every sheet of two pixels and more as itself. (As in
        the particles world, the decision is the view's: overlapping views of different
        densities may draw a class at different levels of detail, never different sheets.)"""
        m = self.m
        x0, y0, x1, y1 = self.bounds
        vw, vh = x1 - x0, y1 - y0
        scale = self.npix / 512.0**2
        out: dict[str, tuple[dict[int, int], list[int]]] = {kind: ({}, []) for kind, _, _ in kinds}
        rest = []
        for kind, table, rate in kinds:
            per = rate * (m.mean_n if kind == "cluster" else 1.0) * self._view_factor(kind)
            for k in np.flatnonzero(table.p > 0.0).tolist():
                lk = float(m.l_mid[k])
                n = per * float(table.p[k]) * (vw + lk) * (vh + lk)
                tier = (2 if lk >= _FEATURE_PX * self.p else 1 if lk >= _POLY_PX * self.p
                        else 0 if lk >= _FIELD_PX * self.p else -1)  # fmt: skip
                win = (lk / self.p + 2.0) ** 2
                cost = [n * (_COST_SHEET[q] + _COST_PX[q] * win) for q in range(3)]
                rest.append((-lk, kind, k, n, tier, cost))
        rest.sort(key=lambda r_: r_[:3])
        small = sum(r_[3] for r_ in rest if r_[4] < 0)
        budget = _COST_BUDGET * scale
        # every class at its least detail (boxes; outlines from _FEATURE_PX), the smallest
        # to the field while that costs more than the budget; then, the largest first, as
        # much detail as the budget allows
        least = [min(max(r_[4], 0), 1) for r_ in rest]
        drawn = [j for j, r_ in enumerate(rest)
                 if r_[4] >= 0 or small <= _SMALL_BUDGET * scale]  # fmt: skip
        spent = sum(rest[j][5][least[j]] for j in drawn)
        while drawn and spent > budget and -rest[drawn[-1]][0] < _ALWAYS_PX * self.p:
            j = drawn.pop()
            spent -= rest[j][5][least[j]]
        tiers = {j: least[j] for j in drawn}
        for j in drawn:
            cost, lo = rest[j][5], least[j]
            for t in range(max(rest[j][4], 0), lo, -1):
                if spent - cost[lo] + cost[t] <= budget:
                    spent += cost[t] - cost[lo]
                    tiers[j] = t
                    break
        for j, (_, kind, k, *_r) in enumerate(rest):
            if j in tiers:
                out[kind][0][k] = tiers[j]
            else:
                out[kind][1].append(k)
        return out

    def _tiles(self, kind: str, table: Any, classes: list[int]) -> tuple[np.ndarray, ...]:
        """The tiles the given classes' units may reach the view from: (tx, ty, class,
        side). Keeps each class's rectangle of tiles (``self.rects``)."""
        txl, tyl, kl, tl = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)], [
            np.zeros(0, np.int64)], [np.zeros(0)]
        for k in classes:
            t = float(table.tile[k])
            b = self.g.world_bounds(float(table.r_hi[k]))
            self.rects[(kind, k)] = tuple(math.floor(v / t) for v in b)
            tx, ty = tiles_overlapping(b, t)
            txl.append(tx)
            tyl.append(ty)
            kl.append(np.full(tx.size, k, dtype=np.int64))
            tl.append(np.full(tx.size, t))
        return tuple(np.concatenate(a) for a in (txl, tyl, kl, tl))

    def _units(self, plans: list[tuple[Any, ...]], bounds: list[np.ndarray]
               ) -> list[dict[str, Any]]:  # fmt: skip
        """Per kind, Poisson units of its tiles' classes round the view (``bounds`` the
        particles world's F bound over each tile), thinned by the sheets' deposit factor
        (one pass for every kind); those beyond their class's reach of the view go before
        anything else."""
        from .particles_on_film import _truncated_by_class

        m = self.m
        cand = []
        for (kind, table, rate, tiles), bound in zip(plans, bounds, strict=True):
            drawn = self._candidates(kind, table, rate, tiles, bound)
            if drawn is None:
                continue
            x, y, h, u, kt, thr, _ = drawn
            sel = self.r._cull(x, y, table.r_hi[kt])
            cand.append((kind, table, x[sel], y[sel], h[sel], u[sel], kt[sel], thr[sel],
                         np.full(int(sel.sum()), m.ring(kind))))
        out = [{"kind": kind, "n": 0} for kind, *_ in plans]
        if not cand:
            return out
        x, y, thr, ring = (np.concatenate([c[q] for c in cand]) for q in (2, 3, 7, 8))
        keep = np.split(thr < m.factor(x, y, "single", thr, ring),
                        np.cumsum([c[2].size for c in cand])[:-1])  # fmt: skip
        for (kind, table, x, y, h, u, k, _, _), kp in zip(cand, keep, strict=True):
            out[[pl[0] for pl in plans].index(kind)] = {
                "kind": kind, "n": int(kp.sum()), "x": x[kp], "y": y[kp], "h": h[kp], "k": k[kp],
                "z": _truncated_by_class(u[kp, 3], k[kp], table)}
        return out

    def _candidates(self, kind: str, table: Any, rate: float, tiles: tuple[np.ndarray, ...],
                    bound: np.ndarray) -> tuple[np.ndarray, ...] | None:  # fmt: skip
        """A kind's Poisson units of the given tiles (``bound`` the particles world's F bound
        over each), before the sheets' deposit factor thins them: their place, hash,
        uniforms, class, thinning threshold and tile (None when there are none). The units
        of a tile are the world's: the same in every view that draws them."""
        tx, ty, kk, tt = tiles
        if tx.size == 0:
            return None
        key = self.w.key("sheet" if kind == "single" else "sheet_cluster")
        bound = bound * max(1.0, self.m.ring(kind))
        lam = rate * table.p[kk] * tt * tt * bound
        cnt = P.poisson_draw(uniform_cols(hash_ints(key, tx, ty, kk), 1)[:, 0], lam)
        tot = int(cnt.sum())
        if tot == 0:
            return None
        tile = np.repeat(np.arange(tx.size), cnt)
        slot = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        h = _child_hash(hash_ints(key ^ 0x7E57ED, tx, ty, kk)[tile], slot)
        u = uniform_cols(h, 4)
        x = (tx[tile] + u[:, 0]) * tt[tile]
        y = (ty[tile] + u[:, 1]) * tt[tile]
        return x, y, h, u, kk[tile], u[:, 2] * bound[tile], tile

    def _assemble(self, units: list[dict[str, Any]]) -> dict[str, np.ndarray] | None:
        """Every sheet of the view's units, one table: parameters (``SheetModel.params``),
        world position, its unit (single sheets are their own), whether it lies in a
        cluster, its class and level of detail, and where drying left it (one pass for every
        kind of unit); those drying leaves out of reach of the view are then culled."""
        m, s = self.m, self.s
        live = [un for un in units if un["n"]]
        if not live:
            return None
        hs, zs, chunk, unit, member, uxs, uys, uhs, ks, caps = [], [], [], [], [], [], [], [], [], []
        uks, usg = [], []
        n_units = 0
        for un in live:
            n = un["n"]
            cap_k = np.full(int(un["k"].max()) + 1, -1, dtype=np.int64)
            for k, t in self.caps[un["kind"]].items():
                if k < cap_k.size:
                    cap_k[k] = t
            if un["kind"] == "single":
                rep = np.arange(n)
                hs.append(un["h"])
                chunk.append(np.ones(n, dtype=bool))
            else:
                nc = m.cluster_count(uniform_cols(un["h"] ^ np.uint64(0xC1C), 1)[:, 0])
                rep = np.repeat(np.arange(n), nc)
                slot = np.arange(rep.size) - np.repeat(np.cumsum(nc) - nc, nc)
                hs.append(_child_hash(un["h"][rep] ^ np.uint64(0x3E3), slot))
                chunk.append(np.zeros(rep.size, dtype=bool))
            zs.append(un["z"][rep])
            ks.append(un["k"][rep])
            caps.append(cap_k[un["k"][rep]])
            unit.append(rep + n_units)
            member.append(~chunk[-1])
            uxs.append(un["x"])
            uys.append(un["y"])
            uhs.append(un["h"])
            uks.append(un["k"])
            usg.append(np.full(n, un["kind"] == "single"))
            n_units += n
        h_all, z_all, unit_all, mem, chunk_all, ux, uy, uh, k_all, cap_all = (
            np.concatenate(a_) for a_ in (hs, zs, unit, member, chunk, uxs, uys, uhs, ks, caps))
        prm = m.params(h_all, z_all, chunks=chunk_all)
        prm["dx"], prm["dy"] = np.zeros(h_all.size), np.zeros(h_all.size)
        if np.any(mem):
            # a cluster's sheets scattered about its centre
            uo = uniform_cols(h_all[mem] ^ np.uint64(0x0FF5), 2)
            off = log_uniform(uo[:, 0], *s.sheet_cluster_offset_fraction) * prm["L"][mem]
            prm["dx"][mem] = off * np.cos(2.0 * math.pi * uo[:, 1])
            prm["dy"][mem] = off * np.sin(2.0 * math.pi * uo[:, 1])
        prm["unit"], prm["member"], prm["h"], prm["k"] = unit_all, mem, h_all, k_all
        d_off = np.hypot(prm["dx"], prm["dy"])
        reach = np.zeros(n_units)
        np.maximum.at(reach, unit_all, d_off + np.sqrt(prm["a"] / math.pi))
        ext = np.zeros(n_units)
        np.maximum.at(ext, unit_all, d_off + prm["rb"] * math.sqrt(2.0))
        kept, ux, uy, rim = self._settle(ux, uy, reach, uh)
        # every unit drawn, where drying left it, with its radius and length (a single
        # sheet's L, a cluster's spread): isolation's neighbours near the view
        length = np.zeros(n_units)
        np.maximum.at(length, unit_all, np.where(mem, 2.0 * reach[unit_all], prm["L"]))
        self.near = (ux, uy, reach, length, kept, uh, np.concatenate(uks), np.concatenate(usg))
        vis = kept & self.r._cull(ux, uy, ext + m.child_margin)
        take = vis[unit_all]
        if not np.any(take):
            return None
        sh = {k: v[take] for k, v in prm.items()}
        ul = unit_all[take]
        sh["x"] = ux[ul] + sh["dx"]
        sh["y"] = uy[ul] + sh["dy"]
        sh["rim"] = rim[ul]
        sh["unit_h"] = uh[ul]
        sh["unit_x"], sh["unit_y"] = ux[ul], uy[ul]
        sh["unit_ext"] = ext[ul]
        sh["unit_r"] = reach[ul]
        # sheets resting across an opening's rim may crumple there (Lipatov 2018); a terraced
        # sheet keeps its terrace (its edge band would not hold its matter crumpled)
        u = uniform_cols(sh["h"] ^ np.uint64(0x0C8), 1)[:, 0]
        oc = (sh["rim"] & (u < s.sheet_overhang_crumple_fraction * sh["stiff"]) & ~sh["full"]
              & ~sh["terrace"])  # fmt: skip
        if np.any(oc):
            sh["crumple"] = sh["crumple"] | oc
            sh["treat"] = np.where(oc, 0, sh["treat"])
            sh["n_folds"] = np.where(oc, 0, sh["n_folds"])
            sh["a_proj"] = np.where(sh["crumple"], sh["a"] * sh["ratio_c"], sh["a"])
        lpx = sh["L"] / self.p
        own = np.where(lpx >= _FEATURE_PX, 2, np.where(lpx >= _POLY_PX, 1, 0))
        sh["tier"] = np.minimum(own, np.maximum(cap_all[take], 0))
        sh["poly"] = sh["tier"] == 2  # drawn with their features
        sh["sid"] = instance_ids(sh["h"] ^ np.uint64(0x5EE7))
        sh["cid"] = instance_ids(sh["unit_h"] ^ np.uint64(0xC1A5))
        sh["support"] = self.r._support_ids(sh["unit_x"], sh["unit_y"])
        # the instance each sheet's features hang from: itself, or its cluster
        sh["owner"] = np.where(sh["member"], sh["cid"], sh["sid"])
        # a sheet's parent: its cluster, or the support under it; a cluster's: the support
        self.parent_of.update(zip(sh["sid"].tolist(), np.where(
            sh["member"], sh["cid"], sh["support"]).tolist(), strict=True))
        cid, first = np.unique(sh["cid"][sh["member"]], return_index=True)
        sup = sh["support"][sh["member"]][first]
        self.parent_of.update({c: p_ for c, p_ in zip(cid.tolist(), sup.tolist(), strict=True)
                               if c not in self.parent_of})  # fmt: skip
        # the outline each sheet is drawn with (world), its children's: the flat outline
        # until a level of detail draws another (``_set_drawn``)
        self.drawn = [(np.arange(sh["x"].size), sh["local"] + np.stack(
            [sh["x"], sh["y"]], 1)[:, None, :])]
        self.drawn_of = np.zeros(sh["x"].size, dtype=np.int64)
        return sh

    def _settle(self, x: np.ndarray, y: np.ndarray, reach: np.ndarray, h: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
        """Where drying leaves units of radius ``reach``: (kept, x, y, partly spanning an
        opening: resting on its rim with its centre half a radius or more over it). On the
        support a unit stays; over an opening one that reaches the support
        rests across the rim, one wholly within it is drawn to the rim with
        ``sheet_bridge_fraction`` (its centre ``sheet_bridge_offset`` radii past it) or
        falls through; broken-out support keeps nothing. Always by the support's own
        geometry (``support_at``, a pure function of the world), whether or not the view
        draws the holes: views at every pixel size and extent settle a unit alike."""
        s = self.s
        n = x.size
        if s.support == "continuous" and s.square_broken_fraction <= 0.0:
            return np.ones(n, dtype=bool), x, y, np.zeros(n, dtype=bool)
        return self._settle_exact(x, y, reach, uniform_cols(h ^ np.uint64(0x5E771E5), 3))

    def _settle_exact(self, x: np.ndarray, y: np.ndarray, reach: np.ndarray, u: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
        s, m = self.s, self.m
        sup = self.w.support_at(x, y, reach, signed=False)
        over = ~sup["on"]
        depth = sup["depth"]
        held = over & np.isfinite(depth) & (reach >= depth)
        rest = over & ~held
        off = log_uniform(u[:, 1], *s.sheet_bridge_offset) * reach
        shift = np.where(np.isfinite(depth), depth, 0.0) + off
        cap = (rest & sup["rim"] & np.isfinite(depth) & (u[:, 0] < s.sheet_bridge_fraction)
               & (depth <= m.shift_open))  # fmt: skip
        lost = rest & ~cap
        x = x + np.where(cap, shift, 0.0) * sup["dx"]
        y = y + np.where(cap, shift, 0.0) * sup["dy"]
        # partly spanning: resting on a rim with half its radius or more over the opening
        rim = (held & (depth >= 0.5 * reach)) | (cap & (off < 0.5 * reach))
        return ~lost, x, y, rim

    # ----- boxes: sheets under _FEATURE_PX ----------------------------------------------------

    def _box_cover(self, x: np.ndarray, y: np.ndarray, side: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
        """Exact coverage of view-aligned squares (``_common._box_windows``) grouped by their
        window's side, so a few large boxes do not set every box's window: (row, pixel,
        covered share) of every covered in-view pixel."""
        rows_l: list[np.ndarray] = [np.zeros(0, np.int64)]
        flat_l: list[np.ndarray] = [np.zeros(0, np.int64)]
        cov_l: list[np.ndarray] = [np.zeros(0)]
        if x.size:
            k = np.ceil(np.maximum(side / self.p, 1e-12)).astype(np.int64) + 1
            for kk in np.unique(k).tolist():
                sel = np.flatnonzero(k == kk)
                step = max(1, _VEC_CELLS // (kk * kk))
                for c0 in range(0, sel.size, step):
                    part = sel[c0:c0 + step]
                    f, c, v = _box_windows(self.g, x[part], y[part], side[part])
                    rows_l.append(np.repeat(part, v.sum(axis=1)))
                    flat_l.append(f[v])
                    cov_l.append(c[v])
        return np.concatenate(rows_l), np.concatenate(flat_l), np.concatenate(cov_l)

    def _set_drawn(self, rows: np.ndarray, polys: np.ndarray) -> None:
        """Record the outline (world, closed implicitly) sheets ``rows`` are drawn with."""
        if rows.size:
            self.drawn_of[rows] = len(self.drawn)
            self.drawn.append((rows, polys))

    def _drawn_polys(self, rows: np.ndarray) -> np.ndarray:
        """The outlines sheets ``rows`` are drawn with (world, (n, k, 2), padded with their
        last vertex to one count)."""
        groups = [(g_, self.drawn[g_]) for g_ in np.unique(self.drawn_of[rows]).tolist()]
        k = max(polys.shape[1] for _, (_, polys) in groups) if groups else NV
        out = np.zeros((rows.size, k, 2))
        for g_, (grows, polys) in groups:
            sel = np.flatnonzero(self.drawn_of[rows] == g_)
            at = np.searchsorted(grows, rows[sel])
            v = polys[at]
            if v.shape[1] < k:
                v = np.concatenate([v, np.repeat(v[:, -1:], k - v.shape[1], axis=1)], axis=1)
            out[sel] = v
        return out

    def _boxes(self, sh: dict[str, np.ndarray]) -> None:
        """Sheets under ``_POLY_PX`` long (and rolled sheets under ``_FEATURE_PX``): squares of
        their projected area (a rolled sheet: its tube's) holding their exact layer mass;
        then the plain polygons."""
        self._plain(sh)
        idx = np.flatnonzero((sh["tier"] == 0) | ((sh["tier"] == 1) & sh["full"]))
        if idx.size == 0:
            return
        s = self.s
        area = sh["a_proj"][idx]
        d_full = log_uniform(uniform_cols(sh["h"][idx] ^ np.uint64(0xF011), 1)[:, 0],
                             *s.sheet_scroll_diameter_nm) * _NM  # fmt: skip
        area = np.where(sh["full"][idx], np.minimum(sh["L"][idx] * d_full, area), area)
        side = np.sqrt(area)
        rows, flat, cov = self._box_cover(sh["x"][idx], sh["y"][idx], side)
        amount = (sh["mass"][idx] / (side * side))[rows] * cov
        self.parts.append((flat, amount))
        self.box_pieces = (idx[rows], flat, np.minimum(cov, 1.0), amount)

    def _plain(self, sh: dict[str, np.ndarray]) -> None:
        """Sheets from ``_POLY_PX`` to ``_FEATURE_PX`` long (or a class the budgets keep to
        outlines): their outline (a crumpled one's shrunken projection) covered exactly,
        holding their exact layer mass, no features."""
        idx = np.flatnonzero((sh["tier"] == 1) & ~sh["full"])
        if idx.size == 0:
            return
        k = np.where(sh["crumple"][idx], np.sqrt(sh["ratio_c"][idx]), 1.0)
        centre = np.stack([sh["x"][idx], sh["y"][idx]], 1)[:, None, :]
        poly = centre + k[:, None, None] * sh["local"][idx]
        layers = sh["mass"][idx] / np.maximum(sh["a_proj"][idx], 1e-30)
        self.pieces.append(_Piece(idx, poly, layers, 0, np.zeros(idx.size, np.int64)))
        self._set_drawn(idx, poly)

    # ----- polygons: sheets from _FEATURE_PX, with their features --------------------------

    def _polygons(self, sh: dict[str, np.ndarray]) -> None:
        """Outlines, folds, wrinkles and their relations, the shrink that pays for the
        wrinkles, scrolls and curls, terraces, crumple ridges and rolled sheets."""
        s, m = self.s, self.m
        idx = np.flatnonzero(sh["poly"])
        self.feat: dict[str, Any] = {"folds": []}
        if idx.size == 0:
            return
        cx, cy = sh["x"][idx], sh["y"][idx]
        nl = sh["N"][idx]
        t = nl * m.t_layer  # the sheet's own thickness: a scroll's shell spacing
        local = sh["local"][idx].copy()
        crumple = sh["crumple"][idx]
        local = np.where(crumple[:, None, None], local * np.sqrt(sh["ratio_c"][idx])[:, None, None],
                         local)  # fmt: skip
        full = sh["full"][idx]
        ud = uniform_cols(sh["h"][idx] ^ np.uint64(0xFE47), 12)
        # --- folds (one or two, each of the part that stays) ---
        folded = (sh["treat"][idx] == 1)
        n_fold = sh["n_folds"][idx]
        flaps: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
        cur = local
        for f in range(2):
            sel = np.flatnonzero(folded & (n_fold > f))
            if sel.size == 0:
                break
            frac = s.sheet_fold_flap_fraction[0] + ud[sel, 1 + 2 * f] * (
                s.sheet_fold_flap_fraction[1] - s.sheet_fold_flap_fraction[0])
            st, fl, ends, depth, ok = _fold_once(cur[sel], ud[sel, 2 * f], frac)
            sel, st, fl, ends, depth = sel[ok], st[ok], fl[ok], ends[ok], depth[ok]
            if sel.size == 0:
                break
            new = np.repeat(cur, 2, axis=1)  # each vertex twice: the same polygon, 2x slots
            new[sel] = st
            cur = new
            flaps.append((sel, fl, ends, f))
            self.feat["folds"].append((sel, ends, depth, f))
        stay = cur
        # --- wrinkles: free ones, then their relations; the sheet pays for their film ---
        lines = self._wrinkles(idx, sh, stay, local, ud)
        # the sheet (layer mass M) shrinks by k about its centre so that M k^2 plus its
        # wrinkles' film (W k: their lengths shrink too) is M again
        mm = sh["mass"][idx]
        wsum = np.zeros(idx.size)
        if lines is not None:
            np.add.at(wsum, lines["row"], 2.0 * lines["hgt"] * lines["len"] * nl[lines["row"]])
        k = np.where(wsum > 0.0, (-wsum + np.sqrt(wsum * wsum + 4.0 * mm * mm))
                     / (2.0 * np.maximum(mm, 1e-60)), 1.0)  # fmt: skip
        k = np.where(crumple, 1.0, k)
        local = local * k[:, None, None]
        stay = stay * k[:, None, None]
        if lines is not None:
            kr = k[lines["row"]]
            anc = np.stack([cx, cy], 1)[lines["row"]]
            lines["pts"] = anc[:, None, :] + kr[:, None, None] * (lines["pts"] - anc[:, None, :])
            lines["len"] = lines["len"] * kr
        for q, (sel, fl, ends, f) in enumerate(flaps):
            flaps[q] = (sel, fl * k[sel, None, None], ends * k[sel, None, None], f)
        self.feat["folds"] = [(sel, ends * k[sel, None, None], depth * k[sel], f)
                              for sel, ends, depth, f in self.feat["folds"]]
        # --- scrolls and curls: a stretch of edge rolled, the edge retracted by its film ---
        edge = np.flatnonzero(np.isin(sh["treat"][idx], (2, 3)))
        outline = local.copy()
        # the layers at the edge (a terraced sheet's edge band holds the lower half of them)
        pc = np.where(sh["terrace"][idx], sh["n_edge"][idx], nl)
        if edge.size:
            self._edges(idx, edge, sh, outline, pc, ud)
        # --- terraces: the top half of the layers in from the edge (from the outline before
        # any edge rolled up: what the edge band lost is the scroll's) ---
        tz = np.flatnonzero(sh["terrace"][idx])
        centre = np.stack([cx, cy], axis=1)[:, None, :]
        poly_rows = np.flatnonzero(~full & ~folded)
        if poly_rows.size:
            self.pieces.append(_Piece(idx[poly_rows], outline[poly_rows] + centre[poly_rows],
                                      pc[poly_rows], 0, np.zeros(poly_rows.size, np.int64)))
            self._set_drawn(idx[poly_rows], outline[poly_rows] + centre[poly_rows])
        fr = np.flatnonzero(folded)
        if fr.size:
            self.pieces.append(_Piece(idx[fr], stay[fr] + centre[fr], nl[fr], 0,
                                      np.zeros(fr.size, np.int64)))
            self._set_drawn(idx[fr], _compact(stay[fr]) + centre[fr])
        for sel, fl, _, f in flaps:
            self.pieces.append(_Piece(idx[sel], fl + centre[sel], nl[sel], 1,
                                      np.full(sel.size, f, np.int64)))
        if tz.size:
            top = local[tz] * (1.0 - sh["tw"][idx][tz])[:, None, None]
            self.pieces.append(_Piece(idx[tz], top + centre[tz], (nl - pc)[tz], 2,
                                      np.zeros(tz.size, np.int64)))
        # --- crumple ridges and rolled sheets ---
        cr = np.flatnonzero(crumple)
        if cr.size:
            self._ridges(idx, cr, sh, local + centre, ud)
        fu = np.flatnonzero(full)
        if fu.size:
            self._rolled(idx, fu, sh, t, ud)
        if lines is not None:
            self._wrinkle_lines(lines, sh)

    def _wrinkles(self, idx: np.ndarray, sh: dict[str, np.ndarray], stay: np.ndarray,
                  local: np.ndarray, ud: np.ndarray) -> dict[str, np.ndarray] | None:  # fmt: skip
        """The free wrinkles of the polygon sheets (``sheet_wrinkle_per_um2`` x stiffness)
        and every wrinkle the rules make (of folds, of wrinkles, generation by generation),
        each inside the part of its sheet that stays, before the sheet shrinks."""
        s, m = self.s, self.m
        cx, cy = sh["x"][idx], sh["y"][idx]
        centre = np.stack([cx, cy], axis=1)
        poly_w = _compact(stay) + centre[:, None, :]  # for point tests only
        ok_sheet = ~sh["crumple"][idx] & ~sh["full"][idx]
        lam = (s.sheet_wrinkle_per_um2 * sh["a"][idx] / _UM**2 * sh["stiff"][idx]) * ok_sheet
        cap = np.clip(np.floor(sh["L"][idx] / (_WRINKLE_PX * self.p)), _MIN_WRINKLES,
                      _MAX_WRINKLES).astype(np.int64)  # fmt: skip
        cnt = np.minimum(P.poisson_draw(ud[:, 8], lam), cap)
        out: list[dict[str, np.ndarray]] = []
        if cnt.sum() > 0:
            row = np.repeat(np.arange(idx.size), cnt)
            slot = np.arange(row.size) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            hw = _child_hash(sh["h"][idx][row] ^ np.uint64(0x3121), slot)
            uw = uniform_cols(hw, 9)
            j1 = 1.0 + s.sheet_edge_jitter
            q_ = idx[row]
            frame = (sh["x"][q_], sh["y"][q_], 0.5 * j1 * sh["L"][q_], 0.5 * j1 * sh["W"][q_],
                     sh["theta"][q_])  # fmt: skip
            anc, ok = _points_inside(poly_w[row], hw, frame)
            length = log_uniform(uw[:, 0], *s.sheet_wrinkle_length_fraction) * sh["L"][idx][row]
            hgt = log_uniform(uw[:, 1], *s.sheet_wrinkle_height_nm) * _NM
            turn = np.full(row.size, math.radians(s.sheet_wrinkle_turn_deg))
            pts = _paths(anc[:, 0], anc[:, 1], 2.0 * math.pi * uw[:, 2], length, turn,
                         uw[:, 3:3 + _WRINKLE_VERTS - 2], np.ones(row.size, dtype=bool))
            pts, fit = _fit_inside(pts, anc, poly_w[row])
            keep = ok & fit
            out.append(self._wrinkle_rows(row[keep], pts[keep], hgt[keep], hw[keep], idx, sh,
                                          "", 0, 0, "", 0))
        # relations: children of folds and of wrinkles, generation by generation
        parents: list[_Parents] = []
        if self.feat["folds"]:  # every fold (first and second) one parent group
            sel = np.concatenate([f_[0] for f_ in self.feat["folds"]])
            ends = np.concatenate([f_[1] for f_ in self.feat["folds"]])
            depth = np.concatenate([f_[2] for f_ in self.feat["folds"]])
            fk = np.concatenate([np.full(f_[0].size, f_[3]) for f_ in self.feat["folds"]])
            hf = _child_hash(sh["h"][idx][sel] ^ np.uint64(0xF01D), fk)
            ln = np.hypot(*(ends[:, 1] - ends[:, 0]).T)
            parents.append(_Parents("fold", ends + centre[sel][:, None, :], sel, hf, ln,
                                    depth, instance_ids(hf), 1))  # fmt: skip
        if out and out[0]["row"].size:
            parents.append(self._as_parents(out[0], 1))
        gen = 1
        while parents and gen <= s.sheet_association_generations:
            nxt: list[_Parents] = []
            for pa in parents:
                for rule in m.rules:
                    if rule.parent != pa.kind or rule.child != "wrinkle" or rule.rate <= 0.0:
                        continue
                    kid = self._wrinkle_children(rule, pa, idx, sh, poly_w)
                    if kid is not None and kid["row"].size:
                        out.append(kid)
                        nxt.append(self._as_parents(kid, gen + 1))
            parents = nxt
            gen += 1
        # wrinkle children of sheets (rules with a sheet parent and a wrinkle child): of the
        # sheets that pay for wrinkles by shrinking (a crumpled or rolled sheet's film is in
        # its ridges or its scroll)
        ok = np.flatnonzero(ok_sheet)
        for rule in m.rules:
            if (rule.parent == "sheet" and rule.child == "wrinkle" and rule.rate > 0.0
                    and ok.size):  # fmt: skip
                closed = np.concatenate([poly_w[ok], poly_w[ok][:, :1]], axis=1)
                hs = sh["h"][idx][ok] ^ np.uint64(0x5EE75)
                j1 = 1.0 + s.sheet_edge_jitter
                q_ = idx[ok]
                frame = (sh["x"][q_], sh["y"][q_], 0.5 * j1 * sh["L"][q_],
                         0.5 * j1 * sh["W"][q_], sh["theta"][q_])  # fmt: skip
                pa = _Parents("sheet", closed, ok, hs, sh["L"][q_], np.zeros(ok.size),
                              sh["owner"][q_], 0, frame)  # fmt: skip
                kid = self._wrinkle_children(rule, pa, idx, sh, poly_w)
                if kid is not None and kid["row"].size:
                    out.append(kid)
        out = [o for o in out if o["row"].size]
        if not out:
            return None
        return {k: np.concatenate([o[k] for o in out]) for k in out[0]}

    def _wrinkle_rows(self, row: np.ndarray, pts: np.ndarray, hgt: np.ndarray, h: np.ndarray,
                      idx: np.ndarray, sh: dict[str, np.ndarray], rule: str, parent: int | Any,
                      gen: int, pkind: str, crumple: int) -> dict[str, np.ndarray]:  # fmt: skip
        _, ln = _polyline_lengths(pts)
        n = row.size
        return {"row": row, "pts": pts, "hgt": hgt, "len": ln, "h": h,
                "rule": np.full(n, rule, dtype=object), "parent": np.broadcast_to(
                    np.asarray(parent, dtype=np.int64), (n,)).copy(),
                "gen": np.full(n, gen), "pkind": np.full(n, pkind, dtype=object),
                "crumple": np.full(n, crumple)}  # fmt: skip

    def _as_parents(self, w: dict[str, np.ndarray], gen: int) -> _Parents:
        return _Parents("wrinkle", w["pts"], w["row"], w["h"], w["len"], w["hgt"],
                        instance_ids(w["h"] ^ np.uint64(0x3121D)), gen)  # fmt: skip

    def _children_at(self, rule: SheetRule, pa: _Parents, amount: np.ndarray | None = None,
                     margin: float | None = None) -> tuple[np.ndarray, ...] | None:
        """The children one rule makes of parents: (parent row, hash, anchor point (n, 2),
        heading, side, uniforms), from hashes alone (any view makes the same). ``amount``:
        per parent what the rate is per (um of line, a count, um^2 of area) instead of the
        drawn line's or polygon's (a sheet's children are counted on its flat outline at
        every level of detail, and placed on the outline it is drawn with); ``margin``:
        children anchored farther than that beyond the view are dropped (None: none are)."""
        if rule.placement == "over" and rule.max_per_parent is None:
            return self._over_at(rule, pa, amount, margin)
        key = np.uint64(self.w.key("sheet_rule:" + rule.name) & 0xFFFFFFFFFFFFFFFF)
        scale = self.m.scale
        n = pa.verts.shape[0]
        cum, length = _polyline_lengths(pa.verts)
        ok = pa.size >= rule.min_parent_size_um * _UM
        if rule.placement == "ends":
            prow = np.repeat(np.arange(n), 2)
            end = np.tile([0, 1], n)
            hp = _child_hash(pa.h[prow] ^ key, end)
            lam = np.full(prow.size, rule.rate * scale) * ok[prow]
        else:
            prow = np.arange(n)
            end = np.zeros(n, dtype=np.int64)
            hp = _child_hash(pa.h ^ key, end)
            if amount is not None:
                per = amount
            elif rule.placement == "over":
                per = np.abs(_shoelace(pa.verts[:, :-1])) / _UM**2
            else:
                per = length / _UM if rule.placement == "along" else np.ones(n)
            lam = rule.rate * scale * per * ok
        cnt = P.poisson_draw(uniform_cols(hp, 1)[:, 0], lam)
        if rule.max_per_parent is not None:
            cnt = np.minimum(cnt, rule.max_per_parent)
        if cnt.sum() == 0:
            return None
        rep = np.repeat(np.arange(prow.size), cnt)
        slot = np.arange(rep.size) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        hc = _child_hash(hp[rep], slot)
        u = uniform_cols(hc, 12)
        rows = prow[rep]
        a, ang, sgn, keep = self._children_geo(rule, pa, rows, rep, hc, u, end, cum, length)
        if margin is not None:
            keep = keep & self.r._cull(a[:, 0], a[:, 1], margin)
        return rows[keep], hc[keep], a[keep], ang[keep], sgn[keep], u[keep]

    def _over_at(self, rule: SheetRule, pa: _Parents, amount: np.ndarray | None,
                 margin: float | None) -> tuple[np.ndarray, ...] | None:
        """A rule's children over its parents' areas: Poisson points at the rule's density in
        square cells of each parent's own frame (``pa.frame``: centre, half length, half
        width, angle), about ``_OVER_PER_CELL`` to a cell, those inside the parent's outline
        kept (the density scaled so the expected count is the rate times ``amount``, or the
        outline's area). The cells, counts and points are the parent's alone (any view makes
        the same), and with ``margin`` only the cells within it of the view are made: a
        large sheet's thousands of grains cost what the view shows of them."""
        key = np.uint64(self.w.key("sheet_rule:" + rule.name) & 0xFFFFFFFFFFFFFFFF)
        cx, cy, hl, hw, th = (np.asarray(f, dtype=np.float64) for f in pa.frame)  # type: ignore[union-attr]
        poly = pa.verts[:, :-1]
        a_draw = np.abs(_shoelace(poly))
        amt = a_draw / _UM**2 if amount is None else amount
        ok = (pa.size >= rule.min_parent_size_um * _UM) & (a_draw > 0.0)
        dens = np.where(ok, rule.rate * self.m.scale * amt / np.maximum(a_draw, 1e-60), 0.0)
        live = np.flatnonzero(dens > 0.0)
        if live.size == 0:
            return None
        hl, hw = np.maximum(hl, 1e-12), np.maximum(hw, 1e-12)
        side = np.minimum(np.sqrt(_OVER_PER_CELL / np.maximum(dens, 1e-300)),
                          2.0 * np.maximum(hl, hw))  # fmt: skip
        na = np.ceil(2.0 * hl / side).astype(np.int64)
        nb = np.ceil(2.0 * hw / side).astype(np.int64)
        a0 = np.zeros(na.size, np.int64)
        b0 = np.zeros(na.size, np.int64)
        a1, b1 = na - 1, nb - 1
        if margin is not None:
            # the view's box (with the margin) in each parent's frame: the cells it meets
            x0, y0, x1, y1 = self.bounds
            xs = np.array([x0 - margin, x1 + margin, x1 + margin, x0 - margin])
            ys = np.array([y0 - margin, y0 - margin, y1 + margin, y1 + margin])
            c, s_ = np.cos(th)[:, None], np.sin(th)[:, None]
            pa_ = (xs[None, :] - cx[:, None]) * c + (ys[None, :] - cy[:, None]) * s_
            pb_ = -(xs[None, :] - cx[:, None]) * s_ + (ys[None, :] - cy[:, None]) * c
            a0 = np.maximum(a0, np.floor((pa_.min(axis=1) + hl) / side).astype(np.int64))
            a1 = np.minimum(a1, np.floor((pa_.max(axis=1) + hl) / side).astype(np.int64))
            b0 = np.maximum(b0, np.floor((pb_.min(axis=1) + hw) / side).astype(np.int64))
            b1 = np.minimum(b1, np.floor((pb_.max(axis=1) + hw) / side).astype(np.int64))
        ka, kb = np.maximum(a1 - a0 + 1, 0), np.maximum(b1 - b0 + 1, 0)
        ncell = np.where(dens > 0.0, ka * kb, 0)
        if ncell.sum() == 0:
            return None
        prow = np.repeat(np.arange(ncell.size), ncell)
        q = np.arange(prow.size) - np.repeat(np.cumsum(ncell) - ncell, ncell)
        ia = a0[prow] + q // np.maximum(kb[prow], 1)
        ib = b0[prow] + q % np.maximum(kb[prow], 1)
        hcell = _child_hash(pa.h[prow] ^ key, ia * (1 << 31) + ib)
        cnt = P.poisson_draw(uniform_cols(hcell, 1)[:, 0], dens[prow] * side[prow] ** 2)
        if cnt.sum() == 0:
            return None
        rep = np.repeat(np.arange(prow.size), cnt)
        slot = np.arange(rep.size) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        hc = _child_hash(hcell[rep], slot)
        u = uniform_cols(hc, 12)
        rows = prow[rep]
        pa_c = -hl[rows] + (ia[rep] + u[:, 10]) * side[rows]
        pb_c = -hw[rows] + (ib[rep] + u[:, 11]) * side[rows]
        c, s_ = np.cos(th[rows]), np.sin(th[rows])
        a = np.stack([cx[rows] + c * pa_c - s_ * pb_c, cy[rows] + s_ * pa_c + c * pb_c], 1)
        keep = _inside(poly[rows], a[:, 0:1], a[:, 1:2])[:, 0]
        if margin is not None:
            keep &= self.r._cull(a[:, 0], a[:, 1], margin)
        ang = 2.0 * math.pi * u[:, 0]
        side_k = _RULE_SIDES[rule.parent][rule.side]
        sgn = (np.where(u[:, 1] < rule.first_side_fraction, 1.0, -1.0) if side_k == 0
               else np.full(rows.size, float(side_k)))  # fmt: skip
        return rows[keep], hc[keep], a[keep], ang[keep], sgn[keep], u[keep]

    def _children_geo(self, rule: SheetRule, pa: _Parents, rows: np.ndarray, rep: np.ndarray,
                      hc: np.ndarray, u: np.ndarray, end: np.ndarray, cum: np.ndarray,
                      length: np.ndarray) -> tuple[np.ndarray, ...]:  # fmt: skip
        """Where children lie (anchor, heading, side) from their uniforms, and whether one
        was placed ("over": a point inside the sheet was found)."""
        v = pa.verts[rows]
        placed = np.ones(rows.size, dtype=bool)
        if rule.placement == "ends":
            e = end[rep]
            a = np.where(e[:, None] == 0, v[:, 0], v[:, -1])
            b = np.where(e[:, None] == 0, v[:, 1], v[:, -2])
            tan = a - b  # outward from the end
        elif rule.placement == "over":
            a, placed = _points_inside(v[:, :-1], hc, tuple(f[rows] for f in pa.frame))
            tan = np.stack([np.cos(2 * math.pi * u[:, 0]), np.sin(2 * math.pi * u[:, 0])], 1)
        else:
            sa = u[:, 0] * length[rows]
            a = _polyline_at(v, cum[rows], sa)
            seg = np.clip(np.sum(cum[rows][:, 1:-1] <= sa[:, None], axis=1), 0, v.shape[1] - 2)
            rr = np.arange(rows.size)
            tan = v[rr, seg + 1] - v[rr, seg]
        tl = np.maximum(np.hypot(tan[:, 0], tan[:, 1]), 1e-30)
        tan = tan / tl[:, None]
        side = _RULE_SIDES[rule.parent][rule.side]
        sgn = np.where(u[:, 1] < rule.first_side_fraction, 1.0, -1.0) if side == 0 else np.full(
            rows.size, float(side))
        nrm = np.stack([-tan[:, 1], tan[:, 0]], axis=1)
        turn = sgn.copy()
        if rule.placement == "ends":
            # the way out of a start end runs against the parent: its sides (named along the
            # parent) are mirrored, and so is the turn toward them
            flip = np.where(end[rep] == 0, -1.0, 1.0)
            nrm = nrm * flip[:, None]
            turn = turn * flip
        lo, hi = rule.offset_um
        off = (lo + u[:, 2] * (hi - lo)) * _UM
        if rule.placement != "over":
            a = a + (sgn * off)[:, None] * nrm
        ang = np.arctan2(tan[:, 1], tan[:, 0]) + turn * np.radians(
            rule.angle_deg + rule.angle_spread_deg * (2.0 * u[:, 3] - 1.0))
        return a, ang, sgn, placed

    def _child_size(self, rule: SheetRule, size: np.ndarray, u: np.ndarray) -> np.ndarray | None:
        if rule.size_um is not None:
            return log_uniform(u, *rule.size_um) * _UM
        if rule.size_fraction is not None:
            lo, hi = rule.size_fraction
            return (lo + u * (hi - lo)) * size
        return None

    def _wrinkle_children(self, rule: SheetRule, pa: _Parents, idx: np.ndarray,
                          sh: dict[str, np.ndarray], poly_w: np.ndarray
                          ) -> dict[str, np.ndarray] | None:  # fmt: skip
        s = self.s
        got = self._children_at(rule, pa)
        if got is None:
            return None
        rows, hc, a, ang, _, u = got
        srow = pa.sheet[rows]
        length = self._child_size(rule, pa.size[rows], u[:, 4])
        if length is None:
            length = log_uniform(u[:, 4], *s.sheet_wrinkle_length_fraction) * sh["L"][idx][srow]
        if rule.height_nm is not None:
            hgt = log_uniform(u[:, 5], *rule.height_nm) * _NM
        elif rule.height_fraction is not None:
            lo, hi = rule.height_fraction
            hgt = (lo + u[:, 5] * (hi - lo)) * pa.hscale[rows]
            hgt = np.maximum(hgt, 1e-10)
        else:
            hgt = log_uniform(u[:, 5], *s.sheet_wrinkle_height_nm) * _NM
        turn = math.radians(s.sheet_wrinkle_turn_deg if rule.turn_deg is None else rule.turn_deg)
        centred = np.full(rows.size, rule.anchor == "centre")
        if rule.anchor == "start":
            # a wrinkle starting on its parent's end or the sheet's edge (on the outline the
            # inside test judges) starts a hair along its way, into the sheet
            a = a + (1e-3 * length)[:, None] * np.stack([np.cos(ang), np.sin(ang)], axis=1)
        pts = _paths(a[:, 0], a[:, 1], ang, length, np.full(rows.size, turn),
                     u[:, 6:6 + _WRINKLE_VERTS - 2], centred)
        inside = _inside(poly_w[srow], a[:, 0:1], a[:, 1:2])[:, 0]
        pts, fit = _fit_inside(pts, a, poly_w[srow])
        keep = inside & fit
        return self._wrinkle_rows(srow[keep], pts[keep], hgt[keep], hc[keep], idx, sh, rule.name,
                                  pa.ids[rows][keep], pa.gen, pa.kind, 0)

    def _edges(self, idx: np.ndarray, edge: np.ndarray, sh: dict[str, np.ndarray],
               outline: np.ndarray, layers: np.ndarray, ud: np.ndarray) -> None:  # fmt: skip
        """Scrolled and curled stretches of edge: the stretch's vertices move in by the film
        the scroll (curl) holds, its line carries exactly the area they leave, of the
        ``layers`` at the edge (shells that thick)."""
        s, m = self.s, self.m
        n = edge.size
        t = layers * m.t_layer
        scroll = sh["treat"][idx][edge] == 2
        start = np.minimum((ud[edge, 4] * NV).astype(np.int64), NV - 1)
        frac = log_uniform(ud[edge, 5], *s.sheet_scroll_edge_fraction)
        run = np.clip(np.round(frac * NV).astype(np.int64), 2, NV - 2)
        d = np.where(scroll, log_uniform(ud[edge, 6], *s.sheet_scroll_diameter_nm),
                     log_uniform(ud[edge, 6], *s.sheet_curl_diameter_nm)) * _NM
        tt = t[edge]
        d = np.maximum(d, 2.2 * tt)
        lo_t, hi_t = s.sheet_scroll_turns
        turns = np.minimum(lo_t + (ud[edge, 7] * (hi_t - lo_t + 1)).astype(np.int64), hi_t)
        turns = np.where(scroll, np.maximum(1, np.minimum(turns, np.floor(d / (2.0 * tt)))), 1)
        r_k = 0.5 * d[:, None] - (np.arange(int(turns.max()))[None, :] + 0.5) * tt[:, None]
        rolled = np.where(scroll, 2.0 * math.pi * np.sum(np.where(
            np.arange(int(turns.max()))[None, :] < turns[:, None], r_k, 0.0), axis=1),
            0.5 * math.pi * d)
        w_min = sh["W"][idx][edge]
        rolled = np.minimum(rolled, 0.25 * w_min)
        v = outline[edge]
        nrm = _vertex_normals(v)
        j = (start[:, None] + np.arange(NV)[None, :]) % NV
        in_run = np.arange(NV)[None, :] < run[:, None]
        mask = np.zeros((n, NV), dtype=bool)
        np.put_along_axis(mask, j, in_run, axis=1)
        a0 = _shoelace(v)
        v2 = v + (rolled[:, None] * mask)[..., None] * nrm  # in toward the sheet
        da = a0 - _shoelace(v2)
        outline[edge] = v2
        # the stretch's line: its retracted vertices in order (a scroll's axis d / 2 further in)
        order = np.take_along_axis(v2, j[..., None], axis=1)
        on = np.take_along_axis(nrm, j[..., None], axis=1)
        kmax = int(run.max())
        last = np.minimum(np.arange(kmax)[None, :], run[:, None] - 1)
        pts = np.take_along_axis(order, last[..., None], axis=1)
        pn = np.take_along_axis(on, last[..., None], axis=1)
        pts = pts + np.where(scroll[:, None, None], 0.5 * d[:, None, None] * pn, 0.0)
        centre = np.stack([sh["x"][idx][edge], sh["y"][idx][edge]], 1)[:, None, :]
        pts = pts + centre
        _, ln = _polyline_lengths(pts)
        ok = (da > 0.0) & (ln > 0.0)
        nl = layers[edge]
        mu = np.where(ok, nl * da / np.maximum(ln, 1e-30), 0.0)  # layers x m per m
        rows = np.flatnonzero(ok)
        if rows.size == 0:
            return
        sheet = idx[edge][rows]
        ids = instance_ids(sh["h"][sheet] ^ np.uint64(0x5C2011))

        def prof(i: int) -> raster.Profile:
            q = int(rows[i])
            if scroll[q]:
                return raster.scroll_profile(float(d[q]), int(turns[q]), float(tt[q]))
            return raster.curl_profile(float(d[q]), float(tt[q]), 1)

        lm = np.array([prof(i).line_mass for i in range(rows.size)])
        width = np.where(scroll[rows], d[rows], 0.5 * d[rows] + tt[rows])
        label = sh["poly"][sheet] & (ln[rows] >= _LABEL_LINE_PX * self.p)

        def meta(i: int) -> tuple[str, dict[str, Any]]:
            q = int(rows[i])
            cls = "scroll" if scroll[q] else "curled_edge"
            attrs: dict[str, Any] = {"diameter_nm": float(d[q] / _NM), "layers": int(nl[q]),
                                     "length_nm": float(ln[q] / _NM),
                                     "line_mass_layer_nm": float(mu[q] / _NM), "line": 1,
                                     "material": m.phase, "kind": "sheet_edge"}  # fmt: skip
            if scroll[q]:
                attrs["turns"] = int(turns[q])
            return cls, attrs

        self._line_batch(pts[rows], mu[rows], width, np.zeros(rows.size), mu[rows] / lm, prof,
                         False, ids, sh["owner"][sheet], label, meta)  # fmt: skip
        self.line_info.update({int(i): {"sheet": int(sq), "kind": "scroll" if sc else "curl",
                                        "len": float(L_)}
                               for i, sq, sc, L_ in zip(ids, sheet, scroll[rows], ln[rows],
                                                        strict=True)})  # fmt: skip

    def _ridges(self, idx: np.ndarray, cr: np.ndarray, sh: dict[str, np.ndarray],
                poly_w: np.ndarray, ud: np.ndarray) -> None:  # fmt: skip
        """A crumpled sheet's ridges: short standing wrinkles inside its shrunken outline
        holding the film its projection lost, as one wrinkle instance (``crumple`` 1)."""
        s = self.s
        sheet = idx[cr]
        lr = log_uniform(ud[cr, 9], *s.sheet_crumple_ridge_fraction) * sh["L"][sheet] * np.sqrt(
            sh["ratio_c"][sheet])
        a_proj = sh["a"][sheet] * sh["ratio_c"][sheet]
        cnt = np.clip(np.round(s.sheet_crumple_ridge_density * a_proj / np.maximum(
            lr * lr, 1e-30)), 3, _MAX_RIDGES)
        cnt = cnt.astype(np.int64)
        row = np.repeat(np.arange(cr.size), cnt)
        slot = np.arange(row.size) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        hr = _child_hash(sh["h"][sheet][row] ^ np.uint64(0xC2E), slot)
        ur = uniform_cols(hr, 3)
        k = (1.0 + s.sheet_edge_jitter) * np.sqrt(sh["ratio_c"][sheet][row])
        q_ = sheet[row]
        frame = (sh["x"][q_], sh["y"][q_], 0.5 * k * sh["L"][q_], 0.5 * k * sh["W"][q_],
                 sh["theta"][q_])  # fmt: skip
        anc, ok = _points_inside(poly_w[cr][row], hr, frame)
        pts = _paths(anc[:, 0], anc[:, 1], 2.0 * math.pi * ur[:, 0], lr[row],
                     np.full(row.size, math.radians(s.sheet_crumple_ridge_turn_deg)),
                     ur[:, 1:1 + _RIDGE_VERTS - 2], np.ones(row.size, dtype=bool))  # fmt: skip
        pts, fit = _fit_inside(pts, anc, poly_w[cr][row])
        keep = ok & fit
        row, pts = row[keep], pts[keep]
        _, ln = _polyline_lengths(pts)
        tot = np.zeros(cr.size)
        np.add.at(tot, row, ln)
        lost = sh["a"][sheet] * (1.0 - sh["ratio_c"][sheet])
        hgt = np.where(tot > 0.0, lost / (2.0 * np.maximum(tot, 1e-30)), 0.0)[row]
        nl = sh["N"][sheet][row]
        cid = instance_ids(sh["h"][sheet] ^ np.uint64(0xC2E1D))
        if row.size:
            self._wrinkle_batch(pts, hgt, nl, cid[row], sh["owner"][sheet][row],
                                sh["poly"][sheet][row], sheet[row], crumple=True)
        # sheets none of whose ridges fit keep the lost film on their outline
        miss = np.flatnonzero(tot == 0.0)
        if miss.size:
            self.pieces.append(_Piece(sheet[miss], poly_w[cr][miss],
                                      sh["N"][sheet][miss] / sh["ratio_c"][sheet][miss] - sh["N"][
                                          sheet][miss], 2, np.zeros(miss.size, np.int64)))

    def _rolled(self, idx: np.ndarray, fu: np.ndarray, sh: dict[str, np.ndarray],
                t: np.ndarray, ud: np.ndarray) -> None:  # fmt: skip
        """A sheet rolled whole: a scroll along its length holding all its film."""
        s, m = self.s, self.m
        sheet = idx[fu]
        d = log_uniform(uniform_cols(sh["h"][sheet] ^ np.uint64(0xF011), 1)[:, 0],
                        *s.sheet_scroll_diameter_nm) * _NM  # fmt: skip
        tt = t[fu]
        d = np.maximum(d, 2.2 * tt)
        length = sh["L"][sheet]
        rolled = sh["a"][sheet] / length  # the film's width rolled up
        turns = np.clip(np.round(rolled / (math.pi * d)), 1, np.maximum(1, np.floor(d / (2 * tt))))
        th = sh["theta"][sheet]
        dx, dy = 0.5 * length * np.cos(th), 0.5 * length * np.sin(th)
        x, y = sh["x"][sheet], sh["y"][sheet]
        pts = np.stack([np.stack([x - dx, y - dy], 1), np.stack([x + dx, y + dy], 1)], 1)
        # the outline it is drawn with: the tube's projection, L x d along its axis
        ex, ey = -0.5 * d * np.sin(th), 0.5 * d * np.cos(th)
        rect = np.stack([np.stack([x - dx - ex, y - dy - ey], 1),
                         np.stack([x + dx - ex, y + dy - ey], 1),
                         np.stack([x + dx + ex, y + dy + ey], 1),
                         np.stack([x - dx + ex, y - dy + ey], 1)], 1)  # fmt: skip
        self._set_drawn(sheet, rect)
        nl = sh["N"][sheet]
        mu = nl * rolled
        ids = sh["sid"][sheet]

        def prof(i: int) -> raster.Profile:
            return raster.scroll_profile(float(d[i]), int(turns[i]), float(tt[i]))

        lm = np.array([prof(i).line_mass for i in range(fu.size)])
        parents = np.where(sh["member"][sheet], sh["cid"][sheet], sh["support"][sheet])

        def meta(i: int) -> tuple[str, dict[str, Any]]:
            return "scroll", {"diameter_nm": float(d[i] / _NM), "turns": int(turns[i]),
                              "layers": int(nl[i]), "length_nm": float(length[i] / _NM),
                              "line_mass_layer_nm": float(mu[i] / _NM), "line": 1,
                              "material": m.phase, "kind": "rolled_sheet"}  # fmt: skip

        self._line_batch(pts, mu, d, np.zeros(fu.size), mu / lm, prof, False, ids, parents,
                         sh["poly"][sheet] & ~sh["member"][sheet], meta)  # fmt: skip
        self.line_info.update({int(i): {"sheet": int(q), "kind": "rolled", "len": float(L_)}
                               for i, q, L_ in zip(ids, sheet, length, strict=True)})

    def _wrinkle_lines(self, w: dict[str, np.ndarray], sh: dict[str, np.ndarray]) -> None:
        idx = np.flatnonzero(sh["poly"])
        sheet = idx[w["row"]]
        ids = instance_ids(w["h"] ^ np.uint64(0x3121D))
        self._wrinkle_batch(w["pts"], w["hgt"], sh["N"][sheet], ids, sh["owner"][sheet],
                            sh["poly"][sheet], sheet, crumple=False, extra=w)  # fmt: skip

    def _wrinkle_batch(self, pts: np.ndarray, hgt: np.ndarray, nl: np.ndarray, ids: np.ndarray,
                       parents: np.ndarray, label: np.ndarray, sheet: np.ndarray, crumple: bool,
                       extra: dict[str, np.ndarray] | None = None) -> None:  # fmt: skip
        """Standing wrinkles: 2 h of the sheet, times its layers, in a line of
        ``sheet_wrinkle_width_ratio`` times h (at least the films world's 3 nm)."""
        m = self.m
        mass = 2.0 * hgt * nl
        width = np.maximum(_WRINKLE_WIDTH_M, self.s.sheet_wrinkle_width_ratio * hgt)
        _, ln = _polyline_lengths(pts)
        if not crumple:
            label = label & (ln >= _LABEL_LINE_PX * self.p)

        def prof(i: int) -> raster.Profile:
            return raster.wrinkle_profile(float(hgt[i]), float(width[i]))

        def meta(i: int) -> tuple[str, dict[str, Any]]:
            attrs: dict[str, Any] = {"height_nm": float(hgt[i] / _NM), "layers": int(nl[i]),
                                     "length_nm": float(ln[i] / _NM), "line": 1,
                                     "line_mass_layer_nm": float(mass[i] / _NM),
                                     "material": m.phase, "kind": "sheet_wrinkle",
                                     "crumple": int(crumple)}  # fmt: skip
            if crumple:
                attrs["kind"] = "sheet_crumple"
            if extra is not None and extra["rule"][i]:
                attrs.update({"assoc_rule": str(extra["rule"][i]),
                              "assoc_parent": int(extra["parent"][i]),
                              "assoc_parent_kind": str(extra["pkind"][i]),
                              "assoc_generation": int(extra["gen"][i])})  # fmt: skip
            return "wrinkle", attrs

        self._line_batch(pts, mass, width, np.zeros(ids.size), nl, prof, False, ids, parents,
                         label, meta)  # fmt: skip
        for i, q in zip(ids.tolist(), sheet.tolist(), strict=True):
            self.line_info.setdefault(int(i), {"sheet": int(q), "kind": "crumple" if crumple
                                               else "wrinkle", "len": 0.0})

    # ----- children of sheets: residue, crystals, particles -----------------------------------

    def _sheet_children(self, sh: dict[str, np.ndarray]) -> None:
        """Every sheet rule with a residue, crystal or particle child, for every sheet the
        view drew: counted on the sheet's flat outline (the same expected number at every
        pixel size) and placed on the outline it is drawn with (shrunk by crumpling or
        wrinkles, a fold's part that stays, a scroll's tube, ``_drawn_polys``); a box's
        children, and children all under ``_CHILD_PX``, as their expected matter
        (``_box_children``)."""
        m = self.m
        n = sh["x"].size
        self.halo_nm = np.zeros(n)
        self.edge_kids = np.zeros(n, dtype=np.int64)
        rules = [r_ for r_ in m.rules
                 if r_.parent == "sheet" and r_.child != "wrinkle" and r_.rate > 0.0]  # fmt: skip
        if not rules:
            return
        drawn = np.flatnonzero(sh["tier"] >= 1)
        polys = self._drawn_polys(drawn) if drawn.size else np.zeros((0, NV, 2))
        frame = self._frame(drawn, polys)
        for rule in rules:
            if rule.placement == "halo":
                self._halo(rule, sh)
                continue
            # children under _CHILD_PX of sheets drawn as boxes, or of any sheet when the
            # rule's children are all under it, are their expected matter
            tiny = rule.size_um is not None and rule.size_um[1] * _UM < _CHILD_PX * self.p
            box = np.flatnonzero((sh["tier"] == 0) | tiny)
            if box.size:
                self._box_children(rule, box, sh)
            if tiny or drawn.size == 0:
                continue
            closed = np.concatenate([polys, polys[:, :1]], axis=1)
            pa = _Parents("sheet", closed, drawn, sh["h"][drawn] ^ np.uint64(0x5EE75),
                          sh["L"][drawn], np.zeros(drawn.size), sh["owner"][drawn], 0,
                          frame)  # fmt: skip
            amount = {"along": sh["per"][drawn] / _UM, "around": np.ones(drawn.size),
                      "over": sh["a"][drawn] / _UM**2}[rule.placement]  # fmt: skip
            hi = (rule.size_um[1] * _UM if rule.size_um is not None
                  else float(np.max(sh["L"][drawn])) * rule.size_fraction[1])  # type: ignore[index]
            got = self._children_at(rule, pa, amount, hi + rule.offset_um[1] * _UM)
            if got is None:
                continue
            rows, hc, a, ang, _, u = got
            rows = drawn[rows]
            size = self._child_size(rule, sh["L"][rows], u[:, 4])
            vis = self.r._cull(a[:, 0], a[:, 1], size)
            rows, hc, a, ang, u, size = rows[vis], hc[vis], a[vis], ang[vis], u[vis], size[vis]
            if rows.size == 0:
                continue
            if rule.child in ("crystal", "particle"):
                np.add.at(self.edge_kids, rows, 1)
            if rule.child == "residue":
                self._patches(rule, rows, hc, a, size, u, sh)
            else:
                self._grains(rule, rows, hc, a, size, u, sh)

    def _frame(self, rows: np.ndarray, polys: np.ndarray) -> tuple[np.ndarray, ...]:
        """The frames of sheets drawn with ``polys``: (centre x, y, half length, half width,
        angle), the half extents those of the drawn outline along the sheet's axes."""
        sh = self.sh
        cx, cy, th = sh["x"][rows], sh["y"][rows], sh["theta"][rows]
        if rows.size == 0:
            z = np.zeros(0)
            return cx, cy, z, z, th
        dx, dy = polys[..., 0] - cx[:, None], polys[..., 1] - cy[:, None]
        c, s_ = np.cos(th)[:, None], np.sin(th)[:, None]
        hl = np.abs(dx * c + dy * s_).max(axis=1)
        hw = np.abs(-dx * s_ + dy * c).max(axis=1)
        return cx, cy, np.maximum(hl, 1e-12), np.maximum(hw, 1e-12), th

    def _box_children(self, rule: SheetRule, rows: np.ndarray, sh: dict[str, np.ndarray]
                      ) -> None:  # fmt: skip
        """Children as their expected matter (residue, crystals, particles): of a sheet drawn
        as a box in the pixel of its centre; of an outlined sheet whose children are all under
        ``_CHILD_PX`` along the outline it is drawn with ("along", "around") or over a square
        of its projected area ("over"). The field's way: a box's children are sub-pixel
        grains, as are these."""
        r, m = self.r, self.m
        x, y = sh["x"][rows], sh["y"][rows]
        vis = r._cull(x, y, sh["rb"][rows] * math.sqrt(2.0) + m.child_margin)
        rows, x, y = rows[vis], x[vis], y[vis]
        if rows.size == 0:
            return
        prm = {"per": sh["per"][rows], "a": sh["a"][rows], "L": sh["L"][rows]}
        ok = prm["L"] >= rule.min_parent_size_um * _UM
        rate = {"along": prm["per"] / _UM, "around": np.ones(rows.size),
                "over": prm["a"] / _UM**2}[rule.placement]  # fmt: skip
        cnt = _capped_mean(rule.rate * m.scale * rate, rule.max_per_parent) * ok
        if rule.child == "residue":
            size2 = m._mean_size(rule, {"L": prm["L"]}, 2.0, rows.size)
            vol = cnt * _log_uniform_moment(*rule.height_nm, 1.0) * size2 / 4.0 * (
                2.0 * math.pi / 3.0)  # type: ignore[misc]
            phase, area = "hydrocarbon", np.zeros(rows.size)
        else:
            self.edge_kids[rows] += np.round(cnt).astype(np.int64)
            lo, hi = (v * _UM for v in rule.size_um)  # type: ignore[union-attr]
            cube = rule.child == "crystal"
            vol = cnt * (1.0 if cube else math.pi / 6.0) * _log_uniform_moment(lo, hi, 3.0)
            area = cnt * (1.0 if cube else math.pi / 4.0) * _log_uniform_moment(lo, hi, 2.0)
            phase = rule.material
        box = sh["tier"][rows] == 0
        flat_l, val_l, cov_l = [], [], []
        if np.any(box):
            col, row = self.g.world_to_pixel(x[box], y[box])
            j, i = np.floor(col).astype(np.int64), np.floor(row).astype(np.int64)
            inv = (j >= 0) & (j < self.g.nx) & (i >= 0) & (i < self.g.ny)
            flat_l.append((i * self.g.nx + j)[inv])
            val_l.append(vol[box][inv])
            cov_l.append(area[box][inv])
        big = np.flatnonzero(~box)
        if big.size and rule.placement in ("along", "around"):
            loop = self._drawn_polys(rows[big])
            loop = np.concatenate([loop, loop[:, :1]], axis=1)
            _, per = _polyline_lengths(loop)
            per = np.maximum(per, 1e-30)
            batch = _LineBatch(loop, vol[big] / per, np.full(big.size, 1e-12), np.zeros(big.size),
                               np.ones(big.size), lambda i: raster.ramp_profile(1e-12, 1.0), False,
                               np.zeros(big.size, np.int64), np.zeros(big.size, np.int64),
                               np.zeros(big.size, dtype=bool), lambda i: ("", {}))  # fmt: skip
            f_, mass, _, li = _deposit_lines(self.g, [batch])
            flat_l.append(f_)
            val_l.append(mass * self.p**2)
            cov_l.append(mass * self.p**2 * (area[big] / np.maximum(vol[big], 1e-300))[li])
        elif big.size:
            side = np.sqrt(sh["a_proj"][rows[big]])
            q, fl, cv = self._box_cover(x[big], y[big], side)
            share = cv / (side * side / self.p**2)[q]
            flat_l.append(fl)
            val_l.append(vol[big][q] * share)
            cov_l.append(area[big][q] * share)
        if not flat_l:
            return
        flat, val, cov = (np.concatenate(a_) for a_ in (flat_l, val_l, cov_l))
        if phase == "hydrocarbon":
            r.hydro_parts.append((flat, val / self.p**2))
        elif flat.size:
            r._add_phase(phase, flat, val)
            r.cov_sub.append((flat, cov / self.p**2))

    def _halo(self, rule: SheetRule, sh: dict[str, np.ndarray]) -> None:
        """A residue coat round a sheet: the outline it is drawn with grown by the halo's
        reach beyond its ends and its sides (scaled about its centre along its length and
        across, so an elongated sheet's tips are ``reach`` out too), a hydrocarbon mesa of
        the rule's thickness (its volume exact at every pixel size)."""
        key = np.uint64(self.w.key("sheet_rule:" + rule.name) & 0xFFFFFFFFFFFFFFFF)
        u = uniform_cols(sh["h"] ^ key, 3)
        p_halo = 1.0 - math.exp(-rule.rate * self.m.scale)
        has = (u[:, 0] < p_halo) & (sh["L"] >= rule.min_parent_size_um * _UM)
        sel = np.flatnonzero(has)
        if sel.size == 0:
            return
        lo, hi = rule.offset_um
        reach = (lo + u[sel, 1] * (hi - lo)) * _UM
        t = log_uniform(u[sel, 2], *rule.height_nm)  # nm
        poly = self._drawn_polys(sel)
        cx, cy, hl, hw, th = self._frame(sel, poly)
        c, s_ = np.cos(th)[:, None], np.sin(th)[:, None]
        dx, dy = poly[..., 0] - cx[:, None], poly[..., 1] - cy[:, None]
        pa_ = (dx * c + dy * s_) * (1.0 + reach / hl)[:, None]
        pb_ = (-dx * s_ + dy * c) * (1.0 + reach / hw)[:, None]
        grown = np.stack([cx[:, None] + pa_ * c - pb_ * s_, cy[:, None] + pa_ * s_ + pb_ * c],
                         axis=-1)  # fmt: skip
        area = np.abs(_shoelace(grown))
        self.halo_nm[sel] = t
        ids = instance_ids(sh["h"][sel] ^ np.uint64(0x4A105))
        # coats of sheets drawn with their features are their grown outlines, the others
        # squares of the grown area
        big = sh["tier"][sel] == 2
        hp = self.r.hydro_parts
        lab_rows = set(np.flatnonzero(big)[:_MAX_CHILD_INSTANCES].tolist())
        bq = np.flatnonzero(big)
        rows, flat, cov_all = self._cover_polys(grown[bq])
        if rows.size:
            hp.append((flat, t[bq][rows] * cov_all))
        order = np.argsort(rows, kind="stable")
        cuts = np.searchsorted(rows[order], np.arange(bq.size + 1))
        for b_, q in enumerate(bq.tolist()):
            if q not in lab_rows or cuts[b_ + 1] == cuts[b_]:
                continue
            o = order[cuts[b_]:cuts[b_ + 1]]
            pix, cov = flat[o], cov_all[o]
            if pix.size:
                self._child_label(int(ids[q]), int(sh["support"][sel[q]]), "residue",
                                  {"kind": "sheet_halo", "thickness_nm": float(t[q]),
                                   "reach_nm": float(reach[q] / _NM), "assoc_rule": rule.name,
                                   "assoc_parent": int(sh["owner"][sel[q]]),
                                   "assoc_parent_kind": "sheet"},
                                  pix, np.minimum(cov, 1.0),
                                  {"hydrocarbon": t[q] * cov})  # fmt: skip
        small = np.flatnonzero(~big)
        if small.size:
            side = np.sqrt(area[small])
            q, flat, cov = self._box_cover(sh["x"][sel][small], sh["y"][sel][small], side)
            hp.append((flat, t[small][q] * cov))

    def _patches(self, rule: SheetRule, rows: np.ndarray, hc: np.ndarray, a: np.ndarray,
                 size: np.ndarray, u: np.ndarray, sh: dict[str, np.ndarray]) -> None:  # fmt: skip
        """Residue patches: hydrocarbon lenses of the rule's diameter and thickness."""
        t = log_uniform(u[:, 5], *rule.height_nm)  # type: ignore[misc]
        rad = 0.5 * size
        vol = t * rad * rad * (2.0 * math.pi / 3.0)  # a mesa lens, nm x m^2
        r_px = rad / self.p
        tiny = np.flatnonzero(r_px < 1.0)
        if tiny.size:
            self.r._point_hydro(a[tiny, 0], a[tiny, 1], vol[tiny])
        rest = np.flatnonzero(r_px >= 1.0)
        if rest.size == 0:
            return
        ids = instance_ids(hc ^ np.uint64(0x9A7C))
        sup_all = np.zeros(size.size, dtype=np.int64)
        sup_all[rest] = self.r._support_ids(a[rest, 0], a[rest, 1])
        n_lab = 0
        # one pass per window side and sampling: a stamp must not depend on its pass-mates
        win = 2 * np.ceil(2.0 * r_px[rest]).astype(np.int64) + (r_px[rest] < 4.0)
        chunks = [rest[win == wk][c_:c_ + 1024] for wk in np.unique(win)
                  for c_ in range(0, int(np.sum(win == wk)), 1024)]  # fmt: skip
        for part in chunks:
            flat, amt, cov, valid, _ = _stamp_windows(self.g, a[part, 0], a[part, 1], rad[part],
                                                      "mesa", vol[part])  # fmt: skip
            self.r.hydro_parts.append((flat[valid], amt[valid]))
            for q_, k in enumerate(part):
                if r_px[k] < 3.0 or n_lab >= _MAX_CHILD_INSTANCES:
                    continue
                v = valid[q_]
                if np.any(v):
                    n_lab += 1
                    attrs = {"kind": "sheet_patch", "thickness_nm": float(t[k]),
                             "diameter_nm": float(size[k] / _NM), "assoc_rule": rule.name,
                             "assoc_parent": int(sh["owner"][rows[k]]),
                             "assoc_parent_kind": "sheet"}  # fmt: skip
                    self._child_label(int(ids[k]), int(sup_all[k]), "residue", attrs,
                                      flat[q_][v], np.minimum(cov[q_][v], 1.0),
                                      {"hydrocarbon": amt[q_][v]})  # fmt: skip

    def _grains(self, rule: SheetRule, rows: np.ndarray, hc: np.ndarray, a: np.ndarray,
                size: np.ndarray, u: np.ndarray, sh: dict[str, np.ndarray]) -> None:  # fmt: skip
        """Crystals (cubes, edge ``size``) and particles (spheres, diameter ``size``) of the
        rule's material, deposited by the particles world's own shapes."""
        r = self.r
        n = rows.size
        cube = rule.child == "crystal"
        vol = size**3 if cube else math.pi / 6.0 * size**3
        code = np.full(n, P.CUBE if cube else P.SPHERE)
        shp = P.shapes_from_volume(code, vol, np.ones(n), np.zeros((n, 2 + P.FRAGMENT_VERTICES)))
        theta = 2.0 * math.pi * u[:, 7]
        label = np.zeros(n, dtype=bool)
        order = np.argsort(-size, kind="stable")[:_MAX_CHILD_INSTANCES]
        label[order[size[order] >= 0.5 * self.p]] = True
        pieces = r._deposit_shapes(a[:, 0], a[:, 1], vol, theta, shp, None, None, None, None,
                                   label, rule.material)  # fmt: skip
        if not pieces:
            return
        ids = instance_ids(hc ^ np.uint64(0x62A1))
        keys = sorted(pieces)
        sup = r._support_ids(a[keys, 0], a[keys, 1])
        for k, sp in zip(keys, sup.tolist(), strict=True):
            pix, wt = pieces[k]
            if cube:
                cls = "salt_crystal"
                attrs: dict[str, Any] = {"edge_nm": float(size[k] / _NM), "material": rule.material,
                                         "orientation_deg": float(math.degrees(theta[k]) % 90.0)}
                par = int(sp)
            else:
                cls = "particle"
                attrs = {"diameter_nm": float(size[k] / _NM),
                         "projected_diameter_nm": float(size[k] / _NM), "shape": "sphere",
                         "material": rule.material, "kind": "on_sheet",
                         "crystal": rule.material if PHASES[rule.material].kind == "crystalline"
                         else ""}  # fmt: skip
                par = int(sh["owner"][rows[k]])
            attrs.update({"assoc_rule": rule.name, "assoc_parent": int(sh["owner"][rows[k]]),
                          "assoc_parent_kind": "sheet"})
            self._child_label(int(ids[k]), par, cls, attrs, pix, wt, None)

    def _child_label(self, iid: int, parent: int, cls: str, attrs: dict[str, Any],
                     pix: np.ndarray, wt: np.ndarray, own: dict[str, np.ndarray] | None) -> None:
        self.parent_of[iid] = parent
        self._label(iid, parent, cls, attrs, pix, wt, own, 2)

    def _label(self, iid: int, parent: int, cls: str, attrs: dict[str, Any], pix: np.ndarray,
               wt: np.ndarray, own: dict[str, np.ndarray] | None, rank: int) -> None:
        """Hold a label: rank 0 a cluster, 1 a sheet, 2 a feature or child, 3 the crowd."""
        self.labels.append((iid, parent, cls, attrs, pix, wt, own, rank))

    # ----- deposit ----------------------------------------------------------------------------

    def _cover_polys(self, polys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact coverage of polygons (n, m, 2): (polygon row, pixel, value) of every covered
        in-view pixel. Polygons under ``_VEC_PX`` across in vectorised passes grouped by size
        (``_common._polys_coverage``, windows of their common side), larger ones one by one
        (``raster.polygon_coverage``); out-of-view ones nothing."""
        n = polys.shape[0]
        rows_l: list[np.ndarray] = [np.zeros(0, np.int64)]
        flat_l: list[np.ndarray] = [np.zeros(0, np.int64)]
        cov_l: list[np.ndarray] = [np.zeros(0)]
        if n:
            x0, y0, x1, y1 = self.bounds
            lo, hi = polys.min(axis=1), polys.max(axis=1)
            inview = (hi[:, 0] > x0) & (lo[:, 0] < x1) & (hi[:, 1] > y0) & (lo[:, 1] < y1)
            col, row = self.g.world_to_pixel(polys[..., 0], polys[..., 1])
            ext = np.maximum(np.ptp(col, axis=1), np.ptp(row, axis=1))
            for k in np.flatnonzero(inview & (ext >= _VEC_PX)):
                f, c = raster.polygon_coverage(self.g, polys[k])
                rows_l.append(np.full(f.size, k, dtype=np.int64))
                flat_l.append(f)
                cov_l.append(c)
            small = np.flatnonzero(inview & (ext < _VEC_PX))
            grp = np.ceil(np.log2(np.maximum(ext[small], 1.0))).astype(np.int64)
            for gk in np.unique(grp):
                sel = small[grp == gk]
                # passes of about _VEC_CELLS window pixels
                step = int(min(4096, max(16, _VEC_CELLS // (2.0 ** gk + 2.0) ** 2)))
                for c0 in range(0, sel.size, step):
                    part = sel[c0:c0 + step]
                    flat, cov, valid = _polys_coverage(self.g, list(polys[part]))
                    rows_l.append(np.repeat(part, valid.sum(axis=1)))
                    flat_l.append(flat[valid])
                    cov_l.append(cov[valid])
        return np.concatenate(rows_l), np.concatenate(flat_l), np.concatenate(cov_l)

    def _deposit(self) -> None:
        """The polygons' layers and the lines' film into the sheet layer map."""
        recs = []
        if self.pieces:
            # every piece in one pass: polygons without repeated vertices, padded to one count
            vs = [_compact(pc.verts) for pc in self.pieces]
            k = max(v.shape[1] for v in vs)
            vs = [v if v.shape[1] == k else np.concatenate(
                [v, np.repeat(v[:, -1:], k - v.shape[1], axis=1)], axis=1) for v in vs]
            rows, flat, cov = self._cover_polys(np.concatenate(vs))
            if rows.size:
                sheet, layers, fold = (np.concatenate([getattr(pc, a) for pc in self.pieces])
                                       for a in ("sheet", "layers", "fold"))  # fmt: skip
                kind = np.concatenate([np.full(pc.sheet.size, pc.kind) for pc in self.pieces])
                amt = cov * layers[rows]
                self.parts.append((flat, amt))
                recs.append((sheet[rows], flat, cov, amt, kind[rows], fold[rows]))
        self.poly_pieces = recs
        if self.parts:
            f = np.concatenate([a for a, _ in self.parts])
            v = np.concatenate([b for _, b in self.parts])
            self.s_pieces = np.bincount(f, v, minlength=self.npix)
            self.amt += self.s_pieces
        self.parts = []
        if self.lines:
            flat, mass, cov, li = _deposit_lines(self.g, self.lines)
            if flat.size:
                self.amt += np.bincount(flat, mass, minlength=self.npix)
                self._line_labels(flat, mass, cov, li)

    def _line_labels(self, flat: np.ndarray, mass: np.ndarray, cov: np.ndarray, li: np.ndarray
                     ) -> None:  # fmt: skip
        """One instance per labelled line id: its band coverage and the film it holds."""
        label = np.concatenate([b.label for b in self.lines])
        ids = np.concatenate([b.ids for b in self.lines]).astype(np.int64)
        parents = np.concatenate([b.parents for b in self.lines]).astype(np.int64)
        firsts = np.array([b.first for b in self.lines])
        sel = np.flatnonzero(label[li])
        if sel.size == 0:
            return
        uid, inv = np.unique(ids, return_inverse=True)
        key = inv[li[sel]].astype(np.int64) * self.npix + flat[sel]
        uk, kinv = np.unique(key, return_inverse=True)
        cv = np.bincount(kinv, cov[sel])
        ms = np.bincount(kinv, mass[sel])
        o, pf = uk // self.npix, uk % self.npix
        first = np.full(uid.size, -1, dtype=np.int64)
        rev = np.arange(ids.size)[::-1]
        first[inv[rev]] = rev
        cut = np.flatnonzero(np.diff(o)) + 1
        starts = np.concatenate([[0], cut])
        ends = np.concatenate([cut, [o.size]])
        if starts.size > _MAX_FEATURE_INSTANCES:
            tot = np.add.reduceat(ms, starts)
            keep = np.sort(np.argsort(-tot, kind="stable")[:_MAX_FEATURE_INSTANCES])
            starts, ends = starts[keep], ends[keep]
        for a, b in zip(starts, ends, strict=True):
            n = int(first[o[a]])
            bi = int(np.searchsorted(firsts, n, side="right")) - 1
            batch = self.lines[bi]
            cls, attrs = batch.meta(n - batch.first)
            iid = int(ids[n])
            self.parent_of[iid] = int(parents[n])
            self._label(iid, int(parents[n]), cls, attrs, pf[a:b], np.minimum(cv[a:b], 1.0),
                        {self.m.phase: ms[a:b]}, 2)

    # ----- labels of sheets and clusters -----------------------------------------------------

    def _sheet_labels(self, sh: dict[str, np.ndarray]) -> None:
        """Sheet and cluster instances (the largest first, from a pixel across), with their
        attributes; their layer-class children where what a pixel holds names another class
        (``_class_children``); the crowds of what no labelled unit holds (``_crowds``); the
        folds (from ``_LABEL_LINE_PX`` long)."""
        recs = list(self.poly_pieces)
        if getattr(self, "box_pieces", None) is not None:
            rows, flat, cov, amt = self.box_pieces
            recs.append((rows, flat, cov, amt, np.zeros(rows.size, np.int64),
                         np.zeros(rows.size, np.int64)))  # fmt: skip
        n = sh["x"].size
        scroll_um, curl_um = np.zeros(n), np.zeros(n)
        wr = np.zeros(n, dtype=np.int64)
        for info in self.line_info.values():
            q = info["sheet"]
            if info["kind"] == "scroll":
                scroll_um[q] += info["len"] / _UM
            elif info["kind"] == "curl":
                curl_um[q] += info["len"] / _UM
            elif info["kind"] == "wrinkle":
                wr[q] += 1
        recs = [r_ for r_ in recs if r_[0].size]
        if not recs:
            self._crowds(None)
            return
        srow = np.concatenate([r_[0] for r_ in recs])
        flat = np.concatenate([r_[1] for r_ in recs])
        cov = np.concatenate([r_[2] for r_ in recs])
        amt = np.concatenate([r_[3] for r_ in recs])
        kind = np.concatenate([r_[4] for r_ in recs])
        fold = np.concatenate([r_[5] for r_ in recs])
        # the owner of each piece: the sheet, or its cluster (-1 - unit)
        unit = np.where(sh["member"][srow], -1 - sh["unit"][srow], srow)
        uk, cv, am = _group_pixels(unit.astype(np.int64), flat, self.npix,
                                   np.where(kind != 2, cov, 0.0), amt)  # fmt: skip
        cv = np.minimum(cv, 1.0)
        pix = uk % self.npix
        o = uk // self.npix
        cut = np.flatnonzero(np.diff(o)) + 1
        starts = np.concatenate([[0], cut])
        ends = np.concatenate([cut, [o.size]])
        uo = o[starts]
        # the first sheet of each unit, its size, the largest first
        ukey = np.where(sh["member"], -1 - sh["unit"], np.arange(n))
        ukeys, first = np.unique(ukey, return_index=True)
        q = first[np.searchsorted(ukeys, uo)]
        size = np.where(uo < 0, 2.0 * sh["unit_ext"][q], sh["L"][q])
        wsum = np.add.reduceat(cv, starts)
        over = np.add.reduceat(cv * self.hol_px[pix], starts) / np.maximum(wsum, 1e-30)
        rolled = (uo >= 0) & sh["full"][q] & sh["poly"][q]  # its scroll is its instance
        keep = (size >= self.p) & (wsum > 0.0) & ~rolled
        order = np.argsort(-size, kind="stable")
        order = order[keep[order]][:_MAX_SHEET_INSTANCES]
        ids, cls_ix = self._unit_labels(sh, order, uo, q, starts, ends, pix, cv, am, over, wr,
                                        scroll_um, curl_um)  # fmt: skip
        flap = kind == 1
        flap_px = np.bincount(flat[flap], cov[flap], minlength=self.npix) >= 0.5
        seg = (order, starts, ends, pix, cv, am)
        self._class_children(seg, ids, cls_ix, flap_px)
        self._crowds(seg)
        # folds: their flaps
        if not np.any(flap) or not hasattr(self, "feat"):
            return
        m = self.m
        fkey = (srow[flap].astype(np.int64) * 2 + fold[flap]) * self.npix + flat[flap]
        uk2, inv2 = np.unique(fkey, return_inverse=True)
        cv2 = np.minimum(np.bincount(inv2, cov[flap]), 1.0)
        am2 = np.bincount(inv2, amt[flap])
        o2 = uk2 // self.npix
        cut2 = np.flatnonzero(np.diff(o2)) + 1
        st2 = np.concatenate([[0], cut2])
        en2 = np.concatenate([cut2, [o2.size]])
        idx_poly = np.flatnonzero(sh["poly"])
        geo: dict[tuple[int, int], tuple[float, float]] = {}
        for sel, ends_, depth, f in self.feat["folds"]:
            ln = np.hypot(*(ends_[:, 1] - ends_[:, 0]).T)
            geo.update({(int(idx_poly[s_]), f): (float(a_), float(b_))
                        for s_, a_, b_ in zip(sel.tolist(), ln.tolist(), depth.tolist(),
                                              strict=True)})  # fmt: skip
        made = 0
        for a, b in zip(st2, en2, strict=True):
            qq, f = divmod(int(o2[a]), 2)
            ln, depth = geo.get((qq, f), (0.0, 0.0))
            if ln < _LABEL_LINE_PX * self.p or made >= _MAX_FEATURE_INSTANCES:
                continue
            made += 1
            iid = int(instance_ids(_child_hash(sh["h"][qq:qq + 1] ^ np.uint64(0xF01D),
                                               np.array([f])))[0])  # fmt: skip
            par = int(sh["owner"][qq])
            nl = int(sh["N"][qq])
            attrs: dict[str, Any] = {"form": "flap", "layers": 2 * nl, "sheet_layers": nl,
                                     "width_nm": depth / _NM, "length_nm": ln / _NM,
                                     "material": m.phase, "kind": "sheet_fold"}  # fmt: skip
            if depth < 2.0 * self.p:
                attrs["line"] = 1
            self.parent_of[iid] = par
            self._label(iid, par, "fold", attrs, uk2[a:b] % self.npix, cv2[a:b],
                        {m.phase: am2[a:b]}, 2)

    def _unit_labels(self, sh: dict[str, np.ndarray], order: np.ndarray, uo: np.ndarray,
                     q: np.ndarray, starts: np.ndarray, ends: np.ndarray, pix: np.ndarray,
                     cv: np.ndarray, am: np.ndarray, over: np.ndarray, wr: np.ndarray,
                     scroll_um: np.ndarray, curl_um: np.ndarray
                     ) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """The labelled units' instances: attributes computed for those sheets at once, one
        dict each. Returns each labelled unit's (in ``order``) id and layer-class index."""
        m = self.m
        phase = m.phase
        single = order[uo[order] >= 0]
        rows = q[single]  # the labelled single sheets' rows
        nl = sh["N"][rows].astype(np.int64)
        folds = sh["n_folds"][rows].astype(np.int64)
        halo = getattr(self, "halo_nm", np.zeros(sh["N"].size))[rows]
        kids = getattr(self, "edge_kids", np.zeros(sh["N"].size, dtype=np.int64))[rows]
        crumple, full, chunk = sh["crumple"][rows], sh["full"][rows], sh["chunk"][rows]
        sc, cu = scroll_um[rows], curl_um[rows]
        iso = self._isolated(sh, rows)
        flat_ = ~crumple & (folds == 0) & ~full
        clean = (folds == 0) & (sc == 0.0) & (cu == 0.0) & (halo == 0.0) & (kids == 0) & ~crumple
        ov = over[single]
        roi = (nl <= 5) & iso & flat_ & ~chunk & (ov >= 0.1) & (ov <= 0.95)
        cols = {
            "kind": np.where(chunk, "chunk", np.where(full, "rolled_sheet", "nanosheet")).tolist(),
            "layers": nl.tolist(), "thickness_nm": (nl * m.t_layer / _NM).tolist(),
            "lateral_um": (sh["L"][rows] / _UM).tolist(),
            "width_um": (sh["W"][rows] / _UM).tolist(),
            "area_um2": (sh["a"][rows] / _UM**2).tolist(),
            "shape": [_SHAPES[int(c)] for c in sh["code"][rows]],
            "isolated": iso.astype(int).tolist(), "folded": (folds > 0).astype(int).tolist(),
            "n_folds": folds.tolist(), "scrolled_edge_um": sc.tolist(),
            "curled_edge_um": cu.tolist(), "wrinkles": wr[rows].tolist(),
            "crumpled": crumple.astype(int).tolist(),
            "terraced": sh["terrace"][rows].astype(int).tolist(),
            "edge_layers": np.where(sh["terrace"][rows], sh["n_edge"][rows], nl).astype(
                int).tolist(),
            "residue_nm": np.asarray(halo, dtype=float).tolist(),
            "edge_particles": np.asarray(kids).astype(int).tolist(),
            "clean_edge": clean.astype(int).tolist(),
            "material": [phase] * rows.size, "over_hole": (ov >= 0.5).astype(int).tolist(),
            "overhang_fraction": ov.tolist(),
            "at_rim": ((ov > 0.02) & (ov < 0.98)).astype(int).tolist(),
            "cluster": [0] * rows.size, "roi_thin_over_hole": roi.astype(int).tolist(),
        }  # fmt: skip
        names = list(cols)
        attrs_of = dict(zip(single.tolist(), (dict(zip(names, v, strict=True))
                                              for v in zip(*cols.values(), strict=True)),
                            strict=True))  # fmt: skip
        cls_of = {int(k): ("flake_multi" if c else _layers_class(int(n)))
                  for k, c, n in zip(single.tolist(), chunk.tolist(), nl.tolist(), strict=True)}
        nl_all = sh["N"].astype(np.int64)
        sid, cid, sup = sh["sid"], sh["cid"], sh["support"]
        ids = np.zeros(order.size, dtype=np.int64)
        cls_ix = np.zeros(order.size, dtype=np.int64)
        for j, k in enumerate(order.tolist()):
            qq = int(q[k])
            a, b = starts[k], ends[k]
            own = {phase: am[a:b]}
            if uo[k] < 0:
                mem = np.flatnonzero(sh["unit"] == sh["unit"][qq])
                ovk = float(over[k])
                attrs: dict[str, Any] = {
                    "kind": "restack", "material": phase, "n_sheets": int(mem.size),
                    "layers": int(np.sum(nl_all[mem])),
                    "layers_max": _whole_layers(float(np.max(am[a:b] / np.maximum(cv[a:b],
                                                                                  1e-6)))),
                    "lateral_um": float(2.0 * sh["unit_ext"][qq] / _UM),
                    "over_hole": int(ovk >= 0.5), "overhang_fraction": ovk,
                    "folded": int(np.any(sh["n_folds"][mem] > 0)),
                    "crumpled": int(np.any(sh["crumple"][mem])),
                }  # fmt: skip
                iid, par, cls, rank = int(cid[qq]), int(sup[qq]), "flake_multi", 0
            else:
                attrs = attrs_of[k]
                iid, par, cls, rank = int(sid[qq]), int(sup[qq]), cls_of[k], 1
            self.parent_of[iid] = par
            self._label(iid, par, cls, attrs, pix[a:b], cv[a:b], own, rank)
            ids[j], cls_ix[j] = iid, _LAYER_CLASSES.index(cls)
        return ids, cls_ix

    def _class_children(self, seg: tuple[np.ndarray, ...], ids: np.ndarray, cls_ix: np.ndarray,
                        flap_px: np.ndarray) -> None:
        """Where the layers a pixel holds (every sheet's drawn there and the field's, over
        the pixel's covered share, rounded) name another layer class than the labelled unit
        claiming it (covering half of it or more, the smallest such, as ``instance_map``
        paints), a child of that unit of that class (``kind`` "overlap"): sheets lying on it,
        a restack's thinner margins, a terrace's edge band, a crumpled sheet's projection.
        Its own matter is what the other sheets add (or, where the unit alone makes the
        difference, all the pixel holds). Fold flaps are their fold's."""
        order, starts, ends, pix, cv, am = seg
        if order.size == 0:
            return
        npix = self.npix
        lens = (ends - starts)[order]
        tot = int(lens.sum())
        ent = np.repeat(starts[order], lens) + (np.arange(tot) - np.repeat(np.cumsum(lens) - lens,
                                                                            lens))  # fmt: skip
        rank = np.repeat(np.arange(order.size), lens)  # 0 the largest
        claim = cv[ent] >= 0.5
        ent, rank = ent[claim], rank[claim]
        if ent.size == 0:
            return
        best = np.full(npix, -1, dtype=np.int64)
        np.maximum.at(best, pix[ent], rank)  # the smallest claiming unit wins
        win = rank == best[pix[ent]]
        ent, rank = ent[win], rank[win]
        px = pix[ent]
        s_all = self.s_pieces + self.field_mass
        u_all = np.minimum(np.bincount(pix, cv, minlength=npix), 1.0)
        u_all = 1.0 - (1.0 - u_all) * (1.0 - self.field_cover)
        held = s_all[px] / np.maximum(u_all[px], 1e-9)
        c = _class_index(held)
        diff = np.flatnonzero((c != cls_ix[rank]) & ~flap_px[px])
        if diff.size == 0:
            return
        key = rank[diff] * 4 + c[diff]
        srt = np.argsort(key, kind="stable")
        key, diff = key[srt], diff[srt]
        cut = np.flatnonzero(np.diff(key)) + 1
        st = np.concatenate([[0], cut])
        en = np.concatenate([cut, [key.size]])
        # regions of a pixel or two are left to their unit; the largest regions first
        size = en - st
        keep = np.flatnonzero(size >= _OVERLAP_MIN_PX)
        keep = keep[np.argsort(-size[keep], kind="stable")][:_MAX_FEATURE_INSTANCES]
        if keep.size == 0:
            return
        p_all = px[diff]
        here = s_all[p_all]
        extra = np.maximum(here - am[ent[diff]], 0.0)
        lay = np.maximum(1.0, np.round(held[diff]))
        s_here, s_extra = np.add.reduceat(here, st), np.add.reduceat(extra, st)
        lay_lo, lay_hi = np.minimum.reduceat(lay, st), np.maximum.reduceat(lay, st)
        lay_mean = np.add.reduceat(lay, st) / size
        j_of, c_of = key[st] // 4, key[st] % 4
        iids = instance_ids(_child_hash(ids[j_of].view(np.uint64) ^ np.uint64(0x0E7A), c_of))
        phase = self.m.phase
        for g_ in keep.tolist():
            a, b = st[g_], en[g_]
            p_ = p_all[a:b]
            other = s_extra[g_] > 0.05 * s_here[g_]
            parent = int(ids[j_of[g_]])
            iid = int(iids[g_])
            attrs = {"kind": "overlap", "material": phase, "layers": round(float(lay_mean[g_])),
                     "layers_min": int(lay_lo[g_]), "layers_max": int(lay_hi[g_]),
                     "from_other_sheets": int(other)}  # fmt: skip
            self.parent_of[iid] = parent
            self._label(iid, parent, _LAYER_CLASSES[int(c_of[g_])], attrs, p_,
                        np.minimum(u_all[p_], 1.0), {phase: extra[a:b] if other else here[a:b]},
                        2)  # fmt: skip

    def _crowds(self, seg: tuple[np.ndarray, ...] | None) -> None:
        """What no labelled unit holds -- the sheets drawn but not labelled (beyond
        ``_MAX_SHEET_INSTANCES``, or under a pixel) and the field -- as crowd instances, one
        per layer class of what a pixel holds, where it covers ``_CROWD_MIN`` or more of an
        open pixel."""
        npix = self.npix
        u_un, s_un = np.zeros(npix), np.zeros(npix)
        if seg is not None:
            order, starts, ends, pix, cv, am = seg
            lab = np.zeros(starts.size, dtype=bool)
            lab[order] = True
            un = ~np.repeat(lab, ends - starts)
            if np.any(un):
                u_un = np.minimum(np.bincount(pix[un], cv[un], minlength=npix), 1.0)
                s_un = np.bincount(pix[un], am[un], minlength=npix)
        cover = 1.0 - (1.0 - u_un) * (1.0 - self.field_cover)
        held = s_un + self.field_mass
        px = np.flatnonzero((cover >= _CROWD_MIN) & (self.r.open_flat > 0.0) & (held > 0.0))
        if px.size == 0:
            return
        c = _class_index(held[px] / cover[px])
        m, p2 = self.m, self.p * self.p
        par = self.w.grid_id
        for ci in np.unique(c).tolist():
            sel = px[c == ci]
            iid = instance_id(self.w.key("sheet_crowd"), ci)
            self.parent_of[iid] = par
            lay = np.maximum(1.0, np.round(held[sel] / cover[sel]))
            attrs = {"crowd": 1, "kind": "sheet_crowd", "material": m.phase,
                     "layers": int(np.median(lay)),
                     "area_um2": float(np.sum(cover[sel]) * p2 / _UM**2)}  # fmt: skip
            self._label(iid, par, _LAYER_CLASSES[ci], attrs, sel, cover[sel],
                        {m.phase: held[sel]}, 3)

    def _isolated(self, sh: dict[str, np.ndarray], rows: np.ndarray) -> np.ndarray:
        """Whether no other unit at least half the sheet's length (``rows``) comes within the
        sheet's own radius of it (equivalent discs: centres more than 2 r + r_unit apart),
        judged on the world's units of every class the view draws, round each sheet itself
        (the units the view drew, then ``_units_round`` the others), each with its own
        radius and length where drying left it: so a sheet is judged alike in every view
        that draws the same classes, at any extent, cut or turn. Classes the
        view leaves to its field (a dense deposit's smallest sheets) are not neighbours:
        judging on them too, round every sheet, costs more than the view's budget. Keeps
        the units it judged on (``self.iso``: x, y, radius, length, hash, single)."""
        n = rows.size
        out = np.ones(n, dtype=bool)
        self.iso = None
        if n == 0 or self.near is None:
            return out
        m = self.m
        xs, ys = sh["unit_x"][rows], sh["unit_y"][rows]
        rs = np.sqrt(sh["a"][rows] / math.pi)
        ls = sh["L"][rows]
        me = sh["unit_h"][rows]  # a single sheet is its own unit
        seen = []

        def judge(units: dict[tuple[str, int], tuple[np.ndarray, ...]]) -> None:
            for (kind, k), (ux, uy, ur, ul, uh) in units.items():
                q = np.flatnonzero(out & (ls <= 2.0 * m.unit_len[kind][k]))
                if q.size == 0 or ux.size == 0:
                    continue
                single = kind == "single"
                seen.append((ux, uy, ur, ul, uh, np.full(ux.size, single)))
                i, j = _pairs_within(xs[q], ys[q], 2.0 * rs[q], ux, uy, ur)
                hit = (ul[j] >= 0.5 * ls[q[i]]) & ~(single & (uh[j] == me[q[i]]))
                out[q[i[hit]]] = False

        ux, uy, ur, ul, uk, uh, uc, us = self.near
        own: dict[tuple[str, int], tuple[np.ndarray, ...]] = {}
        for kind, single in (("single", True), ("cluster", False)):
            for k in np.unique(uc[uk & (us == single)]).tolist():
                sel = uk & (us == single) & (uc == k)
                own[(kind, k)] = (ux[sel], uy[sel], ur[sel], ul[sel], uh[sel])
        judge(own)
        if np.any(out):
            judge(self._units_round(xs, ys, rs, ls, out))
        if seen:
            self.iso = tuple(np.concatenate([a_[c] for a_ in seen]) for c in range(6))
        return out

    def _units_round(self, xs: np.ndarray, ys: np.ndarray, rs: np.ndarray, ls: np.ndarray,
                     want: np.ndarray) -> dict[tuple[str, int], tuple[np.ndarray, ...]]:  # fmt: skip
        """The world's units of the classes the view draws that may be neighbours of the
        sheets ``want`` (at xs, ys, of radius rs and length ls) but that the view did not
        draw: of each class that may be half a sheet's length, those of the tiles within
        twice the sheet's radius plus the class's ``unit_reach`` of it (as ``_units`` draws
        them), but those the view drew (in its tiles of the class and within the class's
        reach of it), thinned by the sheets' deposit factor, that may come near a sheet
        (``_may_neighbour``), with their own radius and length (``_unit_sizes``) where
        drying left them; those it keeps, per (kind, class): (x, y, radius, length, hash).
        The classes of a kind in one pass."""
        from .particles_on_film import _truncated_by_class

        m = self.m
        out: dict[tuple[str, int], tuple[np.ndarray, ...]] = {}
        for kind, table, rate in self.kinds:
            parts = []
            for k in np.flatnonzero(table.p > 0.0).tolist():
                q = np.flatnonzero(want & (ls <= 2.0 * m.unit_len[kind][k]))
                if q.size == 0 or (kind, k) not in self.rects:
                    continue
                t = float(table.tile[k])
                tx, ty = _tiles_within(xs[q], ys[q], 2.0 * rs[q] + float(m.unit_reach[kind][k]),
                                       t)  # fmt: skip
                parts.append((tx, ty, np.full(tx.size, k, dtype=np.int64), np.full(tx.size, t)))
            if not parts:
                continue
            tx, ty, kk, tt = (np.concatenate([p_[c] for p_ in parts]) for c in range(4))
            bound = m.tile_bound(self.r, tx * tt, ty * tt, tt)
            cand = self._candidates(kind, table, rate, (tx, ty, kk, tt), bound)
            if cand is None:
                continue
            x, y, h, u, kt, thr, tile = cand
            # the view's own (in its tiles of the class, within the class's reach of it)
            lo = np.full((table.p.size, 2), 1 << 62, dtype=np.int64)
            hi = np.full((table.p.size, 2), -(1 << 62), dtype=np.int64)
            for (kd, k), rect in self.rects.items():
                if kd == kind:
                    lo[k], hi[k] = rect[:2], rect[2:]
            ix, iy = tx[tile], ty[tile]
            keep = ~((ix >= lo[kt, 0]) & (ix <= hi[kt, 0]) & (iy >= lo[kt, 1])
                     & (iy <= hi[kt, 1]) & self.r._cull(x, y, table.r_hi[kt]))  # fmt: skip
            keep[keep] = thr[keep] < m.factor(x[keep], y[keep], "single", thr[keep],
                                              np.full(int(keep.sum()), m.ring(kind)))  # fmt: skip
            if not np.any(keep):
                continue
            x, y, h, kt = x[keep], y[keep], h[keep], kt[keep]
            z = _truncated_by_class(u[keep, 3], kt, table)
            # only units that may come near a sheet are drawn in full
            sel = self._may_neighbour(kind, x, y, h, z, xs[want], ys[want], rs[want],
                                      ls[want])  # fmt: skip
            if not np.any(sel):
                continue
            x, y, h, kt, z = x[sel], y[sel], h[sel], kt[sel], z[sel]
            radius, length = self._unit_sizes(kind, h, z)
            kept, x, y, _ = self._settle(x, y, radius, h)
            for k in np.unique(kt[kept]).tolist():
                sel = kept & (kt == k)
                out[(kind, k)] = (x[sel], y[sel], radius[sel], length[sel], h[sel])
        return out

    def _may_neighbour(self, kind: str, x: np.ndarray, y: np.ndarray, h: np.ndarray,
                       z: np.ndarray, xs: np.ndarray, ys: np.ndarray, rs: np.ndarray,
                       ls: np.ndarray) -> np.ndarray:  # fmt: skip
        """Which units (landed at x, y; hashes h, size variables z) may rest near enough a
        sheet (at xs, ys, of radius rs and length ls) to be its neighbour, from bounds: of
        a unit's radius (an outline lies in its L x W frame; a cluster's sheets lie within
        their offset of its centre) and length, and of where drying leaves it -- on the
        support it stays; over an opening it rests within its radius of the rim point
        nearest it (held there, bridging it, or drawn past it by its bridge offset) or is
        lost (``_settle_exact``)."""
        m, s = self.m, self.s
        if kind == "single":
            length, width, _ = m.frame(h, z, True)
            r_up = np.sqrt(length * width / math.pi)
            l_up = length
        else:
            length = np.exp(m.mu_l + m.sig_l * np.clip(z, -_Z_MAX, _Z_MAX))
            r_up = length * (s.sheet_cluster_offset_fraction[1]
                             + 1.0 / math.sqrt(math.pi * s.sheet_lw_ratio[0]))  # fmt: skip
            l_up = 2.0 * r_up
        r_up = r_up * (1.0 + 1e-9) + 1e-15
        px, py, slack = x, y, r_up
        if not (s.support == "continuous" and s.square_broken_fraction <= 0.0):
            sup = self.w.support_at(x, y, signed=False)
            depth = sup["depth"]
            over = ~sup["on"]
            alive = ~over | np.isfinite(depth)
            depth = np.where(over & alive, depth, 0.0)
            px = x + depth * sup["dx"]
            py = y + depth * sup["dy"]
            f = log_uniform(uniform_cols(h ^ np.uint64(0x5E771E5), 3)[:, 1],
                            *s.sheet_bridge_offset)  # fmt: skip
            slack = np.where(alive, r_up + np.where(over, np.maximum(f, 1.0) * r_up, 0.0),
                             -np.inf)  # fmt: skip
        i, j = _pairs_within(xs, ys, 2.0 * rs, px, py, np.maximum(slack, 0.0))
        ok = np.isfinite(slack[j]) & (l_up[j] >= 0.5 * ls[i])
        out = np.zeros(x.size, dtype=bool)
        out[j[ok]] = True
        return out

    def _unit_sizes(self, kind: str, h: np.ndarray, z: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """Units' radius and length from their hashes and size variables, as ``_assemble``
        draws them: a single sheet's equivalent radius and L (a chunk's too); a cluster's
        farthest sheet's offset plus its radius, and twice that."""
        m, s = self.m, self.s
        if kind == "single":
            prm = m.params(h, z, chunks=True)
            return np.sqrt(prm["a"] / math.pi), prm["L"]
        nc = m.cluster_count(uniform_cols(h ^ np.uint64(0xC1C), 1)[:, 0])
        rep = np.repeat(np.arange(h.size), nc)
        slot = np.arange(rep.size) - np.repeat(np.cumsum(nc) - nc, nc)
        hm = _child_hash(h[rep] ^ np.uint64(0x3E3), slot)
        prm = m.params(hm, z[rep], chunks=False)
        uo = uniform_cols(hm ^ np.uint64(0x0FF5), 2)
        off = log_uniform(uo[:, 0], *s.sheet_cluster_offset_fraction) * prm["L"]
        d_off = np.hypot(off * np.cos(2.0 * math.pi * uo[:, 1]),
                         off * np.sin(2.0 * math.pi * uo[:, 1]))  # fmt: skip
        radius = np.zeros(h.size)
        np.maximum.at(radius, rep, d_off + np.sqrt(prm["a"] / math.pi))
        return radius, 2.0 * radius

    # ----- the field: units too many to draw ---------------------------------------------------

    def _cells_px(self) -> np.ndarray:
        """The particles world's square factor Q x G x B per pixel (``_Render._cell_px``'s
        "qg") where a square is (0 elsewhere): its formulas at the pixel centres from one
        gather of the cells' values (``cells_at``'s rectangle of cells). Keeps those centres
        (``px_xy``)."""
        r, w, g = self.r, self.w, self.g
        out = np.zeros(self.npix)
        pix = np.flatnonzero(r.sq_share > 0.0)
        self.px_xy = (pix, np.zeros(0), np.zeros(0))
        if pix.size == 0:
            return out
        x, y = g.pixel_to_world(pix % g.nx + 0.5, pix // g.nx + 0.5)
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        self.px_xy = (pix, x, y)  # the pixel centres where a square is (the field's hashes)
        i, j = w.base.cell_of(x, y)
        i0, j0 = int(i.min()), int(j.min())
        ni, nj = int(i.max()) - i0 + 1, int(j.max()) - j0 + 1
        k = (i - i0) * nj + (j - j0)
        if ni * nj <= 4 * i.size + 4096:
            ii, jj = np.meshgrid(np.arange(i0, i0 + ni), np.arange(j0, j0 + nj), indexing="ij")
            cf = w.cell_factors(ii.ravel(), jj.ravel())
        else:
            uk, k = np.unique(k, return_inverse=True)
            cf = w.cell_factors(uk // nj + i0, uk % nj + j0)
        # Q x G = Q (1 + gx (x - cx) + gy (y - cy)) >= 0 as a + b x + c y per cell
        q = cf["q"]
        tab = np.stack([q * (1.0 - cf["gx"] * cf["cx"] - cf["gy"] * cf["cy"]), q * cf["gx"],
                        q * cf["gy"], cf["x0"], cf["y0"], cf["x1"], cf["y1"]], axis=1)[k.ravel()]
        qg = np.clip(tab[:, 0] + tab[:, 1] * x + tab[:, 2] * y, 0.0, None)
        s = self.s
        if s.bar_enrichment > 0.0:
            # the bar term's mean over +-half a pixel across the nearest edge (bar_level)
            d = np.minimum(np.minimum(x - tab[:, 3], tab[:, 5] - x),
                           np.minimum(y - tab[:, 4], tab[:, 6] - y))  # fmt: skip
            d = np.maximum(d, 0.0)
            wb = s.bar_enrichment_um * _UM
            half = 0.5 * self.p
            lo = np.maximum(d - half, 0.0)
            e1 = np.exp(-lo / wb)
            e2 = e1 * math.exp(-2.0 * half / wb)  # d >= half: the span is a whole pixel
            near = np.flatnonzero(d < half)
            e2[near] = np.exp(-(d[near] + half) / wb)
            e = wb * (e1 - e2) / (d + half - lo)
            qg = qg * ((1.0 + s.bar_enrichment * e) * w.bar_norm)
        out[pix] = qg
        return out

    def _coarse_lattice(self, fn: Any, f: int) -> np.ndarray:
        """``_Render._coarse`` (a smooth world field at the pixel centres, bilinear between
        nodes every f pixels) with its nodes where the view's pixel lattice, counted from a
        world-anchored origin along the view's axes, is a multiple of f (not from the view's
        corner): views on one pixel lattice share their nodes and agree pixel for pixel."""
        g = self.g
        if f <= 1:
            return self.r._coarse(fn, 1)
        x00, y00 = (float(v) for v in g.pixel_to_world(0.0, 0.0))
        c, sn = math.cos(g.rotation_rad), math.sin(g.rotation_rad)
        oj = round((c * x00 + sn * y00) / self.p) % f
        oi = round((-1.0 if g.mirror else 1.0) * (-sn * x00 + c * y00) / self.p) % f
        cc = np.arange(-oj, g.nx + f, f, dtype=np.float64)
        rr = np.arange(-oi, g.ny + f, f, dtype=np.float64)
        x, y = g.pixel_to_world(cc[None, :], rr[:, None])
        x, y = np.broadcast_arrays(x, y)
        coarse = fn(x.ravel(), y.ravel()).reshape(rr.size, cc.size)
        tj = (np.arange(g.nx) + 0.5 + oj) / f
        ti = (np.arange(g.ny) + 0.5 + oi) / f
        j0 = np.minimum(np.floor(tj).astype(np.int64), cc.size - 2)
        i0 = np.minimum(np.floor(ti).astype(np.int64), rr.size - 2)
        fj, fi = tj - j0, ti - i0
        across = coarse[:, j0] * (1 - fj) + coarse[:, j0 + 1] * fj
        out = across[i0] * (1 - fi)[:, None] + across[i0 + 1] * fi[:, None]
        return out.ravel()

    def _rim_fields(self, srcs: list[np.ndarray], sup: np.ndarray) -> list[np.ndarray]:
        """Where what lands over the openings (each of ``srcs`` per pixel) ends when drying
        draws it to a rim: each source pixel's amount shared among the support (``sup`` its
        share per pixel) within a box of half width the largest opening's radius round it,
        in proportion to that share (a sheet is drawn to its opening's nearest rim; the
        particles world's ``_rim_field`` with that reach; openings under a quarter pixel keep
        it in its pixel; a reach of ``2 _RIM_BLOCKS`` pixels and more is summed on blocks of
        pixels (a power of 2), ``_RIM_BLOCKS`` or more to the reach). No sum over the view enters, so views agree
        pixel for pixel away from their edges (where a box is cut and its amount lost; with
        blocks, to the share their blocks' corners move it)."""
        g = self.g
        if self.m.shift_open < 0.25 * self.p:
            # openings well under a pixel: what a rim draws stays in its pixel's support
            return [np.where(sup > 1e-9, src, 0.0) for src in srcs]
        hw = max(1, math.ceil(self.m.shift_open / self.p))
        f = 2 ** int(math.log2(hw / _RIM_BLOCKS)) if hw >= 2 * _RIM_BLOCKS else 1
        while f > 1 and (g.nx % f or g.ny % f):
            f //= 2
        if f > 1:
            # openings many pixels wide: the box sums on blocks of f x f pixels (a reach of
            # _RIM_BLOCKS blocks and more), each pixel taking its block's share
            ny, nx, hc = g.ny // f, g.nx // f, math.ceil(hw / f)

            def blocks(a: np.ndarray) -> np.ndarray:
                return a.reshape(-1, ny, f, nx, f).sum(axis=(2, 4))

            sup_c = blocks(sup.reshape(1, g.ny, g.nx))[0]
            bs = _box2(sup_c, hc, hc)
            inv = np.where(bs > 1e-9, 1.0 / np.maximum(bs, 1e-30), 0.0)
            stack = blocks(np.stack(srcs).reshape(len(srcs), g.ny, g.nx)) * inv
            out_c = _box2(stack, hc, hc)
            out = np.repeat(np.repeat(out_c, f, axis=1), f, axis=2).reshape(len(srcs), -1)
            return list(out * sup)
        bs = _box2(sup.reshape(g.ny, g.nx), hw, hw).ravel()
        inv = np.where(bs > 1e-9, 1.0 / np.maximum(bs, 1e-30), 0.0)
        stack = np.stack([src * inv for src in srcs]).reshape(len(srcs), g.ny, g.nx)
        out = _box2(stack, hw, hw).reshape(len(srcs), self.npix) * sup
        return list(out)

    def _field(self, field: list[tuple[str, list[int]]]) -> None:
        """Classes the view does not draw: a Poisson count per pixel of their mean layer mass
        (and the residue, crystals and particles their rules bring), on the support where
        they land, over the openings what rests there, at the rims what drying draws there;
        spread over their extent; one crowd instance."""
        r, m, g = self.r, self.m, self.g
        todo = [(kind, ks) for kind, ks in field if ks]
        if not todo:
            return
        s_eff, h_eff = r._open_maps()
        p2 = self.p * self.p
        # the squares' density, gradient and bars per pixel (the world's own functions of a
        # pixel's centre, so views at one pixel size agree pixel for pixel)
        base = r._patch_px() * self._cells_px() * r.sq_share
        # per kind the three maps a class's count is a mix of (on the support where it lands,
        # over an opening where it rests, at the rims drying draws it to), and per kind and
        # quantity the classes' coefficients of each; one Poisson count per pixel for all
        maps: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        coef: dict[str, dict[str, np.ndarray]] = {}
        rim_src: list[tuple[str, np.ndarray]] = []
        side_w = side_n = 0.0
        for kind, ks in todo:
            ring = m.ring(kind)
            if self.s.drop_count:
                f = int(min(8, max(1, float(np.min(self.w.drop_w)) / (2.0 * self.p))))
                d = base * self._coarse_lattice(lambda x, y, ring=ring: m.drop_level(x, y, ring),
                                                f)  # fmt: skip
            else:
                d = base
            tab = m.single if kind == "single" else m.cluster
            rate = m.rate_single if kind == "single" else m.rate_cluster
            kid_tab = m.kids if kind == "single" else m.kids_m
            n_mem = m.mean_n if kind == "cluster" else 1.0
            ks_ = np.array(ks)
            held, rim = m.outcomes(tab.r_mid[ks_])
            b1 = d * h_eff
            maps[kind] = (d * s_eff, b1, np.zeros(self.npix))
            if np.any(rim > 0.0):
                rim_src.append((kind, b1))
            acc = coef.setdefault(kind, {})
            for q, k in enumerate(ks_):
                lam = rate * tab.p[k] * p2
                c = np.array([lam, lam * held[q], lam * rim[q]])
                vals = {"n": 1.0, "mass": tab.mass[k], "area": tab.area[k]}
                for key_, v in kid_tab[k].items():
                    vals[key_] = v * n_mem
                for key_, v in vals.items():
                    acc[key_] = acc.get(key_, 0.0) + c * v
                side_w += lam * tab.mass[k] * math.sqrt(math.pi) * tab.r_mid[k] / self.p
                side_n += lam * tab.mass[k]
        # what drying draws to the rims, every kind in one pass of box sums
        if rim_src:
            for (kind, _), b2 in zip(rim_src, self._rim_fields([b for _, b in rim_src], s_eff),
                                     strict=True):  # fmt: skip
                maps[kind] = (maps[kind][0], maps[kind][1], b2)
        keys = sorted({k for acc in coef.values() for k in acc})

        def px(key: str, sel: Any = slice(None)) -> np.ndarray:
            out = 0.0
            for kind, acc in coef.items():
                c = acc.get(key)
                if c is not None:
                    b0, b1, b2 = maps[kind]
                    out = out + b0[sel] * c[0] + b1[sel] * c[1] + b2[sel] * c[2]
            return np.asarray(out, dtype=np.float64)

        lam_px = px("n")
        live = np.flatnonzero(lam_px > 0.0)
        if live.size == 0:
            return
        level = round(math.log2(self.p) * 4)
        # the pixel's place in the world: its index on the view's pixel lattice counted from a
        # world-anchored origin along the view's axes (every live pixel is in a square:
        # _cells_px's centres), so views on one lattice draw the same count in a pixel, and
        # no two pixels of a turned view share one
        sq_pix, sx, sy = self.px_xy
        at = np.searchsorted(sq_pix, live)
        ix, iy, turn = self.r._lattice_index(sx[at], sy[at])
        u_ = uniform_cols(hash_ints(self.w.key("sheet_field"), ix, iy, level, turn), 1)[:, 0]
        cnt = P.poisson_draw(u_, lam_px[live])
        has = cnt > 0
        pix = live[has]
        if pix.size == 0:
            return
        scale = cnt[has] / lam_px[pix]
        # spread over the classes' typical extent (the mass-weighted side of their box)
        side = max(1, round(side_w / max(side_n, 1e-300)))
        out: dict[str, np.ndarray] = {}
        names = [k for k in keys if k != "n"]
        if side > 1:
            lo = (side - 1) // 2
            stack = np.zeros((len(names), self.npix))
            for q, k in enumerate(names):
                stack[q, pix] = px(k, pix) * scale
            stack = _box2(stack.reshape(len(names), g.ny, g.nx), lo, side - 1 - lo)
            stack = stack.reshape(len(names), self.npix) / float(side * side)
            out = dict(zip(names, stack, strict=True))
        else:
            out = {k: px(k, pix) * scale for k in names}
        pix_k = np.arange(self.npix) if side > 1 else pix
        mass = np.zeros(self.npix)
        area = np.zeros(self.npix)
        mass[pix_k] = out.pop("mass")
        area[pix_k] = out.pop("area")
        for k, v in out.items():
            sel = np.flatnonzero(v > 0.0)
            if sel.size == 0:
                continue
            if k == "hydro":
                r.hydro_parts.append((pix_k[sel], v[sel] / p2))
            elif k.startswith("vol:"):
                r._add_phase(k[4:], pix_k[sel], v[sel])
            else:
                r.cov_sub.append((pix_k[sel], v[sel] / p2))
        self.amt += mass / p2
        self.field_mass = mass / p2
        nz = np.flatnonzero(area > 0.0)
        self.field_cover[nz] = 1.0 - np.exp(-area[nz] / p2)

    # ----- out -------------------------------------------------------------------------------

    def instances_out(self) -> list[Instance]:
        """The labels as instances, parents before children (units, then their features and
        children, then the crowd)."""
        order = sorted(range(len(self.labels)), key=lambda i: self.labels[i][7])
        out = []
        for i in order:
            iid, par, cls, attrs, pix, wt, own, _ = self.labels[i]
            out.append(Instance(int(iid), int(par), cls, dict(attrs),
                                np.asarray(pix, dtype=np.int64), np.asarray(wt, np.float64),
                                own))  # fmt: skip
        return out


def _tiles_within(x: np.ndarray, y: np.ndarray, reach: np.ndarray, t: float
                  ) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The indices (tx, ty) of the world tiles of side t that meet the squares of half side
    ``reach`` round points (x, y), each once: the union of the squares' tile rectangles,
    marked on the tiles of their bounding box (a difference array) where those are fewer
    than the rectangles' tiles together, else listed and made unique."""
    ix0 = np.floor((x - reach) / t).astype(np.int64)
    iy0 = np.floor((y - reach) / t).astype(np.int64)
    ix1 = np.floor((x + reach) / t).astype(np.int64)
    iy1 = np.floor((y + reach) / t).astype(np.int64)
    gx, gy = int(ix0.min()), int(iy0.min())
    gw, gh = int(ix1.max()) - gx + 1, int(iy1.max()) - gy + 1
    nx_, ny_ = ix1 - ix0 + 1, iy1 - iy0 + 1
    cnt = nx_ * ny_
    if gw * gh <= int(cnt.sum()):
        d = np.zeros((gh + 1) * (gw + 1))
        for cy, cx, v in ((iy0, ix0, 1.0), (iy0, ix1 + 1, -1.0), (iy1 + 1, ix0, -1.0),
                          (iy1 + 1, ix1 + 1, 1.0)):  # fmt: skip
            d += np.bincount((cy - gy) * (gw + 1) + (cx - gx), minlength=d.size) * v
        d = np.cumsum(np.cumsum(d.reshape(gh + 1, gw + 1), axis=0), axis=1)
        row, col = np.nonzero(d[:gh, :gw] > 0.5)
        return col.astype(np.int64) + gx, row.astype(np.int64) + gy
    own = np.repeat(np.arange(x.size), cnt)
    at = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    key = np.unique((ix0[own] + at % nx_[own] - gx) * gh + (iy0[own] + at // nx_[own] - gy))
    return key // gh + gx, key % gh + gy


def _pairs_within(ax: np.ndarray, ay: np.ndarray, ar: np.ndarray, bx: np.ndarray,
                  by: np.ndarray, br: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Index pairs (i, j) of points a_i and b_j nearer than ar_i + br_j: the b points on a
    grid of cells as wide as the largest such sum, each a point's own cell and the eight
    round it searched."""
    none = np.zeros(0, dtype=np.int64)
    if ax.size == 0 or bx.size == 0:
        return none, none
    cell = max(float(ar.max()) + float(br.max()), 1e-30)
    gkey = np.floor(bx / cell).astype(np.int64) * (1 << 32) + np.floor(by / cell).astype(np.int64)
    srt = np.argsort(gkey, kind="stable")
    gkey = gkey[srt]
    qx = np.floor(ax / cell).astype(np.int64)
    qy = np.floor(ay / cell).astype(np.int64)
    il, jl = [none], [none]
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            want = (qx + dx) * (1 << 32) + (qy + dy)
            lo = np.searchsorted(gkey, want, side="left")
            cnt = np.searchsorted(gkey, want, side="right") - lo
            tot = int(cnt.sum())
            if tot == 0:
                continue
            i = np.repeat(np.arange(ax.size), cnt)
            j = srt[np.repeat(lo, cnt) + np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt)]
            near = np.hypot(bx[j] - ax[i], by[j] - ay[i]) < ar[i] + br[j]
            il.append(i[near])
            jl.append(j[near])
    return np.concatenate(il), np.concatenate(jl)


# ---------------------------------------------------------------------------------------------
# the world's hooks
# ---------------------------------------------------------------------------------------------


def render(r: Any) -> Out:
    """The sheets of one view of a particles world (``_Render``): run after its dust, before
    its fields; the residue, crystal and particle children go into the world's own maps."""
    return _View(r).run()


def amounts(r: Any) -> dict[str, np.ndarray]:
    """The sheets' layer amounts per pixel (flat, float64)."""
    out = getattr(r, "sheet_out", None)
    return {} if out is None else out.amounts


def add_instances(r: Any) -> None:
    """Append the sheets' instances to the world's (weights times the open share, as every
    deferred instance's, masked in one pass), parents first."""
    out = getattr(r, "sheet_out", None)
    if out is None or not out.instances:
        return
    r.parent_of.update(out.parent_of)
    sizes = np.array([i.pixels.size for i in out.instances])
    pix = np.concatenate([i.pixels for i in out.instances])
    w = np.concatenate([i.weights for i in out.instances]) * r.open_flat[pix]
    # residue rests where the world's residue does (its mask: the support, a share over
    # the openings), as the world's own residue labels
    res = np.repeat([i.cls == "residue" for i in out.instances], sizes)
    mask = getattr(r, "res_mask", None)
    if mask is not None and np.any(res):
        w = np.where(res, w * mask[pix], w)
    keep = np.abs(w) > 1e-6
    w = np.clip(w, -1.0, 1.0).astype(np.float32)
    ends = np.cumsum(sizes)
    for inst, e, n in zip(out.instances, ends.tolist(), sizes.tolist(), strict=True):
        b = e - n
        k = keep[b:e]
        if k.all():
            p_, w_ = pix[b:e], w[b:e]
        elif k.any():
            p_, w_ = pix[b:e][k], w[b:e][k]
        else:
            continue
        own = None
        if inst.own is not None:
            own = {}
            for key, v in inst.own.items():
                v = np.asarray(v, dtype=np.float64)
                if key == "hydrocarbon" and mask is not None:
                    v = v * mask[pix[b:e]]
                own[key] = (v if k.all() else v[k]).astype(np.float32)
        r.instances.append(Instance(inst.id, inst.parent_id, inst.cls, inst.attrs, p_, w_, own))


__all__ = [
    "DEFAULT_RULES",
    "SheetModel",
    "SheetRule",
    "add_instances",
    "amounts",
    "merge_dotted",
    "render",
    "rules",
]
