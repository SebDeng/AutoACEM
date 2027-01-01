"""2D films (graphene, hBN, TMDs) transferred onto a TEM grid or a SiNx chip.

Built for the features operators actually
search by at low magnification: not monolayer contrast, which
is noise-limited at every realistic survey dose, but multilayer structure --
folds, rolled/curled edges (scrolls), wrinkles, tears, multilayer flakes --
plus the residue and distractors around them.

Structure (every level a labelled instance):

- support: a Cu mesh grid (mesh count, bar width, rim, 3.05 mm disc) whose
  bars are ``opaque``, or a Si frame with an n x n array of SiNx windows;
- per square/window: a support film -- holey a-C (regular lithographic or
  random holes), lacey a-C (a connected net of strands round polygonal
  openings), continuous a-C, or none -- with a per-square thickness and a
  mottle within it (``support_mottle_cv``), plus square-level damage (support
  broken out, film missing, film torn across);
- the transferred film: regions of 1L, 2L, few-layer and multilayer flakes
  (crystalline polygon edges along the lattice's 12 directions); every SHEET of
  film carries ``adsorbate_nm_per_sheet`` of hydrocarbon on its two surfaces (a
  flake adds layers, not surfaces; a fold, scroll, wrinkle or crumple adds sheet);
- features on the film: folds, either pleats (the film's slack folded flat:
  two more layers over the fold's width, no gap, ends tapered to a point; a
  collapsed buckle) or flaps (a vacated strip and a doubled one: film folded back
  beside the gap it left), and narrow edge folds; scrolls along film and tear
  edges (N shells, diameter d, the edge retracted to conserve mass), curled edges
  (180-degree, diameter b), standing and collapsed wrinkles (height h, line mass
  2h; collapse may follow height), the crumple network of suspended film (short,
  curved, branching ridges where the film hangs free) and, at a rate of its own,
  of supported film; tears, PMMA residue patches (nm of PMMA, clustered),
  bubbles (hydrocarbon lenses whose height follows their radius, trapped against
  a support), particles (Au, Cu, or the film's own material), contamination marks
  from earlier scans (rectangles of hydrocarbon, thinner the larger they are,
  settled on the support or film under them and labelled there, never across an
  open hole or beyond a torn film's edge);
  free folds and wrinkles may follow a preferred direction per square
  (``orientation_order``);
- associations: features that bring others with them -- a pleat that runs on as
  a wrinkle, wrinkles beside it, a stretch of a tall wrinkle lying collapsed, a
  wrinkle's branches, radial wrinkles round a bubble -- by rules whose every
  number is a spec field ("Associations" below).

Every rate, size, ratio, relation and association parameter is a spec field with a
generic default; a generator may draw them from priors or pin any of them. No
site constants live in this module.

API:

- ``FilmsOnGridSpec`` (frozen dataclass) with the fields above, all with
  generic defaults and units in the field names (``_um``, ``_nm``, ``_deg``,
  ``_per_100um2``, fractions 0..1); ``from_dict(d)`` that rejects unknown keys
  and takes dotted keys for the association rules
  (``"associations.fold_end_wrinkle.rate"``); numpy numbers are taken as Python
  numbers, bools are not numbers.
- ``AssociationRule`` (frozen dataclass): one rule; ``DEFAULT_ASSOCIATIONS``,
  the generic rules as plain mappings.
- ``FilmsOnGrid(seed, spec)`` implementing ``worlds.base.World``.
- ``render(grid)``: a few tens of ms for a 512^2 view at any field of view
  from 5 um to 3 mm with the default spec on one core (``test_render_cost_at_512``,
  marked slow, reports it; the default associations cost ~20 % of it).

Also: ``FilmsOnGridSpec.to_dict()`` (JSON-ready, the inverse of ``from_dict``),
``FilmsOnGridSpec.rule(name)`` and ``association_density()`` (each rule's expected
children per 100 um^2 of film, every generation), ``spec_key_problem(key)`` (why a
plain or dotted key addresses nothing: a generator checks a preset's keys with it),
and ``FilmsOnGrid.cell_of(x, y)``, ``open_box(i, j)`` and ``cell_valid(i, j)``
(where the squares or windows are, for a generator placing views), and
``placement_boxes()``, the optional placement hook of ``worlds.base`` (every valid
cell's open box).

Associations: wrinkles and folds co-occur, and every ratio and relation is tunable
---------------------------------------------------------------------------------

``FilmsOnGridSpec.associations`` holds named rules, each "a PARENT kind brings
CHILDREN of a child kind, PLACED so, at a RATE":

- parents: ``fold`` (an interior fold: its fold line; ``parent_form`` picks
  ``"pleat"``, ``"flap"`` or ``"any"``, ``max_parent_width_um`` the narrow ones),
  ``wrinkle`` (a wrinkle's polyline), ``tear_edge`` (the unretracted edges of a
  hole in the film: a tile tear, cut to its square's open area, a film torn
  across its square, the film over a broken-out support), ``film_edge`` (the edge
  of a bilayer, few-layer or multilayer flake), ``bubble``;
- children: ``wrinkle``; ``fold`` (``form`` ``"pleat"`` or ``"flap"``); ``pmma``
  (a residue patch); ``crumple`` (a cluster, only where the film hangs free, as
  every suspended crumple); ``collapse`` (wrinkle parents, ``along``: a stretch
  of the wrinkle itself lies collapsed);
- placement and rate (Poisson, capped at ``max_per_parent``): ``ends`` (folds and
  wrinkles; ``rate`` per end: children start at the parent's ends; with a cap of
  1, an end continues with P = 1 - exp(-rate x scale)), ``along`` (``rate`` per
  um of the parent's line or edges, uniform along it), ``around`` (bubbles;
  ``rate`` per bubble, uniform round the rim);
- where and which way: the child's anchor lies ``offset_um`` (uniform) from the
  parent's edge -- a pleat's edge (half its width from its line), a flap's strip
  edge, a bubble's rim, a wrinkle's or an edge's line; at an end, sideways from
  it -- on ``side``, named per parent (a fold's ``doubled`` / ``vacated`` strip,
  also ``left`` / ``right``; a wrinkle's ``left`` / ``right``; a tear edge's
  ``film``; a flake's or bubble's ``inside`` / ``outside``; ``both`` draws one,
  ``first_side_fraction`` of them on the positive side); its heading makes
  ``angle_deg`` +- ``angle_spread_deg`` (uniform) with the parent's local
  tangent, turned toward that side: 0 runs on from an end or parallel, 90 points
  straight away (radially, round a bubble). ``anchor`` ``"start"`` starts the
  child there and runs it along its heading, ``"centre"`` centres it there; a
  wrinkle child turns by up to +- ``turn_deg`` a segment (the spec's
  ``wrinkle_turn_deg`` without it). A child of a fold whose path would enter the
  fold's strips (its doubled strip, a flap's gap) is not made;
- size: ``size_um`` (log-uniform), or ``size_fraction`` (uniform) of the parent's
  size -- a fold's or wrinkle's length, a tear's or flake's edge length, a
  bubble's diameter -- or neither: the child's own prior (``wrinkle_length_um``,
  ``fold_length_um``, ``pmma_size_um``, ``crumple_length_um``; a collapse's
  stretch, at most 0.9 of its wrinkle). ``height_nm`` (a wrinkle's or crumple's
  height, a PMMA patch's thickness) or ``height_fraction`` (uniform, of the
  parent's height scale: a fold's width -- a pleat w wide holds the slack of a
  wrinkle w tall --, a wrinkle's or a bubble's height), ``width_um`` (a fold
  child's width) and ``collapsed_fraction`` (a wrinkle child's share drawn
  collapsed) override the child's own priors the same way;
- which parents: ``min_parent_size_um``, for folds ``parent_form`` and
  ``max_parent_width_um``, for wrinkles ``min_parent_height_nm``.

``association_scale`` multiplies every rate (a parent's Poisson mean is scale x
rate x ends, um or 1). ``association_generations`` (default 2) lets a child wrinkle
or fold have children by the same rules (a branch of a continuing wrinkle, a
collapsed stretch of a branch), at most 4 generations; with 3 or more, the
children of a wrinkle (fold) that are wrinkles (folds) must stay below 0.9 a
parent (``_branching``, on the free features' mean sizes), or the generations would
grow geometrically. Associations ADD features: the free rates
(``fold_per_100um2``, ``wrinkle_per_100um2``, ...) stay what they are, so a kind's
density is its free rate plus its children. ``association_density()`` gives each
rule's expected children per 100 um^2 of film over every generation; to keep a
kind's total where it was, lower its free rate by that much. At the defaults the
children add ~0.11 wrinkles per 100 um^2 to the free 0.2, and ~0.019 collapsed
stretches lie on standing wrinkles.

With the knobs added with associations at their neutral values --
``association_scale`` 0, ``fold_pleat_fraction`` 0 (every interior fold a flap),
``bubble_suspended_fraction`` 1, and the rest at their defaults (orientation order
0, no supported crumples, collapse independent of height, the old turns, branch
counts, contamination, PMMA and edge-treatment numbers) -- the world is, bit for
bit, the world without associations.

Tuning: ``FilmsOnGridSpec.from_dict({"associations.fold_end_wrinkle.rate": 2.0,
"associations.bubble_radial_wrinkle": None, "association_scale": 0.5})`` patches
rules (dotted keys; None removes a rule; a new name starts one, which needs
``parent``, ``child``, ``placement`` and ``rate``); a plain ``associations``
mapping replaces them all. A generator puts priors on the same keys or pins them (an override wins
over every drawn key under it).

The default rules are generic specimen assumptions for transferred CVD graphene
and TMD films, not measurements of any specimen, and why they are there:

- ``fold_end_wrinkle``: an interior pleat is a buckle that grew tall, collapsed and
  fell over; it narrows to its ends, and along the same line the buckle stands on
  as a wrinkle where it did not fall, so a pleat usually runs on as a wrinkle:
  pleats only (a flap is film folded back beside a tear, which does not run on),
  at most one per end, rate 1.5 (78 % of ends continue), heading on within +-15
  deg from the fold line's end and turning at most 5 deg a segment, 10-150 nm tall
  (the top of the free prior: the rest of a buckle tall enough to fold), of the
  free wrinkles' length.
- ``fold_side_wrinkle``: the compression a pleat relieved is relieved beside it
  too: parallel wrinkles (0 +- 5 deg, turning at most 3 deg a segment) 0.1-2 um
  beyond the pleat's edges, on either side, 0.2 per um of pleat, 0.3-1 of its
  length; one whose path would cross the pleat is not made.
- ``wrinkle_collapse``: a standing wrinkle taller than 20 nm lies collapsed along
  stretches of itself (0.03 per um of wrinkle; 0.15-0.5 of its length): there the
  standing line (2 h of film in a ridge) gives way to the collapsed strip (the
  same 2 h as two more layers h wide), on the wrinkle's own line -- no film made,
  lost or moved off the line, no gap beside it. The stretch is the wrinkle's own:
  its label is the wrinkle's (``collapsed_stretches_nm``, ``collapsed_length_nm``,
  ``collapse_rule``), at every pixel size, so whole and partial collapse are one
  class, ``wrinkle``. A wrinkle drawn wholly collapsed has nothing standing to
  collapse and gets none; a stretch overlapping an earlier slot's is dropped.
- ``wrinkle_branch``: wrinkles meet in networks: 0.02 branches per um of wrinkle,
  starting on it at 60 +- 30 deg, 0.2-0.6 of its length and 0.3-1 of its height;
  with the default two generations a fold's continuing wrinkle branches too.
- ``bubble_radial_wrinkle``: hydrocarbon trapped under the film lifts it, and
  the film round a bubble relaxes in radial wrinkles: Poisson 2 per bubble from
  1 um across, starting at the rim (0-50 nm out), radial within +-20 deg, low
  (2-20 nm), 0.5-2 bubble diameters long.

How it is done: a parent kind with an active rule is drawn as before, from a
view's tiles, but kept out to its descendants' margin (``_generation_margins``:
offset plus the child's farthest reach, plus its own children's margin while
generations remain; a size or height fraction of a larger parent is larger), and
the view visits the tiles that far out (``FilmsOnGrid.reach_m``; ``base_reach_m``
without associations; a reach past the disc is refused), so a child whose parent
lies outside the view is still made. The parents found on the film are collected
while they are drawn; then generation by generation each active rule makes its
children of every parent from hashes alone: the count is the inverse Poisson CDF
at a uniform hashed from (the rule's key, the parent's hash, the end), capped,
each child takes the hash of its slot and lies at an arc length measured along its
own parent (never a sum over the view's parents, whose rounding would depend on the
view) -- so every view that holds a parent makes the same children, bit for bit,
and raising a rate keeps the children there were and adds more. A child that is a
wrinkle or a fold, while generations remain, is a parent of the next. The rule's
key comes from its NAME: renaming a rule redraws its children. A child exists where
the film is at its anchor, the point it is attached at (and a crumple only in
suspended film); film-borne masking, mass bookkeeping, level of detail and
labelling are those of its own kind. Its label is its own class (a crumple:
``wrinkle`` with ``crumple = 1``; a collapse: none, it is its wrinkle's), hung from
the film under its anchor, with ``attrs`` ``assoc_parent`` (the parent's instance
id), ``assoc_parent_present`` (whether that parent is labelled in this view: it may
lie outside it, or be too small to label, as a fold under RESOLVE_PX is),
``assoc_rule``, ``assoc_parent_kind`` and ``assoc_generation``.

How it is done, and why:

- Nothing is drawn from a stateful generator. The grid's origin, each cell's
  state (film missing, support broken, film torn across, residue level,
  contamination) and every feature come from hashes of (seed, purpose, indices),
  so any view evaluates exactly the part of the world it can see, and two views
  of one world agree. Film features are generated per 50 um world tile; a view
  visits the tiles that meet its bounds widened by the largest feature reach,
  and the cells (squares or windows) that meet them. Whether a feature exists
  (its cell has film, it is not inside the cell's broken or torn hole) is
  decided on the unretracted holes, which no view changes.
- The carrier is analytic, not a polygon per bar: a bar family along one world
  axis covers a pixel by the integral of the bar indicator against the pixel's
  projection on that axis (a trapezoid for a rotated pixel), exact for one bar
  family; the two families combine as a product, which is exact for an
  axis-aligned view and off only in the pixels at a bar crossing of a rotated
  one. The disc and the rim are the same trapezoid along the radius. So a 3 mm
  view with a thousand squares costs a few full-image passes.
- Level of detail follows the pixel; mass never changes with it. A polygon at
  least ``RESOLVE_PX`` (4 px) across is covered exactly (small ones together in
  one vectorised cover/area pass, large ones by ``raster.polygon_coverage``) and
  labelled; a smaller one becomes a view-aligned box of its own area (whole in
  its pixel under half a pixel), labelled while it spans one. Round objects
  (PMMA lumps, bubbles, particles) from one pixel across are stamped, averaged
  over 3 x 3 samples per pixel while small, and scaled to their exact volume;
  below a pixel they are boxed. Particles are also returned as compact objects
  (``worlds.base.CompactMaterialMap``: footprint coverage and amount), so the
  imaging of a sub-pixel gold sphere sees a small thick footprint, not its
  volume spread thin. A regular hole lattice is area-averaged at every scale:
  holes from two pixels across per pixel (a one-pixel ramp, a few percent per
  hole at 2 px), smaller ones as squares of their area while countable (exact
  per hole), and beyond that as the lattice's Fourier series damped by the
  pixel's box transfer, so a survey view shows the moire a real area average
  has (and its mean is the open fraction). Unresolved random holes become their
  open fraction, and a lacey net under 1.5 px per cell its mean coverage. A
  flap under 4 px is dropped (its vacated and doubled strips cancel), a pleat is
  a polygon from 2 px wide and 4 px long and lines along it below (its film at
  every scale); a tear
  under 4 px removes its own area, without the edge scrolls whose mass its
  retraction would return; an edge treatment retracting less than a quarter
  pixel is left out with its retraction for the same reason; a wrinkle under
  4 px is its chord carrying its whole mass; crumples too many to draw
  (``_MAX_CRUMPLES`` in a view) become their mean mass over the suspended film
  (and those of supported film over the supported film).
- Mass bookkeeping is explicit. A scroll, curl or edge fold on a tear or on a
  square-level edge retracts that edge by the film it holds: one scale factor
  on the retractions is solved (a bracketed secant) so that the film removed
  equals the lines' mass to 1e-6, corners and cut-off edges included. A tear
  stops at the bars (its polygon is cut to its square's open area), so no film
  rolls up out of a neighbouring square that has none. Shells and curl walls are
  the whole film, at the film's own interlayer spacing.
- Film-borne features (flakes, folds, PMMA, bubbles, wrinkles, crumples) are
  multiplied by the film's local keep fraction (present, not torn away), so a
  tear through a flake removes the flake too; edge scrolls and curls lie in the
  gap by construction and are not masked. Whether a point is SUSPENDED (over a
  hole, between lacey strands, on no support) is a pure function of the world
  too, so crumples are drawn at a rate per unit suspended area.
- Lines are deposited by one vectorised exact-split pass over all polylines
  (the method of ``raster.line_mass``): a
  survey view holds tens of thousands of wrinkles, which a per-line call could
  not afford.
- Instances carry the visible part of the object: weights are multiplied by the
  open (non-opaque) fraction, so bars are never labelled as film, and those of
  film-borne features by whether the film is there. Line weights are the band
  coverage of the line's cross-section (0..1), with ``attrs["line"] = 1`` and,
  for wrinkles and edge lines, the line mass in ``line_mass_layer_nm``. A flap's
  weights are SIGNED: +coverage on its doubled strip, -coverage on its vacated
  one (``labels`` reads them as one contrast pattern); a pleat's are positive.
  A fold's ``form`` attr says which. A crumple cluster is one
  ``wrinkle`` instance with ``crumple = 1``. The holes and the support are
  children of the square and the film a child of the support, so the film claims
  the holes in ``labels.instance_map``; ``labels.substrate_map`` shows them.
- Timings: the lacey net (~12-25 ms
  at 512^2), the mottle (~1-5 ms an octave at 512^2) and the Fourier lattice of
  LM 40x views are the costly parts.

Films on SiN chips and TMD morphologies
---------------------------------------

The fields after ``associations``, up to the grid catalogue's (``TMD_FIELDS``), put the
film on a SiN chip's window grid (``carrier`` "window_grid", which is not in this package)
and draw TMD morphologies -- CVD domains, heterostacks, exfoliated stacks, holes whose film tore, residue and coats -- whose every rate, ratio, size and relation is a field
(``worlds/_tmd.py`` says how and why). At their defaults nothing of it
runs (``_tmd.active``): the world is bit for bit the one before them.

Crumpled suspended film
-----------------------

The last fields (``crumple_net_*``, ``crumple_rim_*``, ``crumple_open_*``,
``crumple_supported_*``, ``crumple_fill_angle_jitter``, ``crumple_fill_elongation`` and the
chip's ``grid_pore_wall_*``, ``grid_pore_edge_*``) draw the film over every whole hole as the
real frames show it: a crease network of sharp, knotted ridges and fold edges made of
the hole's slack (the ``crumple_fill_*`` bunches, irregular polygons, give it up, so the
hole's film is conserved), a taut radial band inside the rim, openings to vacuum, ridges
across the rim, broad folds on the supported film crowding round the rims, and holes whose
SiNx wall thins over ~100 nm (``worlds/_crumple.py`` says how). All
off at the defaults: the world is bit for bit the one without them.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from .. import raster, texture
from ..materials import PHASES
from ..types import Grid, Instance, MaterialMap
from . import _grids, _supports, _tmd  # catalogue carrier, support-film products, TMDs
from ._common import (
    _INSTANCE_PX,
    _INTERLAYER_NM,
    _NM,
    _PER_100UM2,
    _STAMP_PX,
    _UM,
    RESOLVE_PX,
    TILE_M,
    Finish,
    IntRange,
    Range,
    _box_planes,
    _box_windows,
    _centroids,
    _check_field_types,
    _child_hash,
    _convex,
    _deposit_lines,
    _disc_label_pieces,
    _gauss,
    _hexagons,
    _in_convex,
    _int_uniform,
    _is_real,
    _Keyed,
    _LineBatch,
    _offset_chains,
    _pair,
    _perimeter,
    _periodic_bar_cov,
    _pixel_projection,
    _plain_number,
    _Plane,
    _poisson_vec,
    _poly_area,
    _polyline_at,
    _polyline_length,
    _RenderBase,
    _shoelace,
    _tagged,
    _unit_nm,
    _verts,
    _window_cov,
    mottle,
)
from .base import (
    CompactMaterialMap,
    attach_to_present,
    hash_ints,
    hash_key,
    instance_id,
    instance_ids,
    log_uniform,
    poisson_counts,
    tiles_overlapping,
    uniform_cols,
)

#: Particles are compact and dense: labelled down to this diameter in pixels.
_PARTICLE_INSTANCE_PX = 0.2
#: Hole instances need at least this diameter (pixels), and at most this many per view.
_HOLE_INSTANCE_PX = 3.0
_MAX_HOLE_INSTANCES = 4000
#: Sub-pixel lattice holes are splatted one by one up to this many in a view; above, the
#: lattice's box-filtered Fourier series: harmonics up to this order, at most this many,
#: none weaker than this (in open fraction).
_MAX_SPLAT_HOLES = 60000
_MOIRE_ORDER = 4
_MOIRE_MAX_TERMS = 16
_MOIRE_FLOOR = 1e-3
#: Random holes are drawn one by one up to this many in a view; above, as their fraction.
_MAX_RANDOM_HOLES = 6000
#: A wrinkle's vertices lie within this many lengths of its anchor (it barely bends).
_WRINKLE_REACH = 0.55
#: A crumple cluster (a ridge and its branches) lies within this many ridge lengths of
#: its anchor: the ridge's half length plus a branch of up to 0.8 lengths.
_CRUMPLE_REACH = 1.35
#: Crumple anchors drawn one by one up to this many per view; above, their mass as a
#: smooth excess of the suspended film.
_MAX_CRUMPLES = 20000
#: At most this many crumple clusters labelled in a view (the largest).
_MAX_CRUMPLE_INSTANCES = 3000
#: Side of the sub-tiles crumples are drawn in (metres).
_CRUMPLE_TILE_M = 5e-6
#: Octaves of the support's thickness mottle: the largest period and this many halvings.
_MOTTLE_OCTAVES = 4

_CARRIERS = ("mesh", "chip")
# --- films on chips: a SiN chip's window grid ---
# This package has no SiN chips (DESIGN §3.38), so the spec check refuses "window_grid" and the
# branches for it below are never reached.
# --- grid catalogue: catalogue grids (worlds/_grids.py) ---
_CARRIERS += ("catalogue",)
# --- end grid catalogue ---
_SUPPORTS = ("holey", "lacey", "continuous", "none")
_HOLES = ("regular", "random")


# ---------------------------------------------------------------------------------------------
# the spec
# ---------------------------------------------------------------------------------------------

#: Parent kinds a rule may name, the placements each allows, and the named sides of each
#: (+1 the side the parent's positive normal points to, -1 the other, 0 either at random).
ASSOC_PARENTS = ("fold", "wrinkle", "tear_edge", "film_edge", "bubble")
ASSOC_CHILDREN = ("wrinkle", "fold", "pmma", "crumple", "collapse")
_ASSOC_PLACEMENTS = {
    "ends": ("fold", "wrinkle"),
    "along": ("fold", "wrinkle", "tear_edge", "film_edge"),
    "around": ("bubble",),
}
_ASSOC_SIDES: dict[str, dict[str, int]] = {
    "fold": {"both": 0, "doubled": 1, "left": 1, "vacated": -1, "right": -1},
    "wrinkle": {"both": 0, "left": 1, "right": -1},
    "tear_edge": {"film": 1},
    "film_edge": {"both": 0, "outside": 1, "inside": -1},
    "bubble": {"both": 0, "outside": 1, "inside": -1},
}
_ASSOC_ANCHORS = ("start", "centre")
#: A fold child's form: a pleat (the film's slack folded flat, +2 layers, no gap: the
#: collapsed buckle) or a flap (the film folded back over itself beside a gap it left).
_FOLD_FORMS = ("pleat", "flap")
#: Which fold parents a rule takes: either form, or one of them.
_PARENT_FORMS = ("any", "pleat", "flap")
#: Kinds whose children may be parents again (association_generations > 1).
_PARENT_CHILDREN = ("wrinkle", "fold")
#: Uniforms per associated child: position, side, offset, angle, size, height or width,
#: collapse or thickness, and the four turns of a wrinkle child's polyline.
_ASSOC_U = 11
#: The furthest a child's rule may put it from a parent's line, as a fraction of a
#: parent's size (a guard on size_fraction).
_MAX_SIZE_FRACTION = 10.0
#: At most this many generations of children (children of children ...).
_MAX_GENERATIONS = 4
#: Expected children per parent of the same kind (a wrinkle's branches that branch
#: again) must stay below this, or the generations would grow geometrically.
_MAX_BRANCHING = 0.9


@dataclass(frozen=True)
class AssociationRule:
    """How one kind of feature brings others with it: the children of one parent kind.

    Every field is in its unit (``_um``, ``_nm``, ``_deg``); ``None`` sizes take the
    child's own prior from the spec. See "Associations" in the module docstring for
    what each placement, side and anchor means; ``from_dict`` rejects unknown keys and
    the constructor checks the combination.
    """

    name: str
    parent: str
    child: str
    placement: str
    #: Expected children (Poisson) per parent END ("ends"), per um of parent line
    #: ("along") or per parent ("around"), times the spec's ``association_scale``.
    rate: float
    #: At most this many children per parent (per END for "ends"): 1 makes "does an end
    #: continue" a yes or no, P = 1 - exp(-rate x scale). None: no cap.
    max_per_parent: int | None = None
    #: Distance of the child's anchor from the parent's edge (a fold's strip edge, a
    #: bubble's rim, a wrinkle or film edge's line), uniform in (lo, hi), um.
    offset_um: Range = (0.0, 0.0)
    #: Angle of the child to the parent's local tangent, uniform in mean +- spread (deg):
    #: 0 continues or runs parallel, 90 points away from the parent on the child's side.
    angle_deg: float = 0.0
    angle_spread_deg: float = 0.0
    #: A wrinkle child's turn per segment of its polyline, uniform +- this (deg; None: the
    #: spec's wrinkle_turn_deg). Small keeps a continuation on its parent's line.
    turn_deg: float | None = None
    side: str = "both"
    #: With side "both": the share of children on the parent's positive side (a fold's
    #: doubled strip, a wrinkle's left, a flake's or bubble's outside).
    first_side_fraction: float = 0.5
    #: "start": the child starts at its anchor and runs along its heading; "centre": it is
    #: centred on its anchor.
    anchor: str = "start"
    #: The child's size (length; a PMMA patch's diameter; a collapse's stretch), log-uniform
    #: in um, OR a uniform fraction of the parent's size (length, perimeter or diameter);
    #: neither: the child's own prior.
    size_um: Range | None = None
    size_fraction: Range | None = None
    #: A wrinkle's or crumple's height, a PMMA patch's thickness (log-uniform, nm), OR
    #: (wrinkle and crumple children) a uniform fraction of the parent's height scale: a
    #: fold's width (a pleat w wide holds the slack of a wrinkle w tall), a wrinkle's
    #: height, a bubble's height.
    height_nm: Range | None = None
    height_fraction: Range | None = None
    #: A fold child's width (log-uniform, um).
    width_um: Range | None = None
    #: A fold child's form: "pleat" or "flap" (``_FOLD_FORMS``).
    form: str = "pleat"
    #: A wrinkle child's share drawn collapsed (None: the spec's wrinkle_collapsed_fraction,
    #: with its height dependence).
    collapsed_fraction: float | None = None
    #: Which fold parents have children: "any", "pleat" or "flap".
    parent_form: str = "any"
    #: Only parents at least this large (length, perimeter or diameter, um) have children,
    min_parent_size_um: float = 0.0
    #: for fold parents, at most this wide (um; None: any width),
    max_parent_width_um: float | None = None
    #: and, for wrinkle parents, at least this tall (nm).
    min_parent_height_nm: float = 0.0

    def __post_init__(self) -> None:
        for f in fields(self):
            v = _plain_number(getattr(self, f.name))
            if isinstance(v, list):
                v = tuple(v)
            object.__setattr__(self, f.name, v)
        _validate_rule(self)

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> AssociationRule:
        """A rule from its mapping (the spec's ``associations[name]``); unknown keys are an
        error, and parent, child, placement and rate are required."""
        if not isinstance(d, Mapping):
            raise TypeError(f"association {name!r}: a rule is a mapping, got {d!r}")
        known = {f.name for f in fields(cls)} - {"name"}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(
                f"association {name!r}: unknown key(s) {', '.join(unknown)}; "
                f"known: {', '.join(sorted(known))}"
            )
        missing = [k for k in ("parent", "child", "placement", "rate") if k not in d]
        if missing:
            raise ValueError(f"association {name!r}: missing {', '.join(missing)}")
        return cls(name=name, **{k: _pair(v) for k, v in d.items()})

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready values without the name (ranges as lists), the inverse of from_dict."""
        return {
            f.name: (list(v) if isinstance(v, tuple) else v)
            for f in fields(self)
            if f.name != "name" and (v := getattr(self, f.name)) is not None
        }


def _validate_rule(r: AssociationRule) -> None:
    where = f"association {r.name!r}"

    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise ValueError(f"{where}: {msg}")

    finite = _is_real

    def pair(v: Any, lo_min: float, name: str, hi_max: float = math.inf) -> None:
        need(isinstance(v, tuple) and len(v) == 2, f"{name} must be a (lo, hi) pair")
        lo, hi = v
        need(finite(lo) and finite(hi) and lo_min <= lo <= hi, f"{name} needs {lo_min} <= lo <= hi")
        if lo_min == 0.0 and name != "offset_um":
            need(lo > 0.0, f"{name} needs lo > 0")
        need(hi <= hi_max, f"{name} needs hi <= {hi_max:g}")

    need(isinstance(r.name, str) and bool(r.name) and "." not in r.name, "a name has no '.'")
    need(r.parent in ASSOC_PARENTS, f"parent must be one of {ASSOC_PARENTS}, got {r.parent!r}")
    need(r.child in ASSOC_CHILDREN, f"child must be one of {ASSOC_CHILDREN}, got {r.child!r}")
    need(r.placement in _ASSOC_PLACEMENTS, f"placement must be one of {tuple(_ASSOC_PLACEMENTS)}")
    need(
        r.parent in _ASSOC_PLACEMENTS[r.placement],
        f"placement {r.placement!r} takes parents {_ASSOC_PLACEMENTS[r.placement]}",
    )
    need(finite(r.rate) and r.rate >= 0.0, "rate must be finite and >= 0")
    need(
        r.max_per_parent is None
        or (isinstance(r.max_per_parent, int) and not isinstance(r.max_per_parent, bool)
            and r.max_per_parent >= 1),
        "max_per_parent must be None or an integer >= 1",
    )  # fmt: skip
    # a child lies within 1 mm of its parent: anything farther would make every view visit
    # the whole disc
    pair(r.offset_um, 0.0, "offset_um", 1000.0)
    need(finite(r.angle_deg) and -180.0 <= r.angle_deg <= 180.0, "angle_deg: [-180, 180]")
    need(
        finite(r.angle_spread_deg) and 0.0 <= r.angle_spread_deg <= 180.0,
        "angle_spread_deg must lie in [0, 180]",
    )
    if r.turn_deg is not None:
        need(r.child == "wrinkle", "turn_deg is for wrinkle children")
        need(finite(r.turn_deg) and 0.0 <= r.turn_deg <= 90.0, "turn_deg must lie in [0, 90]")
    sides = _ASSOC_SIDES[r.parent]
    need(r.side in sides, f"side of a {r.parent} parent must be one of {tuple(sides)}")
    need(
        finite(r.first_side_fraction) and 0.0 <= r.first_side_fraction <= 1.0,
        "first_side_fraction must lie in [0, 1]",
    )
    need(r.anchor in _ASSOC_ANCHORS, f"anchor must be one of {_ASSOC_ANCHORS}")
    need(r.size_um is None or r.size_fraction is None, "give size_um or size_fraction, not both")
    if r.size_um is not None:
        pair(r.size_um, 0.0, "size_um", 1000.0)
    if r.size_fraction is not None:
        pair(r.size_fraction, 0.0, "size_fraction", _MAX_SIZE_FRACTION)
    need(r.height_nm is None or r.height_fraction is None,
         "give height_nm or height_fraction, not both")  # fmt: skip
    if r.height_nm is not None:
        need(r.child in ("wrinkle", "crumple", "pmma"), "height_nm is for wrinkle, crumple, pmma")
        pair(r.height_nm, 0.0, "height_nm", 1e4)
    if r.height_fraction is not None:
        need(r.child in ("wrinkle", "crumple"), "height_fraction is for wrinkle, crumple children")
        need(r.parent in ("fold", "wrinkle", "bubble"),
             "height_fraction takes fold, wrinkle or bubble parents")  # fmt: skip
        pair(r.height_fraction, 0.0, "height_fraction", 10.0)
    if r.width_um is not None:
        need(r.child == "fold", "width_um is for fold children")
        pair(r.width_um, 0.0, "width_um", 100.0)
    need(r.form in _FOLD_FORMS, f"form must be one of {_FOLD_FORMS}")
    need(r.form == "pleat" or r.child == "fold", "form is for fold children")
    if r.child == "collapse":
        need(r.parent == "wrinkle" and r.placement == "along", "a collapse takes a wrinkle, along")
        need(
            r.offset_um == (0.0, 0.0) and r.angle_deg == 0.0 and r.angle_spread_deg == 0.0,
            "a collapse lies on its wrinkle: offset_um (0, 0), angle and spread 0",
        )
        need(r.side == "both" and r.anchor == "start", "a collapse has no side or anchor")
        need(r.size_fraction is None or r.size_fraction[1] <= 0.9, "a collapse is <= 0.9 of it")
    if r.collapsed_fraction is not None:
        need(r.child == "wrinkle", "collapsed_fraction is for wrinkle children")
        need(finite(r.collapsed_fraction) and 0.0 <= r.collapsed_fraction <= 1.0,
             "collapsed_fraction must lie in [0, 1]")  # fmt: skip
    need(r.parent_form in _PARENT_FORMS, f"parent_form must be one of {_PARENT_FORMS}")
    need(r.parent_form == "any" or r.parent == "fold", "parent_form is for fold parents")
    need(finite(r.min_parent_size_um) and r.min_parent_size_um >= 0.0, "min_parent_size_um >= 0")
    if r.max_parent_width_um is not None:
        need(r.parent == "fold", "max_parent_width_um is for fold parents")
        need(finite(r.max_parent_width_um) and r.max_parent_width_um > 0.0,
             "max_parent_width_um must be > 0")  # fmt: skip
    need(
        finite(r.min_parent_height_nm) and r.min_parent_height_nm >= 0.0,
        "min_parent_height_nm must be >= 0",
    )
    need(r.min_parent_height_nm == 0.0 or r.parent == "wrinkle", "min_parent_height_nm: wrinkles")


#: The generic associations (specimen assumptions, not measurements; "Associations" in the
#: module docstring says why each one is there and why it has these numbers).
DEFAULT_ASSOCIATIONS: dict[str, dict[str, Any]] = {
    "fold_end_wrinkle": {
        "parent": "fold",
        "child": "wrinkle",
        "placement": "ends",
        "parent_form": "pleat",
        "rate": 1.5,
        "max_per_parent": 1,
        "angle_deg": 0.0,
        "angle_spread_deg": 15.0,
        "turn_deg": 5.0,
        "anchor": "start",
        "height_nm": [10.0, 150.0],
    },
    "fold_side_wrinkle": {
        "parent": "fold",
        "child": "wrinkle",
        "placement": "along",
        "parent_form": "pleat",
        "rate": 0.2,
        "offset_um": [0.1, 2.0],
        "angle_deg": 0.0,
        "angle_spread_deg": 5.0,
        "turn_deg": 3.0,
        "anchor": "centre",
        "size_fraction": [0.3, 1.0],
    },
    "wrinkle_collapse": {
        "parent": "wrinkle",
        "child": "collapse",
        "placement": "along",
        "rate": 0.03,
        "size_fraction": [0.15, 0.5],
        "min_parent_height_nm": 20.0,
    },
    "wrinkle_branch": {
        "parent": "wrinkle",
        "child": "wrinkle",
        "placement": "along",
        "rate": 0.02,
        "angle_deg": 60.0,
        "angle_spread_deg": 30.0,
        "anchor": "start",
        "size_fraction": [0.2, 0.6],
        "height_fraction": [0.3, 1.0],
    },
    "bubble_radial_wrinkle": {
        "parent": "bubble",
        "child": "wrinkle",
        "placement": "around",
        "rate": 2.0,
        "offset_um": [0.0, 0.05],
        "angle_deg": 90.0,
        "angle_spread_deg": 20.0,
        "turn_deg": 10.0,
        "side": "outside",
        "anchor": "start",
        "size_fraction": [0.5, 2.0],
        "height_nm": [2.0, 20.0],
        "min_parent_size_um": 1.0,
    },
}


def _rules(rules: Any) -> tuple[AssociationRule, ...]:
    """Rules sorted by name from a mapping name -> rule (or rule mapping), or a sequence."""
    if isinstance(rules, Mapping):
        out = []
        for name, r in rules.items():
            if isinstance(r, AssociationRule):
                if r.name != name:
                    raise ValueError(f"association {name!r} holds a rule named {r.name!r}")
                out.append(r)
            else:
                out.append(AssociationRule.from_dict(name, r))
    elif isinstance(rules, (list, tuple)) and all(isinstance(r, AssociationRule) for r in rules):
        out = list(rules)
    else:
        raise ValueError("associations must be a mapping name -> rule, or a tuple of rules")
    names = [r.name for r in out]
    if len(set(names)) != len(names):
        raise ValueError(f"association names repeat: {names}")
    return tuple(sorted(out, key=lambda r: r.name))


_DEFAULT_RULES = _rules(DEFAULT_ASSOCIATIONS)


@dataclass(frozen=True)
class FilmsOnGridSpec:
    """Every number of a films-on-grid world, with generic defaults (no site constants).

    Lengths carry their unit in the name, rates are per 100 um^2 of film (or per
    square), fractions are 0..1 and ``(lo, hi)`` pairs are ranges a feature draws
    from (log-uniform for sizes, uniform for counts of layers and turns).
    """

    # carrier
    carrier: str = "mesh"
    disc_diameter_um: float = 3050.0
    rim_width_um: float = 250.0
    mesh_per_inch: float = 300.0
    bar_width_um: float = 25.0
    chip_windows: int = 3
    chip_window_um: float = 100.0
    chip_window_pitch_um: float = 300.0
    # support film (a-C on a mesh grid, the SiNx membrane on a chip)
    support: str = "holey"
    support_nm: float = 12.0
    membrane_nm: float = 20.0
    support_thickness_cv: float = 0.08
    support_mottle_cv: float = 0.05
    support_mottle_um: float = 1.0
    holes: str = "regular"
    hole_diameter_um: float = 2.0
    hole_pitch_um: float = 4.0
    hole_open_fraction: float = 0.3
    hole_diameter_cv: float = 0.4
    lacey_cell_um: float = 3.0
    lacey_strand_nm: Range = (40.0, 250.0)
    lacey_break_fraction: float = 0.2
    # square-level state
    square_film_missing_fraction: float = 0.1
    square_broken_fraction: float = 0.04
    square_torn_fraction: float = 0.04
    torn_width_um: Range = (0.5, 8.0)
    # the film
    film_phase: str = "graphene"
    film_layers: int = 1
    adsorbate_nm_per_sheet: float = 0.5
    bilayer_per_100um2: float = 0.2
    bilayer_size_um: Range = (0.5, 5.0)
    few_layer_per_100um2: float = 0.05
    few_layer_size_um: Range = (0.5, 5.0)
    few_layers: IntRange = (3, 5)
    multilayer_per_100um2: float = 0.01
    multilayer_size_um: Range = (1.0, 15.0)
    multilayer_layers: IntRange = (5, 50)
    # tears and the treatment of film edges (tears, torn squares, broken supports)
    tear_per_100um2: float = 0.005
    tear_size_um: Range = (1.0, 20.0)
    edge_scroll_fraction: float = 0.3
    edge_curl_fraction: float = 0.15
    edge_fold_fraction: float = 0.1
    scroll_diameter_nm: Range = (20.0, 200.0)
    scroll_turns: IntRange = (1, 15)
    curl_diameter_nm: Range = (50.0, 200.0)
    edge_fold_width_um: Range = (0.05, 0.5)
    #: How many of a tear's (or broken support's) six edges in a row carry its treatment.
    edge_treated_sides: IntRange = (1, 6)
    # features on the film
    fold_per_100um2: float = 0.01
    fold_width_um: Range = (0.2, 4.0)
    fold_length_um: Range = (2.0, 30.0)
    #: Share of interior folds that are pleats (the film's slack folded flat: +2 layers,
    #: no gap, tapered ends); the rest are flaps (folded back beside the gap they left).
    fold_pleat_fraction: float = 0.7
    #: A pleat narrows to a point over this share of its length at each end.
    fold_pleat_taper: float = 0.25
    wrinkle_per_100um2: float = 0.2
    wrinkle_length_um: Range = (2.0, 20.0)
    wrinkle_height_nm: Range = (2.0, 150.0)
    wrinkle_collapsed_fraction: float = 0.3
    #: Collapse follows height: P = wrinkle_collapsed_fraction / (1 + (h50 / h)^steepness),
    #: h50 this height (nm); 0 makes it the constant fraction for every height.
    wrinkle_collapse_height_nm: float = 0.0
    wrinkle_collapse_steepness: float = 4.0
    #: A wrinkle's heading turns by up to +- this per segment of its polyline (0.4 rad).
    wrinkle_turn_deg: float = 22.91831180523293
    #: Share of the free folds and wrinkles of a square (window) that run along its own
    #: preferred direction (hashed per cell), within +- orientation_spread_deg; the rest
    #: point anywhere.
    orientation_order: float = 0.0
    orientation_spread_deg: float = 15.0
    crumple_per_100um2: float = 100.0
    #: Crumple clusters on SUPPORTED film (a short, branched wrinkle network), per 100 um^2
    #: of supported film; ``crumple_per_100um2`` is per 100 um^2 of suspended film.
    crumple_supported_per_100um2: float = 0.0
    crumple_length_um: Range = (0.15, 1.0)
    crumple_height_nm: Range = (10.0, 150.0)
    #: A crumple ridge turns by up to +- this per segment (0.6 rad) and has 0 .. this many
    #: branches (equally likely).
    crumple_turn_deg: float = 34.37746770784939
    crumple_branches_max: int = 2
    pmma_cluster_per_100um2: float = 0.1
    pmma_patches_per_cluster: float = 5.0
    pmma_cluster_radius_um: float = 3.0
    pmma_size_um: Range = (0.2, 3.0)
    pmma_nm: Range = (5.0, 50.0)
    #: How strongly PMMA clusters follow their square's residue level (uniform per square):
    #: 1 clusters only as often as the square is dirty, 0 the same in every square.
    pmma_square_dirt_coupling: float = 1.0
    bubble_per_100um2: float = 0.05
    bubble_diameter_um: Range = (0.2, 3.0)
    bubble_aspect: Range = (0.05, 0.25)
    #: Share of the bubbles that would sit over a hole kept (a bubble is trapped against a
    #: support; 1 keeps every one).
    bubble_suspended_fraction: float = 0.1
    particle_per_100um2: float = 0.5
    particle_diameter_nm: Range = (5.0, 100.0)
    particle_phase: str = "Au"
    contamination_per_square: float = 0.2
    contamination_size_um: Range = (0.5, 20.0)
    contamination_nm: Range = (5.0, 50.0)
    #: A mark's thickness: (1 - scatter) anti-correlated with its size, scatter at random.
    contamination_thickness_scatter: float = 0.3
    #: Share of marks that start a zoom series (a nested mark 1 / ratio the size at the same
    #: centre), and the share of those with a third level.
    contamination_nested_fraction: float = 0.3
    contamination_nested_deeper: float = 0.5
    contamination_nested_ratio: float = 3.0
    # associations: features that bring others with them (module docstring)
    association_scale: float = 1.0
    #: Generations of children: 1, children have none; 2, a child wrinkle or fold may have
    #: children of its own by the same rules; ... (at most 4).
    association_generations: int = 2
    associations: tuple[AssociationRule, ...] = _DEFAULT_RULES
    # --- films on chips and TMD morphologies (worlds/_tmd.py); every default is neutral: -------
    # --- the world is the one before them -----------------------------------------------------
    # carrier "window_grid": a SiN chip's window grid (not in this package)
    frame_phase: str = "Si"
    membrane_phase: str = "SiNx"
    frame_sidewall_deg: float = 54.74
    frame_opaque_um: float = 20.0
    frame_opaque_fade_start: float = 0.5
    holder_masks_outside: int = 0
    grid_outline: str = "disc"
    grid_diameter_um: float = 3000.0
    grid_frame_um: float = 200.0
    grid_layout: str = "single"
    grid_window_um: float = 250.0
    grid_array_nx: int = 3
    grid_array_ny: int = 3
    grid_array_window_um: float = 100.0
    grid_array_gap_um: float = 300.0
    grid_slot_length_um: float = 1500.0
    grid_slot_width_um: float = 100.0
    grid_dual_slot_gap_um: float = 400.0
    grid_support_bars: int = 0
    grid_support_bar_um: float = 20.0
    grid_membrane_nm: float = 50.0
    grid_underlayer_nm: float = 0.0
    grid_perforation: str = "none"
    grid_pore_um: float = 2.0
    grid_pore_pitch_ratio: float = 1.5
    grid_pore_pitch_um: float = 0.0
    grid_pore_count: int = 0
    grid_pore_blocks: int = 1
    grid_pore_block_pitch_um: float = 0.0
    grid_pore_area_fraction: float = 1.0
    grid_window_broken_fraction: float = 0.03
    grid_window_cracked_fraction: float = 0.03
    window_thickness_cv: float = 0.0
    crack_count: IntRange = (1, 3)
    crack_length_um: Range = (5.0, 200.0)
    crack_width_nm: Range = (20.0, 300.0)
    crack_segments: int = 8
    crack_turn_deg: float = 25.0
    crack_start_spread_deg: float = 72.0
    broken_area_fraction: Range = (0.3, 1.0)
    broken_rays: IntRange = (3, 8)
    broken_origin_range: Range = (0.25, 0.75)
    broken_angle_jitter: float = 0.5
    broken_jag: float = 0.25
    broken_flap_fraction: float = 0.4
    broken_flap_depth: Range = (0.15, 0.5)
    broken_fold_fraction: float = 0.3
    broken_tip_crack_fraction: float = 0.5
    #: On a window grid, the share of views (generate) centred on a perforation block.
    placement_hole_weight: float = 0.5
    #: The film over each hole of the support (any carrier): whole with this probability;
    #: else partly torn (``hole_film_partial_fraction`` of the broken ones; this share of
    #: the hole's film gone, uniform) or gone.
    hole_film_intact_fraction: float = 1.0
    hole_film_partial_fraction: float = 0.5
    hole_film_partial_share: Range = (0.2, 0.8)
    #: "continuous" (the film everywhere), "domains" (CVD domains) or "flakes" (stacks).
    film_extent: str = "continuous"
    #: CVD domains: edge of the untruncated triangle (log-uniform), the film's share they
    #: cover (1: coalesced grains; the nucleation density follows unless given per 100 um^2).
    domain_size_um: Range = (5.0, 50.0)
    domain_coverage: float = 0.7
    domain_nucleation_per_100um2: float = 0.0
    #: Share of truncated domains and their truncation (0 a triangle, 1 a regular hexagon).
    domain_truncated_fraction: float = 0.0
    domain_truncation: Range = (0.3, 1.0)
    #: Share aligned to their cell's direction (epitaxy), within +- spread, a share of them
    #: antiparallel (60 deg); the rest random.
    domain_orientation_order: float = 0.0
    domain_orientation_spread_deg: float = 1.0
    domain_antiparallel_fraction: float = 0.5
    #: Bilayer and multilayer nuclei at domain centres: share, size over the domain's.
    domain_bilayer_fraction: float = 0.0
    domain_bilayer_ratio: Range = (0.04, 0.09)
    domain_multilayer_fraction: float = 0.0
    domain_multilayer_layers: IntRange = (3, 10)
    domain_multilayer_ratio: Range = (0.02, 0.05)
    #: Share of the boundaries between domains with an overlap (bilayer) strip; its width.
    domain_overlap_fraction: float = 0.0
    domain_overlap_width_um: Range = (0.5, 1.5)
    #: A second film phase ("" none): heterostacks (or, the same phase, twisted bilayers).
    film_phase_2: str = ""
    film_layers_2: int = 1
    hetero_mode: str = "vertical"
    hetero_fraction: float = 1.0
    hetero_core_fraction: Range = (0.3, 0.8)
    hetero_top_fraction: Range = (0.2, 0.9)
    stack_overlap_fraction: Range = (0.3, 0.9)
    stack_twist_aligned_fraction: float = 0.5
    stack_twist_spread_deg: float = 2.0
    #: Exfoliated or dry-stamped stacks (film_extent "flakes"), per world.
    stack_count: IntRange = (1, 1)
    stack_region_um: float = 300.0
    #: Share of the stacks placed on a window grid's perforation block (over the holes, as
    #: dry-stamped stacks are aimed); the rest anywhere on the cells near the centre.
    stack_hole_fraction: float = 0.0
    stack_size_um: Range = (10.0, 60.0)
    stack_sides: IntRange = (5, 8)
    stack_edge_snap: float = 0.7
    #: A stack's (and a tape-residue patch's) edge offsets lie between (1 - this) and 1 of
    #: its half size.
    stack_irregularity: float = 0.4
    stack_layers: IntRange = (5, 50)
    stack_thin_fraction: float = 0.5
    stack_thin_length: Range = (0.1, 0.5)
    stack_thin_layers: IntRange = (1, 1)
    stack_terraces: IntRange = (1, 4)
    stack_partner_size_um: Range = (5.0, 20.0)
    stack_partner_layers: IntRange = (1, 1)
    stack_bubble_free_fraction: float = 0.0
    stack_residue_per_stack: float = 0.0
    stack_residue_size_um: Range = (0.5, 5.0)
    stack_residue_nm: Range = (1.0, 5.0)
    stack_residue_reach: float = 1.5
    stack_residue_phase: str = "hydrocarbon"
    #: Wet transfer and coats: a PMMA residue film over the film; an overlayer (a-C) on a
    #: share of the cells, over the film (and the support with ``overlayer_on_support``).
    residue_film_nm: float = 0.0
    overlayer_fraction: float = 0.0
    overlayer_phase: str = "a-C"
    overlayer_nm: Range = (1.0, 3.0)
    overlayer_on_support: int = 1
    overlayer_thickness_cv: float = 0.1
    overlayer_mottle_um: float = 1.0
    # relations and ratios
    #: The second film over each hole shares the first's state (whole, partly torn or gone)
    #: with this probability (grown stacks tear together); otherwise it has its own, whole
    #: with ``hole_film2_intact_fraction`` (partly torn or gone as the first film's are).
    hole_film2_coupling: float = 1.0
    hole_film2_intact_fraction: float = 1.0
    #: A film thicker than this many layers (both films together) neither tears over a hole
    #: nor crumples where it hangs free (0: no limit).
    hole_tear_max_layers: int = 0
    crumple_max_layers: int = 0
    #: Share of torn holes whose torn edge carries the world's edge treatments (``edge_*``);
    #: a partly torn hole's tear line jagged by this share of a segment's length, over this
    #: many segments (0: straight).
    hole_tear_treated_fraction: float = 1.0
    #: A wholly torn hole's rim is rolled back onto the support by at most this share of its
    #: radius (a treatment holding more film than that is not drawn there).
    hole_tear_rim_retract_max: float = 0.5
    hole_tear_jag: float = 0.0
    hole_tear_jag_segments: int = 6
    #: Crumpled bunches of the suspended film (faceted patches of extra layers): the share of
    #: the suspended film they cover (a Boolean model's), their size (log-uniform), their
    #: extra layers (log-uniform), how much denser they lie at a hole's centre than at its rim
    #: (density 1 + gain (1 - 2 rho^2), rho the distance from the centre over the radius; mean
    #: 1 over the hole) and how irregular their outlines are.
    crumple_fill_share: float = 0.0
    crumple_fill_size_um: Range = (0.05, 0.3)
    crumple_fill_layers: Range = (1.0, 5.0)
    crumple_fill_centre_gain: float = 0.0
    crumple_fill_irregularity: float = 0.5
    #: Of the near-aligned stacks, the share near 60 deg (antiparallel); of the vertical tops,
    #: the share turned 60 deg; of the bilayer nuclei, the share turned 60 deg (2H stacking:
    #: an inverted triangle); along an overlap strip, the share on its first grain's side.
    stack_twist_antiparallel_fraction: float = 0.5
    hetero_top_antiparallel_fraction: float = 0.5
    domain_bilayer_inverted_fraction: float = 0.0
    domain_overlap_side_fraction: float = 0.5
    #: A flake's edge directions scatter by this share of an even step; tape residue's outline
    #: offsets lie between (1 - this) and 1 of its half size; the coat's mottle octaves.
    stack_edge_jitter: float = 0.8
    stack_residue_irregularity: float = 0.45
    overlayer_mottle_octaves: int = 2
    # crumpled-film ridge network, rim band, openings and graded hole walls
    # (worlds/_crumple.py): all off at the defaults
    #: The suspended film over every whole hole as a network of ridges (0: none): ridge length
    #: per um^2 of the hole (its mean; every line mass), made of the hole's slack (the
    #: ``crumple_fill_*`` bunches give it up, so the film's mass is conserved).
    crumple_net_density_um_per_um2: float = 0.0
    #: A ridge's line mass (layers x nm; a standing wrinkle of height h holds 2 h): its least
    #: value plus an exponential of this mean.
    crumple_net_line_mass_mean: float = 200.0
    crumple_net_line_mass_min: float = 10.0
    #: A share of the ridges are light (thin standing wrinkles): their line mass log-uniform.
    crumple_net_light_fraction: float = 0.0
    crumple_net_light_mass_nm: Range = (8.0, 40.0)
    #: The correlation (Gaussian copula) of a ridge's line-mass quantile with its birth rank in
    #: its hole: the first creases heavy, the late branches light (0: independent).
    crumple_net_mass_rank_corr: float = 0.0
    #: A ridge's line mass varies along it by a smooth log-normal factor of this coefficient
    #: of variation and correlation length (nm), its total kept (0: constant).
    crumple_net_mass_along_cv: float = 0.0
    crumple_net_mass_along_corr_nm: float = 80.0
    #: A ridge's full width at half maximum (Gaussian cross-section): this at 100 layer nm,
    #: as the line mass to this power, times a log-normal scatter of this sd, at most the
    #: last (nm).
    crumple_net_fwhm_at_100_nm: float = 7.5
    crumple_net_fwhm_mass_exponent: float = 0.5
    crumple_net_fwhm_scatter: float = 0.3
    crumple_net_fwhm_max_nm: float = 60.0
    #: A share of the heavy ridges (and the next share of the light ones: sheet edges) are
    #: fold edges: a flap of these many sheets (uniform) and
    #: this width (log-uniform, nm) lies on one side of the ridge, rising from the fold line
    #: over this many of the ridge's FWHM, flat to 1 - grade of its width and falling
    #: linearly to 0 over the rest, its ends at this angle to the fold line (deg; 90: square)
    #: (0: no flaps).
    crumple_net_flap_fraction: float = 0.0
    crumple_net_flap_light_fraction: float = 0.0
    crumple_net_flap_layers: Range = (2.0, 6.0)
    crumple_net_flap_width_nm: Range = (30.0, 120.0)
    crumple_net_flap_rise: float = 1.0
    crumple_net_flap_grade: float = 1.0
    crumple_net_flap_corner_deg: float = 45.0
    #: Junctions (knots) per um of ridge, the share of them where two ridges cross (degree 4;
    #: the rest are T junctions, degree 3), and the share of the edges' ends that are free.
    crumple_net_knots_per_um: float = 5.0
    crumple_net_degree4_fraction: float = 0.08
    crumple_net_end_fraction: float = 0.45
    #: The log-normal sd of how far a ridge grows before it meets another (edge-length spread),
    #: and the angle (uniform, deg) a branch leaves its ridge at, to either side.
    crumple_net_edge_length_ln_sd: float = 0.75
    crumple_net_branch_angle_deg: Range = (45.0, 135.0)
    #: A ridge's heading turns by this sd every 10 nm, and kinks this many times per um by
    #: this sd (deg); its line mass falls linearly to 0 over this length toward a free end
    #: (0: no taper).
    crumple_net_turn_deg: float = 12.0
    crumple_net_kink_per_um: float = 0.0
    crumple_net_kink_deg: float = 30.0
    crumple_net_end_taper_nm: float = 0.0
    #: Share of the ridges along a direction of their hole (0: isotropic; 1: all of them).
    crumple_net_orientation_order: float = 0.0
    #: Ridge density at its peak over that far from it, the excess a Gaussian of this share
    #: of the radius (sd), the peak this share of the radius off the hole's centre (in a
    #: direction hashed per hole: one knotted cluster).
    crumple_net_centre_ratio: float = 1.0
    crumple_net_centre_radius: float = 0.5
    crumple_net_cluster_offset: float = 0.0
    #: The ridges hold at most this share of their hole's slack (the bunches keep the rest),
    #: this share of what they take from whole bunches (the rest by thinning the others).
    crumple_net_max_share: float = 0.9
    crumple_net_fill_drop: float = 1.0
    #: A taut band inside every rim (0: none): its width, the bunches' density in it over the
    #: interior's, the ridges' seed density in it over the interior's, and the radial order
    #: of the ridges seeded in it (<cos 2 (theta - phi)>).
    crumple_rim_band_nm: float = 0.0
    crumple_rim_band_level: float = 1.0
    crumple_rim_band_net_level: float = 1.0
    crumple_rim_radial_order: float = 0.0
    #: Ridges running on across the rim onto the supported film, per um of rim, how far past
    #: the rim (log-uniform, nm) and from how deep inside it (uniform, nm).
    crumple_rim_cross_per_um: float = 0.0
    crumple_rim_cross_length_nm: Range = (50.0, 300.0)
    crumple_rim_cross_depth_nm: Range = (75.0, 250.0)
    #: The supported film's crumples (``crumple_supported_per_100um2``) as broad folds: a
    #: Gaussian cross-section of this FWHM where it is resolved (0: the 3 nm standing line);
    #: their rate rises toward the holes' rims by 1 + this boost x exp(-d / this length, nm)
    #: (0: uniform).
    crumple_supported_fwhm_nm: float = 0.0
    crumple_supported_rim_boost: float = 0.0
    crumple_supported_rim_nm: float = 200.0
    #: Openings (tears to vacuum) in the film over every whole hole: their share of its area,
    #: equivalent diameter (median of a log-normal, nm, and its sd), outline convexity (area
    #: over hull), the share of them within the given distance of the rim (nm), their
    #: outlines' sides and the jitter of their corners' angles (a share of a sector), and
    #: their largest radius as a share of the hole's.
    crumple_open_fraction: float = 0.0
    crumple_open_diam_nm: float = 80.0
    crumple_open_diam_ln_sd: float = 0.75
    crumple_open_convexity: float = 0.8
    crumple_open_rim_share: float = 0.5
    crumple_open_rim_width_nm: float = 200.0
    crumple_open_sides: int = 9
    crumple_open_angle_jitter: float = 0.35
    crumple_open_max_radius_share: float = 0.45
    #: The crumpled bunches' outlines: their corners' angles jittered by this share of a
    #: sector, and stretched by e (log-uniform in this range, area kept) along a hashed axis
    #: (0 and (1, 1): the regular hexagons of before).
    crumple_fill_angle_jitter: float = 0.0
    crumple_fill_elongation: Range = (1.0, 1.0)
    #: A window grid's perforation holes' walls.
    grid_pore_wall_nm: float = 0.0
    grid_pore_wall_power: float = 2.0
    grid_pore_wall_cv: float = 0.0
    grid_pore_edge_roughness_nm: float = 0.0
    grid_pore_edge_modes: int = 8
    # --- end of the films-on-chips block ---------------------------------------------------
    # --- grid catalogue: the carrier "catalogue" (worlds/_grids.py) ---
    #: The template a catalogue carrier draws: a name in the packaged table
    #: (data/grid_templates.json), a name ``grid_templates`` defines, or a kind.
    grid_template: str = "mesh"
    #: Overrides of template fields (``_grids.GridGeometry``'s), as canonical JSON
    #: {template: {field: value}}; ``from_dict`` folds a mapping and
    #: ``grid_templates.<name>.<field>`` keys into it.
    grid_templates: str = ""
    #: Factors on the numbers a template reads from a picture of the grid (its field
    #: layout: pitch, field, glyphs; its marks: rim, mark sizes), fitted inside the disc.
    grid_layout_scale: float = 1.0
    grid_mark_scale: float = 1.0
    # --- end grid catalogue ---
    # --- support films ---
    #: A support-film product (``_supports.SupportFilm`` or its mapping); None: the support
    #: fields above say what the support is, as before. A product sets them itself.
    support_film: Any = None
    # --- end support films ---
    # --- finder: a window grid's staggered blocks and hole glyphs -------
    #: The chip carrier's own fields; the carrier is not in this package.
    grid_pore_row_pitch_um: float = 0.0
    grid_pore_inset_first: int = 1
    grid_pore_block_steps: str = ""
    grid_pore_array_offset_u_pitches: float = 0.0
    grid_pore_array_offset_v_pitches: float = 0.0
    grid_glyph_font: str = ""
    grid_glyph_rows: str = ""
    grid_glyph_cols: str = ""
    grid_glyph_row_u_pitches: float = -3.0
    grid_glyph_col_v_pitches: float = -3.0
    #: Share of the views centred on a window grid's index glyphs.
    placement_glyph_weight: float = 0.0
    # --- end finder ---
    # --- the support of a catalogue grid with wide openings ---
    #: A catalogue grid whose largest opening is at least this wide across its narrow side
    #: (``_grids.widest_opening_um``: slot, aperture and 50-mesh grids) carries a support of
    #: kind ``wide_opening_support`` ("" leaves the drawn one), of ``wide_opening_support_phase``
    #: ("formvar" or "a-C") when it is continuous: a holey or lacey net, or none, cannot hold a
    #: specimen over a millimetre slot. A support-film product other than a continuous film is
    #: dropped there (it is sold on meshes).
    wide_opening_um: float = 300.0
    wide_opening_support: str = "continuous"
    wide_opening_support_phase: str = "formvar"
    # --- end ---

    def __post_init__(self) -> None:
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name == "associations":
                object.__setattr__(self, f.name, _rules(v))
                continue
            v = _plain_number(v)
            object.__setattr__(self, f.name, tuple(v) if isinstance(v, list) else v)
        _supports.apply_to_spec(self)  # support films
        _validate(self)
        _wide_opening_support(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> FilmsOnGridSpec:
        """A spec from a mapping of field values; unknown keys are an error.

        ``associations`` is a mapping rule name -> rule mapping and REPLACES the default
        rules. Dotted keys patch them instead, applied after it (rules before fields):
        ``"associations.<name>.<field>"`` sets one field of a rule (a new name starts a
        rule, which then needs parent, child, placement and rate), ``"associations.<name>"``
        sets a whole rule, or, when the value is None, removes it together with any
        field values given for it (so an override can drop a rule a preset draws).
        """
        d = _grids.fold_dotted(d)  # grid catalogue: grid_templates.<name>[.<field>] keys
        names = {f.name for f in fields(cls)}
        d = _supports.fold_dotted(d)  # support films: support_film.<field> keys
        plain = {k: v for k, v in d.items() if "." not in str(k)}
        dotted = [(str(k), v) for k, v in d.items() if "." in str(k)]
        unknown = sorted(set(plain) - names) + sorted(
            k for k, _ in dotted if k.split(".")[0] != "associations"
        )
        if unknown:
            raise ValueError(
                f"unknown FilmsOnGridSpec field(s): {', '.join(unknown)}; "
                f"known: {', '.join(sorted(names))} (dotted keys only address associations)"
            )
        out = {k: (v if k == "associations" else _pair(v)) for k, v in plain.items()}
        if dotted:
            base = out.get("associations", _DEFAULT_RULES)
            rules: dict[str, Any] = {}
            if isinstance(base, Mapping):
                for k, v in base.items():
                    rules[k] = v.to_dict() if isinstance(v, AssociationRule) else dict(v)
            else:
                rules = {r.name: r.to_dict() for r in _rules(base)}
            removed: set[str] = set()
            for key, v in sorted(dotted, key=lambda kv: (kv[0].count("."), kv[0])):
                parts = key.split(".")
                if len(parts) not in (2, 3) or not all(parts):
                    raise ValueError(f"{key!r}: use associations.<rule>[.<field>]")
                if len(parts) == 2:
                    if v is None:
                        rules.pop(parts[1], None)
                        removed.add(parts[1])
                    elif isinstance(v, Mapping):
                        rules[parts[1]] = dict(v)
                    else:
                        raise ValueError(f"{key!r}: a rule is a mapping (or None to remove it)")
                elif parts[1] not in removed:
                    rules.setdefault(parts[1], {})[parts[2]] = v
            out["associations"] = rules
        return cls(**out)

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-serialisable values (ranges as lists), the inverse of ``from_dict``."""
        out: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name == "associations":
                out[f.name] = {r.name: r.to_dict() for r in v}
            elif f.name == "support_film":  # support films
                out[f.name] = None if v is None else v.to_dict()
            else:
                out[f.name] = list(v) if isinstance(v, tuple) else v
        return out

    def rule(self, name: str) -> AssociationRule:
        """The association rule called ``name``."""
        for r in self.associations:
            if r.name == name:
                return r
        raise KeyError(f"no association {name!r}; rules: {[r.name for r in self.associations]}")

    def association_density(self) -> dict[str, float]:
        """Expected children of each rule per 100 um^2 of film (times association_scale),
        summed over every generation.

        The parent kind's rate times the mean children per parent (capped Poisson), over
        the parents' own priors (sizes, heights, height-dependent collapse, pleat or flap,
        width) on 4096 fixed hashed draws, and over the children of the generation
        before for wrinkle and fold parents (``_density_all``). It leaves out what
        depends on the specimen's layout (film missing, holes, bubbles over holes, a
        child whose anchor falls off the film or whose path would cross its fold,
        overlapping collapsed stretches dropped, the square-level tears of a
        ``tear_edge`` rule), so it is an upper estimate (within ~15 %); add it to a free rate to
        get a kind's total density, or subtract it from the free rate to keep the
        total where it was.
        """
        return _density_all(self)


#: The spec fields added for films on chips and TMD morphologies (worlds/_tmd.py):
#: every field after ``associations`` up to the films-on-chips block's end (the crumple fields
#: are in it; the grid catalogue's, from ``grid_template`` on, are not), all neutral at their
#: defaults.
_FIELD_NAMES = [f.name for f in fields(FilmsOnGridSpec)]
TMD_FIELDS: tuple[str, ...] = tuple(
    _FIELD_NAMES[_FIELD_NAMES.index("associations") + 1 : _FIELD_NAMES.index("grid_template")]
)


def spec_key_problem(key: str) -> str | None:
    """Why ``key`` (plain or dotted, as ``FilmsOnGridSpec.from_dict`` takes it) addresses
    nothing in a spec, or None: lets a generator refuse a typo when it loads a preset."""
    if str(key).split(".")[0] == _grids.TABLE_KEY:  # grid catalogue
        return _grids.key_problem(key)
    names = {f.name for f in fields(FilmsOnGridSpec)}
    if str(key).startswith("support_film."):  # support films
        return _supports.key_problem(key)
    parts = str(key).split(".")
    if len(parts) == 1:
        return None if key in names else f"unknown FilmsOnGridSpec field {key!r}"
    if parts[0] != "associations" or len(parts) > 3 or not all(parts):
        return f"{key!r}: dotted keys are associations.<rule>[.<field>]"
    rule_fields = {f.name for f in fields(AssociationRule)} - {"name"}
    if len(parts) == 3 and parts[2] not in rule_fields:
        return f"{key!r}: no rule field {parts[2]!r}; known: {', '.join(sorted(rule_fields))}"
    return None


_STR_FIELDS = ("carrier", "support", "holes", "film_phase", "particle_phase")
_INT_FIELDS = ("chip_windows", "film_layers", "crumple_branches_max", "association_generations")
# --- films on chips and TMD morphologies (worlds/_tmd.py), 2026-10-15 ---
_STR_FIELDS = (*_STR_FIELDS, *_tmd.STR_FIELDS)
_INT_FIELDS = (*_INT_FIELDS, *_tmd.INT_FIELDS)
_STR_FIELDS += ("grid_template", "grid_templates")  # grid catalogue
# finder
_STR_FIELDS += ("grid_pore_block_steps", "grid_glyph_font", "grid_glyph_rows", "grid_glyph_cols")
_INT_FIELDS += ("grid_pore_inset_first",)
_STR_FIELDS += ("wide_opening_support", "wide_opening_support_phase")
#: The continuous films a wide-open catalogue grid may carry: phase -> label class.
WIDE_OPENING_PHASES = {"formvar": "support_formvar", "a-C": "support_aC"}


def wide_opening(s: FilmsOnGridSpec) -> bool:
    """Whether the spec's carrier is a catalogue grid whose openings are too wide for a net
    (``wide_opening_um``), with the rule on (``wide_opening_support`` set)."""
    if s.carrier != "catalogue" or not s.wide_opening_support:
        return False
    return _grids.widest_opening_um(_grids.resolve(s)[1]) >= s.wide_opening_um


def _wide_opening_support(s: FilmsOnGridSpec) -> None:
    """A wide-open catalogue grid's support: ``wide_opening_support``, and no
    support-film product unless it is a continuous film already."""
    if not wide_opening(s):
        return
    if s.support_film is not None and s.support == s.wide_opening_support:
        return
    object.__setattr__(s, "support", s.wide_opening_support)
    object.__setattr__(s, "support_film", None)


def _validate(s: FilmsOnGridSpec) -> None:
    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise ValueError(msg)

    _check_field_types(s, _STR_FIELDS, _INT_FIELDS, ("associations", "support_film"))
    need(s.carrier in _CARRIERS, f"carrier must be one of {_CARRIERS}")
    need(s.support in _SUPPORTS, f"support must be one of {_SUPPORTS}")
    need(s.holes in _HOLES, f"holes must be one of {_HOLES}")
    for name in (
        "disc_diameter_um",
        "mesh_per_inch",
        "bar_width_um",
        "chip_window_um",
        "chip_window_pitch_um",
        "hole_diameter_um",
        "hole_pitch_um",
        "lacey_cell_um",
        "support_mottle_um",
        "pmma_cluster_radius_um",
        "pmma_patches_per_cluster",
        "contamination_nested_ratio",
    ):
        need(getattr(s, name) > 0, f"{name} must be > 0")
    for name in (
        "rim_width_um",
        "support_nm",
        "membrane_nm",
        "adsorbate_nm_per_sheet",
        "support_mottle_cv",
        "bilayer_per_100um2",
        "few_layer_per_100um2",
        "multilayer_per_100um2",
        "tear_per_100um2",
        "fold_per_100um2",
        "wrinkle_per_100um2",
        "crumple_per_100um2",
        "crumple_supported_per_100um2",
        "pmma_cluster_per_100um2",
        "bubble_per_100um2",
        "particle_per_100um2",
        "contamination_per_square",
        "association_scale",
        "wrinkle_collapse_height_nm",
        "crumple_branches_max",
    ):
        need(getattr(s, name) >= 0, f"{name} must be >= 0")
    for name in (
        "square_film_missing_fraction",
        "square_broken_fraction",
        "square_torn_fraction",
        "edge_scroll_fraction",
        "edge_curl_fraction",
        "edge_fold_fraction",
        "wrinkle_collapsed_fraction",
        "fold_pleat_fraction",
        "orientation_order",
        "pmma_square_dirt_coupling",
        "bubble_suspended_fraction",
        "contamination_thickness_scatter",
        "contamination_nested_fraction",
        "contamination_nested_deeper",
    ):
        v = getattr(s, name)
        need(0.0 <= v <= 1.0, f"{name} must lie in [0, 1]")
    need(0.0 <= s.fold_pleat_taper <= 0.5, "fold_pleat_taper must lie in [0, 0.5]")
    need(0.5 <= s.wrinkle_collapse_steepness <= 50.0,
         "wrinkle_collapse_steepness must lie in [0.5, 50]")  # fmt: skip
    for name in ("wrinkle_turn_deg", "crumple_turn_deg", "orientation_spread_deg"):
        need(0.0 <= getattr(s, name) <= 90.0, f"{name} must lie in [0, 90]")
    need(s.crumple_branches_max <= 8, "crumple_branches_max must be <= 8")
    need(0.0 <= s.lacey_break_fraction < 0.9, "lacey_break_fraction must lie in [0, 0.9)")
    need(s.support_mottle_cv <= 0.5, "support_mottle_cv must lie in [0, 0.5]")
    need(s.bubble_aspect[1] <= 1.0, "bubble_aspect (height / radius) must be <= 1")
    need(
        s.edge_scroll_fraction + s.edge_curl_fraction + s.edge_fold_fraction <= 1.0 + 1e-12,
        "edge_scroll_fraction + edge_curl_fraction + edge_fold_fraction must be <= 1",
    )
    need(0.0 <= s.support_thickness_cv <= 0.5, "support_thickness_cv must lie in [0, 0.5]")
    need(0.0 < s.hole_open_fraction < 0.95, "hole_open_fraction must lie in (0, 0.95)")
    need(0.0 <= s.hole_diameter_cv <= 2.0, "hole_diameter_cv must lie in [0, 2]")
    need(s.hole_diameter_um < s.hole_pitch_um, "hole_diameter_um must be below hole_pitch_um")
    pitch_um = 25.4e3 / s.mesh_per_inch
    need(s.bar_width_um < pitch_um, "bar_width_um must be below the mesh pitch")
    need(s.rim_width_um < s.disc_diameter_um / 2, "rim_width_um must be below the disc radius")
    need(s.chip_windows >= 1, "chip_windows must be >= 1")
    need(s.chip_window_um < s.chip_window_pitch_um, "chip_window_um must be below its pitch")
    if s.carrier == "chip":
        half = s.chip_windows * s.chip_window_pitch_um / 2
        need(
            math.hypot(half, half) < s.disc_diameter_um / 2,
            "the chip's window array does not fit in its frame",
        )
    need(s.film_layers >= 1, "film_layers must be >= 1")
    for key_name in ("film_phase", "particle_phase"):
        key = getattr(s, key_name)
        need(key in PHASES, f"{key_name} {key!r} is not a phase; known: {sorted(PHASES)}")
    need(PHASES[s.film_phase].unit == "layer", "film_phase must be a layered (2D) phase")
    for key in (s.film_phase, s.particle_phase):
        need(
            PHASES[key].unit == "nm" or key in _INTERLAYER_NM,
            f"no interlayer spacing for layered phase {key!r}",
        )
    for name in ("few_layers", "multilayer_layers", "scroll_turns", "edge_treated_sides"):
        lo, hi = getattr(s, name)
        need(int(lo) == lo and int(hi) == hi, f"{name} must be integers")
    need(s.edge_treated_sides[1] <= 6, "edge_treated_sides must lie in [1, 6]")
    need(
        s.few_layers[0] > s.film_layers and s.multilayer_layers[0] > s.film_layers,
        "few_layers and multilayer_layers must exceed film_layers",
    )
    need(
        1 <= s.association_generations <= _MAX_GENERATIONS,
        f"association_generations must lie in [1, {_MAX_GENERATIONS}]",
    )
    if s.association_generations >= 3:
        m = _branching(s)
        need(
            m < _MAX_BRANCHING,
            f"with {s.association_generations} generations, the wrinkles' and folds' children "
            f"of their own kind must stay below {_MAX_BRANCHING} a parent (the rules give "
            f"{m:.2f}): lower their rates, association_scale or association_generations",
        )
    _tmd.validate(s)  # films on chips and TMD morphologies
    _grids.validate_spec(s)  # grid catalogue
    # finder: the glyphs' share of the sampled views
    need(0.0 <= s.placement_glyph_weight < 1.0, "placement_glyph_weight must lie in [0, 1)")
    need(s.wide_opening_um > 0.0, "wide_opening_um must be > 0")
    need(s.wide_opening_support in ("", *_SUPPORTS),
         f"wide_opening_support must be '' or one of {_SUPPORTS}")  # fmt: skip
    need(s.wide_opening_support_phase in WIDE_OPENING_PHASES,
         f"wide_opening_support_phase must be one of {tuple(WIDE_OPENING_PHASES)}")  # fmt: skip


def _reach_m(s: FilmsOnGridSpec) -> float:
    """The farthest any tile feature reaches from the point it is anchored at (metres)."""
    t = s.film_layers * _unit_nm(s.film_phase) * _NM
    d_hi = s.scroll_diameter_nm[1] * _NM
    n_hi = min(s.scroll_turns[1], max(1, int(d_hi / (2 * t))))
    retract = max(
        math.pi * n_hi * (d_hi - n_hi * t),
        math.pi * s.curl_diameter_nm[1] * _NM / 2,
        2 * s.edge_fold_width_um[1] * _UM,
    )
    reach = max(
        max(s.bilayer_size_um[1], s.few_layer_size_um[1], s.multilayer_size_um[1])
        * _UM
        / (2 * math.cos(math.pi / 6)),  # a hexagon's corner lies 1/cos 30 beyond its side
        s.tear_size_um[1] * _UM / 2 * 1.2 + 2 * retract + d_hi,
        s.fold_length_um[1] * _UM / 2 + 2 * s.fold_width_um[1] * _UM,
        _WRINKLE_REACH * s.wrinkle_length_um[1] * _UM + s.wrinkle_height_nm[1] * _NM,
        _CRUMPLE_REACH * s.crumple_length_um[1] * _UM + s.crumple_height_nm[1] * _NM,
        3.5 * s.pmma_cluster_radius_um * _UM + s.pmma_size_um[1] * _UM,
        s.bubble_diameter_um[1] * _UM / 2,
        s.particle_diameter_nm[1] * _NM / 2,
    )
    return reach + 0.5 * _UM


#: The spec fields holding a child kind's own size (um) and height (nm) priors.
_CHILD_SIZE = {
    "wrinkle": "wrinkle_length_um",
    "fold": "fold_length_um",
    "pmma": "pmma_size_um",
    "crumple": "crumple_length_um",
    "collapse": "wrinkle_length_um",
}
_CHILD_HEIGHT = {"wrinkle": "wrinkle_height_nm", "pmma": "pmma_nm", "crumple": "crumple_height_nm"}


def _collapse_p(s: FilmsOnGridSpec, hgt_m: np.ndarray, cf: float) -> Any:
    """The probability a wrinkle of height ``hgt_m`` lies collapsed: ``cf`` scaled by a
    logistic in log height (``wrinkle_collapse_height_nm``; 0: ``cf`` at every height)."""
    h50 = s.wrinkle_collapse_height_nm
    if h50 <= 0.0:
        return cf
    return cf / (1.0 + (h50 * _NM / np.maximum(hgt_m, 1e-15)) ** s.wrinkle_collapse_steepness)


def _island_r_hi(s: FilmsOnGridSpec) -> float:
    return max(s.bilayer_size_um[1], s.few_layer_size_um[1], s.multilayer_size_um[1]) * _UM / 2


def _parent_size_hi(s: FilmsOnGridSpec, kind: str) -> float:
    """The largest size (length, perimeter or diameter, metres) a free parent can have."""
    if kind == "fold":
        return s.fold_length_um[1] * _UM
    if kind == "wrinkle":
        return s.wrinkle_length_um[1] * _UM
    if kind == "bubble":
        return s.bubble_diameter_um[1] * _UM
    if kind == "film_edge":  # a convex polygon inside a circle is shorter than the circle
        return 2 * math.pi * _island_r_hi(s) / math.cos(math.pi / 6)
    # tear_edge: a tile tear's hexagon, or the edges of a square-level hole inside its cell
    cell = (25.4e3 / s.mesh_per_inch if s.carrier == "mesh" else s.chip_window_pitch_um) * _UM
    if s.carrier == "catalogue":  # grid catalogue
        cell = _grids.max_cell_m(s)
    return max(2 * math.pi * 0.6 * s.tear_size_um[1] * _UM, 4 * cell)


def _parent_reach(s: FilmsOnGridSpec, kind: str) -> float:
    """The farthest a tile parent's own geometry lies from the point it is drawn at (m)."""
    if kind == "fold":
        return s.fold_length_um[1] * _UM / 2 + 2 * s.fold_width_um[1] * _UM
    if kind == "wrinkle":
        return _WRINKLE_REACH * s.wrinkle_length_um[1] * _UM
    if kind == "bubble":
        return s.bubble_diameter_um[1] * _UM / 2
    if kind == "film_edge":
        return _island_r_hi(s) / math.cos(math.pi / 6)
    return 1.2 * s.tear_size_um[1] * _UM / 2


def _child_size_hi(s: FilmsOnGridSpec, r: AssociationRule, parent_hi: float) -> float:
    """The largest size of a rule's child, for parents at most ``parent_hi`` (m) large."""
    if r.size_um is not None:
        return r.size_um[1] * _UM
    if r.size_fraction is not None:
        return r.size_fraction[1] * parent_hi
    return getattr(s, _CHILD_SIZE[r.child])[1] * _UM


def _child_height_hi(s: FilmsOnGridSpec, r: AssociationRule, kind_h_hi: float) -> float:
    """The tallest wrinkle or crumple child (m); ``kind_h_hi`` bounds the parent's height
    scale (a fold's width, a wrinkle's or bubble's height)."""
    if r.height_fraction is not None:
        return r.height_fraction[1] * kind_h_hi
    if r.height_nm is not None:
        return r.height_nm[1] * _NM
    return getattr(s, _CHILD_HEIGHT[r.child])[1] * _NM


def _assoc_margin(
    s: FilmsOnGridSpec, r: AssociationRule, parent_hi: float, h_scale_hi: float
) -> float:
    """How far beyond its parent's own geometry a rule's children can reach (metres)."""
    length = _child_size_hi(s, r, parent_hi)
    start = r.anchor == "start"
    if r.child == "collapse":  # on its wrinkle's line: a collapsed strip h wide
        return s.wrinkle_height_nm[1] * _NM + h_scale_hi
    if r.child == "wrinkle":
        h = _child_height_hi(s, r, h_scale_hi)
        ext = (length if start else _WRINKLE_REACH * length) + h
    elif r.child == "fold":
        w = (r.width_um or s.fold_width_um)[1] * _UM
        ext = (length if start else length / 2) + 2 * w
    elif r.child == "pmma":
        ext = (1.5 if start else 1.0) * length
    else:
        h = _child_height_hi(s, r, h_scale_hi)
        ext = ((0.5 if start else 0.0) + _CRUMPLE_REACH) * length + h
    return r.offset_um[1] * _UM + ext


def _height_scale_hi(s: FilmsOnGridSpec, kind: str) -> float:
    """The largest height scale of a free parent (metres): a fold's width, a wrinkle's or a
    bubble's height (what a child's height_fraction multiplies)."""
    if kind == "fold":
        return s.fold_width_um[1] * _UM
    if kind == "wrinkle":
        return s.wrinkle_height_nm[1] * _NM
    if kind == "bubble":
        return s.bubble_aspect[1] * s.bubble_diameter_um[1] * _UM / 2
    return 0.0


def _generation_margins(
    s: FilmsOnGridSpec, rules: list[AssociationRule]
) -> dict[tuple[str, int], float]:
    """(kind, generation) -> how far the descendants of a parent of that kind and generation
    reach beyond its own geometry (m), for the active rules and association_generations.

    Children of generation g that are wrinkles or folds are parents of generation g; their
    largest size and height scale follow from the rules that make them (a size_fraction
    of a larger parent is larger), generation by generation.
    """
    big = s.association_generations
    kinds = ASSOC_PARENTS
    size_hi = {(k, 0): _parent_size_hi(s, k) for k in kinds}
    hs_hi = {(k, 0): _height_scale_hi(s, k) for k in kinds}
    for g in range(1, big + 1):
        for k in _PARENT_CHILDREN:
            sz, hs = 0.0, 0.0
            for r in rules:
                if r.child != k or (r.parent, g - 1) not in size_hi:
                    continue
                psz, phs = size_hi[(r.parent, g - 1)], hs_hi[(r.parent, g - 1)]
                if psz <= 0.0:
                    continue
                sz = max(sz, _child_size_hi(s, r, psz))
                if k == "wrinkle":
                    hs = max(hs, _child_height_hi(s, r, phs))
                else:
                    hs = max(hs, (r.width_um or s.fold_width_um)[1] * _UM)
            size_hi[(k, g)], hs_hi[(k, g)] = sz, hs
    out: dict[tuple[str, int], float] = {}
    for g in range(big, -1, -1):
        for k in kinds:
            m = 0.0
            if g < big and size_hi.get((k, g), 0.0) > 0.0:
                for r in rules:
                    if r.parent != k:
                        continue
                    mr = _assoc_margin(s, r, size_hi[(k, g)], hs_hi[(k, g)])
                    if r.child in _PARENT_CHILDREN:
                        mr += out.get((r.child, g + 1), 0.0)
                    m = max(m, mr)
            out[(k, g)] = m
    return out


def _capped_mean(lam: np.ndarray, cap: int | None) -> np.ndarray:
    """E[min(N, cap)] for N ~ Poisson(lam) (the mean itself without a cap)."""
    lam = np.asarray(lam, dtype=np.float64)
    if cap is None:
        return lam
    out = np.zeros(lam.shape)
    term = np.exp(-lam)  # P(N = k)
    cdf = term.copy()
    for k in range(cap):
        out += 1.0 - cdf  # P(N > k)
        term = term * lam / (k + 1)
        cdf = cdf + term
    return out


def _branching(s: FilmsOnGridSpec) -> float:
    """Expected children per parent that are parents of their parent's kind (wrinkles of a
    wrinkle, folds of a fold; the larger eigenvalue across the two kinds), on the free
    features' mean sizes: the factor each generation multiplies the features by."""
    if s.association_scale <= 0.0:
        return 0.0

    def mean_lu(lo: float, hi: float) -> float:
        return lo if hi <= lo else (hi - lo) / math.log(hi / lo)

    mean_len = {"wrinkle": mean_lu(*s.wrinkle_length_um), "fold": mean_lu(*s.fold_length_um)}
    m = np.zeros((2, 2))
    for r in s.associations:
        if r.parent not in mean_len or r.child not in mean_len or r.rate <= 0.0:
            continue
        lam = s.association_scale * r.rate
        if r.placement == "ends":
            n = 2.0 * float(_capped_mean(np.array([lam]), r.max_per_parent)[0])
        else:
            n = float(_capped_mean(np.array([lam * mean_len[r.parent]]), r.max_per_parent)[0])
        m[_PARENT_CHILDREN.index(r.parent), _PARENT_CHILDREN.index(r.child)] += n
    return float(np.max(np.abs(np.linalg.eigvals(m))))


def _density_all(s: FilmsOnGridSpec) -> dict[str, float]:
    """``FilmsOnGridSpec.association_density``: every rule's children per 100 um^2, over
    every generation.

    Each parent kind is a weighted sample of 4096 fixed hashed draws from its priors (a
    sample's weight its share of the kind's rate per 100 um^2); a rule's children per
    sample are its capped Poisson mean on that sample's size, height, collapse and form,
    and the children that are parents again (wrinkles, folds) become the next
    generation's sample, one per parent sample with its weight times that mean, their
    sizes and heights drawn by the rule.
    """
    out = {r.name: 0.0 for r in s.associations}
    if s.association_scale <= 0.0:
        return out
    n = 4096
    u = uniform_cols(hash_ints(0xA550C, np.arange(n)), 9)
    z = np.zeros(n)

    def pop(size: np.ndarray, w: float, **kw: Any) -> dict[str, Any]:
        return dict(size=size, w=np.full(size.size, w / size.size), **kw)

    fold_w = log_uniform(u[:, 1], *s.fold_width_um)
    whgt = log_uniform(u[:, 1], *s.wrinkle_height_nm)
    gen: dict[str, list[dict[str, Any]]] = {
        "fold": [pop(log_uniform(u[:, 0], *s.fold_length_um), s.fold_per_100um2,
                     width=fold_w, hscale=fold_w * 1e3, pleat=u[:, 2] < s.fold_pleat_fraction)],
        "wrinkle": [pop(log_uniform(u[:, 0], *s.wrinkle_length_um), s.wrinkle_per_100um2,
                        height=whgt, hscale=whgt,
                        standing=u[:, 2] >= _collapse_p(s, whgt * _NM,
                                                        s.wrinkle_collapsed_fraction))],
    }  # fmt: skip
    dia = log_uniform(u[:, 0], *s.bubble_diameter_um)
    bh = log_uniform(u[:, 1], *s.bubble_aspect) * dia / 2 * 1e3
    gen["bubble"] = [pop(dia, s.bubble_per_100um2, hscale=bh)]
    rr = log_uniform(u[:, 0], *s.tear_size_um) / 2
    gen["tear_edge"] = [pop(_perimeter(_tear_hexagons(z, z, u, rr)[0]), s.tear_per_100um2)]
    flakes = []
    for rate, size in (
        (s.bilayer_per_100um2, s.bilayer_size_um),
        (s.few_layer_per_100um2, s.few_layer_size_um),
        (s.multilayer_per_100um2, s.multilayer_size_um),
    ):
        rr = log_uniform(u[:, 0], *size) / 2
        v = _hexagons(z, z, u[:, 2] * math.pi / 3, rr[:, None] * (0.5 + 0.5 * u[:, 3:9]))
        flakes.append(pop(_perimeter(v), rate))
    gen["film_edge"] = flakes
    rules = [r for r in s.associations if r.rate > 0.0]
    for g in range(s.association_generations):
        nxt: dict[str, list[dict[str, Any]]] = {}
        for ri, r in enumerate(rules):
            for p in gen.get(r.parent, []):
                ok = p["size"] >= r.min_parent_size_um
                if r.parent == "wrinkle":
                    ok = ok & (p["height"] >= r.min_parent_height_nm)
                    if r.child == "collapse":
                        ok = ok & p["standing"]
                if r.parent == "fold":
                    if r.parent_form != "any":
                        ok = ok & (p["pleat"] == (r.parent_form == "pleat"))
                    if r.max_parent_width_um is not None:
                        ok = ok & (p["width"] <= r.max_parent_width_um)
                lam = s.association_scale * r.rate
                if r.placement == "along":
                    mean = _capped_mean(lam * p["size"], r.max_per_parent)
                else:
                    ends = 2.0 if r.placement == "ends" else 1.0
                    mean = ends * _capped_mean(np.full(p["size"].size, lam), r.max_per_parent)
                mean = np.where(ok, mean, 0.0)
                out[r.name] += float(np.sum(p["w"] * mean))
                if r.child not in _PARENT_CHILDREN or g + 1 >= s.association_generations:
                    continue
                m = p["size"].size
                uc = uniform_cols(hash_ints(0xC41D, np.arange(m), g, ri), 4)
                if r.size_um is not None:
                    size = log_uniform(uc[:, 0], *r.size_um)
                elif r.size_fraction is not None:
                    flo, fhi = r.size_fraction
                    size = (flo + (fhi - flo) * uc[:, 0]) * p["size"]
                else:
                    size = log_uniform(uc[:, 0], *getattr(s, _CHILD_SIZE[r.child]))
                child = {"size": size, "w": p["w"] * mean}
                if r.child == "wrinkle":
                    if r.height_fraction is not None:
                        flo, fhi = r.height_fraction
                        hgt = (flo + (fhi - flo) * uc[:, 1]) * p.get("hscale", z[:m])
                    else:
                        hgt = log_uniform(uc[:, 1], *(r.height_nm or s.wrinkle_height_nm))
                    cf = (s.wrinkle_collapsed_fraction if r.collapsed_fraction is None
                          else r.collapsed_fraction)  # fmt: skip
                    child.update(height=hgt, hscale=hgt,
                                 standing=uc[:, 2] >= _collapse_p(s, hgt * _NM, cf))
                else:
                    wd = log_uniform(uc[:, 1], *(r.width_um or s.fold_width_um))
                    child.update(width=wd, hscale=wd * 1e3, pleat=np.full(m, r.form == "pleat"))
                nxt.setdefault(r.child, []).append(child)
        gen = nxt
    return out


# ---------------------------------------------------------------------------------------------
# small geometry
# ---------------------------------------------------------------------------------------------


def _tear_hexagons(
    x: np.ndarray, y: np.ndarray, u: np.ndarray, r: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tears' hexagons from their uniforms 1..6 and size r: (vertices, theta, offsets)."""
    hk = np.empty((x.size, 6))
    hk[:, 0] = hk[:, 3] = r * (0.15 + 0.85 * u[:, 1])  # a crack: two close, parallel sides
    hk[:, [1, 2, 4, 5]] = r[:, None] * (0.95 + 0.05 * u[:, 2:6])
    theta = u[:, 6] * math.pi / 3
    return _hexagons(x, y, theta, hk), theta, hk


def _sinc(z: float) -> float:
    """sin(z) / z."""
    return 1.0 if abs(z) < 1e-12 else math.sin(z) / z


def _bessel_j1(x: float) -> float:
    """J1(x) by its power series (x <= ~30 here: hole radius over pitch times 2 pi n)."""
    term = x / 2.0
    total = term
    q = -(x * x) / 4.0
    for k in range(1, 200):
        term *= q / (k * (k + 1))
        total += term
        if abs(term) < 1e-17 * max(1.0, abs(total)):
            break
    return total


def _layers_class(total: int) -> str:
    if total <= 1:
        return "film_1L"
    if total == 2:
        return "film_2L"
    if total <= 5:
        return "film_few"
    return "flake_multi"


# --- convex polygons with labelled edges (tears and square-level holes in the film) ---------


@dataclass
class _Treatment:
    """A scroll, curl or edge fold along some planes of a film hole."""

    kind: str  # "scroll" | "curl" | "fold"
    planes: set[int]
    mu: float  # line mass per unit length, amount (layers) x metres
    delta: float  # line offset from the retracted edge, + into the film (m)
    width: float  # cross-section support (m)
    profile: raster.Profile  # one-layer shape
    scale: float  # layers
    attrs: dict[str, Any]


@dataclass
class _FilmHole:
    """A convex hole in the film, retracted where its edges rolled, with its edge lines."""

    original: list[tuple[float, float, int]]
    retracted: list[tuple[float, float, int]]
    lines: list[tuple[np.ndarray, _Treatment]]


def _solve_hole(planes: list[_Plane], treatments: list[_Treatment], layers: float) -> _FilmHole:
    """Retract treated edges so that the film removed equals the treated lines' mass."""
    original = _convex(planes)
    if not treatments or len(original) < 3:
        return _FilmHole(original, original, [])
    a0 = _poly_area(original)
    base = [p.h for p in planes]
    retract = {}
    for tr in treatments:
        for k in tr.planes:
            retract[k] = retract.get(k, 0.0) + tr.mu / layers

    def build(s: float) -> tuple[list[tuple[float, float, int]], list, float]:
        for k, pl in enumerate(planes):
            pl.h = base[k] + s * retract.get(k, 0.0)
        poly = _convex(planes)
        lines = []
        mass = 0.0
        for tr in treatments:
            for v in _offset_chains(poly, planes, tr.planes, tr.delta):
                lines.append((v, tr))
                mass += tr.mu * _polyline_length(v)
        return poly, lines, layers * (_poly_area(poly) - a0) - mass

    # f(s) = film removed - film held, increasing in s; f(0) <= 0 (nothing retracted yet).
    # A bracketed secant (Illinois) finds its root even where a short treated edge is
    # pushed past a neighbour and leaves the polygon, which makes f flat or kinked.
    _, lines, f_lo = build(0.0)
    if f_lo >= 0.0:  # the treated edges hold no film here (cut off by the box): no lines
        for k, pl in enumerate(planes):
            pl.h = base[k]
        return _FilmHole(original, original, [])
    tol = 1e-6 * -f_lo
    lo, hi = 0.0, 1.0
    f_hi = build(hi)[2]
    while f_hi < 0.0 and hi < 64.0:
        lo, f_lo = hi, f_hi
        hi *= 2.0
        f_hi = build(hi)[2]
    root, side = hi, 0
    for _ in range(40):
        if abs(f_hi) <= tol or hi - lo <= 1e-12 * hi:
            root = hi
            break
        sm = hi - f_hi * (hi - lo) / (f_hi - f_lo)
        fm = build(sm)[2]
        if abs(fm) <= tol:
            root = sm
            break
        if fm > 0.0:
            hi, f_hi = sm, fm
            f_lo = f_lo * 0.5 if side == 1 else f_lo
            side = 1
        else:
            lo, f_lo = sm, fm
            f_hi = f_hi * 0.5 if side == -1 else f_hi
            side = -1
    poly, lines, _ = build(root)
    for k, pl in enumerate(planes):
        pl.h = base[k]
    return _FilmHole(original, poly, lines)


# ---------------------------------------------------------------------------------------------
# associations: parents and their children
# ---------------------------------------------------------------------------------------------


@dataclass
class _Parents:
    """Features of one kind that may have associated children (``_Render._children``).

    Line parents are segments ``sa`` -> ``sb`` (world metres), grouped by parent
    (``first``, ``nseg``); ``nsign`` says which normal is the positive side (+1 left
    of the segments' direction, -1 right) and ``edge`` how far the parent's edge lies
    from its line (a fold's strip: a flap's width either side, a pleat's half width).
    Round parents (bubbles) have ``centre`` and ``radius``. ``size`` is the length,
    perimeter or diameter a size fraction refers to, ``hscale`` the height a height
    fraction refers to (m: a fold's width, a wrinkle's or bubble's height); ``box``
    (x0, y0, x1, y1) bounds where a child's anchor may lie (a tear stops at its
    square's bars). Folds carry their width and whether they are pleats; wrinkles
    their polyline, height and whether they stand and are drawn as a polyline at this
    pixel size. ``gen`` is the generation (0: free features; children of generation g
    that have children of their own are parents of generation g).
    """

    kind: str
    h: np.ndarray
    ids: np.ndarray
    film: np.ndarray
    size: np.ndarray
    sa: np.ndarray | None = None
    sb: np.ndarray | None = None
    first: np.ndarray | None = None
    nseg: np.ndarray | None = None
    nsign: float = 1.0
    edge: np.ndarray | None = None
    centre: np.ndarray | None = None
    radius: np.ndarray | None = None
    box: np.ndarray | None = None
    height: np.ndarray | None = None
    standing: np.ndarray | None = None
    verts: np.ndarray | None = None
    drawn: np.ndarray | None = None
    width: np.ndarray | None = None
    pleat: np.ndarray | None = None
    hscale: np.ndarray | None = None
    gen: int = 0


@dataclass
class _Kids:
    """One rule's children of one batch of parents: which parent, hash, uniforms, anchor
    (world metres), heading (rad), size (metres) and side (+1 / -1)."""

    rule: AssociationRule
    parents: _Parents
    par: np.ndarray
    h: np.ndarray
    u: np.ndarray
    anchor: np.ndarray
    phi: np.ndarray
    size: np.ndarray
    side: np.ndarray
    gen: int = 1

    def take(self, m: np.ndarray) -> _Kids:
        return _Kids(
            self.rule,
            self.parents,
            *(v[m] for v in (self.par, self.h, self.u, self.anchor, self.phi, self.size)),
            self.side[m],
            self.gen,
        )

    def attrs(self, k: int) -> dict[str, Any]:
        """The relation a child's label records: its parent's instance id, the rule and the
        child's generation (1: a free feature's child)."""
        return {
            "assoc_parent": int(self.parents.ids[self.par[k]]),
            "assoc_rule": self.rule.name,
            "assoc_parent_kind": self.rule.parent,
            "assoc_generation": self.gen,
        }


def _local_cum(seg_len: np.ndarray, nseg: np.ndarray) -> np.ndarray:
    """Arc length at the start of every segment of segment-grouped parents, from each
    parent's own start, with each parent's total after its last segment: parent i's
    values are out[first_i + i : first_i + i + nseg_i + 1]. Summed per parent, in order,
    so a parent's numbers do not depend on the other parents in its batch."""
    n = nseg.size
    out = np.zeros(seg_len.size + n)
    if n and np.all(nseg == nseg[0]):
        m = int(nseg[0])
        rows = np.zeros((n, m + 1))
        rows[:, 1:] = np.cumsum(seg_len.reshape(n, m), axis=1)
        return rows.ravel()
    a = 0
    for i, m in enumerate(nseg.tolist()):
        out[a + i + 1 : a + i + m + 1] = np.cumsum(seg_len[a : a + m])
        a += m
    return out


def _slots(base: np.ndarray, cnt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(parent index, child hash) of ``cnt[i]`` children of each hashed parent ``base[i]``."""
    par = np.repeat(np.arange(cnt.size), cnt)
    slot = np.arange(par.size) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    return par, _child_hash(base[par], slot)


def _polyline_at_many(v: np.ndarray, cum: np.ndarray, s: np.ndarray) -> np.ndarray:
    """:func:`_polyline_at` at several arc lengths per polyline: s (n, m) -> (n, m, 2)."""
    return np.stack([_polyline_at(v, cum, s[:, j]) for j in range(s.shape[1])], axis=1)


def _hits_strip(pts: np.ndarray, a: np.ndarray, b: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """Whether polylines (n, k, 2) enter the strips of fold lines a -> b (n, 2): the
    rectangle along the line, ``edge`` (n,) to either side of it, shrunk by a hair so a
    child that starts on the strip's boundary (at a fold's end, at a zero offset) and
    leaves it does not count (Liang-Barsky clipping of every segment)."""
    d = b - a
    half = 0.5 * np.hypot(d[:, 0], d[:, 1])
    t = d / np.maximum(2.0 * half, 1e-30)[:, None]
    c = 0.5 * (a + b)
    rel = pts - c[:, None, :]
    pu = rel[..., 0] * t[:, None, 0] + rel[..., 1] * t[:, None, 1]
    pv = -rel[..., 0] * t[:, None, 1] + rel[..., 1] * t[:, None, 0]
    eps = 1e-3 * np.minimum(half, edge) + 1e-10
    lo_u, hi_u = (-half + eps)[:, None], (half - eps)[:, None]
    lo_v, hi_v = (-edge + eps)[:, None], (edge - eps)[:, None]
    u0, u1, v0, v1 = pu[:, :-1], pu[:, 1:], pv[:, :-1], pv[:, 1:]
    t_in = np.zeros(u0.shape)
    t_out = np.ones(u0.shape)
    ok = np.ones(u0.shape, dtype=bool)
    for p0, p1, lo, hi in ((u0, u1, lo_u, hi_u), (v0, v1, lo_v, hi_v)):
        dd = p1 - p0
        flat = np.abs(dd) < 1e-30
        ok &= ~flat | ((p0 > lo) & (p0 < hi))
        with np.errstate(divide="ignore", invalid="ignore"):
            ta = (lo - p0) / dd
            tb = (hi - p0) / dd
        t_in = np.where(flat, t_in, np.maximum(t_in, np.minimum(ta, tb)))
        t_out = np.where(flat, t_out, np.minimum(t_out, np.maximum(ta, tb)))
    return np.any(ok & (t_in < t_out), axis=1)


def _line_parents(
    kind: str,
    h: np.ndarray,
    ids: np.ndarray,
    film: np.ndarray,
    lines: np.ndarray,
    closed: bool,
    nsign: float,
    size: np.ndarray | None = None,
    **extra: Any,
) -> _Parents:
    """Parents made of polylines (n, k, 2), or of closed polygons (``closed``)."""
    n = lines.shape[0]
    if closed:
        a, b = lines, np.roll(lines, -1, axis=1)
    else:
        a, b = lines[:, :-1], lines[:, 1:]
    m = a.shape[1]
    seg_len = np.hypot(*(b - a).transpose(2, 0, 1))
    return _Parents(
        kind,
        h,
        ids,
        film,
        seg_len.sum(axis=1) if size is None else size,
        a.reshape(-1, 2),
        b.reshape(-1, 2),
        np.arange(n, dtype=np.int64) * m,
        np.full(n, m, dtype=np.int64),
        nsign,
        **extra,
    )


# ---------------------------------------------------------------------------------------------
# carriers
# ---------------------------------------------------------------------------------------------


class _Mesh:
    """A Cu mesh grid: bars along the world axes at a hashed origin, a solid rim, a disc."""

    kind = "mesh"

    def __init__(self, s: FilmsOnGridSpec, key: int) -> None:
        self.pitch = 25.4e-3 / s.mesh_per_inch
        self.bar = s.bar_width_um * _UM
        u = uniform_cols(hash_ints(key, 1), 2)[0]
        self.x0 = float(u[0]) * self.pitch
        self.y0 = float(u[1]) * self.pitch
        self.r_out = s.disc_diameter_um * _UM / 2
        self.r_in = self.r_out - s.rim_width_um * _UM

    def cell_of(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.floor((x - self.x0) / self.pitch).astype(np.int64),
            np.floor((y - self.y0) / self.pitch).astype(np.int64),
        )

    def open_box(self, i: Any, j: Any) -> tuple[Any, Any, Any, Any]:
        w2 = self.bar / 2
        return (
            self.x0 + i * self.pitch + w2,
            self.y0 + j * self.pitch + w2,
            self.x0 + (i + 1) * self.pitch - w2,
            self.y0 + (j + 1) * self.pitch - w2,
        )

    def full_box(self, i: int, j: int) -> tuple[float, float, float, float]:
        return (
            self.x0 + i * self.pitch,
            self.y0 + j * self.pitch,
            self.x0 + (i + 1) * self.pitch,
            self.y0 + (j + 1) * self.pitch,
        )

    def cell_valid(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        x0, y0, x1, y1 = self.open_box(i, j)
        dx = np.maximum(np.maximum(x0, -x1), 0.0)
        dy = np.maximum(np.maximum(y0, -y1), 0.0)
        return np.hypot(dx, dy) < self.r_in

    def cell_range(self, b: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
        return (
            math.floor((b[0] - self.x0) / self.pitch),
            math.floor((b[1] - self.y0) / self.pitch),
            math.floor((b[2] - self.x0) / self.pitch),
            math.floor((b[3] - self.y0) / self.pitch),
        )

    def coverage(
        self, grid: Grid, x: np.ndarray, y: np.ndarray, d_out: np.ndarray, d_in: np.ndarray
    ) -> np.ndarray:
        a, b = _pixel_projection(grid)
        cx = _periodic_bar_cov(x - self.x0, self.pitch, self.bar, a, b)
        cy = _periodic_bar_cov(y - self.y0, self.pitch, self.bar, a, b)
        return ((1.0 - cx) * (1.0 - cy)).astype(np.float32) * d_in


class _Chip:
    """A Si frame (a disc here) with an n x n array of square SiNx windows at its centre."""

    kind = "chip"

    def __init__(self, s: FilmsOnGridSpec, key: int) -> None:
        del key
        self.n = int(s.chip_windows)
        self.win = s.chip_window_um * _UM
        self.pitch = s.chip_window_pitch_um * _UM
        self.r_out = s.disc_diameter_um * _UM / 2
        self.r_in = self.r_out
        self._off = (self.n - 1) / 2.0

    def _centre(self, k: Any) -> Any:
        return (k - self._off) * self.pitch

    def cell_of(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.round(x / self.pitch + self._off).astype(np.int64),
            np.round(y / self.pitch + self._off).astype(np.int64),
        )

    def open_box(self, i: Any, j: Any) -> tuple[Any, Any, Any, Any]:
        w2 = self.win / 2
        cx, cy = self._centre(i), self._centre(j)
        return cx - w2, cy - w2, cx + w2, cy + w2

    def full_box(self, i: int, j: int) -> tuple[float, float, float, float]:
        q2 = self.pitch / 2
        cx, cy = self._centre(i), self._centre(j)
        return cx - q2, cy - q2, cx + q2, cy + q2

    def cell_valid(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        return (i >= 0) & (i < self.n) & (j >= 0) & (j < self.n)

    def cell_range(self, b: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
        def k(v: float) -> int:
            return min(max(round(v / self.pitch + self._off), 0), self.n - 1)

        return k(b[0]), k(b[1]), k(b[2]), k(b[3])

    def coverage(
        self, grid: Grid, x: np.ndarray, y: np.ndarray, d_out: np.ndarray, d_in: np.ndarray
    ) -> np.ndarray:
        del d_in
        a, b = _pixel_projection(grid)
        cx = _window_cov(x, self.n, self.win, self.pitch, a, b)
        cy = _window_cov(y, self.n, self.win, self.pitch, a, b)
        return np.minimum((cx * cy).astype(np.float32), d_out)


# ---------------------------------------------------------------------------------------------
# the world
# ---------------------------------------------------------------------------------------------


@dataclass
class _CellStates:
    """Hashed per-cell state, vectorised over cells (i, j)."""

    i: np.ndarray
    j: np.ndarray
    valid: np.ndarray
    film: np.ndarray
    broken: np.ndarray
    torn: np.ndarray
    support_factor: np.ndarray
    dirt: np.ndarray
    n_contam: np.ndarray
    scan_angle: np.ndarray
    h: np.ndarray


class FilmsOnGrid(_Keyed):
    """A seeded films-on-grid specimen (see the module docstring); implements ``World``."""

    TAG = "films_on_grid"

    def __init__(
        self, seed: int, spec: FilmsOnGridSpec | Mapping[str, Any] | None = None, *,
        tag: str = TAG,
    ) -> None:  # fmt: skip
        if spec is None:
            spec = FilmsOnGridSpec()
        elif isinstance(spec, Mapping):
            spec = FilmsOnGridSpec.from_dict(spec)
        self.seed = int(seed)
        #: The hash namespace (``_Keyed``): the carrier, the hole lattice, the support-film
        #: plan and every ``key`` hash under it, so two films units of one scene differ.
        self.tag = tag
        self.spec = spec
        s = spec
        self._key = hash_key(self.seed, self.tag)
        self._carrier: Any
        if s.carrier == "window_grid":  # never reached: see _CARRIERS
            from ._film_chips import ChipsCarrier

            # The chip keys' tag is derived from this world's, so that two window-grid films
            # units of one scene draw their own chips.
            self._carrier = ChipsCarrier(self.seed, s, tag=f"{self.tag}/window_grid")
        else:
            self._carrier = _Mesh(s, self._key) if s.carrier == "mesh" else _Chip(s, self._key)
        self.support_phase = "a-C" if s.carrier == "mesh" else "SiNx"
        self.support_cls = "support_aC" if s.carrier == "mesh" else "support_SiNx"
        self.support_nm = s.support_nm if s.carrier == "mesh" else s.membrane_nm
        if s.carrier == "window_grid":  # the chip's own membrane is the support
            self.support_phase, self.support_cls = s.membrane_phase, "membrane"
            self.support_nm = 0.0
        # --- grid catalogue ---
        if s.carrier == "catalogue":
            self._carrier = _grids.CatalogueCarrier(s, self._key)  # type: ignore[assignment]
            self.support_phase, self.support_cls = "a-C", "support_aC"
            self.support_nm = s.support_nm
            # a wide-open grid's continuous film is Formvar or carbon
            if s.support == "continuous" and s.support_film is None and wide_opening(s):
                self.support_phase = s.wide_opening_support_phase
                self.support_cls = WIDE_OPENING_PHASES[self.support_phase]
        # --- end grid catalogue ---
        self.layers = int(s.film_layers)
        self.shell_m = self.layers * _unit_nm(s.film_phase) * _NM
        #: The farthest a free feature reaches from its anchor, and with associations the
        #: farthest a child reaches from its parent's anchor too: what a view must visit.
        self.base_reach_m = _reach_m(s)
        u = uniform_cols(hash_ints(self._key, 2), 3)[0]
        self.hole_angle = float(u[0]) * math.pi / 2
        self.hole_origin = (
            float(u[1]) * s.hole_pitch_um * _UM,
            float(u[2]) * s.hole_pitch_um * _UM,
        )
        self._k: dict[str, int] = {}
        self._placement: np.ndarray | None = None
        self.lacey_seed = int(self.key("lacey") & 0x7FFFFFFF)
        self.mottle_seed = int(self.key("mottle") & 0x7FFFFFFF)
        # the active rules (rate > 0, scale > 0), each with its own hash key (from its NAME:
        # renaming a rule redraws its children), and how far each parent kind's children reach
        self.assoc: list[tuple[AssociationRule, int]] = []
        self.assoc_margin: dict[str, float] = {}
        #: (kind, generation) -> how far that parent's descendants reach beyond it (m)
        self.gen_margin: dict[tuple[str, int], float] = {}
        if s.association_scale > 0.0:
            for r in s.associations:
                if r.rate > 0.0:
                    self.assoc.append((r, self.key("assoc:" + r.name)))
            self.gen_margin = _generation_margins(s, [r for r, _ in self.assoc])
            for r, _ in self.assoc:
                self.assoc_margin[r.parent] = self.gen_margin[(r.parent, 0)]
        reach = self.base_reach_m
        for kind, m in self.assoc_margin.items():
            reach = max(reach, _parent_reach(s, kind) + m + 0.5 * _UM)
        if reach > max(self.base_reach_m, s.disc_diameter_um * _UM):
            raise ValueError(
                f"the association rules reach {reach / _UM:.0f} um from their parents, farther "
                f"than the {s.disc_diameter_um:g} um disc: every view would visit all of it"
            )
        self.reach_m = reach
        # films on chips and TMD morphologies (worlds/_tmd.py): off at the defaults
        self.morph_on = _tmd.active(s)
        self.stacks = _tmd.build_stacks(self) if s.film_extent == "flakes" else []
        # support films: a support-film product's plan (None without one); it sets
        # the support's phase, class and thickness
        self.sf_plan = _supports.init_world(self)

    @property
    def crumple_mean_layers(self) -> float:
        """Mean excess film (layers) crumples add to suspended film: rate x E[cluster mass].

        A cluster is a ridge of length L (log-uniform) and on average max / 2 branches of
        0.55 L, each a standing ridge of height h (log-uniform) holding 2 h of film.
        """
        return self._crumple_layers(self.spec.crumple_per_100um2)

    @property
    def crumple_supported_mean_layers(self) -> float:
        """The same for the crumples of supported film (``crumple_supported_per_100um2``)."""
        return self._crumple_layers(self.spec.crumple_supported_per_100um2)

    def _crumple_layers(self, rate_per_100um2: float) -> float:
        s = self.spec

        def mean_log_uniform(lo: float, hi: float) -> float:
            return lo if hi <= lo else (hi - lo) / math.log(hi / lo)

        branches = s.crumple_branches_max / 2  # 0 .. max, equally likely
        length = mean_log_uniform(*s.crumple_length_um) * _UM * (1.0 + branches * 0.55)
        height = mean_log_uniform(*s.crumple_height_nm) * _NM
        return rate_per_100um2 * _PER_100UM2 * length * 2.0 * height * self.layers

    # --- World protocol -----------------------------------------------------------------

    def phases(self) -> tuple[str, ...]:
        keys = []
        if self.spec.support != "none":
            keys.append(self.support_phase)
        keys += [self.spec.film_phase, "hydrocarbon", "PMMA", self.spec.particle_phase]
        if self.morph_on:  # films on chips and TMD morphologies
            keys += _tmd.extra_phases(self.spec)
            if self.spec.carrier == "window_grid":
                keys += list(self._carrier.chip.phases())
        if self.sf_plan is not None:  # support films
            keys += _supports.extra_phases(self)
        return tuple(dict.fromkeys(keys))

    def extent_m(self) -> tuple[float, float, float, float]:
        r = self._carrier.r_out
        return (-r, -r, r, r)

    def render(self, grid: Grid) -> MaterialMap:
        if self.spec.carrier == "window_grid":
            from ._film_chips import ChipsRender

            return ChipsRender(self, grid).run_and_release()
        return _Render(self, grid).run_and_release()

    # --- where things are (for generators placing views, and for tests) -----------------

    def cell_of(self, x_m: Any, y_m: Any) -> tuple[np.ndarray, np.ndarray]:
        """Indices (i, j) of the square (mesh) or window (chip) cell holding world points."""
        x = np.atleast_1d(np.asarray(x_m, dtype=np.float64))
        y = np.atleast_1d(np.asarray(y_m, dtype=np.float64))
        return self._carrier.cell_of(x, y)

    def open_box(self, i: int, j: int) -> tuple[float, float, float, float]:
        """World box (x0, y0, x1, y1) of cell (i, j)'s open area (between its bars)."""
        return tuple(float(v) for v in self._carrier.open_box(i, j))  # type: ignore[return-value]

    def cell_valid(self, i: Any, j: Any) -> np.ndarray:
        """Whether cells are open: inside the rim (mesh) or one of the windows (chip)."""
        return self._carrier.cell_valid(np.asarray(i), np.asarray(j))

    def placement_boxes(self) -> np.ndarray:
        """Open boxes (x0, y0, x1, y1) of every valid cell, float64 (n, 4): where to look.

        The optional placement hook of ``worlds.base``: a generator centres views
        in these (squares between the bars, chip windows) instead of over the
        whole disc, most of which is bar, rim or bare frame at small fields.
        Cells the rim cuts are included whole; the generator's opacity check
        redraws a centre that lands on the rim.
        """
        if self.spec.carrier == "window_grid":
            return self._carrier.placement(self.spec.placement_hole_weight,
                                           self.spec.placement_glyph_weight)[0]  # fmt: skip
        if self._placement is None:
            r = self._carrier.r_out
            i0, j0, i1, j1 = self._carrier.cell_range((-r, -r, r, r))
            ii, jj = np.meshgrid(
                np.arange(i0, i1 + 1, dtype=np.int64), np.arange(j0, j1 + 1, dtype=np.int64)
            )
            ii, jj = ii.ravel(), jj.ravel()
            ok = self._carrier.cell_valid(ii, jj)
            boxes = np.stack(self._carrier.open_box(ii[ok], jj[ok]), axis=1)
            self._placement = np.ascontiguousarray(boxes, dtype=np.float64)
        return self._placement.copy()

    def placement_weights(self) -> np.ndarray:
        """The optional placement weights of ``worlds.base``: on a window grid the
        perforation blocks take ``placement_hole_weight`` of the views (operators look at
        the holes); on the other carriers each box's area, which is what the generator uses
        without weights (the same arithmetic, so the same draws)."""
        if self.spec.carrier == "window_grid":
            return self._carrier.placement(self.spec.placement_hole_weight,
                                           self.spec.placement_glyph_weight)[1]  # fmt: skip
        b = self.placement_boxes()
        return (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])

    # --- hashed state -------------------------------------------------------------------

    def cell_states(self, i: np.ndarray, j: np.ndarray) -> _CellStates:
        s = self.spec
        i = np.asarray(i, dtype=np.int64)
        j = np.asarray(j, dtype=np.int64)
        h = hash_ints(self.key("cell"), i, j)
        u = uniform_cols(h, 7)
        valid = self._carrier.cell_valid(i, j)
        cv = s.support_thickness_cv
        film = valid & (u[:, 0] >= s.square_film_missing_fraction)
        broken = valid & (u[:, 1] < s.square_broken_fraction)
        if s.film_extent == "flakes":  # the stacks are the film: no square goes without
            film = valid
        if s.carrier == "window_grid":  # the chip breaks its own windows
            broken = np.zeros_like(valid)
        return _CellStates(
            i=i,
            j=j,
            valid=valid,
            film=film,
            broken=broken,
            torn=valid & (u[:, 2] < s.square_torn_fraction),
            support_factor=1.0 + cv * math.sqrt(3.0) * (2.0 * u[:, 3] - 1.0),
            dirt=u[:, 4],
            n_contam=poisson_counts(u[:, 5], s.contamination_per_square),
            scan_angle=u[:, 6] * math.pi,
            h=h,
        )

    def treatment(self, u: np.ndarray, planes: set[int]) -> _Treatment | None:
        """An edge treatment from three uniforms (kind, size, turns), or None (straight)."""
        s = self.spec
        lay = float(self.layers)
        p_s, p_c, p_f = s.edge_scroll_fraction, s.edge_curl_fraction, s.edge_fold_fraction
        # a shell (or a curl's wall) is the whole film: its layers at the film's own spacing
        shell = self.shell_m
        if u[0] < p_s:
            d = float(log_uniform(u[1], *s.scroll_diameter_nm)) * _NM
            n_max = min(int(s.scroll_turns[1]), max(1, int(d / (2 * shell))))
            n_lo = min(int(s.scroll_turns[0]), n_max)
            n = int(_int_uniform(np.array(u[2]), n_lo, n_max))
            mu1 = math.pi * n * (d - n * shell)  # 2 pi sum of the shells' radii
            prof = raster.scroll_profile(d, n, layer_spacing_m=shell)
            return _Treatment(
                "scroll",
                planes,
                mu1 * lay,
                -d / 2,
                d,
                prof,
                lay,
                {"diameter_nm": d / _NM, "turns": n, "line_mass_layer_nm": mu1 * lay / _NM},
            )
        if u[0] < p_s + p_c:
            b = float(log_uniform(u[1], *s.curl_diameter_nm)) * _NM
            prof = raster.curl_profile(b, layer_spacing_m=shell, side=1)
            mu1 = prof.line_mass
            return _Treatment(
                "curl",
                planes,
                mu1 * lay,
                0.0,
                prof.hi_m - prof.lo_m,
                prof,
                lay,
                {"diameter_nm": b / _NM, "line_mass_layer_nm": mu1 * lay / _NM},
            )
        if u[0] < p_s + p_c + p_f:
            w = float(log_uniform(u[1], *s.edge_fold_width_um)) * _UM
            prof = raster.ramp_profile(w, 1.0)
            return _Treatment(
                "fold",
                planes,
                w * lay,
                w / 2,
                w,
                prof,
                lay,
                {"width_nm": w / _NM, "layers": self.layers, "line_mass_layer_nm": w * lay / _NM},
            )
        return None


# ---------------------------------------------------------------------------------------------
# one render
# ---------------------------------------------------------------------------------------------


class _Render(_RenderBase):
    """Everything one view needs; ``run`` returns its MaterialMap."""

    def __init__(self, world: FilmsOnGrid, grid: Grid) -> None:
        self.w = world
        self.s = world.spec
        self.g = grid
        self.p = grid.pixel_m
        self.shape = grid.shape
        self.npix = grid.nx * grid.ny
        self.bounds = grid.world_bounds(0.0)
        self.instances: list[Instance] = []
        self.parent_of: dict[int, int] = {}
        self.lines: list[_LineBatch] = []
        self.n_lines = 0
        z = np.zeros(self.npix, dtype=np.float64)
        self.island_area = z.copy()  # extra layers of flakes: more layers, no more sheets
        self.film_area = z.copy()  # extra film that is more SHEET: folds, crumples (x keep)
        self.removal = z.copy()  # film removed by tears and torn squares (coverage)
        self.pmma = z.copy()  # x keep later
        self.hydro_film = z.copy()  # bubbles (x keep later)
        self.hydro_free = z.copy()  # contamination
        #: (first, end) of the contamination marks' held labels
        self.mark_deferred: tuple[int, int] | None = None
        self.particles = z.copy()
        self.particle_cover = z.copy()  # footprint coverage of the particles (compact objects)
        self.crumple_mean = False  # crumples too many to draw: their mean mass instead
        self.crumple_sup_mean = False  # the same, on supported film
        self.deferred: list[tuple[int, int, str, dict, np.ndarray, np.ndarray, bool, Any]] = []
        self.grid_id = instance_id(world.key("grid"), 0)
        self.parent_of[self.grid_id] = 0
        self.damage: dict[tuple[int, int], dict[str, Any]] = {}
        # associations: the parents of each kind on the film, and what was made from them
        self.parents: dict[str, list[_Parents]] = {}
        self.assoc_log: list[dict[str, Any]] = []
        # collapsed stretches of wrinkles (wrinkle ids, start, end along it (m), rule), and
        # the lookup the wrinkles' labels read them through (built once, when first read)
        self.collapse_parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]] = []
        self._collapse_index: tuple[np.ndarray, ...] | None = None
        # films on chips and TMD morphologies (worlds/_tmd.py; None at the defaults), and the
        # support's kind as the steps read it (a window grid's is its perforated membrane)
        self.morph: Any = None
        self.support_kind = world.spec.support

    def collapsed_stretches(self, wid: int) -> tuple[list[tuple[float, float]], str]:
        """The collapsed stretches of wrinkle ``wid`` (start, end along it, m; in order) and
        the rule that made them ("" without any)."""
        if self._collapse_index is None:
            parts = self.collapse_parts
            if not parts:
                self._collapse_index = (np.zeros(0, np.int64),) * 3 + (np.zeros(0, np.int64),)
            else:
                ids = np.concatenate([p[0] for p in parts]).astype(np.int64)
                a = np.concatenate([p[1] for p in parts])
                b = np.concatenate([p[2] for p in parts])
                rule = np.concatenate([np.full(p[0].size, q) for q, p in enumerate(parts)])
                order = np.lexsort((a, ids))
                self._collapse_index = (ids[order], a[order], b[order], rule[order])
        ids, a, b, rule = self._collapse_index
        lo, hi = np.searchsorted(ids, wid, "left"), np.searchsorted(ids, wid, "right")
        if hi == lo:
            return [], ""
        names = sorted({self.collapse_parts[int(q)][3] for q in rule[lo:hi]})
        return [(float(x), float(y)) for x, y in zip(a[lo:hi], b[lo:hi], strict=True)], ",".join(
            names
        )

    # ----- driver -----------------------------------------------------------------------

    def run(self) -> MaterialMap:
        self._coords()
        self._carrier()
        self._cells()
        self._support()
        self._damage_in_view()
        if self.w.morph_on:  # films on chips and TMD morphologies (worlds/_tmd.py)
            self.morph = _tmd.Morph(self)
            self.morph.run()
        self._tile_features()
        self._contamination()
        self._compose()
        compact = {}
        if np.any(self.particles):
            pp = self.s.particle_phase
            compact[pp] = (
                np.minimum(self.particle_cover, 1.0).reshape(self.shape).astype(np.float32),
                self.particles.reshape(self.shape).astype(np.float32),
            )
        instances = attach_to_present(self.instances, self.parent_of)
        if self.w.assoc:
            # whether a child's parent is labelled in this view (it may lie outside it, or
            # be too small to label at this pixel size, as an unresolved fold is)
            present = {inst.id for inst in instances}
            for inst in instances:
                if "assoc_parent" in inst.attrs:
                    inst.attrs["assoc_parent_present"] = int(inst.attrs["assoc_parent"] in present)
        return CompactMaterialMap(
            grid=self.g,
            amounts=self.amounts,
            opaque=self.opaque,
            instances=instances,
            compact=compact,
            footprints=_supports.footprints(self),  # support films
        )

    def release(self) -> None:
        # read from the attributes, so a second release (they are gone) is a no-op too
        m = self.__dict__.get("morph")
        if m is not None:  # it reads itself back too (worlds/_tmd.py)
            m.release()
        super().release()

    # ----- geometry of the view ---------------------------------------------------------

    def _carrier(self) -> None:
        c = self.w._carrier
        if c.kind == "catalogue":  # grid catalogue: it draws its own outline, bars and marks
            c.carrier_view(self)  # type: ignore[union-attr]
            return
        self.d_out = self._disc(c.r_out)
        self.d_in = self.d_out if c.r_in >= c.r_out else self._disc(c.r_in)
        self.open = c.coverage(self.g, self.X, self.Y, self.d_out, self.d_in)
        self.opaque = np.clip(self.d_out - self.open, 0.0, 1.0).astype(np.float32)
        self.open_flat = self.open.ravel()
        pix = np.flatnonzero(self.opaque.ravel() > 1e-6)
        attrs: dict[str, Any] = {"kind": c.kind}
        if isinstance(c, _Mesh):
            attrs.update(
                mesh_per_inch=self.s.mesh_per_inch,
                bar_width_um=self.s.bar_width_um,
                pitch_um=c.pitch / _UM,
            )
        self._add(self.grid_id, 0, "grid_bar", attrs, pix, self.opaque.ravel()[pix])

    # ----- cells (squares or windows) ---------------------------------------------------

    def _cells(self) -> None:
        c = self.w._carrier
        i0, j0, i1, j1 = c.cell_range(self.bounds)
        self.ci0, self.cj0 = i0, j0
        self.ni, self.nj = max(i1 - i0 + 1, 0), max(j1 - j0 + 1, 0)
        ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij")
        self.st = st = self.w.cell_states(ii.ravel(), jj.ravel())
        pi, pj = c.cell_of(self.X.ravel(), self.Y.ravel())
        ok = (pi >= i0) & (pi <= i1) & (pj >= j0) & (pj <= j1)
        cell = np.where(ok, (pi - i0) * self.nj + (pj - j0), -1)
        good = cell >= 0
        good[good] = st.valid[cell[good]]
        self.cell_px = np.where(good, cell, -1).astype(np.int32)
        self.sq_id = self.w.ids("square", st.i, st.j)
        self.sup_id = self.w.ids("support", st.i, st.j)
        self.film_id = self.w.ids("film", st.i, st.j)
        has_support = self.s.support != "none"
        for k in np.flatnonzero(st.valid):
            sq, sup, film = int(self.sq_id[k]), int(self.sup_id[k]), int(self.film_id[k])
            self.parent_of[sq] = self.grid_id
            self.parent_of[sup] = sq
            self.parent_of[film] = sup if has_support else sq

    def _film_ids(self, i: np.ndarray, j: np.ndarray, sel: np.ndarray) -> np.ndarray:
        """Film ids of cells (i, j); selected cells outside the view's table join the tree."""
        film = np.zeros(i.size, dtype=np.int64)
        inside = (i >= self.ci0) & (i < self.ci0 + self.ni) & (j >= self.cj0)
        inside &= j < self.cj0 + self.nj
        k = np.flatnonzero(inside)
        film[k] = self.film_id[(i[k] - self.ci0) * self.nj + (j[k] - self.cj0)]
        out = np.flatnonzero(~inside)
        if out.size:
            film[out] = self.w.ids("film", i[out], j[out])
            reg = out[sel[out]]
            has_support = self.s.support != "none"
            for ci, cj in set(zip(i[reg].tolist(), j[reg].tolist(), strict=True)):
                sq = int(self.w.ids("square", ci, cj)[0])
                sup = int(self.w.ids("support", ci, cj)[0])
                fid = int(self.w.ids("film", ci, cj)[0])
                self.parent_of.setdefault(sq, self.grid_id)
                self.parent_of.setdefault(sup, sq)
                self.parent_of.setdefault(fid, sup if has_support else sq)
        return film

    # ----- support film -----------------------------------------------------------------

    def _support(self) -> None:
        s = self.s
        st = self.st
        n = self.npix
        cell = self.cell_px.ravel()
        incell = cell >= 0
        self.sup_ok = np.zeros(n, dtype=np.float32)  # support present, before holes and damage
        self.sup_factor = np.zeros(n, dtype=np.float32)
        if s.support != "none":
            self.sup_ok[incell] = 1.0
            self.sup_factor[incell] = st.support_factor[cell[incell]]
        self.film_ok = np.zeros(n, dtype=np.float32)
        self.film_ok[incell] = st.film[cell[incell]]
        self.hole_cov = np.zeros(n, dtype=np.float32)
        self.sup_cov = self.sup_ok.copy()  # fraction of the pixel with support material
        self.hole_meta: dict[str, Any] = {}
        if s.support == "holey" and np.any(incell):
            if self.w.sf_plan is not None and self.w.sf_plan.film.base == "lattice":
                _supports.lattice_holes(self)  # support films
            elif s.holes == "regular":
                self._regular_holes()
            else:
                self._random_holes()
            self.sup_cov = self.sup_ok * (1.0 - self.hole_cov)
        elif self.w.sf_plan is not None and s.support == "lacey" and np.any(incell):
            _supports.lacey_net(self)  # support films: a product's rounded net
        elif s.support == "lacey" and np.any(incell):
            lo, hi = s.lacey_strand_nm
            band = texture.cell_network(
                self.g,
                self.w.lacey_seed,
                s.lacey_cell_um * _UM,
                math.sqrt(lo * hi) * _NM,
                math.log(hi / lo) / 4.0,  # log-sd: the range is +-2 sd
                s.lacey_break_fraction,
            )
            self.sup_cov = self.sup_ok * band.ravel()
        if self.w.sf_plan is not None:  # support films: grains, voids, attrs
            _supports.after_support(self)

    def _regular_holes(self) -> None:
        """A lithographic (square) hole lattice, area-averaged in one of three ways.

        - Holes at least two pixels across: per pixel, the distance to the nearest
          node (to the 2 x 2 nodes round it when two holes may share a pixel), a
          one-pixel ramp at the rim with the radius shrunk to keep pi r^2 (its
          per-hole area error is a few percent at 2 px and falls with size).
        - Smaller holes, few enough to count: every hole, as a square of its area
          (exact per hole; the square's corners show only within a pixel or two).
        - Smaller holes, too many to count: the lattice's Fourier series, each
          harmonic damped by the pixel's box transfer (sinc x sinc): the exact area
          average, moire included, truncated where the harmonics fall below 1e-3.
        """
        s = self.s
        g = self.g
        a = s.hole_pitch_um * _UM
        r = s.hole_diameter_um * _UM / 2
        p = self.p
        frac = math.pi * r * r / (a * a)
        a_px, r_px = a / p, r / p
        self.hole_meta = {"open_fraction": frac, "holes_resolved": int(r_px >= 1.0)}
        # lattice coordinates (u, v) of the pixel centres: an origin plus steps per pixel
        ca, sa = math.cos(self.w.hole_angle), math.sin(self.w.hole_angle)
        ox, oy = self.w.hole_origin

        def lat(col: float, row: float) -> tuple[float, float]:
            x, y = g.pixel_to_world(col, row)
            dx, dy = float(x) - ox, float(y) - oy
            return (ca * dx + sa * dy) / a, (-sa * dx + ca * dy) / a

        u0, v0 = lat(0.5, 0.5)
        u1, v1 = lat(1.5, 0.5)
        u2, v2 = lat(0.5, 1.5)
        bu, bv = math.floor(u0), math.floor(v0)
        step = (u1 - u0, v1 - v0, u2 - u0, v2 - v0)  # du/dcol, dv/dcol, du/drow, dv/drow
        if r_px < 1.0:  # a 1-px distance ramp mis-weighs holes this small by up to 13%
            corners_u = [lat(c, rr)[0] for c, rr in ((0, 0), (g.nx, 0), (0, g.ny), (g.nx, g.ny))]
            corners_v = [lat(c, rr)[1] for c, rr in ((0, 0), (g.nx, 0), (0, g.ny), (g.nx, g.ny))]
            iu = np.arange(math.floor(min(corners_u)) - 1, math.ceil(max(corners_u)) + 2)
            iv = np.arange(math.floor(min(corners_v)) - 1, math.ceil(max(corners_v)) + 2)
            if iu.size * iv.size <= _MAX_SPLAT_HOLES:
                gu, gv = (q.ravel() for q in np.meshgrid(iu, iv))
                cx = ox + a * (ca * gu - sa * gv)
                cy = oy + a * (sa * gu + ca * gv)
                # each hole a square of its own area, by exact box overlap: a bilinear splat
                # would filter the lattice with a tent, whose transfer has the wrong sign
                # wherever the moire is strongest
                flat, cov, valid = _box_windows(g, cx, cy, np.full(gu.size, math.sqrt(math.pi) * r))
                hc = np.zeros(self.npix)
                raster.accumulate(hc, flat[valid], cov[valid])
                self.hole_cov = np.minimum(hc, 1.0).astype(np.float32)
            else:
                self.hole_cov = self._lattice_moire(u0 - bu, v0 - bv, step, r / a, frac)
            return
        jj = np.arange(g.nx, dtype=np.float32)[None, :]
        ii = np.arange(g.ny, dtype=np.float32)[:, None]
        u = np.float32(u0 - bu) + np.float32(step[0]) * jj + np.float32(step[2]) * ii
        v = np.float32(v0 - bv) + np.float32(step[1]) * jj + np.float32(step[3]) * ii
        # a 1-px distance ramp adds p^2/12 to a disc's area: shrink r to keep pi r^2
        r_ramp = np.float32(math.sqrt(r_px * r_px - 1.0 / 12.0) + 0.5)
        one_node = a_px >= 2.0 * r_px + 1.5
        if one_node:
            iu, iv = np.round(u), np.round(v)
            du = (u - iu) * np.float32(a_px)
            dv = (v - iv) * np.float32(a_px)
            cov = np.clip(r_ramp - np.sqrt(du * du + dv * dv), 0.0, 1.0)
        else:  # two holes may share a pixel: the 2 x 2 nodes round it
            fu, fv = np.floor(u), np.floor(v)
            cov = np.zeros(g.shape, dtype=np.float32)
            for nu, nv in ((0, 0), (1, 0), (0, 1), (1, 1)):
                du = (u - fu - nu) * np.float32(a_px)
                dv = (v - fv - nv) * np.float32(a_px)
                cov += np.clip(r_ramp - np.sqrt(du * du + dv * dv), 0.0, 1.0)
            np.minimum(cov, 1.0, out=cov)
        self.hole_cov = cov.ravel()
        n_holes = (g.fov_x_m * g.fov_y_m) / (a * a)
        if not one_node or 2 * r_px < _HOLE_INSTANCE_PX or n_holes > _MAX_HOLE_INSTANCES:
            return
        sel = np.flatnonzero((self.hole_cov > 0) & (self.sup_ok > 0) & (self.open_flat > 0))
        if sel.size == 0:
            return
        gu = iu.ravel()[sel].astype(np.int64) + bu
        gv = iv.ravel()[sel].astype(np.int64) + bv
        key = (gu - gu.min()) * (int(gv.max() - gv.min()) + 1) + (gv - gv.min())
        order = np.argsort(key, kind="stable")
        key_s = key[order]
        cut = np.flatnonzero(np.diff(key_s)) + 1
        starts = np.concatenate([[0], cut])
        ends = np.concatenate([cut, [key_s.size]])
        su, sv = gu[order][starts], gv[order][starts]
        ids = self.w.ids("hole", su, sv)
        # each hole belongs to the square its centre lies in
        ci, cj = self.w._carrier.cell_of(ox + a * (ca * su - sa * sv), oy + a * (sa * su + ca * sv))
        sq = self.w.ids("square", ci, cj)
        w_all = self.hole_cov[sel]
        attrs = {"diameter_nm": 2 * r / _NM}
        for k in range(starts.size):
            idx = order[starts[k] : ends[k]]
            self.parent_of[int(ids[k])] = int(sq[k])
            self._defer(int(ids[k]), int(sq[k]), "hole", attrs, sel[idx], w_all[idx])

    def _lattice_moire(
        self,
        u0: float,
        v0: float,
        step: tuple[float, float, float, float],
        rho: float,
        frac: float,
    ) -> np.ndarray:
        """Box-filtered open fraction of a square disc lattice (radius rho in pitches).

        f = f0 + sum over harmonics G = (m, n) of 2 c_G T_G cos(2 pi (m u + n v)), with
        c_G = f0 2 J1(|G| r) / (|G| r) the lattice's Fourier coefficient and T_G the
        pixel's box transfer along the view's axes. Each cosine is separable in the
        pixel indices (u and v are linear in them), so a harmonic costs one outer
        product.
        """
        g = self.g
        du_c, dv_c, du_r, dv_r = step
        amp: list[tuple[float, int, int]] = []
        for m in range(-_MOIRE_ORDER, _MOIRE_ORDER + 1):
            for n in range(_MOIRE_ORDER + 1):
                if n == 0 and m <= 0:
                    continue
                kr = 2.0 * math.pi * math.hypot(m, n) * rho  # |G| r
                c_g = frac * 2.0 * _bessel_j1(kr) / kr
                # phase advance per column and per row (radians): the transfer's arguments
                t = _sinc(math.pi * (m * du_c + n * dv_c)) * _sinc(math.pi * (m * du_r + n * dv_r))
                if abs(2.0 * c_g * t) >= _MOIRE_FLOOR:
                    amp.append((2.0 * c_g * t, m, n))
        amp.sort(key=lambda e: -abs(e[0]))
        out = np.full(g.shape, frac, dtype=np.float64)
        jj = np.arange(g.nx)
        ii = np.arange(g.ny)
        for a_g, m, n in amp[:_MOIRE_MAX_TERMS]:
            ph0 = 2.0 * math.pi * ((m * u0 + n * v0) % 1.0)
            pj = ph0 + 2.0 * math.pi * (m * du_c + n * dv_c) * jj
            pi = 2.0 * math.pi * (m * du_r + n * dv_r) * ii
            out += a_g * (
                np.cos(pi)[:, None] * np.cos(pj)[None, :]
                - np.sin(pi)[:, None] * np.sin(pj)[None, :]
            )
        return np.clip(out, 0.0, 1.0).astype(np.float32).ravel()

    def _random_holes_drawn(self) -> bool:
        """Whether this view draws the random holes one by one; else their open fraction
        (more than ``_MAX_RANDOM_HOLES`` of them, or holes narrower than a pixel)."""
        s = self.s
        sig, r_med, lam = self._random_hole_params()
        r_max = r_med * math.exp(4 * sig)
        bx0, by0, bx1, by1 = self.g.world_bounds(r_max)
        expected = lam * (bx1 - bx0) * (by1 - by0)
        return not (expected > _MAX_RANDOM_HOLES or s.hole_diameter_um * _UM < self.p)

    def _random_holes(self) -> None:
        s = self.s
        g = self.g
        sig, r_med, lam = self._random_hole_params()
        frac = s.hole_open_fraction
        self.hole_meta = {"open_fraction": frac, "holes_resolved": 0}
        r_max = r_med * math.exp(4 * sig)
        bx0, by0, bx1, by1 = g.world_bounds(r_max)
        if not self._random_holes_drawn():
            self.hole_cov[:] = frac
            return
        tx, ty = tiles_overlapping((bx0, by0, bx1, by1), TILE_M)
        x, y, u, hh = self._draw("hole_r", tx, ty, lam, 2)
        # truncated at 4 sigma, so no hole reaches beyond the tiles a view visits
        r = r_med * np.exp(sig * np.clip(_gauss(u[:, 0], u[:, 1]), -4.0, 4.0))
        vis = self._cull(x, y, r)
        x, y, r, hh = x[vis], y[vis], r[vis], hh[vis]
        self.hole_meta["holes_resolved"] = 1
        self.hole_cov = raster.discs_coverage(g, x, y, r).ravel()
        lab = np.flatnonzero(2 * r / self.p >= _HOLE_INSTANCE_PX)
        if lab.size == 0 or lab.size > _MAX_HOLE_INSTANCES:
            return
        pieces = _disc_label_pieces(g, x[lab], y[lab], r[lab])  # the stamp's, view-clipped
        ids = instance_ids(hh[lab])
        ci, cj = self.w._carrier.cell_of(x[lab], y[lab])
        sq = self.w.ids("square", ci, cj)
        for k in range(lab.size):
            pix, cov_k = pieces[k]
            wgt = np.minimum(cov_k, self.hole_cov[pix]) * self.sup_ok[pix]
            self.parent_of[int(ids[k])] = int(sq[k])
            self._defer(
                int(ids[k]),
                int(sq[k]),
                "hole",
                {"diameter_nm": float(2 * r[lab[k]] / _NM)},
                pix,
                wgt,
            )

    # ----- square-level damage (support broken out, film torn across) -------------------

    def _damage_draws(self, i: np.ndarray, j: np.ndarray) -> dict[tuple[int, int], tuple]:
        """The hashed draws of many cells' damage at once: (u_broken, u_torn, ids)."""
        ub = uniform_cols(hash_ints(self.w.key("broken"), i, j), 15)
        ut = uniform_cols(hash_ints(self.w.key("torn"), i, j), 12)
        bid = self.w.ids("broken", i, j)
        tid = self.w.ids("torn", i, j)
        return {
            (int(a), int(b)): (ub[k], ut[k], int(bid[k]), int(tid[k]))
            for k, (a, b) in enumerate(zip(i, j, strict=True))
        }

    def _cell_damage(
        self, i: int, j: int, broken: bool, torn: bool, film: bool, draws: tuple | None = None
    ) -> dict:
        """The broken-support and torn-film holes of one cell: their planes, edge treatments
        and unretracted polygons (hashed, so the same in every view)."""
        if (i, j) in self.damage:
            return self.damage[(i, j)]
        if draws is None:
            draws = self._damage_draws(np.array([i]), np.array([j]))[(i, j)]
        ub, ut, bid, tid = draws
        out: dict[str, Any] = {}
        c = self.w._carrier
        x0, y0, x1, y1 = c.full_box(i, j)
        ox0, oy0, ox1, oy1 = c.open_box(i, j)
        cx, cy = 0.5 * (ox0 + ox1), 0.5 * (oy0 + oy1)
        hw = 0.5 * (ox1 - ox0)
        holes = []
        if broken:
            u = ub
            rb = hw * (0.5 + 0.8 * u[0])
            th = u[1] * math.pi / 3
            ccx = cx + 0.3 * hw * (2 * u[2] - 1)
            ccy = cy + 0.3 * hw * (2 * u[3] - 1)
            hk = rb * (0.6 + 0.4 * u[4:10])
            planes = _box_planes(x0, y0, x1, y1)
            for k in range(6):
                a = th + k * math.pi / 3
                n = (math.cos(a), math.sin(a))
                planes.append(_Plane(n[0], n[1], float(hk[k]) + n[0] * ccx + n[1] * ccy))
            trs = []
            if film:
                start, length = int(u[10] * 6), self._treated_sides(u[11])
                chain = {4 + (start + q) % 6 for q in range(min(length, 6))}
                tr = self.w.treatment(u[12:15], chain)
                if tr is not None:
                    trs.append(tr)
            poly = _verts(_convex(planes))
            out["broken"] = (planes, trs, poly, bid)
            holes.append(poly)
        if torn and film:
            u = ut
            th = u[0] * math.pi
            n = (math.cos(th), math.sin(th))
            wdt = float(log_uniform(u[1], *self.s.torn_width_um)) * _UM
            c0 = n[0] * cx + n[1] * cy + 0.6 * hw * (2 * u[2] - 1)
            planes = _box_planes(x0, y0, x1, y1)
            planes.append(_Plane(n[0], n[1], c0 + wdt / 2))
            planes.append(_Plane(-n[0], -n[1], -c0 + wdt / 2))
            trs = []
            for side, base in ((4, 3), (5, 7)):
                tr = self.w.treatment(u[base : base + 3], {side})
                if tr is not None:
                    trs.append(tr)
            poly = _verts(_convex(planes))
            out["torn"] = (planes, trs, poly, tid, wdt)
            holes.append(poly)
        # where features may sit: the unretracted holes, which no view changes
        out["film_holes"] = holes
        self.damage[(i, j)] = out
        return out

    def _treated_sides(self, u: float) -> int:
        """How many edges in a row of a six-edged hole carry its treatment (uniform in
        ``edge_treated_sides``)."""
        lo, hi = self.s.edge_treated_sides
        return int(lo) + int(u * (int(hi) - int(lo) + 1))

    def _drawn(self, trs: list[_Treatment]) -> list[_Treatment]:
        """Edge treatments this view resolves. One that retracts its edge by less than a
        quarter pixel, and is narrower than that, is left out together with its retraction:
        the two cancel in mass, and neither shows."""
        lay = float(self.w.layers)
        lim = 0.25 * self.p
        return [tr for tr in trs if max(tr.mu / lay, tr.width) >= lim]

    def _damage_in_view(self) -> None:
        st = self.st
        lay = float(self.w.layers)
        sup: list[tuple[np.ndarray, int, int, dict]] = []  # (polygon, id, parent, attrs)
        holes: list[tuple[np.ndarray, int, int, dict]] = []  # id 0: removal only
        dmg = np.flatnonzero(st.valid & (st.broken | st.torn))
        draws = self._damage_draws(st.i[dmg], st.j[dmg]) if dmg.size else {}
        for k in dmg:
            i, j = int(st.i[k]), int(st.j[k])
            has_film = bool(st.film[k])
            d = self._cell_damage(
                i, j, bool(st.broken[k]), bool(st.torn[k]), has_film, draws[(i, j)]
            )
            film, sq = int(self.film_id[k]), int(self.sq_id[k])
            if "broken" in d:
                planes, trs, poly, bid = d["broken"]
                self.parent_of[bid] = sq
                sup.append((poly, bid, sq, {"area_um2": abs(_poly_area(_tagged(poly))) / _UM**2}))
                if has_film:
                    hole = _solve_hole(planes, self._drawn(trs), lay)
                    holes.append((_verts(hole.retracted), 0, film, {}))
                    self._edge_lines(hole, film, ("broken_edge", i, j))
            if "torn" in d:
                planes, trs, _, tid, wdt = d["torn"]
                self.parent_of[tid] = film
                hole = _solve_hole(planes, self._drawn(trs), lay)
                attrs = {
                    "width_nm": wdt / _NM,
                    "torn_across": 1,
                    "area_um2": abs(_poly_area(hole.retracted)) / _UM**2,
                }
                holes.append((_verts(hole.retracted), tid, film, attrs))
                self._edge_lines(hole, film, ("torn_edge", i, j))
        self.broken_cov = np.zeros(self.npix, dtype=np.float64)
        for (_, bid, sq, attrs), (pix, cov) in zip(
            sup, self._cover([p[0] for p in sup]), strict=True
        ):
            self.broken_cov[pix] += cov
            self._defer(bid, sq, "support_broken", attrs, pix, cov)
        np.minimum(self.broken_cov, 1.0, out=self.broken_cov)
        for (_, tid, film, attrs), (pix, cov) in zip(
            holes, self._cover([h[0] for h in holes]), strict=True
        ):
            self.removal[pix] += cov
            if tid:
                self._defer(tid, film, "tear", attrs, pix, cov)

    def _edge_lines(self, hole: _FilmHole, parent: int, tag: tuple) -> None:
        for q, (verts, tr) in enumerate(hole.lines):
            iid = instance_id(self.w.key(tag[0]), *tag[1:], q)
            self._edge_line(verts, tr, iid, parent)

    def _edge_line(self, verts: np.ndarray, tr: _Treatment, iid: int, parent: int) -> None:
        """A scroll, curl or edge fold along a retracted film edge (never masked)."""
        cls = {"scroll": "scroll", "curl": "curled_edge", "fold": "fold"}[tr.kind]
        attrs = dict(tr.attrs, line=1, edge=1, length_nm=_polyline_length(verts) / _NM)
        prof = tr.profile
        self.parent_of[iid] = parent
        self._line_batch(
            verts[None],
            np.array([tr.mu]),
            np.array([tr.width]),
            np.array([0.5 * (prof.lo_m + prof.hi_m)]),
            np.array([tr.scale]),
            lambda _k, p=prof: p,
            False,
            np.array([iid]),
            np.array([parent]),
            np.array([True]),
            lambda _k, c=cls, a=attrs: (c, a),
        )

    # ----- tile features ----------------------------------------------------------------

    def _states(self, i: np.ndarray, j: np.ndarray) -> _CellStates:
        """Cell states at cells (i, j): looked up in the view's table, hashed outside it."""
        inside = (i >= self.ci0) & (i < self.ci0 + self.ni) & (j >= self.cj0)
        inside &= j < self.cj0 + self.nj
        idx = (i - self.ci0) * self.nj + (j - self.cj0)
        if inside.all():
            st = self.st
            return _CellStates(
                i,
                j,
                st.valid[idx],
                st.film[idx],
                st.broken[idx],
                st.torn[idx],
                st.support_factor[idx],
                st.dirt[idx],
                st.n_contam[idx],
                st.scan_angle[idx],
                st.h[idx],
            )
        out = self.w.cell_states(i, j)
        k = np.flatnonzero(inside)
        for name in (
            "valid",
            "film",
            "broken",
            "torn",
            "support_factor",
            "dirt",
            "n_contam",
            "scan_angle",
            "h",
        ):
            getattr(out, name)[k] = getattr(self.st, name)[idx[k]]
        return out

    def _on_film(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Whether the film is at each point (its cell has film, no broken or torn hole there),
        and the film ids. A pure function of the world: no view enters it."""
        if x.size == 0:
            return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int64)
        c = self.w._carrier
        i, j = c.cell_of(x, y)
        st = self._states(i, j)
        ok = st.film & (x * x + y * y < c.r_in * c.r_in)
        film = self._film_ids(i, j, ok)
        dmg = np.flatnonzero(ok & (st.broken | st.torn))
        if dmg.size:
            di, dj = i[dmg], j[dmg]
            keys = (di - di.min()) * (int(dj.max() - dj.min()) + 1) + (dj - dj.min())
            order = np.argsort(keys, kind="stable")
            ks = keys[order]
            cut = np.flatnonzero(np.diff(ks)) + 1
            for a, b in zip(
                np.concatenate([[0], cut]), np.concatenate([cut, [ks.size]]), strict=True
            ):
                sel = dmg[order[a:b]]
                q = sel[0]
                d = self._cell_damage(
                    int(i[q]), int(j[q]), bool(st.broken[q]), bool(st.torn[q]), True
                )
                inside = np.zeros(sel.size, dtype=bool)
                for poly in d["film_holes"]:
                    inside |= _in_convex(poly, x[sel], y[sel])
                ok[sel[inside]] = False
        if self.morph is not None and np.any(ok):  # domains, stacks (worlds/_tmd.py)
            k = np.flatnonzero(ok)
            ok[k[~self.morph.contains(x[k], y[k])]] = False
        return ok, film

    def _tile_features(self) -> None:
        tx, ty = tiles_overlapping(self.g.world_bounds(self.w.reach_m), TILE_M)
        cx = np.maximum(np.abs((tx + 0.5) * TILE_M) - TILE_M / 2, 0.0)
        cy = np.maximum(np.abs((ty + 0.5) * TILE_M) - TILE_M / 2, 0.0)
        near = np.hypot(cx, cy) < self.w._carrier.r_in + self.w.reach_m
        tx, ty = tx[near], ty[near]
        # every film-borne kind is drawn first, then the film is tested once for all of them
        pending: list[tuple[np.ndarray, np.ndarray, Finish]] = []
        for draw in (
            self._islands,
            self._tears,
            self._folds,
            self._wrinkles,
            self._crumples,
            self._pmma,
            self._bubbles,
        ):
            pending.extend(draw(tx, ty))
        if self.morph is not None:  # crumpled bunches of the suspended film (worlds/_tmd.py)
            pending.extend(self.morph.pending())
        self._finish(pending)
        if self.w.assoc:
            # children of the parents just found, generation by generation (a child wrinkle
            # or fold is a parent of the next while association_generations allows)
            if "tear_edge" in self.w.assoc_margin:
                self._damage_parents()
            for gen in range(1, self.s.association_generations + 1):
                todo = self._associations(gen)
                if not todo:
                    break
                self._finish(todo)
        self._particles(tx, ty)

    def _finish(self, pending: list[tuple[np.ndarray, np.ndarray, Finish]]) -> None:
        """Test the film once at every pending anchor, then finish each kind."""
        if not pending:
            return
        x = np.concatenate([p[0] for p in pending])
        y = np.concatenate([p[1] for p in pending])
        ok, film = self._on_film(x, y)
        a = 0
        for px, _, finish in pending:
            b = a + px.size
            finish(ok[a:b], film[a:b])
            a = b

    # --- flakes and islands (film regions) ---

    def _islands(self, tx: np.ndarray, ty: np.ndarray) -> list:
        s = self.s
        base = self.w.layers
        out = []
        for name, rate, size, layers in (
            ("bilayer", s.bilayer_per_100um2, s.bilayer_size_um, (base + 1, base + 1)),
            ("few", s.few_layer_per_100um2, s.few_layer_size_um, s.few_layers),
            ("multi", s.multilayer_per_100um2, s.multilayer_size_um, s.multilayer_layers),
        ):
            x, y, u, h = self._draw("island_" + name, tx, ty, rate * _PER_100UM2, 9)
            r = log_uniform(u[:, 0], *size) * _UM / 2
            vis, build = self._cull_parents("film_edge", x, y, r / math.cos(math.pi / 6))
            out.append(
                (
                    x[vis],
                    y[vis],
                    self._island_finish(x[vis], y[vis], u[vis], h[vis], r[vis], layers, build),
                )
            )
        return out

    def _cull_parents(
        self, kind: str, x: np.ndarray, y: np.ndarray, reach: np.ndarray | float
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """The features of a parent kind a view needs: those it draws (within ``reach``)
        and, while the kind has associations, those whose children may reach the view.
        Returns (selection, which of the selected to draw) -- None: all of them."""
        vis = self._cull(x, y, reach)
        margin = self.w.assoc_margin.get(kind, 0.0)
        if margin <= 0.0:
            return vis, None
        sel = vis | self._cull(x, y, reach + margin)
        return sel, vis[sel]

    def _island_finish(
        self,
        x: np.ndarray,
        y: np.ndarray,
        u: np.ndarray,
        h: np.ndarray,
        r: np.ndarray,
        layers: tuple[int, int],
        build: np.ndarray | None = None,
    ) -> Finish:
        base = self.w.layers

        def finish(ok: np.ndarray, film: np.ndarray) -> None:
            if build is not None:
                if np.any(ok):
                    q = ok
                    verts = _hexagons(
                        x[q], y[q], u[q, 2] * math.pi / 3, r[q, None] * (0.5 + 0.5 * u[q, 3:9])
                    )
                    ids = instance_ids(h[q])
                    edges = _line_parents("film_edge", h[q], ids, film[q], verts, True, -1.0)
                    self._add_parents(edges)
                ok = ok & build
            if not np.any(ok):
                return
            uu, rr, ff = u[ok], r[ok], film[ok]
            total = _int_uniform(uu[:, 1], int(layers[0]), int(layers[1]))
            hk = rr[:, None] * (0.5 + 0.5 * uu[:, 3:9])
            verts = _hexagons(x[ok], y[ok], uu[:, 2] * math.pi / 3, hk)
            area = _shoelace(verts)
            extent = 2 * hk.max(axis=1) / math.cos(math.pi / 6)

            def meta(k: int) -> tuple[str, dict[str, Any]]:
                t = int(total[k])
                return _layers_class(t), {
                    "layers": t,
                    "extra_layers": t - base,
                    "area_um2": float(area[k]) / _UM**2,
                }

            self._area_objects(
                verts,
                area,
                extent,
                (total - base).astype(np.float64),
                instance_ids(h[ok]),
                ff,
                meta,
                self.island_area,
                film_borne=True,
            )

        return finish

    # --- tears ---

    def _tears(self, tx: np.ndarray, ty: np.ndarray) -> list:
        s = self.s
        x, y, u, h = self._draw("tear", tx, ty, s.tear_per_100um2 * _PER_100UM2, 14)
        r = log_uniform(u[:, 0], *s.tear_size_um) * _UM / 2
        vis, build = self._cull_parents("tear_edge", x, y, 1.2 * r + self.w.base_reach_m)
        x, y, u, h, r = x[vis], y[vis], u[vis], h[vis], r[vis]

        def finish(ok: np.ndarray, film: np.ndarray) -> None:
            if build is not None:
                if np.any(ok):
                    verts = _tear_hexagons(x[ok], y[ok], u[ok], r[ok])[0]
                    ci, cj = self.w._carrier.cell_of(x[ok], y[ok])
                    box = np.stack(self.w._carrier.open_box(ci, cj), axis=1)
                    ids = instance_ids(h[ok])
                    self._add_parents(
                        _line_parents("tear_edge", h[ok], ids, film[ok], verts, True, -1.0, box=box)
                    )
                ok = ok & build
            if np.any(ok):
                self._tear_build(x[ok], y[ok], u[ok], h[ok], r[ok], film[ok])

        return [(x, y, finish)]

    def _add_parents(self, parents: _Parents) -> None:
        if parents.h.size:
            self.parents.setdefault(parents.kind, []).append(parents)

    def _tear_build(
        self,
        x: np.ndarray,
        y: np.ndarray,
        u: np.ndarray,
        h: np.ndarray,
        r: np.ndarray,
        film: np.ndarray,
    ) -> None:
        verts, theta, hk = _tear_hexagons(x, y, u, r)
        area = _shoelace(verts)
        ext_px = (2 * r / math.cos(math.pi / 6)) / self.p
        ids = instance_ids(h)
        lay = float(self.w.layers)

        def meta(k: int) -> tuple[str, dict[str, Any]]:
            return "tear", {"area_um2": float(area[k]) / _UM**2}

        small = np.flatnonzero(ext_px < RESOLVE_PX)
        if small.size:
            # unresolved: the tear's own area leaves; its edge scrolls would return the
            # retracted film, so drawing neither keeps the mass
            cxy = _centroids(verts[small])
            self._box_deposit(
                small,
                cxy[:, 0],
                cxy[:, 1],
                np.sqrt(area[small]),
                np.ones(small.size),
                self.removal,
                ext_px[small] >= _INSTANCE_PX,
                ext_px[small],
                ids,
                film,
                meta,
                film_borne=False,
            )
        ci, cj = self.w._carrier.cell_of(x, y)
        cut: list[tuple[np.ndarray, int, int]] = []
        for k in np.flatnonzero(ext_px >= RESOLVE_PX):
            # a tear runs through the suspended film and stops where the bars hold it: its
            # polygon is cut to the open area of its own square (whose edges never roll)
            planes = _box_planes(*self.w._carrier.open_box(int(ci[k]), int(cj[k])))
            for q in range(6):
                a = theta[k] + q * math.pi / 3
                n = (math.cos(a), math.sin(a))
                planes.append(_Plane(n[0], n[1], float(hk[k, q]) + n[0] * x[k] + n[1] * y[k]))
            start, length = int(u[k, 12] * 6), self._treated_sides(u[k, 13])
            chain = {4 + (start + q) % 6 for q in range(min(length, 6))}
            tr = self.w.treatment(u[k, 9:12], chain)
            hole = _solve_hole(planes, self._drawn([tr] if tr is not None else []), lay)
            tid, parent = int(ids[k]), int(film[k])
            self.parent_of[tid] = parent
            cut.append((_verts(hole.retracted), tid, parent))
            for q, (lv, trk) in enumerate(hole.lines):
                self._edge_line(lv, trk, instance_id(self.w.key("tear_edge"), tid, q), parent)
        for (v, tid, parent), (pix, cov) in zip(cut, self._cover([c[0] for c in cut]), strict=True):
            self.removal[pix] += cov
            if pix.size:
                attrs = {"area_um2": abs(float(_shoelace(v))) / _UM**2}
                self._defer(tid, parent, "tear", attrs, pix, cov)

    # --- interior folds ---

    def _cell_heading(self, x: np.ndarray, y: np.ndarray, u: np.ndarray, base: np.ndarray,
                      period: float) -> np.ndarray:
        """Headings of free folds or wrinkles: ``base`` unless the feature follows its cell's
        preferred direction (``orientation_order``; u[:, 0] says whether, u[:, 1] where
        within +- ``orientation_spread_deg``). ``period``: pi for a fold's line, 2 pi for a
        wrinkle's start. With orientation_order 0 the headings are ``base`` exactly."""
        s = self.s
        if s.orientation_order <= 0.0 or x.size == 0:
            return base
        i, j = self.w._carrier.cell_of(x, y)
        pref = uniform_cols(hash_ints(self.w.key("orient"), i, j), 1)[:, 0] * period
        spread = math.radians(s.orientation_spread_deg) * (2.0 * u[:, 1] - 1.0)
        return np.where(u[:, 0] < s.orientation_order, pref + spread, base)  # fmt: skip

    def _folds(self, tx: np.ndarray, ty: np.ndarray) -> list:
        s = self.s
        x, y, u, h = self._draw("fold", tx, ty, s.fold_per_100um2 * _PER_100UM2, 6)
        length = log_uniform(u[:, 0], *s.fold_length_um) * _UM
        width = log_uniform(u[:, 1], *s.fold_width_um) * _UM
        pleat = u[:, 3] < s.fold_pleat_fraction
        # below RESOLVE_PX a flap's vacated and doubled strips cancel: nothing to draw (but a
        # fold's children are drawn at every scale, so its parents are kept); a pleat adds
        # film, so it is drawn (as a line) at every scale
        vis, build = self._cull_parents("fold", x, y, length / 2 + 2 * width)
        resolved = (length / self.p >= RESOLVE_PX) | pleat
        if build is None:
            vis &= resolved
        else:
            build &= resolved[vis]
        x, y, u, h, length, width, pleat = (
            v[vis] for v in (x, y, u, h, length, width, pleat)
        )
        th = self._cell_heading(x, y, u[:, 4:6], u[:, 2] * math.pi, math.pi)

        def finish(ok: np.ndarray, film: np.ndarray) -> None:
            if build is not None:
                if np.any(ok):
                    tk = th[ok]
                    half = np.stack([np.cos(tk), np.sin(tk)], axis=1) * (length[ok] / 2)[:, None]
                    c = np.stack([x[ok], y[ok]], axis=1)
                    verts = np.stack([c - half, c + half], axis=1)
                    wk, pk = width[ok], pleat[ok]
                    lines = _line_parents("fold", h[ok], instance_ids(h[ok]), film[ok], verts,
                                          False, 1.0, size=length[ok],
                                          edge=np.where(pk, wk / 2, wk), width=wk, pleat=pk,
                                          hscale=wk)  # fmt: skip
                    self._add_parents(lines)
                ok = ok & build
            for form, sel in (("pleat", ok & pleat), ("flap", ok & ~pleat)):
                if np.any(sel):
                    build_fn = self._pleat_build if form == "pleat" else self._fold_build
                    build_fn(
                        x[sel],
                        y[sel],
                        th[sel],
                        instance_ids(h[sel]),
                        length[sel],
                        width[sel],
                        film[sel],
                    )

        return [(x, y, finish)]

    def _pleat_build(
        self,
        x: np.ndarray,
        y: np.ndarray,
        th: np.ndarray,
        ids: np.ndarray,
        length: np.ndarray,
        width: np.ndarray,
        film: np.ndarray,
        extra: Callable[[int], dict[str, Any]] | None = None,
    ) -> None:
        """Pleats centred at (x, y) along th: the film's slack folded flat, two more layers
        (sheets) over ``width`` centred on the fold line, narrowing to a point over
        ``fold_pleat_taper`` of the length at each end (a hexagon of area w L (1 - taper)).
        From 2 px wide and RESOLVE_PX long a polygon; otherwise three lines along the fold
        line (the middle w wide, each taper w / 2 on average) carrying the same film, so
        a pleat keeps its mass at every pixel size. Labelled ``fold`` (``form = "pleat"``,
        weights all positive) from RESOLVE_PX long."""
        lay = float(self.w.layers)
        tau = self.s.fold_pleat_taper
        t = np.stack([np.cos(th), np.sin(th)], axis=1)
        nrm = np.stack([-t[:, 1], t[:, 0]], axis=1)
        c = np.stack([x, y], axis=1)

        def meta(k: int) -> tuple[str, dict[str, Any]]:
            attrs = {
                "layers": self.w.layers,
                "width_nm": float(width[k]) / _NM,
                "length_nm": float(length[k]) / _NM,
                "form": "pleat",
            }
            if extra is not None:
                attrs.update(extra(k))
            return "fold", attrs

        label = length / self.p >= RESOLVE_PX
        poly = np.flatnonzero(label & (width / self.p >= 2.0))
        polys = []
        for k in poly:
            half, tip = t[k] * length[k] / 2, t[k] * length[k] * (0.5 - tau)
            n = nrm[k] * width[k] / 2
            ck = c[k]
            if tau > 0.0:
                v = [ck - half, ck - tip - n, ck + tip - n, ck + half, ck + tip + n, ck - tip + n]
            else:
                v = [ck - half - n, ck + half - n, ck + half + n, ck - half + n]
            polys.append(np.array(v))
        for k, (pix, cov) in zip(poly, self._cover(polys), strict=True):
            self.film_area[pix] += 2.0 * lay * cov
            if pix.size:
                self._defer_meta(int(ids[k]), int(film[k]), meta, int(k), pix, cov, True)
        rest = np.flatnonzero(~(label & (width / self.p >= 2.0)))
        if rest.size == 0:
            return
        for k in rest[label[rest]]:
            self.parent_of[int(ids[k])] = int(film[k])
        # the middle, then each taper (its mean width w / 2) as lines along the fold line
        parts = [(-0.5 + tau, 0.5 - tau, 1.0)]
        if tau > 0.0:
            parts += [(-0.5, -0.5 + tau, 0.5), (0.5 - tau, 0.5, 0.5)]
        verts, wd, which = [], [], []
        for f0, f1, share in parts:
            if f1 <= f0:
                continue
            ln = length[rest][:, None]
            verts.append(np.stack([c[rest] + t[rest] * f0 * ln, c[rest] + t[rest] * f1 * ln], 1))
            wd.append(width[rest] * share)
            which.append(rest)
        v, w, wh = np.concatenate(verts), np.concatenate(wd), np.concatenate(which)

        def prof(i: int) -> raster.Profile:
            return raster.ramp_profile(float(w[i]), 2.0)

        self._line_batch(
            v,
            2.0 * lay * w,
            w,
            np.zeros(w.size),
            np.full(w.size, lay),
            prof,
            True,
            ids[wh],
            film[wh],
            label[wh],
            lambda i: (meta(int(wh[i]))[0], dict(meta(int(wh[i]))[1], line=1)),
        )

    def _fold_build(
        self,
        x: np.ndarray,
        y: np.ndarray,
        th: np.ndarray,
        ids: np.ndarray,
        length: np.ndarray,
        width: np.ndarray,
        film: np.ndarray,
        vacated: np.ndarray | None = None,
        extra: Callable[[int], dict[str, Any]] | None = None,
    ) -> None:
        """Folds centred at (x, y) along th: a doubled strip of ``width`` on the left of the
        fold line and a vacated one on the right, of ``vacated`` (default: the same
        width; a fold segment's flap is partly its wrinkle's own film, so it vacates
        less). ``extra(k)`` adds attrs to fold k's label."""
        t = np.stack([np.cos(th), np.sin(th)], axis=1)
        nrm = np.stack([-t[:, 1], t[:, 0]], axis=1)
        lay = float(self.w.layers)
        wv = width if vacated is None else vacated
        # what the vacated strips take, for the TMD morphologies' own material (worlds/_tmd.py)
        morph = getattr(self, "morph", None)

        def meta(k: int) -> tuple[str, dict[str, Any]]:
            attrs = {
                "layers": self.w.layers,
                "width_nm": float(width[k]) / _NM,
                "length_nm": float(length[k]) / _NM,
                "form": "flap",
            }
            if extra is not None:
                attrs.update(extra(k))
            return "fold", attrs

        wide = width / self.p >= 2.0
        for k in np.flatnonzero(wide):
            c = np.array([x[k], y[k]])
            half = t[k] * length[k] / 2
            parts_p, parts_c = [], []
            for sign in (1.0, -1.0):
                n = nrm[k] * (width[k] if sign > 0 else wv[k]) * sign
                v = np.array([c - half, c + half, c + half + n, c - half + n])
                pix, cov = raster.polygon_coverage(self.g, v if sign > 0 else v[::-1])
                self.film_area[pix] += sign * lay * cov
                if sign < 0.0 and morph is not None:
                    morph.vacates(pix, lay * cov)
                parts_p.append(pix)
                parts_c.append(sign * cov)  # the vacated strip is negative (labels' template)
            pix, inv = np.unique(np.concatenate(parts_p), return_inverse=True)
            if pix.size:
                cov = np.bincount(inv, np.concatenate(parts_c))
                self._defer_meta(int(ids[k]), int(film[k]), meta, k, pix, cov, True)
        thin = np.flatnonzero(~wide)
        if thin.size == 0:
            return
        # two parallel strips as lines, each half a width off the fold line: the doubled
        # (+) strip on the left, the vacated (-) one on the right
        c = np.stack([x[thin], y[thin]], axis=1)
        half = t[thin] * (length[thin] / 2)[:, None]
        sign = np.tile([1.0, -1.0], thin.size)
        if vacated is None:
            wdd = np.repeat(width[thin], 2)
        else:
            wdd = np.stack([width[thin], wv[thin]], axis=1).ravel()
        shift = (np.repeat(nrm[thin], 2, axis=0) * (sign * wdd / 2)[:, None])[:, None, :]
        verts = np.repeat(np.stack([c - half, c + half], axis=1), 2, axis=0) + shift
        which = np.repeat(thin, 2)
        for k in thin:
            self.parent_of[int(ids[k])] = int(film[k])

        def prof(i: int) -> raster.Profile:
            return raster.ramp_profile(float(wdd[i]), 1.0)

        if morph is not None:
            morph.vacating_lines(self.n_lines, sign < 0.0)
        self._line_batch(
            verts,
            sign * lay * wdd,
            wdd,
            np.zeros(wdd.size),
            sign * lay,
            prof,
            True,
            ids[which],
            film[which],
            np.ones(wdd.size, dtype=bool),
            lambda i: (meta(int(which[i]))[0], dict(meta(int(which[i]))[1], line=1)),
        )

    # --- wrinkles ---

    def _wrinkles(self, tx: np.ndarray, ty: np.ndarray) -> list:
        s = self.s
        nv = 6
        x, y, u, h = self._draw("wrinkle", tx, ty, s.wrinkle_per_100um2 * _PER_100UM2, 5 + nv)
        length = log_uniform(u[:, 0], *s.wrinkle_length_um) * _UM
        vis, build = self._cull_parents("wrinkle", x, y, _WRINKLE_REACH * length)
        x, y, u, h, length = x[vis], y[vis], u[vis], h[vis], length[vis]

        def finish(ok: np.ndarray, film: np.ndarray) -> None:
            if build is not None:
                if np.any(ok):
                    lk = length[ok]
                    pts, hgt, collapsed = self._wrinkle_geometry(x[ok], y[ok], u[ok], lk, nv)
                    lines = _line_parents("wrinkle", h[ok], instance_ids(h[ok]), film[ok], pts,
                                          False, 1.0, size=lk, height=hgt, standing=~collapsed,
                                          verts=pts, hscale=hgt,
                                          drawn=(lk / self.p >= RESOLVE_PX) & build[ok])  # fmt: skip
                    self._add_parents(lines)
                ok = ok & build
            if np.any(ok):
                self._wrinkle_build(x[ok], y[ok], u[ok], h[ok], length[ok], film[ok], nv)

        return [(x, y, finish)]

    def _wrinkle_geometry(
        self, x: np.ndarray, y: np.ndarray, u: np.ndarray, length: np.ndarray, nv: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Free wrinkles' polylines (n, nv, 2) centred on (x, y), heights (m), collapsed."""
        s = self.s
        hgt = log_uniform(u[:, 1], *s.wrinkle_height_nm) * _NM
        collapsed = u[:, 2] < _collapse_p(s, hgt, s.wrinkle_collapsed_fraction)
        # a gently curving polyline: heading turns by up to +-wrinkle_turn_deg per segment
        start = self._cell_heading(x, y, u[:, 3 + nv : 5 + nv], u[:, 3] * 2 * math.pi, 2 * math.pi)
        span = 2.0 * math.radians(s.wrinkle_turn_deg)
        heading = start[:, None] + np.cumsum((u[:, 4 : 4 + nv - 1] - 0.5) * span, axis=1)
        step = (length / (nv - 1))[:, None]
        dxy = np.stack([np.cos(heading) * step, np.sin(heading) * step], axis=-1)
        pts = np.concatenate([np.zeros((x.size, 1, 2)), np.cumsum(dxy, axis=1)], axis=1)
        pts += (np.stack([x, y], axis=1) - pts.mean(axis=1))[:, None, :]
        return pts, hgt, collapsed

    def _wrinkle_build(
        self,
        x: np.ndarray,
        y: np.ndarray,
        u: np.ndarray,
        h: np.ndarray,
        length: np.ndarray,
        film: np.ndarray,
        nv: int,
    ) -> None:
        pts, hgt, collapsed = self._wrinkle_geometry(x, y, u, length, nv)
        self._wrinkle_lines(pts, hgt, collapsed, length, instance_ids(h), film)

    def _wrinkle_lines(
        self,
        pts: np.ndarray,
        hgt: np.ndarray,
        collapsed: np.ndarray,
        length: np.ndarray,
        ids: np.ndarray,
        film: np.ndarray,
        extra: Callable[[int], dict[str, Any]] | None = None,
    ) -> None:
        """Wrinkles along polylines (n, k, 2): standing (a 2 h line) or collapsed (a 2-layer
        strip h wide); labelled from RESOLVE_PX long, as their chord below it."""
        lay = float(self.w.layers)
        mass = 2.0 * hgt * lay  # standing or collapsed: the film of both walls, 2 h
        label = length / self.p >= RESOLVE_PX
        for k in np.flatnonzero(label):
            self.parent_of[int(ids[k])] = int(film[k])

        def prof(i: int) -> raster.Profile:
            if collapsed[i]:
                return raster.ramp_profile(float(hgt[i]), 2.0)
            return raster.wrinkle_profile(float(hgt[i]))

        def meta(k: int) -> tuple[str, dict[str, Any]]:
            # read when the instance is made, after every association: a standing wrinkle
            # may lie collapsed along stretches of itself (rule child "collapse")
            stretches, rule = self.collapsed_stretches(int(ids[k]))
            lying = float(length[k]) if collapsed[k] else sum(b - a for a, b in stretches)
            attrs: dict[str, Any] = {
                "height_nm": float(hgt[k]) / _NM,
                "collapsed": int(collapsed[k]),
                "collapsed_length_nm": lying / _NM,
                "line_mass_layer_nm": float(mass[k]) / _NM,
                "length_nm": float(length[k]) / _NM,
                "line": 1,
            }
            if stretches:
                attrs["collapsed_stretches_nm"] = [[a / _NM, b / _NM] for a, b in stretches]
                attrs["collapse_rule"] = rule
            if extra is not None:
                attrs.update(extra(k))
            return "wrinkle", attrs

        width = np.where(collapsed, hgt, 3e-9)
        long = np.flatnonzero(label)
        if long.size:
            self._line_batch(
                pts[long],
                mass[long],
                width[long],
                np.zeros(long.size),
                np.full(long.size, lay),
                lambda i: prof(int(long[i])),
                True,
                ids[long],
                film[long],
                label[long],
                lambda i: meta(int(long[i])),
            )
        short = np.flatnonzero(~label)
        if short.size:
            # under RESOLVE_PX the bends are sub-pixel: the chord, carrying the whole mass
            ends = pts[short][:, [0, -1]]
            chord = np.hypot(*(ends[:, 1] - ends[:, 0]).T)
            gain = length[short] / np.maximum(chord, 1e-12)
            self._line_batch(
                ends,
                mass[short] * gain,
                width[short],
                np.zeros(short.size),
                lay * gain,
                lambda i: prof(int(short[i])),
                True,
                ids[short],
                film[short],
                label[short],
                lambda i: meta(int(short[i])),
            )

    # --- crumples: the ridge network of suspended film ---

    def _crumples(self, tx: np.ndarray, ty: np.ndarray) -> list:
        """Short, curved, branching ridges where the film hangs free (over holes, between
        lacey strands, with no support), at a rate per unit SUSPENDED area, and, at their
        own rate per unit SUPPORTED area (``crumple_supported_per_100um2``), a network of
        short branched wrinkles on supported film.

        Drawn per ``_CRUMPLE_TILE_M`` sub-tile (a dense feature: the 50 um tiles would
        hash tens of thousands of anchors a view never sees). A view that would hold
        more than ``_MAX_CRUMPLES`` anchors of a kind gets their mean mass instead
        (``FilmsOnGrid.crumple_mean_layers`` over the suspended film, or
        ``crumple_supported_mean_layers`` over the supported film).
        """
        del tx, ty
        s = self.s
        reach = _CRUMPLE_REACH * s.crumple_length_um[1] * _UM + s.crumple_height_nm[1] * _NM
        b = self.g.world_bounds(reach)
        area = (b[2] - b[0]) * (b[3] - b[1])
        out = []
        boost = s.crumple_supported_rim_boost
        for purpose, rate, free in (
            ("crumple", s.crumple_per_100um2 * _PER_100UM2, True),
            ("crumple_sup", s.crumple_supported_per_100um2 * _PER_100UM2, False),
        ):
            if rate <= 0.0 or self.support_kind == ("continuous" if free else "none"):
                continue
            if not free and boost > 0.0:  # drawn at the rims' peak rate, thinned below
                rate *= 1.0 + boost
            if rate * area > _MAX_CRUMPLES:
                if free:
                    self.crumple_mean = True
                else:
                    self.crumple_sup_mean = True
                continue
            ctx, cty = tiles_overlapping(b, _CRUMPLE_TILE_M)
            x, y, u, h = self._draw(purpose, ctx, cty, rate, 12, _CRUMPLE_TILE_M)
            length = log_uniform(u[:, 0], *s.crumple_length_um) * _UM
            vis = self._cull(x, y, _CRUMPLE_REACH * length + s.crumple_height_nm[1] * _NM)
            x, y, u, h, length = x[vis], y[vis], u[vis], h[vis], length[vis]
            sus = self._suspended(x, y)
            sel = sus if free else ~sus
            x, y, u, h, length = x[sel], y[sel], u[sel], h[sel], length[sel]
            if not free and boost > 0.0:
                sel = self._rim_thinning(x, y, h, boost)
                x, y, u, h, length = x[sel], y[sel], u[sel], h[sel], length[sel]
            out.append((x, y, self._crumple_finish(x, y, u, h, length, free)))
        return out

    def _rim_thinning(
        self, x: np.ndarray, y: np.ndarray, h: np.ndarray, boost: float
    ) -> np.ndarray:
        """Which supported crumples (drawn at 1 + ``crumple_supported_rim_boost`` times their
        rate) are kept: their rate rises toward the holes' rims as 1 + boost exp(-d / L), d
        their distance outside the nearest rim, L ``crumple_supported_rim_nm`` (2026-10-15;
        the films' wrinkles crowd round the holes they span)."""
        from . import _crumple

        rn = _crumple.hole_radius(self.s, self.w)
        u = uniform_cols(h ^ np.uint64(0x51B), 1)[:, 0] * (1.0 + boost)
        if x.size == 0 or rn <= 0.0 or self.morph is None:
            return u < 1.0
        rho = self.morph._hole_centres(x, y)
        d = np.where(np.isfinite(rho), np.maximum(rho - 1.0, 0.0) * rn, np.inf)
        return u < 1.0 + boost * np.exp(-d / (self.s.crumple_supported_rim_nm * _NM))

    def _crumple_finish(
        self, x: np.ndarray, y: np.ndarray, u: np.ndarray, h: np.ndarray, length: np.ndarray,
        free: bool,
    ) -> Finish:
        def finish(ok: np.ndarray, film: np.ndarray) -> None:
            if np.any(ok):
                extra = None if free else (lambda _k: {"supported": 1})
                # supported ridges seen as broad folds (crumple_supported_fwhm_nm, 2026-10-15)
                fw = 0.0 if free else self.s.crumple_supported_fwhm_nm * _NM
                self._crumple_build(
                    x[ok], y[ok], u[ok], h[ok], length[ok], film[ok], extra=extra, fwhm=fw
                )

        return finish

    def _suspended(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Whether the support leaves the film free at world points (a pure function of
        them at the view's level of detail: random holes the view draws as their open
        fraction are a hashed draw of it, ``_in_random_holes``)."""
        s = self.s
        if x.size == 0 or s.support == "none":
            return np.ones(x.shape, dtype=bool)
        if s.support == "continuous":
            return np.zeros(x.shape, dtype=bool)
        if self.w.sf_plan is not None and s.support == "lacey":
            return _supports.in_lacey(self, x, y)  # support films
        if s.support == "lacey":
            lo, hi = s.lacey_strand_nm
            d = texture.cell_network_distance(x, y, self.w.lacey_seed, s.lacey_cell_um * _UM)
            return d > 0.5 * math.sqrt(lo * hi) * _NM
        if self.w.sf_plan is not None and self.w.sf_plan.film.base == "lattice":
            return _supports.in_holes(self, x, y)  # support films
        if s.holes == "regular":
            a = s.hole_pitch_um * _UM
            r = s.hole_diameter_um * _UM / 2
            ca, sa = math.cos(self.w.hole_angle), math.sin(self.w.hole_angle)
            dx, dy = x - self.w.hole_origin[0], y - self.w.hole_origin[1]
            uu = (ca * dx + sa * dy) / a
            vv = (-sa * dx + ca * dy) / a
            return ((uu - np.round(uu)) ** 2 + (vv - np.round(vv)) ** 2) * a * a < r * r
        return self._in_random_holes(x, y)

    def _random_hole_params(self) -> tuple[float, float, float]:
        """(log-sd, median radius, rate per m^2) of the random holes (a Boolean model)."""
        s = self.s
        sig = math.sqrt(math.log(1.0 + s.hole_diameter_cv**2))
        r_med = s.hole_diameter_um * _UM / 2 * math.exp(-sig * sig / 2)
        mean_area = math.pi * r_med * r_med * math.exp(2 * sig * sig)
        # overlapping discs leave exp(-lam <A>) uncovered
        return sig, r_med, -math.log(1.0 - s.hole_open_fraction) / mean_area

    def _in_random_holes(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Whether points lie in a random hole: the same hashed holes ``_random_holes``
        draws, found through buckets of twice the largest radius.

        A view that draws the holes' open fraction instead (``_random_holes_drawn``) gives
        its points the same level of detail: each lies in a hole with
        the open fraction's probability, hashed from its position to the nanometre, so
        what hangs free over a hole matches the support the view shows. Finding the holes
        cost as much as the rest of a 3 mm view (millions of holes over the points'
        bounding box, drawn and sorted), and grows with the field's area.

        So two views of one world at different fields can disagree about a point: below
        the level of detail it is over a hole by its coin, above it by the hole it is in.
        What changes is how much of a feature a world draws there (a bubble's or a
        crumple's amount over a hole); the instance tree, ids and parents are the same at
        every field. A dataset that pairs zoom levels of one world must allow for it.
        """
        if x.size and not self._random_holes_drawn():
            key = self.w.key("hole_lod")
            u = uniform_cols(hash_ints(key, np.floor(x / _NM), np.floor(y / _NM)), 1)[:, 0]
            return (u < self.s.hole_open_fraction).reshape(x.shape)
        sig, r_med, lam = self._random_hole_params()
        r_max = r_med * math.exp(4 * sig)
        b = (x.min() - r_max, y.min() - r_max, x.max() + r_max, y.max() + r_max)
        tx, ty = tiles_overlapping(b, TILE_M)
        hx, hy, u, _ = self._draw("hole_r", tx, ty, lam, 2)
        hit = np.zeros(x.shape, dtype=bool)
        if hx.size == 0:
            return hit
        hr = r_med * np.exp(sig * np.clip(_gauss(u[:, 0], u[:, 1]), -4.0, 4.0))
        c = 2.0 * r_max
        off = 1 << 20

        def bucket(bx: np.ndarray, by: np.ndarray) -> np.ndarray:
            return (bx + off) * (1 << 21) + (by + off)

        hb = bucket(np.floor(hx / c).astype(np.int64), np.floor(hy / c).astype(np.int64))
        order = np.argsort(hb, kind="stable")
        hb_s = hb[order]
        pbx = np.floor(x / c).astype(np.int64)
        pby = np.floor(y / c).astype(np.int64)
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                key = bucket(pbx + ox, pby + oy)
                lo = np.searchsorted(hb_s, key, side="left")
                cnt = np.searchsorted(hb_s, key, side="right") - lo
                tot = int(cnt.sum())
                if tot == 0:
                    continue
                pt = np.repeat(np.arange(x.size), cnt)
                hole = order[np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt) + lo[pt]]
                inside = (x[pt] - hx[hole]) ** 2 + (y[pt] - hy[hole]) ** 2 < hr[hole] ** 2
                hit[pt[inside]] = True
        return hit

    def _crumple_build(
        self,
        x: np.ndarray,
        y: np.ndarray,
        u: np.ndarray,
        h: np.ndarray,
        length: np.ndarray,
        film: np.ndarray,
        h_range: Range | None = None,
        extra: Callable[[int], dict[str, Any]] | None = None,
        fwhm: float = 0.0,
        heights: np.ndarray | None = None,
    ) -> None:
        """Each cluster: a 3-segment ridge turning up to +-0.6 rad per segment, and 0-2
        branches (0.3-0.8 of its length, leaving a middle vertex at 0.5-1.4 rad), all
        standing ridges of the cluster's height h (line mass 2 h; ``h_range`` instead of
        the spec's, nm; ``heights`` (m) instead of either). One instance per cluster (class
        ``wrinkle``, ``crumple = 1``); past ``_MAX_CRUMPLE_INSTANCES`` in a view, the
        largest are labelled."""
        s = self.s
        if self.morph is not None and x.size:  # thick film does not crumple (worlds/_tmd.py)
            k = self.morph.crumple_ok(x, y)
            x, y, u, h, length, film = x[k], y[k], u[k], h[k], length[k], film[k]
            if heights is not None:
                heights = heights[k]
            if extra is not None and not np.all(k):
                sel, inner = np.flatnonzero(k), extra
                extra = lambda i, sel=sel, inner=inner: inner(int(sel[i]))
        n = x.size
        lay = float(self.w.layers)
        if heights is not None:
            hgt = heights
        else:
            hgt = log_uniform(u[:, 1], *(h_range or s.crumple_height_nm)) * _NM
        span = 2.0 * math.radians(s.crumple_turn_deg)
        heading = u[:, 2:3] * 2 * math.pi + np.concatenate(
            [np.zeros((n, 1)), np.cumsum((u[:, 3:5] - 0.5) * span, axis=1)], axis=1
        )  # (n, 3): one per segment
        step = (length / 3)[:, None]
        seg = np.stack([np.cos(heading) * step, np.sin(heading) * step], axis=-1)
        main = np.concatenate([np.zeros((n, 1, 2)), np.cumsum(seg, axis=1)], axis=1)
        main += (np.stack([x, y], axis=1) - main.mean(axis=1))[:, None, :]
        nb = s.crumple_branches_max
        n_br = np.minimum((u[:, 5] * (nb + 1)).astype(np.int64), nb)
        br_verts, br_of = [], []
        for b in range(nb):
            has = np.flatnonzero(n_br > b)
            if has.size == 0:
                continue
            if b < 2:
                ub = u[has][:, [6 + b, 8 + b, 10 + b]]
            else:  # more branches than the cluster's own uniforms: hashed from its id
                ub = uniform_cols(h[has] ^ np.uint64(0xB4A9C400 + b), 3)
            at = 1 + (ub[:, 0] >= 0.5).astype(np.int64)  # vertex 1 or 2 of the ridge
            side = np.where((ub[:, 0] * 4) % 2 < 1, 1.0, -1.0)
            ang = heading[has, at - 1] + side * (0.5 + 0.9 * ub[:, 1])
            blen = length[has] * (0.3 + 0.5 * ub[:, 2])
            start = main[has, at]
            bend = ang + (ub[:, 1] - 0.5) * 0.6
            mid = start + 0.5 * blen[:, None] * np.stack([np.cos(ang), np.sin(ang)], axis=1)
            end = mid + 0.5 * blen[:, None] * np.stack([np.cos(bend), np.sin(bend)], axis=1)
            br_verts.append(np.stack([start, mid, end], axis=1))
            br_of.append(has)
        total = length.copy()
        for verts, of in zip(br_verts, br_of, strict=True):
            total[of] += np.hypot(*np.diff(verts, axis=1).transpose(2, 0, 1)).sum(axis=1)
        ids = instance_ids(h)
        label = total / self.p >= RESOLVE_PX
        if np.count_nonzero(label) > _MAX_CRUMPLE_INSTANCES:
            # the largest of those whose anchor is in the view itself (the margin's
            # clusters do not count against the cap, so views of one place agree)
            col, row = self.g.world_to_pixel(x, y)
            here = (col >= 0) & (col < self.g.nx) & (row >= 0) & (row < self.g.ny)
            keep = np.flatnonzero(label & here)
            keep = keep[np.argsort(-total[keep], kind="stable")[:_MAX_CRUMPLE_INSTANCES]]
            far = np.flatnonzero(label & ~here)
            label = np.zeros(n, dtype=bool)
            label[keep] = True
            label[far] = True
        for k in np.flatnonzero(label):
            self.parent_of[int(ids[k])] = int(film[k])
        mass = 2.0 * hgt * lay

        def meta(k: int) -> tuple[str, dict[str, Any]]:
            attrs: dict[str, Any] = {
                "height_nm": float(hgt[k]) / _NM,
                "line_mass_layer_nm": float(mass[k]) / _NM,
                "length_nm": float(total[k]) / _NM,
                "branches": int(n_br[k]),
                "crumple": 1,
                "line": 1,
            }
            if extra is not None:
                attrs.update(extra(k))
            return "wrinkle", attrs

        if fwhm > 0.0 and fwhm >= self.p:
            # a resolved Gaussian cross-section (``crumple_supported_fwhm_nm``); unresolved, the
            # 3 nm line holds the same film
            for verts, of in [(main, np.arange(n)), *zip(br_verts, br_of, strict=True)]:
                self._line_batch(
                    verts,
                    mass[of],
                    np.full(of.size, 5.0 * fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))),
                    np.zeros(of.size),
                    np.full(of.size, lay),
                    lambda i, of=of: raster.gauss_profile(fwhm, 2.0 * float(hgt[of[i]])),
                    True,
                    ids[of],
                    film[of],
                    label[of],
                    lambda i, of=of: meta(int(of[i])),
                )
            return
        for verts, of in [(main, np.arange(n)), *zip(br_verts, br_of, strict=True)]:
            self._line_batch(
                verts,
                mass[of],
                np.full(of.size, 3e-9),
                np.zeros(of.size),
                np.full(of.size, lay),
                lambda i, of=of: raster.wrinkle_profile(float(hgt[of[i]])),
                True,
                ids[of],
                film[of],
                label[of],
                lambda i, of=of: meta(int(of[i])),
            )

    # --- round objects: PMMA patches, bubbles, particles ---

    def _pmma(self, tx: np.ndarray, ty: np.ndarray) -> list:
        s = self.s
        if s.pmma_cluster_per_100um2 <= 0:
            return []
        # cluster centres at twice the rate, each kept with probability (1 - c) / 2 + c x the
        # residue level (uniform, mean 1/2) of the square it falls in, c the coupling: clean
        # and dirty squares (c = 1) or none (c = 0), at the spec's mean rate either way
        rate = 2 * s.pmma_cluster_per_100um2 * _PER_100UM2
        px, py, pu, ph = self._draw("pmma", tx, ty, rate, 2)
        ci, cj = self.w._carrier.cell_of(px, py)
        c = s.pmma_square_dirt_coupling
        dirty = pu[:, 1] < (1.0 - c) * 0.5 + c * self._states(ci, cj).dirt
        px, py, pu, ph = px[dirty], py[dirty], pu[dirty], ph[dirty]
        nchild = poisson_counts(pu[:, 0], s.pmma_patches_per_cluster)
        par = np.repeat(np.arange(px.size), nchild)
        slot = np.arange(par.size) - np.repeat(np.cumsum(nchild) - nchild, nchild)
        h = _child_hash(ph[par], slot)
        u = uniform_cols(h, 6)
        # Gaussian scatter about the centre (both coordinates from one Box-Muller pair)
        # truncated at 3.5 sigma, so no patch lands beyond the tiles a view visits
        rad = s.pmma_cluster_radius_um * _UM * np.minimum(np.sqrt(-2.0 * np.log(u[:, 0])), 3.5)
        x = px[par] + rad * np.cos(2 * math.pi * u[:, 1])
        y = py[par] + rad * np.sin(2 * math.pi * u[:, 1])
        dia = log_uniform(u[:, 2], *s.pmma_size_um) * _UM
        vis = self._cull(x, y, dia)
        x, y, h, dia, t = x[vis], y[vis], h[vis], dia[vis], u[vis, 4]

        def finish(ok: np.ndarray, film: np.ndarray) -> None:
            if np.any(ok):
                self._pmma_build(x[ok], y[ok], h[ok], dia[ok], t[ok], film[ok])

        return [(x, y, finish)]

    def _pmma_build(
        self,
        x: np.ndarray,
        y: np.ndarray,
        h: np.ndarray,
        dia: np.ndarray,
        ut: np.ndarray,
        film: np.ndarray,
        t_range: Range | None = None,
        extra: Callable[[int], dict[str, Any]] | None = None,
    ) -> None:
        t = log_uniform(ut, *(t_range or self.s.pmma_nm))  # nm
        # three overlapping flat-topped lumps per patch, an irregular blob; the lumps' sizes
        # are fixed shares of the patch so its mass needs no draw where it is not resolved
        lr = dia[:, None] / 2 * np.array([[0.75, 0.62, 0.5]])
        vol = (2.0 / 3.0) * math.pi * lr * lr * t[:, None]  # nm x m^2 per lump (mesa)
        lx = np.repeat(x[:, None], 3, axis=1)
        ly = np.repeat(y[:, None], 3, axis=1)
        res = np.flatnonzero(dia / self.p >= _STAMP_PX)
        if res.size:
            u = uniform_cols(h[res] ^ np.uint64(0xC0FFEE), 6)
            ang = 2 * math.pi * u[:, :3]
            dist = 0.3 * dia[res, None] * u[:, 3:6]
            ox, oy = dist * np.cos(ang), dist * np.sin(ang)
            # the lumps' centre of mass stays on the patch's centre, where an unresolved
            # patch puts all its mass: a view does not move material by resolving it
            share = lr[0] ** 2 / np.sum(lr[0] ** 2)
            lx[res] += ox - (ox @ share)[:, None]
            ly[res] += oy - (oy @ share)[:, None]

        def meta(k: int) -> tuple[str, dict[str, Any]]:
            attrs = {"thickness_nm": float(t[k]), "diameter_nm": float(dia[k]) / _NM}
            if extra is not None:
                attrs.update(extra(k))
            return "pmma", attrs

        self._round_objects(
            lx, ly, lr, vol, "mesa", dia, instance_ids(h), film, meta, self.pmma, film_borne=True
        )

    def _bubbles(self, tx: np.ndarray, ty: np.ndarray) -> list:
        s = self.s
        x, y, u, h = self._draw("bubble", tx, ty, s.bubble_per_100um2 * _PER_100UM2, 3)
        dia = log_uniform(u[:, 0], *s.bubble_diameter_um) * _UM
        vis, build = self._cull_parents("bubble", x, y, dia / 2)
        x, y, u, h, dia = x[vis], y[vis], u[vis], h[vis], dia[vis]
        if s.bubble_suspended_fraction < 1.0 and x.size:
            # hydrocarbon is trapped between the film and a support: over a hole, a bubble
            # is kept only with bubble_suspended_fraction
            keep = (u[:, 2] < s.bubble_suspended_fraction) | ~self._suspended(x, y)
            x, y, u, h, dia = x[keep], y[keep], u[keep], h[keep], dia[keep]
            if build is not None:
                build = build[keep]

        def finish(ok: np.ndarray, film: np.ndarray) -> None:
            if self.morph is not None and np.any(ok):  # bubble-free stacks (worlds/_tmd.py)
                ok = ok & self.morph.bubble_ok(x, y)
            if build is not None:
                if np.any(ok):
                    # the height a child's height_fraction refers to: the lens's own (m)
                    bh = log_uniform(u[ok, 1], *s.bubble_aspect) * dia[ok] / 2
                    round_ = _Parents("bubble", h[ok], instance_ids(h[ok]), film[ok], dia[ok],
                                      centre=np.stack([x[ok], y[ok]], axis=1),
                                      radius=dia[ok] / 2, hscale=bh)  # fmt: skip
                    self._add_parents(round_)
                ok = ok & build
            if not np.any(ok):
                return
            d = dia[ok]
            r = d / 2
            # a lens's height follows its radius (h / R ~ 0.1-0.2 for graphene bubbles)
            hgt = log_uniform(u[ok, 1], *s.bubble_aspect) * r / _NM  # nm
            vol = math.pi * r * r * hgt / 2  # a paraboloid lens

            def meta(k: int) -> tuple[str, dict[str, Any]]:
                return "bubble", {
                    "diameter_nm": float(d[k]) / _NM,
                    "height_nm": float(hgt[k]),
                    "thickness_nm": float(hgt[k]),
                }

            self._round_objects(
                x[ok, None],
                y[ok, None],
                r[:, None],
                vol[:, None],
                "paraboloid",
                d,
                instance_ids(h[ok]),
                film[ok],
                meta,
                self.hydro_film,
                film_borne=True,
            )

        return [(x, y, finish)]

    def _particles(self, tx: np.ndarray, ty: np.ndarray) -> None:
        s = self.s
        x, y, u, h = self._draw("particle", tx, ty, s.particle_per_100um2 * _PER_100UM2, 1)
        dia = log_uniform(u[:, 0], *s.particle_diameter_nm) * _NM
        vis = self._cull(x, y, dia / 2)
        x, y, h, dia = x[vis], y[vis], h[vis], dia[vis]
        if x.size == 0:
            return
        c = self.w._carrier
        ci, cj = c.cell_of(x, y)
        ok = self._states(ci, cj).valid & (x * x + y * y < c.r_in * c.r_in)
        x, y, h, dia, ci, cj = x[ok], y[ok], h[ok], dia[ok], ci[ok], cj[ok]
        if x.size == 0:
            return
        film = self._film_ids(ci, cj, np.ones(ci.size, dtype=bool))
        r = dia / 2
        # nm of material x m^2; a layered material counts layers of its interlayer spacing
        vol = (4.0 / 3.0) * math.pi * r**3 / _NM / _unit_nm(s.particle_phase)

        def meta(k: int) -> tuple[str, dict[str, Any]]:
            return "particle", {"diameter_nm": float(dia[k]) / _NM, "material": s.particle_phase}

        self._round_objects(
            x[:, None],
            y[:, None],
            r[:, None],
            vol[:, None],
            "sphere",
            dia,
            instance_ids(h),
            film,
            meta,
            self.particles,
            film_borne=False,
            label_px=_PARTICLE_INSTANCE_PX,
            cover=self.particle_cover,
        )

    # --- associations: the children of parents (module docstring, "Associations") ---

    def _associations(self, gen: int) -> list[tuple[np.ndarray, np.ndarray, Finish]]:
        """Every active rule's children of generation ``gen`` (of the parents of generation
        gen - 1 this view collected), as pending film tests at their anchors."""
        pending: list[tuple[np.ndarray, np.ndarray, Finish]] = []
        for rule, key in self.w.assoc:
            for parents in self.parents.get(rule.parent, []):
                if parents.gen == gen - 1:
                    pending.extend(self._children(rule, key, parents, gen))
        return pending

    def _damage_parents(self) -> None:
        """The film edges of square-level holes near the view (a film torn across its
        square, the film over a broken-out support): ``tear_edge`` parents, one per
        hole, its edges the hole's own planes (not the cell's box), unretracted."""
        c = self.w._carrier
        i0, j0, i1, j1 = c.cell_range(self.g.world_bounds(self.w.assoc_margin["tear_edge"]))
        ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij")
        st = self._states(ii.ravel(), jj.ravel())
        sel = np.flatnonzero(st.valid & st.film & (st.broken | st.torn))
        if sel.size == 0:
            return
        draws = self._damage_draws(st.i[sel], st.j[sel])
        films = self._film_ids(st.i[sel], st.j[sel], np.ones(sel.size, dtype=bool))
        sa, sb, nseg, hs, ids, film, box = [], [], [], [], [], [], []
        for q, k in enumerate(sel):
            i, j = int(st.i[k]), int(st.j[k])
            d = self._cell_damage(i, j, bool(st.broken[k]), bool(st.torn[k]), True, draws[(i, j)])
            for kind in ("broken", "torn"):
                if kind not in d:
                    continue
                poly = _convex(d[kind][0])
                m = len(poly)
                edges = [(poly[e][:2], poly[(e + 1) % m][:2]) for e in range(m) if poly[e][2] >= 4]
                if not edges:
                    continue
                sa += [a for a, _ in edges]
                sb += [b for _, b in edges]
                nseg.append(len(edges))
                hs.append(hash_ints(self.w.key(kind), np.array([i]), np.array([j]))[0])
                ids.append(d[kind][3])
                film.append(films[q])
                box.append(c.open_box(i, j))
        if not nseg:
            return
        a, b = np.array(sa, dtype=np.float64), np.array(sb, dtype=np.float64)
        n = np.array(nseg, dtype=np.int64)
        part = np.repeat(np.arange(n.size), n)
        self._add_parents(
            _Parents(
                "tear_edge",
                np.array(hs, dtype=np.uint64),
                np.array(ids, dtype=np.int64),
                np.array(film, dtype=np.int64),
                np.bincount(part, np.hypot(*(b - a).T), minlength=n.size),
                a,
                b,
                np.cumsum(n) - n,
                n,
                -1.0,
                box=np.array(box, dtype=np.float64),
            )
        )

    def _children(
        self, rule: AssociationRule, key: int, P: _Parents, gen: int
    ) -> list[tuple[np.ndarray, np.ndarray, Finish]]:
        """One rule's children (generation ``gen``) of one batch of parents: counts, anchors,
        headings, sizes.

        A parent's children are a pure function of its hash and the rule's key (counts
        by inverse CDF at a hashed uniform, capped at ``max_per_parent``, then one hash
        per child), so every view that holds a parent makes the same children of it; the
        view only decides which of them it draws.
        """
        s = self.s
        lam = s.association_scale * rule.rate
        n = P.h.size
        elig = P.size >= rule.min_parent_size_um * _UM
        if rule.min_parent_height_nm > 0.0 and P.height is not None:
            elig &= P.height >= rule.min_parent_height_nm * _NM
        if rule.child == "collapse" and P.standing is not None:
            elig &= P.standing  # a wholly collapsed wrinkle has nothing standing to collapse
        if rule.parent_form != "any" and P.pleat is not None:
            elig &= P.pleat == (rule.parent_form == "pleat")
        if rule.max_parent_width_um is not None and P.width is not None:
            elig &= P.width <= rule.max_parent_width_um * _UM
        hp = P.h.view(np.int64)
        cap = rule.max_per_parent
        if rule.placement == "ends":
            parts = [self._end_frames(key, P, hp, elig, lam, end, cap) for end in (0, 1)]
            par, ch, pt, tdir, npos = (np.concatenate([p[q] for p in parts]) for q in range(5))
            u = uniform_cols(ch, _ASSOC_U)
        else:
            base = hash_ints(key, hp)
            if rule.placement == "along":
                assert P.sa is not None and P.sb is not None and P.nseg is not None
                seg_len = np.hypot(*(P.sb - P.sa).T)
                # arc length along each parent from its own start (never a running sum over
                # the batch, whose rounding would depend on which parents a view holds)
                local = _local_cum(seg_len, P.nseg)
                total = local[np.cumsum(P.nseg) + np.arange(n)]
                mean = np.where(elig, lam * total / _UM, 0.0)
            else:
                mean = np.where(elig, lam, 0.0)
            cnt = _poisson_vec(uniform_cols(base, 1)[:, 0], mean)
            if cap is not None:
                cnt = np.minimum(cnt, cap)
            par, ch = _slots(base, cnt)
            if par.size == 0:
                return []
            u = uniform_cols(ch, _ASSOC_U)
            if rule.placement == "around":
                assert P.centre is not None and P.radius is not None
                psi = 2.0 * math.pi * u[:, 0]
                npos = np.stack([np.cos(psi), np.sin(psi)], axis=1)  # outward
                tdir = np.stack([-npos[:, 1], npos[:, 0]], axis=1)
                pt = P.centre[par] + P.radius[par][:, None] * npos
            else:
                assert P.first is not None
                first = P.first[par]
                target = u[:, 0] * total[par]
                # the segment of each child: the last start at or before its arc length
                row0 = P.first + np.arange(n)  # parent i's starts are local[row0[i]:][:nseg+1]
                k = np.zeros(par.size, dtype=np.int64)
                for j in range(1, int(P.nseg.max())):
                    has = j < P.nseg[par]
                    k += has & (local[row0[par] + np.minimum(j, P.nseg[par])] <= target)
                seg = first + k
                ln = np.where(seg_len[seg] > 0.0, seg_len[seg], 1.0)
                d = P.sb[seg] - P.sa[seg]
                t = np.clip((target - local[row0[par] + k]) / ln, 0.0, 1.0)
                pt = P.sa[seg] + t[:, None] * d
                tdir = d / ln[:, None]
                npos = P.nsign * np.stack([-tdir[:, 1], tdir[:, 0]], axis=1)
        if par.size == 0:
            return []
        named = _ASSOC_SIDES[rule.parent][rule.side]
        if named == 0:
            sgn = np.where(u[:, 1] < rule.first_side_fraction, 1.0, -1.0)
        else:
            sgn = np.full(par.size, float(named))
        lo, hi = rule.offset_um
        off = (lo + (hi - lo) * u[:, 2]) * _UM
        if rule.placement != "ends" and P.edge is not None:
            off = off + P.edge[par]  # offsets count from the parent's edge (a fold's strip)
        anchor = pt + (sgn * off)[:, None] * npos
        a = np.radians(rule.angle_deg + rule.angle_spread_deg * (2.0 * u[:, 3] - 1.0))
        d = np.cos(a)[:, None] * tdir + (sgn * np.sin(a))[:, None] * npos
        phi = np.arctan2(d[:, 1], d[:, 0])
        if rule.size_um is not None:
            size = log_uniform(u[:, 4], *rule.size_um) * _UM
        elif rule.size_fraction is not None:
            flo, fhi = rule.size_fraction
            size = (flo + (fhi - flo) * u[:, 4]) * P.size[par]
        else:
            size = log_uniform(u[:, 4], *getattr(s, _CHILD_SIZE[rule.child])) * _UM
        kids = _Kids(rule, P, par, ch, u, anchor, phi, size, sgn, gen)
        if P.box is not None:  # a tear stops at its square's bars, and so do its children
            b = P.box[par]
            x, y = anchor[:, 0], anchor[:, 1]
            kids = kids.take((x >= b[:, 0]) & (x <= b[:, 2]) & (y >= b[:, 1]) & (y <= b[:, 3]))
        if kids.par.size == 0:
            return []
        if rule.child == "wrinkle":
            return self._wrinkle_kids(kids)
        if rule.child == "fold":
            return self._fold_kids(kids)
        if rule.child == "collapse":
            self._collapse_kids(kids)
            return []
        if rule.child == "pmma":
            return self._pmma_kids(kids)
        return self._crumple_kids(kids)

    def _end_frames(
        self,
        key: int,
        P: _Parents,
        hp: np.ndarray,
        elig: np.ndarray,
        lam: float,
        end: int,
        cap: int | None,
    ) -> tuple[np.ndarray, ...]:
        """Children at one end of line parents: (parent, hash, end point, outward tangent,
        positive normal), the end's own hash so the two ends draw independently."""
        assert P.sa is not None and P.sb is not None and P.first is not None
        base = hash_ints(key, hp, end)
        cnt = _poisson_vec(uniform_cols(base, 1)[:, 0], np.where(elig, lam, 0.0))
        if cap is not None:
            cnt = np.minimum(cnt, cap)
        par, ch = _slots(base, cnt)
        idx = P.first[par] if end == 0 else P.first[par] + P.nseg[par] - 1
        d = P.sb[idx] - P.sa[idx]
        ln = np.hypot(d[:, 0], d[:, 1])
        t = d / np.where(ln > 0.0, ln, 1.0)[:, None]
        npos = P.nsign * np.stack([-t[:, 1], t[:, 0]], axis=1)
        if end == 0:
            return par, ch, P.sa[idx], -t, npos
        return par, ch, P.sb[idx], t, npos

    def _log(self, k: _Kids, ids: np.ndarray, ok: np.ndarray, x: np.ndarray, y: np.ndarray) -> None:
        """What a rule made in this view (tests and diagnostics read it)."""
        self.assoc_log.append(
            {
                "rule": k.rule.name,
                "parent_kind": k.rule.parent,
                "child_kind": k.rule.child,
                "gen": k.gen,
                "ids": ids[ok],
                "parents": k.parents.ids[k.par][ok],
                "x": x[ok],
                "y": y[ok],
                "heading": k.phi[ok],
                "side": k.side[ok],
                "size": k.size[ok],
            }
        )

    def _off_strip(self, k: _Kids, pts: np.ndarray, widen: np.ndarray | float = 0.0) -> np.ndarray:
        """Children of a fold that keep off its strips (a child path through the fold's
        doubled strip or its gap is rejected), every child of other parents."""
        P = k.parents
        if P.kind != "fold" or P.edge is None or P.first is None or k.par.size == 0:
            return np.ones(k.par.size, dtype=bool)
        first = P.first[k.par]
        return ~_hits_strip(pts, P.sa[first], P.sb[first], P.edge[k.par] + widen)

    def _keep_for(self, kind: str, gen: int, x: np.ndarray, y: np.ndarray,
                  reach: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:  # fmt: skip
        """Children of generation ``gen`` the view needs: those it draws (within ``reach``)
        and, while they have children of their own, those whose descendants may reach it.
        Returns (selection, which of the selected to draw, the descendants' margin)."""
        vis = self._cull(x, y, reach)
        margin = 0.0
        if gen < self.s.association_generations:
            margin = self.w.gen_margin.get((kind, gen), 0.0)
        if margin <= 0.0:
            return vis, np.ones(int(vis.sum()), dtype=bool), 0.0
        sel = vis | self._cull(x, y, reach + margin)
        return sel, vis[sel], margin

    def _wrinkle_kids(self, k: _Kids) -> list[tuple[np.ndarray, np.ndarray, Finish]]:
        r, s, P = k.rule, self.s, k.parents
        if r.height_fraction is not None:
            assert P.hscale is not None
            flo, fhi = r.height_fraction
            hgt = (flo + (fhi - flo) * k.u[:, 5]) * P.hscale[k.par]
        else:
            hgt = log_uniform(k.u[:, 5], *(r.height_nm or s.wrinkle_height_nm)) * _NM
        hgt = np.maximum(hgt, 0.1 * _NM)
        cf = s.wrinkle_collapsed_fraction if r.collapsed_fraction is None else r.collapsed_fraction
        centre = r.anchor == "centre"
        # turns of +-turn_deg a segment about the drawn heading: a child that starts at its
        # anchor leaves along it (it continues its parent), a centred one follows it on
        # average (it runs parallel to its parent)
        nv = 6
        turn = s.wrinkle_turn_deg if r.turn_deg is None else r.turn_deg
        span = 2.0 * math.radians(turn)
        turns = np.cumsum((k.u[:, 7 : 7 + nv - 2] - 0.5) * span, axis=1)
        turns = np.concatenate([np.zeros((k.phi.size, 1)), turns], axis=1)
        if centre:
            turns -= turns.mean(axis=1, keepdims=True)
        heading = k.phi[:, None] + turns
        step = (k.size / (nv - 1))[:, None]
        dxy = np.stack([np.cos(heading) * step, np.sin(heading) * step], axis=-1)
        pts = np.concatenate([np.zeros((k.phi.size, 1, 2)), np.cumsum(dxy, axis=1)], axis=1)
        pts += (k.anchor - (pts.mean(axis=1) if centre else 0.0))[:, None, :]
        clear = self._off_strip(k, pts)
        k, hgt, pts = k.take(clear), hgt[clear], pts[clear]
        reach = (_WRINKLE_REACH if centre else 1.0) * k.size + hgt
        sel, build, margin = self._keep_for("wrinkle", k.gen, k.anchor[:, 0], k.anchor[:, 1],
                                            reach)  # fmt: skip
        k, hgt, pts = k.take(sel), hgt[sel], pts[sel]
        collapsed = k.u[:, 6] < _collapse_p(s, hgt, cf)
        ids = instance_ids(k.h)

        def finish(ok: np.ndarray, film: np.ndarray) -> None:
            if margin > 0.0 and np.any(ok):
                self._add_parents(
                    _line_parents("wrinkle", k.h[ok], ids[ok], film[ok], pts[ok], False, 1.0,
                                  size=k.size[ok], height=hgt[ok], standing=~collapsed[ok],
                                  verts=pts[ok], hscale=hgt[ok], gen=k.gen,
                                  drawn=(k.size[ok] / self.p >= RESOLVE_PX) & build[ok])
                )  # fmt: skip
            okb = ok & build
            if np.any(okb):
                q = k.take(okb)
                self._wrinkle_lines(
                    pts[okb], hgt[okb], collapsed[okb], q.size, ids[okb], film[okb], q.attrs
                )
            self._log(k, ids, okb, k.anchor[:, 0], k.anchor[:, 1])

        return [(k.anchor[:, 0], k.anchor[:, 1], finish)]

    def _fold_kids(self, k: _Kids) -> list[tuple[np.ndarray, np.ndarray, Finish]]:
        r, s = k.rule, self.s
        w = log_uniform(k.u[:, 5], *(r.width_um or s.fold_width_um)) * _UM
        d = np.stack([np.cos(k.phi), np.sin(k.phi)], axis=1)
        c = k.anchor if r.anchor == "centre" else k.anchor + (k.size / 2)[:, None] * d
        ends = np.stack([c - (k.size / 2)[:, None] * d, c + (k.size / 2)[:, None] * d], axis=1)
        clear = self._off_strip(k, ends, w)
        k, w, c, ends = k.take(clear), w[clear], c[clear], ends[clear]
        pleat = r.form == "pleat"
        # a pleat adds film and is drawn at every scale; under RESOLVE_PX a flap's strips
        # cancel, as a free flap's do
        resolved = np.full(k.par.size, True) if pleat else k.size / self.p >= RESOLVE_PX
        sel, build, margin = self._keep_for("fold", k.gen, c[:, 0], c[:, 1], k.size / 2 + 2 * w)
        build &= resolved[sel]
        k, w, c, ends = k.take(sel), w[sel], c[sel], ends[sel]
        ids = instance_ids(k.h)

        def finish(ok: np.ndarray, film: np.ndarray) -> None:
            if margin > 0.0 and np.any(ok):
                wk = w[ok]
                self._add_parents(
                    _line_parents("fold", k.h[ok], ids[ok], film[ok], ends[ok], False, 1.0,
                                  size=k.size[ok], edge=wk / 2 if pleat else wk, width=wk,
                                  pleat=np.full(wk.size, pleat), hscale=wk, gen=k.gen)
                )  # fmt: skip
            okb = ok & build
            if np.any(okb):
                q = k.take(okb)
                draw = self._pleat_build if pleat else self._fold_build
                draw(c[okb, 0], c[okb, 1], q.phi, ids[okb], q.size, w[okb], film[okb],
                     extra=q.attrs)  # fmt: skip
            self._log(k, ids, okb, k.anchor[:, 0], k.anchor[:, 1])

        return [(k.anchor[:, 0], k.anchor[:, 1], finish)]

    def _collapse_kids(self, k: _Kids) -> None:
        """Stretches of standing wrinkles that lie collapsed: along the wrinkle's own line
        over [s0, s1], the standing line (2 h of film in a ridge) gives way to the collapsed
        strip (the same 2 h, as two more layers h wide): a negative copy of the standing
        line and a collapsed one, both the wrinkle's own (its id: the wrinkle's instance
        shows the stretch), so no film is made or lost and none moves off the line. The
        stretches are the wrinkle's in every view (its label's ``collapsed_stretches_nm``,
        whatever the pixel size); they are drawn where the wrinkle is drawn as a polyline.
        Stretches of one rule never overlap: one overlapping an earlier slot's is dropped."""
        P = k.parents
        assert P.verts is not None and P.height is not None and P.drawn is not None
        V = P.verts[k.par]
        seg = np.hypot(*np.diff(V, axis=1).transpose(2, 0, 1))
        cum = np.concatenate([np.zeros((V.shape[0], 1)), np.cumsum(seg, axis=1)], axis=1)
        total = cum[:, -1]
        ell = np.minimum(k.size, 0.9 * total)
        s0 = k.u[:, 0] * (total - ell)
        s1 = s0 + ell
        # slot order (children come grouped by parent, slots in order): a stretch that
        # overlaps an earlier slot's is dropped, so raising the rate (which adds slots after
        # the ones there were) never drops a stretch there was
        keep = np.ones(k.par.size, dtype=bool)
        for back in range(1, int(np.bincount(k.par).max())):
            j = np.arange(back, k.par.size)
            same = k.par[j] == k.par[j - back]
            keep[j[same & (s0[j] < s1[j - back]) & (s0[j - back] < s1[j])]] = False
        k, V, cum, s0, s1 = k.take(keep), V[keep], cum[keep], s0[keep], s1[keep]
        self.collapse_parts.append((P.ids[k.par], s0, s1, k.rule.name))
        a = _polyline_at(V, cum, s0)
        b = _polyline_at(V, cum, s1)
        c = 0.5 * (a + b)
        hgt = P.height[k.par]
        draw = P.drawn[k.par] & self._cull(c[:, 0], c[:, 1], 0.5 * (s1 - s0) + hgt)
        self._log(k, instance_ids(k.h), draw, c[:, 0], c[:, 1])
        if not np.any(draw):
            return
        V, cum, s0, s1, a, b, hgt = (v[draw] for v in (V, cum, s0, s1, a, b, hgt))
        par = k.par[draw]
        inner = _polyline_at_many(V, cum, np.clip(cum, s0[:, None], s1[:, None]))
        sub = np.concatenate([a[:, None], inner, b[:, None]], axis=1)
        lay = float(self.w.layers)
        m = int(draw.sum())
        both = np.concatenate([sub, sub])
        hh = np.concatenate([hgt, hgt])
        lying = np.repeat([False, True], m)
        self._line_batch(
            both,
            np.where(lying, 1.0, -1.0) * 2.0 * hh * lay,
            np.where(lying, hh, 3e-9),
            np.zeros(2 * m),
            np.where(lying, lay, -lay),
            lambda i: (raster.ramp_profile(float(hh[i]), 2.0) if lying[i]
                       else raster.wrinkle_profile(float(hh[i]))),
            True,
            np.concatenate([P.ids[par], P.ids[par]]),
            np.concatenate([P.film[par], P.film[par]]),
            np.ones(2 * m, dtype=bool),
            lambda i: ("wrinkle", {}),  # the wrinkle's own line labels it
        )  # fmt: skip

    def _pmma_kids(self, k: _Kids) -> list[tuple[np.ndarray, np.ndarray, Finish]]:
        d = np.stack([np.cos(k.phi), np.sin(k.phi)], axis=1)
        c = k.anchor if k.rule.anchor == "centre" else k.anchor + (k.size / 2)[:, None] * d
        vis = self._cull(c[:, 0], c[:, 1], k.size)
        k, c = k.take(vis), c[vis]

        def finish(ok: np.ndarray, film: np.ndarray) -> None:
            if np.any(ok):
                q = k.take(ok)
                self._pmma_build(
                    c[ok, 0], c[ok, 1], q.h, q.size, q.u[:, 6], film[ok], k.rule.height_nm, q.attrs
                )
            self._log(k, instance_ids(k.h), ok, k.anchor[:, 0], k.anchor[:, 1])

        return [(k.anchor[:, 0], k.anchor[:, 1], finish)]

    def _crumple_kids(self, k: _Kids) -> list[tuple[np.ndarray, np.ndarray, Finish]]:
        r, s, P = k.rule, self.s, k.parents
        d = np.stack([np.cos(k.phi), np.sin(k.phi)], axis=1)
        c = k.anchor if r.anchor == "centre" else k.anchor + (k.size / 2)[:, None] * d
        uc = uniform_cols(k.h ^ np.uint64(0xC2), 12)
        hgt = None
        if r.height_fraction is not None:
            # their heights a share of the parent's height scale, as a wrinkle child's
            # (the rule's height_fraction applies; uc's height column draws it)
            assert P.hscale is not None
            flo, fhi = r.height_fraction
            hgt = np.maximum((flo + (fhi - flo) * uc[:, 1]) * P.hscale[k.par], 0.1 * _NM)
            h_hi: np.ndarray | float = hgt
        else:
            h_hi = (r.height_nm or s.crumple_height_nm)[1] * _NM
        vis = self._cull(c[:, 0], c[:, 1], _CRUMPLE_REACH * k.size + h_hi)
        k, c, uc = k.take(vis), c[vis], uc[vis]
        # a crumple lives where the film hangs free, associated or not
        sus = self._suspended(c[:, 0], c[:, 1])
        k, c, uc = k.take(sus), c[sus], uc[sus]
        if hgt is not None:
            hgt = hgt[vis][sus]
        uc[:, 2] = np.mod(k.phi / (2.0 * math.pi), 1.0)  # the ridge's first heading

        def finish(ok: np.ndarray, film: np.ndarray) -> None:
            if np.any(ok):
                q = k.take(ok)
                self._crumple_build(
                    c[ok, 0], c[ok, 1], uc[ok], q.h, q.size, film[ok], r.height_nm, q.attrs,
                    heights=None if hgt is None else hgt[ok],
                )
            self._log(k, instance_ids(k.h), ok, k.anchor[:, 0], k.anchor[:, 1])

        return [(k.anchor[:, 0], k.anchor[:, 1], finish)]

    # --- contamination marks (per cell: earlier scans) ---

    def _contamination(self) -> None:
        s = self.s
        # a mark may overhang its square's bars: look at the squares within its reach
        c = self.w._carrier
        i0, j0, i1, j1 = c.cell_range(self.g.world_bounds(0.71 * s.contamination_size_um[1] * _UM))
        ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij")
        st = self._states(ii.ravel(), jj.ravel())
        cells = np.flatnonzero(st.valid & (st.n_contam > 0))
        if cells.size == 0:
            return
        cnt = st.n_contam[cells]
        cell = np.repeat(cells, cnt)
        slot = np.arange(cell.size) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        h = hash_ints(self.w.key("contam"), st.i[cell], st.j[cell], slot)
        u = uniform_cols(h, 7)
        x0, y0, x1, y1 = c.open_box(st.i[cell], st.j[cell])
        cx = x0 + (x1 - x0) * u[:, 0]
        cy = y0 + (y1 - y0) * u[:, 1]
        size = log_uniform(u[:, 2], *s.contamination_size_um) * _UM
        aspect = np.where(u[:, 3] < 0.5, 1.0, 0.75)
        # an earlier scan deposits a dose's worth of hydrocarbon over its area: a large
        # mark is a thin one (thickness anti-correlated with size, with scatter)
        sc = s.contamination_thickness_scatter
        t = log_uniform((1.0 - sc) * (1.0 - u[:, 2]) + sc * u[:, 4], *s.contamination_nm)
        # a zoom series: each nested mark 1 / ratio the one before, at the same centre
        deeper = (u[:, 6] < s.contamination_nested_deeper).astype(np.int64)
        rep = 1 + np.where(u[:, 5] < s.contamination_nested_fraction, 1 + deeper, 0)
        rep = rep.astype(np.int64)
        idx = np.repeat(np.arange(cell.size), rep)
        lvl = np.arange(idx.size) - np.repeat(np.cumsum(rep) - rep, rep)
        cx, cy, t, cell, h = cx[idx], cy[idx], t[idx], cell[idx], h[idx]
        sx = size[idx] / s.contamination_nested_ratio**lvl
        sy = sx * aspect[idx]
        vis = self._cull(cx, cy, np.hypot(sx, sy))
        if not np.any(vis):
            return
        cx, cy, t, cell, h, lvl, sx, sy = (v[vis] for v in (cx, cy, t, cell, h, lvl, sx, sy))
        th = st.scan_angle[cell]  # the earlier scan's rotation, shared within a square
        ct, sn = np.cos(th)[:, None], np.sin(th)[:, None]
        ex = np.array([-0.5, 0.5, 0.5, -0.5])[None, :] * sx[:, None]
        ey = np.array([-0.5, -0.5, 0.5, 0.5])[None, :] * sy[:, None]
        verts = np.stack([cx[:, None] + ex * ct - ey * sn, cy[:, None] + ex * sn + ey * ct], -1)
        ids = instance_ids(hash_ints(self.w.key("contam_id"), h.view(np.int64), lvl))

        def meta(k: int) -> tuple[str, dict[str, Any]]:
            return "contamination", {
                "thickness_nm": float(t[k]),
                "size_x_nm": float(sx[k]) / _NM,
                "size_y_nm": float(sy[k]) / _NM,
                "nested_level": int(lvl[k]),
            }

        d0 = len(self.deferred)
        self._area_objects(
            verts,
            sx * sy,
            np.hypot(sx, sy),
            t,
            ids,
            self._film_ids(st.i[cell], st.j[cell], np.ones(cell.size, dtype=bool)),
            meta,
            self.hydro_free,
            film_borne=False,
        )
        # the marks' hydrocarbon and labels are laid on a surface in _compose
        self.mark_deferred = (d0, len(self.deferred))

    def _mottle(self) -> np.ndarray:
        """The support's thickness factor (``_common.mottle``): ``_MOTTLE_OCTAVES``
        octaves halving down from ``support_mottle_um``."""
        s = self.s
        period = s.support_mottle_um * _UM
        return mottle(self.g, self.w.mottle_seed, period, s.support_mottle_cv, _MOTTLE_OCTAVES)

    # ----- instances --------------------------------------------------------------------

    # ----- composition ------------------------------------------------------------------

    def _compose(self) -> None:
        s = self.s
        lay = float(self.w.layers)
        flat, mass, cov, li = _deposit_lines(self.g, self.lines)
        masked = np.zeros(self.n_lines, dtype=bool)
        for b in self.lines:
            masked[b.first : b.first + b.verts.shape[0]] = b.masked
        d_out = self.d_out.ravel()
        # the film is gone where its holes are (a broken support's hole is in ``removal``,
        # retracted where its edge rolled): one coverage, not a product of overlapping ones
        keep = self.film_ok * np.clip(1.0 - self.removal, 0.0, 1.0)
        keep *= d_out
        # films on chips and TMD morphologies (worlds/_tmd.py): keep0 is where the film may
        # be, keep where it is (domains, stacks)
        m = self.morph
        keep0 = keep
        if m is not None and m.mask is not None:
            keep = keep0 * m.mask
        if self.crumple_mean:
            # crumples too many to draw: their mean mass, spread over the suspended film
            suspended = (self.cell_px.ravel() >= 0) * (1.0 - self.sup_cov)
            if m is not None:  # where the film is, and thin enough (worlds/_tmd.py)
                suspended = m.crumple_share(suspended)
            self.film_area += self.w.crumple_mean_layers * suspended
        if self.crumple_sup_mean:
            supported = (self.cell_px.ravel() >= 0) * self.sup_cov
            if m is not None:
                supported = m.crumple_share(supported)
            self.film_area += self.w.crumple_supported_mean_layers * supported
        if m is not None and m.custom:
            film = m.film1(lay, keep0, keep, self.island_area + self.film_area)
            sheets = m.sheets(lay, keep0, keep, self.film_area)
        else:
            film = (lay + self.island_area + self.film_area) * keep
            # adsorbate sits on the surfaces of each SHEET of film: a flake adds layers to its
            # sheet, a fold, scroll, wrinkle or crumple adds sheet (film / lay of it)
            sheets = (1.0 + self.film_area / lay) * keep
        if flat.size:
            line = np.bincount(
                flat, np.where(masked[li], mass * keep[flat], mass), minlength=self.npix
            )
            film += line
            sheets += line / lay
        if m is not None:  # what flap folds took, for each instance's own (worlds/_tmd.py)
            m.vacated(keep, flat, mass, li, masked)
        np.maximum(film, 0.0, out=film)
        np.maximum(sheets, 0.0, out=sheets)
        support = self.w.support_nm * self.sup_factor * self.sup_cov * (1.0 - self.broken_cov)
        support *= d_out
        if s.support_mottle_cv > 0.0 and np.any(support):
            support *= self._mottle()
        if self.w.sf_plan is not None:  # support films: the support at its thickness
            self.sf_support = support
        # an earlier scan's hydrocarbon settles on a surface -- the support, the
        # film, a support-film product's overlay -- not across an open hole or beyond a torn
        # film's edge (the whole rectangle once carried it, and its label, over vacuum)
        marks, surface = self.hydro_free, None
        if self.mark_deferred is not None:
            surface = np.maximum(keep, self.sup_cov * (1.0 - self.broken_cov) * d_out)
            marks = self.hydro_free * surface
        hydro = s.adsorbate_nm_per_sheet * sheets + self.hydro_film * keep + marks
        amounts: dict[str, np.ndarray] = {}
        for key, arr in (
            (self.w.support_phase, support),
            (s.film_phase, film),
            ("hydrocarbon", hydro),
            ("PMMA", self.pmma * keep),
            (s.particle_phase, self.particles),
        ):
            if (key == self.w.support_phase and s.support == "none") or not np.any(arr):
                continue
            a = arr.reshape(self.shape).astype(np.float32)
            amounts[key] = amounts[key] + a if key in amounts else a
        if m is not None:
            m.add_amounts(amounts, keep0, keep)
        if self.w.sf_plan is not None:  # support films: an overlay sheet
            _supports.compose(self, amounts)
            sheet = getattr(self, "sf_overlay_presence", None)
            if surface is not None and sheet is not None:  # marks on it too
                more = np.maximum(np.asarray(sheet, dtype=np.float64) - surface, 0.0)
                if np.any(more * self.hydro_free):
                    a = (self.hydro_free * more).reshape(self.shape).astype(np.float32)
                    if "hydrocarbon" in amounts:
                        a = amounts["hydrocarbon"] + a
                    amounts["hydrocarbon"] = a
                surface = surface + more
        if surface is not None:  # each mark's label where it lies
            d0, d1 = self.mark_deferred  # type: ignore[misc]
            for j in range(d0, d1):
                dd = self.deferred[j]
                w = np.asarray(dd[5], dtype=np.float64) * surface[dd[4]]
                self.deferred[j] = (*dd[:5], w, *dd[6:])
        self.amounts = amounts
        n0 = len(self.instances)  # grid catalogue
        self._cell_instances(keep)
        _grids.cell_hook(self, n0)  # grid catalogue: catalogue cells' class and finder
        # rounding noise (a hole's coverage summing to 0.9999999999999999) is no film
        live = keep > 1e-9
        if m is not None:  # openings' labels where they opened film (worlds/_tmd.py)
            m.cut_openings()
        self._flush_deferred(live)
        self._line_instances(flat, cov, np.sign(mass), li, masked, live)
        if m is not None:
            m.annotate(keep, amounts)
        if self.w.sf_plan is not None:  # support films: lines record their material
            _supports.line_own(self, flat, mass, li, masked, keep)

    # --- films on chips and TMD morphologies (worlds/_tmd.py): the support's holes ---------

    def _hole_list(self, cap: int, margin: float = 0.0) -> tuple[np.ndarray, ...] | None:
        """The support's discrete holes that reach the view widened by ``margin``, (x, y,
        radius, hash), or None when more than ``cap`` would (the film's state over each
        hole, ``hole_film_*``)."""
        s = self.s
        z = np.zeros(0)
        if s.support != "holey":
            return z, z, z, np.zeros(0, dtype=np.uint64)
        if _supports.lattice_plan(self.w) is not None:  # support films: its own holes
            return _supports.lattice_hole_list(self, cap, margin)
        g = self.g
        if s.holes == "regular":
            a = s.hole_pitch_um * _UM
            r = s.hole_diameter_um * _UM / 2
            ca, sa = math.cos(self.w.hole_angle), math.sin(self.w.hole_angle)
            ox, oy = self.w.hole_origin
            x0, y0, x1, y1 = g.world_bounds(r + margin)
            dx = np.array([x0, x1, x0, x1]) - ox
            dy = np.array([y0, y0, y1, y1]) - oy
            u, v = (ca * dx + sa * dy) / a, (-sa * dx + ca * dy) / a
            iu = np.arange(math.floor(u.min()), math.ceil(u.max()) + 1)
            iv = np.arange(math.floor(v.min()), math.ceil(v.max()) + 1)
            if iu.size * iv.size > cap:
                return None
            gu, gv = (q.ravel() for q in np.meshgrid(iu, iv))
            cx = ox + a * (ca * gu - sa * gv)
            cy = oy + a * (sa * gu + ca * gv)
            vis = self._cull(cx, cy, r + margin)
            hh = hash_ints(self.w.key("hole_node"), gu[vis], gv[vis])
            return cx[vis], cy[vis], np.full(int(vis.sum()), r), hh
        sig, r_med, lam = self._random_hole_params()
        r_max = r_med * math.exp(4 * sig)
        bx0, by0, bx1, by1 = g.world_bounds(r_max + margin)
        expected = lam * (bx1 - bx0) * (by1 - by0)
        if expected > min(cap, _MAX_RANDOM_HOLES) or s.hole_diameter_um * _UM < self.p:
            return None  # the support is its open fraction here (_random_holes): so the film
        tx, ty = tiles_overlapping((bx0, by0, bx1, by1), TILE_M)
        x, y, u, hh = self._draw("hole_r", tx, ty, lam, 2)
        rr = r_med * np.exp(sig * np.clip(_gauss(u[:, 0], u[:, 1]), -4.0, 4.0))
        vis = self._cull(x, y, rr + margin)
        return x[vis], y[vis], rr[vis], hh[vis]

    def _hole_share(self) -> np.ndarray:
        """Each pixel's share of the support's holes (for the expected film over them)."""
        incell = self.cell_px.ravel() >= 0
        return np.where(incell, self.hole_cov * self.sup_ok, 0.0).astype(np.float64)

    def _void_share(self) -> np.ndarray:
        """Each pixel's share where the film hangs free (no support under it)."""
        incell = self.cell_px.ravel() >= 0
        sup = self.sup_cov * (1.0 - self.broken_cov)
        return np.where(incell, 1.0 - sup, 0.0).astype(np.float64)

    def _cell_instances(self, keep: np.ndarray) -> None:
        """Square, support and film instances of every cell in view (grouped in one sort)."""
        st = self.st
        ncell = self.ni * self.nj
        cell = self.cell_px.ravel()
        sel = np.flatnonzero((cell >= 0) & (self.open_flat > 1e-6))
        if sel.size == 0:
            return
        c = cell[sel].astype(np.int16) if ncell < 32767 else cell[sel]
        order = np.argsort(c, kind="stable")
        sel = sel[order]
        cs = cell[sel]
        w_sq = self.open_flat[sel].astype(np.float64)

        def groups(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            m = w > 1e-6
            return (
                sel[m],
                np.minimum(w[m], 1.0).astype(np.float32),
                np.searchsorted(cs[m], np.arange(ncell + 1)),
            )

        g_sq = groups(w_sq)
        has_support = self.s.support != "none"
        g_sup = (
            groups(w_sq * self.sup_cov[sel] * (1.0 - self.broken_cov[sel])) if has_support else None
        )
        g_film = groups(w_sq * keep[sel])
        kind = "square" if isinstance(self.w._carrier, _Mesh) else "window"
        sup_cls = self.w.support_cls
        film_cls = _layers_class(self.w.layers)
        hm = dict(self.hole_meta, kind=self.s.support)
        film_attrs = {"layers": self.w.layers, "phase": self.s.film_phase}
        inst = self.instances
        for k in np.flatnonzero(np.diff(g_sq[2]) > 0):
            a, b = g_sq[2][k], g_sq[2][k + 1]
            sq = int(self.sq_id[k])
            inst.append(
                Instance(
                    sq,
                    self.grid_id,
                    "square",
                    {
                        "ix": int(st.i[k]),
                        "iy": int(st.j[k]),
                        "kind": kind,
                        "film": int(st.film[k]),
                        "broken": int(st.broken[k]),
                        "torn": int(st.torn[k]),
                    },
                    g_sq[0][a:b],
                    g_sq[1][a:b],
                )
            )
            parent = sq
            if g_sup is not None:
                a, b = g_sup[2][k], g_sup[2][k + 1]
                if b > a:
                    sup = int(self.sup_id[k])
                    attrs = dict(hm, thickness_nm=float(self.w.support_nm * st.support_factor[k]))
                    inst.append(Instance(sup, sq, sup_cls, attrs, g_sup[0][a:b], g_sup[1][a:b]))
                    parent = sup
            a, b = g_film[2][k], g_film[2][k + 1]
            if b > a:
                inst.append(
                    Instance(
                        int(self.film_id[k]),
                        parent,
                        film_cls,
                        dict(film_attrs),
                        g_film[0][a:b],
                        g_film[1][a:b],
                    )
                )


# --- finder -----------------------------------------------------------------
# A carrier with index glyphs gives its finder layout (``finder.FinderLayout``): a window grid's
# (the chip's hole glyphs) or a catalogue template's (its block codes,
# ``worlds/_grids.py``); ``render.render_view`` labels what a view shows of it.


def _finder_layout(self: FilmsOnGrid) -> Any:
    """The carrier's finder layout, or None."""
    c = self._carrier
    if self.spec.carrier == "window_grid":
        return c.chip.finder
    return getattr(c, "finder", None)


FilmsOnGrid.finder_layout = _finder_layout  # type: ignore[attr-defined]

# On a catalogue finder grid (the G200F1) ``placement_glyph_weight`` centres that share of the
# sampled views on and round its codes, as on a window grid: the cells keep
# the rest, in proportion to their areas. Off (0) or without a finder layout, as before.
_placement_boxes_cells = FilmsOnGrid.placement_boxes
_placement_weights_cells = FilmsOnGrid.placement_weights


def _glyph_share(self: FilmsOnGrid) -> Any:
    if self.spec.carrier == "window_grid" or self.spec.placement_glyph_weight <= 0.0:
        return None
    fl = self.finder_layout()
    return fl if fl is not None and fl.glyphs else None


def _placement_boxes(self: FilmsOnGrid) -> np.ndarray:
    fl = _glyph_share(self)
    boxes = _placement_boxes_cells(self)
    return boxes if fl is None else np.concatenate([boxes, fl.placement_boxes()])


def _placement_weights(self: FilmsOnGrid) -> np.ndarray:
    fl = _glyph_share(self)
    if fl is None:
        return _placement_weights_cells(self)
    b = _placement_boxes_cells(self)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    w = self.spec.placement_glyph_weight
    return np.concatenate([area * ((1.0 - w) / float(area.sum())),
                           np.full(len(fl.glyphs), w / len(fl.glyphs))])  # fmt: skip


FilmsOnGrid.placement_boxes = _placement_boxes  # type: ignore[method-assign]
FilmsOnGrid.placement_weights = _placement_weights  # type: ignore[method-assign]
# --- end finder ---


# --- what a view's world carries where a rule overrode the draw ---


def _effective_spec(self: FilmsOnGrid) -> dict[str, Any]:
    """The spec fields a rule of the world decides over the drawn ones (the optional
    ``effective_spec()`` hook: a view sampler records it as ``meta["world_spec_effective"]``):
    on a wide-open catalogue grid (``wide_opening``) the support kind, the support-film
    product kept (its name, or None when the rule dropped it) and the phase of the film the
    support class is made of. {} elsewhere. ``meta["world_spec"]`` stays the drawn spec,
    which rebuilds this world exactly (``from_dict`` applies the rule again); written as the
    effective one it would not, since a dropped product's own fields stay applied."""
    s = self.spec
    if not wide_opening(s):
        return {}
    film = s.support_film
    return {
        "support": s.support,
        "support_film": None if film is None else film.name,
        "support_phase": self.support_phase,
    }


FilmsOnGrid.effective_spec = _effective_spec  # type: ignore[attr-defined]
# --- end ---


__all__ = [
    "ASSOC_CHILDREN",
    "ASSOC_PARENTS",
    "DEFAULT_ASSOCIATIONS",
    "RESOLVE_PX",
    "TILE_M",
    "TMD_FIELDS",
    "AssociationRule",
    "FilmsOnGrid",
    "FilmsOnGridSpec",
    "spec_key_problem",
]
