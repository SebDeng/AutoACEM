"""FIB lift-out half grids: a Cu (or Mo) half disc with posts, label marks and lamellae.

A lift-out grid is a ~25 um
metal sheet cut to a half disc whose flat edge carries a few posts (teeth); FIB
lamellae are welded to the posts' side faces and reach out into vacuum, where the
agent has to find them: at LM in TEM, and by DF-S/HAADF survey frames along the
flanks in STEM. What a view of one shows, and how it is modelled:

- the carrier: the disc of ``disc_diameter_um`` whose centre lies
  ``chord_offset_um`` above the flat edge (the edge is y = 0 of the carrier frame,
  the metal below it), optionally cut straight at ``bottom_cut_um`` below the edge,
  optionally with end walls (inner faces at ``wall_inner_x_um``, ``wall_height_um``
  tall at the inner corner, the top rising outward at ``wall_top_slope_deg``). The
  bulk is opaque (``opaque``): 25 um of Cu sends 0.3 % of a 300 kV beam to DF-S
  and the column reads bulk metal at the DF-S baseline and as dark as vacuum in
  HAADF. Every edge is a WEDGE: the projected thickness rises from 0 over
  ``edge_wall_um`` to ``opaque_um`` and the metal is opaque beyond (fading in from
  ``opaque_fade_start`` of the way, so the signal falls continuously to 0), so a
  rim glows in HAADF (Cu peaks at ~0.7 um at 300 kV) and turns dark as it thickens,
  with the measured edge roughness (``edge_roughness_nm`` rms, correlated over
  ``edge_roughness_corr_um``), sparse notches and burrs (``edge_notch_*``) and a
  smooth variation of the wedge's width along the edges (``edge_wall_cv``). A faint
  smooth leak through bulk metal (``leak_fraction`` of the beam at most, in patches
  covering ``leak_area_fraction`` of it) is the only texture opaque metal shows in
  transmission.
- posts (teeth) on the flat edge: ``posts``, a list of (x_um, width_um, height_um)
  -- the width at mid-height --, a draft (``post_draft_deg``: wider at the root),
  root fillets and rounded tips, a V notch in the tip of wide posts
  (``post_notch_depth_um`` for posts at least ``post_notch_min_width_um`` wide),
  and per-post manufacturing variation (``post_*_jitter``).
- label marks: through-holes (or blind pits) under the posts, ``label_dots`` giving
  each post's layout in units of ``label_dot_pitch_um`` (dx across, dy down) below
  ``label_dot_first_row_um``, and a through-cut numeral (``numeral`` in
  ``numeral_box_um``: a "4" filled as on the 10GM04 micrograph, other digits as
  seven-segment stencils). Holes are vacuum with rims; a pit leaving less than
  ``opaque_um`` of metal (``label_dot_residual_um``) is open with a floor of that
  thickness, a deeper one opaque. The spec refuses dots off the metal, dots of
  neighbouring posts that overlap, and a numeral over a dot.
- lamellae on the posts' side faces (never on a tip unless ``lamella_top_fraction``
  allows it): ``lamella_count`` per grid (all of them placed: a post is drawn among
  those with room, at most ``lamellae_per_post_max`` each, and a lamella that would
  crowd another on its face, ``lamella_min_gap_um``, moves to the other flank or
  another height), on the right with ``lamella_right_fraction``, centred at
  ``lamella_height_frac`` of the post's height, ``lamella_dz_um`` off the focal
  plane. Its windows are drawn first (``window_count`` of ``window_width_um`` x
  ``window_length_um``, sizes kept as drawn) and the slab, at least
  ``lamella_reach_um`` out of the flank (perpendicular to it, +-
  ``lamella_angle_spread_deg``) and ``lamella_extent_um`` along it, grows to hold
  them with their walls, the cap and ``window_margin_um`` from the weld overlap
  (``lamella_weld_overlap_um`` onto the post). Its Pt/C cap runs along the free
  end (``lamella_cap_far_fraction``) or along a long edge; each window starts at
  the cap and runs into the slab from ``window_nm`` under the cap, by
  ``window_wedge_nm_per_um`` a micrometre (thickening, or, negative, thinning toward the
  bottom edge, down to ``window_min_nm``), with terraces along one long edge (``window_steps``
  of ``window_step_nm``, each ``window_step_width_fraction`` of the width from that
  edge: successively narrower thinning passes), the wedge and terraces together
  adding at most ``window_rise_max_nm``, a sloped wall to the frame
  (``window_wall_um``) and curtaining stripes along the milling direction
  (``curtain_*``). The unthinned frame is ``lamella_frame_nm`` thick. Both faces
  carry an amorphous damage layer with implanted Ga (``damage_*``). The cap is
  ion-beam Pt/C/Ga over a first layer of electron-beam Pt/C (``cap_*``: band width,
  compositions and densities), thinned with the window where the window cuts
  through it. A Pt/C weld pad bridges lamella and post (``weld_*``), a needle stub
  may remain at the free end (``needle_stub_*``), Cu sputtered off the post
  redeposits round the weld (``redeposition_*``), earlier scans left contamination
  marks (``lamella_contamination_mean``, ``contamination_*``), a lamella may be lost
  leaving a stub (``lamella_missing_fraction``), a window may have its thin end
  broken out (``window_broken_fraction``) or be milled out to the lamella's free edge,
  without a wall on that side (``window_open_fraction``).
- the FIB process (``thinning_model``; default ``"drawn"``, the ranges above): with ``"fib"`` a
  lamella's windows come from a simplified thinning process instead. Each lamella is thinned
  top-down or inverted (``fib_inverted_fraction``) with a tilt compensation that misses the faces'
  taper by ``fib_tilt_error_deg``: the faces close in (over-compensated) or open by ``2
  tan(error)`` a unit depth away from where the beam entered, the thin end aimed at ``window_nm``
  and stopped off it by ``fib_endpoint_error_nm``; at or below nothing the window has broken
  through on a jagged line. Its curtains fade from where the beam entered (weaker inverted,
  ``fib_curtain_inverted``). The windows run out to the bottom edge
  (``fib_bottom_open_fraction``, a cap along a long edge), which is jagged
  (``fib_edge_jag_*``) and keeps a lip under a top-down window (``fib_lip_*``); the end at the
  post stays at the chunk's thickness (``fib_attachment_*``). The lamella sits turned on the
  post against the beam that thinned it (``fib_mount_rotation_deg``): each window is a box
  along the beam (its walls, curtains and the bottom edge it wore back, ``fib_recess_um``, run
  at the turn; a closed box's far corners are rounded, ``fib_corner_um``), while the cap's
  interface and the outline stay square. What broke through or lies past the edge is no part
  of the labels (a window's label is the material in its box); the plate solve sees the
  lamella whole.
- bending and bend contours (``bend_model``; default ``"mechanics"``): every lamella
  bends under the stresses its milling and mounting leave in it, and a crystalline
  one shows the bend contours that bending puts there, computed, not painted.
  ``worlds.lamella_bending`` solves each lamella once as a thin
  plate (``mechanics.solve_plate``: the damage layers on both faces with their
  front/back asymmetry, ``damage_stress_*`` and ``damage_asymmetry``; the Pt/C cap
  as a deposit through the thickness with a lever near 0 and its in-plane force
  along the cap, ``cap_*``; the weld pad as a face deposit and the weld as the
  clamp, ``weld_stress_mpa``; ``prestress_mpa``; a random mismatch of non-uniform
  milling, ``mismatch_*``; one-sided thinning, ``midplane_offset_fraction``;
  buckling) and caches the solution, so every view of a lamella reuses it. Its
  crystal (``materials.CRYSTAL_KEY``: amorphous phases and MAPbI3 have none) has its
  ``crystal_zone_uvw`` near the beam (``crystal_misorientation_deg``,
  ``crystal_inplane_deg``). Each crystalline footprint (windows and their walls, the
  frame too with ``diffraction_regions="all"``) carries a ``contours.CrystalPatch``:
  its pixels' lattice tilt in the view frame and their crystalline thickness (the
  damage layers off); imaging turns that into the two-beam bright-field factor for
  the view's acceptance (objective aperture in HM, the LM prior in LM, none: the
  contours then show by anomalous absorption, tied to the crystal's mean absorption at
  that acceptance, and, defocused, by their displaced Bragg images,
  ``diffraction_defocus_um``), normalised against the orientation-averaged Bragg loss
  the phase tables already hold (``diffraction_*``), and, if asked
  (``diffraction_stem_max``), the STEM deltas. A view coarser than
  ``diffraction_max_pixel_nm`` shows no computed contours (and solves nothing).
  ``bend_model="procedural"`` keeps the
  earlier painted stand-in: a dome whose contours (``bend_*``) form a star of curved
  double bands through its centre, one per reflection (``bend_directions``), +-1, 2,
  3 ``bend_period_um`` off its axis, taking ``bend_strength`` of the TEM bright field
  where the acceptance is smaller than lambda / d (d: ``bend_d_spacing_nm``, or the
  phase's ``materials.LATTICE_D_NM``) and ``bend_open_fraction`` of that where it is
  not; ``"none"`` shows no contours.
- debris: faint wisps hanging off a post's flank (``debris_per_post``; one was
  seen on a real 10GM04 micrograph): a lobe of ``debris_phase`` up to
  ``debris_size_um`` long, ``debris_nm`` thick at the flank and fading outward
  (``debris_*``: where it hangs, how it droops, its width, mottle and fade).
- layered lamellae (feature "layered lamellae", 2026-10-15; ``layered``, a
  ``worlds.layer_stacks.LayeredSpec``, off at ``layered.fraction`` 0): a lamella may be a
  cross-section of a stack (a device with its metal levels, an oxide film, a GaN HEMT, a
  battery cathode, a perovskite cell) whose layers run under the cap; its frame, windows
  and walls hold the stack at their own thickness, the substrate and epitaxial films bend
  and show contours, and its layers, interfaces, lines, vias, contacts, gates, particles
  and pores are labelled (``worlds.layer_stacks`` draws the stack from a stream of its own,
  ``worlds.lamella_layers`` renders it).

Every number is a spec field with a generic default (a 3.05 mm four-post grid, a
Si lamella).
A range field takes a (lo, hi) pair and a number field a number: which one is the
field's declared type, so a slip fails when the spec is built, naming the field.

API:

- ``FibHalfGridSpec`` (frozen dataclass), units in the field names; ``from_dict``
  rejects unknown keys, takes lists for pairs and the post and dot lists (or numpy
  arrays), numpy numbers as Python numbers; ``to_dict`` is its JSON-ready inverse.
- ``FibHalfGrid(seed, spec)`` implementing ``worlds.base.World`` (``TAG``
  ``"fib_half_grid"``), plus ``placement_boxes()`` and ``placement_weights()``
  (lamellae, post flanks, the flat edge, label marks, the carrier), ``posts``
  (the drawn posts), ``lamellae`` (the drawn lamellae) and ``inside(x, y)``.
- ``spec_key_problem(key)``: why a preset key addresses nothing.

Instances (``labels.VOCABULARY``): carrier > post, label_mark; post > lamella >
thin_window, pt_cap, weld (``kind`` ``"weld"`` or ``"needle_stub"``),
redeposition, contamination (``kind`` ``"scan_mark"``); debris is a root
``contamination`` (``kind`` ``"debris"``). Ids are hashed from the world's seed and
the object's indices, so every view of one world gives an object the same id. A
window narrower or shorter than a pixel is not labelled (its pixels stay the
lamella's). A thin_window carries its thin end, mean and thickest
(``thickness_nm``, ``mean_thickness_nm``, ``max_thickness_nm``: of the material left, a
broken window's from its hole's edge on), its bend contours
(``bent``: 1 painted ones, ``bend_model="procedural"``; -1 computed ones in this view,
whose strength the labels do not hold; 0 none) and the edge it is open to
(``open_side``); a lamella its ``bend_model``, its ``crystal``, ``zone`` and
``misorientation_deg`` (its solved bending, flags included, is
``FibHalfGrid.bending(index)``: solving it for the labels would cost a view that never
needs it, a STEM survey frame, the solve), and the edge its cap runs along
(``cap_edge``); everything on a lamella off the focal plane carries ``dz_um``. Those
edges are named as seen on the carrier, the same on either flank (a
left-flank lamella is a right-flank one mirrored): ``cap_edge`` ``"far"`` is the free
end, ``"top"`` the long edge toward the post's tip (up the face the lamella is welded
to), ``"bottom"`` the other; a window's ``open_side`` is ``""`` (walled on every side),
or, under a cap along the free end, the long edge it is milled out to, ``"high"`` the
one toward the post's tip, ``"low"`` the other, and under a cap along a long edge
``"high"``, the free end. On a lamella standing on a tip or a floor (``side`` ``"top"``)
``"top"`` and ``"high"`` name its left long edge, as the carrier frame is drawn (x to the
right, y up the posts). Welds, redeposition, scan marks
and debris record their own material (``types.Instance.own``), so their labels
score the contrast they cause themselves, not their ring's structure.

How it is done, and why:

- The carrier is analytic. The top of the metal is one function of x (flat edge,
  posts, walls; the draft is >= 0, so nothing overhangs): straight segments, and
  fillet arcs whose distances are exact and found in one pass over each arc's box,
  however finely the view resolves it (chord by chord, a root fillet at 1 um /
  1024^2 took 2-28 s); the inside test uses the outline sampled to 0.02 px near the
  view. The metal is the disc below it and above the cut, less the holes. A pixel
  farther than the wedge, the roughness and the notches plus a pixel from every
  edge is inside or outside; near an edge its depth d (signed distance of its
  centre from the edge, through segment, arc and circle distances, roughness and
  notches added) gives the exact box filter of the locally straight edge, a
  trapezoid CDF along the edge's normal (the rim method of the films world's
  disc): coverage T(d), and the share of each depth band. Each edge pixel is cut
  into eight bands of the wedge it holds (of its own depth range when the pixel is
  smaller than the wedge, of the whole wedge when larger) and each band becomes a
  :class:`~autoacem_scene.worlds.base.Footprint` at its own thickness, so a rim
  narrower than a pixel images as the mean of its thicknesses' signals (within
  ~10 %), not as the signal of its mean thickness (1.4-3x too bright in HAADF, up
  to 50x too dark in DF-S). A band whose pixel is all but opaque is opaque.
- Textures (roughness, notches, the wedge's width, the leak, a wisp's mottle) are
  value noise on the WORLD lattice, interpolated between nodes every period / 8
  (or / 4) when that spans pixels: two views of one place agree pixel for pixel,
  whatever their pixels.
- A lamella is boxes in its slab frame (along the cap s, depth from the cap q):
  silhouette, cap layers, windows, their walls and terraces, the frame, the hole
  of a broken window, each covered exactly for an axis-aligned pixel by a product
  of trapezoid CDFs (off only at corners of rotated pixels), and each a footprint
  with its own composition and thickness. At an edge pixel each region's
  thickness is its profile at the centroid of the pixel's part of each cell (the
  cells are cut at every region's and terrace's edges, so the profiles are linear
  or constant within one): an area average, not a sample at the pixel's centre.
  Curtain harmonics are damped by the pixel's box transfer. A lamella's
  footprints give way to the carrier's metal where they overlap it.
- Weld pads, needle stubs, redeposition, contamination marks (clipped to the
  silhouette, on the material share of each pixel) and debris are area-averaged
  amounts on top (thin, or small, or both). A weld pad or stub that reaches past
  the silhouette is drawn wherever it reaches.
- A lamella off the focal plane is a ``worlds.base.Layer`` (its footprints and
  amounts): STEM imaging spreads the signal it adds over the probe's disc there.
- The bending's draws (loads, crystal) come from a hash stream of their own per
  lamella, so the geometry a seed gives is the same under every ``bend_model``; a
  window opened to the lamella's edge draws from another (``window_open``).
- Placement: views are drawn from boxes round lamellae, post flanks, the flat
  edge, label marks and the whole carrier, with ``placement_*_weight`` each.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np

from .. import raster
from ..contours import CrystalPatch, DiffractionParams
from ..diffraction import orientation_in_view
from ..materials import ATOMIC_WEIGHT, LATTICE_D_NM, PHASES, SYMBOL_Z, atoms_per_nm
from ..types import Grid, Instance, MaterialMap
from . import lamella_bending, lamella_layers  # lamella_layers: "layered lamellae"
from ._common import (
    _INSTANCE_PX,
    _NM,
    _UM,
    IntRange,
    Range,
    _check_field_types,
    _int_uniform,
    _is_real,
    _Keyed,
    _pair,
    _plain_number,
    _RenderBase,
    _shoelace,
    _trap_cdf,
    _trap_cdf_arr,
)
from .base import (
    CompactMaterialMap,
    Footprint,
    Layer,
    attach_to_present,
    hash_ints,
    instance_id,
    log_uniform,
    poisson_counts,
    uniform_cols,
)
from .layer_stacks import LayeredSpec  # feature "layered lamellae" (worlds/layer_stacks.py)
from .layer_stacks import key_problem as _layered_key_problem

_AVOGADRO = 6.02214076e23

# BEGIN feature "liftout-grids": lift-out templates (worlds/_liftout_spec.py, worlds/_liftout.py)
from . import _liftout_spec
from ._liftout_spec import LiftoutSpec

# END feature "liftout-grids"

#: Carrier phases a grid may be made of.
_CARRIER_PHASES = ("Cu", "Mo")
#: Label dots: through-holes, or blind pits leaving ``label_dot_residual_um`` of metal.
_DOT_KINDS = ("hole", "pit")
#: Wedge bands per edge pixel (footprints at their own thickness), and the thinnest band
#: of a pixel holding the wedge's thin end (nm): bands grow geometrically from it.
_BANDS = 8
_THIN_BAND_NM = 10.0
#: Arcs of the carrier's outline are sampled to this chord error (pixels) near the view.
_ARC_TOL_PX = 0.02
#: Edge pixels are those within the wedge, the pixel and this many roughness sigmas.
_ROUGH_SIGMAS = 3.0
#: Standard deviation of 2D value noise with smoothstep weights and U(0, 1) nodes:
#: sqrt(1/12 x (26/35)^2).
_VALUE_NOISE_STD = math.sqrt(1.0 / 12.0) * 26.0 / 35.0
#: A wedge band's open share below this is opaque (its amount would be spread over ~0).
_MIN_OPEN = 1e-4
#: Orders of a bend contour's reflection drawn (+-1 ... +-3 periods from the dome).
_BEND_ORDERS = 3
#: A filled "4" (no counter), as the 10GM04 micrograph shows it, in its box's unit square.
_FILLED_4 = ((0.8, 1.0), (0.55, 1.0), (0.0, 0.45), (0.0, 0.3), (0.55, 0.3), (0.55, 0.0),
             (0.8, 0.0), (0.8, 0.3), (1.0, 0.3), (1.0, 0.45), (0.8, 0.45))  # fmt: skip
#: Seven-segment strokes per digit (a stencil: strokes stay apart, bridged by metal).
_DIGIT_SEGMENTS = {
    "0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd",
    "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg",
}  # fmt: skip
#: Uniforms drawn per lamella (see ``FibHalfGrid._draw_lamellae``).
_LAMELLA_U = 60


# ---------------------------------------------------------------------------------------------
# the spec
# ---------------------------------------------------------------------------------------------

Post = tuple[float, float, float]
Dots = tuple[tuple[tuple[float, float], ...], ...]


def _default_posts() -> tuple[Post, ...]:
    return tuple((x, 60.0, 190.0) for x in (-675.0, -225.0, 225.0, 675.0))


def _default_dots() -> Dots:
    # a generic numbering convention: post k carries k dots in a row
    return tuple(tuple((j - (k - 1) / 2.0, 0.0) for j in range(k)) for k in range(1, 5))


@dataclass(frozen=True)
class FibHalfGridSpec:
    """Every number of a lift-out half grid (see the module docstring); generic defaults."""

    # --- the carrier ---
    carrier_phase: str = "Cu"
    carrier_thickness_um: float = 25.0
    disc_diameter_um: float = 3050.0
    #: The disc's centre above the flat edge (into the vacuum side); negative below it.
    chord_offset_um: float = 0.0
    #: Depth of the straight cut opposite the flat edge, below it (0: no cut).
    bottom_cut_um: float = 0.0
    #: |x| of the end walls' inner faces (0: no walls).
    wall_inner_x_um: float = 0.0
    wall_height_um: float = 300.0
    wall_top_slope_deg: float = 0.0
    wall_fillet_um: float = 20.0
    posts: tuple[Post, ...] = field(default_factory=_default_posts)
    post_draft_deg: float = 1.0
    post_root_fillet_um: float = 10.0
    post_tip_round_um: float = 5.0
    post_notch_min_width_um: float = 80.0
    post_notch_depth_um: float = 0.0
    post_x_jitter_um: float = 0.0
    post_width_jitter_um: float = 0.0
    post_height_jitter_um: float = 0.0
    post_draft_jitter_deg: float = 0.0
    #: The wedge: projected thickness rises from 0 to ``opaque_um`` over this width.
    edge_wall_um: float = 0.2
    edge_wall_cv: float = 0.0
    edge_wall_period_um: float = 20.0
    opaque_um: float = 3.0
    opaque_fade_start: float = 0.5
    edge_roughness_nm: float = 50.0
    edge_roughness_corr_um: float = 1.0
    #: Discrete notches and burrs on top of the roughness: up to ``edge_notch_nm`` deep,
    #: about ``edge_notch_um`` long, on ``edge_notch_fraction`` of the edges' length.
    edge_notch_nm: float = 0.0
    edge_notch_um: float = 0.5
    edge_notch_fraction: float = 0.05
    leak_fraction: float = 0.0
    leak_area_fraction: float = 0.2
    leak_period_um: float = 100.0
    label_dots: Dots = field(default_factory=_default_dots)
    label_dot_diameter_um: float = 30.0
    label_dot_pitch_um: float = 100.0
    label_dot_first_row_um: float = 90.0
    label_dot_kind: str = "hole"
    label_dot_residual_um: float = 5.0
    numeral: str = ""
    #: (x0, x1, depth0, depth1) of the numeral's box, depth below the flat edge.
    numeral_box_um: tuple[float, float, float, float] = (-760.0, -420.0, 330.0, 820.0)
    numeral_stroke_um: float = 90.0
    debris_per_post: float = 0.0
    debris_size_um: Range = (20.0, 150.0)
    debris_nm: Range = (20.0, 200.0)
    debris_phase: str = "a-C"
    #: Where a wisp hangs (share of the post's height), how far it droops or rises off
    #: the flank's normal (+-), its half-height and mottle scale (shares of its size),
    #: how many e-folds it fades over its size, and the mottle's relative depth.
    debris_height_frac: Range = (0.3, 0.95)
    debris_droop_deg: float = 20.0
    debris_width_fraction: Range = (0.25, 0.4)
    debris_mottle_fraction: Range = (0.15, 0.35)
    debris_fade: float = 3.0
    debris_mottle_cv: float = 0.3
    #: A wisp is labelled where it holds at least this share of its thickness at the flank
    #: (a quarter of its flank thickness); a wisp whose
    #: labelled part lies outside the view gives that view no label.
    debris_label_fraction: float = 0.25
    # --- lamellae ---
    lamella_count: IntRange = (0, 4)
    lamellae_per_post_max: int = 2
    lamella_right_fraction: float = 0.5
    lamella_top_fraction: float = 0.0
    lamella_height_frac: Range = (0.45, 0.9)
    lamella_angle_spread_deg: float = 3.0
    lamella_phase: str = "Si"
    #: The slab's reach out of the flank and extent along it: at least these, grown to
    #: hold its windows (a window's drawn size is kept, never clipped to the slab).
    lamella_reach_um: Range = (8.0, 12.0)
    lamella_extent_um: Range = (3.0, 8.0)
    lamella_weld_overlap_um: Range = (0.5, 3.0)
    lamella_cap_far_fraction: float = 0.5
    lamella_frame_nm: Range = (800.0, 2000.0)
    lamella_frame_wall_um: Range = (0.5, 1.5)
    #: Least gap between two lamellae on one face (moved to a free stretch otherwise).
    lamella_min_gap_um: float = 1.0
    #: Height of each lamella off the focal plane (STEM: blurred by alpha |dz|).
    lamella_dz_um: Range = (0.0, 0.0)
    window_count: IntRange = (1, 2)
    window_width_um: Range = (2.0, 5.0)
    window_length_um: Range = (3.0, 10.0)
    window_nm: Range = (30.0, 200.0)
    window_wedge_nm_per_um: Range = (0.0, 30.0)
    #: Terraces along one long edge of the window (successively narrower thinning
    #: passes): how many, each one's step and its width from that edge (share of the
    #: window's width).
    window_steps: IntRange = (0, 3)
    window_step_nm: Range = (30.0, 300.0)
    window_step_width_fraction: Range = (0.05, 0.3)
    #: The wedge and the terraces together thicken a window by at most this (nm).
    window_rise_max_nm: float = 150.0
    window_wall_um: Range = (0.1, 0.5)
    #: Clearance between a window and the weld overlap at the post (um).
    window_margin_um: float = 1.0
    #: The least a thinned window keeps (nm): curtains and wedges never cut through.
    window_min_nm: float = 5.0
    curtain_fraction: float = 0.7
    curtain_nm: Range = (2.0, 20.0)
    curtain_period_um: Range = (0.1, 0.5)
    #: The five curtain stripes' periods, as shares of the drawn period.
    curtain_period_spread: Range = (0.4, 1.6)
    curtain_length_fraction: Range = (0.3, 1.0)
    damage_nm: Range = (2.0, 25.0)
    damage_ga_fraction: Range = (0.01, 0.05)
    cap_band_um: Range = (1.0, 3.0)
    cap_ebid_fraction: Range = (0.1, 0.4)
    cap_ibid_density_g_cm3: Range = (8.0, 12.0)
    cap_ibid_pt_fraction: Range = (0.4, 0.6)
    cap_ibid_ga_fraction: Range = (0.1, 0.2)
    cap_ebid_density_g_cm3: Range = (3.0, 5.0)
    cap_ebid_pt_fraction: Range = (0.15, 0.25)
    weld_size_um: Range = (1.5, 5.0)
    weld_um: Range = (0.3, 2.0)
    weld_two_face_fraction: float = 0.5
    #: The pad's height along the flank over its width out of it, and how far off the
    #: lamella's middle it sits (+- this share of the lamella's extent).
    weld_aspect: Range = (0.5, 1.0)
    weld_offset_fraction: float = 0.25
    needle_stub_fraction: float = 0.3
    needle_stub_um: Range = (1.0, 4.0)
    #: A needle stub's thickness over its diameter.
    needle_stub_aspect: float = 0.6
    redeposition_fraction: float = 0.5
    redeposition_halo_um: Range = (1.0, 5.0)
    redeposition_nm: Range = (5.0, 50.0)
    lamella_contamination_mean: float = 1.0
    contamination_size_um: Range = (0.3, 4.0)
    contamination_nm: Range = (1.0, 10.0)
    #: A scan mark's height over its width (a square or a frame of another aspect).
    contamination_aspect: Range = (0.75, 1.0)
    lamella_missing_fraction: float = 0.05
    lamella_stub_fraction: Range = (0.05, 0.3)
    window_broken_fraction: float = 0.1
    window_hole_fraction: Range = (0.2, 0.8)
    #: Share of lamellae whose windows are milled out to the lamella's free edge (no wall
    #: on that side: either side of a cap along the free end, the free end itself for a cap
    #: along a long edge). A window free on more sides bends more under the same stresses.
    window_open_fraction: float = 0.0
    # --- the FIB process (AutoACEM, 2026-11-14; DESIGN §3.38) ---
    #: "drawn": a window's thickness, wedge and broken end come from the ranges above;
    #: "fib": from a simplified thinning process, one per lamella (the ``fib_*`` fields).
    thinning_model: str = "drawn"
    #: Share of lamellae thinned inverted (the ion beam entering from the lamella's original
    #: bottom edge) rather than top-down (through the cap). AutoTEM 5's recipe thins top-down
    #: (Tsurusawa et al., Sci. Rep. 11, 21599, 2021); inverting is the curtaining remedy.
    fib_inverted_fraction: float = 0.2
    #: The milled faces' taper with no compensation (deg a side), and the error of the tilt
    #: that compensates it (compensation minus taper, deg): positive, over-compensated, the
    #: faces close in away from where the beam enters; negative, they open. AutoTEM's
    #: lamellae close in by about 1 deg toward the bottom edge (about +0.5 a side), so the
    #: range leans positive.
    fib_taper_deg: Range = (1.0, 2.0)
    fib_tilt_error_deg: Range = (-0.3, 1.0)
    #: Where the thinning stopped against what it aimed at, at the window's thin end (nm,
    #: signed): ``window_nm`` is the aim there (AutoTEM sets the boxes' offset so the bottom
    #: edge is thinnest but not gone), and a stop past it breaks the window through.
    fib_endpoint_error_nm: Range = (-50.0, 20.0)
    #: A curtain's strength on an inverted lamella, as a share of a top-down one's (the cap's
    #: unevenness seeds curtains; a bottom edge seeds fewer).
    fib_curtain_inverted: float = 0.3
    #: Share of lamellae (cap along a long edge) whose windows run out to the bottom edge,
    #: with no frame below them.
    fib_bottom_open_fraction: float = 0.8
    #: The bottom edge (cap along a long edge) and a break-through line: their jags' depth (um:
    #: the edge's mean depth and rms about it, a break-through line's rms) and their scale
    #: along the edge (um).
    fib_edge_jag_um: Range = (0.02, 0.15)
    fib_edge_jag_period_um: Range = (0.05, 0.4)
    #: A lip along the bottom edge under a top-down window run out to it (the last box stopped
    #: short of the edge, or material redeposited there): its width (um, 0: none) and
    #: thickness (nm).
    fib_lip_um: Range = (0.0, 0.4)
    fib_lip_nm: Range = (100.0, 400.0)
    #: The unthinned end at the post: its thickness (nm, the chunk's at lift-out) and the strip
    #: of frame between it and the nearest window's wall (um).
    fib_attachment_nm: Range = (2000.0, 5000.0)
    fib_attachment_gap_um: Range = (0.0, 0.5)
    #: The lamella's turn on the post against the ion beam that thinned it (deg, signed): its
    #: windows' walls, curtains and worn bottom edge run along the beam, its cap and outline
    #: do not (about 5 deg is usual).
    fib_mount_rotation_deg: Range = (-6.0, 6.0)
    #: How far a window run out to the bottom edge wore that edge back behind the frame's (um:
    #: the coarse passes ran over it), and the radius the beam tail rounds a closed window's
    #: far corners to (um).
    fib_recess_um: Range = (0.0, 0.8)
    fib_corner_um: Range = (0.05, 0.4)
    # --- bending and bend contours (``worlds.lamella_bending``, ``contours``) ---
    #: "mechanics": computed from the lamella's stresses (plate mechanics + two-beam
    #: diffraction); "procedural": the painted star of the ``bend_*`` fields below;
    #: "none": no bend contours.
    bend_model: str = "mechanics"
    #: Damage layers' intrinsic stress (MPa, tensile positive: signed range, uniform per
    #: lamella), and their front/back asymmetry: per face d (1 +- a) of the lamella's
    #: ``damage_nm`` (|a| uniform in the range, either sign), the stress likewise.
    damage_stress_mpa: Range = (-1000.0, -500.0)
    damage_asymmetry: Range = (0.0, 0.5)
    damage_stress_asymmetry: Range = (0.0, 0.2)
    #: The Pt/C cap's intrinsic stress (MPa, signed range), its lever off the mid-plane
    #: (|e| / t uniform in the range, either sign) and the depth its in-plane force
    #: spreads over (share of the cap's length; ``lamella_bending.cap_prestress``).
    cap_stress_mpa: Range = (-1000.0, 500.0)
    cap_lever_fraction: Range = (0.0, 0.1)
    cap_force_depth_fraction: float = 0.5
    #: The weld pad's intrinsic stress (MPa, signed range).
    weld_stress_mpa: Range = (-1000.0, 500.0)
    #: In-plane stress put in through the weld (MPa, signed range, equibiaxial).
    prestress_mpa: Range = (-50.0, 50.0)
    #: Non-uniform milling: a smooth random front-minus-back force mismatch (N/m rms,
    #: log-uniform; 0 switches it off) of this correlation length (um, log-uniform).
    mismatch_rms_n_per_m: Range = (0.0, 0.0)
    mismatch_length_um: Range = (0.5, 2.0)
    #: Thinning more from one face: the thinned regions' mid-plane sits this share of
    #: (t_frame - t) / 2 off the frame's (|f| uniform in the range, either sign).
    midplane_offset_fraction: Range = (0.0, 0.5)
    #: Buckling modes computed (0: pure bending), the mechanics grid's long side in cells
    #: (the short side at most half of it), and the largest lattice tilt (deg) the linear
    #: plate model is trusted with: a solution beyond it keeps its shape at that amplitude.
    bend_buckling_modes: int = 2
    bend_grid_px: int = 192
    bend_max_tilt_deg: float = 10.0
    #: The lamella's crystal: this zone axis along the beam, misoriented by an angle
    #: uniform in the range (deg) about a random in-plane axis, its reference direction
    #: (100 for a cubic crystal on [001]) at an angle uniform in the range (deg) from the
    #: slab's depth axis.
    crystal_zone_uvw: tuple[int, int, int] = (0, 0, 1)
    crystal_misorientation_deg: Range = (0.0, 5.0)
    crystal_inplane_deg: Range = (0.0, 360.0)
    #: Two-beam diffraction (``contours.DiffractionParams``): anomalous absorption ratio
    #: (capped per reflection by the mean absorption at the view's acceptance), the bound c
    #: on the compounded anomalous loss (N >= exp(-c mu_0 t)), bright-field model
    #: ("dynamical", "symmetric"), Borrmann gain ("kept": the bright flank kept, the
    #: product bounded at the open level; "clipped"), the double-count normalisation
    #: ("orientation", "none"), the reflection caps (outside / inside the acceptance), the
    #: crystalline thickness (nm) from which contours fade out (to none at it, from 3/4 of
    #: it), the tilt (mrad) a view pixel may span before it is sub-sampled, the coarsest
    #: view pixel (nm) that shows computed contours (coarser: none, and no solve), which
    #: regions show contours ("windows": windows and their walls; "all": the frame too),
    #: the cap on reflections of the STEM deltas (0: none; they are below 5e-5 of the
    #: beam at a typical survey geometry, ``contours``), and the TEM image's defocus
    #: (um; the Bragg images of reflections inside the acceptance are displaced by
    #: defocus x 2 theta_B: with no objective aperture that is what shows the low-order
    #: contours as dark and bright pairs; ``TemOptics`` has no defocus, so the world
    #: carries it for its crystals).
    diffraction_absorption_ratio: float = 0.1
    diffraction_loss_bound: float = 1.0
    diffraction_bf_model: str = "dynamical"
    diffraction_gain: str = "kept"
    diffraction_normalisation: str = "orientation"
    diffraction_max_outside: int = 16
    diffraction_max_inside: int = 8
    diffraction_max_nm: float = 400.0
    diffraction_sample_mrad: float = 1.0
    diffraction_max_pixel_nm: float = 100.0
    diffraction_regions: str = "windows"
    diffraction_stem_max: int = 0
    diffraction_defocus_um: float = 0.0
    # --- the procedural stand-in (``bend_model="procedural"`` only) ---
    bend_fraction: float = 0.5
    #: A bent window is a dome: ``bend_directions`` reflections (4: a four-fold star,
    #: as on a cubic crystal near a zone axis) each give a double band through its
    #: centre, the lines +-``bend_period_um`` off the axis (and +-2, 3 times that,
    #: weaker), each ``bend_width_fraction`` of it wide (Gaussian sigma), curved by
    #: ``bend_warp`` of it, taking up to ``bend_strength`` of the electrons.
    bend_period_um: Range = (0.15, 0.6)
    bend_width_fraction: Range = (0.2, 0.4)
    bend_strength: Range = (0.2, 0.6)
    bend_directions: int = 4
    bend_warp: Range = (0.5, 2.0)
    #: Share of the contours' contrast left when the TEM acceptance passes the
    #: reflection (no objective aperture); all of it shows when it does not.
    bend_open_fraction: float = 0.5
    #: Lattice spacing of the bend contours' reflection (0: the phase's textbook one,
    #: ``materials.LATTICE_D_NM``).
    bend_d_spacing_nm: float = 0.0
    # --- where views are centred ---
    placement_lamella_weight: float = 0.45
    placement_flank_weight: float = 0.25
    placement_edge_weight: float = 0.15
    placement_mark_weight: float = 0.05
    placement_carrier_weight: float = 0.1
    # --- BEGIN feature "layered lamellae" ---
    #: Layered lamellae (``worlds.layer_stacks.LayeredSpec``): which lamellae are
    #: cross-sections of a stack and what the stacks are; a preset addresses its fields as
    #: ``layered.<field>`` (and ``layered.<mapping>.<entry>``). Off by default.
    layered: LayeredSpec = field(default_factory=LayeredSpec)
    # --- END feature "layered lamellae" ---
    # --- BEGIN feature "liftout-grids" ---
    #: The lift-out template the carrier is drawn from ("" by default: the fields above draw
    #: it, as before); ``worlds._liftout_spec.LiftoutSpec``, addressed as ``liftout.<key>``.
    #: With a template, ``FibHalfGrid(seed, spec)`` is a ``worlds._liftout.TemplateFibHalfGrid``.
    liftout: LiftoutSpec = field(default_factory=LiftoutSpec)
    # --- END feature "liftout-grids" ---

    def __post_init__(self) -> None:
        _validate(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> FibHalfGridSpec:
        d = _layered_keys(d)  # feature "layered lamellae": layered.* keys -> one LayeredSpec
        d = _liftout_spec.merge_keys(d)  # feature "liftout-grids": liftout.* -> one LiftoutSpec
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - names)
        if unknown:
            raise ValueError(f"unknown FibHalfGridSpec fields: {unknown}")
        kw: dict[str, Any] = {}
        for k, v in d.items():
            v = _plain_number(v)
            if k == "posts":
                v = _posts(v)
            elif k == "label_dots":
                v = _dots(v)
            elif k == "numeral_box_um":
                v = tuple(_plain_number(x) for x in v) if isinstance(v, (list, tuple)) else v
            else:
                v = _pair(v)
            kw[k] = v
        return cls(**kw)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name == "posts":
                v = [list(p) for p in v]
            elif f.name == "label_dots":
                v = [[list(xy) for xy in layout] for layout in v]
            elif f.name == "layered":  # feature "layered lamellae"
                v = v.to_dict()
            elif f.name == "liftout":  # feature "liftout-grids"
                v = LiftoutSpec.to_dict(v)
            elif isinstance(v, tuple):
                v = list(v)
            out[f.name] = v
        return out


def _posts(v: Any) -> Any:
    """Posts from JSON: [x_um, width_um, height_um] triples or {"x_um", ...} objects (or
    an (n, 3) numpy array)."""
    if isinstance(v, np.ndarray):
        v = v.tolist()
    if not isinstance(v, (list, tuple)):
        return v
    out = []
    for p in v:
        if isinstance(p, Mapping):
            if set(p) != {"x_um", "width_um", "height_um"}:
                raise ValueError(f"a post is {{x_um, width_um, height_um}}, got {sorted(p)}")
            p = (p["x_um"], p["width_um"], p["height_um"])
        out.append(tuple(_plain_number(x) for x in p))
    return tuple(out)


def _dots(v: Any) -> Any:
    if isinstance(v, np.ndarray):
        v = v.tolist()
    if not isinstance(v, (list, tuple)):
        return v
    return tuple(tuple(tuple(_plain_number(c) for c in xy) for xy in layout) for layout in v)


def spec_key_problem(key: str) -> str | None:
    """Why ``key`` addresses nothing in a FibHalfGridSpec, or None (a generator checks a
    preset's keys with it)."""
    if str(key).startswith("layered."):  # feature "layered lamellae"
        problem = _layered_key_problem(str(key)[len("layered.") :])
        return None if problem is None else f"{key!r}: {problem}"
    if str(key).startswith("liftout."):  # feature "liftout-grids"
        problem = _liftout_spec.key_problem(str(key)[len("liftout.") :])
        return None if problem is None else f"{key!r}: {problem}"
    if str(key) in {f.name for f in fields(FibHalfGridSpec)}:
        return None
    return f"unknown FibHalfGridSpec field {key!r}"


_STR_FIELDS = (
    "carrier_phase", "lamella_phase", "label_dot_kind", "numeral", "debris_phase", "bend_model",
    "diffraction_bf_model", "diffraction_gain", "diffraction_normalisation", "diffraction_regions",
    "thinning_model",
)  # fmt: skip
_INT_FIELDS = (
    "lamellae_per_post_max", "bend_directions", "bend_buckling_modes", "bend_grid_px",
    "diffraction_max_outside", "diffraction_max_inside", "diffraction_stem_max",
)  # fmt: skip
#: Integer ranges, and ranges that may start at 0 (checked here, not by the shared check).
_INT_RANGES = ("lamella_count", "window_count", "window_steps")
_ZERO_RANGES = (
    "lamella_dz_um", "damage_asymmetry", "damage_stress_asymmetry",
    "cap_lever_fraction", "mismatch_rms_n_per_m", "midplane_offset_fraction",
    "crystal_misorientation_deg", "crystal_inplane_deg",
    "fib_edge_jag_um", "fib_lip_um", "fib_attachment_gap_um", "fib_recess_um",
)  # fmt: skip
#: Ranges of a signed quantity (a stress: tensile positive), lo <= hi.
#: The window's wedge is signed too: a window may thin away from the cap, as an
#: over-tilted final polish leaves it; a thinning window stops at ``window_min_nm``.
_SIGNED_RANGES = (
    "damage_stress_mpa", "cap_stress_mpa", "weld_stress_mpa", "prestress_mpa",
    "window_wedge_nm_per_um", "fib_tilt_error_deg", "fib_mount_rotation_deg",
    "fib_endpoint_error_nm",
)  # fmt: skip
_SPECIAL = ("posts", "label_dots", "numeral_box_um", "chord_offset_um", "crystal_zone_uvw")
#: The choices of the bend and diffraction string fields.
_BEND_MODELS = ("mechanics", "procedural", "none")
_THINNING_MODELS = ("drawn", "fib")
_DIFFRACTION_CHOICES = {
    "diffraction_bf_model": ("dynamical", "symmetric"),
    "diffraction_gain": ("kept", "clipped"),
    "diffraction_normalisation": ("orientation", "none"),
    "diffraction_regions": ("windows", "all"),
}

# BEGIN feature "layered lamellae": the nested spec checks itself (LayeredSpec)
_SPECIAL += ("layered",)


def _layered_keys(d: Mapping[str, Any] | None) -> dict[str, Any]:
    """A spec mapping whose ``layered`` part (a mapping or a LayeredSpec, then the
    ``layered.<field>`` and ``layered.<mapping>.<entry>`` keys, in sorted order) is made
    one LayeredSpec."""
    d = dict(d or {})
    dotted = sorted(str(k) for k in d if str(k).startswith("layered."))
    if "layered" not in d and not dotted:
        return d
    base = d.pop("layered", None)
    merged = dict((base.to_dict() if isinstance(base, LayeredSpec) else base) or {})
    for k in dotted:
        merged[k[len("layered.") :]] = d.pop(k)
    d["layered"] = LayeredSpec.from_dict(merged)
    return d


# END feature "layered lamellae"

# BEGIN feature "liftout-grids": the nested LiftoutSpec checks itself (a template world's own
# effective spec, with the template's carrier phase, is not checked again)
_SPECIAL += ("liftout",)
# END feature "liftout-grids"


def _validate(s: FibHalfGridSpec) -> None:
    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise ValueError(msg)

    _check_field_types(
        s, _STR_FIELDS, _INT_FIELDS, _INT_RANGES + _ZERO_RANGES + _SIGNED_RANGES + _SPECIAL
    )
    for name in _INT_RANGES:
        v = getattr(s, name)
        need(
            isinstance(v, tuple)
            and len(v) == 2
            and all(isinstance(x, int) and not isinstance(x, bool) for x in v)
            and 0 <= v[0] <= v[1],
            f"{name} must be integers 0 <= lo <= hi",
        )
    for name in _ZERO_RANGES:
        v = getattr(s, name)
        need(
            isinstance(v, tuple) and len(v) == 2 and all(_is_real(x) for x in v)
            and 0 <= v[0] <= v[1],
            f"{name} must satisfy 0 <= lo <= hi",
        )  # fmt: skip
    for name in _SIGNED_RANGES:
        v = getattr(s, name)
        need(
            isinstance(v, tuple) and len(v) == 2 and all(_is_real(x) for x in v) and v[0] <= v[1],
            f"{name} must be a (lo, hi) pair of finite numbers with lo <= hi",
        )
    for name in _SIGNED_RANGES:
        bound = 5000.0 if name == "prestress_mpa" else 20000.0
        need(
            all(abs(x) <= bound for x in getattr(s, name)),
            f"{name} must lie within +-{bound:g} MPa",
        )
    z = s.crystal_zone_uvw
    need(
        isinstance(z, tuple) and len(z) == 3 and all(_is_real(c) for c in z)
        and all(float(c).is_integer() for c in z) and any(c != 0 for c in z),
        "crystal_zone_uvw must be three integers [u, v, w], not all 0",
    )  # fmt: skip
    need(s.bend_model in _BEND_MODELS, f"bend_model must be one of {_BEND_MODELS}")
    need(
        s.thinning_model in _THINNING_MODELS,
        f"thinning_model must be one of {_THINNING_MODELS}",
    )
    need(all(abs(x) <= 5.0 for x in s.fib_tilt_error_deg), "fib_tilt_error_deg: within +-5")
    need(s.fib_taper_deg[1] <= 10.0, "fib_taper_deg must lie in (0, 10]")
    need(all(abs(x) <= 500.0 for x in s.fib_endpoint_error_nm), "fib_endpoint_error_nm: +-500")
    need(
        all(abs(x) <= 20.0 for x in s.fib_mount_rotation_deg),
        "fib_mount_rotation_deg: within +-20",
    )
    for name, choices in _DIFFRACTION_CHOICES.items():
        need(getattr(s, name) in choices, f"{name} must be one of {choices}")
    need(s.bend_buckling_modes >= 0, "bend_buckling_modes must be >= 0")
    need(32 <= s.bend_grid_px <= 512, "bend_grid_px must lie in [32, 512]")
    need(
        min(s.diffraction_max_outside, s.diffraction_max_inside, s.diffraction_stem_max) >= 0,
        "diffraction reflection caps must be >= 0",
    )
    need(
        0.0 <= s.diffraction_absorption_ratio < 1.0, "diffraction_absorption_ratio: [0, 1)"
    )
    need(0.0 < s.bend_max_tilt_deg <= 45.0, "bend_max_tilt_deg must lie in (0, 45]")
    for name in (
        "diffraction_max_nm", "diffraction_sample_mrad", "cap_force_depth_fraction",
        "diffraction_max_pixel_nm",
    ):  # fmt: skip
        need(getattr(s, name) > 0.0, f"{name} must be > 0")
    need(s.cap_force_depth_fraction <= 2.0, "cap_force_depth_fraction must lie in (0, 2]")
    need(0.0 < s.diffraction_loss_bound <= 10.0, "diffraction_loss_bound must lie in (0, 10]")
    need(abs(s.diffraction_defocus_um) <= 1000.0, "diffraction_defocus_um: within +-1000")
    need(s.crystal_inplane_deg[1] <= 360.0, "crystal_inplane_deg must lie in [0, 360]")
    need(s.mismatch_rms_n_per_m[1] <= 200.0, "mismatch_rms_n_per_m must lie in [0, 200]")
    for name in ("damage_asymmetry", "damage_stress_asymmetry"):
        need(getattr(s, name)[1] < 1.0, f"{name} must lie in [0, 1)")
    need(s.midplane_offset_fraction[1] <= 1.0, "midplane_offset_fraction must lie in [0, 1]")
    need(s.cap_lever_fraction[1] <= 0.5, "cap_lever_fraction must lie in [0, 0.5]")
    need(s.crystal_misorientation_deg[1] <= 90.0, "crystal_misorientation_deg: at most 90")
    need(_is_real(s.chord_offset_um), "chord_offset_um must be a finite number")
    need(s.carrier_phase in _CARRIER_PHASES, f"carrier_phase must be one of {_CARRIER_PHASES}")
    for name in ("lamella_phase", "debris_phase"):
        key = getattr(s, name)
        need(key in PHASES and PHASES[key].unit == "nm", f"{name} must be a thickness phase")
    need(s.label_dot_kind in _DOT_KINDS, f"label_dot_kind must be one of {_DOT_KINDS}")
    need(all(c in _DIGIT_SEGMENTS for c in s.numeral), "numeral must be digits")
    for name in (
        "carrier_thickness_um", "disc_diameter_um", "edge_wall_um", "edge_wall_period_um",
        "edge_notch_um",
        "opaque_um", "edge_roughness_corr_um", "leak_period_um", "label_dot_diameter_um",
        "label_dot_pitch_um", "numeral_stroke_um", "wall_height_um",
    ):  # fmt: skip
        need(getattr(s, name) > 0.0, f"{name} must be > 0")
    for name in (
        "bottom_cut_um", "wall_inner_x_um", "wall_fillet_um", "post_root_fillet_um",
        "post_tip_round_um", "post_notch_min_width_um", "post_notch_depth_um",
        "post_x_jitter_um", "post_width_jitter_um", "post_height_jitter_um",
        "post_draft_jitter_deg", "edge_wall_cv", "edge_roughness_nm", "label_dot_first_row_um",
        "edge_notch_nm",
        "label_dot_residual_um", "debris_per_post", "lamella_angle_spread_deg",
        "lamella_contamination_mean", "bend_d_spacing_nm", "placement_lamella_weight",
        "placement_flank_weight", "placement_edge_weight", "placement_mark_weight",
        "placement_carrier_weight", "lamella_min_gap_um", "window_margin_um",
        "window_min_nm", "window_rise_max_nm", "weld_offset_fraction", "debris_droop_deg",
        "debris_fade", "debris_mottle_cv",
    ):  # fmt: skip
        need(getattr(s, name) >= 0.0, f"{name} must be >= 0")
    need(0.0 < s.debris_label_fraction <= 1.0, "debris_label_fraction must lie in (0, 1]")
    need(s.needle_stub_aspect > 0.0, "needle_stub_aspect must be > 0")
    need(s.lamella_angle_spread_deg < 45.0, "lamella_angle_spread_deg must lie in [0, 45)")
    need(s.debris_droop_deg < 90.0, "debris_droop_deg must lie in [0, 90)")
    need(s.weld_offset_fraction <= 0.5, "weld_offset_fraction must lie in [0, 0.5]")
    need(s.bend_directions >= 1, "bend_directions must be >= 1")
    need(
        0.0 <= s.bend_open_fraction <= 1.0, "bend_open_fraction must lie in [0, 1]"
    )
    for name in (
        "leak_fraction", "leak_area_fraction", "lamella_right_fraction", "lamella_top_fraction",
        "lamella_cap_far_fraction", "curtain_fraction", "weld_two_face_fraction",
        "edge_notch_fraction",
        "needle_stub_fraction", "redeposition_fraction", "lamella_missing_fraction",
        "window_broken_fraction", "bend_fraction", "window_open_fraction",
        "fib_inverted_fraction", "fib_curtain_inverted", "fib_bottom_open_fraction",
    ):  # fmt: skip
        need(0.0 <= getattr(s, name) <= 1.0, f"{name} must lie in [0, 1]")
    for name in (
        "lamella_height_frac", "curtain_length_fraction", "damage_ga_fraction",
        "cap_ebid_fraction", "cap_ibid_pt_fraction", "cap_ibid_ga_fraction",
        "cap_ebid_pt_fraction", "lamella_stub_fraction", "window_hole_fraction",
        "bend_strength", "debris_height_frac", "weld_aspect", "contamination_aspect",
    ):  # fmt: skip
        need(getattr(s, name)[1] <= 1.0, f"{name} must lie in (0, 1]")
    need(s.window_step_width_fraction[1] <= 0.45, "window_step_width_fraction: at most 0.45")
    need(s.bend_width_fraction[1] <= 0.5, "bend_width_fraction must lie in (0, 0.5]")
    need(
        s.cap_ibid_pt_fraction[1] + s.cap_ibid_ga_fraction[1] < 1.0,
        "the ion-beam cap's Pt and Ga fractions must leave room for carbon",
    )
    need(s.edge_wall_cv < 1.0, "edge_wall_cv must be < 1")
    need(s.opaque_fade_start >= 0.0 and s.opaque_fade_start < 1.0, "opaque_fade_start: [0, 1)")
    need(s.opaque_um <= s.carrier_thickness_um, "opaque_um must not exceed the carrier's thickness")
    need(0.0 <= s.post_draft_deg < 30.0, "post_draft_deg must lie in [0, 30)")
    need(0.0 <= s.wall_top_slope_deg < 60.0, "wall_top_slope_deg must lie in [0, 60)")
    need(s.lamellae_per_post_max >= 1, "lamellae_per_post_max must be >= 1")
    # feature "liftout-grids": a template's lamellae go on its own sites, not these posts
    if isinstance(s.posts, tuple) and not _liftout_spec.template_of(s):
        need(
            s.lamella_count[1] <= len(s.posts) * s.lamellae_per_post_max,
            "lamella_count: more lamellae than the posts hold (lamellae_per_post_max each)",
        )
    need(s.window_count[1] <= 2, "window_count: at most 2 windows per lamella")
    need(s.window_steps[1] <= 5, "window_steps: at most 5 terraces")
    # the posts
    need(isinstance(s.posts, tuple) and len(s.posts) >= 1, "posts: at least one post")
    for k, p in enumerate(s.posts):
        need(
            isinstance(p, tuple) and len(p) == 3 and all(_is_real(v) for v in p),
            f"posts[{k}] must be (x_um, width_um, height_um)",
        )
        need(p[1] > 0.0 and p[2] > 0.0, f"posts[{k}]: width and height must be > 0")
    xs = [p[0] for p in s.posts]
    need(xs == sorted(xs), "posts must be listed left to right")
    r = 0.5 * s.disc_diameter_um
    need(abs(s.chord_offset_um) < 0.9 * r, "chord_offset_um must lie well inside the disc")
    half_chord = math.sqrt(r * r - s.chord_offset_um**2)
    tan_d = math.tan(math.radians(s.post_draft_deg + s.post_draft_jitter_deg))
    ext = []
    for k, (x, w, h) in enumerate(s.posts):
        h_hi = h + s.post_height_jitter_um
        hw0 = 0.5 * (w + s.post_width_jitter_um) + 0.5 * h_hi * tan_d
        hw1 = 0.5 * (w - s.post_width_jitter_um) - 0.5 * h_hi * tan_d
        need(hw1 > 1.5 * s.post_tip_round_um, f"posts[{k}]: the tip is narrower than its rounding")
        need(h - s.post_height_jitter_um > 2.0 * s.post_root_fillet_um, f"posts[{k}] too short")
        if w >= s.post_notch_min_width_um:
            need(
                s.post_notch_depth_um < 0.5 * (h - s.post_height_jitter_um),
                f"posts[{k}]: the notch is deeper than half the post",
            )
        reach = hw0 + s.post_root_fillet_um + s.post_x_jitter_um
        ext.append((x - reach, x + reach))
        need(abs(x) + reach < half_chord, f"posts[{k}] lies beyond the flat edge")
    for k in range(len(ext) - 1):
        need(ext[k][1] < ext[k + 1][0], f"posts {k} and {k + 1} overlap (with their jitter)")
    if s.wall_inner_x_um > 0.0:
        need(
            s.wall_inner_x_um - s.wall_fillet_um > max(abs(a) for e in ext for a in e),
            "the end walls must stand beyond the posts",
        )
        need(s.wall_inner_x_um + s.wall_fillet_um < half_chord, "the end walls lie off the disc")
    if s.bottom_cut_um > 0.0:
        need(
            s.bottom_cut_um + s.chord_offset_um < r * 0.98,
            "bottom_cut_um must cut the disc",
        )
    # the label dots and numeral
    need(isinstance(s.label_dots, tuple), "label_dots: one layout per post")
    for k, layout in enumerate(s.label_dots):
        for xy in layout:
            need(
                isinstance(xy, tuple) and len(xy) == 2 and all(_is_real(c) for c in xy),
                f"label_dots[{k}]: (dx, dy) pairs in pitch units",
            )
            need(xy[1] >= 0.0, f"label_dots[{k}]: dy counts down from the first row (>= 0)")
    need(s.label_dot_diameter_um < s.label_dot_pitch_um, "label dots must not touch")
    need(
        s.label_dot_first_row_um > 0.5 * s.label_dot_diameter_um or not any(s.label_dots),
        "label dots must lie below the flat edge",
    )
    b = s.numeral_box_um
    need(
        isinstance(b, tuple) and len(b) == 4 and all(_is_real(v) for v in b)
        and b[0] < b[1] and 0.0 < b[2] < b[3],
        "numeral_box_um is (x0, x1, depth0, depth1) with x0 < x1 and 0 < depth0 < depth1",
    )  # fmt: skip
    # every dot on the metal: below the edge, above the cut, inside the disc, clear of the
    # other dots (with the posts' jitter) and of the numeral
    rd = 0.5 * s.label_dot_diameter_um
    centres = []
    for k, layout in zip(range(len(s.posts)), s.label_dots, strict=False):
        for dx, dy in layout:
            x = s.posts[k][0] + dx * s.label_dot_pitch_um
            y = -(s.label_dot_first_row_um + dy * s.label_dot_pitch_um)
            need(
                math.hypot(x, y - s.chord_offset_um) + rd + s.post_x_jitter_um < r
                and (s.bottom_cut_um <= 0.0 or -y + rd < s.bottom_cut_um),
                f"label_dots[{k}]: a dot lies off the carrier",
            )
            if s.numeral:
                gx = min(max(x, b[0]), b[1]) - x
                gy = min(max(-y, b[2]), b[3]) + y
                need(math.hypot(gx, gy) > rd, f"label_dots[{k}]: a dot overlaps the numeral")
            centres.append((x, y, k))
    for i, (xa, ya, ka) in enumerate(centres):
        for xb, yb, kb in centres[i + 1 :]:
            slack = 2.0 * s.post_x_jitter_um if ka != kb else 0.0
            need(
                math.hypot(xa - xb, ya - yb) - slack > 2.0 * rd,
                f"label_dots: dots of posts {ka} and {kb} overlap",
            )
    if s.numeral:
        need(
            max(abs(b[0]), abs(b[1])) < r and (s.bottom_cut_um <= 0.0 or b[3] < s.bottom_cut_um)
            and math.hypot(max(abs(b[0]), abs(b[1])), b[3] + s.chord_offset_um) < r,
            "numeral_box_um lies off the carrier",
        )  # fmt: skip
    if s.numeral:
        cell = (b[1] - b[0]) / len(s.numeral)
        need(
            3.5 * s.numeral_stroke_um <= min(cell, b[3] - b[2]),
            "numeral_stroke_um too wide for its box",
        )
    # feature "layered lamellae": its fields were checked when the LayeredSpec was built
    need(isinstance(s.layered, LayeredSpec), "layered must be a LayeredSpec (from_dict maps it)")
    # feature "liftout-grids": likewise the LiftoutSpec
    need(isinstance(s.liftout, LiftoutSpec), "liftout must be a LiftoutSpec (from_dict maps it)")


# ---------------------------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------------------------


def _noise_at(key: int, x: np.ndarray, y: np.ndarray, period_m: float) -> np.ndarray:
    """Zero-mean unit-variance value noise (smoothstep, hashed nodes) at world points."""
    gx, gy = x / period_m, y / period_m
    fx0, fy0 = np.floor(gx), np.floor(gy)
    ix, iy = fx0.astype(np.int64), fy0.astype(np.int64)
    fx, fy = gx - fx0, gy - fy0
    sx, sy = fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy)

    def node(i: np.ndarray, j: np.ndarray) -> np.ndarray:
        return uniform_cols(hash_ints(key, i, j), 1)[..., 0]

    top = node(ix, iy) * (1.0 - sx) + node(ix + 1, iy) * sx
    bot = node(ix, iy + 1) * (1.0 - sx) + node(ix + 1, iy + 1) * sx
    return (top * (1.0 - sy) + bot * sy - 0.5) / _VALUE_NOISE_STD


def _normal_quantile(p: float) -> float:
    """The standard normal quantile (bisection on erf; a world draws it once)."""
    lo, hi = -9.0, 9.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _deposit_factors(density: float, fractions: Mapping[str, float]) -> dict[str, float]:
    """nm of each pure phase per nm of a deposit of this density and atomic composition
    (``fractions``: element -> atomic fraction; Pt -> Pt, C -> a-C, Ga -> Ga)."""
    mean_mass = sum(x * ATOMIC_WEIGHT[SYMBOL_Z[el]] for el, x in fractions.items())
    atoms = density * _AVOGADRO / mean_mass * 1e-23  # atoms per A^2 per nm of deposit
    phase_of = {"Pt": "Pt", "C": "a-C", "Ga": "Ga"}
    return {phase_of[el]: atoms * x / atoms_per_nm(phase_of[el]) for el, x in fractions.items()}


def _anchored_noise(key: int, x: np.ndarray, y: np.ndarray, period: float, h: float) -> np.ndarray:
    """``_noise_at`` at world points, bilinear between nodes of the WORLD lattice of
    spacing ``h`` (the field is smooth on that scale): every view that holds a point
    gives it the same value, whatever its own pixels."""
    gx, gy = x / h, y / h
    fx0, fy0 = np.floor(gx), np.floor(gy)
    fx, fy = gx - fx0, gy - fy0
    ix, iy = fx0.astype(np.int64), fy0.astype(np.int64)
    i0, j0 = int(ix.min()), int(iy.min())
    nw, nh = int(ix.max()) - i0 + 2, int(iy.max()) - j0 + 2
    node = (iy - j0) * nw + (ix - i0)
    if nw * nh <= 4 * x.size + 4096:
        v = _noise_at(
            key, ((i0 + np.arange(nw)) * h)[None, :], ((j0 + np.arange(nh)) * h)[:, None], period
        ).ravel()
        a, b, c, d = v[node], v[node + 1], v[node + nw], v[node + nw + 1]
    else:  # a sparse set of points (pixels along an edge): only the nodes they need
        need = np.unique(np.concatenate([node, node + 1, node + nw, node + nw + 1]))
        v = _noise_at(key, (i0 + need % nw) * h, (j0 + need // nw) * h, period)
        a, b, c, d = (
            v[np.searchsorted(need, q)] for q in (node, node + 1, node + nw, node + nw + 1)
        )
    return (a * (1.0 - fx) + b * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy


def _clip_box(poly: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    """A convex polygon (k, 2) clipped to an axis-aligned box (x0, y0, x1, y1)."""
    pts = [tuple(p) for p in poly]
    for axis, lim, keep_below in ((0, box[0], False), (0, box[2], True), (1, box[1], False),
                                  (1, box[3], True)):  # fmt: skip
        if not pts:
            break
        out = []
        for j in range(len(pts)):
            p, q = pts[j], pts[(j + 1) % len(pts)]
            pin = p[axis] <= lim if keep_below else p[axis] >= lim
            qin = q[axis] <= lim if keep_below else q[axis] >= lim
            if pin:
                out.append(p)
            if pin != qin:
                t = (lim - p[axis]) / (q[axis] - p[axis])
                out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
        pts = out
    return np.array(pts, dtype=np.float64).reshape(-1, 2)


def _wave(wave: dict[str, Any], x: np.ndarray, ps: tuple[float, float]) -> np.ndarray:
    """A hashed rough profile along one axis at ``x`` (metres), of unit rms: sines of drawn
    period, phase and weight, damped by the pixel's box transfer ``ps`` as the curtains
    are (finer than a pixel, it averages out)."""
    out = np.zeros(np.shape(x))
    power = 0.0
    for period, phase, amp in zip(wave["periods"], wave["phases"], wave["amps"], strict=True):
        damp = float(np.sinc(ps[0] / period) * np.sinc(ps[1] / period))
        out = out + amp * damp * np.sin(2.0 * math.pi * x / period + phase)
        power += 0.5 * amp * amp
    return out / math.sqrt(power)


def _window_nm(
    win: dict[str, Any],
    cap_band: float,
    sc: np.ndarray,
    qc: np.ndarray,
    ps: tuple[float, float],
    min_nm: float,
    cut: bool = True,
) -> np.ndarray:
    """A window's thickness (nm) at slab points: ``t0`` under the cap and a wedge away from it
    (thickening, or thinning where the wedge is negative), terraces along one long edge, curtains along the milling direction (damped
    by the pixel's box transfer ``ps``, so stripes finer than a pixel average out instead
    of aliasing); never below ``min_nm``.

    A window of the FIB process (``thinning_model: fib``) fades its curtains from where the
    beam entered (``entry``), and with ``cut`` is gone (0) where it broke through: past its
    jagged ``through`` line, and wherever its curtains cut through it."""
    depth = np.clip(qc - cap_band, 0.0, win["length"])
    t = win["t0"] + win["wedge"] * depth / _UM
    for edge, width, nm in win["steps"]:
        near = (sc - win["s0"]) if edge == 0 else (win["s1"] - sc)
        t = t + nm * (near < width)
    cur = win["curtain"]
    if cur is not None:
        entered = win["length"] - depth if win.get("entry") == "bottom" else depth
        fade = np.clip(1.0 - entered / max(cur["length"], 1e-12), 0.0, 1.0)
        wave = np.zeros(np.broadcast(sc, qc).shape)
        norm = 0.0
        for period, phase, amp in zip(cur["periods"], cur["phases"], cur["amps"], strict=True):
            damp = float(np.sinc(ps[0] / period) * np.sinc(ps[1] / period))
            wave = wave + amp * damp * np.sin(2.0 * math.pi * sc / period + phase)
            norm += amp * amp
        t = t + cur["nm"] * math.sqrt(2.0 / norm) * wave * fade
    if "entry" not in win or not cut:
        return np.maximum(t, min_nm)
    gone = t <= 0.0
    through = win.get("through")
    if through is not None:
        line = through["depth"] + through["jag"] * _wave(through["wave"], sc, ps)
        gone = gone | ((depth > line) if through["side"] == "far" else (depth < line))
    return np.where(gone, 0.0, np.maximum(t, min_nm))


def _frame_nm(L: _Lamella, sc: np.ndarray, qc: np.ndarray) -> np.ndarray:
    """The unthinned frame's thickness (nm) at slab points: ``frame_nm``, and under the FIB
    process the chunk's own thickness at the post, falling to ``frame_nm`` over a wall where
    the coarse thinning began (``attach_u`` out of the post's flank)."""
    if L.fib is None:
        return np.full(np.broadcast(sc, qc).shape, L.frame_nm)
    f = L.fib
    frac = np.clip((L.out_of_post(sc, qc) - f["attach_u"]) / max(f["attach_ramp"], 1e-12), 0, 1)
    return f["attach_nm"] + (L.frame_nm - f["attach_nm"]) * frac


def _box_uv(
    L: _Lamella, win: dict[str, Any], sc: np.ndarray, qc: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Slab points in a window's box under the FIB process: (across, along) the ion beam that
    thinned it (m), from the window's top middle (the cap's edge); the beam runs at the
    lamella's turn on the post (``rot``) to the slab's depth axis."""
    c, sn = math.cos(L.fib["rot"]), math.sin(L.fib["rot"])
    ds, dq = sc - 0.5 * (win["s0"] + win["s1"]), qc - L.cap_band
    return c * ds + sn * dq, -sn * ds + c * dq


def _fib_nm(
    L: _Lamella,
    sc: np.ndarray,
    qc: np.ndarray,
    ps: tuple[float, float],
    least: float,
    cut: bool,
) -> np.ndarray:
    """The thickness (nm) at slab points of a lamella of the FIB process, whatever the region:
    the frame (with the unthinned end at the post), cut down by each window's box (along the
    ion beam, its walls rising to the frame's over ``ramp``, a closed box's far corners rounded
    by the beam tail), the cap thinned with a window at the window's top; with ``cut``, nothing
    where a window broke through or past the bottom edge (worn back behind a window run out
    to it, a lip along it under a top-down one)."""
    B = L.cap_band
    frame = _frame_nm(L, sc, qc)
    t = frame
    qe = np.maximum(qc, B)
    c, sn = math.cos(L.fib["rot"]), math.sin(L.fib["rot"])
    for win in L.windows:
        u, v = _box_uv(L, win, sc, qe)
        hw = 0.5 * (win["s1"] - win["s0"])
        uc = np.clip(u, -hw, hw)
        du = np.abs(u) - hw
        if L.fib["open_bottom"]:
            vc, far = v, np.maximum(du, 0.0)
        else:
            vc = np.minimum(v, win["length"])
            r = min(L.fib["corner"], hw, 0.5 * win["length"])
            ax, ay = du + r, v - win["length"] + r
            far = np.hypot(np.maximum(ax, 0.0), np.maximum(ay, 0.0))
            far = np.maximum(far + np.minimum(np.maximum(ax, ay), 0.0) - r, 0.0)
        # the window's own thickness at the nearest point of its box: its depth from the cap
        # along the slab, its terraces and curtains across the beam
        qn = np.maximum(B + sn * uc + c * vc, B)
        edge = _window_nm(win, B, 0.5 * (win["s0"] + win["s1"]) + uc, qn, ps, least, cut)
        frac = np.clip(far / max(win["ramp"], 1e-12), 0.0, 1.0)
        t = np.minimum(t, edge + (frame - edge) * frac)
    return _fib_edges(L, t, sc, qc, ps) if cut else t


def _fib_edge_line(
    L: _Lamella, sc: np.ndarray, qc: np.ndarray, ps: tuple[float, float]
) -> tuple[np.ndarray, list[tuple[dict[str, Any], np.ndarray]]] | None:
    """The bottom edge of the FIB process at slab points: its line (q, m: jagged, and worn back
    by ``recess`` behind a window run out to it, perpendicular to the beam, falling to the
    frame's edge over the window's walls), and each such window with whether the points lie
    in its box across the beam; None without an edge (a cap at the far end)."""
    edge = L.fib["edge"]
    if edge is None:
        return None
    depth = L.slab()[4]
    line = depth - edge["jag"] * (1.0 + _wave(edge["wave"], sc, ps))
    if not L.fib["open_bottom"] or not L.windows:
        return line, []
    tan = math.tan(L.fib["rot"])
    worn = np.zeros(np.broadcast(sc, qc).shape)
    boxed = []
    for win in L.windows:
        u, _ = _box_uv(L, win, sc, qc)
        hw = 0.5 * (win["s1"] - win["s0"])
        shoulder = np.clip(1.0 - (np.abs(u) - hw) / max(win["ramp"], 1e-12), 0.0, 1.0)
        back = np.maximum(L.fib["recess"] - tan * (sc - 0.5 * (win["s0"] + win["s1"])), 0.0)
        worn = np.maximum(worn, back * shoulder)
        boxed.append((win, np.abs(u) <= hw))
    return line - worn, boxed


def _fib_edges(
    L: _Lamella, t: np.ndarray, sc: np.ndarray, qc: np.ndarray, ps: tuple[float, float]
) -> np.ndarray:
    """``t`` (nm) with the bottom edge of the FIB process (``_fib_edge_line``): nothing past
    it, and the lip a top-down window keeps along it."""
    found = _fib_edge_line(L, sc, qc, ps)
    if found is None:
        return t
    line, boxed = found
    inside = line - qc
    t = np.where(inside <= 0.0, 0.0, t)
    for win, inbox in boxed:
        lip = win.get("lip", 0.0)
        if lip > 0.0:
            nm = win["lip_nm"] * np.maximum(1.0 + 0.3 * _wave(win["lip_wave"], sc, ps), 0.2)
            t = np.where(inbox & (inside > 0.0) & (inside < lip), np.maximum(t, nm), t)
    return t


def _moment(dx: np.ndarray, a: float, b: float) -> np.ndarray:
    """First moment, int_{-inf}^{dx} t phi(t) dt, of a pixel's projection density phi on an
    axis (the sum of two boxes of widths a >= b, as ``_step``): 0 far from the pixel; the
    centroid of the part of the pixel below an edge is this over ``_step``."""
    out = np.zeros_like(dx)
    h1, h2 = 0.5 * (a + b), 0.5 * (a - b)
    band = np.abs(dx) < h1
    if not np.any(band):
        return out
    x = dx[band]
    if b <= 1e-9 * a:
        y = np.clip(x, -0.5 * a, 0.5 * a)
        out[band] = (y * y - 0.25 * a * a) / (2.0 * a)
        return out

    def r3(z: np.ndarray) -> np.ndarray:
        q = np.maximum(z, 0.0)
        return q * q * q

    g = (r3(x + h1) - r3(x + h2) - r3(x - h2) + r3(x - h1)) / (6.0 * a * b)
    out[band] = x * _trap_cdf(x, a, b) - g
    return out


def _region_nm(
    L: _Lamella,
    kind: str,
    k: int,
    sc: np.ndarray,
    qc: np.ndarray,
    ps: tuple[float, float],
    least: float,
    cut: bool = True,
) -> np.ndarray:
    """The thickness (nm) of a lamella region at slab points: the frame's, a window's
    (at the window's top for the cap over it), or a wall's (from the window's edge to the
    frame's over the wall's width); ``least`` is the thinnest a window keeps. A lamella of the
    FIB process has one thickness whatever the region (``_fib_nm``); with ``cut`` (what is
    drawn; the plate solve passes False), what it broke through or left past the bottom edge
    is 0."""
    sc = np.asarray(sc, dtype=np.float64).ravel()
    qc = np.asarray(qc, dtype=np.float64).ravel()
    if L.fib is not None:  # the process's windows are boxes along the beam (``_fib_nm``)
        return _fib_nm(L, sc, qc, ps, least, cut)
    if k < 0:
        return np.full(sc.size, L.frame_nm)
    win = L.windows[k]
    B = L.cap_band
    if kind == "window":
        return _window_nm(win, B, sc, qc, ps, least)
    if kind == "cap_window":
        return _window_nm(win, B, sc, np.full(sc.size, B), ps, least)
    lo, hi, top = win["s0"], win["s1"], B + win["length"]
    edge = _window_nm(win, B, np.clip(sc, lo, hi), np.clip(qc, B, top), ps, least)
    far = np.maximum(np.maximum(lo - sc, sc - hi), np.maximum(qc - top, 0.0))
    frac = np.clip(far / max(win["ramp"], 1e-12), 0.0, 1.0)
    return edge + (L.frame_nm - edge) * frac


#: A rough profile's sines (``_draw_wave``): how many, spread log-evenly over a factor
#: ``_WAVE_SPAN`` either side of the drawn scale, weighted as period ** ``_WAVE_RED`` (more
#: at the long scales, as a milled or broken edge is).
_WAVE_N = 8
_WAVE_SPAN = 3.0
_WAVE_RED = 0.75
_WAVE_UNIFORMS = 1 + 2 * _WAVE_N


def _draw_wave(u: np.ndarray, period_um: tuple[float, float]) -> dict[str, Any]:
    """A rough profile for ``_wave`` from ``_WAVE_UNIFORMS`` uniforms: a log-uniform scale
    (um), then each sine's jittered period and its phase."""
    base = float(log_uniform(u[0], *period_um)) * _UM
    step = 2.0 * math.log(_WAVE_SPAN) / (_WAVE_N - 1)
    periods = [
        base * math.exp(-math.log(_WAVE_SPAN) + step * (j + float(u[1 + j]) - 0.5))
        for j in range(_WAVE_N)
    ]
    return {
        "periods": periods,
        "phases": [2.0 * math.pi * float(u[1 + _WAVE_N + j]) for j in range(_WAVE_N)],
        "amps": [(p / base) ** _WAVE_RED for p in periods],
    }


def _fib_profile(
    fib: dict[str, Any], t_aim: float, length: float, nms: list[float], limit: float
) -> tuple[float, float, list[float], float]:
    """A window's thickness under the cap and wedge (nm, nm/um) from the FIB process, its
    terraces, and the tilt error left (deg). The faces close in by ``2 tan(error)`` a unit
    depth away from where the beam enters (open, for a negative error), so the window is
    thinnest at one end: there it is ``t_aim`` plus the end point's error (at or below 0:
    broken through), and it thickens from there, bounded with the terraces by ``limit`` as
    a drawn wedge is. Top-down the beam enters under the cap, inverted at the far end."""
    rate = 2000.0 * math.tan(math.radians(fib["error_deg"]))  # nm thinner per um in
    span = length / _UM
    rise = abs(rate) * span + sum(nms)
    if rise > limit:
        f = limit / rise
        rate, nms = rate * f, [v * f for v in nms]
    error = math.degrees(math.atan(rate / 2000.0))
    thin = t_aim + fib["endpoint_nm"]
    if fib["inverted"]:  # entered at the far end: thinnest at the cap when the faces close in
        return thin + max(-rate, 0.0) * span, rate, nms, error
    return thin + max(rate, 0.0) * span, -rate, nms, error


def _fib_window(
    win: dict[str, Any], fib: dict[str, Any], error: float, fw: np.ndarray, s: FibHalfGridSpec
) -> None:
    """A window's FIB-process entries: where the beam entered, the tilt error, the jagged
    line where it broke through (if it did) and the lip it keeps on the bottom edge."""
    win["entry"] = "bottom" if fib["inverted"] else "cap"
    win["error_deg"] = error
    t0, wedge, length = win["t0"], win["wedge"], win["length"]
    win["through"] = None
    if wedge < 0.0 and t0 + wedge * length / _UM <= 0.0:
        win["through"] = {"side": "far", "depth": -t0 / wedge * _UM}
    elif wedge > 0.0 and t0 <= 0.0:
        win["through"] = {"side": "cap", "depth": min(-t0 / wedge * _UM, length)}
    if win["through"] is not None:
        win["through"].update(jag=fib["jag"], wave=_draw_wave(fw, s.fib_edge_jag_period_um))
    if fib["lip"] > 0.0:
        win.update(lip=fib["lip"], lip_nm=fib["lip_nm"], lip_wave=fib["lip_wave"])


def _in_box(L: _Lamella, win: dict[str, Any], sc: np.ndarray, qc: np.ndarray) -> np.ndarray:
    """Whether slab points lie in a window's box (under the FIB process), below the cap."""
    u, v = _box_uv(L, win, sc, qc)
    inside = (np.abs(u) <= 0.5 * (win["s1"] - win["s0"])) & (qc >= L.cap_band)
    return inside if L.fib["open_bottom"] else inside & (v <= win["length"])


def _fib_window_cov(
    L: _Lamella,
    kinds: list[tuple[str, int]],
    region_cov: list[tuple[np.ndarray, np.ndarray]],
    sc: np.ndarray,
    qc: np.ndarray,
    n: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The regions' (pixels, coverage) with each window's taken as the lamella's material in
    its box along the beam (under the FIB process the box, not the slab's cells, is the
    window)."""
    host = [r for r, (kind, _) in enumerate(kinds) if kind in ("window", "ramp", "frame")]
    if not host:
        return region_cov
    idx = np.concatenate([region_cov[r][0] for r in host])
    geo = np.concatenate([region_cov[r][1] for r in host])
    total = np.bincount(idx, weights=geo, minlength=n)
    pix = np.flatnonzero(total > 0.0)
    out = list(region_cov)
    for r, (kind, k) in enumerate(kinds):
        if kind == "window":
            inside = pix[_in_box(L, L.windows[k], sc[pix], qc[pix])]
            out[r] = (inside, np.minimum(total[inside], 1.0))
    return out


def _fib_window_labels(L: _Lamella, win: dict[str, Any], least: float) -> None:
    """A window's thinnest, mean and thickest (nm) over the material left in its box, on a
    32 x 32 sampling of the box (its labels)."""
    hw = 0.5 * (win["s1"] - win["s0"])
    u = (np.arange(32) + 0.5) / 32 * 2.0 * hw - hw
    v = (np.arange(32) + 0.5) / 32 * win["length"]
    uu, vv = np.meshgrid(u, v)
    c, sn = math.cos(L.fib["rot"]), math.sin(L.fib["rot"])
    sc = 0.5 * (win["s0"] + win["s1"]) + c * uu - sn * vv
    qc = L.cap_band + sn * uu + c * vv
    keep = (qc > L.cap_band) & (qc < L.slab()[4])
    t = _fib_nm(L, sc[keep], qc[keep], (0.0, 0.0), least, True)
    left = t[t > 0.0]
    win["thin_nm"] = float(left.min()) if left.size else 0.0
    win["mean_nm"] = float(left.mean()) if left.size else 0.0
    win["max_nm"] = float(left.max()) if left.size else 0.0


def _fib_window_attrs(L: _Lamella, win: dict[str, Any]) -> dict[str, Any]:
    """A thin window's FIB-process labels (none for a drawn one): how it was thinned and
    whether, and from where, it broke through."""
    if L.fib is None or "entry" not in win:
        return {}
    through = win["through"]
    return {
        "thinning": "inverted" if L.fib["inverted"] else "top_down",
        "tilt_error_deg": win["error_deg"],
        "compensation_deg": L.fib["taper_deg"] + win["error_deg"],
        "broken": int(through is not None),
        "through_side": "" if through is None else through["side"],
        "through_depth_um": 0.0 if through is None else through["depth"] / _UM,
        "lip_um": win.get("lip", 0.0) / _UM,
    }


def _attach_u(lam: _Lamella, ramp: float, gap: float) -> float:
    """Where the unthinned end at the post gives way to the frame (m out of the flank): a
    wall and a ``gap`` short of the nearest window's wall."""
    if not lam.windows:
        return 0.0
    if lam.cap_edge == "far":
        near = lam.reach - (lam.cap_band + max(w["length"] for w in lam.windows) + ramp)
    else:
        near = min(w["s0"] for w in lam.windows) - ramp
    return max(near - gap - ramp, 0.0)


def _bend_field(b: dict[str, Any], sc: np.ndarray, qc: np.ndarray, pixel: float) -> np.ndarray:
    """A bent window's contours at slab points: the share of the electrons its reflections
    take (0 .. ``strength``). The window is a dome centred at (``sc``, ``qc``) of the bend
    dict: reflection j (``directions`` of them, evenly over 180 deg) is excited along the
    two lines +-``period`` from the dome's axis across it (and, weaker, +-2 and +-3
    periods), so the contours are a star of double bands through the centre, curved by
    a smooth warp of ``warp``; bands combine as independent losses. A band thinner than
    a pixel keeps its integral (drawn half a pixel wide at lower strength). Anchored in
    the slab frame, so views agree."""
    p = b["period"]
    s, q = sc - b["sc"], qc - b["qc"]
    if b["warp"] > 0.0:
        wl = 4.0 * p + 2.0 * b["warp"]  # the warp's length scale: the star's arms bend
        s = s + b["warp"] * _noise_at(b["key"], sc, qc, wl)
        q = q + b["warp"] * _noise_at(b["key"] ^ 0x5A5A, sc, qc, wl)
    w = b["width"] * p  # Gaussian sigma of a band
    we = max(w, 0.5 * pixel)
    keep = np.ones(np.broadcast(s, q).shape)
    n = b["directions"]
    for j in range(n):
        th = b["theta"] + math.pi * j / n
        x = np.abs(s * math.cos(th) + q * math.sin(th))
        for m in range(1, _BEND_ORDERS + 1):
            keep *= 1.0 - (w / we / m) * np.exp(-0.5 * ((x - m * p) / we) ** 2)
    return b["strength"] * (1.0 - keep)


class _Profile:
    """The top of the metal as a function of x: flat edge, posts, end walls (carrier frame).

    A control polygon (left to right, x non-decreasing) whose corners carry fillet
    radii; ``polyline(x0, x1, tol)`` samples the fillets to ``tol`` where they reach
    [x0, x1] and as chords elsewhere.
    """

    def __init__(self, pts: list[tuple[float, float, float]]) -> None:
        self.pts = np.array([(x, y) for x, y, _ in pts], dtype=np.float64)
        n = len(pts)
        # per corner: tangent points, centre, radius, start angle, signed turn
        self.arcs: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float] | None] = [
            None
        ] * n
        for i in range(1, n - 1):
            r = pts[i][2]
            if r <= 0.0:
                continue
            p0, p1, p2 = self.pts[i - 1], self.pts[i], self.pts[i + 1]
            l_in, l_out = float(np.hypot(*(p1 - p0))), float(np.hypot(*(p2 - p1)))
            if l_in <= 0.0 or l_out <= 0.0:
                continue
            d_in, d_out = (p1 - p0) / l_in, (p2 - p1) / l_out
            turn = math.atan2(
                d_in[0] * d_out[1] - d_in[1] * d_out[0], d_in[0] * d_out[0] + d_in[1] * d_out[1]
            )
            if abs(turn) < 1e-9:
                continue
            # the fillet fits in half of each side
            r = min(r, 0.5 * min(l_in, l_out) / math.tan(0.5 * abs(turn)))
            t = r * math.tan(0.5 * abs(turn))
            t1, t2 = p1 - t * d_in, p1 + t * d_out
            left = np.array([-d_in[1], d_in[0]])
            c = t1 + (r if turn > 0 else -r) * left
            a0 = math.atan2(t1[1] - c[1], t1[0] - c[0])
            self.arcs[i] = (t1, t2, c, r, a0, turn)

    def pieces(
        self, x0: float, x1: float
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, float, float, float]]]:
        """The outline as straight segments (a, b: (n, 2)) and the fillet arcs that reach
        [x0, x1] as (centre, radius, start angle, signed turn); arcs elsewhere as chords."""
        a, b, arcs = [], [], []
        prev = self.pts[0]
        for i in range(1, len(self.pts) - 1):
            arc = self.arcs[i]
            if arc is None:
                a.append(prev)
                b.append(self.pts[i])
                prev = self.pts[i]
                continue
            t1, t2, c, r, a0, turn = arc
            a.append(prev)
            b.append(t1)
            if t2[0] >= x0 and t1[0] <= x1:
                arcs.append((c, r, a0, turn))
            else:
                a.append(t1)
                b.append(t2)
            prev = t2
        a.append(prev)
        b.append(self.pts[-1])
        return np.array(a), np.array(b), arcs

    def polyline(self, x0: float, x1: float, tol: float) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [self.pts[0, 0]], [self.pts[0, 1]]
        n = len(self.pts)
        for i in range(1, n - 1):
            arc = self.arcs[i]
            if arc is None:
                xs.append(self.pts[i, 0])
                ys.append(self.pts[i, 1])
                continue
            t1, t2, c, r, a0, turn = arc
            if t2[0] >= x0 and t1[0] <= x1:
                step = 2.0 * math.acos(max(1.0 - tol / r, -1.0))
                m = max(2, math.ceil(abs(turn) / max(step, 1e-9)))
                ang = a0 + turn * np.linspace(0.0, 1.0, m + 1)
                xs.extend((c[0] + r * np.cos(ang)).tolist())
                ys.extend((c[1] + r * np.sin(ang)).tolist())
            else:
                xs += [t1[0], t2[0]]
                ys += [t1[1], t2[1]]
        xs.append(self.pts[-1, 0])
        ys.append(self.pts[-1, 1])
        px, py = np.array(xs), np.array(ys)
        return np.maximum.accumulate(px), py  # rounding never runs x backwards


@dataclass
class _Lamella:
    """One lamella in world metres (``FibHalfGrid.lamellae``); see the module docstring."""

    index: int
    post: int
    side: str  # "left", "right", "top"
    anchor: tuple[float, float]
    u: tuple[float, float]  # out of the post
    v: tuple[float, float]  # along the flank
    reach: float
    extent: float
    overlap: float
    cap_edge: str  # "far", "top", "bottom"
    frame_nm: float
    windows: list[dict[str, Any]]
    cap_band: float
    ebid_fraction: float
    ibid: dict[str, float]
    ebid: dict[str, float]
    damage_nm: float
    ga_fraction: float  # atomic fraction of Ga in the damage layers
    ga_per_nm: float  # nm of Ga phase per nm of damage layer
    weld: dict[str, Any]
    stub: dict[str, Any] | None
    redeposition: dict[str, Any] | None
    missing: bool
    stub_fraction: float
    bend: dict[str, Any] | None
    contamination: list[dict[str, Any]]
    ibid_atomic: dict[str, float] = field(default_factory=dict)
    hash: int = 0
    dz: float = 0.0  # height off the focal plane, m
    #: The drawn loads of the computed bending (``lamella_bending``), and the crystal:
    #: {"name", "U" (crystal -> world), "zone", "misorientation_rad", "inplane_rad"} or None.
    mech: dict[str, Any] = field(default_factory=dict)
    crystal: dict[str, Any] | None = None
    _cells: Any = None
    # BEGIN feature "layered lamellae": the lamella's stack (``layer_stacks.Stack``; None:
    # one phase), and the phase its plate is solved as (None: ``lamella_phase``)
    stack: Any = None
    plate_phase: str | None = None
    # END feature "layered lamellae"
    #: The FIB process's draws (``thinning_model: fib``; None: drawn): "inverted",
    #: "taper_deg", "error_deg", "attach_u" / "attach_nm" / "attach_ramp" (the unthinned end),
    #: "edge" (the jagged bottom edge, or None), "lip" / "lip_nm" (under a top-down window).
    fib: dict[str, Any] | None = None

    def out_of_post(self, sc: np.ndarray, qc: np.ndarray) -> np.ndarray:
        """How far slab points lie out of the post's flank (m; negative over the post)."""
        return self.reach - qc if self.cap_edge == "far" else sc

    def outline_box(self) -> tuple[float, float, float, float]:
        """The silhouette's world box."""
        c = self.corners()
        return (c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max())

    def box(self) -> tuple[float, float, float, float]:
        """World box of everything the lamella holds: silhouette, weld pad, needle stub."""
        x0, y0, x1, y1 = self.outline_box()
        for b in (self.weld, self.stub):
            if b:
                x0, y0 = min(x0, b["x"] - b["r"]), min(y0, b["y"] - b["r"])
                x1, y1 = max(x1, b["x"] + b["r"]), max(y1, b["y"] + b["r"])
        return (x0, y0, x1, y1)

    def u_max(self) -> float:
        """How far the material reaches out of the flank (a lost lamella's stub less)."""
        return self.stub_fraction * self.reach if self.missing else self.reach

    def corners(self) -> np.ndarray:
        """The silhouette's corners (4, 2), world metres."""
        ax, ay = self.anchor
        out = []
        for uu, vv in (
            (-self.overlap, -self.extent / 2), (self.reach, -self.extent / 2),
            (self.reach, self.extent / 2), (-self.overlap, self.extent / 2),
        ):  # fmt: skip
            out.append((ax + uu * self.u[0] + vv * self.v[0], ay + uu * self.u[1] + vv * self.v[1]))
        return np.array(out)

    def slab(self) -> tuple[tuple[float, float], tuple[float, float], float, float, float]:
        """(s axis, q axis, s0, s1, depth D) of the slab frame (s along the cap, q into
        the slab from the cap's outer edge), as world unit vectors and metres."""
        u, v = self.u, self.v
        if self.cap_edge == "far":
            return v, (-u[0], -u[1]), -self.extent / 2, self.extent / 2, self.reach + self.overlap
        if self.cap_edge == "top":
            return u, (-v[0], -v[1]), -self.overlap, self.reach, self.extent
        return u, v, -self.overlap, self.reach, self.extent

    def cells(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list, list]:
        """The slab frame cut at every region's edges: (s edges, q edges, region of each
        cell (-1: none), the regions as (kind, window), each region's cells). Cell (i, j)
        is [s_i-1, s_i) x [q_j-1, q_j) (``searchsorted(..., side="right")`` indices)."""
        if self._cells is not None:
            return self._cells
        _, _, s0, s1, depth = self.slab()
        cap, ibid = self.cap_band, self.cap_band * (1.0 - self.ebid_fraction)
        sb, qb = {s0, s1}, {0.0, depth, cap, ibid}
        for w in self.windows:
            sb |= {w["s0"] - w["ramp"], w["s0"], w["s1"], w["s1"] + w["ramp"]}
            # the terraces' edges: a cell holds one thickness step (exact area averages)
            sb |= {w["s0"] + wd if edge == 0 else w["s1"] - wd for edge, wd, _ in w["steps"]}
            qb |= {cap + w["length"], cap + w["length"] + w["ramp"]}
            if w["hole"] > 0.0:
                qb.add(min(w["hole"], depth))
        s_br = np.array(sorted(sb))
        q_br = np.array(sorted(v for v in qb if 0.0 <= v <= depth))
        kinds: list[tuple[str, int]] = []
        table = np.full((s_br.size + 1, q_br.size + 1), -1, dtype=np.int64)
        for i in range(1, s_br.size):
            for j in range(1, q_br.size):
                kind = self._classify(0.5 * (s_br[i - 1] + s_br[i]), 0.5 * (q_br[j - 1] + q_br[j]))
                if kind is None:
                    continue
                if kind not in kinds:
                    kinds.append(kind)
                table[i, j] = kinds.index(kind)
        cells: list[list[tuple[int, int]]] = [[] for _ in kinds]
        for i, j in zip(*np.nonzero(table >= 0), strict=True):
            cells[table[i, j]].append((int(i), int(j)))
        self._cells = (s_br, q_br, table, kinds, cells)
        return self._cells

    def _classify(self, s: float, q: float) -> tuple[str, int] | None:
        """Which region holds slab point (s, q): a cap layer, a window (with the cap over
        it and its wall), the frame, or None (outside, or broken out)."""
        _, _, s0, s1, depth = self.slab()
        if not (s0 < s < s1 and 0.0 < q < depth):
            return None
        cap, ibid = self.cap_band, self.cap_band * (1.0 - self.ebid_fraction)
        for k, w in enumerate(self.windows):
            bottom = cap + w["length"]
            if w["s0"] < s < w["s1"]:
                if q < w["hole"]:
                    return None
                if q < cap:
                    return ("cap_window", k)
                if q < bottom:
                    return ("window", k)
                if q < bottom + w["ramp"]:
                    return ("ramp", k)
                return ("frame", -1)
            if w["s0"] - w["ramp"] < s < w["s1"] + w["ramp"] and cap <= q < bottom + w["ramp"]:
                return ("ramp", k)
        if q < ibid:
            return ("ibid", -1)
        if q < cap:
            return ("ebid", -1)
        return ("frame", -1)

    def slab_coords(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dx, dy = x - self.anchor[0], y - self.anchor[1]
        uu = dx * self.u[0] + dy * self.u[1]
        vv = dx * self.v[0] + dy * self.v[1]
        if self.cap_edge == "far":
            return vv, self.reach - uu
        if self.cap_edge == "top":
            return uu, self.extent / 2 - vv
        return uu, vv + self.extent / 2


#: An edge's name across the lamella's long axis, mirrored (``_edge_name``).
_MIRRORED = {"top": "bottom", "bottom": "top", "low": "high", "high": "low"}


def _edge_name(L: _Lamella, name: str) -> str:
    """An edge of lamella ``L`` (its ``cap_edge``, or ``"low"`` / ``"high"`` along its slab's
    s axis, a window's open side) as its labels name it: as seen on the carrier, the same on
    either flank (module docstring). The slab frame's v is u turned anticlockwise, so it
    points up a right flank and down a left one: there the long edges' names swap ("top"
    and "bottom"; "low" and "high" under a cap along the free end, where s runs along v).
    The free end ("far", and "high" under a cap along a long edge, where s runs along u) is
    the same on both (a left-flank lamella's "top" is its upper edge)."""
    if L.side != "left" or (name in ("low", "high") and L.cap_edge != "far"):
        return name
    return _MIRRORED.get(name, name)


# ---------------------------------------------------------------------------------------------
# the world
# ---------------------------------------------------------------------------------------------


class FibHalfGrid(_Keyed):
    """A seeded FIB lift-out half grid (see the module docstring); implements ``World``."""

    TAG = "fib_half_grid"

    # BEGIN feature "liftout-grids": a spec naming a lift-out template makes a TemplateFibHalfGrid
    def __new__(
        cls, seed: int = 0, spec: FibHalfGridSpec | Mapping[str, Any] | None = None, *,
        tag: str = TAG,
    ) -> Any:  # fmt: skip
        if cls is FibHalfGrid and _liftout_spec.template_of(spec):
            from ._liftout import TemplateFibHalfGrid

            return super().__new__(TemplateFibHalfGrid)
        return super().__new__(cls)

    # END feature "liftout-grids"

    def __init__(
        self, seed: int, spec: FibHalfGridSpec | Mapping[str, Any] | None = None, *,
        tag: str = TAG,
    ) -> None:  # fmt: skip
        if spec is None:
            spec = FibHalfGridSpec()
        elif isinstance(spec, Mapping):
            spec = FibHalfGridSpec.from_dict(spec)
        self.seed = int(seed)
        self.tag = tag
        self.spec = s = spec
        self._k: dict[str, int] = {}
        self.r_disc = 0.5 * s.disc_diameter_um * _UM
        self.c_disc = s.chord_offset_um * _UM
        self.cut = s.bottom_cut_um * _UM
        self.wall_m = s.edge_wall_um * _UM
        self.opaque_nm = s.opaque_um * 1e3
        self.rough_m = s.edge_roughness_nm * _NM
        self.notch_m = s.edge_notch_nm * _NM if s.edge_notch_fraction > 0.0 else 0.0
        #: How far an edge strays from the profile: roughness and notches.
        self.stray_m = _ROUGH_SIGMAS * self.rough_m + self.notch_m
        self.posts = self._draw_posts()
        self.profile = self._build_profile()
        self.dots = self._build_dots()
        self.strokes = self._build_numeral()
        self.lamellae = self._draw_lamellae()
        self.debris = self._draw_debris()
        self._placement: tuple[np.ndarray, np.ndarray] | None = None
        #: The cache key of the lamellae's mechanics, what solving them needs (not the
        #: world: a view's lazy tilt fields hold it), and the contours' diffraction setup.
        self.mechanical_key = lamella_bending.mechanical_key(s)
        self.bend_inputs = lamella_bending.BendInputs(
            self.seed, s, self.mechanical_key, functools.partial(_region_nm, least=s.window_min_nm, cut=False),
            self.tag,
        )
        self.diffraction_params = DiffractionParams(
            absorption_ratio=s.diffraction_absorption_ratio,
            bf_model=s.diffraction_bf_model,
            gain=s.diffraction_gain,
            normalisation=s.diffraction_normalisation,
            max_outside=s.diffraction_max_outside,
            max_inside=s.diffraction_max_inside,
            max_nm=s.diffraction_max_nm,
            stem_max=s.diffraction_stem_max,
            loss_bound=s.diffraction_loss_bound,
            defocus_m=s.diffraction_defocus_um * _UM,
        )

    # --- World protocol -----------------------------------------------------------------

    def phases(self) -> tuple[str, ...]:
        s = self.spec
        keys = [s.carrier_phase, s.lamella_phase, "Pt", "a-C", "Ga", "hydrocarbon"]
        if s.debris_per_post > 0.0:
            keys.append(s.debris_phase)
        if s.layered.fraction > 0.0:  # feature "layered lamellae": its stacks' phases
            keys += [ph for lam in self.lamellae if lam.stack is not None
                     for ph in lam.stack.phases]  # fmt: skip
        return tuple(dict.fromkeys(keys))

    def extent_m(self) -> tuple[float, float, float, float]:
        r, c = self.r_disc, self.c_disc
        y0 = c - r if self.cut <= 0.0 else max(c - r, -self.cut)
        top = float(np.max(self.posts["h"]))
        if self.wall_x > 0.0:
            top = max(top, self._wall_top(r))
        reach = max([L.reach for L in self.lamellae] + [self.spec.lamella_reach_um[1] * _UM])
        return (-r, y0, r, min(c + r, top + reach + 20 * _UM))

    def render(self, grid: Grid) -> MaterialMap:
        return _Render(self, grid).run_and_release()

    # --- where things are ---------------------------------------------------------------

    def inside(self, x_m: Any, y_m: Any) -> np.ndarray:
        """Whether world points lie in the metal (bulk or wedge), ignoring roughness."""
        x = np.atleast_1d(np.asarray(x_m, dtype=np.float64))
        y = np.atleast_1d(np.asarray(y_m, dtype=np.float64))
        px, py = self.profile.polyline(float(x.min()) - 1e-6, float(x.max()) + 1e-6, 1e-9)
        return self._inside(x, y, px, py)

    def _inside(self, x: np.ndarray, y: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        ok = np.hypot(x, y - self.c_disc) <= self.r_disc
        ok &= y <= np.interp(x, px, py)
        if self.cut > 0.0:
            ok &= y >= -self.cut
        return ok & ~self._in_holes(x, y)

    def _in_holes(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        hole = np.zeros(x.shape, dtype=bool)
        dx, dy, dr = self.dots["x"], self.dots["y"], self.dots["r"]
        for k in np.flatnonzero(self.dots["hole"]):
            hole |= (x - dx[k]) ** 2 + (y - dy[k]) ** 2 <= dr[k] ** 2
        for poly in self.strokes:
            hole |= _in_polygon(x, y, poly)
        return hole

    def placement_boxes(self) -> np.ndarray:
        """World boxes worth centring a view in (``worlds.base``): every lamella, both
        flanks of every post, the flat edge between them, the label marks and the
        whole carrier; drawn with ``placement_weights``."""
        if self._placement is None:
            self._placement = self._build_placement()
        return self._placement[0].copy()

    def placement_weights(self) -> np.ndarray:
        if self._placement is None:
            self._placement = self._build_placement()
        return self._placement[1].copy()

    def _build_placement(self) -> tuple[np.ndarray, np.ndarray]:
        s = self.spec
        boxes: list[tuple[float, float, float, float]] = []
        weights: list[float] = []

        def add(group: list[tuple[float, float, float, float]], total: float) -> None:
            if group and total > 0.0:
                boxes.extend(group)
                weights.extend([total / len(group)] * len(group))

        add([L.box() for L in self.lamellae], s.placement_lamella_weight)
        band = 2 * _UM  # the generator grows a box by up to half a field
        flanks = []
        P = self.posts
        for k in range(P["x"].size):
            for sign in (-1.0, 1.0):
                xr = P["x"][k] + sign * P["hw0"][k]
                xt = P["x"][k] + sign * P["hw1"][k]
                flanks.append((min(xr, xt) - band, -band, max(xr, xt) + band, P["h"][k] + band))
        add(flanks, s.placement_flank_weight)
        edges = []
        xs = sorted(
            [(P["x"][k] - P["hw0"][k], P["x"][k] + P["hw0"][k]) for k in range(P["x"].size)]
        )
        lim = self.wall_x if self.wall_x > 0.0 else math.sqrt(self.r_disc**2 - self.c_disc**2)
        stops = [-lim] + [v for pair in xs for v in pair] + [lim]
        for a, b in zip(stops[0::2], stops[1::2], strict=True):
            if b - a > 2 * band:
                edges.append((a, -band, b, band))
        add(edges, s.placement_edge_weight)
        marks = []
        for k in range(self.dots["x"].size):
            r = self.dots["r"][k]
            marks.append(
                (self.dots["x"][k] - 2 * r, self.dots["y"][k] - 2 * r,
                 self.dots["x"][k] + 2 * r, self.dots["y"][k] + 2 * r)
            )  # fmt: skip
        if self.strokes:
            st = np.concatenate(self.strokes)
            marks.append((st[:, 0].min(), st[:, 1].min(), st[:, 0].max(), st[:, 1].max()))
        add(marks, s.placement_mark_weight)
        x0, y0, x1, y1 = self.extent_m()
        add([(x0, y0, x1, min(y1, float(np.max(P["h"]))))], s.placement_carrier_weight)
        if not boxes:
            boxes, weights = [self.extent_m()], [1.0]
        return np.array(boxes, dtype=np.float64), np.array(weights, dtype=np.float64)

    # --- construction -------------------------------------------------------------------

    def _draw_posts(self) -> dict[str, np.ndarray]:
        s = self.spec
        n = len(s.posts)
        u = uniform_cols(hash_ints(self.key("post"), np.arange(n)), 4)
        base = np.array(s.posts, dtype=np.float64)
        x = (base[:, 0] + s.post_x_jitter_um * (2 * u[:, 0] - 1)) * _UM
        w = (base[:, 1] + s.post_width_jitter_um * (2 * u[:, 1] - 1)) * _UM
        h = (base[:, 2] + s.post_height_jitter_um * (2 * u[:, 2] - 1)) * _UM
        draft = np.radians(s.post_draft_deg + s.post_draft_jitter_deg * (2 * u[:, 3] - 1))
        draft = np.maximum(draft, 0.0)
        hw0 = 0.5 * w + 0.5 * h * np.tan(draft)
        hw1 = 0.5 * w - 0.5 * h * np.tan(draft)
        notch = np.where(base[:, 1] >= s.post_notch_min_width_um, s.post_notch_depth_um * _UM, 0.0)
        notch = np.minimum(notch, 0.5 * h)
        return {"x": x, "w": w, "h": h, "draft": draft, "hw0": hw0, "hw1": hw1, "notch": notch}

    @property
    def wall_x(self) -> float:
        return self.spec.wall_inner_x_um * _UM

    def _wall_top(self, x: float) -> float:
        s = self.spec
        return (s.wall_height_um * _UM + (abs(x) - self.wall_x) * math.tan(
            math.radians(s.wall_top_slope_deg)))  # fmt: skip

    def _build_profile(self) -> _Profile:
        s, P = self.spec, self.posts
        big = self.r_disc + 2e-3
        rf, rt, rw = s.post_root_fillet_um * _UM, s.post_tip_round_um * _UM, s.wall_fillet_um * _UM
        pts: list[tuple[float, float, float]] = []
        wx = self.wall_x
        if wx > 0.0:
            pts += [(-big, self._wall_top(big), 0.0), (-wx, self._wall_top(wx), rt), (-wx, 0.0, rw)]
        else:
            pts.append((-big, 0.0, 0.0))
        for k in range(P["x"].size):
            xc, h, hw0, hw1, nd = (float(P[q][k]) for q in ("x", "h", "hw0", "hw1", "notch"))
            pts += [(xc - hw0, 0.0, rf), (xc - hw1, h, rt)]
            if nd > 0.0:
                pts.append((xc, h - nd, 0.0))
            pts += [(xc + hw1, h, rt), (xc + hw0, 0.0, rf)]
        if wx > 0.0:
            pts += [(wx, 0.0, rw), (wx, self._wall_top(wx), rt), (big, self._wall_top(big), 0.0)]
        else:
            pts.append((big, 0.0, 0.0))
        return _Profile(pts)

    def _build_dots(self) -> dict[str, np.ndarray]:
        s, P = self.spec, self.posts
        xs, ys, post, slot = [], [], [], []
        pitch = s.label_dot_pitch_um * _UM
        for k, layout in zip(range(P["x"].size), s.label_dots, strict=False):
            for j, (dx, dy) in enumerate(layout):
                xs.append(float(P["x"][k]) + dx * pitch)
                ys.append(-(s.label_dot_first_row_um * _UM + dy * pitch))
                post.append(k)
                slot.append(j)
        n = len(xs)
        through = s.label_dot_kind == "hole"
        # a pit leaving less than the opaque thickness is open, with a floor of metal
        thin = not through and s.label_dot_residual_um < s.opaque_um
        return {
            "x": np.array(xs, dtype=np.float64),
            "y": np.array(ys, dtype=np.float64),
            "r": np.full(n, 0.5 * s.label_dot_diameter_um * _UM),
            "post": np.array(post, dtype=np.int64),
            "slot": np.array(slot, dtype=np.int64),
            "hole": np.full(n, through or thin, dtype=bool),
            "through": np.full(n, through, dtype=bool),
            "floor_nm": np.full(n, s.label_dot_residual_um * 1e3 if thin else 0.0),
        }

    def _build_numeral(self) -> list[np.ndarray]:
        """The numeral's cut-outs as polygons (k, 2), world metres: a "4" filled as on the
        10GM04 micrograph, other digits as seven-segment stencils (strokes kept apart)."""
        s = self.spec
        if not s.numeral:
            return []
        x0, x1, d0, d1 = (v * _UM for v in s.numeral_box_um)
        sw = s.numeral_stroke_um * _UM
        gap = 0.25 * sw
        cell = (x1 - x0) / len(s.numeral)
        top, bot = -d0, -d1
        mid = 0.5 * (top + bot)
        out: list[np.ndarray] = []
        for i, ch in enumerate(s.numeral):
            a, b = x0 + i * cell + 0.1 * cell, x0 + (i + 1) * cell - 0.1 * cell
            if ch == "4":
                unit = np.array(_FILLED_4)
                out.append(np.stack([a + unit[:, 0] * (b - a), bot + unit[:, 1] * (top - bot)], -1))
                continue
            seg = {
                "a": (a + sw + gap, top - sw, b - sw - gap, top),
                "g": (a + sw + gap, mid - sw / 2, b - sw - gap, mid + sw / 2),
                "d": (a + sw + gap, bot, b - sw - gap, bot + sw),
                "f": (a, mid + sw / 2 + gap, a + sw, top),
                "b": (b - sw, mid + sw / 2 + gap, b, top),
                "e": (a, bot, a + sw, mid - sw / 2 - gap),
                "c": (b - sw, bot, b, mid - sw / 2 - gap),
            }
            for c in _DIGIT_SEGMENTS[ch]:
                sx0, sy0, sx1, sy1 = seg[c]
                out.append(np.array([[sx0, sy0], [sx1, sy0], [sx1, sy1], [sx0, sy1]]))
        return out

    def _flank(
        self, k: int, side: float, y: float
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """The flank point of post k at height y and its outward unit normal."""
        P = self.posts
        d = float(P["draft"][k])
        hw = 0.5 * float(P["w"][k]) + (0.5 * float(P["h"][k]) - y) * math.tan(d)
        return (float(P["x"][k]) + side * hw, y), (side * math.cos(d), math.sin(d))

    def _draw_lamellae(self) -> list[_Lamella]:
        """The lamellae: ``lamella_count`` drawn, each on a post with room left (at most
        ``lamellae_per_post_max``), its windows drawn first and the slab grown to hold
        them, then placed on a free stretch of a face (``_place``)."""
        s, P = self.spec, self.posts
        lo, hi = s.lamella_count
        n = int(
            _int_uniform(uniform_cols(hash_ints(self.key("lamella_count"), 0), 1)[0], lo, hi)[0]
        )
        if n == 0:
            return []
        h_all = hash_ints(self.key("lamella"), np.arange(n))
        U = uniform_cols(h_all, _LAMELLA_U)
        out: list[_Lamella] = []
        used: dict[int, list[tuple[str, float, float]]] = {}
        load = np.zeros(P["x"].size, dtype=np.int64)
        host = s.lamella_phase
        n_host = atoms_per_nm(host)
        for i in range(n):
            u = U[i]
            free = np.flatnonzero(load < s.lamellae_per_post_max)
            if free.size == 0:
                break
            k = int(free[min(int(u[0] * free.size), free.size - 1)])
            reach = float(log_uniform(u[3], *s.lamella_reach_um)) * _UM
            extent = float(log_uniform(u[4], *s.lamella_extent_um)) * _UM
            overlap = (
                float(s.lamella_weld_overlap_um[0] + u[6] * np.ptp(s.lamella_weld_overlap_um)) * _UM
            )
            ang = math.radians(s.lamella_angle_spread_deg * (2 * u[5] - 1))
            cap_edge = "far" if u[7] < s.lamella_cap_far_fraction else (
                "top" if u[8] < 0.5 else "bottom")  # fmt: skip
            cap_band = float(log_uniform(u[25], *s.cap_band_um)) * _UM
            frame_nm = float(log_uniform(u[9], *s.lamella_frame_nm))
            wall = float(s.lamella_frame_wall_um[0] + u[10] * np.ptp(s.lamella_frame_wall_um)) * _UM
            ramp = float(s.window_wall_um[0] + u[18] * np.ptp(s.window_wall_um)) * _UM
            wall = max(wall, ramp + 0.1 * _UM)
            # the windows' sizes are kept: the slab grows to hold them
            nw = int(_int_uniform(np.array([u[11]]), *s.window_count)[0])
            width = float(log_uniform(u[12], *s.window_width_um)) * _UM
            length = float(log_uniform(u[13], *s.window_length_um)) * _UM
            margin = s.window_margin_um * _UM
            # the FIB process (thinning_model "fib"): its own hashes, so a drawn world's draws
            # are untouched; windows run out to the bottom edge of a lamella open there
            fu = uniform_cols(hash_ints(self.key("fib"), i), 48)[0] if s.thinning_model == "fib" else None
            open_bottom = bool(
                fu is not None and nw and cap_edge != "far" and fu[0] < s.fib_bottom_open_fraction
            )
            if nw:
                across = 2 * wall + nw * width + (nw - 1) * (wall + 2 * ramp)
                if cap_edge == "far":
                    extent = max(extent, across)
                    reach = max(reach, cap_band + length + wall + margin)
                else:
                    reach = max(reach, overlap + margin + across)
                    extent = max(extent, cap_band + length + (0.0 if open_bottom else wall))
            placed = self._place(i, k, u, extent, used)
            if placed is None:  # no free stretch on this post's faces: rare, and dropped
                continue
            side, anchor, normal = placed
            load[k] += 1
            c, sn = math.cos(ang), math.sin(ang)
            uu = (normal[0] * c - normal[1] * sn, normal[0] * sn + normal[1] * c)
            vv = (-uu[1], uu[0])
            lam = _Lamella(
                index=i, post=k, side=side, anchor=anchor, u=uu, v=vv, reach=reach,
                extent=extent, overlap=overlap, cap_edge=cap_edge, frame_nm=frame_nm,
                windows=[], cap_band=cap_band, ebid_fraction=0.0, ibid={}, ebid={},
                damage_nm=0.0, ga_fraction=0.0, ga_per_nm=0.0, weld={}, stub=None,
                redeposition=None,
                missing=bool(u[41] < s.lamella_missing_fraction), stub_fraction=1.0,
                bend=None, contamination=[], hash=int(h_all[i]),
                dz=float(s.lamella_dz_um[0] + u[17] * np.ptp(s.lamella_dz_um)) * _UM,
            )  # fmt: skip
            _, _, s0, s1, _ = lam.slab()
            a = s0 + wall if cap_edge == "far" else overlap + wall + margin
            b = s1 - wall
            # a window milled out to the lamella's free edge (no wall on that side): either
            # side of a cap along the free end, the free end for a cap along a long edge
            uo = uniform_cols(hash_ints(self.key("window_open"), i), 2)[0]
            open_side = ""
            if nw and uo[0] < s.window_open_fraction:
                span = nw * width + (nw - 1) * (wall + 2 * ramp)
                if cap_edge == "far" and uo[1] < 0.5:
                    open_side, a, b = "low", s0, s0 + span
                else:
                    open_side, a, b = "high", s1 - span, s1
            if fu is not None:
                lam.fib = self._fib_lamella(fu, cap_edge, open_bottom, ramp)
                if open_bottom:
                    length = extent - cap_band
            lam.windows = self._windows(lam, u, nw, width, length, a, b, wall, ramp, int(h_all[i]))
            if lam.fib is not None:
                lam.fib["attach_u"] = _attach_u(lam, ramp, lam.fib.pop("gap"))
                for win in lam.windows:
                    _fib_window_labels(lam, win, s.window_min_nm)
            # only the window flush with that edge is open to it (the first for "low", the
            # last for "high"); the others keep a wall on both sides
            for k, win in enumerate(lam.windows):
                flush = k == (0 if open_side == "low" else len(lam.windows) - 1)
                win["open"] = open_side if flush else ""
            # the cap: ion-beam Pt/C/Ga over a first electron-beam Pt/C layer
            lam.ebid_fraction = float(s.cap_ebid_fraction[0] + u[26] * np.ptp(s.cap_ebid_fraction))
            pt_i = float(s.cap_ibid_pt_fraction[0] + u[28] * np.ptp(s.cap_ibid_pt_fraction))
            ga_i = float(s.cap_ibid_ga_fraction[0] + u[29] * np.ptp(s.cap_ibid_ga_fraction))
            rho_i = float(s.cap_ibid_density_g_cm3[0] + u[27] * np.ptp(s.cap_ibid_density_g_cm3))
            pt_e = float(s.cap_ebid_pt_fraction[0] + u[31] * np.ptp(s.cap_ebid_pt_fraction))
            rho_e = float(s.cap_ebid_density_g_cm3[0] + u[30] * np.ptp(s.cap_ebid_density_g_cm3))
            lam.ibid = _deposit_factors(rho_i, {"Pt": pt_i, "Ga": ga_i, "C": 1.0 - pt_i - ga_i})
            lam.ebid = _deposit_factors(rho_e, {"Pt": pt_e, "C": 1.0 - pt_e})
            lam.ibid_atomic = {"Pt": pt_i, "Ga": ga_i, "density_g_cm3": rho_i}
            # the damage layers: amorphous host with implanted Ga on both faces
            lam.damage_nm = float(log_uniform(u[23], *s.damage_nm))
            lam.ga_fraction = float(s.damage_ga_fraction[0] + u[24] * np.ptp(s.damage_ga_fraction))
            lam.ga_per_nm = lam.ga_fraction * n_host / atoms_per_nm("Ga")
            # the weld pad, on the flank where lamella and post meet
            wsize = float(log_uniform(u[32], *s.weld_size_um)) * _UM
            wt = float(log_uniform(u[33], *s.weld_um)) * _UM
            faces = 2 if u[34] < s.weld_two_face_fraction else 1
            wv = (2.0 * u[53] - 1.0) * s.weld_offset_fraction * extent
            cx, cy = anchor[0] + wv * vv[0], anchor[1] + wv * vv[1]
            aspect = float(s.weld_aspect[0] + u[52] * np.ptp(s.weld_aspect))
            hu, hv = 0.5 * wsize, 0.5 * wsize * aspect
            lam.weld = {
                "x": cx, "y": cy, "r": math.hypot(hu, hv), "nm": wt * faces / _NM,
                "faces": faces, "size_um": wsize / _UM, "axes": (uu, vv), "half": (hu, hv),
            }  # fmt: skip
            if u[35] < s.needle_stub_fraction and not lam.missing:
                d = float(log_uniform(u[36], *s.needle_stub_um)) * _UM
                sv_ = (u[37] - 0.5) * extent
                lam.stub = {
                    "x": anchor[0] + reach * uu[0] + sv_ * vv[0],
                    "y": anchor[1] + reach * uu[1] + sv_ * vv[1],
                    "r": 0.5 * d, "nm": s.needle_stub_aspect * d / _NM,
                }  # fmt: skip
            if u[38] < s.redeposition_fraction:
                lam.redeposition = {
                    "halo": float(log_uniform(u[39], *s.redeposition_halo_um)) * _UM,
                    "nm": float(log_uniform(u[40], *s.redeposition_nm)),
                }
            if lam.missing:
                lam.stub_fraction = float(
                    s.lamella_stub_fraction[0] + u[42] * np.ptp(s.lamella_stub_fraction)
                )
            crystal = PHASES[host].kind == "crystalline"  # an amorphous window does not bend
            d_nm = s.bend_d_spacing_nm or LATTICE_D_NM.get(host, 0.0)
            procedural = s.bend_model == "procedural"
            if procedural and u[45] < s.bend_fraction and crystal and lam.windows and d_nm > 0.0:
                period = float(log_uniform(u[46], *s.bend_period_um)) * _UM
                win = lam.windows[min(int(u[58] * len(lam.windows)), len(lam.windows) - 1)]
                lam.bend = {
                    "period": period,
                    "width": float(
                        s.bend_width_fraction[0] + u[47] * np.ptp(s.bend_width_fraction)
                    ),
                    "strength": float(s.bend_strength[0] + u[48] * np.ptp(s.bend_strength)),
                    # the dome's centre (slab frame), the star's rotation, how far bands curve
                    "sc": win["s0"] + u[54] * (win["s1"] - win["s0"]),
                    "qc": cap_band + u[55] * win["length"],
                    "theta": math.pi * float(u[56]),
                    "warp": float(s.bend_warp[0] + u[57] * np.ptp(s.bend_warp)) * period,
                    "key": int(hash_ints(self.key("bend"), i)[0] & np.uint64(0x7FFFFFFFFFFFFFFF)),
                    "d": d_nm * _NM,
                    "open": s.bend_open_fraction,
                    "directions": s.bend_directions,
                }
            lam.mech, lam.crystal = self._draw_mechanics(lam, i)
            lam.contamination = self._marks(lam, u[51], int(h_all[i]))
            lamella_layers.attach(self, lam, i)  # feature "layered lamellae" (own stream)
            out.append(lam)
        return out

    def _draw_mechanics(
        self, lam: _Lamella, i: int
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """The loads that bend lamella ``i`` and its crystal (``lamella_bending``), from a
        hash stream of their own, so the geometry's draws are untouched."""
        s = self.spec
        um = uniform_cols(hash_ints(self.key("mech"), i), 18)[0]
        seeds = (hash_ints(self.key("mech_seed"), i, np.arange(2)) >> np.uint64(33)).tolist()

        def lin(r: tuple[float, float], x: float) -> float:
            return float(r[0] + x * (r[1] - r[0]))

        def logu(r: tuple[float, float], x: float) -> float:
            return float(log_uniform(np.array(x), *r)) if r[0] > 0.0 else lin(r, x)

        def sign(x: float) -> float:
            return 1.0 if x < 0.5 else -1.0

        mech = {
            "damage_stress_pa": lin(s.damage_stress_mpa, um[0]) * 1e6,
            "damage_asym": sign(um[2]) * lin(s.damage_asymmetry, um[1]),
            "stress_asym": sign(um[4]) * lin(s.damage_stress_asymmetry, um[3]),
            "cap_stress_pa": lin(s.cap_stress_mpa, um[5]) * 1e6,
            "cap_lever": sign(um[7]) * lin(s.cap_lever_fraction, um[6]),
            "weld_stress_pa": lin(s.weld_stress_mpa, um[8]) * 1e6,
            "weld_face": "front" if um[9] < 0.5 else "back",
            "prestress_pa": lin(s.prestress_mpa, um[10]) * 1e6,
            "mismatch_rms": logu(s.mismatch_rms_n_per_m, um[11]),
            "mismatch_length_m": logu(s.mismatch_length_um, um[12]) * _UM,
            "midplane_fraction": sign(um[14]) * lin(s.midplane_offset_fraction, um[13]),
            "mismatch_seed": int(seeds[0]),
            "buckling_seed": int(seeds[1]),
        }
        name = lamella_bending.crystal_of(s.lamella_phase)
        if name is None:
            return mech, None
        mis = math.radians(lin(s.crystal_misorientation_deg, um[15]))
        azimuth = 2.0 * math.pi * float(um[16])
        inplane = math.radians(lin(s.crystal_inplane_deg, um[17]))
        u_world = lamella_bending.lamella_orientation(
            name, s.crystal_zone_uvw, lam.slab()[1], inplane, mis, azimuth
        )
        zone = "".join(str(int(c)) if float(c).is_integer() else f"{c:g}"
                       for c in s.crystal_zone_uvw)  # fmt: skip
        crystal = {"name": name, "U": u_world, "zone": zone, "misorientation_rad": mis,
                   "inplane_rad": inplane}  # fmt: skip
        return mech, crystal

    def region_nm(
        self,
        lam: _Lamella,
        kind: str,
        k: int,
        sc: np.ndarray,
        qc: np.ndarray,
        ps: tuple[float, float],
    ) -> np.ndarray:
        """The thickness (nm) of a lamella region at slab points (``_region_nm``)."""
        return _region_nm(lam, kind, k, sc, qc, ps, self.spec.window_min_nm)

    def bending(self, index: int) -> lamella_bending.BendState | None:
        """The solved bending of the lamella whose ``index`` (its draw, as in its ids and
        the cache key; not its position in ``lamellae``, which skips a lamella that found no
        place) is ``index`` (cached), or None when it shows no computed contours
        (``lamella_bending.bend_state``). KeyError for an index no lamella has."""
        lam = next((L for L in self.lamellae if L.index == index), None)
        if lam is None:
            raise KeyError(f"no lamella with index {index}")
        return lamella_bending.bend_state(self.bend_inputs, lam)

    def _place(
        self,
        i: int,
        k: int,
        u: np.ndarray,
        extent: float,
        used: dict[int, list[tuple[str, float, float]]],
    ) -> tuple[str, tuple[float, float], tuple[float, float]] | None:
        """Where lamella ``i`` of ``extent`` sits on post ``k``: its drawn face and height,
        else the other flank, else hashed other heights, keeping ``lamella_min_gap_um``
        from the lamellae already on that face. (side, anchor, outward normal), or None."""
        s, P = self.spec, self.posts
        h = float(P["h"][k])
        gap = s.lamella_min_gap_um * _UM
        taken = used.setdefault(k, [])
        top = u[50] < s.lamella_top_fraction
        retry = uniform_cols(hash_ints(self.key("lamella_place"), i, np.arange(8)), 1)[:, 0]
        if top:
            hw1 = float(P["hw1"][k])
            cands = [("top", t) for t in (float(u[2]), *retry.tolist())]
        else:
            first = "right" if u[1] < s.lamella_right_fraction else "left"
            other = "left" if first == "right" else "right"
            cands = [(first, float(u[2])), (other, float(u[2]))]
            cands += [(side, t) for t in retry.tolist() for side in (first, other)]
        for side, t in cands:
            if side == "top":
                xa = float(P["x"][k]) + (t - 0.5) * hw1
                pos = xa
            else:
                pos = (s.lamella_height_frac[0] + t * np.ptp(s.lamella_height_frac)) * h
            if any(sd == side and abs(p - pos) < 0.5 * (e + extent) + gap for sd, p, e in taken):
                continue
            taken.append((side, pos, extent))
            if side == "top":
                nd = float(P["notch"][k])
                ya = h - nd * (1.0 - abs(xa - float(P["x"][k])) / hw1)
                return side, (xa, ya), (0.0, 1.0)
            anchor, normal = self._flank(k, 1.0 if side == "right" else -1.0, pos)
            return side, anchor, normal
        return None

    def _windows(
        self,
        lam: _Lamella,
        u: np.ndarray,
        n: int,
        width: float,
        length: float,
        a: float,
        b: float,
        wall: float,
        ramp: float,
        h: int,
    ) -> list[dict[str, Any]]:
        """The thinned windows of a lamella in its slab frame (metres, nm): ``n`` of
        ``width`` x ``length`` side by side in [a, b] (the slab was grown to hold them),
        each with its terraces, curtains and broken end drawn on its own."""
        s = self.spec
        if n == 0:
            return []
        span = n * width + (n - 1) * (wall + 2 * ramp)
        start = a + u[49] * max(b - a - span, 0.0)
        t0 = float(log_uniform(u[14], *s.window_nm))
        wedge0 = float(s.window_wedge_nm_per_um[0] + u[15] * np.ptp(s.window_wedge_nm_per_um))
        hs = hash_ints(self.key("window"), np.array([h & 0x7FFFFFFFFFFFFFFF]), np.arange(n))
        out = []
        for k in range(n):
            w_u = uniform_cols(hs[k : k + 1], 28)[0]
            ws0 = start + k * (width + wall + 2 * ramp)
            # terraces along one long edge, narrower passes leaving steps toward it
            n_steps = int(_int_uniform(np.array([w_u[27]]), *s.window_steps)[0])
            edge = 0 if w_u[20] < 0.5 else 1
            fr = s.window_step_width_fraction
            widths = sorted(float(fr[0] + w_u[j] * np.ptp(fr)) * width for j in range(n_steps))
            nms = [float(log_uniform(w_u[5 + j], *s.window_step_nm)) for j in range(n_steps)]
            # the wedge and the terraces thicken the window by at most window_rise_max_nm
            # (and stay under the frame)
            fib = lam.fib
            t_win = t0
            limit = max(min(s.window_rise_max_nm, 0.9 * (lam.frame_nm - t0)), 0.0)
            if fib is None:
                wedge = wedge0
                rise = wedge * length / _UM + sum(nms)
                if rise > limit:
                    f = limit / rise
                    wedge, nms = wedge * f, [v * f for v in nms]
            else:
                t_win, wedge, nms, error = _fib_profile(fib, t0, length, nms, limit)
            curtain = None
            if w_u[21] < s.curtain_fraction:
                period = float(log_uniform(w_u[23], *s.curtain_period_um)) * _UM
                sp = s.curtain_period_spread
                # five stripes of hashed period, phase and weight
                curtain = {
                    "nm": float(log_uniform(w_u[22], *s.curtain_nm)),
                    "periods": [
                        period * (sp[0] + np.ptp(sp) * float(w_u[10 + j])) for j in range(5)
                    ],
                    "phases": [2 * math.pi * float(w_u[15 + j]) for j in range(5)],
                    "amps": [1.0, 0.8, 0.6, 0.5, 0.4],
                    "length": length
                    * float(
                        s.curtain_length_fraction[0] + w_u[24] * np.ptp(s.curtain_length_fraction)
                    ),
                }
            hole = 0.0
            if fib is None and w_u[25] < s.window_broken_fraction:
                frac = s.window_hole_fraction[0] + w_u[26] * np.ptp(s.window_hole_fraction)
                hole = float(frac) * (lam.cap_band + length)
            win = {
                "s0": ws0, "s1": ws0 + width, "length": length, "ramp": ramp,
                "t0": t_win, "wedge": wedge,
                "steps": [(edge, wd, nm) for wd, nm in zip(widths, nms, strict=True)],
                "curtain": curtain, "hole": hole,
            }  # fmt: skip
            if fib is not None:
                fh = hash_ints(self.key("fib_window"), np.array([h & 0x7FFFFFFFFFFFFFFF]), k)
                fw = uniform_cols(fh, _WAVE_UNIFORMS)[0]
                _fib_window(win, fib, error, fw, s)
                if curtain is not None and fib["inverted"]:
                    curtain["nm"] *= s.fib_curtain_inverted
                out.append(win)  # its labels' thicknesses once the lamella's windows are known
                continue
            # for the label, over the material left (a broken window's thin end is gone down
            # to its hole's edge): its thin
            # end, and its mean and thickest (nm) over a 32 x 32 sampling
            cut = min(max(hole - lam.cap_band, 0.0), length)
            win["thin_nm"] = t0 + wedge * cut / _UM
            ss = ws0 + (np.arange(32) + 0.5) / 32 * width
            qq = lam.cap_band + cut + (np.arange(32) + 0.5) / 32 * (length - cut)
            t = _window_nm(win, lam.cap_band, ss[None, :], qq[:, None], (0.0, 0.0),
                           s.window_min_nm)  # fmt: skip
            win["mean_nm"], win["max_nm"] = float(t.mean()), float(t.max())
            out.append(win)
        return out

    def _fib_lamella(
        self, fu: np.ndarray, cap_edge: str, open_bottom: bool, ramp: float
    ) -> dict[str, Any]:
        """A lamella's FIB process from 48 uniforms: which way it was thinned, the taper and
        the compensation's error, the unthinned end at the post (its ``attach_u`` follows
        the windows), the jagged bottom edge (a cap along a long edge) and the lip a top-down
        window run out to that edge keeps."""
        s = self.spec

        def lin(r: tuple[float, float], x: float) -> float:
            return float(r[0] + x * (r[1] - r[0]))

        inverted = bool(fu[1] < s.fib_inverted_fraction)
        jag = lin(s.fib_edge_jag_um, fu[6]) * _UM
        edge = None
        if cap_edge != "far":
            edge = {"jag": jag, "wave": _draw_wave(fu[9:26], s.fib_edge_jag_period_um)}
        lip = lin(s.fib_lip_um, fu[7]) * _UM if open_bottom and not inverted else 0.0
        grain = (0.5 * s.fib_edge_jag_period_um[0], 0.5 * s.fib_edge_jag_period_um[1])
        return {
            "inverted": inverted,
            "rot": math.radians(lin(s.fib_mount_rotation_deg, fu[43])),
            "recess": lin(s.fib_recess_um, fu[44]) * _UM if open_bottom else 0.0,
            "corner": lin(s.fib_corner_um, fu[45]) * _UM,
            "taper_deg": lin(s.fib_taper_deg, fu[2]),
            "error_deg": lin(s.fib_tilt_error_deg, fu[3]),
            "endpoint_nm": lin(s.fib_endpoint_error_nm, fu[46]),
            "attach_nm": float(log_uniform(fu[4], *s.fib_attachment_nm)),
            "attach_ramp": ramp,
            "attach_u": 0.0,
            "gap": lin(s.fib_attachment_gap_um, fu[5]) * _UM,
            "jag": jag,
            "edge": edge,
            "open_bottom": open_bottom,
            "lip": lip,
            "lip_nm": float(log_uniform(fu[8], *s.fib_lip_nm)),
            "lip_wave": _draw_wave(fu[26:43], grain),
        }

    def _marks(self, lam: _Lamella, u: float, h: int) -> list[dict[str, Any]]:
        """Contamination marks of earlier scans on a lamella: rotated rectangles in its
        (u, v) frame, clipped to its silhouette (what lies beyond it holds nothing)."""
        s = self.spec
        n = int(poisson_counts(np.array([u]), s.lamella_contamination_mean)[0])
        if n == 0:
            return []
        hs = hash_ints(self.key("contam"), np.array([h & 0x7FFFFFFFFFFFFFFF]), np.arange(n))
        uc = uniform_cols(hs, 6)
        angle = 2 * math.pi * float(uniform_cols(hash_ints(self.key("scan"), lam.index), 1)[0, 0])
        ct, sn = math.cos(angle), math.sin(angle)
        box = (-lam.overlap, -0.5 * lam.extent, lam.u_max(), 0.5 * lam.extent)
        out = []
        for j in range(n):
            size = float(log_uniform(uc[j, 0], *s.contamination_size_um)) * _UM
            aspect = float(s.contamination_aspect[0] + uc[j, 3] * np.ptp(s.contamination_aspect))
            cu = -lam.overlap + uc[j, 1] * (lam.reach + lam.overlap)
            cv = (uc[j, 2] - 0.5) * lam.extent
            ex = np.array([-0.5, 0.5, 0.5, -0.5]) * size
            ey = np.array([-0.5, -0.5, 0.5, 0.5]) * size * aspect
            poly = _clip_box(np.stack([cu + ex * ct - ey * sn, cv + ex * sn + ey * ct], -1), box)
            if poly.shape[0] < 3:
                continue
            out.append(
                {
                    "uv": poly, "sx": size, "sy": size * aspect,
                    "nm": float(log_uniform(uc[j, 4], *s.contamination_nm)), "slot": j,
                }
            )  # fmt: skip
        return out

    def _draw_debris(self) -> list[dict[str, Any]]:
        """Faint wisps hanging off post flanks: a lobe reaching ``size`` out, its thickness
        fading away from the flank and mottled (``debris_*``)."""
        s, P = self.spec, self.posts
        if s.debris_per_post <= 0.0:
            return []
        n_post = P["x"].size
        cnt = poisson_counts(
            uniform_cols(hash_ints(self.key("debris_n"), np.arange(n_post)), 1)[:, 0],
            s.debris_per_post,
        )
        out = []
        for k in range(n_post):
            if cnt[k] == 0:
                continue
            hs = hash_ints(self.key("debris"), k, np.arange(cnt[k]))
            uc = uniform_cols(hs, 9)
            for j in range(int(cnt[k])):
                q = uc[j]
                sign = 1.0 if q[0] < 0.5 else -1.0
                hf = s.debris_height_frac
                y = (hf[0] + q[1] * np.ptp(hf)) * float(P["h"][k])
                anchor, normal = self._flank(k, sign, y)
                size = float(log_uniform(q[2], *s.debris_size_um)) * _UM
                ang = (2.0 * q[4] - 1.0) * math.radians(s.debris_droop_deg)
                c, sn = math.cos(ang), math.sin(ang)
                u = (normal[0] * c - normal[1] * sn, normal[0] * sn + normal[1] * c)
                wf, mf = s.debris_width_fraction, s.debris_mottle_fraction
                out.append(
                    {
                        "post": k, "slot": j, "anchor": anchor, "u": u, "v": (-u[1], u[0]),
                        "size": size, "nm": float(log_uniform(q[3], *s.debris_nm)),
                        "height": size * (wf[0] + q[5] * np.ptp(wf)),
                        "mottle": size * (mf[0] + q[6] * np.ptp(mf)),
                        "fade": s.debris_fade, "cv": s.debris_mottle_cv,
                        "key": int(hs[j]),
                    }
                )  # fmt: skip
        return out

# ---------------------------------------------------------------------------------------------
# one render
# ---------------------------------------------------------------------------------------------


def _in_polygon(x: np.ndarray, y: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Points inside a simple polygon (k, 2) (even-odd crossings of a ray along +x)."""
    inside = np.zeros(np.shape(x), dtype=bool)
    xa, ya = poly[:, 0], poly[:, 1]
    xb, yb = np.roll(xa, -1), np.roll(ya, -1)
    for x0, y0, x1, y1 in zip(xa, ya, xb, yb, strict=True):
        if y0 == y1:
            continue
        cross = (y0 > y) != (y1 > y)
        xc = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
        inside ^= cross & (x < xc)
    return inside


def _near_segments(
    grid: Grid, a: np.ndarray, b: np.ndarray, reach_px: float
) -> tuple[np.ndarray, ...]:
    """(flat, distance px, normal col, normal row) of every pixel within ``reach_px`` of the
    segments a -> b (world (n, 2)), pair by pair (a pixel may repeat)."""
    if a.shape[0] == 0:
        e = np.zeros(0)
        return e.astype(np.int64), e, e, e
    ca, ra = grid.world_to_pixel(a[:, 0], a[:, 1])
    cb, rb = grid.world_to_pixel(b[:, 0], b[:, 1])
    dx, dy = cb - ca, rb - ra
    ln2 = dx * dx + dy * dy
    ln = np.sqrt(ln2)
    piece = max(4.0, 2.0 * reach_px)
    nsplit = np.maximum(1, np.ceil(ln / piece)).astype(np.int64)
    seg = np.repeat(np.arange(ca.size), nsplit)
    k = np.arange(seg.size) - np.repeat(np.cumsum(nsplit) - nsplit, nsplit)
    t0, t1 = k / nsplit[seg], (k + 1) / nsplit[seg]
    pc0, pc1 = ca[seg] + t0 * dx[seg], ca[seg] + t1 * dx[seg]
    pr0, pr1 = ra[seg] + t0 * dy[seg], ra[seg] + t1 * dy[seg]
    j0 = np.clip(np.floor(np.minimum(pc0, pc1) - reach_px), 0, grid.nx).astype(np.int64)
    j1 = np.clip(np.ceil(np.maximum(pc0, pc1) + reach_px), 0, grid.nx).astype(np.int64)
    i0 = np.clip(np.floor(np.minimum(pr0, pr1) - reach_px), 0, grid.ny).astype(np.int64)
    i1 = np.clip(np.ceil(np.maximum(pr0, pr1) + reach_px), 0, grid.ny).astype(np.int64)
    w, h = np.maximum(j1 - j0, 0), np.maximum(i1 - i0, 0)
    cnt = w * h
    tot = int(cnt.sum())
    if tot == 0:
        e = np.zeros(0)
        return e.astype(np.int64), e, e, e
    pp = np.repeat(np.arange(seg.size), cnt)
    off = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    row = i0[pp] + off // w[pp]
    col = j0[pp] + off % w[pp]
    sg = seg[pp]
    px, py = col + 0.5, row + 0.5
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(ln2[sg] > 0, ((px - ca[sg]) * dx[sg] + (py - ra[sg]) * dy[sg]) / ln2[sg], 0.0)
    t = np.clip(t, 0.0, 1.0)
    ex, ey = px - (ca[sg] + t * dx[sg]), py - (ra[sg] + t * dy[sg])
    dist = np.hypot(ex, ey)
    keep = dist < reach_px
    sg, t, ex, ey, dist = sg[keep], t[keep], ex[keep], ey[keep], dist[keep]
    flat = (row[keep] * grid.nx + col[keep]).astype(np.int64)
    # the normal: the segment's inside it, from the nearest end beyond it
    end = (t <= 0.0) | (t >= 1.0)
    lnz = np.where(ln[sg] > 0, ln[sg], 1.0)
    nc, nr = -dy[sg] / lnz, dx[sg] / lnz
    dz = np.where(dist > 0, dist, 1.0)
    nc = np.where(end & (dist > 0), ex / dz, nc)
    nr = np.where(end & (dist > 0), ey / dz, nr)
    return flat, dist, nc, nr


def _near_circle(
    grid: Grid, cx: float, cy: float, r: float, reach_px: float
) -> tuple[np.ndarray, ...]:
    """(flat, distance px, normal col, normal row) of the pixels within ``reach_px`` of a
    circle's line, over the circle's box only."""
    cc, rc = grid.world_to_pixel(np.array([cx]), np.array([cy]))
    cc, rc = float(cc[0]), float(rc[0])
    rp = r / grid.pixel_m
    out = rp + reach_px
    near_c, near_r = min(max(cc, 0.0), grid.nx), min(max(rc, 0.0), grid.ny)
    far = max(math.hypot(c - cc, q - rc) for c in (0.0, grid.nx) for q in (0.0, grid.ny))
    if math.hypot(near_c - cc, near_r - rc) > out or far < rp - reach_px:
        e = np.zeros(0)
        return e.astype(np.int64), e, e, e
    j0, j1 = max(math.floor(cc - out), 0), min(math.ceil(cc + out), grid.nx)
    i0, i1 = max(math.floor(rc - out), 0), min(math.ceil(rc + out), grid.ny)
    if j1 <= j0 or i1 <= i0:
        e = np.zeros(0)
        return e.astype(np.int64), e, e, e
    cols = np.arange(j0, j1) + 0.5
    rows = np.arange(i0, i1) + 0.5
    ex = cols[None, :] - cc
    ey = rows[:, None] - rc
    rho = np.hypot(ex, ey)
    sel = np.abs(rho - rp) < reach_px
    if rp > reach_px:
        sel &= rho > 0
    ii, jj = np.nonzero(sel)
    rr = rho[ii, jj]
    rz = np.where(rr > 0, rr, 1.0)
    flat = ((ii + i0) * grid.nx + (jj + j0)).astype(np.int64)
    return flat, np.abs(rr - rp), ex[0, jj] / rz, ey[ii, 0] / rz


def _step(dx: np.ndarray, a: float, b: float) -> np.ndarray:
    """The share of each pixel on the near side of an edge ``dx`` ahead of its centre along
    an axis (the pixel's projection on it has widths a >= b): 0 or 1 away from the edge,
    the trapezoid CDF within half a pixel's projection of it."""
    out = (dx > 0.0).astype(np.float64)
    band = np.abs(dx) < 0.5 * (a + b)
    if np.any(band):
        out[band] = _trap_cdf(dx[band], a, b)
    return out


class _Render(_RenderBase):
    """Everything one view needs; ``run`` returns its MaterialMap."""

    def __init__(self, world: FibHalfGrid, grid: Grid) -> None:
        self.w = world
        self.s = world.spec
        self.g = grid
        self.p = grid.pixel_m
        self.shape = grid.shape
        self.npix = grid.nx * grid.ny
        self.bounds = grid.world_bounds(0.0)
        self.instances: list[Instance] = []
        self.parent_of: dict[int, int] = {}
        self.lines = []
        self.n_lines = 0
        self.deferred = []
        self.amt: dict[str, np.ndarray] = {}
        self.footprints: list[Footprint] = []
        self.metal = np.zeros(self.npix)
        self.opq = np.zeros(self.npix)
        self.on_lamella = np.zeros(self.npix)
        rot = grid.rotation_rad
        self.ucol = (math.cos(rot), math.sin(rot))
        flip = -1.0 if grid.mirror else 1.0
        self.urow = (-math.sin(rot) * flip, math.cos(rot) * flip)
        self.carrier_id = instance_id(world.key("carrier"), 0)
        self.parent_of[self.carrier_id] = 0
        self._wedge_bands: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        # the out-of-focus layer being filled (a lamella off the focal plane), and those done
        self._layer: dict[str, Any] | None = None
        self._layers: list[tuple[np.ndarray, dict[str, np.ndarray], int, int, float]] = []
        #: Each lamella's crystal orientation in this view's frame.
        self._orientations: dict[int, np.ndarray] = {}

    def run(self) -> MaterialMap:
        self._coords()
        self._carrier()
        for lam in self.w.lamellae:
            self._lamella(lam)
        self._debris()
        return self._compose()

    # ----- helpers ----------------------------------------------------------------------

    def _add_amount(
        self, phase: str, flat: np.ndarray, values: np.ndarray, layer: Any = True
    ) -> None:
        """Add ``values`` at ``flat`` (unique pixels) to the phase's area-averaged amount;
        while a layer is open, also to its area-averaged part (``layer``: a mask of the
        values that are, or False when they all lie in its footprints)."""
        if flat.size == 0:
            return
        if phase not in self.amt:
            self.amt[phase] = np.zeros(self.npix)
        self.amt[phase][flat] += values
        if self._layer is not None and layer is not False:
            v = np.asarray(values, dtype=np.float64)
            if layer is not True:
                v = np.where(layer, v, 0.0)
            self._layer["parts"].append((phase, flat, v))

    def _noise(
        self, key: int, period: float, idx: np.ndarray | None = None, per: float = 8.0
    ) -> np.ndarray:
        """``_noise_at`` of the view's pixel centres (all, or ``idx``): bilinear between the
        nodes of the world lattice every ``period / per`` when that spans two pixels or
        more (the field is smooth on that scale; every view of a point gives it the same
        value), else at the pixels themselves."""
        x, y = self.X.ravel(), self.Y.ravel()
        if idx is not None:
            x, y = x[idx], y[idx]
        if x.size == 0:
            return np.zeros(0)
        h = period / per
        if h < 2.0 * self.p:
            return _noise_at(key, x, y, period)
        return _anchored_noise(key, x, y, period, h)

    def _proj(self, axis: tuple[float, float]) -> tuple[float, float]:
        """Widths (a >= b) of a pixel's projection on a world axis."""
        c = abs(axis[0] * self.ucol[0] + axis[1] * self.ucol[1]) * self.p
        r = abs(axis[0] * self.urow[0] + axis[1] * self.urow[1]) * self.p
        return max(c, r, 1e-30), min(c, r)

    def _sub(self, box: tuple[float, float, float, float]) -> tuple[np.ndarray, ...] | None:
        """The pixels (flat, X, Y) whose centres lie in a world box's pixel box (+1 px)."""
        x0, y0, x1, y1 = box
        b = self.bounds
        if x1 < b[0] or x0 > b[2] or y1 < b[1] or y0 > b[3]:
            return None
        col, row = self.g.world_to_pixel(np.array([x0, x1, x0, x1]), np.array([y0, y0, y1, y1]))
        j0, j1 = max(math.floor(col.min()) - 1, 0), min(math.ceil(col.max()) + 1, self.g.nx)
        i0, i1 = max(math.floor(row.min()) - 1, 0), min(math.ceil(row.max()) + 1, self.g.ny)
        if j1 <= j0 or i1 <= i0:
            return None
        flat = (np.arange(i0, i1)[:, None] * self.g.nx + np.arange(j0, j1)[None, :]).ravel()
        return flat, self.X[i0:i1, j0:j1].ravel(), self.Y[i0:i1, j0:j1].ravel()

    def _misses(self, box: tuple[float, float, float, float]) -> bool:
        b = self.bounds
        return box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]

    # ----- the carrier ------------------------------------------------------------------

    def _carrier(self) -> None:
        w, s, p = self.w, self.s, self.p
        x0, y0, x1, y1 = self.bounds
        ex = w.extent_m()
        wall_hi = w.wall_m * (1.0 + 3.0 * s.edge_wall_cv)
        reach = 0.75 * p + wall_hi + w.stray_m
        if x1 < ex[0] - reach or x0 > ex[2] + reach or y1 < ex[1] - reach or y0 > ex[3] + reach:
            return
        px_, py_ = w.profile.polyline(x0 - 2 * reach, x1 + 2 * reach, _ARC_TOL_PX * p)
        X, Y = self.X.ravel(), self.Y.ravel()
        # inside: below the top, in the disc, above the cut, out of the holes -- cheap tests
        # skipped where the view's box settles them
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
        elif y1 >= min(top_lo, 0.0):
            inside &= Y <= np.interp(X, px_, py_)
        if dmin > w.r_disc:
            inside[:] = False
        elif float(dc.max()) > w.r_disc:
            inside &= np.hypot(X, Y - w.c_disc) <= w.r_disc
        if w.cut > 0.0 and y0 < -w.cut:
            inside &= Y >= -w.cut
        dots, strokes = self._holes_near(reach)
        d = w.dots
        for k in dots:
            r = d["r"][k]
            sub = self._sub((d["x"][k] - r, d["y"][k] - r, d["x"][k] + r, d["y"][k] + r))
            if sub is not None:
                fl, xs, ys = sub
                inside[fl[(xs - d["x"][k]) ** 2 + (ys - d["y"][k]) ** 2 <= r * r]] = False
        for poly in strokes:
            sub = self._sub((*poly.min(axis=0), *poly.max(axis=0)))
            if sub is not None:
                fl, xs, ys = sub
                inside[fl[_in_polygon(xs, ys, poly)]] = False
        self._edges(inside, px_, py_, reach, dots, strokes)

    def _holes_near(self, reach: float) -> tuple[list[int], list[np.ndarray]]:
        """The through-holes (dot indices) and numeral strokes within ``reach`` of the view."""
        b, w = self.bounds, self.w
        d = w.dots
        dots = []
        for k in np.flatnonzero(d["hole"]):
            r = d["r"][k] + reach
            if (
                d["x"][k] + r > b[0]
                and d["x"][k] - r < b[2]
                and d["y"][k] + r > b[1]
                and (d["y"][k] - r < b[3])
            ):
                dots.append(int(k))
        strokes = [
            st for st in w.strokes
            if st[:, 0].max() + reach > b[0] and st[:, 0].min() - reach < b[2]
            and st[:, 1].max() + reach > b[1] and st[:, 1].min() - reach < b[3]
        ]  # fmt: skip
        return dots, strokes

    def _edges(
        self,
        inside: np.ndarray,
        px_: np.ndarray,
        py_: np.ndarray,
        reach: float,
        dots: list[int],
        strokes: list[np.ndarray],
    ) -> None:
        """Depth of every pixel near an edge, then coverage, wedge bands and opacity."""
        w, s, g, p = self.w, self.s, self.g, self.p
        reach_px = reach / p
        parts = []
        # the top of the metal, where it lies in the disc: straight segments, and the
        # fillets near the view as arcs (exact distances, one pass over each arc's box)
        x0, _, x1, _ = self.bounds
        sa, sb, arcs = w.profile.pieces(x0 - 2 * reach, x1 + 2 * reach)
        keep = (np.maximum(sa[:, 0], sb[:, 0]) >= x0 - reach) & (
            np.minimum(sa[:, 0], sb[:, 0]) <= x1 + reach
        )
        if np.any(keep):
            a, b = self._clip_to_disc(sa[keep], sb[keep])
            parts.append(_near_segments(g, a, b, reach_px))
        for c, r, a0, turn in arcs:
            parts.append(self._near_arc(c, r, a0, turn, reach))
        # the bottom cut
        if w.cut > 0.0:
            dy = -w.cut - w.c_disc
            half = math.sqrt(max(w.r_disc**2 - dy * dy, 0.0))
            parts.append(
                _near_segments(g, np.array([[-half, -w.cut]]), np.array([[half, -w.cut]]), reach_px)
            )
        # the disc's rim, where it bounds the metal
        flat, dist, nc, nr = _near_circle(g, 0.0, w.c_disc, w.r_disc, reach_px)
        if flat.size:
            xq, yq = self.X.ravel()[flat], self.Y.ravel()[flat]
            rho = np.hypot(xq, yq - w.c_disc)
            rz = np.where(rho > 0, rho, 1.0)
            qx, qy = xq * w.r_disc / rz, w.c_disc + (yq - w.c_disc) * w.r_disc / rz
            ok = qy <= np.interp(qx, px_, py_) + 1e-12
            if w.cut > 0.0:
                ok &= qy >= -w.cut
            parts.append((flat[ok], dist[ok], nc[ok], nr[ok]))
        # holes: label dots (circles) and the numeral's strokes (boxes)
        d = w.dots
        for kk in dots:
            parts.append(_near_circle(g, d["x"][kk], d["y"][kk], d["r"][kk], reach_px))
        for poly in strokes:
            parts.append(_near_segments(g, poly, np.roll(poly, -1, axis=0), reach_px))
        metal = inside.astype(np.float64)
        opq = metal.copy()
        if parts:
            flat = np.concatenate([q[0] for q in parts])
            dist = np.concatenate([q[1] for q in parts])
            nc = np.concatenate([q[2] for q in parts])
            nr = np.concatenate([q[3] for q in parts])
        else:
            flat = np.zeros(0, dtype=np.int64)
        if flat.size:
            # the nearest edge of each pixel: a dense minimum, then one pair that attains it
            dmin = np.full(self.npix, np.inf)
            np.minimum.at(dmin, flat, dist)
            best = np.flatnonzero(dist <= dmin[flat])
            owner = np.full(self.npix, -1, dtype=np.int64)
            owner[flat[best]] = best
            near = np.flatnonzero(owner >= 0)
            pick = owner[near]
            self._wedge(near, dist[pick], nc[pick], nr[pick], inside, metal, opq)
        if s.leak_fraction > 0.0 and np.any(opq > 0):
            self._leak(opq)
        self.metal, self.opq = metal, opq
        self._carrier_instances()

    def _near_arc(
        self, c: np.ndarray, r: float, a0: float, turn: float, reach: float
    ) -> tuple[np.ndarray, ...]:
        """(flat, distance px, normal col, normal row) of the pixels within ``reach`` of a
        fillet arc (centre c, radius r, from angle a0 through ``turn``), over its angular
        span only: beyond it the straight sides that the arc joins tangentially are
        nearer. One pass over the arc's box, however finely the view resolves it."""
        e = np.zeros(0)
        ang = a0 + turn * np.linspace(0.0, 1.0, 9)
        ax, ay = c[0] + r * np.cos(ang), c[1] + r * np.sin(ang)
        grow = reach + r * (1.0 - math.cos(abs(turn) / 16.0))
        sub = self._sub((ax.min() - grow, ay.min() - grow, ax.max() + grow, ay.max() + grow))
        if sub is None:
            return e.astype(np.int64), e, e, e
        flat, X, Y = sub
        dx, dy = X - c[0], Y - c[1]
        rho = np.hypot(dx, dy)
        dist = np.abs(rho - r)
        ok = (dist < reach) & (rho > 0.0)
        span = np.mod((np.arctan2(dy, dx) - a0) * math.copysign(1.0, turn), 2.0 * math.pi)
        ok &= span <= abs(turn)
        w = self.w
        ux, uy = dx[ok] / rho[ok], dy[ok] / rho[ok]
        # the arc's nearest point must bound metal: inside the disc
        inner = np.hypot(c[0] + r * ux, c[1] + r * uy - w.c_disc) <= w.r_disc
        ux, uy = ux[inner], uy[inner]
        nc = ux * self.ucol[0] + uy * self.ucol[1]
        nr = ux * self.urow[0] + uy * self.urow[1]
        return flat[ok][inner], dist[ok][inner] / self.p, nc, nr

    def _clip_to_disc(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The parts of segments a -> b inside the disc (the top only bounds metal there)."""
        w = self.w
        c = np.array([0.0, w.c_disc])
        d = b - a
        f = a - c
        aa = np.sum(d * d, axis=1)
        bb = 2 * np.sum(f * d, axis=1)
        cc = np.sum(f * f, axis=1) - w.r_disc**2
        disc = bb * bb - 4 * aa * cc
        ok = (disc > 0) & (aa > 0)
        sq = np.sqrt(np.where(ok, disc, 0.0))
        az = np.where(aa > 0, aa, 1.0)
        t0 = np.clip((-bb - sq) / (2 * az), 0.0, 1.0)
        t1 = np.clip((-bb + sq) / (2 * az), 0.0, 1.0)
        keep = ok & (t1 > t0)
        a2 = a[keep] + t0[keep, None] * d[keep]
        b2 = a[keep] + t1[keep, None] * d[keep]
        return a2, b2

    def _wedge(
        self,
        near: np.ndarray,
        dpx: np.ndarray,
        nc: np.ndarray,
        nr: np.ndarray,
        inside: np.ndarray,
        metal: np.ndarray,
        opq: np.ndarray,
    ) -> None:
        w, s, p = self.w, self.s, self.p
        d = np.where(inside[near], 1.0, -1.0) * dpx * p
        if w.rough_m > 0.0:
            # value noise of lattice period 2 L is correlated over about L
            d = d + w.rough_m * self._noise(
                w.key("rough"), 2.0 * s.edge_roughness_corr_um * _UM, near
            )
        if w.notch_m > 0.0:
            # sparse notches (the field's high tail: metal missing) and burrs (its low tail)
            n = self._noise(w.key("notch"), 2.0 * s.edge_notch_um * _UM, near)
            tau = _normal_quantile(1.0 - 0.5 * s.edge_notch_fraction)
            x = np.clip((np.abs(n) - tau) / 0.5, 0.0, 1.0)
            d = d - np.sign(n) * w.notch_m * x * x * (3.0 - 2.0 * x)
        wall = np.full(near.size, w.wall_m)
        if s.edge_wall_cv > 0.0:
            wall = w.wall_m * np.maximum(
                1.0
                + s.edge_wall_cv * self._noise(w.key("wall"), s.edge_wall_period_um * _UM, near),
                0.2,
            )
        an, bn = np.abs(nc), np.abs(nr)
        a = np.maximum(np.maximum(an, bn), 1e-12) * p
        b = np.minimum(an, bn) * p
        half = 0.5 * (a + b)
        metal[near] = _trap_cdf_arr(d, a, b)  # the metal's share: depth >= 0
        core = _trap_cdf_arr(d - wall, a, b)  # beyond the wedge: opaque
        lo = np.clip(d - half, 0.0, wall)
        hi = np.clip(d + half, 0.0, wall)
        # the pixels that hold part of the wedge, each cut into _BANDS bands of the depth
        # range it holds: evenly, or from _THIN_BAND_NM of thickness up geometrically when
        # it holds the thin end, where the signal changes fastest (Cu in TEM bright field
        # halves every ~40 nm; even bands of a coarse pixel were 10-30 % off)
        k = np.flatnonzero(hi > lo)
        d, a, b, wall, lo, hi = d[k], a[k], b[k], wall[k], lo[k], hi[k]
        frac = np.linspace(0.0, 1.0, _BANDS + 1)[None, :]
        first = wall * (_THIN_BAND_NM / w.opaque_nm) / np.maximum(hi - lo, 1e-30)
        ratio = np.maximum(1.0 / np.maximum(first, 1e-30), 1.0)
        geo = ratio[:, None] ** ((frac - 1.0) * _BANDS / (_BANDS - 1))
        geo[:, 0] = 0.0
        thin_end = (lo <= 0.0) & (first < 1.0 / _BANDS)
        frac = np.where(thin_end[:, None], np.minimum(geo, 1.0), frac)
        edges = lo[:, None] + (hi - lo)[:, None] * frac
        cdf = _trap_cdf_arr(
            d[:, None] - edges,
            np.broadcast_to(a[:, None], edges.shape),
            np.broadcast_to(b[:, None], edges.shape),
        )
        band = np.clip(cdf[:, :-1] - cdf[:, 1:], 0.0, 1.0)
        mid = 0.5 * (edges[:, :-1] + edges[:, 1:])
        fade0 = s.opaque_fade_start * wall[:, None]
        o_band = np.clip((mid - fade0) / np.maximum(wall[:, None] - fade0, 1e-30), 0.0, 1.0)
        opq[near] = core
        opq[near[k]] = np.clip(core[k] + np.sum(band * o_band, axis=1), 0.0, 1.0)
        self._wedge_bands = (near[k], band * (1.0 - o_band), w.opaque_nm * mid / wall[:, None])

    def _leak(self, opq: np.ndarray) -> None:
        """A smooth faint leak through bulk metal (``leak_*``): the only texture opaque
        metal shows in transmission."""
        s, w = self.s, self.w
        metal = np.flatnonzero(opq > 0.0)
        n = self._noise(w.key("leak"), s.leak_period_um * _UM, metal, per=4.0)
        tau = _normal_quantile(1.0 - s.leak_area_fraction)
        x = np.clip((n - tau) / 0.5, 0.0, 1.0)
        opq[metal] *= 1.0 - s.leak_fraction * x * x * (3.0 - 2.0 * x)

    def _carrier_instances(self) -> None:
        w, s = self.w, self.s
        metal, opq = self.metal, self.opq
        # the wedge's material, as footprints of their own thickness; a band whose pixel
        # is all but opaque is opaque (its amount would be spread over ~nothing)
        bands = getattr(self, "_wedge_bands", None)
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
                self.footprints.append(
                    Footprint(
                        pix, cj.astype(np.float32), {s.carrier_phase: amount.astype(np.float32)}
                    )
                )
                self._add_amount(s.carrier_phase, pix, amount)
        self._pit_floors()
        pix = np.flatnonzero(metal > 1e-6)
        if pix.size == 0:
            # a view inside a through-hole holds no metal, but it holds the mark
            self._mark_instances()
            return
        self._add(
            self.carrier_id,
            0,
            "carrier",
            {
                "phase": s.carrier_phase,
                "thickness_um": s.carrier_thickness_um,
                "disc_diameter_um": s.disc_diameter_um,
                "chord_offset_um": s.chord_offset_um,
            },
            pix,
            metal[pix],
        )
        X, Y = self.X.ravel(), self.Y.ravel()
        P = w.posts
        rf = s.post_root_fillet_um * _UM
        b = self.bounds
        for k in range(P["x"].size):
            xa, xb = P["x"][k] - P["hw0"][k] - rf, P["x"][k] + P["hw0"][k] + rf
            if xb < b[0] or xa > b[2] or b[3] < 0.0 or b[1] > P["h"][k] + _UM:
                continue
            m = (Y[pix] > 0.0) & (X[pix] >= xa) & (X[pix] <= xb)
            if not np.any(m):
                continue
            pid = int(w.ids("post", k)[0])
            self.parent_of[pid] = self.carrier_id
            self._add(
                pid,
                self.carrier_id,
                "post",
                {
                    "index": k,
                    "x_um": float(P["x"][k]) / _UM,
                    "width_um": float(P["w"][k]) / _UM,
                    "height_um": float(P["h"][k]) / _UM,
                    "draft_deg": math.degrees(float(P["draft"][k])),
                    "notch_depth_um": float(P["notch"][k]) / _UM,
                },
                pix[m],
                metal[pix[m]],
            )
        self._mark_instances()

    def _pit_floors(self) -> None:
        """A blind pit thinner than the opaque thickness: open, with a floor of
        ``label_dot_residual_um`` of metal at its own thickness (a footprint). A pixel within
        reach of two pits (an overview's pixel between neighbours) is the floor of the pit
        whose edge is nearer (if each claimed the pixel's whole open share,
        so the two floors held twice its metal)."""
        w, s = self.w, self.s
        d = w.dots
        reach = 0.75 * self.p + w.wall_m + w.stray_m
        thin = np.flatnonzero(d["floor_nm"] > 0.0)
        for k in thin:
            r = d["r"][k] + reach
            sub = self._sub((d["x"][k] - r, d["y"][k] - r, d["x"][k] + r, d["y"][k] + r))
            if sub is None:
                continue
            flat, X, Y = sub
            dk = (X - d["x"][k]) ** 2 + (Y - d["y"][k]) ** 2
            near = dk <= r * r
            for j in thin:
                rj = d["r"][j] + reach
                if j == k or math.hypot(d["x"][j] - d["x"][k], d["y"][j] - d["y"][k]) > r + rj:
                    continue
                dj = (X - d["x"][j]) ** 2 + (Y - d["y"][j]) ** 2
                both = np.flatnonzero(near & (dj <= rj * rj))
                ek = np.sqrt(dk[both]) - d["r"][k]
                ej = np.sqrt(dj[both]) - d["r"][j]
                near[both[(ej < ek) | ((ej == ek) & (j < k))]] = False
            flat = flat[near]
            open_ = 1.0 - self.opq[flat]
            c = np.where(
                open_ > _MIN_OPEN, (1.0 - self.metal[flat]) / np.maximum(open_, _MIN_OPEN), 0.0
            )
            keep = c > 1e-7
            if not np.any(keep):
                continue
            pix, cj = flat[keep], np.minimum(c[keep], 1.0)
            amount = cj * float(d["floor_nm"][k])
            self.footprints.append(
                Footprint(pix, cj.astype(np.float32), {s.carrier_phase: amount.astype(np.float32)})
            )
            self._add_amount(s.carrier_phase, pix, amount)

    def _mark_instances(self) -> None:
        w, s = self.w, self.s
        d = w.dots
        reach = 0.75 * self.p + w.wall_m + w.stray_m
        for k in range(d["x"].size):
            r = d["r"][k] + reach
            sub = self._sub((d["x"][k] - r, d["y"][k] - r, d["x"][k] + r, d["y"][k] + r))
            if sub is None:
                continue
            flat, X, Y = sub
            if d["hole"][k]:
                flat = flat[(X - d["x"][k]) ** 2 + (Y - d["y"][k]) ** 2 <= r * r]
                cov = 1.0 - self.metal[flat]
            else:  # a blind pit: opaque metal under it, labelled by its geometry
                flat, cov = raster.disc_coverage(self.g, d["x"][k], d["y"][k], d["r"][k])
            m = cov > 1e-6
            if not np.any(m):
                continue
            iid = int(w.ids("dot", int(d["post"][k]), int(d["slot"][k]))[0])
            self.parent_of[iid] = self.carrier_id
            attrs = {
                "kind": "dot",
                "post": int(d["post"][k]),
                "diameter_um": s.label_dot_diameter_um,
                "through": int(bool(d["through"][k])),
            }
            self._add(iid, self.carrier_id, "label_mark", attrs, flat[m], cov[m])
        if not w.strokes:
            return
        pieces = []
        for poly in w.strokes:
            (x0, y0), (x1, y1) = poly.min(axis=0), poly.max(axis=0)
            sub = self._sub((x0 - reach, y0 - reach, x1 + reach, y1 + reach))
            if sub is not None:
                pieces.append(sub[0])
        if not pieces:
            return
        flat = np.unique(np.concatenate(pieces))
        cov = 1.0 - self.metal[flat]
        m = cov > 1e-6
        if np.any(m):
            iid = int(w.ids("numeral", 0)[0])
            self.parent_of[iid] = self.carrier_id
            attrs = {"kind": "numeral", "glyph": s.numeral, "through": 1}
            self._add(iid, self.carrier_id, "label_mark", attrs, flat[m], cov[m])

    # ----- lamellae ---------------------------------------------------------------------

    def _lamella(self, L: _Lamella) -> None:
        """One lamella: its body (``_lamella_body``) where its silhouette reaches the view,
        and its weld pad and needle stub wherever they do (they reach past the
        silhouette). A lamella off the focal plane is gathered into a layer."""
        if self._misses(L.box()):
            return
        w = self.w
        lid = int(w.ids("lamella", L.index)[0])
        pid = int(w.ids("post", L.post)[0])
        self.parent_of[pid] = self.carrier_id
        self.parent_of[lid] = pid
        if L.dz > 0.0:
            self._layer = {"parts": [], "fp0": len(self.footprints), "dz": L.dz}
        pad = 2.0 * self.p
        ob = L.outline_box()
        sub = self._sub((ob[0] - pad, ob[1] - pad, ob[2] + pad, ob[3] + pad))
        if sub is not None:
            self._lamella_body(L, lid, pid, *sub)
        extra = {"dz_um": L.dz / _UM} if L.dz > 0.0 else {}
        weld = {"kind": "weld", "faces": L.weld["faces"], **extra}
        self._blob(L.weld, ("weld", L.index), lid, weld, L)
        if L.stub is not None:
            self._blob(L.stub, ("stub", L.index), lid, {"kind": "needle_stub", **extra}, L)
        if self._layer is not None:
            self._close_layer()

    def _close_layer(self) -> None:
        """The open layer's pixels (its area-averaged amounts' and its footprints'), its
        amounts there, and its footprints (by index), for ``_compose``."""
        lay, self._layer = self._layer, None
        assert lay is not None
        f0, f1 = lay["fp0"], len(self.footprints)
        pix = [f for _, f, _ in lay["parts"]] + [self.footprints[i].pixels for i in range(f0, f1)]
        if not pix:
            return
        mask = np.zeros(self.npix, dtype=bool)
        for f in pix:
            mask[f] = True
        allp = np.flatnonzero(mask)
        dense: dict[str, np.ndarray] = {}
        for ph, f, v in lay["parts"]:
            if ph not in dense:
                dense[ph] = np.zeros(self.npix)
            dense[ph][f] += v  # each part's pixels are unique
        amts = {ph: a[allp] for ph, a in dense.items()}
        self._layers.append((allp, amts, f0, f1, lay["dz"]))

    def _lamella_body(
        self, L: _Lamella, lid: int, pid: int, flat: np.ndarray, X: np.ndarray, Y: np.ndarray
    ) -> None:
        """The lamella's footprints and labels: pixels are classified into the cells of its
        slab frame (cut at every region's and terrace's edges); those within half a pixel
        of an edge get the exact coverage of every region from per-axis cell coverages,
        and each region's thickness there is its profile at the centroid of the pixel's
        part in each cell (exact for the wedges, ramps and terraces, which are linear or
        constant within a cell): area averages, not samples at the pixel's centre."""
        s = self.s
        sv, qv, s0, s1, depth = L.slab()
        sc, qc = L.slab_coords(X, Y)
        ps, pq = self._proj(sv), self._proj(qv)
        s_br, q_br, table, kinds, cells = L.cells()
        # the cells under each pixel's projection: one cell (the pixel's region), or an edge
        # within half the projection's width
        hs, hq = 0.5 * (ps[0] + ps[1]), 0.5 * (pq[0] + pq[1])
        i_s = np.searchsorted(s_br, sc - hs, side="right")
        i_q = np.searchsorted(q_br, qc - hq, side="right")
        edge = i_s != np.searchsorted(s_br, sc + hs, side="right")
        edge |= i_q != np.searchsorted(q_br, qc + hq, side="right")
        reg = table.ravel()[i_s * table.shape[1] + i_q]
        clip = None
        if L.missing:  # a lost lamella: what is left is the stub next to the post
            pu = self._proj(L.u)
            past = L.stub_fraction * L.reach - (
                (X - L.anchor[0]) * L.u[0] + (Y - L.anchor[1]) * L.u[1]
            )
            near = np.abs(past) < 0.5 * (pu[0] + pu[1])
            reg = np.where(past <= 0.0, -1, reg)
            edge |= near
            clip = _step(past, *pu)
        e_idx = np.flatnonzero(edge)
        n_reg = len(kinds)
        cov_e = np.zeros((e_idx.size, n_reg))
        t_e = np.zeros((e_idx.size, n_reg))  # coverage x thickness, summed over cells
        varying = [
            L.fib is not None or kind in ("window", "cap_window", "ramp") for kind, _ in kinds
        ]
        if e_idx.size:
            ds = s_br[None, :] - sc[e_idx, None]
            dq = q_br[None, :] - qc[e_idx, None]
            cs = np.diff(_step(ds, *ps), axis=1, prepend=0.0, append=1.0)
            cq = np.diff(_step(dq, *pq), axis=1, prepend=0.0, append=1.0)
            # the centroid of the pixel's part in each slab of either axis
            ms = np.diff(_moment(ds, *ps), axis=1, prepend=0.0, append=0.0)
            mq = np.diff(_moment(dq, *pq), axis=1, prepend=0.0, append=0.0)
            cen_s = sc[e_idx, None] + np.divide(ms, cs, out=np.zeros_like(ms), where=cs > 1e-12)
            cen_q = qc[e_idx, None] + np.divide(mq, cq, out=np.zeros_like(mq), where=cq > 1e-12)
            for r, cl in enumerate(cells):
                kind, k = kinds[r]
                for i, j in cl:
                    c = cs[:, i] * cq[:, j]
                    cov_e[:, r] += c
                    if varying[r]:
                        m = np.flatnonzero(c > 1e-9)
                        if m.size:
                            t_e[m, r] += c[m] * self._region_nm(
                                L, kind, k, cen_s[m, i], cen_q[m, j], ps
                            )
            if clip is not None:
                cov_e *= clip[e_idx, None]
                t_e *= clip[e_idx, None]
        inner = np.flatnonzero(~edge & (reg >= 0))
        # interior pixels grouped by region (a radix sort of small integers)
        reg_in = reg[inner].astype(np.int8)
        order = np.argsort(reg_in, kind="stable")
        bounds = np.concatenate([[0], np.cumsum(np.bincount(reg_in, minlength=len(kinds)))])
        inner = inner[order]
        # the silhouette (holes excluded), and the outline (holes included)
        sil = np.zeros(flat.size)
        sil[inner] = 1.0
        sil[e_idx] = cov_e.sum(axis=1)
        np.clip(sil, 0.0, 1.0, out=sil)
        outline = (_step(s1 - sc, *ps) - _step(s0 - sc, *ps)) * (
            _step(depth - qc, *pq) - _step(-qc, *pq)
        )
        if clip is not None:
            outline = outline * clip
        ratio = np.where(outline > 1e-9, np.minimum(sil / np.maximum(outline, 1e-9), 1.0), 0.0)
        # where the lamella lies over the post's metal (its weld overlap) the two are
        # stacked: there its material is an area average on top of the wedge's bands
        # (footprints are disjoint), and the opaque share hides it as it hides the metal
        stacked = self.metal[flat] > 0.0
        host = s.lamella_phase
        # computed bend contours, on these regions: the plate is solved (once, cached) only
        # when imaging first asks a patch for its tilt; none in a view whose pixel is coarser
        # than diffraction_max_pixel_nm (they average out there: no solve, no patch)
        computed = s.bend_model == "mechanics" and L.crystal is not None and not L.missing
        bent = computed and self.p <= s.diffraction_max_pixel_nm * _NM
        shows = (
            {k for k, c in lamella_bending.KIND_CODES.items()
             if c in lamella_bending.contour_regions(s)}
            if bent else set()
        )  # fmt: skip
        tilt_field = (
            lamella_bending.TiltField(self.w.bend_inputs, L, self.ucol, self.urow, self.p)
            if bent
            else None
        )
        region_cov: list[tuple[np.ndarray, np.ndarray]] = []
        layered: list[Any] = []  # feature "layered lamellae": the stack's regions
        for r, (kind, k) in enumerate(kinds):
            a = inner[bounds[r] : bounds[r + 1]]
            sel = np.flatnonzero(cov_e[:, r] > 1e-7)
            idx = np.concatenate([a, e_idx[sel]])
            geo = np.concatenate([np.ones(a.size), cov_e[sel, r]])
            region_cov.append((idx, geo))
            if idx.size == 0:
                continue
            ck = np.minimum(geo, 1.0)
            pix = flat[idx]
            t_in = self._region_nm(L, kind, k, sc[a], qc[a], ps)
            if varying[r]:
                t_edge = t_e[sel, r] / cov_e[sel, r]
            else:
                t_edge = self._region_nm(L, kind, k, sc[e_idx[sel]], qc[e_idx[sel]], ps)
            t = np.maximum(np.concatenate([t_in, t_edge]), 0.0)
            if L.fib is not None:  # what the process broke through is no part of the lamella
                gone = t <= 0.0
                if np.any(gone):
                    np.subtract.at(sil, idx[gone], geo[gone])
                    region_cov[-1] = (idx[~gone], geo[~gone])
            # BEGIN feature "layered lamellae": a stack region is rendered by lamella_layers
            if L.stack is not None and kind in lamella_layers.STACK_KINDS:
                layered.append((r, kind, k, idx, ck, t))
                continue
            # END feature "layered lamellae"
            amounts: dict[str, np.ndarray] = {}
            if kind in ("frame", "window", "ramp"):
                # both faces damaged: implanted Ga replaces host atoms one for one
                dmg = 2.0 * np.minimum(L.damage_nm, 0.5 * t)
                amounts[host] = ck * (t - dmg * L.ga_fraction)
                amounts["Ga"] = ck * dmg * L.ga_per_nm
            else:
                for ph, f in (L.ebid if kind == "ebid" else L.ibid).items():
                    amounts[ph] = ck * t * f
            bragg = None
            if kind == "window" and L.bend is not None:
                painted = _bend_field(L.bend, sc[idx], qc[idx], self.p)
                bragg = (painted.astype(np.float32), L.bend["d"], L.bend["open"])
            kept = {ph: v for ph, v in amounts.items() if np.any(v > 0)}
            on_metal = stacked[idx]
            for ph, v in kept.items():
                self._add_amount(ph, pix, v, layer=on_metal)
            own = ~on_metal
            if np.any(own):
                f32 = {ph: v[own].astype(np.float32) for ph, v in kept.items()}
                bragg = None if bragg is None else (bragg[0][own], *bragg[1:])
                patch = None
                if tilt_field is not None and kind in shows and host in kept:
                    mine = idx[own]
                    patch = self._crystal_patch(
                        L, tilt_field, X[mine], Y[mine], t[own], pix[own]
                    )
                self.footprints.append(
                    Footprint(pix[own], ck[own].astype(np.float32), f32, bragg, patch)
                )
        # BEGIN feature "layered lamellae"
        stack = None
        if layered:
            stack = lamella_layers.deposit(
                self, L, (flat, X, Y, sc, qc, stacked), ps, pq, layered, tilt_field, shows
            )
        # END feature "layered lamellae"
        if L.fib is not None:
            np.clip(sil, 0.0, 1.0, out=sil)
            ratio = np.where(outline > 1e-9, np.minimum(sil / np.maximum(outline, 1e-9), 1.0), 0.0)
            region_cov = _fib_window_cov(L, kinds, region_cov, sc, qc, flat.size)
        self.on_lamella[flat] += sil
        self._lamella_instances(L, lid, pid, flat, X, Y, sil, ratio, kinds, region_cov, bent)
        if stack is not None:  # feature "layered lamellae": after the lamella's own labels
            lamella_layers.instances(stack)

    def _crystal_patch(
        self,
        L: _Lamella,
        field: lamella_bending.TiltField,
        xs: np.ndarray,
        ys: np.ndarray,
        t_nm: np.ndarray,
        pixels: np.ndarray,
    ) -> CrystalPatch:
        """The diffraction inputs of one crystalline footprint: its pixels' centres and the
        lamella's lazy tilt field (``lamella_bending.TiltField``: the lattice tilt in the
        view frame, sub-sampled where a pixel spans more tilt than
        ``diffraction_sample_mrad``), and its crystalline core (the damage layers off)."""
        s = self.s
        core = np.maximum(t_nm - 2.0 * np.minimum(L.damage_nm, 0.5 * t_nm), 0.0)
        assert L.crystal is not None
        u_world = L.crystal["U"]
        u_view = self._orientations.get(L.index)
        if u_view is None:
            u_view = self._orientations[L.index] = orientation_in_view(u_world, self.g)
        return CrystalPatch(
            key=L.index,
            crystal=L.crystal["name"],
            phase=s.lamella_phase,
            orientation=u_view,
            orientation_world=u_world,
            thickness_nm=core.astype(np.float32),
            params=self.w.diffraction_params,
            source=field,
            x_m=np.asarray(xs, dtype=np.float64),
            y_m=np.asarray(ys, dtype=np.float64),
            pixels=np.asarray(pixels, dtype=np.int64),
            view=(self.g.ny, self.g.nx, self.p),
        )

    def _region_nm(
        self,
        L: _Lamella,
        kind: str,
        k: int,
        sc: np.ndarray,
        qc: np.ndarray,
        ps: tuple[float, float],
    ) -> np.ndarray:
        return _region_nm(L, kind, k, sc, qc, ps, self.s.window_min_nm)

    def _lamella_instances(
        self,
        L: _Lamella,
        lid: int,
        pid: int,
        flat: np.ndarray,
        X: np.ndarray,
        Y: np.ndarray,
        sil: np.ndarray,
        ratio: np.ndarray,
        kinds: list[tuple[str, int]],
        region_cov: list[tuple[np.ndarray, np.ndarray]],
        computed: bool = False,
    ) -> None:
        w, s = self.w, self.s
        extra = {"dz_um": L.dz / _UM} if L.dz > 0.0 else {}
        m = np.flatnonzero(sil > 1e-6)
        attrs: dict[str, Any] = {
            "phase": s.lamella_phase,
            "post": L.post,
            "side": L.side,
            "reach_um": L.reach / _UM,
            "extent_um": L.extent / _UM,
            "cap_edge": _edge_name(L, L.cap_edge),
            "frame_nm": L.frame_nm,
            "windows": len(L.windows),
            "missing": int(L.missing),
            "bend_model": s.bend_model,
            **extra,
        }
        if L.crystal is not None:
            attrs.update(
                crystal=L.crystal["name"],
                zone=L.crystal["zone"],
                misorientation_deg=math.degrees(L.crystal["misorientation_rad"]),
            )
        if L.stack is not None:  # feature "layered lamellae"
            attrs.update(lamella_layers.lamella_attrs(L))
        if L.fib is not None:
            f = L.fib
            attrs.update(
                thinning="inverted" if f["inverted"] else "top_down",
                taper_deg=f["taper_deg"],
                attachment_nm=f["attach_nm"],
                attachment_um=f["attach_u"] / _UM,
                bottom_open=int(f["open_bottom"]),
                mount_rotation_deg=math.degrees(f["rot"]),
                endpoint_error_nm=f["endpoint_nm"],
                recess_um=f["recess"] / _UM,
                edge_jag_um=f["jag"] / _UM if f["edge"] is not None else 0.0,
            )
        if m.size:
            self._defer(lid, pid, "lamella", attrs, flat[m], sil[m])
        cap = np.zeros(flat.size)
        for (kind, k), (idx, geo) in zip(kinds, region_cov, strict=True):
            if kind in ("ibid", "ebid", "cap_window"):
                cap[idx] += geo
            if kind != "window" or idx.size == 0:
                continue
            win = L.windows[k]
            # a window narrower or shorter than a pixel is no object a model can outline:
            # its pixels stay the lamella's
            if min(win["s1"] - win["s0"], win["length"]) < _INSTANCE_PX * self.p:
                continue
            wid = int(w.ids("window", L.index, k)[0])
            self.parent_of[wid] = lid
            cur = win["curtain"]
            self._defer(
                wid,
                lid,
                "thin_window",
                {
                    "thickness_nm": win["thin_nm"],
                    "mean_thickness_nm": win["mean_nm"],
                    "max_thickness_nm": win["max_nm"],
                    "wedge_nm_per_um": win["wedge"],
                    "width_um": (win["s1"] - win["s0"]) / _UM,
                    "length_um": win["length"] / _UM,
                    "steps": len(win["steps"]),
                    "curtain_nm": 0.0 if cur is None else cur["nm"],
                    "broken": int(win["hole"] > 0.0),
                    "hole_depth_um": win["hole"] / _UM,
                    # 1: painted contours (procedural), 0: none in this view, -1: computed
                    # ones, whose strength the labels do not know (it needs a solve:
                    # FibHalfGrid.bending(index).info holds it)
                    "bent": -1 if computed else int(L.bend is not None),
                    "open_side": _edge_name(L, win.get("open", "")),
                    **extra,
                    **_fib_window_attrs(L, win),
                },
                flat[idx],
                np.minimum(geo, 1.0),
            )
        mm = np.flatnonzero(cap > 1e-6)
        if mm.size:
            cid = int(w.ids("cap", L.index)[0])
            self.parent_of[cid] = lid
            self._defer(
                cid,
                lid,
                "pt_cap",
                {
                    "band_um": L.cap_band / _UM,
                    "ebid_fraction": L.ebid_fraction,
                    "pt_atomic_fraction": L.ibid_atomic["Pt"],
                    "density_g_cm3": L.ibid_atomic["density_g_cm3"],
                    **extra,
                },
                flat[mm],
                np.minimum(cap[mm], 1.0),
            )
        if L.redeposition is not None:
            r = L.redeposition
            on = np.flatnonzero(sil > 0.0)
            dist = np.hypot(X[on] - L.weld["x"], Y[on] - L.weld["y"])
            fall = np.clip(1.0 - dist / r["halo"], 0.0, 1.0) * sil[on]
            mm = fall > 1e-3
            if mm.any():
                cu = r["nm"] * fall[mm]
                self._add_amount(s.carrier_phase, flat[on[mm]], cu)
                rid = int(w.ids("redep", L.index)[0])
                self.parent_of[rid] = lid
                self._defer(
                    rid,
                    lid,
                    "redeposition",
                    {"phase": s.carrier_phase, "halo_um": r["halo"] / _UM,
                     "thickness_nm": r["nm"], **extra},
                    flat[on[mm]],
                    np.minimum(fall[mm], 1.0),
                    own={s.carrier_phase: cu},
                )  # fmt: skip
        if L.contamination:
            self._scan_marks(L, lid, flat, ratio, extra)

    def _blob(
        self,
        b: dict[str, Any],
        tag: tuple[str, int],
        parent: int,
        attrs: dict[str, Any],
        L: _Lamella,
    ) -> None:
        """A Pt/C weld pad (a deposited rectangle) or a needle stub (a disc) of the
        ion-beam deposit, area-averaged."""
        r = b["r"]
        if self._misses((b["x"] - r, b["y"] - r, b["x"] + r, b["y"] + r)):
            return
        if "axes" in b:
            sub = self._sub((b["x"] - r, b["y"] - r, b["x"] + r, b["y"] + r))
            if sub is None:
                return
            flat, X, Y = sub
            cov = np.ones(flat.size)
            for (ax_, ay_), half in zip(b["axes"], b["half"], strict=True):
                along = np.abs((X - b["x"]) * ax_ + (Y - b["y"]) * ay_)
                pa, pb = self._proj((ax_, ay_))
                # 1 inside, 0 outside, the box filter of both edges within a pixel of them
                band = np.flatnonzero(np.abs(along - half) < 0.5 * (pa + pb))
                part = np.clip(
                    _trap_cdf(half - along[band], pa, pb) - _trap_cdf(-half - along[band], pa, pb),
                    0.0,
                    1.0,
                )
                inside = (along < half).astype(np.float64)
                inside[band] = part
                cov *= inside
            keep = np.flatnonzero(cov > 1e-7)
            pix, cov = flat[keep], cov[keep]
            attrs = dict(attrs, size_um=b["size_um"], thickness_nm=b["nm"])
        else:
            pix, cov = raster.disc_coverage(self.g, b["x"], b["y"], r)
            attrs = dict(attrs, diameter_um=2 * r / _UM, thickness_nm=b["nm"])
        if pix.size == 0:
            return
        own = {}
        for ph, f in L.ibid.items():
            own[ph] = cov * b["nm"] * f
            self._add_amount(ph, pix, own[ph])
        iid = int(self.w.ids(tag[0], tag[1])[0])
        self.parent_of[iid] = parent
        self._defer(iid, parent, "weld", attrs, pix, cov, own=own)

    def _scan_marks(
        self, L: _Lamella, parent: int, flat: np.ndarray, ratio: np.ndarray, extra: dict
    ) -> None:
        """Contamination marks of earlier scans: hydrocarbon on the lamella, clipped to its
        silhouette when drawn and laid on its material share of each pixel (``ratio``:
        its material over its outline, so a broken window's hole holds none)."""
        marks = L.contamination
        m = max(mk["uv"].shape[0] for mk in marks)
        verts = np.zeros((len(marks), m, 2))
        for j, mk in enumerate(marks):
            uv = np.concatenate([mk["uv"], np.repeat(mk["uv"][-1:], m - mk["uv"].shape[0], 0)])
            verts[j, :, 0] = L.anchor[0] + uv[:, 0] * L.u[0] + uv[:, 1] * L.v[0]
            verts[j, :, 1] = L.anchor[1] + uv[:, 0] * L.u[1] + uv[:, 1] * L.v[1]
        area = np.abs(_shoelace(verts))
        ext = np.hypot(np.ptp(verts[:, :, 0], axis=1), np.ptp(verts[:, :, 1], axis=1))
        nm = np.array([mk["nm"] for mk in marks])
        vis = self._cull(verts[:, :, 0].mean(1), verts[:, :, 1].mean(1), ext)
        if not np.any(vis):
            return
        idx = np.flatnonzero(vis)
        ids = self.w.ids("contam", L.index, np.array([marks[k]["slot"] for k in idx]))

        def meta(k: int) -> tuple[str, dict[str, Any]]:
            mk = marks[idx[k]]
            return "contamination", {
                "kind": "scan_mark",
                "thickness_nm": float(mk["nm"]),
                "size_x_nm": float(mk["sx"]) / _NM,
                "size_y_nm": float(mk["sy"]) / _NM,
                **extra,
            }

        target = np.zeros(self.npix)
        d0 = len(self.deferred)
        self._area_objects(
            verts[idx], area[idx], ext[idx], nm[idx], ids, np.full(idx.size, parent), meta,
            target, film_borne=True,
        )  # fmt: skip
        hc = target[flat] * ratio
        nz = np.flatnonzero(hc > 0.0)
        self._add_amount("hydrocarbon", flat[nz], hc[nz])
        # each mark's own material: its coverage x its thickness x the lamella's share
        full = np.zeros(self.npix)
        full[flat] = ratio
        for j in range(d0, len(self.deferred)):
            dd = self.deferred[j]
            own = np.asarray(dd[5], dtype=np.float64) * float(dd[3]["thickness_nm"]) * full[dd[4]]
            self.deferred[j] = (*dd[:7], {"hydrocarbon": own})

    # ----- debris -----------------------------------------------------------------------

    def _debris(self) -> None:
        """Debris wisps (``FibHalfGrid._draw_debris``): a smooth thickness field evaluated
        at every pixel of each wisp's box (its mottle on the world lattice), labelled
        where it holds ``debris_label_fraction`` of its thickness at the flank (a quarter):
        a pixel's weight is 1/2 there, so the label claims exactly that region. A wisp
        whose labelled part is outside the view is not labelled in it (its faint tail
        alone once claimed the pixels of its largest weight, by the labels' rule for
        sub-pixel objects: a label over what reads as vacuum)."""
        w, s = self.w, self.s
        for d in w.debris:
            ax, ay = d["anchor"]
            size = d["size"]
            cu = np.array([-0.02, 1.0, 1.0, -0.02]) * size
            cv = np.array([-1.0, -1.0, 1.0, 1.0]) * d["height"]
            bx = ax + cu * d["u"][0] + cv * d["v"][0]
            by = ay + cu * d["u"][1] + cv * d["v"][1]
            sub = self._sub((bx.min(), by.min(), bx.max(), by.max()))
            if sub is None:
                continue
            flat, X, Y = sub
            t = self._wisp(d, X, Y)
            keep = np.flatnonzero(t > 1e-3 * d["nm"])
            if keep.size == 0:
                continue
            self._add_amount(s.debris_phase, flat[keep], t[keep])
            weight = np.clip(t[keep] / (2.0 * s.debris_label_fraction * d["nm"]), 0.0, 1.0)
            if not np.any(weight >= 0.5):  # its labelled part is outside the view
                continue
            iid = int(w.ids("debris", d["post"], d["slot"])[0])
            self.parent_of[iid] = 0
            attrs = {
                "kind": "debris",
                "phase": s.debris_phase,
                "thickness_nm": d["nm"],
                "size_um": size / _UM,
            }
            self._defer(iid, 0, "contamination", attrs, flat[keep], weight,
                        own={s.debris_phase: t[keep]})  # fmt: skip

    def _wisp(self, d: dict[str, Any], X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """A debris wisp's thickness (nm) at world points: a lobe tapering away from the
        flank, fading over ``fade`` e-folds of its size, mottled; continuous everywhere
        (its ends ramp down), so a pixel's centre stands for its area."""
        ax, ay = d["anchor"]
        size = d["size"]
        u = (X - ax) * d["u"][0] + (Y - ay) * d["u"][1]
        v = (X - ax) * d["v"][0] + (Y - ay) * d["v"][1]
        taper = np.clip(1.0 - u / size, 0.0, 1.0)
        half = d["height"] * (0.3 + 0.7 * taper)
        lobe = np.clip(1.0 - (v / np.maximum(half, 1e-30)) ** 2, 0.0, 1.0)
        h = d["mottle"] / 4.0
        n = (
            _noise_at(d["key"], X, Y, d["mottle"])
            if h < 2.0 * self.p
            else _anchored_noise(d["key"], X, Y, d["mottle"], h)
        )
        mottle = np.clip(1.0 + d["cv"] * n, 0.2, 1.5)
        ends = np.clip((u + 0.02 * size) / (0.02 * size), 0.0, 1.0) * np.clip(
            (size - u) / (0.1 * size), 0.0, 1.0
        )
        return d["nm"] * np.exp(-d["fade"] * np.maximum(u, 0.0) / size) * lobe * mottle * ends

    # ----- composition ------------------------------------------------------------------

    def _compose(self) -> MaterialMap:
        self.open_flat = 1.0 - self.opq
        live = self.on_lamella > 1e-9
        self._flush_deferred(live)
        amounts = {}
        for ph, a in self.amt.items():
            if np.any(a > 0):
                amounts[ph] = np.maximum(a, 0.0).reshape(self.shape).astype(np.float32)
        # footprints of phases whose total rounded away cannot stay
        kept = [
            i for i, fp in enumerate(self.footprints) if all(ph in amounts for ph in fp.amounts)
        ]
        new = {i: j for j, i in enumerate(kept)}
        layers = []
        for pix, amts, f0, f1, dz in self._layers:
            la = {ph: v.astype(np.float32) for ph, v in amts.items() if ph in amounts}
            fps = tuple(new[i] for i in range(f0, f1) if i in new)
            layers.append(Layer(pix, la, fps, dz))
        instances = attach_to_present(self.instances, self.parent_of)
        return CompactMaterialMap(
            grid=self.g,
            amounts=amounts,
            opaque=self.opq.reshape(self.shape).astype(np.float32),
            instances=instances,
            footprints=[self.footprints[i] for i in kept],
            layers=layers,
        )


__all__ = ["FibHalfGrid", "FibHalfGridSpec", "spec_key_problem"]
