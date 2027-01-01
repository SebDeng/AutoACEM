"""TMD morphologies of the films world: CVD domains, heterostacks, exfoliated stacks, torn holes.

Added to ``worlds/films_on_grid.py`` for the 2D specimens often put on
SiN chips: monolayer and twisted-bilayer
MoS2, MoS2/WS2 heterostructures, WSe2, WS2 and MoSe2, grown by CVD and wet-transferred, or
exfoliated and dry-stamped. Every number is a spec field of ``FilmsOnGridSpec`` with a neutral
default; with them all at their defaults the films world is bit for bit the world before this
module existed (``active(spec)`` is False and no code here runs).

What it adds, and how each is drawn:

- ``film_extent``: ``"continuous"`` (the film everywhere, as before), ``"domains"`` (CVD
  domains) or ``"flakes"`` (a few exfoliated or dry-stamped stacks on an otherwise bare
  support).
- CVD domains: truncated triangles (``domain_truncated_fraction`` of them, cut by
  ``domain_truncation``: 0 a triangle, 1 a regular hexagon) of edge ``domain_size_um``, at a
  nucleation density derived from ``domain_coverage`` (a Boolean model: coverage = 1 -
  exp(-N <A>)) unless ``domain_nucleation_per_100um2`` gives it; random in-plane orientation
  or, for ``domain_orientation_order`` of them, a cell's preferred one (epitaxy; a share
  ``domain_antiparallel_fraction`` turned by 60 deg). The film is the UNION of the domains'
  polygons (a domain grows on where no other domain is), so the drawn coverage is the Boolean
  model's at every scale; where domains overlap, a pixel belongs to the domain of least power
  distance (|x - c|^2 - R^2, R its circumradius: the one that reached it first). Coverage 1
  coalesces them into grains: the Voronoi cells of the nuclei. A share of the boundaries
  between domains (the power bisectors both reach) carries an overlap strip
  (``domain_overlap_*``: one grain grown over the other, a bilayer strip along the boundary,
  on its first grain's side with ``domain_overlap_side_fraction``); domain centres carry
  bilayer and multilayer nuclei (``domain_bilayer_*``, ``domain_multilayer_*``), the domain's
  shape scaled by a ratio (a share ``domain_bilayer_inverted_fraction`` of the bilayers
  turned 60 deg: 2H stacking). Labels: ``domain`` (a child of the film), its nuclei
  ``film_2L`` / ``film_few`` / ``flake_multi`` (``kind`` "nucleus"), the overlap strips
  ``film_2L`` (``kind`` "gb_overlap").
- Heterostacks (``film_phase_2``): ``hetero_mode`` "lateral" (a domain's core of the first
  phase, ``hetero_core_fraction`` of its size, inside a shell of the second), "vertical" (a
  domain of the second phase, ``hetero_top_fraction`` of the size, grown epitaxially on the
  first, turned 60 deg with ``hetero_top_antiparallel_fraction``: label ``heterostack``) --
  both for ``hetero_fraction`` of the domains -- and "stacked" (a second film transferred onto
  the first: over ``stack_overlap_fraction`` of a cell, cut by a straight edge, in
  ``hetero_fraction`` of the cells; for flakes, a partner flake of the second phase
  overlapping the first flake's thin end). Lateral and vertical apply to domains; a continuous
  film or flakes take "stacked" whatever the mode says. ``film_phase_2`` may be the first
  phase (a twisted homobilayer). Twist (``stack_twist_*``) is recorded on the label;
  low-magnification mass-thickness contrast does not see it.
- Exfoliated and dry-stamped stacks (``film_extent`` "flakes"): ``stack_count`` per world,
  within ``stack_region_um`` of the carrier's centre on its cells; each a convex polygon of
  ``stack_sides`` edges (directions scattered by ``stack_edge_jitter`` of an even step), a
  share ``stack_edge_snap`` along the crystal's 60-degree directions, stepped across by
  ``stack_terraces`` straight terraces from a thin end (``stack_thin_fraction`` of the stacks;
  ``stack_thin_length`` of the length, ``stack_thin_layers``) up to ``stack_layers``. Labels:
  ``flake`` (``kind`` "exfoliated") and its terraces by layer count. Bubbles are the world's
  own (``bubble_*``) on the stacks, but none on a share ``stack_bubble_free_fraction`` of
  them; tape residue patches (``stack_residue_*``, label ``residue``) lie on and round each
  stack. A stack's edges are ``film_edge`` parents of the association rules, as a flake's are.
- The film over a support's holes (``hole_film_*``): each hole of a regular or random
  lattice, of a chip's perforation, or of a lattice support-film product (``support_film``;
  each open hole taken as the largest disc inside it, ``_supports.lattice_hole_list``: a
  merged pair's bridge, broken film and big holes are openings of the support, not holes),
  keeps its film whole (``hole_film_intact_fraction``),
  or loses part of it (``hole_film_partial_fraction`` of the broken ones: a tear line across,
  straight or jagged by ``hole_tear_jag``, ``hole_film_partial_share`` of its area gone) or
  all of it; label ``tear`` with ``over_hole`` 1. The torn edge carries the world's edge
  treatments (``edge_*``: scrolls, curls, edge folds, the edge retracted by the film they
  hold) on ``hole_tear_treated_fraction`` of the tears, and is a ``tear_edge`` parent of the
  association rules. A second film shares the first's state over a hole with
  ``hole_film2_coupling``, else has its own (``hole_film2_intact_fraction``): one film can be
  torn over a hole where the other spans it. A film thicker than ``hole_tear_max_layers``
  does not tear (nor crumple, ``crumple_max_layers``). Beyond ``_MAX_HOLES`` holes in a view
  the expected share is removed over the holes' area.
- Crumpled bunches of the suspended film (``crumple_fill_*``): faceted patches of extra
  layers over the holes, a Boolean model covering ``crumple_fill_share`` of the free film,
  denser at a hole's centre than at its rim (``crumple_fill_centre_gain``); label ``wrinkle``
  with ``crumple`` 1 and ``bunch`` 1. In a real survey the suspended film of such a
  specimen held ~9 monolayer equivalents on average, most of it in such bunches, not in flat film
  or thin ridges.
- The crumpled film's ridge network, rim band and openings (``crumple_net_*``,
  ``crumple_rim_*``, ``crumple_open_*``): drawn by ``worlds/_crumple.py``
  (``pending`` takes over the bunches when a network, a band or shaped bunches are on;
  ``Morph.run`` tears the openings), with their own purposes ("crumple_net", "crumple_open").
  They lie over the same holes as the torn ones; the networks, the rim band and the
  supported crumples' crowding round the rims need holes of one round size
  (``_crumple.hole_radius``), so over a support-film product they are off for a rows
  lattice, square, elliptic or elongated holes, and a hole size still drawn from a prior.
- Wet transfer and coats: a continuous PMMA residue film (``residue_film_nm``) over the film,
  and an amorphous-carbon overlayer (``overlayer_*``) on a share of the cells, mottled, over
  the film or over film and support.
- ROI attributes: every film region, domain, flake and heterostack records ``suspended``
  (the share of its area over a hole or another void), ``holes_spanned`` (the labelled holes
  it spans, at least 90 % with intact film), ``over_hole`` (whether it spans one; without
  hole labels, whether it covers most of a mostly-void pixel), ``pmma_nm`` (the mean PMMA on
  it: clean or not), and holes record ``film_cover`` and ``film_cover_2`` (the shares of the
  hole the films still span).
- Visibility: domains, nuclei, overlap strips, heterostacks, stacks, terraces and residue
  carry ``Instance.own`` (the material each adds), so the labels score the contrast each
  causes itself, not the hole edges and torn holes in the ring round it. A grain of a
  coalesced film adds nothing a mass-thickness image can see (``own`` zero, ``contrast``
  "diffraction": a DF-TEM channel would show it).

Level of detail: domains are drawn polygon by polygon while their mean edge is at least
RESOLVE_PX pixels and there are at most ``_DOMAINS_PER_PX`` of them a pixel (about 800 in a
512^2 view) -- both functions of the pixel size alone, so rotating, shifting or resizing a
view never switches it; otherwise the view takes the film's mean coverage and the nuclei's,
shells', tops' and strips' mean amounts (per unit area, from the priors: the same material in
expectation), and draws no domain instances. Whether a point lies on a domain (where
film-borne features may sit) is decided on the exact domains at every scale, drawn on tiles
of ``DomainModel.tile_m`` round the points only. Stacks are few and drawn exactly at every
scale.

Everything is hashed from the world's seed with purposes of its own ("domain", "domain_gb",
"stack", "stack_film", "hole_film", "hole_film2", "hole_edge", "hole_jag", "crumple_fill",
"overlayer"), so no existing draw moves.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .. import raster
from ..materials import PHASES
from . import _crumple, _supports
from ._common import (
    _INSTANCE_PX,
    _INTERLAYER_NM,
    _NM,
    _PER_100UM2,
    _UM,
    RESOLVE_PX,
    _box_planes,
    _box_windows,
    _centroids,
    _child_hash,
    _clip_poly,
    _convex,
    _hexagons,
    _in_convex,
    _Plane,
    _point_windows,
    _polys_coverage,
    _shoelace,
    _trap_cdf_arr,
    _verts,
    mottle,
)
from .base import (
    hash_ints,
    instance_id,
    instance_ids,
    log_uniform,
    poisson_counts,
    tiles_overlapping,
    uniform_cols,
)

#: The film extents and heterostack modes a spec may name.
FILM_EXTENTS = ("continuous", "domains", "flakes")
HETERO_MODES = ("lateral", "vertical", "stacked")
#: The window-grid fields of a SiN chip that the films world takes, for its ``"window_grid"``
#: carrier (not in this package).
CHIP_KEYS: tuple[str, ...] = (
    "frame_phase",
    "membrane_phase",
    "frame_sidewall_deg",
    "frame_opaque_um",
    "frame_opaque_fade_start",
    "holder_masks_outside",
    "grid_outline",
    "grid_diameter_um",
    "grid_frame_um",
    "grid_layout",
    "grid_window_um",
    "grid_array_nx",
    "grid_array_ny",
    "grid_array_window_um",
    "grid_array_gap_um",
    "grid_slot_length_um",
    "grid_slot_width_um",
    "grid_dual_slot_gap_um",
    "grid_support_bars",
    "grid_support_bar_um",
    "grid_membrane_nm",
    "grid_underlayer_nm",
    "grid_perforation",
    "grid_pore_um",
    "grid_pore_pitch_ratio",
    "grid_pore_pitch_um",
    "grid_pore_count",
    "grid_pore_blocks",
    "grid_pore_block_pitch_um",
    "grid_pore_area_fraction",
    "grid_window_broken_fraction",
    "grid_window_cracked_fraction",
    "window_thickness_cv",
    "crack_count",
    "crack_length_um",
    "crack_width_nm",
    "crack_segments",
    "crack_turn_deg",
    "crack_start_spread_deg",
    "broken_area_fraction",
    "broken_rays",
    "broken_origin_range",
    "broken_angle_jitter",
    "broken_jag",
    "broken_flap_fraction",
    "broken_flap_depth",
    "broken_fold_fraction",
    "broken_tip_crack_fraction",
    # the perforation holes' graded, rough walls (2026-10-15)
    "grid_pore_wall_nm",
    "grid_pore_wall_power",
    "grid_pore_wall_cv",
    "grid_pore_edge_roughness_nm",
    "grid_pore_edge_modes",
    # finder: staggered blocks, block steps, array offsets, hole glyphs
    "grid_pore_row_pitch_um",
    "grid_pore_inset_first",
    "grid_pore_block_steps",
    "grid_pore_array_offset_u_pitches",
    "grid_pore_array_offset_v_pitches",
    "grid_glyph_font",
    "grid_glyph_rows",
    "grid_glyph_cols",
    "grid_glyph_row_u_pitches",
    "grid_glyph_col_v_pitches",
)
#: The new spec fields that are strings, integers and integer ranges (for the spec's checks).
STR_FIELDS = (
    "frame_phase",
    "membrane_phase",
    "grid_outline",
    "grid_layout",
    "grid_perforation",
    "film_extent",
    "film_phase_2",
    "hetero_mode",
    "stack_residue_phase",
    "overlayer_phase",
)
INT_FIELDS = (
    "holder_masks_outside",
    "grid_array_nx",
    "grid_array_ny",
    "grid_support_bars",
    "grid_pore_count",
    "grid_pore_blocks",
    "crack_segments",
    "film_layers_2",
    "overlayer_on_support",
    "hole_tear_max_layers",
    "crumple_max_layers",
    "hole_tear_jag_segments",
    "overlayer_mottle_octaves",
    "grid_pore_edge_modes",
    "crumple_open_sides",
)
INT_RANGES = (
    "crack_count",
    "broken_rays",
    "domain_multilayer_layers",
    "stack_count",
    "stack_sides",
    "stack_layers",
    "stack_thin_layers",
    "stack_terraces",
    "stack_partner_layers",
)

#: Domains are drawn one by one while there are at most this many a pixel (800 in a 512^2
#: view; the rate times the pixel's area, a function of the pixel size alone); beyond, the
#: view takes their mean amounts (drawing costs ~25-45 ms at 512^2 up to it, one core).
_DOMAINS_PER_PX = 800.0 / 512.0**2
#: A coalesced film's domains start as regular hexagons of this many mean nucleus spacings in
#: inradius (1 / sqrt(N)), so their Voronoi cells, not their shapes, bound them: a
#: Poisson-Voronoi cell reaches beyond with probability ~exp(-pi 2.5^2) ~ 3e-9.
_CELL_SPACINGS = 2.5
#: A torn hole's edge treatment is drawn from this many pixels across: below, it is left out
#: with its retraction (the two hold the same film, inside a few pixels of the hole).
_TREAT_HOLE_PX = 16.0
#: Domains whose mean count over a point (N <A>) reaches this cover 99 % of the film: they
#: have coalesced into grains (a given nucleation density far above the coverage's).
_COALESCED_NA = 4.6
#: Holes whose film tore are drawn one by one up to this many in a view; beyond, the
#: expected share is removed over the holes' area.
_MAX_HOLES = 20000
#: Uniforms per domain.
_DOMAIN_U = 16
#: A coalesced film's grain is clipped by at most this many of its nearest neighbours (a
#: Poisson-Voronoi cell has 6 neighbours on average and rarely more than 15; the planes of
#: the far ones cut nothing and are skipped).
_MAX_NEIGHBOURS = 32
#: The mean regime's boundary length of impinging domains is measured on this many domains.
_GB_SAMPLE = 3000
#: ... among those within this many mean spacings (the 32 nearest of the ~38 there).
_NEIGHBOUR_SPACINGS = 3.5
#: An impinging (not coalesced) domain is clipped, for its boundaries' overlap strips, by at
#: most this many neighbours whose discs overlap its own.
_MAX_OVERLAPS = 400
#: Resolved polygons up to this many pixels across are covered in vectorised groups.
_VEC_GROUP_PX = 256.0
#: Crumpled bunches are drawn on tiles this large, while at most _MAX_FILL reach a view;
#: beyond, the view takes their mean amount over the suspended film.
_FILL_TILE_M = 2e-6
_MAX_FILL = 30000
#: The film-region classes that carry the ROI attributes.
REGION_CLASSES = frozenset(
    {"film_1L", "film_2L", "film_few", "flake_multi", "domain", "heterostack", "flake"}
)
#: A hole is spanned by a film region when the region's intact film covers this share of it.
_SPANNED = 0.9
#: Cut each instance's own material to the map's amounts on its pixels (``Morph._as_held``):
#: a last guard only, so that the imaging's map less ``own`` never goes negative. The own
#: functions keep within the map unaided (the flap folds' share included); the contract
#: tests turn the guard off to check that they do.
_GUARD_OWN = True
_SQRT3 = math.sqrt(3.0)
_COS60, _SIN60 = 0.5, _SQRT3 / 2.0


def _layers_class(total: int) -> str:
    """A film region's class by its layer count (as the films world names them)."""
    if total <= 1:
        return "film_1L"
    if total == 2:
        return "film_2L"
    if total <= 5:
        return "film_few"
    return "flake_multi"


# ---------------------------------------------------------------------------------------------
# the spec
# ---------------------------------------------------------------------------------------------


def active(s: Any) -> bool:
    """Whether any of this module's knobs is off its neutral default (the world then runs it)."""
    return bool(
        s.carrier == "window_grid"
        or s.film_extent != "continuous"
        or s.film_phase_2
        or s.hole_film_intact_fraction < 1.0
        or s.overlayer_fraction > 0.0
        or s.residue_film_nm > 0.0
        or s.crumple_fill_share > 0.0
        or s.crumple_max_layers > 0
        or s.crumple_net_density_um_per_um2 > 0.0
        or s.crumple_open_fraction > 0.0
    )


def chip_spec(s: Any) -> Any:
    """The chip spec of a window-grid carrier: the spec's chip fields, the window-grid family, and
    no deposits (the films world puts its own on it). The chip world is not in this package, so
    nothing calls this."""
    from .mems_chip import MemsChipSpec

    d = {k: getattr(s, k) for k in CHIP_KEYS}
    d.update(
        chip_family="window_grid",
        particle_per_100um2=0.0,
        flake_per_100um2=0.0,
        residue_cluster_per_100um2=0.0,
        contamination_per_window=0.0,
    )
    return MemsChipSpec.from_dict(d)


def validate(s: Any) -> None:
    """The checks of this module's spec fields (ValueError names the field)."""

    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise ValueError(msg)

    need(s.film_extent in FILM_EXTENTS, f"film_extent must be one of {FILM_EXTENTS}")
    need(s.hetero_mode in HETERO_MODES, f"hetero_mode must be one of {HETERO_MODES}")
    for name in INT_RANGES:
        lo, hi = getattr(s, name)
        need(int(lo) == lo and int(hi) == hi, f"{name} must be integers")
    for name in (
        "hole_film_intact_fraction",
        "hole_film_partial_fraction",
        "hole_film2_coupling",
        "hole_film2_intact_fraction",
        "hole_tear_treated_fraction",
        "hole_tear_rim_retract_max",
        "domain_truncated_fraction",
        "domain_orientation_order",
        "domain_antiparallel_fraction",
        "domain_bilayer_fraction",
        "domain_bilayer_inverted_fraction",
        "domain_multilayer_fraction",
        "domain_overlap_fraction",
        "domain_overlap_side_fraction",
        "hetero_fraction",
        "hetero_top_antiparallel_fraction",
        "stack_twist_aligned_fraction",
        "stack_twist_antiparallel_fraction",
        "stack_edge_snap",
        "stack_edge_jitter",
        "stack_irregularity",
        "stack_thin_fraction",
        "stack_hole_fraction",
        "stack_bubble_free_fraction",
        "overlayer_fraction",
        "placement_hole_weight",
        "crumple_fill_centre_gain",
    ):
        need(0.0 <= getattr(s, name) <= 1.0, f"{name} must lie in [0, 1]")
    for name in (
        "hole_film_partial_share",
        "domain_truncation",
        "hetero_core_fraction",
        "hetero_top_fraction",
        "stack_overlap_fraction",
        "stack_thin_length",
    ):
        need(getattr(s, name)[1] <= 1.0, f"{name} must lie in (0, 1]")
    for name in ("domain_bilayer_ratio", "domain_multilayer_ratio"):
        need(getattr(s, name)[1] <= 0.9, f"{name}: a nucleus is at most 0.9 of its domain")
    need(0.0 < s.domain_coverage <= 1.0, "domain_coverage must lie in (0, 1]")
    need(
        s.domain_coverage >= 1.0
        or s.domain_coverage <= 0.99
        or s.domain_nucleation_per_100um2 > 0.0,
        "domain_coverage between 0.99 and 1 needs an absurd nucleation density: use 1 "
        "(coalesced) or give domain_nucleation_per_100um2",
    )
    for name in (
        "domain_nucleation_per_100um2",
        "domain_orientation_spread_deg",
        "stack_twist_spread_deg",
        "residue_film_nm",
        "stack_residue_per_stack",
        "stack_residue_reach",
        "overlayer_thickness_cv",
        "hole_tear_jag",
        "hole_tear_max_layers",
        "crumple_max_layers",
    ):
        need(getattr(s, name) >= 0.0, f"{name} must be >= 0")
    need(s.domain_orientation_spread_deg <= 60.0, "domain_orientation_spread_deg: at most 60")
    need(s.stack_irregularity <= 0.9, "stack_irregularity must lie in [0, 0.9]")
    need(
        0.0 <= s.stack_residue_irregularity <= 0.45,
        "stack_residue_irregularity must lie in [0, 0.45] (a hexagon keeps its six sides)",
    )
    need(
        0.0 <= s.crumple_fill_irregularity <= 0.5,
        "crumple_fill_irregularity must lie in [0, 0.5] (a hexagon keeps its six sides)",
    )
    need(0.0 <= s.crumple_fill_share <= 0.99, "crumple_fill_share must lie in [0, 0.99]")
    need(s.stack_twist_spread_deg <= 30.0, "stack_twist_spread_deg: at most 30")
    need(s.overlayer_thickness_cv <= 0.5, "overlayer_thickness_cv must lie in [0, 0.5]")
    need(1 <= s.overlayer_mottle_octaves <= 6, "overlayer_mottle_octaves must lie in 1..6")
    need(1 <= s.hole_tear_jag_segments <= 32, "hole_tear_jag_segments must lie in 1..32")
    need(s.hole_tear_jag <= 2.0, "hole_tear_jag: at most 2 (of a segment's length)")
    need(
        s.stack_region_um > 0.0 and s.overlayer_mottle_um > 0.0,
        "stack_region_um and overlayer_mottle_um must be > 0",
    )
    need(1 <= s.film_layers_2 <= 2000, "film_layers_2 must lie in 1..2000")
    need(s.overlayer_on_support in (0, 1), "overlayer_on_support must be 0 or 1")
    need(3 <= s.stack_sides[0] and s.stack_sides[1] <= 12, "stack_sides must lie in 3..12")
    need(s.stack_count[1] <= 50, "stack_count: at most 50 stacks a world")
    need(s.stack_terraces[1] <= 12, "stack_terraces: at most 12 steps")
    need(
        s.stack_layers[1] <= 2000 and s.stack_partner_layers[1] <= 2000,
        "stack_layers: at most 2000 layers",
    )
    need(
        s.stack_layers[0] > s.stack_thin_layers[1],
        "stack_layers must exceed stack_thin_layers (the thick part is thicker)",
    )
    need(s.domain_multilayer_layers[0] >= 3, "domain_multilayer_layers must be >= 3")
    need(s.domain_multilayer_layers[1] <= 200, "domain_multilayer_layers: at most 200")
    need(s.crumple_fill_layers[1] <= 200.0, "crumple_fill_layers: at most 200")
    if s.film_phase_2:
        need(
            s.film_phase_2 in PHASES
            and PHASES[s.film_phase_2].unit == "layer"
            and s.film_phase_2 in _INTERLAYER_NM,
            f"film_phase_2 {s.film_phase_2!r} must be a layered phase with a known spacing",
        )
    for name in ("stack_residue_phase", "overlayer_phase"):
        key = getattr(s, name)
        need(key in PHASES and PHASES[key].unit == "nm", f"{name} must be a thickness phase")
    if s.film_extent == "domains":
        m = domain_model(s)
        need(
            m.rate_m2 * m.tile_m**2 <= 2000.0,
            "the domains are too dense for their size: lower domain_nucleation_per_100um2",
        )
    _crumple.validate(s, need)
    # this package has no SiN chips (DESIGN §3.38), so without a window grid the chip fields
    # are inert and not checked
    if s.carrier == "window_grid":
        chip_spec(s)


def extra_phases(s: Any) -> list[str]:
    """The phases this module adds to a world's (beyond the film's, PMMA and hydrocarbon)."""
    out = []
    if s.film_phase_2:
        out.append(s.film_phase_2)
    if s.film_extent == "flakes" and s.stack_residue_per_stack > 0.0:
        out.append(s.stack_residue_phase)
    if s.overlayer_fraction > 0.0:
        out.append(s.overlayer_phase)
    return out


# ---------------------------------------------------------------------------------------------
# convex polygons, many at once
# ---------------------------------------------------------------------------------------------


def clip_convex(
    P: np.ndarray,
    cnt: np.ndarray,
    tag: np.ndarray,
    pn: np.ndarray,
    ph: np.ndarray,
    ptag: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One Sutherland-Hodgman step for many convex polygons at once.

    ``P`` (n, V, 2) vertices (CCW, the first ``cnt`` of each row valid), ``tag`` (n, V) the
    tag of the edge starting at each vertex; each row is clipped by its own half plane
    ``pn . x <= ph`` (``pn`` (n, 2), ``ph`` (n,)), the new edge along the plane tagged
    ``ptag``. Returns (P', cnt', tag') of width V + 1 (a convex polygon cut by a line gains
    at most one vertex); a row left with fewer than 3 vertices has count 0.
    """
    n, V = P.shape[0], P.shape[1]
    k = np.arange(V)
    valid = k[None, :] < cnt[:, None]
    nxt = np.where(k[None, :] + 1 < cnt[:, None], k[None, :] + 1, 0)
    d = pn[:, 0, None] * P[..., 0] + pn[:, 1, None] * P[..., 1] - ph[:, None]
    d2 = np.take_along_axis(d, nxt, axis=1)
    in1, in2 = d <= 0.0, d2 <= 0.0
    ev = valid & in1
    ec = valid & (in1 != in2)
    e = ev.astype(np.int64) + ec.astype(np.int64)
    end = np.cumsum(e, axis=1)
    start = end - e
    Q = np.take_along_axis(P, nxt[..., None], axis=1)
    t = np.where(ec, d / np.where(ec, d - d2, 1.0), 0.0)
    cross = P + t[..., None] * (Q - P)
    out = np.zeros((n, V + 1, 2))
    otag = np.zeros((n, V + 1), dtype=np.int64)
    rr, cc = np.nonzero(ev)
    s0 = start[rr, cc]
    out[rr, s0] = P[rr, cc]
    otag[rr, s0] = tag[rr, cc]
    rr, cc = np.nonzero(ec)
    s1 = start[rr, cc] + ev[rr, cc]
    out[rr, s1] = cross[rr, cc]
    otag[rr, s1] = np.where(in1[rr, cc], ptag[rr], tag[rr, cc])
    c2 = end[:, -1] if V else np.zeros(n, dtype=np.int64)
    return out, np.where(c2 >= 3, c2, 0), otag


def _clip_rows(
    P: np.ndarray,
    cnt: np.ndarray,
    tag: np.ndarray,
    nb_n: np.ndarray,
    nb_h: np.ndarray,
    nb_cnt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clip each row (local coordinates of its domain) by its neighbour planes (``nb_n``
    (D, K, 2), ``nb_h`` (D, K), the first ``nb_cnt`` of each valid, nearest first); the edge
    along neighbour plane k is tagged 6 + k. A plane farther from the centre than the row's
    farthest vertex cuts nothing and is skipped."""
    K = nb_h.shape[1] if nb_h.ndim == 2 else 0
    reach = np.max(np.hypot(P[..., 0], P[..., 1]), axis=1) if P.shape[0] else np.zeros(0)
    for k in range(K):
        sel = np.flatnonzero((nb_cnt > k) & (cnt > 0))
        if sel.size:
            sel = sel[nb_h[sel, k] < reach[sel]]
        if sel.size == 0:
            continue
        P = np.concatenate([P, np.zeros((P.shape[0], 1, 2))], axis=1)
        tag = np.concatenate([tag, np.zeros((tag.shape[0], 1), dtype=np.int64)], axis=1)
        p2, c2, t2 = clip_convex(
            P[sel, :-1],
            cnt[sel],
            tag[sel, :-1],
            nb_n[sel, k],
            nb_h[sel, k],
            np.full(sel.size, 6 + k, dtype=np.int64),
        )
        P[sel], cnt[sel], tag[sel] = p2, c2, t2
        live = np.arange(p2.shape[1])[None, :] < c2[:, None]
        reach[sel] = np.max(np.where(live, np.hypot(p2[..., 0], p2[..., 1]), 0.0), axis=1)
        w = max(int(cnt.max()), 3)
        P, tag = P[:, :w], tag[:, :w]
    return P, cnt, tag


def _padded(P: np.ndarray, cnt: np.ndarray) -> np.ndarray:
    """Rows padded past their count with their last vertex (zero-length edges cover nothing)."""
    V = P.shape[1]
    idx = np.minimum(np.arange(V)[None, :], np.maximum(cnt - 1, 0)[:, None])
    return np.take_along_axis(P, idx[..., None], axis=1)


def _bucket_pairs(
    ax: np.ndarray, ay: np.ndarray, bx: np.ndarray, by: np.ndarray, cell: float
) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs (i, j) of points a_i and b_j in the same or neighbouring buckets of side
    ``cell`` (every pair closer than ``cell`` is among them)."""
    if ax.size == 0 or bx.size == 0:
        z = np.zeros(0, dtype=np.int64)
        return z, z
    ai, aj = np.floor(ax / cell).astype(np.int64), np.floor(ay / cell).astype(np.int64)
    bi, bj = np.floor(bx / cell).astype(np.int64), np.floor(by / cell).astype(np.int64)
    i0 = min(int(ai.min()), int(bi.min())) - 1
    j0 = min(int(aj.min()), int(bj.min())) - 1
    W = max(int(aj.max()), int(bj.max())) - j0 + 2
    kb = (bi - i0) * W + (bj - j0)
    order = np.argsort(kb, kind="stable")
    ks = kb[order]
    ka = (ai - i0) * W + (aj - j0)
    pa, pb = [], []
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            q = ka + ox * W + oy
            lo = np.searchsorted(ks, q, side="left")
            c = np.searchsorted(ks, q, side="right") - lo
            tot = int(c.sum())
            if tot == 0:
                continue
            a = np.repeat(np.arange(ka.size), c)
            pa.append(a)
            pb.append(order[np.arange(tot) - np.repeat(np.cumsum(c) - c, c) + lo[a]])
    if not pa:
        z = np.zeros(0, dtype=np.int64)
        return z, z
    return np.concatenate(pa), np.concatenate(pb)


def _rot60(P: np.ndarray) -> np.ndarray:
    """Polygons (n, V, 2) about the origin turned by 60 degrees."""
    x, y = P[..., 0], P[..., 1]
    return np.stack([_COS60 * x - _SIN60 * y, _SIN60 * x + _COS60 * y], axis=-1)


def _int_log_uniform(u: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Integers in [lo, hi], log-uniform (P(k) ~ log((k + 1) / k)), as the chips' flakes."""
    return np.clip(np.floor(lo * ((hi + 1.0) / lo) ** u), lo, hi).astype(np.int64)


def _int_log_uniform_mean(lo: int, hi: int) -> float:
    """The mean of ``_int_log_uniform`` on [lo, hi]: sum k log((k + 1) / k) / log((hi + 1) / lo)."""
    k = np.arange(int(lo), int(hi) + 1, dtype=np.float64)
    return float(np.sum(k * np.log((k + 1.0) / k)) / math.log((hi + 1.0) / lo))


def _twist_deg(s: Any, u0: np.ndarray, u1: np.ndarray, u2: np.ndarray) -> np.ndarray:
    """Stacking twist (deg, 0-60: a TMD layer is three-fold, so 0, parallel R stacking, and 60,
    antiparallel H stacking, differ): a share ``stack_twist_aligned_fraction`` within
    ``stack_twist_spread_deg`` of parallel or, ``stack_twist_antiparallel_fraction`` of those,
    of antiparallel; the rest anywhere in [0, 60)."""
    anti = u1 >= 1.0 - s.stack_twist_antiparallel_fraction
    dev = s.stack_twist_spread_deg * np.abs(2.0 * u2 - 1.0)
    near = np.where(anti, 60.0 - dev, dev)
    return np.where(u0 < s.stack_twist_aligned_fraction, near, 60.0 * u2)


# ---------------------------------------------------------------------------------------------
# CVD domains: the model (a function of the spec)
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DomainModel:
    """What a spec's domains are, in metres: density, coverage, mean area, the largest
    circumradius of a domain's own polygon and of a drawn one (a coalesced film's grown
    cells), the tiles they are drawn on, and the mean amounts the mean regime takes."""

    rate_m2: float
    coverage: float
    coalesced: bool
    mean_area_m2: float
    mean_size_m: float
    cell_in: float
    r_hi: float
    r_draw: float
    tile_m: float
    mean_ratio2_bi: float
    mean_ratio2_ml: float
    mean_layers_ml: float
    mean_frac2_core: float
    mean_frac2_top: float


def _mean_lu(lo: float, hi: float) -> float:
    return lo if hi <= lo else (hi - lo) / math.log(hi / lo)


def _mean_lu2(lo: float, hi: float) -> float:
    return lo * lo if hi <= lo else (hi * hi - lo * lo) / (2.0 * math.log(hi / lo))


def _mean_u2(lo: float, hi: float) -> float:
    return lo * lo if hi <= lo else (hi**3 - lo**3) / (3.0 * (hi - lo))


def domain_model(s: Any) -> DomainModel:
    """The domains of a spec: density from coverage (a Boolean model's 1 - exp(-N <A>)) or
    given, mean polygon area (sqrt(3) L^2 (3 - tau^2) / 12 for edge L, truncation tau)."""
    lo, hi = (v * _UM for v in s.domain_size_um)
    t2 = s.domain_truncated_fraction * _mean_u2(*s.domain_truncation)
    area = _SQRT3 / 12.0 * (3.0 - t2) * _mean_lu2(lo, hi)
    coalesced = s.domain_coverage >= 1.0
    if s.domain_nucleation_per_100um2 > 0.0:
        rate = s.domain_nucleation_per_100um2 * _PER_100UM2
        # a pinned density whose domains cover the film many times over has coalesced
        coalesced = coalesced or rate * area >= _COALESCED_NA
    elif coalesced:
        rate = 1.0 / area
    else:
        rate = -math.log(1.0 - s.domain_coverage) / area
    cover = 1.0 if coalesced else 1.0 - math.exp(-rate * area)
    cell_in = _CELL_SPACINGS / math.sqrt(rate) if coalesced else 0.0
    r_hi = hi / _SQRT3
    r_draw = max(r_hi, cell_in * 2.0 / _SQRT3)
    lo_m, hi_m = s.domain_multilayer_layers
    return DomainModel(
        rate_m2=rate,
        coverage=cover,
        coalesced=coalesced,
        mean_area_m2=area,
        mean_size_m=_mean_lu(lo, hi),
        cell_in=cell_in,
        r_hi=r_hi,
        r_draw=r_draw,
        tile_m=max(r_draw, math.sqrt(8.0 / rate)),
        mean_ratio2_bi=_mean_u2(*s.domain_bilayer_ratio),
        mean_ratio2_ml=_mean_u2(*s.domain_multilayer_ratio),
        mean_layers_ml=_int_log_uniform_mean(int(lo_m), int(hi_m)),
        mean_frac2_core=_mean_u2(*s.hetero_core_fraction),
        mean_frac2_top=_mean_u2(*s.hetero_top_fraction),
    )


def domains_drawn(dm: DomainModel, pixel_m: float) -> bool:
    """Whether a view of this pixel size draws the domains one by one (else their means): a
    function of the pixel size alone, so a view's rotation, offset and size never switch it."""
    return dm.mean_size_m / pixel_m >= RESOLVE_PX and dm.rate_m2 * pixel_m**2 <= _DOMAINS_PER_PX


# ---------------------------------------------------------------------------------------------
# exfoliated and dry-stamped stacks (a few per world: built once)
# ---------------------------------------------------------------------------------------------


@dataclass
class Stack:
    """One exfoliated stack: its polygon, its terraces (polygons and layer counts), and the
    partner flake of a heterostack, with their hashes and label attributes."""

    h: int
    iid: int
    centre: tuple[float, float]
    poly: np.ndarray
    regions: list[np.ndarray]
    region_layers: list[int]
    region_kind: list[str]
    attrs: dict[str, Any]
    bubble_free: bool
    partner: np.ndarray | None = None
    partner_layers: int = 0
    partner_iid: int = 0
    overlap: np.ndarray | None = None
    hetero_attrs: dict[str, Any] = field(default_factory=dict)
    residue: list[tuple[np.ndarray, float, int]] = field(default_factory=list)


def _cell_boxes(world: Any) -> np.ndarray:
    """Open boxes (x0, y0, x1, y1) of a world's valid cells (squares, windows)."""
    c = world._carrier
    if hasattr(c, "cell_boxes"):
        return c.cell_boxes()
    r = c.r_out
    i0, j0, i1, j1 = c.cell_range((-r, -r, r, r))
    ii, jj = np.meshgrid(
        np.arange(i0, i1 + 1, dtype=np.int64), np.arange(j0, j1 + 1, dtype=np.int64)
    )
    ii, jj = ii.ravel(), jj.ravel()
    ok = c.cell_valid(ii, jj)
    return np.stack(c.open_box(ii[ok], jj[ok]), axis=1).astype(np.float64)


def _flake_poly(
    s: Any, cx: float, cy: float, size: float, theta: float, h: int, m: int
) -> np.ndarray:
    """A convex flake of ``m`` edges round (cx, cy): a share ``stack_edge_snap`` of its
    edges along the lattice's 60-degree directions from ``theta``, the rest scattered by
    ``stack_edge_jitter`` of an even step; offsets (1 - ``stack_irregularity``) to 1 of half
    its size (three uniforms an edge, hashed from ``h``)."""
    u = uniform_cols(np.array([h ^ 0x5A1D], dtype=np.uint64), 36)[0]
    half = 0.5 * size
    planes = _box_planes(cx - size, cy - size, cx + size, cy + size)
    for k in range(m):
        a = theta + 2.0 * math.pi * (k + s.stack_edge_jitter * (u[3 * k] - 0.5)) / m
        if u[3 * k + 1] < s.stack_edge_snap:
            a = theta + (math.pi / 3.0) * round((a - theta) / (math.pi / 3.0))
        hk = half * ((1.0 - s.stack_irregularity) + s.stack_irregularity * u[3 * k + 2])
        n = (math.cos(a), math.sin(a))
        planes.append(_Plane(n[0], n[1], hk + n[0] * cx + n[1] * cy))
    return _verts(_convex(planes))


def _clip_by_poly(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The intersection of two CCW convex polygons (vertices (m, 2)), maybe empty."""
    poly = [(float(x), float(y), 0) for x, y in a]
    nb = len(b)
    for k in range(nb):
        p, q = b[k], b[(k + 1) % nb]
        e = q - p
        ln = math.hypot(float(e[0]), float(e[1]))
        if ln <= 0.0:
            continue
        n = (float(e[1]) / ln, -float(e[0]) / ln)  # outward normal of a CCW edge
        poly = _clip_poly(poly, _Plane(n[0], n[1], n[0] * float(p[0]) + n[1] * float(p[1])), 1)
        if len(poly) < 3:
            return np.zeros((0, 2))
    return _verts(poly)


def _half(poly: np.ndarray, n: tuple[float, float], c: float, keep_below: bool) -> np.ndarray:
    """The part of a convex polygon with n . x <= c (or >= c)."""
    pl = _Plane(n[0], n[1], c) if keep_below else _Plane(-n[0], -n[1], -c)
    out = _clip_poly([(float(x), float(y), 0) for x, y in poly], pl, 1)
    return _verts(out) if len(out) >= 3 else np.zeros((0, 2))


def build_stacks(world: Any) -> list[Stack]:
    """The world's stacks (``film_extent`` "flakes"): hashed from its seed, placed on its
    cells within ``stack_region_um`` of the centre (by area), as described in the module
    docstring. A pure function of the spec and the seed."""
    s = world.spec
    key = world.key("stack")
    u0 = uniform_cols(hash_ints(key, np.array([0])), 1)[0]
    lo, hi = s.stack_count
    count = int(lo + min(int(u0[0] * (hi - lo + 1)), hi - lo))
    boxes = _cell_boxes(world)
    if boxes.shape[0] == 0 or count == 0:
        return []
    mid = 0.5 * (boxes[:, :2] + boxes[:, 2:])
    region = s.stack_region_um * _UM
    near = np.hypot(mid[:, 0], mid[:, 1]) <= region + 0.5 * np.hypot(
        boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    )
    if np.any(near):
        boxes = boxes[near]
    # each cell's part within the region's square round the centre (a large window's middle)
    clipped = np.stack(
        [
            np.maximum(boxes[:, 0], -region),
            np.maximum(boxes[:, 1], -region),
            np.minimum(boxes[:, 2], region),
            np.minimum(boxes[:, 3], region),
        ],
        axis=1,
    )
    inside = (clipped[:, 2] > clipped[:, 0]) & (clipped[:, 3] > clipped[:, 1])
    if np.any(inside):
        boxes = clipped[inside]
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    cdf = np.cumsum(area) / area.sum()
    # a window grid's perforation blocks, nearest the centre first (stacks aimed at holes)
    blocks = np.zeros((0, 4))
    if s.carrier == "window_grid" and s.stack_hole_fraction > 0.0:
        regs = [lat.block_extent for lat in world._carrier.chip.lattices
                if lat.hex_half != 1 and lat.role == "block"]  # fmt: skip
        if regs:
            blocks = np.array(regs, dtype=np.float64)
            bc = 0.5 * (blocks[:, :2] + blocks[:, 2:])
            dist = np.hypot(bc[:, 0], bc[:, 1])
            inner = dist <= max(region, float(dist.min()))
            blocks = blocks[inner]
    lay2 = s.stack_partner_layers
    out: list[Stack] = []
    for k in range(count):
        hk = int(hash_ints(key, np.array([1]), np.array([k]))[0])
        u = uniform_cols(np.array([hk], dtype=np.uint64), 36)[0]
        if blocks.shape[0] and u[35] < s.stack_hole_fraction:
            b = blocks[min(int(u[0] * blocks.shape[0]), blocks.shape[0] - 1)]
        else:
            b = boxes[min(int(np.searchsorted(cdf, u[0])), boxes.shape[0] - 1)]
        cx = float(b[0] + (b[2] - b[0]) * u[1])
        cy = float(b[1] + (b[3] - b[1]) * u[2])
        size = float(log_uniform(u[3], *s.stack_size_um)) * _UM
        theta = float(u[4]) * math.pi / 3.0
        slo, shi = s.stack_sides
        m = int(slo + min(int(u[5] * (shi - slo + 1)), shi - slo))
        poly = _flake_poly(s, cx, cy, size, theta, hk, m)
        if poly.shape[0] < 3:
            continue
        # the staircase: thin end, then terraces up to the thickest part
        psi = float(u[6]) * 2.0 * math.pi
        if u[7] < s.stack_edge_snap:
            psi = theta + (math.pi / 3.0) * round((psi - theta) / (math.pi / 3.0))
        nv = (math.cos(psi), math.sin(psi))
        proj = poly @ np.array(nv)
        t0, t1 = float(proj.min()), float(proj.max())
        span = t1 - t0
        thin = bool(u[8] < s.stack_thin_fraction)
        tlo, thi = s.stack_thin_length
        c0 = t0 + (tlo + (thi - tlo) * float(u[9])) * span if thin else t0
        klo, khi = s.stack_terraces
        nk = int(klo + min(int(u[10] * (khi - klo + 1)), khi - klo))
        cuts = np.sort(c0 + (t1 - c0) * u[11 : 11 + nk - 1]) if nk > 1 else np.zeros(0)
        n_thin = int(_int_log_uniform(np.array([u[24]]), *s.stack_thin_layers)[0])
        n_max = int(_int_log_uniform(np.array([u[25]]), *s.stack_layers)[0])
        n_max = max(n_max, n_thin + nk)
        steps = [
            max(n_thin + j, round(n_thin * (n_max / n_thin) ** (j / nk))) for j in range(1, nk + 1)
        ]
        for j in range(1, nk):
            steps[j] = max(steps[j], steps[j - 1] + 1)
        steps[-1] = max(n_max, steps[-1])
        edges = [c0, *cuts.tolist(), t1 + span]
        regions, layers, kinds = [], [], []
        if thin:
            r0 = _half(poly, nv, c0, True)
            if r0.shape[0] >= 3:
                regions.append(r0)
                layers.append(n_thin)
                kinds.append("thin")
        for j in range(nk):
            part = _half(poly, nv, edges[j], False)
            if part.shape[0] >= 3:
                part = _half(part, nv, edges[j + 1], True)
            if part.shape[0] >= 3:
                regions.append(part)
                layers.append(steps[j])
                kinds.append("terrace")
        iid = instance_id(key, 2, k)
        attrs = {
            "kind": "exfoliated",
            "phase": s.film_phase,
            "layers": int(max(layers or [0])),
            "layers_min": int(min(layers or [0])),
            "terraces": nk,
            "thin_end": int(thin),
            "size_um": size / _UM,
            "area_um2": abs(float(_shoelace(poly))) / _UM**2,
        }
        st = Stack(
            hk,
            iid,
            (cx, cy),
            poly,
            regions,
            layers,
            kinds,
            attrs,
            bool(u[26] < s.stack_bubble_free_fraction),
        )
        if s.film_phase_2:
            # the partner flake of the second phase, over the first's thin end (or its middle)
            host = regions[0] if regions else poly
            hc = host.mean(axis=0)
            ps = float(log_uniform(u[27], *s.stack_partner_size_um)) * _UM
            tw = float(_twist_deg(s, np.array([u[28]]), np.array([u[29]]), np.array([u[30]]))[0])
            olo, ohi = s.stack_overlap_fraction
            ov = olo + (ohi - olo) * float(u[31])
            rh = math.sqrt(abs(float(_shoelace(host))) / math.pi)
            d = (1.0 - ov) * (rh + 0.5 * ps)
            phi = float(u[32]) * 2.0 * math.pi
            pc = (float(hc[0]) + d * math.cos(phi), float(hc[1]) + d * math.sin(phi))
            partner = _flake_poly(s, pc[0], pc[1], ps, theta + math.radians(tw), hk ^ 0x9A57, m)
            if partner.shape[0] >= 3:
                st.partner = partner
                st.partner_layers = int(_int_log_uniform(np.array([u[33]]), *lay2)[0])
                st.partner_iid = instance_id(key, 3, k)
                ovl = _clip_by_poly(partner, poly)
                if ovl.shape[0] >= 3:
                    st.overlap = ovl
                st.hetero_attrs = {
                    "phases": f"{s.film_phase}/{s.film_phase_2}",
                    "mode": "stacked",
                    "twist_deg": tw,
                    "layers_2": st.partner_layers,
                    "layers": (layers[0] if layers else 0) + st.partner_layers,
                    "overlap_fraction": (
                        abs(float(_shoelace(ovl))) / abs(float(_shoelace(partner)))
                        if ovl.shape[0] >= 3
                        else 0.0
                    ),
                }
        # tape residue on and round the stack
        nres = int(poisson_counts(np.array([u[34]]), s.stack_residue_per_stack)[0])
        irr = s.stack_residue_irregularity
        for q in range(nres):
            hq = _child_hash(np.array([hk ^ 0x2E5], dtype=np.uint64), np.array([q]))
            uq = uniform_cols(hq, 11)[0]
            rad = 0.5 * s.stack_residue_reach * size * math.sqrt(float(uq[0]))
            ang = 2.0 * math.pi * float(uq[1])
            rx, ry = cx + rad * math.cos(ang), cy + rad * math.sin(ang)
            rs = float(log_uniform(uq[2], *s.stack_residue_size_um)) * _UM
            hkq = (0.5 * rs * ((1.0 - irr) + irr * uq[3:9]))[None, :]
            v = _hexagons(np.array([rx]), np.array([ry]), np.array([uq[9] * math.pi / 3.0]), hkq)[0]
            nm = float(log_uniform(uq[10], *s.stack_residue_nm))
            st.residue.append((v, nm, int(instance_ids(hq)[0])))
        out.append(st)
    return out


# ---------------------------------------------------------------------------------------------
# torn holes: their shapes
# ---------------------------------------------------------------------------------------------


def _arc_count(r_px: float) -> int:
    """Vertices round a hole of ``r_px`` pixels whose chords stay within a quarter pixel of
    its rim (24 to 256)."""
    if r_px <= 1.0:
        return 24
    return int(min(max(math.ceil(2.0 * math.pi / math.acos(1.0 - 0.25 / r_px)), 24), 256))


def _chord_alpha(share: np.ndarray) -> np.ndarray:
    """Half the angle a chord cutting ``share`` of a disc's area off subtends at its centre:
    the segment's area r^2 (alpha - sin alpha cos alpha) is share pi r^2."""
    lo, hi = np.zeros(share.size), np.full(share.size, math.pi)
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        f = (mid - np.sin(mid) * np.cos(mid)) / math.pi
        big = f > share
        hi = np.where(big, mid, hi)
        lo = np.where(big, lo, mid)
    return 0.5 * (lo + hi)


def _disc_polys(cx: np.ndarray, cy: np.ndarray, r: np.ndarray, m: int) -> np.ndarray:
    """Discs as polygons of ``m`` vertices with their area pi r^2 (n, m, 2)."""
    t = np.arange(m) * (2.0 * math.pi / m)
    rv = r * math.sqrt((2.0 * math.pi / m) / math.sin(2.0 * math.pi / m))
    return np.stack(
        [cx[:, None] + rv[:, None] * np.cos(t), cy[:, None] + rv[:, None] * np.sin(t)], axis=-1
    )


def _segment_shapes(
    cx: np.ndarray,
    cy: np.ndarray,
    r: np.ndarray,
    alpha: np.ndarray,
    psi: np.ndarray,
    off: np.ndarray,
    m: int,
) -> tuple[np.ndarray, np.ndarray]:
    """The part of each disc beyond a chord (half angle ``alpha`` round direction ``psi``),
    the chord's ``off.shape[1]`` inner points moved ``off`` (m) along psi, clipped to stay
    inside the disc's segment: (polygons (n, m + 1 + k, 2) -- the arc CCW, then the chord
    back --, the chord polylines (n, k + 2, 2) from the arc's end to its start)."""
    k = off.shape[1]
    s = np.linspace(-1.0, 1.0, m + 1)[None, :]
    ang = psi[:, None] + alpha[:, None] * s
    arc = np.stack(
        [cx[:, None] + r[:, None] * np.cos(ang), cy[:, None] + r[:, None] * np.sin(ang)], -1
    )
    nx, ny = np.cos(psi), np.sin(psi)
    p1, p0 = arc[:, -1], arc[:, 0]  # the chord runs from the arc's end back to its start
    t = (np.arange(1, k + 1) / (k + 1))[None, :]
    base = p1[:, None, :] + t[..., None] * (p0 - p1)[:, None, :]
    d0 = r * np.cos(alpha)
    half = r * np.sin(alpha)
    pos = (2.0 * t - 1.0) * half[:, None]  # signed position along the chord from its middle
    rim = np.sqrt(np.maximum(r[:, None] ** 2 - pos**2, 0.0))
    o = np.clip(off, -0.9 * (rim + d0[:, None]), 0.9 * (rim - d0[:, None]))
    inner = base + o[..., None] * np.stack([nx, ny], -1)[:, None, :]
    poly = np.concatenate([arc, inner], axis=1) if k else arc
    chord = np.concatenate([p1[:, None], inner, p0[:, None]], axis=1)
    return poly, chord


def _pad_to(P: np.ndarray, V: int) -> np.ndarray:
    """Polygons (n, v, 2) padded to V vertices with their last (zero-length edges)."""
    if P.shape[1] >= V:
        return P
    return np.concatenate([P, np.repeat(P[:, -1:], V - P.shape[1], axis=1)], axis=1)


def _polyline_len(v: np.ndarray) -> float:
    return float(np.sum(np.hypot(*np.diff(v, axis=0).T)))


# ---------------------------------------------------------------------------------------------
# one render
# ---------------------------------------------------------------------------------------------


class Morph:
    """The morphologies of one view (``films_on_grid._Render`` runs it after the square-level
    damage and before the tile features): the film's coverage, the amounts it adds, its
    instances, and the point tests the film-borne features use."""

    def __init__(self, r: Any) -> None:
        self.r = r
        self.s = r.s
        self.w = r.w
        n = r.npix
        self.n = n
        #: features and labels are masked by this (film presence), None: by nothing more
        self.mask: np.ndarray | None = None
        #: the first phase's base layers' share (None: 1), its extra layers (None: none)
        self.base1: np.ndarray | None = None
        self.extra1: np.ndarray | None = None
        #: sheets (adsorbate) of the base film (None: base1 or 1) and of the second film
        self.sheet1: np.ndarray | None = None
        self.sheet2: np.ndarray | None = None
        #: layers of the second phase (area-averaged), and residue patches (nm)
        self.film2: np.ndarray | None = None
        self.residue: np.ndarray | None = None
        #: the mean regime of the domains: the film's mean coverage (the mask's expectation)
        self.cover_mean: np.ndarray | None = None
        #: hole tears of one film only (the first's also in the world's removal)
        self.rem1: np.ndarray | None = None
        self.rem2: np.ndarray | None = None
        #: where the second film lies (its coverage, area-averaged), None: nowhere
        self.cover2: np.ndarray | None = None
        self.incell = (r.cell_px.ravel() >= 0).astype(np.float64)
        self.dm = domain_model(self.s) if self.s.film_extent == "domains" else None
        self.regime = ""
        self._dcache: tuple[np.ndarray, ...] | None = None
        #: instance id -> its own material (pixels, weights) -> {phase: amounts}, evaluated
        #: once the keep maps exist (``attach_own``), and the in-frame reference it needs to be
        #: seen at all ("bare": support without film; "first": the first film without the
        #: second; None: always there)
        self.own_fns: dict[int, Callable[[np.ndarray, np.ndarray], dict[str, np.ndarray]]] = {}
        self.own_need: dict[int, str] = {}
        #: per film instance of the flakes: (thinnest, thickest) layers of its stacks
        self.film_layers: dict[int, tuple[int, int]] = {}
        self.coat: np.ndarray | None = None
        self._keep2: np.ndarray | None = None
        self._k: dict[str, np.ndarray] = {}
        #: what flap folds take from the film (``films_on_grid._Render._fold_build``): their
        #: vacated strips' layers (None: none) and their vacated lines (the batch's first
        #: line, which of its lines); then, per phase, what they took on each pixel
        self._vac_area: np.ndarray | None = None
        self._vac_lines: list[tuple[int, np.ndarray]] = []
        self._took: dict[str, np.ndarray] = {}
        #: the openings' held labels (first, end) and the film they removed (``opened``)
        self._open: tuple[int, int, np.ndarray] | None = None

    def release(self) -> None:
        """Let go of this view's state once its map is made (the render's ``release``): the
        own-material functions in ``own_fns`` read it back, a reference cycle that would
        keep its per-pixel arrays until a collection."""
        self.__dict__.clear()

    # --- the steps -------------------------------------------------------------------------

    def run(self) -> None:
        s = self.s
        if s.film_extent == "domains":
            self._domains()
        elif s.film_extent == "flakes":
            self._stacks()
        if s.film_phase_2 and (
            s.film_extent == "continuous"
            or (s.film_extent == "domains" and s.hetero_mode == "stacked")
        ):
            self._stacked_film()
        two = bool(s.film_phase_2) and s.hole_film2_coupling < 1.0
        if s.hole_film_intact_fraction < 1.0 or (two and s.hole_film2_intact_fraction < 1.0):
            self._hole_tears()
        if s.crumple_open_fraction > 0.0:  # openings in the film over whole holes
            _crumple.openings(self)

    @property
    def custom(self) -> bool:
        """Whether the film's amounts need this module's composition (else the world's own)."""
        return self.base1 is not None or self.extra1 is not None or self.sheet2 is not None

    def keep2(self, keep0: np.ndarray) -> np.ndarray:
        """Where the second film may be: the first's keep map less the holes only the first
        lost, and less those only the second lost."""
        if self._keep2 is None:
            if self.rem1 is None and self.rem2 is None:
                self._keep2 = keep0
            else:
                r = self.r
                rem = r.removal - (self.rem1 if self.rem1 is not None else 0.0)
                if self.rem2 is not None:
                    rem = rem + self.rem2
                k2 = r.film_ok * np.clip(1.0 - rem, 0.0, 1.0)
                self._keep2 = k2 * r.d_out.ravel()
        return self._keep2

    def film1(
        self, lay: float, keep0: np.ndarray, keep: np.ndarray, rest: np.ndarray
    ) -> np.ndarray:
        """The first phase's layers: its base, the world's own features (``rest``, masked by
        film presence) and the extra layers of domains' nuclei and stacks' terraces."""
        base = 1.0 if self.base1 is None else self.base1
        out = lay * base * keep0 + rest * keep
        if self.extra1 is not None:
            out = out + self.extra1 * keep0
        return out

    def sheets(self, lay: float, keep0: np.ndarray, keep: np.ndarray, film_area: np.ndarray) -> Any:
        sheet = (
            self.sheet1 if self.sheet1 is not None else (1.0 if self.base1 is None else self.base1)
        )
        out = sheet * keep0 + (film_area / lay) * keep
        if self.sheet2 is not None:
            out = out + self.sheet2 * self.keep2(keep0)
        return out

    def film_share(self) -> Any:
        """The share of a pixel the film covers beyond the keep map (the mean regime's
        coverage, which its keep map does not hold): what a film-wide amount is scaled by."""
        if self.mask is None and self.cover_mean is not None:
            return self.cover_mean
        return 1.0

    def crumple_share(self, arr: np.ndarray) -> np.ndarray:
        """A crumple network's mean mass (``films_on_grid``'s mean regime) where the film may
        crumple: thin enough (``crumple_max_layers``), and on the film's mean coverage."""
        out = arr * self.film_share()
        thin = self.thin_share(self.s.crumple_max_layers)
        return out * thin if thin is not None else out

    def add_amounts(
        self, amounts: dict[str, np.ndarray], keep0: np.ndarray, keep: np.ndarray
    ) -> None:
        """The second phase, residue, coats: added to the world's amounts (flat in, float32
        of the view's shape out, all-zero arrays left out); then each instance's own
        material (``attach_own``, within these amounts)."""
        r, s = self.r, self.s
        shape = r.shape
        share = self.film_share()

        def add(key: str, arr: np.ndarray) -> None:
            if not np.any(arr):
                return
            a = np.maximum(arr, 0.0).reshape(shape).astype(np.float32)
            amounts[key] = amounts[key] + a if key in amounts else a

        k2 = self.keep2(keep0)
        if self.film2 is not None:
            add(s.film_phase_2, self.film2 * k2)
        if self.residue is not None:
            add(s.stack_residue_phase, self.residue * r.d_out.ravel())
        if s.residue_film_nm > 0.0:
            add("PMMA", s.residue_film_nm * keep * share)
        if s.overlayer_fraction > 0.0:
            coat = self._overlayer()
            if coat is not None:
                if s.overlayer_on_support:
                    sup = np.clip(r.sup_cov * (1.0 - r.broken_cov), 0.0, 1.0)
                    film = np.clip(keep * share, 0.0, 1.0)
                    cover = 1.0 - (1.0 - film) * (1.0 - sup)
                else:
                    cover = keep * share
                self.coat = coat * r.d_out.ravel()
                add(s.overlayer_phase, self.coat * cover)
        self.attach_own(keep0, keep, amounts)

    # --- own contrast ----------------------------------------------------------------------

    def opened(self, first: int, removed: np.ndarray) -> None:
        """``_crumple.openings`` held its labels from ``first`` on and removed ``removed``
        (coverage a pixel) of the film."""
        self._open = (first, len(self.r.deferred), removed)

    def cut_openings(self) -> None:
        """Each opening's label where it opened film: on the pixels the film held before the
        openings (the keep map less their removal). An opening is drawn where the film is at
        its centre (``_crumple.openings``), but a free tear drawn after it, or a domain's or a
        flake's edge, may have taken the film under part or all of it."""
        if self._open is None:
            return
        first, end, removed = self._open
        r = self.r
        before = r.film_ok * np.clip(1.0 - (r.removal - removed), 0.0, 1.0) * r.d_out.ravel()
        if self.mask is not None:
            before = before * self.mask
        live = before > 1e-9
        d = r.deferred
        for j in range(first, end):
            item = d[j]
            d[j] = (*item[:5], np.where(live[item[4]], item[5], 0.0), *item[6:])

    def vacates(self, pix: np.ndarray, layers: np.ndarray) -> None:
        """A flap fold's vacated strip takes ``layers`` of film on ``pix`` (as its negative
        ``film_area``, masked by the film)."""
        if self._vac_area is None:
            self._vac_area = np.zeros(self.n)
        self._vac_area[pix] += layers

    def vacating_lines(self, first: int, which: np.ndarray) -> None:
        """Thin flap folds' lines from global line ``first`` on: ``which`` of them are the
        vacated strips' (negative) lines."""
        self._vac_lines.append((first, np.asarray(which, dtype=bool)))

    def vacated(
        self,
        keep: np.ndarray,
        flat: np.ndarray,
        mass: np.ndarray,
        li: np.ndarray,
        masked: np.ndarray,
    ) -> None:
        """What the flap folds took on each pixel (``_compose``'s ``keep`` and line deposit:
        their strips' film as it was masked, their negative lines' as deposited): the film's
        layers and, at ``adsorbate_nm_per_sheet`` a sheet, its adsorbate. A fold lays the
        film of its vacated strip over the next one: every instance there loses its share of
        what the fold took (``_as_held``)."""
        took = None if self._vac_area is None else self._vac_area * keep
        if self._vac_lines and flat.size:
            sel = np.zeros(int(self.r.n_lines), dtype=bool)
            for first, which in self._vac_lines:
                sel[first : first + which.size] = which
            q = np.flatnonzero(sel[li])
            if q.size:
                f = flat[q]
                amt = -mass[q] * np.where(masked[li[q]], keep[f], 1.0)
                lines = np.bincount(f, amt, minlength=self.n)
                took = lines if took is None else took + lines
        if took is None or not np.any(took > 0.0):
            return
        s = self.s
        self._took = {s.film_phase: took}
        if s.adsorbate_nm_per_sheet > 0.0:
            self._took["hydrocarbon"] = took * (s.adsorbate_nm_per_sheet / float(self.w.layers))

    def attach_own(
        self, keep0: np.ndarray, keep: np.ndarray, amounts: dict[str, np.ndarray] | None = None
    ) -> None:
        """Every held instance with an own-material function gets ``Instance.own``. One whose
        counterpart is nowhere in the frame (a domain where the film covers every open pixel,
        a heterostack where the first film is nowhere alone) adds nothing an observer could
        tell from a per-frame normalised image: its ``own`` is zero (invisible). Given the
        view's ``amounts``, each own is as the view holds it (``_as_held``)."""
        if not self.own_fns:
            return
        r = self.r
        k2 = self.keep2(keep0)
        self._k = {"k0": keep0, "k": keep, "k2": k2}
        inc = (r.cell_px.ravel() >= 0) & (r.open_flat > 0.5)
        film = keep * self.film_share()
        two = np.clip(self.cover2, 0.0, 1.0) * k2 if self.cover2 is not None else 0.0
        seen = {
            "bare": bool(np.any(inc & (film < 0.5))),
            "first": bool(np.any(inc & (film > 0.5) & (two < 0.5))),
        }
        d = r.deferred
        for q, item in enumerate(d):
            fn = self.own_fns.get(item[0])
            if fn is None:
                continue
            pix = np.asarray(item[4], dtype=np.int64)
            w = np.abs(np.asarray(item[5], dtype=np.float64))
            own = {k: np.asarray(v, dtype=np.float64) for k, v in fn(pix, w).items()}
            need = self.own_need.get(item[0])
            if need is not None and not seen[need]:
                own = {k: np.zeros(pix.size) for k in own}
            if amounts is not None:
                own = self._as_held(own, pix, amounts)
            d[q] = (*item[:7], own)

    def _as_held(
        self, own: dict[str, np.ndarray], pix: np.ndarray, amounts: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """An instance's own material as the view holds it. Where flap folds took film
        (``vacated``) they took a share of all the film on the pixel, so the instance keeps
        that share of its own: times what is left over what was there (the map's amount over
        it plus what the folds took). An own function holds no more than its instance put
        there, so what it keeps is within the map. A phase the map lacks is left out where
        the instance owns none of it (its film gone from the view: a torn second film, a
        domain over a torn hole). ``_GUARD_OWN``, a last guard, cuts each phase to the map
        and leaves out the rest of a phase the map lacks; off, the contract tests see what
        the functions give."""
        out: dict[str, np.ndarray] = {}
        for k, v in own.items():
            a = amounts.get(k)
            if a is None:
                if not _GUARD_OWN and np.any(v):
                    out[k] = v
                continue
            held = a.ravel()[pix].astype(np.float64)
            took = self._took.get(k)
            if took is not None:
                t = took[pix]
                v = v * np.divide(held, held + t, out=np.ones(pix.size), where=t > 0.0)
            out[k] = np.minimum(v, held) if _GUARD_OWN else v
        return out

    def _sheet_own(
        self, phase: str, layers: float, keep: str, sheets: float = 0.0, pmma: bool = False
    ) -> Callable:
        """An own-material function: ``layers`` of ``phase`` over the instance's weights times
        a keep map, with the adsorbate of the ``sheets`` it adds and, for a region of the
        film itself (``pmma``), the PMMA residue film over it."""
        s = self.s
        ads, pm = s.adsorbate_nm_per_sheet * sheets, s.residue_film_nm if pmma else 0.0

        def fn(pix: np.ndarray, w: np.ndarray) -> dict[str, np.ndarray]:
            a = w * self._k[keep][pix]
            out = {phase: layers * a}
            if ads > 0.0:
                out["hydrocarbon"] = ads * a
            if pm > 0.0:
                out["PMMA"] = pm * a * (self.film_share() if self.mask is None else 1.0)
            return out

        return fn

    # --- polygons ----------------------------------------------------------------------------

    def _deposit(
        self,
        verts: np.ndarray,
        area: np.ndarray,
        extent: np.ndarray,
        amount: np.ndarray,
        ids: np.ndarray,
        parents: np.ndarray,
        meta: Any,
        target: np.ndarray,
        film_borne: bool,
    ) -> None:
        """``_RenderBase._area_objects`` (exact from RESOLVE_PX, boxes of their area below,
        labelled), with resolved polygons up to ``_VEC_GROUP_PX`` across covered in
        vectorised groups of similar size: domains are many and tens of pixels across."""
        r = self.r
        ext_px = extent / r.p
        small = np.flatnonzero(ext_px < RESOLVE_PX)
        if small.size:
            r._area_objects(
                verts[small],
                area[small],
                extent[small],
                amount[small],
                ids[small],
                parents[small],
                lambda k: meta(int(small[k])),
                target,
                film_borne,
            )
        lo = RESOLVE_PX
        while lo < _VEC_GROUP_PX:
            grp = np.flatnonzero((ext_px >= lo) & (ext_px < 2.0 * lo))
            side = 2.0 * lo + 2.0
            step = max(1, int(4.0e6 // (side * side)))
            for a in range(0, grp.size, step):
                part = grp[a : a + step]
                flat, cov, valid = _polys_coverage(r.g, [verts[k] for k in part])
                raster.accumulate(target, flat[valid], (cov * amount[part][:, None])[valid])
                for q in np.flatnonzero(valid.any(axis=1)):
                    k = int(part[q])
                    v = valid[q]
                    r._defer_meta(
                        int(ids[k]), int(parents[k]), meta, k, flat[q][v], cov[q][v], film_borne
                    )
            lo *= 2.0
        for k in np.flatnonzero(ext_px >= _VEC_GROUP_PX):
            pix, cov = self._cover_one(verts[k])
            if pix.size == 0:
                continue
            target[pix] += amount[k] * cov
            r._defer_meta(int(ids[k]), int(parents[k]), meta, int(k), pix, cov, film_borne)

    def _pairs(
        self, verts: np.ndarray, area: np.ndarray, extent: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Coverage of many polygons as (pixel, coverage, polygon) pairs: exact from
        RESOLVE_PX across, below as view-aligned boxes of their own area (whole in their
        pixel under half a pixel), as ``_deposit`` covers them."""
        r = self.r
        ext_px = extent / r.p
        P, C, O = [], [], []
        small = np.flatnonzero(ext_px < RESOLVE_PX)
        if small.size:
            cxy = _centroids(verts[small])
            side = np.sqrt(np.abs(area[small]))
            tiny = side < 0.5 * r.p
            for part in (np.flatnonzero(tiny), np.flatnonzero(~tiny)):
                if part.size == 0:
                    continue
                win = _point_windows if tiny[part[0]] else _box_windows
                flat, cov, valid = win(r.g, cxy[part, 0], cxy[part, 1], side[part])
                valid = valid & (cov > 0.0)
                P.append(flat[valid])
                C.append(cov[valid])
                O.append(np.repeat(small[part], valid.sum(axis=1)))
        lo = RESOLVE_PX
        while lo < _VEC_GROUP_PX:
            grp = np.flatnonzero((ext_px >= lo) & (ext_px < 2.0 * lo))
            side = 2.0 * lo + 2.0
            step = max(1, int(4.0e6 // (side * side)))
            for a in range(0, grp.size, step):
                part = grp[a : a + step]
                flat, cov, valid = _polys_coverage(r.g, [verts[k] for k in part])
                valid = valid & (cov > 0.0)
                P.append(flat[valid])
                C.append(cov[valid])
                O.append(np.repeat(part, valid.sum(axis=1)))
            lo *= 2.0
        for k in np.flatnonzero(ext_px >= _VEC_GROUP_PX):
            pix, cov = self._cover_one(verts[k])
            P.append(pix)
            C.append(cov)
            O.append(np.full(pix.size, k, dtype=np.int64))
        if not P:
            z = np.zeros(0, dtype=np.int64)
            return z, np.zeros(0), z
        pix = np.concatenate(P).astype(np.int64)
        cov = np.concatenate(C).astype(np.float64)
        obj = np.concatenate(O).astype(np.int64)
        on = cov > 0.0
        return pix[on], cov[on], obj[on]

    def _cover_one(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact coverage of one large convex polygon; one that holds the whole view (its
        corners a pixel out) covers every pixel without being rasterised."""
        r = self.r
        g = r.g
        b = g.world_bounds(g.pixel_m)
        cx = np.array([b[0], b[2], b[0], b[2]])
        cy = np.array([b[1], b[1], b[3], b[3]])
        if v.shape[0] >= 3 and bool(np.all(_in_convex(v, cx, cy))):
            return np.arange(self.n, dtype=np.int64), np.ones(self.n)
        pix, cov = raster.polygon_coverage(g, v)
        return pix, np.asarray(cov, dtype=np.float64)

    def _defer_groups(
        self,
        pix: np.ndarray,
        wts: np.ndarray,
        obj: np.ndarray,
        ids: np.ndarray,
        parents: np.ndarray,
        meta: Callable[[int], tuple[str, dict[str, Any]]],
        film_borne: bool,
        own: Callable[[int], Callable | None] | None = None,
    ) -> None:
        """One held instance per object of (pixel, weight, object) pairs."""
        if obj.size == 0:
            return
        order = np.argsort(obj, kind="stable")
        o = obj[order]
        cut = np.flatnonzero(np.diff(o)) + 1
        r = self.r
        for a, b in zip(np.concatenate([[0], cut]), np.concatenate([cut, [o.size]]), strict=True):
            k = int(o[a])
            sel = order[a:b]
            iid = int(ids[k])
            cls, attrs = meta(k)
            r.parent_of[iid] = int(parents[k])
            r._defer(iid, int(parents[k]), cls, attrs, pix[sel], wts[sel], film_borne)
            if own is not None:
                fn = own(k)
                if fn is not None:
                    self.own_fns[iid] = fn

    # --- CVD domains -----------------------------------------------------------------------

    def _domain_params(self, x: np.ndarray, y: np.ndarray, u: np.ndarray) -> dict[str, Any]:
        """Each domain's edge, truncation, orientation, plane offsets (local), circumradius."""
        s, w = self.s, self.w
        L = log_uniform(u[:, 0], *s.domain_size_um) * _UM
        tlo, thi = s.domain_truncation
        tr = np.where(u[:, 1] < s.domain_truncated_fraction, tlo + (thi - tlo) * u[:, 2], 0.0)
        theta = u[:, 3] * (2.0 * math.pi / 3.0)
        if s.domain_orientation_order > 0.0 and x.size:
            i, j = w._carrier.cell_of(x, y)
            pref = uniform_cols(hash_ints(w.key("domain_orient"), i, j), 1)[:, 0]
            al = (
                pref * (2.0 * math.pi / 3.0)
                + (math.pi / 3.0) * (u[:, 5] < s.domain_antiparallel_fraction)
                + math.radians(s.domain_orientation_spread_deg) * (2.0 * u[:, 6] - 1.0)
            )
            theta = np.where(u[:, 4] < s.domain_orientation_order, al, theta)
        a = L / (2.0 * _SQRT3)
        b = a * (2.0 - tr)
        hk = np.stack([a, b, a, b, a, b], axis=1)
        return {"L": L, "tr": tr, "theta": theta, "hk": hk, "R": L / _SQRT3}

    def _domain_draw(self, bounds: tuple[float, float, float, float]) -> tuple[np.ndarray, ...]:
        dm = self.dm
        assert dm is not None
        tx, ty = tiles_overlapping(bounds, dm.tile_m)
        return self.r._draw("domain", tx, ty, dm.rate_m2, _DOMAIN_U, dm.tile_m)

    def domain_contains(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Whether points lie on a domain: in any domain's polygon (the film is their union),
        exact at every scale."""
        dm = self.dm
        assert dm is not None
        if dm.coalesced or x.size == 0:
            return np.ones(x.shape, dtype=bool)
        T = dm.tile_m
        ti = np.floor(x / T).astype(np.int64)
        tj = np.floor(y / T).astype(np.int64)
        # the 3 x 3 tiles round each point's (a disc reaching a point has its centre there),
        # drawn once a render (the anchors of every feature kind and generation reuse them)
        nb = np.arange(-1, 2)
        own = np.unique((ti << np.int64(32)) | (tj & np.int64(0xFFFFFFFF)))
        ti = own >> np.int64(32)
        tj = (own & np.int64(0xFFFFFFFF)).astype(np.int64)
        tj = np.where(tj >= 2**31, tj - 2**32, tj)
        ki = (ti[:, None] + nb[None, :]).repeat(3, axis=1).ravel()
        kj = np.tile(tj[:, None] + nb[None, :], (1, 3)).ravel()
        keys = np.unique((ki << np.int64(32)) | (kj & np.int64(0xFFFFFFFF)))
        cache = self._dcache
        new = keys if cache is None else np.setdiff1d(keys, cache[0], assume_unique=True)
        if new.size:
            ni = new >> np.int64(32)
            nj = (new & np.int64(0xFFFFFFFF)).astype(np.int64)
            nj = np.where(nj >= 2**31, nj - 2**32, nj)
            dx, dy, u, _ = self.r._draw("domain", ni, nj, dm.rate_m2, _DOMAIN_U, T)
            p = self._domain_params(dx, dy, u)
            part = (dx, dy, p["R"], p["theta"], p["hk"])
            if cache is None:
                cache = (new, *part)
            else:
                cache = (
                    np.union1d(cache[0], new),
                    *(np.concatenate([a, b]) for a, b in zip(cache[1:], part, strict=True)),
                )
            self._dcache = cache
        out = np.zeros(x.shape, dtype=bool)
        if cache is None or cache[1].size == 0:
            return out
        dx, dy, Rall, theta, hkall = cache[1:]
        pa, pb = _bucket_pairs(x, y, dx, dy, dm.r_hi)
        if pa.size == 0:
            return out
        ddx, ddy = x[pa] - dx[pb], y[pa] - dy[pb]
        ok = ddx * ddx + ddy * ddy <= Rall[pb] ** 2
        pa, pb, ddx, ddy = pa[ok], pb[ok], ddx[ok], ddy[ok]
        inside = np.ones(pa.size, dtype=bool)
        th, hk = theta[pb], hkall[pb]
        for k in range(6):
            a = th + k * math.pi / 3.0
            inside &= np.cos(a) * ddx + np.sin(a) * ddy <= hk[:, k]
        out[pa[inside]] = True
        return out

    def _domains(self) -> None:
        r, s, dm = self.r, self.s, self.dm
        assert dm is not None
        if not domains_drawn(dm, r.p):
            self._domains_mean()
            return
        self.regime = "drawn"
        g = r.g
        strips = s.domain_overlap_fraction > 0.0
        # a strip reaches its width beyond its grains' boundary (so beyond a culled grain)
        wmax = s.domain_overlap_width_um[1] * _UM if strips else 0.0
        if dm.coalesced:
            r_cell = dm.cell_in * 2.0 / _SQRT3
            # a Poisson-Voronoi cell's neighbours lie within a few mean spacings: its nearest
            # _MAX_NEIGHBOURS among those within _NEIGHBOUR_SPACINGS of them
            reach = _NEIGHBOUR_SPACINGS / math.sqrt(dm.rate_m2)
            margin = r_cell + reach + wmax
        else:
            reach = 2.0 * dm.r_hi
            margin = dm.r_hi + (reach if strips else 0.0) + wmax
        x, y, u, h = self._domain_draw(g.world_bounds(margin))
        if x.size == 0:
            if not dm.coalesced:
                self.mask = np.zeros(self.n)
                self.base1 = np.zeros(self.n)
                self.sheet1 = self.mask
            return
        p = self._domain_params(x, y, u)
        R = p["R"]
        Rg = np.full(x.size, dm.cell_in * 2.0 / _SQRT3) if dm.coalesced else R
        D = np.flatnonzero(r._cull(x, y, Rg + wmax))
        th, hk = p["theta"][D], p["hk"][D]
        ud = u[D]
        cxy = np.stack([x[D], y[D]], axis=1)
        local = _hexagons(np.zeros(D.size), np.zeros(D.size), th, hk)
        mode = s.hetero_mode if s.film_phase_2 else ""
        het = ud[:, 12] < s.hetero_fraction if mode in ("lateral", "vertical") else np.zeros(
            D.size, dtype=bool
        )
        lateral = het & (mode == "lateral")
        film = r._film_ids(*w_cells(self.w, x[D], y[D]), np.ones(D.size, dtype=bool))
        dids = instance_ids(h[D])
        for k in range(D.size):  # a domain owning no pixel here still parents its nuclei
            r.parent_of[int(dids[k])] = int(film[k])
        lay = r.w.layers
        n = self.n
        # the domains' own polygons, clipped where needed: a coalesced film's grains by the
        # Voronoi bisectors of their nearest neighbours; impinging domains (for their
        # boundaries' strips) by the power bisectors (weights R^2) of those overlapping them
        clip = dm.coalesced or strips
        P = cnt = tag = nb_j = None
        if clip:
            if dm.coalesced:
                rows = _hexagons(
                    np.zeros(D.size), np.zeros(D.size), th, np.full((D.size, 6), dm.cell_in)
                )
                wgt = np.zeros(x.size)
                Rn = np.full(x.size, 0.5 * reach)
                cap = _MAX_NEIGHBOURS
            else:
                rows = local
                wgt = R * R
                Rn = R
                cap = _MAX_OVERLAPS
            nb_n, nb_h, nb_cnt, nb_j = self._neighbours(D, x, y, wgt, Rn, reach, cap)
            P, cnt, tag = _clip_rows(
                rows,
                np.full(D.size, 6, dtype=np.int64),
                np.tile(np.arange(6, dtype=np.int64), (D.size, 1)),
                nb_n,
                nb_h,
                nb_cnt,
            )
        dom_cov, lat_cov = np.zeros(n), np.zeros(n)
        if dm.coalesced:
            # grains of one film tile it: each pixel belongs to the grain whose cell holds its
            # centre (a label only, the film is 1 everywhere; a lateral grain's shell is its
            # pixels less its core's)
            assert P is not None and cnt is not None
            world = _padded(P, cnt) + cxy[:, None, :]
            area = _shoelace(world)
            pix, obj = self._scan(world, cnt)
            lat = lateral[obj]
            lat_cov[pix[lat]] = 1.0
            self._defer_groups(
                pix,
                np.ones(pix.size),
                obj,
                dids,
                film,
                lambda k: self._domain_meta(p, D, k, area[k], lateral),
                True,
                lambda k: _zero_own(s.film_phase),
            )
        else:
            # the film is the union of the domains' own polygons; each covered pixel belongs to
            # the domain of least power distance at its centre among those covering it
            world = local + cxy[:, None, :]
            area = _shoelace(world)
            ext = 2.0 * R[D] * np.ones(D.size)
            pix, cov, obj = self._pairs(world, area, ext)
            union, opix, oobj = self._union(pix, cov, obj, cxy, R[D] ** 2)
            wts = union[opix]
            lab = (ext / r.p >= _INSTANCE_PX)[oobj]
            lat_cov[opix[lateral[oobj]]] = wts[lateral[oobj]]
            ph1, ph2 = s.film_phase, s.film_phase_2

            def own(k: int) -> Callable | None:
                self.own_need[int(dids[k])] = "bare"
                if not lateral[k]:
                    return self._sheet_own(ph1, lay, "k0", 1.0, True)
                return self._lateral_own(ph1, ph2, lay)

            self._defer_groups(
                opix[lab],
                wts[lab],
                oobj[lab],
                dids,
                film,
                lambda k: self._domain_meta(p, D, k, area[k], lateral),
                True,
                own,
            )
            dom_cov = union
        # nuclei, cores and tops: the domain's own shape scaled about its centre (inside it),
        # a share of the bilayers and the antiparallel tops turned 60 deg
        bi = ud[:, 7] < s.domain_bilayer_fraction
        blo, bhi = s.domain_bilayer_ratio
        rb = blo + (bhi - blo) * ud[:, 8]
        inv = ud[:, 15] < s.domain_bilayer_inverted_fraction
        ml = ud[:, 9] < s.domain_multilayer_fraction
        mlo, mhi = s.domain_multilayer_ratio
        rm = mlo + (mhi - mlo) * ud[:, 10]
        nml = _int_log_uniform(ud[:, 11], *s.domain_multilayer_layers)
        flo, fhi = s.hetero_core_fraction if mode == "lateral" else s.hetero_top_fraction
        fr = flo + (fhi - flo) * ud[:, 13]
        anti = ud[:, 14] >= 1.0 - s.hetero_top_antiparallel_fraction
        child_h = []
        core_cov, top_cov, extra = np.zeros(n), np.zeros(n), np.zeros(n)
        # a nucleus, core or top hangs from the domain that owns its centre: its own, unless
        # a domain that reached it first overgrew it (a pure function of the world)
        host = dids if dm.coalesced else self._owner_ids(cxy, x, y, p, h, dids)
        ph1, ph2 = s.film_phase, s.film_phase_2
        for role, sel, f, turn in ((1, bi, rb, inv), (2, ml, rm, None), (3, het, fr, anti)):
            k = np.flatnonzero(sel)
            if k.size == 0:
                continue
            rows = local[k] * f[k, None, None]
            if turn is not None and (role == 1 or mode == "vertical"):
                t = np.flatnonzero(turn[k])
                if t.size:
                    rows[t] = _rot60(rows[t])
            world_r = rows + cxy[k][:, None, :]
            area_r = _shoelace(world_r)
            ext_r = 2.0 * np.max(np.hypot(rows[..., 0], rows[..., 1]), axis=1)
            live = self._reaches(world_r, np.full(k.size, 6))
            if not np.any(live):
                continue
            k, world_r, area_r, ext_r = k[live], world_r[live], area_r[live], ext_r[live]
            hk_ = _child_hash(h[D][k], np.full(k.size, role, dtype=np.int64))
            cids = instance_ids(hk_)
            child_h.append(cids)
            if role == 1:
                amount, target = np.ones(k.size), extra

                def meta(q: int, k=k, area_r=area_r) -> tuple[str, dict[str, Any]]:
                    return "film_2L", {
                        "kind": "nucleus",
                        "phase": ph1,
                        "layers": lay + 1,
                        "stacking": "2H" if inv[k[q]] else "3R",
                        "area_um2": float(area_r[q]) / _UM**2,
                    }

                for q in range(k.size):
                    self.own_fns[int(cids[q])] = self._sheet_own(ph1, 1.0, "k0")
            elif role == 2:
                amount = (nml[k] - 1 - bi[k]).astype(np.float64)
                target = extra

                def meta(q: int, k=k, area_r=area_r) -> tuple[str, dict[str, Any]]:
                    t = int(nml[k[q]])
                    return _layers_class(t), {
                        "kind": "nucleus",
                        "phase": ph1,
                        "layers": t,
                        "area_um2": float(area_r[q]) / _UM**2,
                    }

                for q in range(k.size):
                    self.own_fns[int(cids[q])] = self._sheet_own(ph1, float(amount[q]), "k0")
            elif mode == "lateral":
                amount, target = np.ones(k.size), core_cov

                def meta(q: int, k=k, area_r=area_r) -> tuple[str, dict[str, Any]]:
                    return "domain", {
                        "kind": "core",
                        "phase": ph1,
                        "layers": lay,
                        "area_um2": float(area_r[q]) / _UM**2,
                    }

                # a core's contrast is against its own shell, which its ring holds: no ``own``
            else:
                amount, target = np.ones(k.size), top_cov

                def meta(q: int, k=k, area_r=area_r) -> tuple[str, dict[str, Any]]:
                    return "heterostack", {
                        "mode": "vertical",
                        "phases": f"{ph1}/{ph2}",
                        "layers": lay + s.film_layers_2,
                        "layers_2": s.film_layers_2,
                        "twist_deg": 60.0 if anti[k[q]] else 0.0,
                        "area_um2": float(area_r[q]) / _UM**2,
                    }

                for q in range(k.size):
                    self.own_fns[int(cids[q])] = self._sheet_own(ph2, s.film_layers_2, "k2", 1.0)
                    self.own_need[int(cids[q])] = "first"
            self._deposit(
                world_r,
                area_r,
                ext_r,
                amount,
                cids,
                host[k],
                meta,
                target,
                film_borne=True,
            )
        np.minimum(lat_cov, 1.0, out=lat_cov)
        shell = np.clip(lat_cov - core_cov, 0.0, 1.0)
        if dm.coalesced:
            if np.any(shell):  # a lateral grain's shell is the second phase, still one sheet
                self.base1 = np.clip(1.0 - shell, 0.0, 1.0)
                self.sheet1 = np.ones(n)
        else:
            self.mask = np.minimum(dom_cov, 1.0)
            self.base1 = np.clip(self.mask - shell, 0.0, 1.0)
            self.sheet1 = self.mask
        if np.any(extra):
            self.extra1 = extra
        film2 = shell * lay + top_cov * s.film_layers_2
        if np.any(film2):
            self.film2 = film2
            if np.any(top_cov):
                self.sheet2 = top_cov
                self.cover2 = np.clip(top_cov, 0.0, 1.0)
            if np.any(shell):
                self.cover2 = np.clip(shell + (self.cover2 if self.cover2 is not None else 0), 0, 1)
        self._core_cov = core_cov
        if strips and P is not None:
            self._overlaps(D, P, cnt, tag, nb_j, cxy, h, film, x.size)

    def _owners(
        self, px: np.ndarray, py: np.ndarray, x: np.ndarray, y: np.ndarray, p: dict[str, Any]
    ) -> np.ndarray:
        """The domain (index into x, y) owning each point: among those whose polygon holds
        it, the one of least power distance; -1 where none does."""
        R, th, hk = p["R"], p["theta"], p["hk"]
        out = np.full(px.size, -1, dtype=np.int64)
        if px.size == 0 or x.size == 0:
            return out
        pa, pb = _bucket_pairs(px, py, x, y, float(R.max()))
        ddx, ddy = px[pa] - x[pb], py[pa] - y[pb]
        d2 = ddx * ddx + ddy * ddy
        ok = d2 <= R[pb] ** 2
        for k in range(6):
            a = th[pb] + k * math.pi / 3.0
            ok &= np.cos(a) * ddx + np.sin(a) * ddy <= hk[pb, k] * (1.0 + 1e-9)
        if not np.any(ok):
            return out
        pa, pb, pw = pa[ok], pb[ok], (d2 - R[pb] ** 2)[ok]
        order = np.lexsort((pw, pa))
        first = order[np.concatenate([[True], pa[order][1:] != pa[order][:-1]])]
        out[pa[first]] = pb[first]
        return out

    def _owner_ids(
        self,
        cxy: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        p: dict[str, Any],
        h: np.ndarray,
        dids: np.ndarray,
    ) -> np.ndarray:
        """The id of the domain owning each point ``cxy`` (domains' centres): among the drawn
        domains whose polygon holds it, the one of least power distance."""
        own = self._owners(cxy[:, 0], cxy[:, 1], x, y, p)
        out = dids.copy()
        got = np.flatnonzero(own >= 0)
        if got.size == 0:
            return out
        hosts = own[got]
        first = got
        out[first] = instance_ids(h[hosts])
        # a host beyond the view's domains joins the tree under its own film
        r = self.r
        films = r._film_ids(*w_cells(self.w, x[hosts], y[hosts]), np.ones(hosts.size, dtype=bool))
        for iid, f in zip(out[first].tolist(), films.tolist(), strict=True):
            r.parent_of.setdefault(int(iid), int(f))
        return out

    def _scan(self, world: np.ndarray, cnt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The pixels whose centres lie in each convex polygon (n, V, 2; the first ``cnt``
        vertices of each valid), row by row: (pixels, polygon). Polygons that tile the plane
        (Voronoi cells) give every pixel one owner, in a pass of about one view."""
        g = self.r.g
        col, row = g.world_to_pixel(world[..., 0], world[..., 1])
        n, V = col.shape
        k = np.arange(V)
        nxt = np.where(k[None, :] + 1 < cnt[:, None], k[None, :] + 1, 0)
        valid = k[None, :] < cnt[:, None]
        bx, by = np.take_along_axis(col, nxt, 1), np.take_along_axis(row, nxt, 1)
        sign = np.sign(np.sum(np.where(valid, col * by - bx * row, 0.0), axis=1))  # orientation
        # an edge a -> b keeps sign x cross(b - a, p - a) >= 0: A px + B >= 0 at row py
        A = -(by - row) * sign[:, None]
        B0 = (bx - col) * sign[:, None]
        r0 = np.clip(np.ceil(row.min(axis=1) - 0.5), 0, g.ny).astype(np.int64)
        r1 = np.clip(np.floor(row.max(axis=1) - 0.5), -1, g.ny - 1).astype(np.int64)
        nr = np.maximum(r1 - r0 + 1, 0) * (cnt > 0)
        if not np.any(nr):
            z = np.zeros(0, dtype=np.int64)
            return z, z
        poly = np.repeat(np.arange(n), nr)
        ri = np.arange(poly.size) - np.repeat(np.cumsum(nr) - nr, nr) + r0[poly]
        py = ri + 0.5
        a = A[poly]
        b = B0[poly] * (py[:, None] - row[poly]) - A[poly] * col[poly]
        ok = valid[poly]
        with np.errstate(divide="ignore", invalid="ignore"):
            x = -b / a
        lo = np.where(ok & (a > 0.0), x, -np.inf).max(axis=1)
        hi = np.where(ok & (a < 0.0), x, np.inf).min(axis=1)
        flat_bad = np.any(ok & (a == 0.0) & (b < 0.0), axis=1)
        j0 = np.clip(np.ceil(lo - 0.5), 0, g.nx).astype(np.int64)
        j1 = np.clip(np.floor(hi - 0.5), -1, g.nx - 1).astype(np.int64)
        m = np.where(flat_bad, 0, np.maximum(j1 - j0 + 1, 0))
        obj = np.repeat(poly, m)
        jj = np.arange(obj.size) - np.repeat(np.cumsum(m) - m, m) + np.repeat(j0, m)
        return np.repeat(ri, m) * g.nx + jj, obj

    def _union(
        self, pix: np.ndarray, cov: np.ndarray, obj: np.ndarray, cxy: np.ndarray, wgt: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The coverage of the union of polygons given as (pixel, coverage, polygon) pairs --
        1 - prod(1 - c) where several reach a pixel, one inside any -- and each covered pixel's
        owner: the polygon of least power distance |x - c|^2 - w at the pixel's centre among
        those covering it. Returns (union (n,), owned pixels, their owners)."""
        n = self.n
        union = np.zeros(n)
        if pix.size == 0:
            z = np.zeros(0, dtype=np.int64)
            return union, z, z
        cnt = np.bincount(pix, minlength=n)
        multi = cnt[pix] > 1
        one = ~multi
        union[pix[one]] = cov[one]
        opix, oobj = [pix[one]], [obj[one]]
        if np.any(multi):
            pm, cm, om = pix[multi], cov[multi], obj[multi]
            lg = np.bincount(pm, np.log1p(-np.minimum(cm, 1.0 - 1e-12)), minlength=n)
            full = np.bincount(pm, (cm >= 1.0 - 1e-9).astype(np.float64), minlength=n)
            up = np.flatnonzero(cnt > 1)
            union[up] = np.where(full[up] > 0, 1.0, -np.expm1(lg[up]))
            r = self.r
            X, Y = r.X.ravel()[pm], r.Y.ravel()[pm]
            pw = (X - cxy[om, 0]) ** 2 + (Y - cxy[om, 1]) ** 2 - wgt[om]
            best = np.full(n, np.inf)
            np.minimum.at(best, pm, pw)
            win = pw <= best[pm]
            # one owner a pixel (a tie, measure zero, goes to the last of the tied)
            owner = np.full(n, -1, dtype=np.int64)
            owner[pm[win]] = om[win]
            opix.append(up)
            oobj.append(owner[up])
        np.minimum(union, 1.0, out=union)
        return union, np.concatenate(opix), np.concatenate(oobj)

    def _reaches(self, world: np.ndarray, cnt: np.ndarray) -> np.ndarray:
        """Rows (polygons in world metres) that hold something and reach the view."""
        bb = self.r.bounds
        live = (cnt > 0) & (world[..., 0].max(axis=1) > bb[0]) & (world[..., 0].min(axis=1) < bb[2])
        live &= (world[..., 1].max(axis=1) > bb[1]) & (world[..., 1].min(axis=1) < bb[3])
        return live

    def _neighbours(
        self,
        D: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        wgt: np.ndarray,
        Rn: np.ndarray,
        reach: float,
        cap: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Each drawn domain's neighbours (those whose discs of radius ``Rn`` overlap its own,
        within ``reach``), nearest first, at most ``cap``: their power bisectors in its local
        frame (normals, offsets), how many, and which."""
        pa, pb = _bucket_pairs(x[D], y[D], x, y, reach)
        dx, dy = x[pb] - x[D[pa]], y[pb] - y[D[pa]]
        dist = np.hypot(dx, dy)
        ok = (D[pa] != pb) & (dist < Rn[D[pa]] + Rn[pb]) & (dist > 0.0)
        pa, pb, dx, dy, dist = pa[ok], pb[ok], dx[ok], dy[ok], dist[ok]
        order = np.argsort(pa + 0.5 * dist / max(float(dist.max(initial=0.0)), 1e-30),
                           kind="stable")
        pa, pb, dx, dy, dist = pa[order], pb[order], dx[order], dy[order], dist[order]
        nb_all = np.bincount(pa, minlength=D.size)
        rank = np.arange(pa.size) - np.repeat(np.cumsum(nb_all) - nb_all, nb_all)
        near = rank < cap
        pa, pb, dx, dy, dist, rank = pa[near], pb[near], dx[near], dy[near], dist[near], rank[near]
        nb_cnt = np.bincount(pa, minlength=D.size)
        K = int(nb_cnt.max()) if nb_cnt.size else 0
        nb_n = np.zeros((D.size, max(K, 1), 2))
        nb_h = np.zeros((D.size, max(K, 1)))
        nb_j = np.full((D.size, max(K, 1)), -1, dtype=np.int64)
        nb_n[pa, rank] = np.stack([dx / dist, dy / dist], axis=1)
        # power bisector: |x - c_i|^2 - w_i <= |x - c_j|^2 - w_j, in c_i's local frame
        nb_h[pa, rank] = (dist * dist - wgt[pb] + wgt[D[pa]]) / (2.0 * dist)
        nb_j[pa, rank] = pb
        return nb_n, nb_h, nb_cnt, nb_j

    def _domain_meta(
        self, p: dict[str, Any], D: np.ndarray, k: int, area: float, lateral: np.ndarray
    ) -> tuple[str, dict[str, Any]]:
        s, dm = self.s, self.dm
        assert dm is not None
        q = int(D[k])
        attrs: dict[str, Any] = {
            "kind": "domain",
            "phase": s.film_phase,
            "layers": self.w.layers,
            "size_um": float(p["L"][q]) / _UM,
            "truncation": float(p["tr"][q]),
            "orientation_deg": float(np.degrees(p["theta"][q]) % 120.0),
            "coalesced": int(dm.coalesced),
            "area_um2": float(area) / _UM**2,
        }
        if dm.coalesced:
            # a grain of one film among grains of the same film: no mass-thickness contrast of
            # its own (orientation shows in diffraction: DF-TEM), so ``own`` is zero
            attrs["contrast"] = "diffraction"
        if lateral[k]:
            attrs.update(kind="lateral", phases=f"{s.film_phase}/{s.film_phase_2}")
        return "domain", attrs

    def _lateral_own(self, ph1: str, ph2: str, lay: float) -> Callable:
        """A lateral heterostructure's domain: its core of the first phase, the rest of it the
        second's shell, with their sheet's adsorbate and residue."""
        base = self._sheet_own(ph1, lay, "k0", 1.0, True)

        def fn(pix: np.ndarray, w: np.ndarray) -> dict[str, np.ndarray]:
            out = base(pix, w)
            core = np.minimum(self._core_cov[pix], w)
            out[ph1] = lay * core * self._k["k0"][pix]
            shell = lay * np.maximum(w - core, 0.0) * self._k["k2"][pix]
            if np.any(shell):  # (an all-zero entry names a phase the map may lack)
                out[ph2] = out[ph2] + shell if ph2 in out else shell
            return out

        return fn

    def _overlaps(
        self,
        D: np.ndarray,
        P: np.ndarray,
        cnt: np.ndarray,
        tag: np.ndarray,
        nb_j: np.ndarray,
        cxy: np.ndarray,
        h: np.ndarray,
        film: np.ndarray,
        n_all: int,
    ) -> None:
        """Overlap strips on a share of the boundaries between drawn domains: the boundary is
        the part of the power bisector both clipped polygons hold. A strip adds a sheet of
        film (one grain grown over the other), as the mean regime counts it."""
        s = self.s
        bnd = _boundaries(D, P, cnt, tag, nb_j, cxy, n_all)
        if bnd is None:
            return
        i1, i2, p0, p1 = bnd
        hp = hash_ints(self.w.key("domain_gb"), h[D[i1]].view(np.int64), h[D[i2]].view(np.int64))
        uu = uniform_cols(hp, 3)
        on = uu[:, 0] < s.domain_overlap_fraction
        if not np.any(on):
            return
        i1, i2, p0, p1, uu, hp = i1[on], i2[on], p0[on], p1[on], uu[on], hp[on]
        wd = log_uniform(uu[:, 1], *s.domain_overlap_width_um) * _UM
        side = np.where(uu[:, 2] < s.domain_overlap_side_fraction, 1.0, -1.0)
        lay = float(self.w.layers)
        lo_m = np.where(side > 0, 0.0, -wd)
        hi_m = lo_m + wd
        ids = instance_ids(hp)
        length = np.hypot(*(p1 - p0).T)
        self._strips(i1, p0, p1, wd, lo_m, hi_m, ids, length, lay, s.film_phase, film)

    def _strips(
        self,
        i1: np.ndarray,
        p0: np.ndarray,
        p1: np.ndarray,
        wd: np.ndarray,
        lo_m: np.ndarray,
        hi_m: np.ndarray,
        ids: np.ndarray,
        length: np.ndarray,
        lay: float,
        ph1: str,
        film: np.ndarray,
    ) -> None:
        r = self.r

        def prof(i: int) -> raster.Profile:
            return _strip_profile(float(lo_m[i]), float(hi_m[i]), 1.0)

        def meta(i: int) -> tuple[str, dict[str, Any]]:
            return "film_2L", {
                "kind": "gb_overlap",
                "phase": ph1,
                "layers": int(lay) + 1,
                "width_nm": float(wd[i]) / _NM,
                "length_nm": float(length[i]) / _NM,
                "line": 1,
            }

        for k in range(ids.size):
            r.parent_of[int(ids[k])] = int(film[i1[k]])
        # a strip from 2 px wide is a polygon (exact, labelled by coverage: one grain's sheet
        # over the other, the world's film_area); a narrower one a line carrying its mass
        wide = wd / r.p >= 2.0
        if np.any(wide):
            q = np.flatnonzero(wide)
            t = (p1[q] - p0[q]) / np.maximum(length[q], 1e-30)[:, None]
            nrm = np.stack([-t[:, 1], t[:, 0]], axis=1)
            lo_v, hi_v = lo_m[q, None] * nrm, hi_m[q, None] * nrm
            verts = np.stack([p0[q] + lo_v, p1[q] + lo_v, p1[q] + hi_v, p0[q] + hi_v], axis=1)

            def pmeta(k: int) -> tuple[str, dict[str, Any]]:
                cls, attrs = meta(int(q[k]))
                return cls, {a: v for a, v in attrs.items() if a != "line"}

            for k in q:
                self.own_fns[int(ids[k])] = self._sheet_own(ph1, lay, "k", 1.0)
            # long thin strips are covered in pieces about as long as wide (small windows),
            # summed back into one instance a strip
            piece = np.maximum(2.0 * wd[q], 16.0 * r.p)
            npc = np.maximum(np.ceil(length[q] / piece), 1).astype(np.int64)
            of = np.repeat(np.arange(q.size), npc)
            j = np.arange(of.size) - np.repeat(np.cumsum(npc) - npc, npc)
            a0 = (j / npc[of])[:, None]
            a1 = ((j + 1) / npc[of])[:, None]
            e0 = verts[of, 0] + a0 * (verts[of, 1] - verts[of, 0])
            e1 = verts[of, 0] + a1 * (verts[of, 1] - verts[of, 0])
            f1 = verts[of, 3] + a1 * (verts[of, 2] - verts[of, 3])
            f0 = verts[of, 3] + a0 * (verts[of, 2] - verts[of, 3])
            pv = np.stack([e0, e1, f1, f0], axis=1)
            plen = length[q][of] / npc[of]
            pix, cov, obj = self._pairs(pv, wd[q][of] * plen, np.hypot(wd[q][of], plen))
            np.add.at(r.film_area, pix, lay * cov)
            key = of[obj] * self.n + pix
            uk, inv = np.unique(key, return_inverse=True)
            self._defer_groups(
                uk % self.n,
                np.minimum(np.bincount(inv, cov), 1.0),
                uk // self.n,
                ids[q],
                film[i1[q]],
                pmeta,
                True,
            )
        thin = np.flatnonzero(~wide)
        if thin.size == 0:
            return
        r._line_batch(
            np.stack([p0[thin], p1[thin]], axis=1),
            wd[thin] * lay,
            wd[thin],
            0.5 * (lo_m[thin] + hi_m[thin]),
            np.full(thin.size, lay),
            lambda i: prof(int(thin[i])),
            True,
            ids[thin],
            film[i1[thin]],
            np.ones(thin.size, dtype=bool),
            lambda i: meta(int(thin[i])),
        )

    def _domains_mean(self) -> None:
        """Domains too small or too many for the view: their mean amounts per unit area (the
        drawn regime's in expectation: a union's coverage, unclipped nuclei, cores and tops
        at the domains' centres, strips as sheets along a Poisson-Voronoi boundary length)."""
        s, dm, r = self.s, self.dm, self.r
        assert dm is not None
        self.regime = "mean"
        lay = self.w.layers
        N, A = dm.rate_m2, dm.mean_area_m2
        cov = dm.coverage
        inc = self.incell
        nuc = (
            N
            * A
            * (
                s.domain_bilayer_fraction * dm.mean_ratio2_bi
                + s.domain_multilayer_fraction
                * dm.mean_ratio2_ml
                * (dm.mean_layers_ml - 1.0 - s.domain_bilayer_fraction)
            )
        )
        lo, hi = (v * _UM for v in s.domain_overlap_width_um)
        # boundary length per area: 2 sqrt(N) for a Poisson-Voronoi tessellation; for impinging
        # domains, that of the drawn model on a sample of the world's own domains
        gb = 0.0
        if s.domain_overlap_fraction > 0.0:
            length = 2.0 * math.sqrt(N) if dm.coalesced else self._boundary_length()
            gb = length * s.domain_overlap_fraction * _mean_lu(lo, hi) * lay
        shell = top = 0.0
        if s.film_phase_2 and s.hetero_mode == "lateral":
            # cores lie at Poisson centres: their union, 1 - exp(-N <A> hf <f^2>); a core
            # displaces a shell only where a lateral domain owns the film
            core = -math.expm1(-N * A * s.hetero_fraction * dm.mean_frac2_core)
            if s.hetero_fraction < 1.0 and not dm.coalesced:
                core *= self._core_owned_share()
            shell = max(s.hetero_fraction * cov - core, 0.0)
        elif s.film_phase_2 and s.hetero_mode == "vertical":
            top = N * A * s.hetero_fraction * dm.mean_frac2_top
        self.base1 = inc * (cov - shell)
        self.sheet1 = inc * cov
        self.cover_mean = inc * cov
        if nuc > 0.0:
            self.extra1 = inc * nuc
        if gb > 0.0:
            r.film_area += inc * gb  # strips are sheets: masked by the film like the world's
        if shell + top > 0.0:
            self.film2 = inc * (shell * lay + top * s.film_layers_2)
            if top > 0.0:
                self.sheet2 = inc * top

    def _core_owned_share(self) -> float:
        """The share of the lateral heterostructures' cores that lateral domains own, as the
        drawn regime finds it (impinging domains: a core reaching into a domain that is not
        lateral changes nothing there), measured once a world on ~``_GB_SAMPLE`` of its own
        domains round the origin, 8 points a core."""
        cached = getattr(self.w, "_tmd_core_share", None)
        if cached is not None:
            return cached
        dm, s = self.dm, self.s
        assert dm is not None
        half = 0.5 * math.sqrt(_GB_SAMPLE / dm.rate_m2)
        m = 2.0 * dm.r_hi
        x, y, u, _ = self._domain_draw((-half - m, -half - m, half + m, half + m))
        share = 1.0
        if x.size:
            p = self._domain_params(x, y, u)
            lat = u[:, 12] < s.hetero_fraction
            k = np.flatnonzero(lat & (np.maximum(np.abs(x), np.abs(y)) < half))
            if k.size:
                flo, fhi = s.hetero_core_fraction
                f = flo + (fhi - flo) * u[k, 13]
                uu = uniform_cols(hash_ints(self.w.key("core_share"), k), 16)
                rad = np.sqrt(uu[:, :8]) * (f * p["R"][k])[:, None]
                ang = 2.0 * math.pi * uu[:, 8:]
                px = (x[k][:, None] + rad * np.cos(ang)).ravel()
                py = (y[k][:, None] + rad * np.sin(ang)).ravel()
                kk = np.repeat(k, 8)
                ddx, ddy = px - x[kk], py - y[kk]
                inside = np.ones(px.size, dtype=bool)
                fk = np.repeat(f, 8)
                for q in range(6):
                    a = p["theta"][kk] + q * math.pi / 3.0
                    inside &= np.cos(a) * ddx + np.sin(a) * ddy <= p["hk"][kk, q] * fk
                own = self._owners(px[inside], py[inside], x, y, p)
                if own.size:
                    share = float(np.mean(lat[own[own >= 0]])) if np.any(own >= 0) else 1.0
        self.w._tmd_core_share = share
        return share

    def _boundary_length(self) -> float:
        """The boundary length per unit area between impinging (not coalesced) domains, as the
        drawn regime finds it (power bisectors both clipped polygons reach), measured once a
        world on ~``_GB_SAMPLE`` of its own domains round the origin."""
        cached = getattr(self.w, "_tmd_gb_length", None)
        if cached is not None:
            return cached
        dm = self.dm
        assert dm is not None
        half = 0.5 * math.sqrt(_GB_SAMPLE / dm.rate_m2)
        m = 2.0 * dm.r_hi
        x, y, u, _ = self._domain_draw((-half - 2 * m, -half - 2 * m, half + 2 * m, half + 2 * m))
        length = 0.0
        if x.size > 1:
            p = self._domain_params(x, y, u)
            R = p["R"]
            D = np.flatnonzero(np.maximum(np.abs(x), np.abs(y)) < half + m)
            local = _hexagons(np.zeros(D.size), np.zeros(D.size), p["theta"][D], p["hk"][D])
            nb_n, nb_h, nb_cnt, nb_j = self._neighbours(D, x, y, R * R, R, 2.0 * dm.r_hi, 400)
            P, cnt, tag = _clip_rows(
                local,
                np.full(D.size, 6, dtype=np.int64),
                np.tile(np.arange(6, dtype=np.int64), (D.size, 1)),
                nb_n,
                nb_h,
                nb_cnt,
            )
            cxy = np.stack([x[D], y[D]], axis=1)
            bnd = _boundaries(D, P, cnt, tag, nb_j, cxy, x.size)
            if bnd is not None:
                _, _, p0, p1 = bnd
                mid = 0.5 * (p0 + p1)
                inside = np.maximum(np.abs(mid[:, 0]), np.abs(mid[:, 1])) < half
                length = float(np.sum(np.hypot(*(p1 - p0)[inside].T))) / (2.0 * half) ** 2
        self.w._tmd_gb_length = length
        return length

    # --- a second film transferred on the first (stacked heterostacks) ---------------------

    def _stack_film_cells(self, i: np.ndarray, j: np.ndarray) -> dict[str, np.ndarray]:
        """The transferred second film of cells (i, j): whether it is there, its edge's normal
        and offset from the cell's open box's centre (it lies where n . (x - c) < offset),
        its share of the cell and its twist."""
        s = self.s
        hcell = hash_ints(self.w.key("stack_film"), i, j)
        u = uniform_cols(hcell, 6)
        has = self.w._carrier.cell_valid(i, j) & (u[:, 0] < s.hetero_fraction)
        x0, y0, x1, y1 = (
            np.asarray(v, dtype=np.float64) for v in self.w._carrier.open_box(i, j)
        )
        phi = 2.0 * math.pi * u[:, 1]
        olo, ohi = s.stack_overlap_fraction
        share = olo + (ohi - olo) * u[:, 2]
        A = np.abs(np.cos(phi)) * (x1 - x0)
        B = np.abs(np.sin(phi)) * (y1 - y0)
        a_, b_ = np.maximum(A, B), np.minimum(A, B)
        lo, hi = -0.5 * (A + B), 0.5 * (A + B)
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            f = _trap_cdf_arr(mid, np.maximum(a_, 1e-30), b_)
            big = f > share
            hi = np.where(big, mid, hi)
            lo = np.where(big, lo, mid)
        return {
            "has": has,
            "phi": phi,
            "off": 0.5 * (lo + hi),
            "cx": 0.5 * (x0 + x1),
            "cy": 0.5 * (y0 + y1),
            "share": share,
            "twist": _twist_deg(s, u[:, 3], u[:, 4], u[:, 5]),
        }

    def _stacked_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Whether the transferred second film lies at world points."""
        i, j = w_cells(self.w, x, y)
        if i.size == 0:
            return np.zeros(0, dtype=bool)
        key = np.stack([i, j], axis=1)
        cells, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        c = {k: v[inv] for k, v in self._stack_film_cells(cells[:, 0], cells[:, 1]).items()}
        d = c["off"] - (np.cos(c["phi"]) * (x - c["cx"]) + np.sin(c["phi"]) * (y - c["cy"]))
        return c["has"] & (d > 0.0)

    def _stacked_film(self) -> None:
        """Over ``hetero_fraction`` of the cells, a second film of ``film_phase_2`` covering
        ``stack_overlap_fraction`` of the cell's open box, cut by a straight edge (a hashed
        direction): coverage per pixel is the edge's exact box filter."""
        r, s = self.r, self.s
        st = r.st
        if st.i.size == 0:
            return
        c = self._stack_film_cells(st.i, st.j)
        has = st.valid & c["has"]
        if not np.any(has):
            return
        phi, off, share = c["phi"], c["off"], c["share"]
        cell = r.cell_px.ravel()
        px = np.flatnonzero(cell >= 0)
        if px.size == 0:
            return
        k = cell[px]
        px, k = px[has[k]], k[has[k]]
        if px.size == 0:
            return
        X, Y = r.X.ravel()[px], r.Y.ravel()[px]
        n0, n1 = np.cos(phi[k]), np.sin(phi[k])
        delta = off[k] - (n0 * (X - c["cx"][k]) + n1 * (Y - c["cy"][k]))
        # the edge's exact box filter where it crosses a pixel (|delta| < p), else 0 or 1
        cov = (delta > 0.0).astype(np.float64)
        e = np.flatnonzero(np.abs(delta) < r.p)
        if e.size:
            rel = phi[k[e]] - r.g.rotation_rad
            pa = np.abs(np.cos(rel)) * r.p
            pb = np.abs(np.sin(rel)) * r.p
            cov[e] = _trap_cdf_arr(delta[e], np.maximum(pa, pb), np.minimum(pa, pb))
        cov2 = np.zeros(self.n)
        cov2[px] = cov
        self.film2 = (self.film2 if self.film2 is not None else 0.0) + cov2 * s.film_layers_2
        self.sheet2 = (self.sheet2 if self.sheet2 is not None else 0.0) + cov2
        self._cov2 = cov2
        self.cover2 = cov2 if self.cover2 is None else np.clip(self.cover2 + cov2, 0.0, 1.0)
        # one heterostack instance per cell: where the second film lies on the first
        twist = c["twist"]
        under = (
            self.mask
            if self.mask is not None
            else (self.base1 if self.base1 is not None else np.ones(self.n))
        )
        hid = self.w.ids("heterostack", st.i, st.j)
        lay = self.w.layers
        order = np.argsort(k, kind="stable")
        ks = k[order]
        cut = np.flatnonzero(np.diff(ks)) + 1
        own = self._stacked_own(s.film_phase_2, s.film_layers_2)
        for a, b in zip(np.concatenate([[0], cut]), np.concatenate([cut, [ks.size]]), strict=True):
            q = int(ks[a])
            sel = px[order[a:b]]
            wts = cov2[sel] * np.clip(under[sel], 0.0, 1.0)
            m = wts > 1e-6
            if not np.any(m):
                continue
            iid = int(hid[q])
            parent = int(r.film_id[q])
            r.parent_of[iid] = parent
            attrs = {
                "mode": "stacked",
                "phases": f"{s.film_phase}/{s.film_phase_2}",
                "layers": lay + s.film_layers_2,
                "layers_2": s.film_layers_2,
                "twist_deg": float(twist[q]),
                "overlap_fraction": float(share[q]),
            }
            r._defer(iid, parent, "heterostack", attrs, sel[m], wts[m], True)
            self.own_fns[iid] = own
            self.own_need[iid] = "first"

    def _stacked_own(self, ph2: str, layers2: float) -> Callable:
        """A stacked heterostack: the second film over its pixels (its own coverage there)."""
        s = self.s

        def fn(pix: np.ndarray, w: np.ndarray) -> dict[str, np.ndarray]:
            a = self._cov2[pix] * self._k["k2"][pix]
            out = {ph2: layers2 * a}
            if s.adsorbate_nm_per_sheet > 0.0:
                out["hydrocarbon"] = s.adsorbate_nm_per_sheet * a
            return out

        return fn

    # --- exfoliated stacks -----------------------------------------------------------------

    def _stacks(self) -> None:
        r, s = self.r, self.s
        stacks = self.w.stacks
        n = self.n
        cover = np.zeros(n)
        extra = np.zeros(n)
        b = r.bounds
        polys: list[np.ndarray] = []
        kinds: list[tuple] = []
        for st in stacks:
            polys.append(st.poly)
            kinds.append(("flake", st))
            for j, reg in enumerate(st.regions):
                polys.append(reg)
                kinds.append(("region", st, j))
            if st.partner is not None:
                polys.append(st.partner)
                kinds.append(("partner", st))
                if st.overlap is not None:
                    polys.append(st.overlap)
                    kinds.append(("overlap", st))
            for v, nm, iid in st.residue:
                polys.append(v)
                kinds.append(("residue", st, nm, iid))
        if not polys:
            self.mask = cover
            self.base1 = np.zeros(n)
            self.sheet1 = cover
            return
        boxes = np.array(
            [[p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()] for p in polys]
        )
        vis = (
            (boxes[:, 2] > b[0])
            & (boxes[:, 0] < b[2])
            & (boxes[:, 3] > b[1])
            & (boxes[:, 1] < b[3])
        )
        idx = [k for k in range(len(polys)) if vis[k]]
        covs = [self._cover_one(polys[k]) for k in idx]
        cx = np.array([st.centre[0] for st in stacks])
        cy = np.array([st.centre[1] for st in stacks])
        films = r._film_ids(*w_cells(self.w, cx, cy), np.ones(cx.size, dtype=bool))
        film_of = {id(st): int(f) for st, f in zip(stacks, films, strict=True)}
        for st, f in zip(stacks, films, strict=True):
            lays = [*st.region_layers, *([st.partner_layers] if st.partner is not None else [])]
            if lays:
                lo, hi = self.film_layers.get(int(f), (10**9, 0))
                self.film_layers[int(f)] = (min(lo, min(lays)), max(hi, max(lays)))
        partner_cov = np.zeros(n)
        overlap_cov = np.zeros(n)
        film2 = np.zeros(n)
        residue = np.zeros(n)
        ph1, ph2 = s.film_phase, s.film_phase_2
        for k, (pix, cv) in zip(idx, covs, strict=True):
            what = kinds[k]
            st = what[1]
            fid = film_of[id(st)]
            if pix.size == 0:
                continue
            if what[0] == "flake":
                cover[pix] += cv
                r.parent_of[st.iid] = fid
                r._defer(st.iid, fid, "flake", dict(st.attrs), pix, cv, True)
                self.own_fns[st.iid] = self._stack_own(ph1)
                self.own_need[st.iid] = "bare"
            elif what[0] == "region":
                j = what[2]
                nl = st.region_layers[j]
                extra[pix] += nl * cv
                iid = instance_id(self.w.key("stack_region"), st.iid, j)
                r.parent_of[iid] = st.iid
                attrs = {
                    "kind": st.region_kind[j],
                    "phase": ph1,
                    "layers": nl,
                    "area_um2": abs(float(_shoelace(polys[k]))) / _UM**2,
                }
                r._defer(iid, st.iid, _layers_class(nl), attrs, pix, cv, True)
                self.own_fns[iid] = self._sheet_own(ph1, float(nl), "k0")
            elif what[0] == "partner":
                partner_cov[pix] += cv
                film2[pix] += st.partner_layers * cv
                r.parent_of[st.partner_iid] = fid
                attrs = {
                    "kind": "stacked",
                    "phase": ph2,
                    "layers": st.partner_layers,
                    "twist_deg": st.hetero_attrs.get("twist_deg", 0.0),
                    "area_um2": abs(float(_shoelace(polys[k]))) / _UM**2,
                }
                r._defer(st.partner_iid, fid, "flake", attrs, pix, cv, True)
                self.own_fns[st.partner_iid] = self._sheet_own(ph2, float(st.partner_layers), "k2")
                self.own_need[st.partner_iid] = "bare"
                self.cover2 = partner_cov
            elif what[0] == "overlap":
                overlap_cov[pix] += cv
                iid = instance_id(self.w.key("stack_overlap"), st.iid)
                r.parent_of[iid] = st.iid
                attrs = dict(st.hetero_attrs, area_um2=abs(float(_shoelace(polys[k]))) / _UM**2)
                r._defer(iid, st.iid, "heterostack", attrs, pix, cv, True)
                self.own_fns[iid] = self._sheet_own(ph2, float(st.partner_layers), "k2")
                self.own_need[iid] = "first"
            else:
                nm, iid = what[2], what[3]
                residue[pix] += nm * cv
                r.parent_of[iid] = fid
                attrs = {
                    "kind": "tape",
                    "thickness_nm": nm,
                    "material": s.stack_residue_phase,
                    "area_um2": abs(float(_shoelace(polys[k]))) / _UM**2,
                }
                r._defer(iid, fid, "residue", attrs, pix, cv, False)
                self.own_fns[iid] = self._residue_own(s.stack_residue_phase, nm)
        np.minimum(cover, 1.0, out=cover)
        union = np.clip(cover + partner_cov - overlap_cov, 0.0, 1.0)
        self.mask = union
        self.base1 = np.zeros(n)
        self.sheet1 = union
        self.extra1 = extra
        if np.any(film2):
            self.film2 = film2
        if np.any(residue):
            self.residue = residue
        # the stacks' edges are film_edge parents of the association rules
        if "film_edge" in self.w.assoc_margin and stacks:
            from .films_on_grid import _line_parents

            m = max(st.poly.shape[0] for st in stacks)
            lines = np.stack(
                [
                    np.concatenate([st.poly, np.repeat(st.poly[-1:], m - st.poly.shape[0], axis=0)])
                    for st in stacks
                ]
            )
            hs = np.array([st.h for st in stacks], dtype=np.uint64)
            ids = np.array([st.iid for st in stacks], dtype=np.int64)
            r._add_parents(_line_parents("film_edge", hs, ids, films, lines, True, -1.0))

    def _stack_own(self, ph1: str) -> Callable:
        """A stack: its terraces' layers over its pixels, and its sheet's adsorbate."""
        s = self.s

        def fn(pix: np.ndarray, w: np.ndarray) -> dict[str, np.ndarray]:
            k0 = self._k["k0"][pix]
            ex = self.extra1[pix] if self.extra1 is not None else np.zeros(pix.size)
            out = {ph1: ex * k0}
            if s.adsorbate_nm_per_sheet > 0.0:
                out["hydrocarbon"] = s.adsorbate_nm_per_sheet * w * k0
            if s.residue_film_nm > 0.0:
                out["PMMA"] = s.residue_film_nm * w * self._k["k"][pix]
            return out

        return fn

    def _residue_own(self, phase: str, nm: float) -> Callable:
        d_out = self.r.d_out.ravel()

        def fn(pix: np.ndarray, w: np.ndarray) -> dict[str, np.ndarray]:
            return {phase: nm * w * d_out[pix]}

        return fn

    def stack_contains(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        out = np.zeros(x.shape, dtype=bool)
        for st in self.w.stacks:
            out |= _in_convex(st.poly, x, y)
            if st.partner is not None:
                out |= _in_convex(st.partner, x, y)
        return out

    # --- the point tests the film-borne features use ---------------------------------------

    def contains(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Whether the film is at world points (domains, stacks; everywhere otherwise)."""
        s = self.s
        if s.film_extent == "domains":
            return self.domain_contains(x, y)
        if s.film_extent == "flakes":
            return self.stack_contains(x, y)
        return np.ones(x.shape, dtype=bool)

    def bubble_ok(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Bubbles are kept except on the stacks drawn bubble-free."""
        out = np.ones(x.shape, dtype=bool)
        if self.s.film_extent != "flakes":
            return out
        for st in self.w.stacks:
            if st.bubble_free:
                out &= ~_in_convex(st.poly, x, y)
        return out

    def layers_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The film's layers at world points, both films together: a stack's terrace (and its
        partner flake), else the film's own layers (and a transferred second film's)."""
        s = self.s
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if s.film_extent == "flakes":
            out = np.zeros(x.shape, dtype=np.int64)
            for st in self.w.stacks:
                one = np.zeros(x.shape, dtype=np.int64)
                for reg, nl in zip(st.regions, st.region_layers, strict=True):
                    one = np.where(_in_convex(reg, x, y), np.maximum(one, nl), one)
                if st.partner is not None:
                    one = one + np.where(_in_convex(st.partner, x, y), st.partner_layers, 0)
                out = np.maximum(out, one)
            return out
        out = np.full(x.shape, int(self.w.layers), dtype=np.int64)
        if s.film_phase_2 and (
            s.film_extent == "continuous"
            or (s.film_extent == "domains" and s.hetero_mode == "stacked")
        ):
            out = out + np.where(self._stacked_at(x, y), int(s.film_layers_2), 0)
        return out

    def crumple_ok(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Crumples hang only from film no thicker than ``crumple_max_layers``."""
        m = self.s.crumple_max_layers
        if m <= 0 or x.size == 0:
            return np.ones(x.shape, dtype=bool)
        return self.layers_at(x, y) <= m

    def thin_share(self, max_layers: int) -> np.ndarray | None:
        """Each pixel's share of the film no thicker than ``max_layers`` (None: all of it)."""
        if max_layers <= 0:
            return None
        cache = getattr(self, "_thin", {})
        if max_layers in cache:
            return cache[max_layers]
        s = self.s
        n = self.n
        if s.film_extent == "flakes":
            thick = np.zeros(n)
            for st in self.w.stacks:
                for reg, nl in zip(st.regions, st.region_layers, strict=True):
                    if nl > max_layers:
                        pix, cv = self._cover_one(reg) if self._near(reg) else (None, None)
                        if pix is not None:
                            thick[pix] += cv
            mask = self.mask if self.mask is not None else np.ones(n)
            out = np.clip(1.0 - thick / np.maximum(mask, 1e-12), 0.0, 1.0)
        else:
            lay = int(self.w.layers)
            if lay > max_layers:
                out = np.zeros(n)
            else:
                out = np.ones(n)
                cov2 = getattr(self, "_cov2", None)
                if cov2 is not None and lay + int(s.film_layers_2) > max_layers:
                    out = 1.0 - np.clip(cov2, 0.0, 1.0)
        cache[max_layers] = out
        self._thin = cache
        return out

    def _near(self, poly: np.ndarray) -> bool:
        b = self.r.bounds
        return bool(
            poly[:, 0].max() > b[0]
            and poly[:, 0].min() < b[2]
            and poly[:, 1].max() > b[1]
            and poly[:, 1].min() < b[3]
        )

    # --- holes whose film tore -------------------------------------------------------------

    def _hole_tears(self) -> None:
        r, s, w = self.r, self.s, self.w
        two = bool(s.film_phase_2) and s.hole_film2_coupling < 1.0
        margin = w.assoc_margin.get("tear_edge", 0.0) if w.assoc else 0.0
        holes = r._hole_list(_MAX_HOLES, margin)
        f1, f2 = s.hole_film_intact_fraction, s.hole_film2_intact_fraction
        plo, phi = s.hole_film_partial_share
        pf = s.hole_film_partial_fraction
        if holes is None:
            # too many holes: the expected share of their film is gone, over their area
            gone = pf * 0.5 * (plo + phi) + (1.0 - pf)
            hs = r._hole_share()
            tear = self.thin_share(s.hole_tear_max_layers)
            if tear is not None:
                hs = hs * tear
            c = s.hole_film2_coupling if two else 1.0
            m1 = (1.0 - f1) * gone * hs
            r.removal += m1
            if two:
                self.rem1 = (1.0 - c) * m1
                self.rem2 = (1.0 - c) * (1.0 - f2) * gone * hs
            return
        x, y, rad, hh = holes
        if x.size == 0:
            return
        hv = hh.view(np.int64)
        hs1 = hash_ints(w.key("hole_film"), hv)
        u = uniform_cols(hs1, 4)
        torn1 = u[:, 0] >= f1
        share1 = np.where(u[:, 1] < pf, plo + (phi - plo) * u[:, 2], 1.0)
        psi1 = 2.0 * math.pi * u[:, 3]
        if two:
            hs2 = hash_ints(w.key("hole_film2"), hv)
            u2 = uniform_cols(hs2, 5)
            own2 = u2[:, 0] >= s.hole_film2_coupling
            torn2 = own2 & (u2[:, 1] >= f2)
            share2 = np.where(u2[:, 2] < pf, plo + (phi - plo) * u2[:, 3], 1.0)
            psi2 = 2.0 * math.pi * u2[:, 4]
        else:
            own2 = torn2 = np.zeros(x.size, dtype=bool)
            hs2 = hs1
            share2, psi2 = share1, psi1
        if s.hole_tear_max_layers > 0 and np.any(torn1 | torn2):
            q = np.flatnonzero(torn1 | torn2)
            thin = np.ones(x.size, dtype=bool)
            thin[q] = self.layers_at(x[q], y[q]) <= s.hole_tear_max_layers
            torn1 &= thin
            torn2 &= thin
        # holes whose removed film or edge lines may reach the view (a rim rolls back by up to
        # hole_tear_rim_retract_max of the radius, and a line reaches its width beyond)
        view = r._cull(x, y, rad * (1.0 + s.hole_tear_rim_retract_max) + w.base_reach_m)
        # the first film's tears (with the second's where they share it)
        q1 = np.flatnonzero(torn1)
        if q1.size:
            ok, film = r._on_film(x[q1], y[q1])
            q1, film = q1[ok], film[ok]
        if q1.size:
            group = np.where(own2[q1], "first", "both") if s.film_phase_2 else None
            self._tear_set(
                q1, x, y, rad, hs1, share1, psi1, film, view, group, treat=True, film2=False
            )
        q2 = np.flatnonzero(torn2 & view)
        if q2.size:
            film = r._film_ids(*w_cells(w, x[q2], y[q2]), np.ones(q2.size, dtype=bool))
            self._tear_set(
                q2, x, y, rad, hs2, share2, psi2, film, view, None, treat=False, film2=True
            )

    def _tear_set(
        self,
        q: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        rad: np.ndarray,
        hs: np.ndarray,
        share: np.ndarray,
        psi: np.ndarray,
        film: np.ndarray,
        view: np.ndarray,
        group: np.ndarray | None,
        treat: bool,
        film2: bool,
    ) -> None:
        """The removed film of torn holes ``q``: polygons (a disc, or the part beyond a
        straight or jagged tear line), retracted where an edge treatment rolled the edge, its
        lines, the tears' labels, and the tear-edge parents of the association rules."""
        r, s, w = self.r, self.s, self.w
        n = self.n
        lay = float(w.layers)
        cx, cy, rr, sh, ps = x[q], y[q], rad[q], share[q], psi[q]
        hq = hs[q]
        partial = sh < 1.0
        nseg = int(s.hole_tear_jag_segments)
        kin = nseg - 1
        M = _arc_count(float(rr.max()) / r.p)
        V = M + 1 + kin + 2
        alpha = np.where(partial, _chord_alpha(np.minimum(sh, 1.0)), math.pi)
        uj = uniform_cols(hash_ints(w.key("hole_jag"), hq.view(np.int64)), max(kin, 1))[:, :kin]
        seg = 2.0 * rr * np.sin(alpha) / nseg
        off = s.hole_tear_jag * seg[:, None] * (2.0 * uj - 1.0)
        polys = np.zeros((q.size, V, 2))
        chords: list[np.ndarray | None] = [None] * q.size
        k_open = np.flatnonzero(~partial)
        if k_open.size:
            polys[k_open] = _pad_to(_disc_polys(cx[k_open], cy[k_open], rr[k_open], M), V)
        k_part = np.flatnonzero(partial)
        if k_part.size:
            pp, ch = _segment_shapes(
                cx[k_part], cy[k_part], rr[k_part], alpha[k_part], ps[k_part], off[k_part], M
            )
            polys[k_part] = _pad_to(pp, V)
            for a, k in enumerate(k_part):
                chords[k] = ch[a]
        ids = instance_ids(hq) if not film2 else instance_ids(hq ^ np.uint64(0x2F11))
        inv = view[q]
        # edge treatments (resolved tears in the view): the torn edge retracted by the film the
        # lines hold, the lines along it
        ext_px = 2.0 * rr / r.p
        if treat:
            ut = uniform_cols(hash_ints(w.key("hole_edge"), hq.view(np.int64)), 6)
            cand = np.flatnonzero(
                inv & (ext_px >= _TREAT_HOLE_PX) & (ut[:, 0] < s.hole_tear_treated_fraction)
            )
            done: list[tuple[int, Any, np.ndarray, np.ndarray]] = []
            part_k, part_tr = [], []
            for k in cand:
                tr = w.treatment(ut[k, 1:4], {0})
                if tr is None or not r._drawn([tr]):
                    continue
                if partial[k]:
                    part_k.append(int(k))
                    part_tr.append(tr)
                elif tr.mu / lay <= s.hole_tear_rim_retract_max * rr[k]:
                    # a wholly torn hole's rim, rolled back along some sixths of it (a
                    # treatment holding more film than the rim gives is not drawn)
                    sides = r._treated_sides(ut[k, 4])
                    new, line = self._retract_rim(cx[k], cy[k], rr[k], M, tr, lay, sides, ut[k, 5])
                    done.append((int(k), tr, new, line))
            if part_k:
                # partly torn holes: the tear line moved back into the film by the film its
                # treatment holds (one with more than the hole's film left is not drawn)
                kk = np.array(part_k)
                d0 = rr[kk] * np.cos(alpha[kk]) - np.array([t.mu for t in part_tr]) / lay
                a2 = np.arccos(np.clip(d0 / rr[kk], -1.0, 1.0))
                newp, moved = _segment_shapes(cx[kk], cy[kk], rr[kk], a2, ps[kk], off[kk], M)
                nrm = np.stack([np.cos(ps[kk]), np.sin(ps[kk])], axis=-1)
                delta = np.array([t.delta for t in part_tr])
                lines = moved - delta[:, None, None] * nrm[:, None, :]  # + into the film
                for j in np.flatnonzero(d0 > -rr[kk]):
                    done.append((int(kk[j]), part_tr[j], newp[j], lines[j]))
            # the film the retraction removed is the film the lines hold, exactly
            old = np.abs(_shoelace(polys))
            groups: dict[int, list[tuple[int, Any, float, np.ndarray]]] = {}
            for k, tr, new, line in done:
                d_area = abs(float(_shoelace(new))) - float(old[k])
                ln = _polyline_len(line)
                if d_area <= 0.0 or ln <= 0.0:
                    continue
                polys[k] = _pad_to(new[None], V)[0]
                groups.setdefault(line.shape[0], []).append((k, tr, lay * d_area / ln, line))
            for items in groups.values():
                self._edge_lines(items, ids, film)
        area = np.abs(_shoelace(polys))
        ext = 2.0 * rr * 1.05
        sel = np.flatnonzero(inv)
        if sel.size:
            pix, cov, obj = self._pairs(polys[sel], area[sel], ext[sel])
            obj = sel[obj]
            if film2:
                rem2 = self.rem2 if self.rem2 is not None else np.zeros(n)
                np.add.at(rem2, pix, cov)
                self.rem2 = rem2
                c2 = self.cover2
                lab_w = cov * np.clip(c2[pix], 0.0, 1.0) if c2 is not None else cov * 0.0
            else:
                np.add.at(r.removal, pix, cov)
                if group is not None:
                    first = group[obj] == "first"
                    if np.any(first):
                        rem1 = self.rem1 if self.rem1 is not None else np.zeros(n)
                        np.add.at(rem1, pix[first], cov[first])
                        self.rem1 = rem1
                lab_w = cov
            lab = (ext / r.p >= _INSTANCE_PX)[obj] & (lab_w > 1e-6)
            phases = {
                "both": f"{s.film_phase}/{s.film_phase_2}",
                "first": s.film_phase,
                "second": s.film_phase_2,
            }

            def meta(k: int) -> tuple[str, dict[str, Any]]:
                attrs: dict[str, Any] = {
                    "over_hole": 1,
                    "hole_state": "partial" if partial[k] else "open",
                    "share": float(area[k] / (math.pi * rr[k] ** 2)),
                    "diameter_nm": float(2.0 * rr[k]) / _NM,
                    "area_um2": float(area[k]) / _UM**2,
                }
                if s.film_phase_2:
                    films = "second" if film2 else str(group[k]) if group is not None else "both"
                    attrs.update(films=films, phase=phases[films])
                return "tear", attrs

            self._defer_groups(pix[lab], lab_w[lab], obj[lab], ids, film, meta, False)
        # the torn edges are tear_edge parents of the association rules (also beyond the view,
        # within the children's margin)
        if treat and "tear_edge" in w.assoc_margin:
            from .films_on_grid import _line_parents

            box = np.stack(w._carrier.open_box(*w_cells(w, cx, cy)), axis=1).astype(np.float64)
            if k_open.size:
                rim = _disc_polys(cx[k_open], cy[k_open], rr[k_open], M)
                r._add_parents(
                    _line_parents(
                        "tear_edge", hq[k_open], ids[k_open], film[k_open], rim, True, -1.0,
                        box=box[k_open],
                    )
                )  # fmt: skip
            if k_part.size:
                lines = np.stack([chords[k] for k in k_part])
                r._add_parents(
                    _line_parents(
                        "tear_edge", hq[k_part], ids[k_part], film[k_part], lines, False, -1.0,
                        box=box[k_part],
                    )
                )  # fmt: skip

    def _edge_lines(
        self, items: list[tuple[int, Any, float, np.ndarray]], ids: np.ndarray, film: np.ndarray
    ) -> None:
        """Scrolls, curls and edge folds along torn hole edges (same vertex count), one batch:
        ``films_on_grid._Render._edge_line`` for many lines (never masked)."""
        r, w = self.r, self.w
        names = {"scroll": "scroll", "curl": "curled_edge", "fold": "fold"}
        verts = np.stack([it[3] for it in items])
        trs = [it[1] for it in items]
        mass = np.array([it[2] for it in items])
        eids = np.array([instance_id(w.key("hole_edge_line"), int(ids[it[0]])) for it in items])
        parents = np.array([int(film[it[0]]) for it in items], dtype=np.int64)
        metas = []
        for q, (tr, mu) in enumerate(zip(trs, mass, strict=True)):
            r.parent_of[int(eids[q])] = int(parents[q])
            attrs = dict(
                tr.attrs,
                line_mass_layer_nm=float(mu) / _NM,
                over_hole=1,
                line=1,
                edge=1,
                length_nm=_polyline_len(verts[q]) / _NM,
            )
            metas.append((names[tr.kind], attrs))
        r._line_batch(
            verts,
            mass,
            np.array([tr.width for tr in trs]),
            np.array([0.5 * (tr.profile.lo_m + tr.profile.hi_m) for tr in trs]),
            np.array([tr.scale for tr in trs]),
            lambda i: trs[i].profile,
            False,
            eids,
            parents,
            np.ones(len(items), dtype=bool),
            lambda i: metas[i],
        )

    def _retract_rim(
        self,
        cx: float,
        cy: float,
        r0: float,
        M: int,
        tr: Any,
        lay: float,
        sides: int,
        u: float,
    ) -> tuple[np.ndarray | None, np.ndarray]:
        """A wholly torn hole's rim moved back onto the support along ``sides`` sixths of it
        (the edge rolled there), and the treatment's line along it."""
        span = 2.0 * math.pi * min(max(sides, 1), 6) / 6.0
        a0 = 2.0 * math.pi * u
        d = tr.mu / lay
        rv = r0 * math.sqrt((2.0 * math.pi / M) / math.sin(2.0 * math.pi / M))
        step = 2.0 * math.pi / M
        t = a0 + np.arange(M) * step
        on = np.arange(M) * step <= span + 1e-12
        rad = np.where(on, rv + d, rv)
        ring = np.stack([cx + rad * np.cos(t), cy + rad * np.sin(t)], axis=1)
        if span < 2.0 * math.pi - 1e-9:
            # the rim steps out where the treated part starts and back where it ends
            a1 = a0 + span
            last_on = int(np.flatnonzero(on).max())
            start = np.array([[cx + rv * math.cos(a0), cy + rv * math.sin(a0)]])
            ins = np.array(
                [
                    [cx + (rv + d) * math.cos(a1), cy + (rv + d) * math.sin(a1)],
                    [cx + rv * math.cos(a1), cy + rv * math.sin(a1)],
                ]
            )
            poly = np.concatenate([start, ring[: last_on + 1], ins, ring[last_on + 1 :]])
        else:
            poly = ring
        k = max(math.ceil(M * span / (2.0 * math.pi)), 2) + 1
        aa = a0 + np.linspace(0.0, span, k)
        rl = rv + d + tr.delta  # + into the film: outward
        line = np.stack([cx + rl * np.cos(aa), cy + rl * np.sin(aa)], axis=1)
        return poly, line

    # --- crumpled bunches of the suspended film ---------------------------------------------

    def pending(self) -> list[tuple[np.ndarray, np.ndarray, Callable]]:
        """This module's film-borne features, tested on the film with the world's own:
        crumpled bunches of the suspended film (or their mean, beyond ``_MAX_FILL``)."""
        s, r = self.s, self.r
        if s.crumple_fill_share <= 0.0:
            return []
        if (
            s.crumple_net_density_um_per_um2 > 0.0
            or s.crumple_rim_band_nm > 0.0
            or _crumple.fill_shaped(s)
        ):  # ridge networks, a rim band, shaped bunches (worlds/_crumple.py)
            return _crumple.pending(self)
        irr = s.crumple_fill_irregularity
        mu, var = 1.0 - 0.5 * irr, irr * irr / 12.0
        lo, hi = (v * _UM for v in s.crumple_fill_size_um)
        mean_area = _SQRT3 / 2.0 * _mean_lu2(lo, hi) * (mu * mu - var)
        lam = -math.log(1.0 - s.crumple_fill_share) / mean_area
        gain = s.crumple_fill_centre_gain
        reach = 0.5 * hi * 2.0 / _SQRT3
        b = r.g.world_bounds(reach)
        area = (b[2] - b[0]) * (b[3] - b[1])
        if lam * (1.0 + gain) * area > _MAX_FILL:
            # too many to draw: their mean, over the suspended film, denser at holes' centres
            mean = (
                -math.log(1.0 - s.crumple_fill_share)
                * _mean_lu(*s.crumple_fill_layers)
                * self.w.layers
            )
            void = r._void_share() * self.film_share()
            prof = self._rho_profile(gain)
            add = mean * void * (prof if prof is not None else 1.0)
            thin = self.thin_share(s.crumple_max_layers)
            r.film_area += add * thin if thin is not None else add
            return []
        tx, ty = tiles_overlapping(b, _FILL_TILE_M)
        x, y, u, h = r._draw("crumple_fill", tx, ty, lam * (1.0 + gain), 9, _FILL_TILE_M)
        if x.size == 0:
            return []
        d = log_uniform(u[:, 0], lo, hi)
        vis = r._cull(x, y, 0.5 * d * 2.0 / _SQRT3)
        x, y, u, h, d = x[vis], y[vis], u[vis], h[vis], d[vis]
        sus = r._suspended(x, y)
        if gain > 0.0 and x.size:
            rho = self._rho_at(x, y)
            g = 1.0 + gain * (1.0 - 2.0 * np.minimum(rho, 1.0) ** 2)
            g = np.where(np.isfinite(rho), g, 1.0)
            sus &= u[:, 1] * (1.0 + gain) < g
        x, y, u, h, d = x[sus], y[sus], u[sus], h[sus], d[sus]
        if s.crumple_max_layers > 0 and x.size:
            ok = self.crumple_ok(x, y)
            x, y, u, h, d = x[ok], y[ok], u[ok], h[ok], d[ok]

        def finish(ok: np.ndarray, film: np.ndarray) -> None:
            if not np.any(ok):
                return
            xs, ys, us, hs_, ds = x[ok], y[ok], u[ok], h[ok], d[ok]
            hk = 0.5 * ds[:, None] * ((1.0 - irr) + irr * uniform_cols(hs_ ^ np.uint64(0xB0C4), 6))
            verts = _hexagons(xs, ys, us[:, 2] * (math.pi / 3.0), hk)
            area_ = _shoelace(verts)
            ext = 2.0 * hk.max(axis=1) * 2.0 / _SQRT3
            layers = log_uniform(us[:, 3], *s.crumple_fill_layers)

            def meta(k: int) -> tuple[str, dict[str, Any]]:
                return "wrinkle", {
                    "crumple": 1,
                    "bunch": 1,
                    "extra_layers": float(layers[k]),
                    "diameter_nm": float(ds[k]) / _NM,
                    "area_um2": float(area_[k]) / _UM**2,
                }

            ids = instance_ids(hs_)
            amount = layers * self.w.layers
            big = np.flatnonzero(ext / r.p >= RESOLVE_PX)
            for k in big:  # resolved bunches are labelled (with their own material)
                self.own_fns[int(ids[k])] = self._sheet_own(
                    s.film_phase, float(amount[k]), "k", float(layers[k])
                )
            if big.size:
                r._area_objects(
                    verts[big],
                    area_[big],
                    ext[big],
                    amount[big],
                    ids[big],
                    film[ok][big],
                    lambda k: meta(int(big[k])),
                    r.film_area,
                    True,
                )
            small = np.flatnonzero(ext / r.p < RESOLVE_PX)
            if small.size:  # a texture of the free film: its mass, no labels
                cxy = _centroids(verts[small])
                r._box_deposit(
                    small,
                    cxy[:, 0],
                    cxy[:, 1],
                    np.sqrt(np.abs(area_[small])),
                    amount[small],
                    r.film_area,
                    np.zeros(small.size, dtype=bool),
                    ext[small] / r.p,
                    ids,
                    film[ok],
                    meta,
                    True,
                )

        return [(x, y, finish)]

    def _hole_centres(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Distance from each world point to the centre of the support's hole holding it, over
        the hole's radius (inf where none is known: random holes, lacey, none)."""
        r, s = self.r, self.s
        out = np.full(x.shape, np.inf)
        if s.carrier == "window_grid":
            if x.size == 0:
                return out
            bx0, by0, bx1, by1 = float(x.min()), float(y.min()), float(x.max()), float(y.max())
            chip = self.w._carrier.chip
            for lat in chip.blocks:
                # a hexagonal block's halves both cover the whole block's box, so a point in
                # its margins finds its nearest hole of either half
                reg = lat.hull if lat.block_box is None else lat.block_box
                if reg[2] < bx0 or reg[0] > bx1 or reg[3] < by0 or reg[1] > by1:
                    continue
                near = (x >= reg[0]) & (x <= reg[2]) & (y >= reg[1]) & (y <= reg[3])
                if not np.any(near):
                    continue
                k = np.flatnonzero(near)
                fi = np.clip(np.round((x[k] - lat.x0) / lat.px), 0, lat.nx - 1)
                fj = np.clip(np.round((y[k] - lat.y0) / lat.py), 0, lat.ny - 1)
                d = np.hypot(x[k] - lat.x0 - fi * lat.px, y[k] - lat.y0 - fj * lat.py) / lat.r
                out[k] = np.minimum(out[k], d)
            gd = chip.glyph_dots  # the index glyphs' dots: each its own cell, a pitch across
            if gd is not None:
                half = chip.lattices[int(gd.lat[0])].region[2] - gd.x[0]
                for k, j, dist in gd.near(x, y, half):
                    inside = ((np.abs(x[k][:, None] - gd.x[j][None, :]) <= half)
                              & (np.abs(y[k][:, None] - gd.y[j][None, :]) <= half))  # fmt: skip
                    d = np.where(inside, dist / gd.r[j][None, :], np.inf)
                    out[k] = np.minimum(out[k], d.min(axis=1))
            return out
        if s.support == "holey" and _supports.lattice_plan(self.w) is not None:
            return _supports.lattice_hole_rho(r, x, y)  # support films: its own holes
        if s.support == "holey" and s.holes == "regular":
            a = s.hole_pitch_um * _UM
            rh = s.hole_diameter_um * _UM / 2
            ca, sa = math.cos(self.w.hole_angle), math.sin(self.w.hole_angle)
            dx, dy = x - self.w.hole_origin[0], y - self.w.hole_origin[1]
            uu = (ca * dx + sa * dy) / a
            vv = (-sa * dx + ca * dy) / a
            return np.hypot(uu - np.round(uu), vv - np.round(vv)) * a / rh
        del r
        return out

    def _rho_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self._hole_centres(x, y)

    def _rho_profile(self, gain: float) -> np.ndarray | None:
        """1 + gain (1 - 2 rho^2) at the pixel centres in holes at least _TREAT_HOLE_PX
        across (mean 1 over a hole), None where they are smaller."""
        if gain <= 0.0:
            return None
        r, s = self.r, self.s
        lattice = _supports.lattice_plan(self.w) if s.support == "holey" else None
        if s.carrier == "window_grid":
            lats = self.w._carrier.chip.lattices
            if not lats or 2.0 * min(lat.r for lat in lats) / r.p < _TREAT_HOLE_PX:
                return None
        elif lattice is not None:  # support films: the product's holes
            if 2.0 * min(min(e.hx, e.hy) for e in lattice.elements) / r.p < _TREAT_HOLE_PX:
                return None
        elif s.support != "holey" or s.holes != "regular":
            return None
        if (s.carrier != "window_grid" and lattice is None
                and s.hole_diameter_um * _UM / r.p < _TREAT_HOLE_PX):  # fmt: skip
            return None  # a few pixels a hole: the profile averages to 1 within each
        rho = self._hole_centres(r.X.ravel(), r.Y.ravel())
        return np.where(np.isfinite(rho), 1.0 + gain * (1.0 - 2.0 * np.minimum(rho, 1.0) ** 2), 1.0)

    # --- coats -----------------------------------------------------------------------------

    def _overlayer(self) -> np.ndarray | None:
        """The a-C overlayer's thickness per pixel (nm): per cell, coated with
        ``overlayer_fraction``, log-uniform in ``overlayer_nm``, mottled by
        ``overlayer_thickness_cv`` at ``overlayer_mottle_um`` (``overlayer_mottle_octaves``)."""
        r, s = self.r, self.s
        st = r.st
        if st.i.size == 0:
            return None
        u = uniform_cols(hash_ints(self.w.key("overlayer"), st.i, st.j), 2)
        coated = st.valid & (u[:, 0] < s.overlayer_fraction)
        if not np.any(coated):
            return None
        t = np.where(coated, log_uniform(u[:, 1], *s.overlayer_nm), 0.0)
        self.overlayer_cell = t
        cell = r.cell_px.ravel()
        coat = np.zeros(self.n)
        inc = cell >= 0
        coat[inc] = t[cell[inc]]
        if s.overlayer_thickness_cv > 0.0 and np.any(coat):
            seed = int(self.w.key("overlayer_mottle") & 0x7FFFFFFF)
            coat *= mottle(
                r.g,
                seed,
                s.overlayer_mottle_um * _UM,
                s.overlayer_thickness_cv,
                int(s.overlayer_mottle_octaves),
            )
        return coat

    # --- labels: the ROI attributes ---------------------------------------------------------

    def annotate(self, keep: np.ndarray, amounts: dict[str, np.ndarray]) -> None:
        """``suspended``, ``holes_spanned``, ``over_hole`` and ``pmma_nm`` on every film
        region; ``film_cover`` (and ``film_cover_2``) on holes; ``overlayer_nm`` and
        ``residue_nm`` on the cells' films; a flakes film's layers."""
        r, s = self.r, self.s
        void = r._void_share()
        pmma = amounts.get("PMMA")
        pmma = pmma.ravel().astype(np.float64) if pmma is not None else np.zeros(self.n)
        kf = np.clip(keep, 0.0, 1.0)
        k2 = None
        if s.film_phase_2 and self.cover2 is not None:
            k2 = np.clip(self.keep2(keep) * np.clip(self.cover2, 0.0, 1.0), 0.0, 1.0)
        regions = [
            inst for inst in r.instances if inst.cls in REGION_CLASSES and "line" not in inst.attrs
        ]
        holes = [inst for inst in r.instances if inst.cls == "hole"]
        for sel, is_hole in ((holes, True), (regions, False)):
            # an instance without pixels (a hole the view only grazes) has nothing to say
            for inst in sel:
                if inst.pixels.size == 0:
                    inst.attrs.update({"film_cover": 0.0} if is_hole else
                                      {"suspended": 0.0, "over_hole": 0, "pmma_nm": 0.0})  # fmt: skip
            sel = [inst for inst in sel if inst.pixels.size]
            if is_hole:
                holes = sel
            if not sel:
                continue
            sizes = np.array([inst.pixels.size for inst in sel])
            pix = np.concatenate([inst.pixels for inst in sel])
            wts = np.abs(np.concatenate([inst.weights for inst in sel])).astype(np.float64)
            starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
            tot = np.add.reduceat(wts, starts) if pix.size else np.zeros(len(sel))
            tot = np.where(tot > 0.0, tot, 1.0)
            if is_hole:
                cov = np.add.reduceat(wts * kf[pix], starts) / tot
                cov2 = np.add.reduceat(wts * k2[pix], starts) / tot if k2 is not None else None
                for k, inst in enumerate(sel):
                    inst.attrs["film_cover"] = round(float(cov[k]), 4)
                    if cov2 is not None:
                        inst.attrs["film_cover_2"] = round(float(cov2[k]), 4)
                continue
            sus = np.add.reduceat(wts * void[pix], starts) / tot
            mostly = np.add.reduceat(((void[pix] > 0.5) & (wts > 0.5)).astype(np.float64), starts)
            pm = np.add.reduceat(wts * pmma[pix], starts) / tot
            spanned = self._spanned(sel, holes, kf)
            for k, inst in enumerate(sel):
                inst.attrs["suspended"] = round(float(sus[k]), 4)
                if holes:
                    inst.attrs["holes_spanned"] = int(spanned[k])
                    inst.attrs["over_hole"] = int(spanned[k] > 0)
                else:
                    inst.attrs["over_hole"] = int(mostly[k] > 0)
                inst.attrs["pmma_nm"] = round(float(pm[k]), 4)
        oc = getattr(self, "overlayer_cell", None)
        fid = {int(f): q for q, f in enumerate(r.film_id)}
        for inst in r.instances:
            q = fid.get(inst.id)
            if q is None:
                continue
            if oc is not None:
                inst.attrs["overlayer_nm"] = float(oc[q])
                inst.attrs["overlayer_phase"] = s.overlayer_phase
            if s.residue_film_nm > 0.0:
                inst.attrs["residue_nm"] = s.residue_film_nm
            inst.attrs["film_extent"] = s.film_extent
            if s.film_phase_2:
                inst.attrs["phase_2"] = s.film_phase_2
            if s.film_extent == "flakes":
                # the film of a window or square is its stacks: say what they hold
                lo, hi = self.film_layers.get(inst.id, (0, 0))
                if hi > 0:
                    inst.cls = _layers_class(hi)
                    inst.attrs.update(layers=hi, layers_min=lo, kind="stacks")

    def _spanned(self, regions: list, holes: list, kf: np.ndarray) -> np.ndarray:
        """How many labelled holes each region spans: covers at least ``_SPANNED`` of the
        hole's area with intact film."""
        out = np.zeros(len(regions), dtype=np.int64)
        if not holes or not regions:
            return out
        hole_of = np.full(self.n, -1, dtype=np.int64)
        hw = np.zeros(self.n)
        for k, h in enumerate(holes):
            w = np.abs(h.weights).astype(np.float64)
            better = w > hw[h.pixels]
            hole_of[h.pixels[better]] = k
            hw[h.pixels[better]] = w[better]
        htot = np.bincount(hole_of[hole_of >= 0], hw[hole_of >= 0], minlength=len(holes))
        rk = np.repeat(np.arange(len(regions)), [inst.pixels.size for inst in regions])
        pix = np.concatenate([inst.pixels for inst in regions])
        wr = np.abs(np.concatenate([inst.weights for inst in regions])).astype(np.float64)
        hk = hole_of[pix]
        m = hk >= 0
        if not np.any(m):
            return out
        rk, pix, wr, hk = rk[m], pix[m], wr[m], hk[m]
        nh = len(holes)
        key = rk * nh + hk
        val = hw[pix] * np.minimum(np.minimum(wr, 1.0), kf[pix])
        if len(regions) * nh <= 4_000_000:
            got = np.bincount(key, val, minlength=len(regions) * nh).reshape(len(regions), nh)
            return np.sum(got >= _SPANNED * htot[None, :] + 1e-12, axis=1).astype(np.int64)
        uk, inv = np.unique(key, return_inverse=True)
        got = np.bincount(inv, val)
        span = got >= _SPANNED * htot[uk % nh] + 1e-12
        return np.bincount((uk // nh)[span], minlength=len(regions)).astype(np.int64)


def _boundaries(
    D: np.ndarray,
    P: np.ndarray,
    cnt: np.ndarray,
    tag: np.ndarray,
    nb_j: np.ndarray,
    cxy: np.ndarray,
    n_all: int,
) -> tuple[np.ndarray, ...] | None:
    """The boundaries between clipped domains (rows of ``D``, local polygons ``P``, edges along
    neighbour plane k tagged 6 + k, ``nb_j`` the neighbours): for each pair that shares one,
    its two rows and the segment both polygons hold (i1, i2, p0, p1), or None."""
    rows = np.flatnonzero(cnt > 0)
    if rows.size == 0:
        return None
    V = P.shape[1]
    k = np.arange(V)
    rr, kk = np.nonzero((tag[rows] >= 6) & (k[None, :] < cnt[rows][:, None]))
    if rr.size == 0:
        return None
    di = rows[rr]
    nxt = np.where(kk + 1 < cnt[di], kk + 1, 0)
    a = P[di, kk] + cxy[di]
    b = P[di, nxt] + cxy[di]
    dj_coll = nb_j[di, tag[di, kk] - 6]
    # the neighbour's index among the drawn domains (its clipped polygon), -1 if not drawn
    pos = np.full(n_all, -1, dtype=np.int64)
    pos[D] = np.arange(D.size)
    dj = pos[dj_coll]
    good = dj >= 0
    di, dj, a, b = di[good], dj[good], a[good], b[good]
    if di.size == 0:
        return None
    lo, hi = np.minimum(di, dj), np.maximum(di, dj)
    pair = lo * (D.size + 1) + hi
    order = np.lexsort((di, pair))
    pair, di, dj, a, b = pair[order], di[order], dj[order], a[order], b[order]
    first = np.flatnonzero((pair[:-1] == pair[1:]) & (di[:-1] < dj[:-1]))
    if first.size == 0:
        return None
    a1, b1, a2, b2 = a[first], b[first], a[first + 1], b[first + 1]
    t = b1 - a1
    ln = np.hypot(t[:, 0], t[:, 1])
    okl = ln > 0.0
    tu = t / np.where(okl, ln, 1.0)[:, None]
    s2a = np.sum((a2 - a1) * tu, axis=1)
    s2b = np.sum((b2 - a1) * tu, axis=1)
    s0 = np.maximum(0.0, np.minimum(s2a, s2b))
    s1 = np.minimum(ln, np.maximum(s2a, s2b))
    keep = okl & (s1 > s0)
    if not np.any(keep):
        return None
    p0 = a1[keep] + s0[keep, None] * tu[keep]
    p1 = a1[keep] + s1[keep, None] * tu[keep]
    return di[first][keep], dj[first][keep], p0, p1


def _zero_own(phase: str) -> Callable:
    """No material of its own (a grain among grains of the same film)."""

    def fn(pix: np.ndarray, w: np.ndarray) -> dict[str, np.ndarray]:
        return {phase: np.zeros(pix.size)}

    return fn


def _strip_profile(lo: float, hi: float, height: float) -> Any:
    """A flat strip of ``height`` over [lo, hi] across a line (a profile one side of it)."""
    w = hi - lo

    def density(s: np.ndarray) -> np.ndarray:
        return np.where((s >= lo) & (s <= hi), height, 0.0)

    def cumulative(s: np.ndarray) -> np.ndarray:
        return height * np.clip(np.asarray(s, dtype=np.float64) - lo, 0.0, w)

    return raster.Profile(lo, hi, density, cumulative, "strip")


def w_cells(world: Any, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The cells (i, j) holding world points (the world's carrier)."""
    return world._carrier.cell_of(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))


__all__ = [
    "CHIP_KEYS",
    "FILM_EXTENTS",
    "HETERO_MODES",
    "INT_FIELDS",
    "INT_RANGES",
    "REGION_CLASSES",
    "STR_FIELDS",
    "DomainModel",
    "Morph",
    "Stack",
    "active",
    "build_stacks",
    "chip_spec",
    "clip_convex",
    "domain_model",
    "domains_drawn",
    "extra_phases",
    "validate",
]
