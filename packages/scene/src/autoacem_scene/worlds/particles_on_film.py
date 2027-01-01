"""Nanoparticles, catalysts and powders drop-cast on TEM support films.

The most common sample class at a materials core facility: a
suspension dried on a grid, searched at low magnification for regions worth
imaging -- isolated particles, thin aggregate rims where lattice shows, particles
hanging over holes -- among thick agglomerates, drying patterns and residue.

What a world holds (every number a spec field, generic defaults; presets set priors):

- carrier and support: a mesh grid (``grid_material`` Cu, Au, Mo or Ni: a label, the
  bars are opaque whatever they are made of) or a SiNx chip, with holey a-C (random
  or lithographic holes), lacey a-C (ribbons ``lacey_strand_nm`` wide and, on a mesh,
  ``lacey_nm`` thick), or continuous a-C; on a lacey net optionally an ultrathin a-C
  film (``ultrathin_nm`` > 0, 2-5 nm) with a share of the openings left bare
  (``ultrathin_missing_fraction``, per opening; between a spanned and a bare opening
  with no strand between them its torn edge strays from the line between them by
  ``ultrathin_tear_roughness``); square-level broken support and the marks of
  earlier scans. These are the films world's carrier and support, rendered by a
  ``FilmsOnGrid`` with every film feature off (``base``): the same code, so the two
  worlds' carriers agree and neither world's output depends on the other's.
- primary particles: equivalent-sphere diameters log-normal (``particle_diameter_nm``
  median, ``particle_sigma`` log-sd, a share ``particle_size_correlation`` of the
  log-variance common to one aggregate; an isolated particle has the full spread), from
  ~2 nm to micrometres; shapes drawn by weight (``shape_<name>``: spheres, cubes and
  octahedra lying on a face, decahedra along their five-fold axis, rods, triangular or
  hexagonal plates, flat-topped irregular fragments with ``fragment_jitter`` outlines
  and ``fragment_bevel`` edges), each rendered from its own projected thickness;
  ``particle_coverage`` is their projected area, the shapes' own; material ``material``
  (any thickness phase: Au, Pt, Pd, Ag, Cu, CeO2, TiO2, ZnO, Fe3O4, SiO2, gamma_Al2O3,
  carbon_black ...), optionally a shell (``shell_material``, ``shell_fraction``,
  ``shell_nm``) and supported metal (``catalyst_material`` at ``catalyst_loading_wt``
  as particles of ``catalyst_diameter_nm`` on each support particle);
- aggregation: primaries form aggregates of N (log-normal ``aggregate_particles_*``,
  rounded, at least 1: N = 1 is an isolated particle), fractal with
  ``aggregate_df`` / ``aggregate_kf``; a share ``agglomerate_fraction`` of the
  aggregates is bound in agglomerates of ``agglomerate_aggregates_*`` aggregates
  (``agglomerate_df`` / ``agglomerate_kf``, compact), whose cores stack to
  micrometres (opaque-ish) while their rims stay thin; monolayer islands of
  close-packed particles (``island_*``);
- deposition: ``drop_count`` drops (none: an even deposit) of ``drop_radius_um``
  dried with a coffee ring at their edge (``coffee_ring_strength`` times the
  interior's density, ``coffee_ring_width_um`` wide, falling off over
  ``coffee_ring_falloff`` widths beyond it), a radial trend (``drop_centre_level``),
  ``outside_level`` beyond them; per square a log-normal density
  (``square_density_sigma``, a share ``square_density_corr_share`` of its variance
  smooth over ``square_density_corr_um``: neighbouring squares alike), empty squares
  (``square_empty_fraction``), a gradient across it (``square_gradient``) and more
  along its bars, where the meniscus pins (``bar_enrichment`` within
  ``bar_enrichment_um``, the square's mean kept); dense and sparse patches
  (``patch_*``); over holes, drying pulls particles to the rims: an object over a
  hole that reaches the support is held there (``hole_hold_fraction``), of the rest
  ``hole_keep_fraction`` stay suspended and ``hole_capture_fraction`` of those within
  ``hole_capture_um`` of a rim are drawn to it, coming to rest ``hole_rim_offset`` of
  their radius past it, the others are lost; broken-out support keeps nothing; on an
  ultrathin film everything stays;
- distractors: surfactant / ligand residue (a background film ``residue_film_nm`` up
  to ``residue_film_max`` times it, and halos round objects, ``residue_halo_*``, that
  merge where they crowd into a coat about ``residue_halo_stack`` halo thicknesses
  thick; both rest on the support, ``residue_hole_span`` of them over the openings),
  salt cubes
  from the buffer (``salt_*``, NaCl), dust and fibres (``dust_*``, ``fibre_*``),
  contamination marks and broken support (the carrier's);
- thick matter: particle, salt and dust matter beyond ``opaque_ug_cm2`` of mass
  thickness stops the beam (the map's ``opaque``, fading in from
  ``opaque_fade_start`` of it), so a micrometre grain or an agglomerate's core is dark
  in every channel rather than the brightest thing in HAADF;
- crystalline particles carry ``crystal`` (their phase, the key a future
  diffraction-contrast step looks up) and their in-plane orientation; no
  diffraction is rendered.

Instances (``labels.VOCABULARY``): grid > square > support > agglomerate >
aggregate or island > particle (an aggregate of one particle is that particle);
``coffee_ring`` and ``dust`` hang from the grid, ``salt_crystal`` from the support, a
``residue`` halo from what its aggregate hangs from (the support, or an agglomerate);
on an ultrathin film each lacey opening in view is a ``support_aC`` of kind
"ultrathin" or a ``hole`` of kind "lacey_opening". A particle records its
``diameter_nm`` (equivalent sphere), ``projected_diameter_nm``, ``shape``,
``material``, ``over_hole``, ``on_ultrathin``, ``at_rim`` and ``overhang_fraction``
(the share of it over an opening: a particle on a rim, half over vacuum, is the
classic place to image), ``nn_distance_nm`` (centre to centre, to the nearest particle
the view enumerated) and ``aggregate`` (the id of its aggregate, 0 for none);
aggregates their particle count, radius of gyration, ``diameter_nm`` (of the sphere
of their radius of gyration) and ``reach_nm`` (a bound on how far they reach);
agglomerates their aggregate count and the same sizes. Particle matter no particle,
aggregate, agglomerate or island label claims (a field's, a crowded film's
sub-clusters, particles beyond the label caps) is one ``particle`` instance with
``crowd`` 1 (COCO's iscrowd): the class map is right and an instance loss can ignore
it. Particle matter is a
``worlds.base.Footprint`` (thick objects imaged at their own thickness), so its
visibility is scored against the ring round it; residue halos record their own
material (``Instance.own``) and are scored on the contrast they add.

API:

- ``ParticlesOnFilmSpec`` (frozen dataclass), units in the field names; ``from_dict``
  rejects unknown keys and takes lists for ranges and numpy numbers; ``to_dict`` is its
  JSON-ready inverse. ``spec_key_problem(key)`` says why a preset key addresses nothing.
- ``ParticlesOnFilm(seed, spec)`` implementing ``worlds.base.World`` (``TAG``
  ``"particles_on_film"``), with ``placement_boxes()`` / ``placement_weights()``
  (squares, weighted toward deposits by ``placement_density_bias``),
  ``density_at(x, y)`` (aggregates per m^2 before the support decides),
  ``support_at(x, y)`` (whether the support holds an object there, how far the nearest
  support and rim lie) and ``availability(radius)`` (the share of objects of that
  radius drying leaves on an intact support, in expectation).

How it is done, and why:

- Every object is a hash of (seed, purpose, tile or parent, slot): views agree.
  Populations are split into size classes (aggregates by mass, a factor 8 a class;
  agglomerates by aggregate count; islands by area; salt by edge), each a Poisson
  process of its own, drawn per tile of a side chosen for its density (tens of
  objects a tile), thinned by the deposit density. A view decides per class: a class
  whose typical object is 1.5 px or more in radius is drawn object by object; smaller
  classes are drawn too while the view expects at most ``_ENUM_BUDGET`` such objects,
  and beyond that become a per-pixel Poisson field (count ~ Poisson(density x pixel
  area), drawn from the world's hash of the pixel's place on the view's lattice and
  its turn, so views on one lattice agree and no two pixels of a turned view share a
  draw; mass, covered area and residue halos the class means; a class half a pixel
  or more in radius spread over a box of its extent): the right granularity at the
  pixel, at a cost that follows the pixels, not the millions of particles a
  millimetre holds.
- Drying over the openings. Objects drawn one by one settle by the rules at their own
  point (``_Render._settle_exact``), except over random holes the films world renders
  as their mean (under a pixel, or too many), where an object smaller than the largest
  hole is kept by a hashed draw against ``availability`` of its size: world-anchored,
  so views agree. ``availability`` and the field's shares (``hole_outcomes``) come
  from the same rules over the openings' depths, measured once per world on a sample
  (``hole_stats``): a field keeps on its openings only what stays suspended and moves
  what a rim holds or draws onto the support within ``hole_capture_um``, so rims stay
  decorated and holes empty at every level of detail, with the same mass.
- Aggregates and agglomerates are halving trees (``_particles.expand``): the radius
  of gyration of every sub-cluster of m units is a (m / k_f)^(1 / D_f), the volume is
  divided top-down, and a view expands a tree only down to sub-clusters of 0.8 px in
  radius of gyration (deposited whole, as boxes of their extent with the area-weighted
  coverage 1 - exp(-particle area / box area)) and only where it reaches the view, so
  a 50 um agglomerate costs a 1 um view a few nodes and every level of detail holds
  the same mass. When the trees in a view hold more than ``_MAX_LEAVES`` particles
  (a crowded film of 1-3 px primaries), the trees of particles under
  ``_LEAF_RESOLVE_PX`` across stop at sub-clusters of a few particles instead (up to
  ``_LUMP_DOTS`` particles: that many particle-sized dots at hashed places in its
  extent; more: a round lump): the same mass in the same place, a bounded cost; their
  particles are then not labelled one by one (aggregates still are, the rest is the
  crowd).
- Particles under 0.75 px of reach are boxes of their projected area (exact overlap),
  up to 3 px spheres of it sampled at pixel centres, beyond that their own shape on
  2 x 2 samples per pixel under 5 px of reach (1 x 1 above, and for all of them when a
  view's shapes would need more than ``_MAX_SHAPE_SAMPLES`` samples), from 12 px on
  their window cut to the view with the outline's pixels supersampled; every stamp is
  normalised to the exact volume. Catalyst particles are drawn one by one where they
  span 0.7 px (at most ``_MAX_CATALYST`` a view), otherwise mixed into their support
  particle's footprint.
- Residue halos hold their exact volume at every pixel size: under a pixel in the
  pixel of their centre, otherwise stamped (see ``_Render._halos``); a field, and a
  sub-cluster of an agglomerate deposited whole, carry their aggregates' expected halos.
- All particle, salt and dust matter is one ``Footprint`` per pixel: covered share
  1 - (1 - resolved cover) exp(-unresolved cover), amounts per phase, so a sub-pixel
  particle and an agglomerate core are imaged at their own thickness.
- Labels: particles are labelled from 0.3 px across, at most
  ``_MAX_PARTICLE_INSTANCES`` a view (the largest first), aggregates at most
  ``_MAX_AGGREGATE_INSTANCES``; an aggregate's pixels are those it deposits most
  recently into (one owner per pixel), weighted by the pixel's covered share. A
  particle's ``nn_distance_nm`` counts the particles and unresolved sub-clusters the
  view drew, not a field's, so where a field holds the smallest objects it is an upper
  bound.

Optional features (every one off at the spec's defaults, so the world above is bit for bit
the same without them; each in a module of its own):

- habits (``_habits``): ``shape_rhombic_dodecahedron`` (ZIF-8, on a {110} face) and
  ``shape_coffin`` (ZSM-5; ``coffin_slab_fraction`` of them square-ended slabs, as
  perovskite platelets), appended to the shape draw with zero weight;
- dense spherical secondaries (``_secondaries``): ``agglomerate_sphere_fraction`` of the
  agglomerates are balls packed at ``agglomerate_packing`` (battery cathodes), crisp-edged,
  their outline's primaries drawn where they show; ``agglomerate_size_by`` "diameter" draws
  every agglomerate's count from a ball of ``agglomerate_sphere_diameter_um``;
- a shadowed grating replica (``_grating``, ``grating_*``) on a continuous support: the
  magnification standard's waffle or lines, its relief, shadow and walls area-averaged;
- a metal island film (``_island_film``, ``metal_film_*``): sputtered Au and the like as a
  field of islands of a size and coverage, its mean the deposited thickness;
- burn craters (``_burns``, ``burn_*``, class ``burn_crater``): laser burns in series a
  gap apart, a lobed core losing the deposit (and the film with all it held, sometimes), a
  raised or thinned rim, a heat-affected zone of coarsened cover and coarsened islands;
- beam-sensitive phases (``materials.CRITICAL_DOSE_E_A2``, or ``critical_dose_e_a2`` for the
  main material): their particles, aggregates, agglomerates and islands carry
  ``beam_sensitive`` and ``critical_dose_e_a2``.

The nanosheet class (``_sheets``, whose docstring says how): flexible sheets of a
layer phase (MXene, GO, LDH, g-C3N4, liquid-exfoliated TMDs) with outlines, integer layer
counts, edge folds, scrolls and curls, wrinkles, crumpling, restacked clusters, relations
(``sheet_associations``: wrinkles of folds, residue, LiF crystals, TiO2 on edges), deposited
by this world's drops and settled over its openings; labelled with the layer classes
(``kind`` "nanosheet"). Its fields are ``sheet_*``; at ``sheet_coverage`` 0 (the default) none
of it runs.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from .. import raster, texture
from ..materials import PHASES, beam_sensitive_attrs
from ..texture import _NODE_SCALE
from ..types import Grid, Instance, MaterialMap
from . import _burns, _grating, _habits, _island_film, _secondaries, _sheets  # _sheets: nanosheets
from . import _particles as P
from ._common import (
    _NM,
    _PER_100UM2,
    _UM,
    TILE_M,
    IntRange,
    Range,
    _check_field_types,
    _child_hash,
    _deposit_lines,
    _gauss,
    _in_convex,
    _Keyed,
    _pair,
    _plain_number,
    _RenderBase,
    _stamp_windows,
)
from .base import (
    CompactMaterialMap,
    Footprint,
    attach_to_present,
    hash_ints,
    instance_id,
    instance_ids,
    tiles_overlapping,
    uniform_cols,
)
from .films_on_grid import FilmsOnGrid, FilmsOnGridSpec

# ---------------------------------------------------------------------------------------------
# level of detail and caps (implementation, not specimen: no spec field)
# ---------------------------------------------------------------------------------------------

#: A tree node whose radius of gyration is at most this many pixels is deposited whole.
_STOP_RG_PX = 0.8
#: Particles a 512^2 view draws one by one from its aggregate trees, at most (about; in
#: proportion to its pixels): beyond it, the trees of particles under _LEAF_RESOLVE_PX
#: across stop at sub-clusters of a few particles (a crowded film of 1-3 px particles:
#: texture at the pixel, not 50,000 stamps).
_MAX_LEAVES = 15000
_LEAF_RESOLVE_PX = 3.0
#: A class whose typical object is at least this many pixels in radius is always drawn object
#: by object (its structure shows); smaller ones only within the budget below.
_RESOLVED_PX = 1.5
#: Particles under this reach (px) are boxes; from it to _SHAPE_PX round stamps; above, shapes.
_BOX_PX = 0.75
_SHAPE_PX = 3.0
#: Particles reaching this many pixels or more have the pixels their outline crosses
#: supersampled; from _CLIP_MAX_PX they are stamped on their window cut to the view.
_CLIP_PX = 12.0
_CLIP_MAX_PX = 64.0
#: Shape stamps take 2 x 2 samples a pixel under 5 px of reach while a view's shape stamps
#: need at most this many samples in all, one a pixel beyond (a 1 um view of 7,000 particles
#: 6 px across), and those under 5 px are round stamps when even that is more.
_MAX_SHAPE_SAMPLES = 1.5e6
#: Particles drawn by their shape whose areas in the view total more than this many views
#: (a stack many particles deep, where no one particle can be told apart) are stamped on a
#: grid coarse enough to bring them under it, and are not labelled one by one.
_MAX_STAMP_AREA = 6.0
#: Catalyst particles are drawn one by one from this diameter (px), up to this many a view.
_CATALYST_PX = 0.7
_MAX_CATALYST = 20000
#: Labels: particles from this projected diameter (px); caps per view (the largest first).
_PARTICLE_LABEL_PX = 0.3
_MAX_PARTICLE_INSTANCES = 1000
_MAX_AGGREGATE_INSTANCES = 600
_MAX_OTHER_INSTANCES = 200
#: Unresolved objects a view draws one by one (expected, per population); beyond, a field.
_ENUM_BUDGET = {"agg": 6000, "agl": 2000, "isl": 2000, "salt": 2000}
#: Of them, those under this radius (px) at most this many: a quarter-pixel object is a
#: count in its pixel, which the field draws at the cost of the pixels.
_TINY_PX = 0.25
_TINY_BUDGET = 400
#: A class whose tiles in a view would outnumber this (and its objects are unresolved) is a
#: field whatever its count: a sparse class of tiny objects in a wide view.
_MAX_TILES = 40000
#: Expected objects per tile at a class's highest density, and the tile sides allowed.
_TILE_TARGET = 16.0
_TILE_MIN_M = 0.0625e-6
_TILE_MAX_M = 512e-6
_DUST_TILE_M = 500e-6
#: Size classes: aggregates a factor 8 in mass apart, agglomerates and islands 4, salt 2 in
#: edge; at most this many on each side of the median; quadrature nodes per class.
_AGG_STEP = math.log(8.0)
_AGL_STEP = math.log(4.0)
_MAX_HALF_CLASSES = 10
_GL_NODES = 12
_GH_NODES = 9
#: A lone particle's within-aggregate size factor: its normal truncated at this many sd (the
#: reach bounds of the aggregate tables cover it).
_LONE_Z = 3.0
#: A lacey net's openings are measured on this many x this many points (``hole_stats``).
_HOLE_SAMPLES = 96
#: Ultrathin film: openings of this many px and more get their film per pixel and instances.
_UT_CELL_PX = 16.0
#: Particle matter no label claims becomes the crowd instance where it covers this much.
_CROWD_MIN = 0.02
#: A sub-cluster the leaf budget cut of at most this many particles is drawn as that many
#: dots of a particle's size (more: a round lump).
_LUMP_DOTS = 4
#: Fibres: polyline vertices.
_FIBRE_VERTS = 9
#: Octaves of the dense and sparse patches' fractal noise.
_PATCH_OCTAVES = 3
#: The field's coarse grid: the drop and patch factors are evaluated every this many pixels
#: at most (bilinear between), when their finest scale spans twice that.
_FIELD_COARSE_MAX = 8
#: The field's pixel keys: a view's first pixel centre this close below a cell's edge of the
#: world-anchored lattice (in pixels) counts in the cell above, so pixel centres on the edges
#: (round stage coordinates) take one index in every view; float error is ~1e-9 of a pixel.
_LATTICE_EDGE_PX = 2.0**-20

_CARRIERS = ("mesh", "chip")
_GRID_MATERIALS = ("Cu", "Au", "Mo", "Ni")
_SUPPORTS = ("holey", "lacey", "continuous")
_HOLES = ("regular", "random")
_SHAPE_FIELDS = tuple(f"shape_{n}" for n in P.SHAPES)

#: The films world's carrier and support fields this world forwards unchanged (same names
#: and meaning as ``FilmsOnGridSpec``), with ``support``; a lacey net is ``lacey_nm`` thick.
_BASE_FIELDS = (
    "carrier", "disc_diameter_um", "rim_width_um", "mesh_per_inch", "bar_width_um",
    "chip_windows", "chip_window_um", "chip_window_pitch_um", "support_nm", "membrane_nm",
    "support_thickness_cv", "support_mottle_cv", "support_mottle_um", "holes",
    "hole_diameter_um", "hole_pitch_um", "hole_open_fraction", "hole_diameter_cv",
    "lacey_cell_um", "lacey_strand_nm", "lacey_break_fraction", "square_broken_fraction",
    "contamination_per_square", "contamination_size_um", "contamination_nm",
    "contamination_thickness_scatter", "contamination_nested_fraction",
    "contamination_nested_deeper", "contamination_nested_ratio",
)  # fmt: skip
#: Every film feature of the films world off: it renders the carrier and support only.
_FILM_OFF: dict[str, Any] = {
    "square_film_missing_fraction": 1.0, "square_torn_fraction": 0.0,
    "bilayer_per_100um2": 0.0, "few_layer_per_100um2": 0.0, "multilayer_per_100um2": 0.0,
    "tear_per_100um2": 0.0, "fold_per_100um2": 0.0, "wrinkle_per_100um2": 0.0,
    "crumple_per_100um2": 0.0, "crumple_supported_per_100um2": 0.0,
    "pmma_cluster_per_100um2": 0.0, "bubble_per_100um2": 0.0, "particle_per_100um2": 0.0,
    "association_scale": 0.0,
}  # fmt: skip


# ---------------------------------------------------------------------------------------------
# the spec
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ParticlesOnFilmSpec:
    """Every number of a particles-on-film world, with generic defaults (no site constants).

    Lengths carry their unit in the name; rates are per 100 um^2 (per mm^2 for dust) of
    the drop's interior at its mean density; fractions are 0..1; ``(lo, hi)`` ranges are
    drawn log-uniformly per object. The carrier and support fields mean what they mean in
    ``FilmsOnGridSpec``.
    """

    # carrier and support (the films world's, forwarded)
    carrier: str = "mesh"
    grid_material: str = "Cu"
    disc_diameter_um: float = 3050.0
    rim_width_um: float = 250.0
    mesh_per_inch: float = 300.0
    bar_width_um: float = 25.0
    chip_windows: int = 3
    chip_window_um: float = 100.0
    chip_window_pitch_um: float = 300.0
    support: str = "holey"
    support_nm: float = 15.0
    membrane_nm: float = 20.0
    support_thickness_cv: float = 0.08
    support_mottle_cv: float = 0.05
    support_mottle_um: float = 1.0
    holes: str = "random"
    hole_diameter_um: float = 2.0
    hole_pitch_um: float = 4.0
    hole_open_fraction: float = 0.3
    hole_diameter_cv: float = 0.4
    lacey_cell_um: float = 3.0
    #: Lacey strand widths (the films world's field) and, on a mesh grid, their thickness:
    #: a lacey net is ribbons wider and thicker than a holey film (``support_nm`` there).
    lacey_strand_nm: Range = (60.0, 400.0)
    lacey_break_fraction: float = 0.2
    lacey_nm: float = 30.0
    #: An ultrathin continuous a-C film over a lacey net's openings (0: none; only on a lacey
    #: support), the share of the openings it does not span, and how far its torn edge
    #: strays from the line between two openings where no strand holds it (in openings).
    ultrathin_nm: float = 0.0
    ultrathin_missing_fraction: float = 0.05
    ultrathin_tear_roughness: float = 0.15
    square_broken_fraction: float = 0.03
    contamination_per_square: float = 0.2
    contamination_size_um: Range = (0.5, 20.0)
    contamination_nm: Range = (5.0, 50.0)
    contamination_thickness_scatter: float = 0.3
    contamination_nested_fraction: float = 0.3
    contamination_nested_deeper: float = 0.5
    contamination_nested_ratio: float = 3.0
    # the drop and how it dried
    drop_count: int = 1
    drop_radius_um: Range = (900.0, 2000.0)
    #: A drop's centre lies within this distance of the grid's centre.
    drop_offset_um: float = 400.0
    coffee_ring_strength: float = 3.0
    coffee_ring_width_um: Range = (20.0, 100.0)
    #: The ring's fall beyond the drop's edge, a share of its width.
    coffee_ring_falloff: float = 0.25
    #: Density at a drop's centre relative to its interior just inside the ring.
    drop_centre_level: float = 1.0
    #: Density outside every drop relative to a drop's interior.
    outside_level: float = 0.0
    square_empty_fraction: float = 0.05
    square_density_sigma: float = 0.5
    #: The share of the squares' log-density variance that is smooth across the grid (squares
    #: near each other alike), and the scale it varies over.
    square_density_corr_share: float = 0.5
    square_density_corr_um: float = 400.0
    #: Extra density along a square's bars (the meniscus pins there as the square dries):
    #: 1 + bar_enrichment x exp(-distance / bar_enrichment_um), the square's mean kept.
    bar_enrichment: float = 1.0
    bar_enrichment_um: float = 5.0
    #: Largest fractional change of the density across half a square (drawn 0..this each).
    square_gradient: float = 0.5
    #: Dense and sparse patches: the patch scale, the sparse share of the area, the sparse
    #: density relative to the dense, and the softness of the boundary (noise units).
    patch_um: float = 5.0
    patch_sparse_fraction: float = 0.3
    patch_sparse_level: float = 0.15
    patch_softness: float = 0.3
    #: Amplitude ratio of the patches' successive (halving) octaves: 0 one smooth octave.
    patch_roughness: float = 0.5
    # primary particles
    material: str = "Au"
    particle_diameter_nm: float = 20.0
    particle_sigma: float = 0.25
    particle_size_correlation: float = 0.5
    shape_sphere: float = 0.5
    shape_cube: float = 0.05
    shape_octahedron: float = 0.15
    shape_decahedron: float = 0.15
    shape_rod: float = 0.05
    shape_plate: float = 0.05
    shape_fragment: float = 0.05
    rod_aspect: Range = (2.0, 6.0)
    plate_aspect: Range = (4.0, 12.0)
    plate_triangle_fraction: float = 0.5
    fragment_aspect: Range = (1.0, 1.8)
    fragment_flatness: Range = (0.3, 0.8)
    #: A fragment's outline: vertex radii 1 +- this about its scale; its edge thins over this
    #: share of its radius (flat-topped, cut grains; 1 a cone).
    fragment_jitter: float = 0.3
    fragment_bevel: float = 0.3
    #: A thickness phase coating ``shell_fraction`` of the particles ("" for none: a preset
    #: may then draw any fraction).
    shell_material: str = ""
    shell_fraction: float = 0.0
    shell_nm: Range = (1.0, 5.0)
    #: Metal particles on every primary at ``catalyst_loading_wt`` ("" for none).
    catalyst_material: str = ""
    catalyst_loading_wt: float = 0.0
    catalyst_diameter_nm: float = 2.5
    catalyst_sigma: float = 0.25
    # aggregates and agglomerates
    #: The projected area of particles per unit area of a drop's interior at its mean density
    #: (aggregates per area follow from it and the aggregates' mean particle area).
    particle_coverage: float = 0.03
    aggregate_particles_median: float = 1.5
    aggregate_particles_sigma: float = 1.0
    aggregate_df: float = 1.8
    aggregate_kf: float = 1.3
    agglomerate_fraction: float = 0.05
    agglomerate_aggregates_median: float = 30.0
    agglomerate_aggregates_sigma: float = 0.8
    agglomerate_df: float = 2.5
    agglomerate_kf: float = 1.0
    # over holes
    hole_hold_fraction: float = 1.0
    hole_keep_fraction: float = 0.02
    hole_capture_fraction: float = 0.5
    #: Only objects within this distance of a rim are drawn to it by the drying meniscus.
    hole_capture_um: float = 0.5
    #: Where a captured object comes to rest: its centre this many of its radii past the rim
    #: (drawn per object; under 1 it overhangs the hole).
    hole_rim_offset: Range = (0.1, 0.8)
    # monolayer islands
    island_per_100um2: float = 0.02
    island_area_um2: Range = (0.05, 4.0)
    island_gap_nm: float = 2.0
    island_vacancy: float = 0.05
    island_roughness: float = 0.3
    #: Random displacement of an island's lattice sites, in pitches.
    island_jitter: float = 0.05
    # residue
    residue_film_nm: float = 0.3
    #: The film's thickest, in residue_film_nm (where the deposit is densest), and the share
    #: of it that spans the holes (a residue film mostly ruptures over vacuum).
    residue_film_max: float = 3.0
    residue_hole_span: float = 0.0
    residue_halo_fraction: float = 0.2
    residue_halo_um: Range = (0.01, 0.15)
    residue_halo_nm: Range = (1.0, 5.0)
    #: Overlapping halos merge into a coat at most about this many halo thicknesses thick.
    residue_halo_stack: float = 3.0
    # salt from the buffer
    salt_per_100um2: float = 0.1
    salt_square_fraction: float = 0.3
    salt_edge_nm: Range = (50.0, 1500.0)
    # dust and fibres
    dust_per_mm2: float = 3.0
    fibre_fraction: float = 0.3
    dust_size_um: Range = (2.0, 30.0)
    dust_flatness: Range = (0.2, 0.6)
    dust_aspect: Range = (1.0, 2.0)
    fibre_length_um: Range = (20.0, 400.0)
    fibre_diameter_um: Range = (0.5, 4.0)
    #: A fibre's turn between its polyline's segments, at most (radians).
    fibre_turn_rad: float = 0.25
    dust_material: str = "SiO2"
    fibre_material: str = "cellulose"
    # thick matter
    #: Particle, salt and dust matter thicker than this mass thickness (ug/cm^2) stops the
    #: beam (opaque: dark in every channel, as the films world's bars), fading in from
    #: ``opaque_fade_start`` of it: a micrometre grain is a dark blot, not the brightest
    #: thing in HAADF.
    opaque_ug_cm2: float = 400.0
    opaque_fade_start: float = 0.4
    # where views are centred
    placement_density_bias: float = 0.7
    # --- particles_on_film presets: habits, dense secondaries, a grating replica
    # and burn craters; every one off at these defaults, so the world above is unchanged ---
    #: Habit weights beside the shapes above (``_habits``): rhombic dodecahedra on a {110}
    #: face (ZIF-8), and coffin-shaped prisms (ZSM-5) or, with square ends, slabs (cuboids,
    #: perovskite platelets).
    shape_rhombic_dodecahedron: float = 0.0
    shape_coffin: float = 0.0
    #: A coffin's length over its width, its thickness over its width, the share of its half
    #: length each end tapers over, and the share of coffins with square ends (slabs).
    coffin_aspect: Range = (2.0, 5.0)
    coffin_flatness: Range = (0.4, 1.0)
    coffin_taper: Range = (0.1, 0.4)
    coffin_slab_fraction: float = 0.0
    #: The share of agglomerates that are dense spheres (battery secondaries: primaries
    #: packed into a ball, ``_secondaries``) rather than fractal clusters, and their packing
    #: fraction (the ball's radius follows from its members' volume).
    agglomerate_sphere_fraction: float = 0.0
    agglomerate_packing: float = 0.6
    #: How an agglomerate's aggregate count is drawn: "count" (the log-normal above) or
    #: "diameter" (a battery secondary's size: the count of a ball of a diameter log-uniform
    #: over ``agglomerate_sphere_diameter_um`` at the packing, for every agglomerate).
    agglomerate_size_by: str = "count"
    agglomerate_sphere_diameter_um: Range = (5.0, 15.0)
    #: A shadowed carbon grating replica on the support (``_grating``): its period (0: none),
    #: "waffle" (square blocks) or "lines", the lands' share of a period, the relief, how far
    #: the lands are filled (0: a conformal film, walls only; 1: solid), the shadowing metal
    #: ("" none) with its thickness on a lit flat, elevation and azimuth (from the lattice's
    #: first axis), the lattice's angle in the world, the share of blocks missing, and the
    #: lines' waviness (amplitude and scale).
    grating_period_nm: float = 0.0
    grating_kind: str = "waffle"
    grating_land_fraction: float = 0.5
    grating_relief_nm: float = 60.0
    grating_relief_fill: float = 0.0
    grating_shadow_material: str = "AuPd"
    grating_shadow_nm: float = 1.0
    grating_shadow_angle_deg: float = 30.0
    grating_shadow_azimuth_deg: float = 45.0
    grating_angle_deg: float = 0.0
    grating_missing_fraction: float = 0.0
    grating_waviness_nm: float = 0.0
    grating_waviness_um: float = 5.0
    #: Laser or beam burn craters (``_burns``): series per square (0: none), burns per series,
    #: the gap between neighbours' rims, the share of series laid in a row (the rest on a
    #: jittered lattice), a burn's diameter, aspect, lobes (their number, 3 a triangular burn,
    #: and strength), the share that takes the support film too (and all it held), the
    #: deposit's loss in the core, the rim's width (in radii), the share of raised rims (the
    #: rest thinned) and the rim's excess (or loss), the heat-affected zone's radius (in
    #: radii), its drop in covered area and its islands' coarsening, and the least distance
    #: from a burn's centre to a bar. The ranges are generic placeholders, not a site's
    #: values (the presets carry those, with sources).
    burn_series_per_square: float = 0.0
    burn_per_series: Range = (1.0, 5.0)
    burn_gap_um: Range = (2.0, 10.0)
    burn_row_fraction: float = 0.5
    burn_diameter_um: Range = (1.0, 5.0)
    burn_aspect: Range = (1.0, 1.5)
    burn_lobe_strength: Range = (0.02, 0.2)
    burn_lobes: int = 3
    burn_support_loss_fraction: float = 0.5
    burn_core_loss: Range = (0.8, 1.0)
    burn_rim_width: Range = (0.05, 0.2)
    burn_rim_raised_fraction: float = 0.5
    burn_rim_excess: Range = (0.2, 1.0)
    burn_haz_ratio: Range = (1.2, 2.0)
    burn_haz_coverage_drop: Range = (0.05, 0.3)
    burn_haz_coarsening: Range = (2.0, 5.0)
    burn_min_bar_um: float = 5.0
    #: A sputtered or evaporated metal island film over the support (``_island_film``): its
    #: metal ("" none), deposited thickness, the share of the support its islands cover,
    #: their size, how far an island's edge rises to its top (noise units), the finer
    #: octave's amplitude over the coarser's, and the share of the film spanning openings.
    #: Generic placeholders, not a particular specimen's film.
    metal_film_material: str = ""
    metal_film_nm: float = 3.0
    metal_film_coverage: float = 0.5
    metal_film_island_nm: float = 5.0
    metal_film_edge: float = 0.3
    metal_film_roughness: float = 0.5
    metal_film_over_holes: float = 0.0
    #: The main material's critical dose (e/A^2) for its labels: 0 takes
    #: ``materials.CRITICAL_DOSE_E_A2`` (none: not beam-sensitive); above 0 marks it
    #: beam-sensitive with this dose.
    critical_dose_e_a2: float = 0.0
    # --- nanosheets: the sheet class (``_sheets``, whose docstring says what each
    # field does); off at sheet_coverage 0, so the world above is bit for bit what it was ---
    #: Projected area of nanosheets per unit area of a drop's interior at its mean density
    #: (overlaps counted twice, as particle_coverage), their layer phase (with a unit layer in
    #: ``materials.LAYER_NM``) and how their layer count is drawn ("delaminated",
    #: "equipartition" or "platelet").
    sheet_coverage: float = 0.0
    sheet_material: str = "graphene"
    sheet_layer_model: str = "delaminated"
    #: The length L (longest dimension): log-normal median and log-sd; L / W log-uniform.
    sheet_length_um: float = 0.5
    sheet_length_sigma: float = 0.6
    sheet_lw_ratio: Range = (1.2, 3.0)
    #: Delaminated: the monolayer share and P(N + 1) / P(N) beyond it; equipartition: D_ML
    #: (nm), alpha and the log-sd of N at a given area; platelet: the thickness; at most
    #: this many layers in every model.
    sheet_monolayer_fraction: float = 0.8
    sheet_multilayer_ratio: float = 0.3
    sheet_dml_nm: float = 30.0
    sheet_area_exponent: float = 2.5
    sheet_layers_sigma: float = 0.5
    sheet_thickness_nm: Range = (10.0, 40.0)
    sheet_layers_max: int = 60
    #: Outline weights (polygon, irregular, disc, hexagon), a polygon's corners, the radial
    #: jitter, the share of irregular sheets with a torn notch and the share of the radius a
    #: notch takes (its neighbours lose half that); terraces: the share of multilayer sheets
    #: with a thinner edge band, its width (share of the radius) and the share of the
    #: layers that reach the edge.
    sheet_shape_polygon: float = 0.4
    sheet_shape_irregular: float = 0.5
    sheet_shape_disc: float = 0.1
    sheet_shape_hexagon: float = 0.0
    sheet_polygon_vertices: IntRange = (4, 8)
    sheet_edge_jitter: float = 0.15
    sheet_tear_fraction: float = 0.3
    sheet_tear_depth: Range = (0.4, 0.7)
    sheet_terrace_fraction: float = 0.0
    sheet_terrace_width_fraction: Range = (0.05, 0.2)
    sheet_terrace_edge_fraction: float = 0.5
    #: Bending rates are a monolayer's, falling as N^-k; none beyond the layer limit.
    sheet_bend_layer_exponent: float = 2.0
    sheet_bend_max_layers: int = 10
    #: Edge folds: the share of sheets folded, the mean folds (1-2), the flap's depth (share
    #: of the extent across the fold) and the shortest sheet that folds.
    sheet_fold_fraction: float = 0.0
    sheet_folds_mean: float = 1.2
    sheet_fold_flap_fraction: Range = (0.05, 0.4)
    sheet_fold_min_um: float = 0.2
    #: Scrolled and curled edges: shares of sheets, the share of the outline, a scroll's
    #: diameter and turns, a curl's diameter; the share of sheets rolled whole. (A sheet has
    #: one edge treatment: a fold, a scroll or a curl; shares of the three that sum past 1
    #: are scaled to sum to 1.)
    sheet_scroll_fraction: float = 0.0
    sheet_curl_fraction: float = 0.0
    sheet_scroll_edge_fraction: Range = (0.1, 0.4)
    sheet_scroll_diameter_nm: Range = (20.0, 200.0)
    sheet_scroll_turns: IntRange = (1, 6)
    sheet_curl_diameter_nm: Range = (50.0, 200.0)
    sheet_full_scroll_fraction: float = 0.0
    #: Wrinkles per um^2 of a monolayer, their length (share of L), height, turn per segment
    #: and width over height (0: the films world's 3 nm standing line); crumpling: the share
    #: crumpled, projected over true area, a ridge's length (share of L), its turn per
    #: segment and the ridges per square of a ridge's length; the share of sheets resting
    #: across a rim crumpled there.
    sheet_wrinkle_per_um2: float = 0.0
    sheet_wrinkle_length_fraction: Range = (0.2, 0.8)
    sheet_wrinkle_height_nm: Range = (2.0, 20.0)
    sheet_wrinkle_turn_deg: float = 10.0
    sheet_wrinkle_width_ratio: float = 0.0
    sheet_crumple_fraction: float = 0.0
    sheet_crumple_area_ratio: Range = (0.3, 0.8)
    sheet_crumple_ridge_fraction: Range = (0.15, 0.4)
    sheet_crumple_ridge_turn_deg: float = 35.0
    sheet_crumple_ridge_density: float = 2.0
    sheet_overhang_crumple_fraction: float = 0.0
    #: Restacking: the share of sheets in clusters, their count (median, log-sd), a member's
    #: distance from the centre (share of its L), the clusters' coffee-ring enrichment;
    #: unexfoliated chunks (share of single units, size over a sheet's, layers).
    sheet_cluster_fraction: float = 0.0
    sheet_cluster_sheets_median: float = 5.0
    sheet_cluster_sheets_sigma: float = 0.8
    sheet_cluster_offset_fraction: Range = (0.1, 0.6)
    sheet_cluster_ring_enrichment: float = 1.0
    sheet_chunk_fraction: float = 0.0
    sheet_chunk_size_factor: Range = (2.0, 5.0)
    sheet_chunk_layers: Range = (30.0, 300.0)
    #: Drying: the coffee ring's strength for sheets over the spec's; of the sheets landing
    #: wholly within an opening the share drawn to its rim (the rest fall through), and where
    #: they rest (centre this many radii past the rim; under 1 overhangs).
    sheet_coffee_ring_scale: float = 1.0
    sheet_bridge_fraction: float = 0.5
    sheet_bridge_offset: Range = (0.2, 0.9)
    #: Relations (``_sheets.SheetRule``; dotted keys ``sheet_associations.<rule>.<field>``),
    #: their rates' scale and how many generations of children wrinkles have.
    sheet_association_scale: float = 1.0
    sheet_association_generations: int = 2
    sheet_associations: tuple[_sheets.SheetRule, ...] = _sheets.DEFAULT_RULES

    def __post_init__(self) -> None:
        for f in fields(self):
            if f.name == _sheets.FIELD:  # nanosheets (2026-10-15): rules, not a range
                object.__setattr__(self, f.name, _sheets.rules(getattr(self, f.name)))
                continue
            v = _plain_number(getattr(self, f.name))
            object.__setattr__(self, f.name, tuple(v) if isinstance(v, list) else v)
        _validate(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> ParticlesOnFilmSpec:
        """A spec from a mapping of field values; unknown keys are an error."""
        d = _sheets.merge_dotted(dict(d or {}))  # nanosheets: sheet_associations.<rule>...
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - names)
        if unknown:
            raise ValueError(
                f"unknown ParticlesOnFilmSpec field(s): {', '.join(unknown)}; "
                f"known: {', '.join(sorted(names))}"
            )
        return cls(**{k: _pair(_plain_number(v)) for k, v in d.items()})

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-serialisable values (ranges as lists), the inverse of ``from_dict``."""
        out: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            out[f.name] = list(v) if isinstance(v, tuple) else v
            if f.name == _sheets.FIELD:  # nanosheets (2026-10-15): rules as JSON
                out[f.name] = _sheets.rules_dict(v)
        return out

    @property
    def ultrathin(self) -> bool:
        """Whether an ultrathin film spans the lacey net's openings."""
        return self.support == "lacey" and self.ultrathin_nm > 0.0

    def base_spec(self) -> FilmsOnGridSpec:
        """The films world that renders this world's carrier and support (no film)."""
        kw = {k: getattr(self, k) for k in _BASE_FIELDS}
        kw["support"] = self.support
        if kw["support"] == "lacey":
            kw["support_nm"] = self.lacey_nm  # the strands' own thickness (a chip: membrane_nm)
        return FilmsOnGridSpec(**kw, **_FILM_OFF)


def spec_key_problem(key: str) -> str | None:
    """Why ``key`` addresses nothing in a ParticlesOnFilmSpec, or None (a generator checks a
    preset's keys with it)."""
    if str(key) in {f.name for f in fields(ParticlesOnFilmSpec)}:
        return None
    if "." in str(key):  # nanosheets (2026-10-15): sheet_associations.<rule>[.<field>]
        return _sheets.key_problem(str(key))
    return f"unknown ParticlesOnFilmSpec field {key!r}"


_STR_FIELDS = ("carrier", "grid_material", "support", "holes", "material", "shell_material",
               "catalyst_material", "dust_material", "fibre_material")  # fmt: skip
_STR_FIELDS += ("grating_kind", "grating_shadow_material", "metal_film_material",
                "agglomerate_size_by")  # particles_on_film presets
_INT_FIELDS = ("chip_windows", "drop_count")
_INT_FIELDS += ("burn_lobes",)  # particles_on_film presets


def _validate(s: ParticlesOnFilmSpec) -> None:
    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise ValueError(msg)

    _check_field_types(s, _STR_FIELDS + _sheets.STR_FIELDS, _INT_FIELDS + _sheets.INT_FIELDS,
                       skip=(_sheets.FIELD,))  # nanosheets (2026-10-15): the sheet fields
    need(s.carrier in _CARRIERS, f"carrier must be one of {_CARRIERS}")
    need(s.grid_material in _GRID_MATERIALS, f"grid_material must be one of {_GRID_MATERIALS}")
    need(s.support in _SUPPORTS, f"support must be one of {_SUPPORTS}")
    need(s.holes in _HOLES, f"holes must be one of {_HOLES}")
    for name in ("material", "dust_material", "fibre_material"):
        key = getattr(s, name)
        need(key in PHASES and PHASES[key].unit == "nm",
             f"{name} {key!r} must be a thickness phase; known: {sorted(PHASES)}")  # fmt: skip
    for name in ("shell_material", "catalyst_material"):
        key = getattr(s, name)
        need(key == "" or (key in PHASES and PHASES[key].unit == "nm"),
             f"{name} {key!r} must be '' or a thickness phase")  # fmt: skip
    for name in (
        "particle_diameter_nm", "aggregate_kf", "agglomerate_kf", "agglomerate_aggregates_median",
        "lacey_nm",
        "aggregate_particles_median", "patch_um", "catalyst_diameter_nm",
        "square_density_corr_um", "bar_enrichment_um", "opaque_ug_cm2", "residue_film_max",
        "coffee_ring_falloff", "fragment_bevel", "residue_halo_stack",
    ):  # fmt: skip
        need(getattr(s, name) > 0, f"{name} must be > 0")
    for name in (
        "ultrathin_nm", "drop_offset_um", "coffee_ring_strength", "drop_centre_level",
        "hole_capture_um",
        "outside_level", "square_density_sigma", "square_gradient", "particle_sigma",
        "particle_coverage", "aggregate_particles_sigma", "agglomerate_aggregates_sigma",
        "island_per_100um2", "island_gap_nm", "residue_film_nm", "salt_per_100um2",
        "dust_per_mm2", "catalyst_sigma", "patch_softness", *_SHAPE_FIELDS,
        "bar_enrichment", "island_jitter", "fibre_turn_rad", "ultrathin_tear_roughness",
    ):  # fmt: skip
        need(getattr(s, name) >= 0, f"{name} must be >= 0")
    for name in (
        "ultrathin_missing_fraction", "square_empty_fraction", "patch_sparse_fraction",
        "patch_sparse_level", "patch_roughness", "particle_size_correlation",
        "plate_triangle_fraction",
        "shell_fraction", "agglomerate_fraction", "hole_hold_fraction", "hole_keep_fraction",
        "hole_capture_fraction", "island_vacancy", "residue_halo_fraction",
        "salt_square_fraction", "fibre_fraction", "placement_density_bias",
        "square_density_corr_share", "residue_hole_span", "fragment_bevel",
    ):  # fmt: skip
        need(0.0 <= getattr(s, name) <= 1.0, f"{name} must lie in [0, 1]")
    # upper bounds: beyond them a view would draw millions of objects one by one
    for name, hi in (("drop_centre_level", 20.0), ("outside_level", 5.0),
                     ("coffee_ring_strength", 100.0), ("salt_per_100um2", 100.0),
                     ("island_per_100um2", 100.0), ("dust_per_mm2", 1e4), ("bar_enrichment", 20.0),
                     ("residue_film_max", 20.0), ("coffee_ring_falloff", 5.0),
                     ("island_jitter", 0.3), ("fibre_turn_rad", 1.5), ("fragment_jitter", 0.9),
                     ("ultrathin_tear_roughness", 0.5), ("ultrathin_nm", 50.0)):  # fmt: skip
        need(getattr(s, name) <= hi, f"{name} must be <= {hi}")
    need(0.0 <= s.fragment_jitter, "fragment_jitter must be >= 0")
    need(0.0 <= s.opaque_fade_start < 1.0, "opaque_fade_start must lie in [0, 1)")
    need(s.support_mottle_um >= 0.05, "support_mottle_um must be >= 0.05")
    need(s.hole_rim_offset[0] >= 0.0 and s.dust_aspect[0] >= 1.0,
         "hole_rim_offset must be >= 0 and dust_aspect >= 1")  # fmt: skip
    need(0.0 <= s.catalyst_loading_wt < 0.95, "catalyst_loading_wt must lie in [0, 0.95)")
    need(sum(getattr(s, f) for f in _SHAPE_FIELDS) > 0, "the shape weights must not all be 0")
    need(1.0 <= s.aggregate_df <= 3.0, "aggregate_df must lie in [1, 3]")
    need(1.0 <= s.agglomerate_df <= 3.0, "agglomerate_df must lie in [1, 3]")
    need(s.particle_sigma <= 1.5, "particle_sigma (log-sd) must be <= 1.5")
    need(s.particle_coverage <= 10.0, "particle_coverage must be <= 10 (layers of particles)")
    need(s.aggregate_particles_sigma <= 3.0, "aggregate_particles_sigma must be <= 3")
    need(s.agglomerate_aggregates_sigma <= 3.0, "agglomerate_aggregates_sigma must be <= 3")
    need(s.square_density_sigma <= 2.0, "square_density_sigma must be <= 2")
    need(s.island_roughness <= 0.6 and s.island_roughness >= 0.0,
         "island_roughness must lie in [0, 0.6]")  # fmt: skip
    need(0 <= s.drop_count <= 8, "drop_count must lie in [0, 8]")
    need(s.rod_aspect[0] >= 1.0 and s.plate_aspect[0] >= 1.0 and s.fragment_aspect[0] >= 1.0,
         "rod_aspect, plate_aspect and fragment_aspect must be >= 1")  # fmt: skip
    need(s.fragment_flatness[1] <= 1.0 and s.dust_flatness[1] <= 1.0,
         "fragment_flatness and dust_flatness (thickness / size) must be <= 1")  # fmt: skip
    if s.drop_count:
        need(s.drop_radius_um[0] > 2.0 * s.coffee_ring_width_um[1],
             "drop_radius_um must exceed twice coffee_ring_width_um")  # fmt: skip
    s.base_spec()  # the carrier and support fields, checked by the films world
    _validate_presets_fields(s)  # particles_on_film presets (2026-10-15)
    _sheets.validate(s)  # nanosheets (2026-10-15)


# ---------------------------------------------------------------------------------------------
# size classes
# ---------------------------------------------------------------------------------------------


@dataclass
class _Classes:
    """One population's size classes: bounds in its standard variable (z, or log size),
    probability, expected volume and projected particle area of an object, a typical and
    a largest reach, and the tile side each class is drawn in."""

    lo: np.ndarray
    hi: np.ndarray
    p: np.ndarray
    mass: np.ndarray
    area: np.ndarray
    r_mid: np.ndarray
    r_hi: np.ndarray
    tile: np.ndarray

    @property
    def n(self) -> int:
        return int(self.p.size)


def _normal_bounds(sigma: float, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Class bounds in z (standard units) for a log-normal of log-sd ``sigma``, classes
    ``step`` apart in the log, open-ended at both ends."""
    if sigma < 1e-9:
        return np.array([-math.inf]), np.array([math.inf])
    dz = step / sigma
    half = int(min(_MAX_HALF_CLASSES, max(0, math.ceil(4.0 / dz - 0.5))))
    inner = (np.arange(-half, half) + 0.5) * dz
    lo = np.concatenate([[-math.inf], inner])
    hi = np.concatenate([inner, [math.inf]])
    return lo, hi


def _class_nodes(lo: float, hi: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Quadrature in z over one class: (nodes, weights summing to 1, probability)."""
    p = P.norm_cdf(hi) - P.norm_cdf(lo)
    a, b = max(lo, -7.0), min(hi, 7.0)
    x, w = np.polynomial.legendre.leggauss(_GL_NODES)
    z = 0.5 * (b - a) * x + 0.5 * (a + b)
    wz = w * np.exp(-0.5 * z * z)
    return z, wz / max(wz.sum(), 1e-300), p


def _tile_for(rate_max_m2: float) -> float:
    """A tile side (a power of two of micrometres) holding ~_TILE_TARGET objects at
    ``rate_max_m2``."""
    if rate_max_m2 <= 0.0:
        return _TILE_MAX_M
    t = math.sqrt(_TILE_TARGET / rate_max_m2) / _UM
    t = 2.0 ** round(math.log2(max(t, 1e-6)))
    return float(min(max(t * _UM, _TILE_MIN_M), _TILE_MAX_M))


def _trunc_exp_mean(t: float, z: float) -> float:
    """E[exp(t Z)] for Z a standard normal truncated to [-z, z]."""
    if t == 0.0:
        return 1.0
    num = P.norm_cdf(z - t) - P.norm_cdf(-z - t)
    return math.exp(0.5 * t * t) * num / (P.norm_cdf(z) - P.norm_cdf(-z))


def _log_uniform_moment(a: float, b: float, k: float) -> float:
    """E[x^k] for x log-uniform on [a, b]."""
    if b <= a * (1 + 1e-12):
        return a**k
    return (b**k - a**k) / (k * math.log(b / a))


# ---------------------------------------------------------------------------------------------
# the world
# ---------------------------------------------------------------------------------------------


def _density_g_cm3(key: str) -> float:
    """Mass density of a thickness phase from its composition (atoms per A^2 per nm)."""
    from ..materials import ATOMIC_WEIGHT

    grams = sum(n * ATOMIC_WEIGHT[z] for z, n in PHASES[key].composition) / 6.02214076e23
    return grams / 1e-23  # per A^2 x 1 nm = 1e-16 cm^2 x 1e-7 cm


class _BaseDraw(_RenderBase):
    """``_RenderBase._draw`` bound to the films world (its hashed holes, per tile)."""

    def __init__(self, world: FilmsOnGrid) -> None:
        self.w = world


class ParticlesOnFilm(_Keyed):
    """A seeded particles-on-film specimen (see the module docstring); implements ``World``."""

    TAG = "particles_on_film"

    def __init__(
        self, seed: int, spec: ParticlesOnFilmSpec | Mapping[str, Any] | None = None, *,
        tag: str = TAG, base_tag: str = "films_on_grid",
    ) -> None:  # fmt: skip
        if spec is None:
            spec = ParticlesOnFilmSpec()
        elif isinstance(spec, Mapping):
            spec = ParticlesOnFilmSpec.from_dict(spec)
        self.seed = int(seed)
        self.tag = tag
        self.spec = s = spec
        self._k: dict[str, int] = {}
        #: The films world rendering the carrier and support (every film feature off). Its
        #: grid, squares, holes, nets and contamination hash under ``base_tag``, the films
        #: world's tag, not this world's (legacy bytes).
        self.base = FilmsOnGrid(self.seed, s.base_spec(), tag=base_tag)
        self.support_phase = "a-C" if s.carrier == "mesh" else "SiNx"
        self.grid_id = instance_id(self.base.key("grid"), 0)
        # compact phases: what particles, salt and dust are made of
        names = [s.material]
        if s.shell_material and s.shell_fraction > 0.0:
            names.append(s.shell_material)
        if s.catalyst_material and s.catalyst_loading_wt > 0.0:
            names.append(s.catalyst_material)
        if s.salt_per_100um2 > 0.0:
            names.append("NaCl")
        if s.dust_per_mm2 > 0.0:
            names.append(s.dust_material)
            if s.fibre_fraction > 0.0:
                names.append(s.fibre_material)
        names += _sheets.compact_phases(s)  # nanosheets (2026-10-15): their crystals, grains
        self.compact_phases: tuple[str, ...] = tuple(dict.fromkeys(names))
        self._shapes_cdf = np.cumsum([getattr(s, f) for f in _SHAPE_FIELDS], dtype=np.float64)
        self._shapes_cdf /= self._shapes_cdf[-1]
        # catalyst: metal volume per unit support volume
        self.catalyst_ratio = 0.0
        if s.catalyst_material and s.catalyst_loading_wt > 0.0:
            wt = s.catalyst_loading_wt
            self.catalyst_ratio = (wt / (1.0 - wt)) * _density_g_cm3(s.material) / _density_g_cm3(
                s.catalyst_material
            )
        self._drops()
        self._bar_setup()
        self._size_model()
        self._broken_polys: dict[tuple[int, int], np.ndarray] = {}
        self._damage: Any = None
        self._holes: tuple[float, np.ndarray, np.ndarray] | None = None
        self._rho: dict[str, float] = {}
        self._hole_cache: dict[tuple[int, int], tuple[np.ndarray, ...]] = {}
        self._placement: tuple[np.ndarray, np.ndarray] | None = None
        #: nanosheets (2026-10-15): the sheets' model, None while they are off
        self.sheets = _sheets.SheetModel(self) if s.sheet_coverage > 0.0 else None

    # --- World protocol -----------------------------------------------------------------

    def phases(self) -> tuple[str, ...]:
        keys = [self.support_phase]
        if self.spec.ultrathin:
            keys.append("a-C")
        keys.append("hydrocarbon")
        keys += list(self.compact_phases)
        if self.spec.grating_period_nm > 0.0:  # particles_on_film presets: the grating
            keys += ["a-C", self.spec.grating_shadow_material] if (
                self.spec.grating_shadow_material) else ["a-C"]
        if self.spec.metal_film_material:  # particles_on_film presets: an island film
            keys.append(self.spec.metal_film_material)
        keys += _sheets.phases(self.spec)  # nanosheets (2026-10-15)
        return tuple(dict.fromkeys(keys))

    def extent_m(self) -> tuple[float, float, float, float]:
        return self.base.extent_m()

    def render(self, grid: Grid) -> MaterialMap:
        return _Render(self, grid).run_and_release()

    # --- where things are ---------------------------------------------------------------

    def cell_of(self, x_m: Any, y_m: Any) -> tuple[np.ndarray, np.ndarray]:
        """Indices (i, j) of the square (mesh) or window (chip) holding world points."""
        return self.base.cell_of(x_m, y_m)

    def open_box(self, i: int, j: int) -> tuple[float, float, float, float]:
        """World box of cell (i, j)'s open area."""
        return self.base.open_box(i, j)

    def cell_valid(self, i: Any, j: Any) -> np.ndarray:
        return self.base.cell_valid(i, j)

    def placement_boxes(self) -> np.ndarray:
        """Every open square (window), as the films world gives them."""
        return self.base.placement_boxes()

    def placement_weights(self) -> np.ndarray:
        """A box's area, times (1 - bias) + bias x (its deposit density over the mean): an
        operator looks where the particles are, and sometimes elsewhere."""
        if self._placement is None:
            boxes = self.base.placement_boxes()
            cx, cy = 0.5 * (boxes[:, 0] + boxes[:, 2]), 0.5 * (boxes[:, 1] + boxes[:, 3])
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            dens = self.density_at(cx, cy)
            if self.sheets is not None:  # nanosheets (2026-10-15): views follow sheets too
                dens = dens + self.sheets.density_at(cx, cy)
            mean = float(np.mean(dens)) if dens.size else 0.0
            b = self.spec.placement_density_bias
            rel = dens / mean if mean > 0.0 else np.ones_like(dens)
            w = area * ((1.0 - b) + b * rel)
            self._placement = (boxes, np.where(w > 0.0, w, 1e-12 * area))
        return self._placement[1].copy()

    # --- the deposit's density ----------------------------------------------------------

    def _drops(self) -> None:
        s = self.spec
        n = s.drop_count
        u = uniform_cols(hash_ints(self.key("drops"), np.arange(max(n, 1))), 4)[:n]
        rr = s.drop_offset_um * _UM * np.sqrt(u[:, 0])
        ang = 2.0 * math.pi * u[:, 1]
        lo, hi = s.drop_radius_um
        wl, wh = s.coffee_ring_width_um
        self.drop_x = rr * np.cos(ang)
        self.drop_y = rr * np.sin(ang)
        self.drop_r = lo * np.exp(u[:, 2] * math.log(hi / lo)) * _UM
        self.drop_w = wl * np.exp(u[:, 3] * math.log(wh / wl)) * _UM

    def _drop_base(self, k: int, r: np.ndarray) -> np.ndarray:
        """Drop k's interior level: 1 just inside the ring, ``drop_centre_level`` at its
        centre, quadratic in between."""
        big_r = float(self.drop_r[k])
        c = self.spec.drop_centre_level
        return 1.0 + (c - 1.0) * (1.0 - np.minimum(r / big_r, 1.0) ** 2)

    def _drop_ring(self, k: int, r: np.ndarray) -> np.ndarray:
        big_r, w = float(self.drop_r[k]), float(self.drop_w[k])
        return self.spec.coffee_ring_strength * np.exp(-0.5 * ((big_r - r) / w) ** 2)

    def _drop_profile(self, k: int, r: np.ndarray) -> np.ndarray:
        """Drop k's density factor at radius r: interior plus a Gaussian ring just inside the
        edge, falling off over a quarter ring width beyond it."""
        s = self.spec
        big_r, w = float(self.drop_r[k]), float(self.drop_w[k])
        fall = s.coffee_ring_falloff * w
        out_side = (1.0 + s.coffee_ring_strength) * np.exp(-0.5 * ((r - big_r) / fall) ** 2)
        return np.where(r <= big_r, self._drop_base(k, r) + self._drop_ring(k, r), out_side)

    def drop_level(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The drops' density factor D at world points."""
        s = self.spec
        if s.drop_count == 0:
            return np.ones(np.shape(x))
        d = np.full(np.shape(x), float(s.outside_level))
        for k in range(s.drop_count):
            d = d + self._drop_profile(k, np.hypot(x - self.drop_x[k], y - self.drop_y[k]))
        return d

    def _drop_bound(self, x0: np.ndarray, y0: np.ndarray, x1: np.ndarray, y1: np.ndarray
                    ) -> np.ndarray:  # fmt: skip
        """An upper bound of D over boxes (x0, y0, x1, y1)."""
        s = self.spec
        if s.drop_count == 0:
            return np.ones(np.shape(x0))
        out = np.full(np.shape(x0), float(s.outside_level))
        for k in range(s.drop_count):
            cx, cy = self.drop_x[k], self.drop_y[k]
            dx = np.maximum(np.maximum(x0 - cx, cx - x1), 0.0)
            dy = np.maximum(np.maximum(y0 - cy, cy - y1), 0.0)
            r0 = np.hypot(dx, dy)
            r1 = np.hypot(np.maximum(np.abs(x0 - cx), np.abs(x1 - cx)),
                          np.maximum(np.abs(y0 - cy), np.abs(y1 - cy)))  # fmt: skip
            big_r = float(self.drop_r[k])
            # inside the edge: the interior is monotone in r (its maximum at an end of the
            # range) and the ring grows toward the edge; beyond it the profile falls
            inner = np.minimum(r1, big_r)
            inside = np.maximum(self._drop_base(k, r0), self._drop_base(k, inner))
            inside = np.where(r0 <= big_r, inside + self._drop_ring(k, inner), 0.0)
            outside = np.where(r1 > big_r, self._drop_profile(k, np.maximum(r0, big_r)), 0.0)
            out = out + np.maximum(inside, outside)
        return out

    def cell_factors(self, i: np.ndarray, j: np.ndarray) -> dict[str, np.ndarray]:
        """Hashed per-square state: density factor Q (0 for an empty square; its log a mix of
        the square's own normal and, a share ``square_density_corr_share`` of the variance,
        smooth noise of ``square_density_corr_um`` at its centre: neighbouring squares
        alike), gradient (per metre, along x and y), the open box and its centre, and
        whether salt crystallised."""
        s = self.spec
        i = np.asarray(i, dtype=np.int64)
        j = np.asarray(j, dtype=np.int64)
        u = uniform_cols(hash_ints(self.key("cell"), i, j), 5)
        x0, y0, x1, y1 = (np.asarray(a, dtype=np.float64) for a in self.base._carrier.open_box(i, j))
        sig = s.square_density_sigma
        z = P.norm_ppf(u[:, 1])
        rho = s.square_density_corr_share
        if rho > 0.0 and sig > 0.0:
            zc = P.noise_at(0.5 * (x0 + x1), 0.5 * (y0 + y1), self._corr_seed,
                            s.square_density_corr_um * _UM)  # fmt: skip
            z = math.sqrt(1.0 - rho) * z + math.sqrt(rho) * zc
        q = np.exp(np.clip(sig * z, -2.5 * sig, 2.5 * sig) - 0.5 * sig * sig)
        q = np.where(u[:, 0] < s.square_empty_fraction, 0.0, q)
        valid = self.base.cell_valid(i, j)
        q = np.where(valid, q, 0.0)
        half = 0.5 * np.maximum(x1 - x0, 1e-12)
        g = s.square_gradient * u[:, 2]
        ang = 2.0 * math.pi * u[:, 3]
        c, sn = np.cos(ang), np.sin(ang)
        return {
            "q": q,
            "gx": g * c / half,
            "gy": g * sn / half,
            "cx": 0.5 * (np.asarray(x0) + np.asarray(x1)),
            "cy": 0.5 * (np.asarray(y0) + np.asarray(y1)),
            "salt": u[:, 4] < s.salt_square_fraction,
            # the gradient term's largest over the (square) box: at a corner, half a side
            # along both axes (1 + g falls short there)
            "gmax": 1.0 + g * (np.abs(c) + np.abs(sn)),
            "valid": valid,
            "x0": x0, "y0": y0, "x1": x1, "y1": y1,
        }  # fmt: skip

    @property
    def _corr_seed(self) -> int:
        return int(self.key("square_corr") & 0x7FFFFFFF)

    def _bar_setup(self) -> None:
        """The bar term's normalisation: the mean of exp(-d / w) over an open square of
        half side a, d the distance to its nearest edge, is 2 (w / a) - 2 (w / a)^2
        (1 - exp(-a / w)); the term over it is 1 (the square holds what it would)."""
        s = self.spec
        x0, _, x1, _ = self.base._carrier.open_box(np.zeros(1, np.int64), np.zeros(1, np.int64))
        a = 0.5 * float(np.asarray(x1 - x0).ravel()[0])
        w = s.bar_enrichment_um * _UM
        r = w / max(a, 1e-12)
        mean = 2.0 * r - 2.0 * r * r * (1.0 - math.exp(-1.0 / max(r, 1e-12)))
        self.bar_norm = 1.0 / (1.0 + s.bar_enrichment * min(max(mean, 0.0), 1.0))
        self.bar_max = (1.0 + s.bar_enrichment) * self.bar_norm

    def bar_level(self, x: np.ndarray, y: np.ndarray, cf: Mapping[str, np.ndarray],
                  half: float = 0.0) -> np.ndarray:  # fmt: skip
        """The bar term B at world points of cells ``cf`` (``cells_at``): denser along the
        bars, where the meniscus pins as a square dries. With ``half`` > 0 its mean over
        +-half across the nearest edge, on the square's side of it (a pixel's: a band under
        a pixel wide is not lost between pixel centres)."""
        s = self.spec
        if s.bar_enrichment <= 0.0:
            return np.ones(np.shape(x))
        d = np.minimum(np.minimum(x - cf["x0"], cf["x1"] - x), np.minimum(y - cf["y0"], cf["y1"] - y))
        d = np.maximum(d, 0.0)
        w = s.bar_enrichment_um * _UM
        if half > 0.0:
            # int of exp(-t / w) over t in [max(d - half, 0), d + half], over its length
            lo = np.maximum(d - half, 0.0)
            e = w * (np.exp(-lo / w) - np.exp(-(d + half) / w)) / (d + half - lo)
        else:
            e = np.exp(-d / w)
        return (1.0 + s.bar_enrichment * e) * self.bar_norm

    def cells_at(self, x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
        """``cell_factors`` of the cells holding world points, gathered per point (the
        cells of a view form a small rectangle: hashed once each)."""
        i, j = self.base.cell_of(x, y)
        if i.size == 0:
            return self.cell_factors(i, j)
        i0, j0 = int(i.min()), int(j.min())
        ni, nj = int(i.max()) - i0 + 1, int(j.max()) - j0 + 1
        k = (i - i0) * nj + (j - j0)
        if ni * nj <= 4 * i.size + 4096:
            ii, jj = np.meshgrid(np.arange(i0, i0 + ni), np.arange(j0, j0 + nj), indexing="ij")
            cf = self.cell_factors(ii.ravel(), jj.ravel())
        else:
            uk, k = np.unique(k, return_inverse=True)
            cf = self.cell_factors(uk // nj + i0, uk % nj + j0)
        k = k.ravel()
        return {name: v[k] for name, v in cf.items()}

    def _q_max(self) -> float:
        """A bound of Q x G x B over every square: G's at a square box's corner
        (``cell_factors``' gmax) is 1 + sqrt 2 g at most."""
        sig = self.spec.square_density_sigma
        q = math.exp(2.5 * sig - 0.5 * sig * sig) * (
            1.0 + math.sqrt(2.0) * self.spec.square_gradient)
        return q * self.bar_max

    def patch_level(self, x: np.ndarray, y: np.ndarray, min_period_m: float = 0.0
                    ) -> np.ndarray:  # fmt: skip
        """The patch factor I (sparse_level .. 1) at world points: fractal noise of
        ``_PATCH_OCTAVES`` octaves from ``patch_um`` (amplitude ratio ``patch_roughness``),
        thresholded at the sparse share with a soft edge (octaves under ``min_period_m``
        left out: a per-pixel field of a wide view)."""
        s = self.spec
        if s.patch_sparse_fraction <= 0.0 or s.patch_sparse_level >= 1.0:
            return np.ones(np.shape(x))
        n = P.fbm_at(x, y, self._patch_seed, s.patch_um * _UM, _PATCH_OCTAVES,
                     s.patch_roughness, min_period_m)  # fmt: skip
        return self._patch_from_noise(n)

    def _patch_from_noise(self, n: np.ndarray) -> np.ndarray:
        s = self.spec
        t = float(P.norm_ppf(np.array([s.patch_sparse_fraction]))[0])
        soft = max(s.patch_softness, 1e-3)
        a = np.clip((n - t) / soft + 0.5, 0.0, 1.0)
        a = a * a * (3.0 - 2.0 * a)
        return s.patch_sparse_level + (1.0 - s.patch_sparse_level) * a

    @property
    def _patch_seed(self) -> int:
        return int(self.key("patch") & 0x7FFFFFFF)

    def density_at(self, x_m: Any, y_m: Any) -> np.ndarray:
        """Aggregates (free and bound) per m^2 at world points, before the support decides
        what stays: the rate times drops x square x gradient x patches."""
        x = np.atleast_1d(np.asarray(x_m, dtype=np.float64))
        y = np.atleast_1d(np.asarray(y_m, dtype=np.float64))
        return self.rate_agg * self._factor(x, y)

    def _factor(self, x: np.ndarray, y: np.ndarray, with_patch: bool = True) -> np.ndarray:
        """F = D x Q x G x B x I at world points (0 outside valid cells)."""
        if x.size == 0:
            return np.zeros(0)
        cf = self.cells_at(x, y)
        grad = 1.0 + cf["gx"] * (x - cf["cx"]) + cf["gy"] * (y - cf["cy"])
        f = self.drop_level(x, y) * cf["q"] * np.clip(grad, 0.0, None) * self.bar_level(x, y, cf)
        f = f * _in_box(x, y, cf)  # nothing on the bars (or a chip's frame)
        if with_patch:
            f = f * self.patch_level(x, y)
        r = self.base._carrier.r_in
        return np.where(x * x + y * y < r * r, f, 0.0)

    # --- the support under an object ------------------------------------------------------

    def support_at(self, x_m: Any, y_m: Any, reach: Any = None, signed: bool = True
                   ) -> dict[str, np.ndarray]:  # fmt: skip
        """Whether the support holds an object at world points, as a pure function.

        Keys: ``on`` (support or ultrathin film there), ``depth`` (how far, in m, the
        nearest support lies: 0 on it, inf on broken-out support), ``dx``, ``dy`` (the unit
        direction toward it), ``signed`` (the signed distance to the nearest rim of an
        opening: positive over it, negative on the support, -inf with none near and on the
        ultrathin film), ``ultrathin`` (on the ultrathin film over an opening), ``strand``
        (on a lacey strand or the holey or continuous film itself), ``rim`` (whether a rim
        is known to draw an object to: false in a merged lacey opening and on broken
        support).
        ``reach``, optional: the objects' radii; on holey support an object at least as
        large as the largest hole (``hole_r_max``) bridges whatever hole it lies over and
        is on the support (a draped aggregate is not suspended; and a millimetre view of
        such objects does not enumerate the millions of holes under them). ``signed``
        False: ``signed`` is only right over an opening (-inf elsewhere), which spares
        random holes a sort of every candidate.
        """
        s = self.spec
        x = np.atleast_1d(np.asarray(x_m, dtype=np.float64))
        y = np.atleast_1d(np.asarray(y_m, dtype=np.float64))
        if reach is not None and s.support == "holey":
            bridge = np.broadcast_to(np.asarray(reach, dtype=np.float64), x.shape)
            bridge = bridge >= self.hole_r_max()
            if np.any(bridge):
                out = self._support_arrays(x.size)
                sub = np.flatnonzero(~bridge)
                if sub.size:
                    part = self.support_at(x[sub], y[sub], signed=signed)
                    for k in out:
                        out[k][sub] = part[k]
                br = np.flatnonzero(bridge)
                self._mark_broken(out, br[self._broken_at(x[br], y[br])])
                return out
        out = self._support_raw(x, y, signed=signed)
        self._mark_broken(out, np.flatnonzero(self._broken_at(x, y)))
        return out

    @staticmethod
    def _mark_broken(out: dict[str, np.ndarray], idx: np.ndarray) -> None:
        """Broken-out support holds nothing and has no rim."""
        if idx.size == 0:
            return
        out["on"][idx] = False
        out["depth"][idx] = np.inf
        out["signed"][idx] = np.inf
        for k in ("rim", "strand", "ultrathin"):
            out[k][idx] = False

    @staticmethod
    def _support_arrays(n: int) -> dict[str, np.ndarray]:
        """``support_at``'s keys for n points on the support with no opening near."""
        on = np.ones(n, dtype=bool)
        return {"on": on, "depth": np.zeros(n), "dx": np.zeros(n), "dy": np.zeros(n),
                "signed": np.full(n, -np.inf), "ultrathin": np.zeros(n, dtype=bool),
                "strand": on.copy(), "rim": on.copy()}  # fmt: skip

    def _support_raw(self, x: np.ndarray, y: np.ndarray, film: bool = True,
                     signed: bool = True) -> dict[str, np.ndarray]:  # fmt: skip
        """``support_at`` without broken-out support (and with ``film`` False without the
        ultrathin film: the lacey net's own openings)."""
        s = self.spec
        out = self._support_arrays(x.size)
        if x.size == 0 or s.support == "continuous":
            return out
        if s.support == "holey" and s.holes == "regular":
            a = s.hole_pitch_um * _UM
            r = s.hole_diameter_um * _UM / 2
            ca, sa = math.cos(self.base.hole_angle), math.sin(self.base.hole_angle)
            ox, oy = self.base.hole_origin
            ddx, ddy = x - ox, y - oy
            uu = (ca * ddx + sa * ddy) / a
            vv = (-sa * ddx + ca * ddy) / a
            du = (uu - np.round(uu)) * a
            dv = (vv - np.round(vv)) * a
            dist = np.hypot(du, dv)
            nd = np.maximum(dist, 1e-15)
            signed = r - dist
            out.update(on=signed <= 0.0, depth=np.maximum(signed, 0.0), signed=signed,
                       dx=(ca * du - sa * dv) / nd, dy=(sa * du + ca * dv) / nd)  # fmt: skip
            out["strand"] = out["on"].copy()
        elif s.support == "holey":
            on, depth, dx, dy, sgn = self._random_holes_at(x, y, signed)
            out.update(on=on, depth=depth, dx=dx, dy=dy, signed=sgn, strand=on.copy())
        else:  # lacey
            half_cell = 0.5 * s.lacey_cell_um * _UM
            e, half, present, dirx, diry, c1, c2 = self._lacey_at(x, y)
            strand = present & (e < half)
            signed = np.where(present, e - half, half_cell)
            on = strand
            depth = np.where(strand, 0.0, signed)
            ultra = np.zeros(x.size, dtype=bool)
            if film and s.ultrathin:
                f = self._film_at(x, y, e, c1, c2, present)
                ultra = f & ~strand
                on = strand | f
                depth = np.where(on, 0.0, depth)
                signed = np.where(f, -np.inf, signed)
            out.update(on=on, depth=depth, dx=dirx, dy=diry, signed=signed, ultrathin=ultra,
                       strand=strand, rim=present)  # fmt: skip
        return out

    def hole_r_max(self) -> float:
        """The largest hole radius of a holey support (m): the lattice's holes, or random
        holes at +4 sd of their log-normal (where the films world clips them)."""
        s = self.spec
        if s.holes == "regular":
            return s.hole_diameter_um * _UM / 2.0
        sig, r_med, _ = self._random_hole_params()
        return r_med * math.exp(4.0 * sig)

    # --- what drying leaves over the openings, in expectation -------------------------------

    def hole_stats(self) -> tuple[float, np.ndarray, np.ndarray]:
        """The support's openings measured once (cached) on a jittered sample over a patch of
        them -- 64 x 64 points over a cell of regular holes or ~400 random holes, 96 x 96 over
        24 x 24 lacey cells (whose broken edges vary from cell to cell) --
        as ``support_at`` sees them without broken support: (the open share of the area
        (a holey film's own, exact; a lacey net's measured),
        the sorted depths of the open points, the sorted depths of those a rim draws from),
        in m. An ultrathin film's openings are the net's, at the share it leaves bare."""
        if self._holes is None:
            s = self.spec
            if s.support == "continuous" or (s.ultrathin and s.ultrathin_missing_fraction <= 0):
                self._holes = (0.0, np.zeros(0), np.zeros(0))
                return self._holes
            m = _HOLE_SAMPLES if s.support == "lacey" else 64
            u = uniform_cols(hash_ints(self.key("hole_stats"), np.arange(m * m)), 2)
            gx = (np.repeat(np.arange(m), m) + u[:, 0]) / m
            gy = (np.tile(np.arange(m), m) + u[:, 1]) / m
            if s.support == "holey" and s.holes == "regular":
                a = s.hole_pitch_um * _UM
                ca, sa = math.cos(self.base.hole_angle), math.sin(self.base.hole_angle)
                ox, oy = self.base.hole_origin
                x = ox + a * (ca * gx - sa * gy)
                y = oy + a * (sa * gx + ca * gy)
            else:
                if s.support == "holey":
                    side = math.sqrt(400.0 / self._random_hole_params()[2])
                else:
                    side = 24.0 * s.lacey_cell_um * _UM
                x, y = gx * side, gy * side
            r = self._support_raw(x, y, film=False, signed=False)
            opn = ~r["on"]
            # holey: the share the films world draws holes at (exact); lacey: measured
            if s.support == "holey" and s.holes == "random":
                share = s.hole_open_fraction
            elif s.support == "holey":
                share = math.pi * (0.5 * s.hole_diameter_um / s.hole_pitch_um) ** 2
            else:
                share = float(np.mean(opn))
            if s.ultrathin:
                share *= s.ultrathin_missing_fraction
            self._holes = (share, np.sort(r["depth"][opn]), np.sort(r["depth"][opn & r["rim"]]))
        return self._holes

    def hole_outcomes(self, rho: Any) -> tuple[np.ndarray, np.ndarray]:
        """Of the objects of typical radius ``rho`` (m) landing over an opening, in
        expectation: the share that stays suspended where it landed and the share held at
        or drawn to a rim (``_Render._settle_exact``'s rules over ``hole_stats``' depths)."""
        s = self.spec
        rho = np.asarray(rho, dtype=np.float64)
        _, d_all, d_rim = self.hole_stats()
        if d_all.size == 0:
            return np.zeros(rho.shape), np.zeros(rho.shape)
        n = float(d_all.size)
        c = s.hole_capture_um * _UM
        f_h = np.searchsorted(d_all, rho, side="right") / n
        r_c = np.searchsorted(d_rim, c, side="right") / n
        r_hc = np.searchsorted(d_rim, np.minimum(rho, c), side="right") / n
        hold, keep = s.hole_hold_fraction, s.hole_keep_fraction
        stay = keep * (1.0 - hold * f_h)
        rim = hold * f_h + (1.0 - keep) * s.hole_capture_fraction * (r_c - hold * r_hc)
        return stay, rim

    def availability(self, rho: Any) -> np.ndarray:
        """The share of objects of typical radius ``rho`` (m) an intact support keeps, in
        expectation (on it, suspended, or at a rim)."""
        share, _, _ = self.hole_stats()
        stay, rim = self.hole_outcomes(rho)
        return (1.0 - share) + share * (stay + rim)

    def _random_hole_params(self) -> tuple[float, float, float]:
        """(log-sd, median radius, rate per m^2) of the films world's random holes."""
        s = self.spec
        sig = math.sqrt(math.log(1.0 + s.hole_diameter_cv**2))
        r_med = s.hole_diameter_um * _UM / 2 * math.exp(-sig * sig / 2)
        mean_area = math.pi * r_med * r_med * math.exp(2 * sig * sig)
        return sig, r_med, -math.log(1.0 - s.hole_open_fraction) / mean_area

    def _holes_of_tiles(self, tx: np.ndarray, ty: np.ndarray) -> tuple[np.ndarray, ...]:
        """The films world's random holes (centre x, y, radius) of world tiles, cached."""
        sig, r_med, lam = self._random_hole_params()
        todo = [(int(a), int(b)) for a, b in zip(tx, ty, strict=True)
                if (int(a), int(b)) not in self._hole_cache]  # fmt: skip
        if todo:
            ta = np.array([t[0] for t in todo], dtype=np.int64)
            tb = np.array([t[1] for t in todo], dtype=np.int64)
            hx, hy, u, _ = _BaseDraw(self.base)._draw("hole_r", ta, tb, lam, 2)
            hr = r_med * np.exp(sig * np.clip(_gauss(u[:, 0], u[:, 1]), -4.0, 4.0))
            # each hole lies in the tile it was drawn in: split them by tile in one sort
            hk = np.floor(hx / TILE_M).astype(np.int64) * (1 << 32) + np.floor(
                hy / TILE_M
            ).astype(np.int64)
            order = np.argsort(hk, kind="stable")
            hk = hk[order]
            if len(self._hole_cache) > 4096:
                self._hole_cache.clear()
            keys = ta * (1 << 32) + tb
            lo = np.searchsorted(hk, keys, side="left")
            hi = np.searchsorted(hk, keys, side="right")
            for (a, b), i0, i1 in zip(todo, lo, hi, strict=True):
                sel = order[i0:i1]
                self._hole_cache[(a, b)] = (hx[sel], hy[sel], hr[sel])
        parts = [self._hole_cache[(int(a), int(b))] for a, b in zip(tx, ty, strict=True)]
        return tuple(np.concatenate([p_[k] for p_ in parts]) for k in range(3))

    def _random_holes_at(self, x: np.ndarray, y: np.ndarray, want_signed: bool = True
                         ) -> tuple[np.ndarray, ...]:  # fmt: skip
        """The films world's random holes (the same hashed discs) at points: (support or not,
        the depth into the deepest hole holding the point, the way out of it, the signed
        distance to the nearest rim: + inside, - outside, -inf with no hole near)."""
        sig, r_med, _ = self._random_hole_params()
        r_max = r_med * math.exp(4 * sig)
        n = x.size
        depth = np.zeros(n)
        dx = np.zeros(n)
        dy = np.zeros(n)
        # the tiles within r_max of the points
        tx0 = np.floor((x - r_max) / TILE_M).astype(np.int64)
        tx1 = np.floor((x + r_max) / TILE_M).astype(np.int64)
        ty0 = np.floor((y - r_max) / TILE_M).astype(np.int64)
        ty1 = np.floor((y + r_max) / TILE_M).astype(np.int64)
        a0, b0 = int(tx0.min()), int(ty0.min())
        na, nb = int(tx1.max()) - a0 + 1, int(ty1.max()) - b0 + 1
        if na * nb <= 64:
            ta, tb = np.meshgrid(np.arange(a0, a0 + na), np.arange(b0, b0 + nb), indexing="ij")
            ta, tb = ta.ravel(), tb.ravel()
        else:
            # every tile of every point's range (two by two when 2 r_max is under a tile)
            sx, sy = int((tx1 - tx0).max()), int((ty1 - ty0).max())
            keys = np.concatenate([
                (np.minimum(tx0 + ox, tx1) - a0) * nb + (np.minimum(ty0 + oy, ty1) - b0)
                for ox in range(sx + 1) for oy in range(sy + 1)
            ])  # fmt: skip
            keys = np.unique(keys)
            ta, tb = keys // nb + a0, keys % nb + b0
        hx, hy, hr = self._holes_of_tiles(ta, tb)
        signed = np.full(n, -np.inf)
        if hx.size == 0:
            return np.ones(n, dtype=bool), depth, dx, dy, signed
        # buckets of twice a typical large hole, and of twice the largest for the rare
        # holes larger than that: each point meets the holes in the 3 x 3 buckets round it
        r_q = r_med * math.exp(2.0 * sig)
        big = hr > r_q
        off = 1 << 20

        def bucket(bx: np.ndarray, by: np.ndarray) -> np.ndarray:
            return (bx + off) * (1 << 21) + (by + off)

        pts_l, hol_l = [], []
        for group, c in ((np.flatnonzero(~big), 2.0 * r_q), (np.flatnonzero(big), 2.0 * r_max)):
            if group.size == 0:
                continue
            hb = bucket(np.floor(hx[group] / c).astype(np.int64),
                        np.floor(hy[group] / c).astype(np.int64))  # fmt: skip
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
                    pt = np.repeat(np.arange(n), cnt)
                    pts_l.append(pt)
                    hol_l.append(group[order[np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt)
                                             + lo[pt]]])  # fmt: skip
        if not pts_l:
            return np.ones(n, dtype=bool), depth, dx, dy, signed
        pt = np.concatenate(pts_l)
        hole = np.concatenate(hol_l)
        ex, ey = x[pt] - hx[hole], y[pt] - hy[hole]
        dist = np.hypot(ex, ey)
        dd = hr[hole] - dist
        # the deepest hole decides (outside every hole, the nearest rim): written in
        # increasing depth, the last write wins
        o = np.argsort(dd, kind="stable") if want_signed else np.flatnonzero(dd > 0.0)
        if not want_signed:
            o = o[np.argsort(dd[o], kind="stable")]
        nd = np.maximum(dist[o], 1e-15)
        signed[pt[o]] = dd[o]
        dx[pt[o]] = ex[o] / nd
        dy[pt[o]] = ey[o] / nd
        depth = np.maximum(signed, 0.0)
        return signed <= 0.0, depth, dx, dy, signed

    def _lacey_at(self, x: np.ndarray, y: np.ndarray) -> tuple[Any, ...]:
        """The lacey net at points, as ``texture.cell_network`` draws it: the distance to the
        bisector of the two nearest seeds, the strand's local half width, whether that edge
        is present, the unit direction toward it, and the nearest and second nearest seeds'
        cells (ix, iy)."""
        from ..texture import _NET_SALT, _pair_uniforms

        s = self.spec
        cell_m = s.lacey_cell_um * _UM
        seed = self.base.lacey_seed
        key = P._lattice_key(seed, cell_m, _NET_SALT)
        gx = x / cell_m + P._unit(key, 1)
        gy = y / cell_m + P._unit(key, 2)
        ix = np.floor(gx).astype(np.int64)
        iy = np.floor(gy).astype(np.int64)
        fx, fy = gx - ix, gy - iy
        d1 = np.full(x.shape, np.inf)
        d2 = np.full(x.shape, np.inf)
        p1x, p1y, p2x, p2y = (np.zeros(x.shape) for _ in range(4))
        c1x, c1y, c2x, c2y = (np.zeros(x.shape, dtype=np.int64) for _ in range(4))
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                jx = P._hash01_f32(ix + ox, iy + oy, key ^ 0x1).astype(np.float64)
                jy = P._hash01_f32(ix + ox, iy + oy, key ^ 0x2).astype(np.float64)
                sx, sy = jx + ox, jy + oy
                d = (sx - fx) ** 2 + (sy - fy) ** 2
                closer = d < d1
                second = ~closer & (d < d2)
                p2x = np.where(closer, p1x, np.where(second, sx, p2x))
                p2y = np.where(closer, p1y, np.where(second, sy, p2y))
                c2x = np.where(closer, c1x, np.where(second, ix + ox, c2x))
                c2y = np.where(closer, c1y, np.where(second, iy + oy, c2y))
                d2 = np.where(closer, d1, np.where(second, d, d2))
                p1x, p1y = np.where(closer, sx, p1x), np.where(closer, sy, p1y)
                c1x, c1y = np.where(closer, ix + ox, c1x), np.where(closer, iy + oy, c1y)
                d1 = np.where(closer, d, d1)
        sepx, sepy = p2x - p1x, p2y - p1y
        sep = np.maximum(np.hypot(sepx, sepy), 1e-6)
        e = 0.5 * (d2 - d1) / sep * cell_m
        lo, hi = s.lacey_strand_nm
        half = 0.5 * math.sqrt(lo * hi) * _NM
        spread = math.log(hi / lo) / 4.0
        if spread > 0.0:
            half = half * np.exp(P.noise_at(x, y, seed ^ 0x51DE, cell_m) * spread)
        else:
            half = np.full(x.shape, half)
        ka = c1y * np.int64(1 << 32) + c1x
        kb = c2y * np.int64(1 << 32) + c2x
        _, u_b = _pair_uniforms(ka, kb, key ^ 0x3)
        present = u_b.astype(np.float64) >= s.lacey_break_fraction
        return e, half, present, sepx / sep, sepy / sep, (c1x, c1y), (c2x, c2y)

    def lacey_seed(self, cx: np.ndarray, cy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World position of the lacey net's seed of cells (cx, cy) (``_lacey_at``'s)."""
        from ..texture import _NET_SALT

        cell_m = self.spec.lacey_cell_um * _UM
        key = P._lattice_key(self.base.lacey_seed, cell_m, _NET_SALT)
        jx = P._hash01_f32(cx, cy, key ^ 0x1).astype(np.float64)
        jy = P._hash01_f32(cx, cy, key ^ 0x2).astype(np.float64)
        return (cx + jx - P._unit(key, 1)) * cell_m, (cy + jy - P._unit(key, 2)) * cell_m

    def lacey_present(self, c1: tuple[np.ndarray, np.ndarray], c2: tuple[np.ndarray, np.ndarray]
                      ) -> np.ndarray:  # fmt: skip
        """Whether the strand between lacey cells c1 and c2 is there (``_lacey_at``'s)."""
        from ..texture import _NET_SALT, _pair_uniforms

        cell_m = self.spec.lacey_cell_um * _UM
        key = P._lattice_key(self.base.lacey_seed, cell_m, _NET_SALT)
        ka = c1[1] * np.int64(1 << 32) + c1[0]
        kb = c2[1] * np.int64(1 << 32) + c2[0]
        _, u_b = _pair_uniforms(ka, kb, key ^ 0x3)
        return u_b.astype(np.float64) >= self.spec.lacey_break_fraction

    def film_of(self, cx: np.ndarray, cy: np.ndarray) -> np.ndarray:
        """Whether the ultrathin film spans lacey cells (cx, cy) (hashed per cell)."""
        miss = uniform_cols(hash_ints(self.key("ultrathin"), cx, cy), 1)[:, 0]
        return miss >= self.spec.ultrathin_missing_fraction

    def _film_at(self, x: np.ndarray, y: np.ndarray, e: np.ndarray,
                 c1: tuple[np.ndarray, np.ndarray], c2: tuple[np.ndarray, np.ndarray],
                 present: np.ndarray) -> np.ndarray:  # fmt: skip
        """Whether the ultrathin film covers points of the net's openings, from their nearest
        (c1) and second nearest (c2) cells and the distance e to their bisector: each cell's
        film is hashed (``film_of``); where two neighbours differ and no strand holds the
        film between them, its torn edge strays from the bisector by smooth noise of
        ``ultrathin_tear_roughness`` cells (period half a cell), not a straight cut across
        a merged opening."""
        s = self.spec
        f1 = self.film_of(*c1)
        if s.ultrathin_missing_fraction <= 0.0:
            return f1
        f2 = self.film_of(*c2)
        torn = np.flatnonzero((f1 != f2) & ~present)
        if torn.size == 0 or s.ultrathin_tear_roughness <= 0.0:
            return f1
        cell_m = s.lacey_cell_um * _UM
        k1 = c1[1][torn] * np.int64(1 << 32) + c1[0][torn]
        k2 = c2[1][torn] * np.int64(1 << 32) + c2[0][torn]
        first = k1 < k2  # the edge strays toward the cell of the smaller key where delta > 0
        side = np.where(first, e[torn], -e[torn])
        delta = s.ultrathin_tear_roughness * cell_m * P.noise_at(
            x[torn], y[torn], int(self.key("tear") & 0x7FFFFFFF), 0.5 * cell_m
        )
        fa = np.where(first, f1[torn], f2[torn])
        fb = np.where(first, f2[torn], f1[torn])
        out = f1.copy()
        out[torn] = np.where(side > delta, fa, fb)
        return out

    def _broken_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Whether points lie on broken-out support: inside the films world's broken polygon
        of their square (the convex polygon its render covers, from its own hashed planes;
        cached per square)."""
        out = np.zeros(x.size, dtype=bool)
        if self.spec.square_broken_fraction <= 0.0 or x.size == 0:
            return out
        i, j = self.base.cell_of(x, y)
        i0, j0 = int(i.min()), int(j.min())
        nj = int(j.max()) - j0 + 1
        key = np.unique((i - i0) * nj + (j - j0))
        ci_all, cj_all = key // nj + i0, key % nj + j0
        st = self.base.cell_states(ci_all, cj_all)
        for k in np.flatnonzero(st.valid & st.broken):
            ci, cj = int(ci_all[k]), int(cj_all[k])
            sel = np.flatnonzero((i == ci) & (j == cj))
            out[sel] = _in_convex(self._broken_poly(ci, cj), x[sel], y[sel])
        return out

    def _broken_poly(self, i: int, j: int) -> np.ndarray:
        """The broken-out polygon (vertices (m, 2), counter-clockwise) of square (i, j), by the
        films world's own ``_cell_damage`` (a render of it holds no state a view changes)."""
        hit = self._broken_polys.get((i, j))
        if hit is None:
            if self._damage is None:
                from .films_on_grid import _Render as _FilmsRender

                self._damage = _FilmsRender(self.base, Grid(1, 1, 1e-6, 0.0, 0.0))
            if len(self._broken_polys) > 4096:
                self._broken_polys.clear()
                self._damage.damage.clear()
            hit = self._damage._cell_damage(i, j, True, False, False)["broken"][2]
            self._broken_polys[(i, j)] = hit
        return hit

    def rho(self, key: str) -> float:
        """Mass density (g/cm^3) of a thickness phase, from its composition (cached)."""
        hit = self._rho.get(key)
        if hit is None:
            hit = self._rho[key] = _density_g_cm3(key)
        return hit

    # --- size model -------------------------------------------------------------------------

    def _size_model(self) -> None:
        """The populations' size classes and rates (module docstring)."""
        s = self.spec
        d_med = s.particle_diameter_nm * _NM
        sd = s.particle_sigma
        corr = s.particle_size_correlation
        self.sig_db = sd * math.sqrt(corr)
        self.sig_dw = sd * math.sqrt(1.0 - corr)
        self.cw = math.exp(4.5 * self.sig_dw**2)  # mean of the within-aggregate volume factor
        #: A lone particle (an aggregate of one) draws its own within-aggregate factor, its
        #: normal truncated at +-_LONE_Z: the means of its volume and area factors.
        self.cw1 = _trunc_exp_mean(3.0 * self.sig_dw, _LONE_Z)
        self.ca1 = _trunc_exp_mean(2.0 * self.sig_dw, _LONE_Z)
        self.mu_n = math.log(s.aggregate_particles_median)
        self.sig_n = s.aggregate_particles_sigma
        self.mu_d = math.log(d_med)
        self.mu_m = self.mu_n + 3.0 * self.mu_d + math.log(math.pi / 6.0)
        self.sig_m = math.sqrt(self.sig_n**2 + 9.0 * self.sig_db**2)
        self.ef_agg = P.extent_factor(s.aggregate_df)
        self.ef_agl = P.extent_factor(s.agglomerate_df)
        #: The farthest any particle shape the spec allows reaches, in equivalent diameters,
        #: and a particle's typical largest reach over its aggregate's mean diameter.
        self.shape_reach = self._shape_reach()
        self.area_k = self._shape_area_factor()
        self.leaf_k = self.shape_reach * math.exp(_LONE_Z * self.sig_dw)
        f_max = self._factor_max()
        # free aggregates: classes of mass
        lo, hi = _normal_bounds(self.sig_m, _AGG_STEP)
        cols: dict[str, list[float]] = {k: [] for k in ("p", "mass", "area", "r_mid", "r_hi")}
        zn, wn = np.polynomial.hermite_e.hermegauss(_GH_NODES)
        wn = wn / wn.sum()
        for a, b in zip(lo, hi, strict=True):
            z, wz, p = _class_nodes(a, b)
            zz, nn = np.meshgrid(z, zn, indexing="ij")
            n_int, d_a, mass = self.agg_split(zz.ravel(), nn.ravel())
            w = (wz[:, None] * wn[None, :]).ravel()
            ca = np.where(n_int == 1, self.ca1, math.exp(2.0 * self.sig_dw**2))
            area = n_int * math.pi / 4.0 * d_a * d_a * ca * self.area_k
            reach = self.agg_reach(n_int, d_a)
            cols["p"].append(p)
            cols["mass"].append(float(np.sum(w * mass)))
            cols["area"].append(float(np.sum(w * area)))
            mid_n, mid_d, _ = self.agg_split(np.array([float(np.sum(wz * z))]), np.zeros(1))
            cols["r_mid"].append(float(self.agg_size(mid_n, mid_d)[0]))
            ok = np.abs(nn.ravel()) <= 2.0
            cols["r_hi"].append(float(np.max(reach[ok])))
        p_arr = np.array(cols["p"])
        self.mean_agg_mass = float(np.sum(p_arr * np.array(cols["mass"])))
        self.mean_agg_area = float(np.sum(p_arr * np.array(cols["area"])))
        n0, d0, _ = self.agg_split(np.zeros(1), np.zeros(1))
        #: The agglomerate tree's unit: the median aggregate as a sphere of its Rg.
        self.a_mem = float(P.rg(n0, d0 / 2.0, s.aggregate_df, s.aggregate_kf)[0]) * math.sqrt(5 / 3)
        #: The expected residue halo of one member aggregate (the median's size), and the
        #: mean reach of a halo beyond its object.
        self.halo_member = float(self.halo_volume(self.agg_size(n0, d0))[0])
        self.halo_reach = _log_uniform_moment(*(v * _UM for v in s.residue_halo_um), 1.0)
        #: A typical halo's area (the median aggregate's radius plus a halo's reach).
        r0 = float(self.agg_size(n0, d0)[0])
        lo_h, hi_h = (v * _UM for v in s.residue_halo_um)
        self.halo_area = math.pi * (r0 * r0 + 2.0 * r0 * self.halo_reach
                                    + _log_uniform_moment(lo_h, hi_h, 2.0))  # fmt: skip
        #: A large member's reach (eight times the mean aggregate's volume): the margin an
        #: agglomerate class adds for its members (its tree culls with exact bounds).
        self.r_mem_hi = float(self.member_reach(np.array([8.0 * self.mean_agg_mass]))[0])
        # agglomerates: classes of aggregate count
        # particles_on_film presets: the count's log-normal, from the spec's median and sd or,
        # sized by diameter, from the balls' diameters (``_agl_count_model``)
        mu_a, self.sig_agl = self._agl_count_model()
        lo_a, hi_a = _normal_bounds(self.sig_agl, _AGL_STEP)
        if s.agglomerate_size_by == "diameter":  # presets: the diameters' range bounds it
            lo_a, hi_a = _bounded_classes(lo_a, hi_a, math.sqrt(3.0))
        acols: dict[str, list[float]] = {k: [] for k in ("p", "n", "r_mid", "r_hi")}
        for a, b in zip(lo_a, hi_a, strict=True):
            z, wz, p = _class_nodes(a, b)
            n_int = np.maximum(1.0, np.round(np.exp(mu_a + self.sig_agl * z)))
            reach = self.agl_reach(n_int)
            acols["p"].append(p)
            acols["n"].append(float(np.sum(wz * n_int)))
            mid = max(1.0, round(math.exp(mu_a + self.sig_agl
                                          * float(np.sum(wz * z)))))  # fmt: skip
            acols["r_mid"].append(float(self.agl_size(np.array([mid]))[0]))
            acols["r_hi"].append(float(np.max(reach)))
        pa = np.array(acols["p"])
        if s.agglomerate_size_by == "diameter":  # presets: the bounded classes' probabilities
            pa = pa / pa.sum()
        mean_n_agl = float(np.sum(pa * np.array(acols["n"])))
        total = s.particle_coverage / max(self.mean_agg_area, 1e-60)
        f = s.agglomerate_fraction
        self.rate_agg = total
        self.rate_free = (1.0 - f) * total
        self.rate_agl = f * total / max(mean_n_agl, 1.0)
        self.agg = _Classes(
            lo, hi, p_arr, np.array(cols["mass"]), np.array(cols["area"]),
            np.array(cols["r_mid"]), np.array(cols["r_hi"]),
            np.array([_tile_for(self.rate_free * p * f_max) for p in p_arr]),
        )  # fmt: skip
        na = np.array(acols["n"])
        self.agl = _Classes(
            lo_a, hi_a, pa, na * self.mean_agg_mass, na * self.mean_agg_area,
            np.array(acols["r_mid"]), np.array(acols["r_hi"]),
            np.array([_tile_for(self.rate_agl * p * f_max) for p in pa]),
        )  # fmt: skip
        self.mu_agl = mu_a
        # islands: classes of area (log-uniform), a factor 4 apart
        a_lo, a_hi = (v * _UM * _UM for v in s.island_area_um2)
        self.island_pitch = d_med + s.island_gap_nm * _NM
        packing = math.pi / (2.0 * math.sqrt(3.0)) * (d_med / self.island_pitch) ** 2
        self.island_cover = packing * (1.0 - s.island_vacancy)
        v_site = math.pi / 6.0 * d_med**3 * math.exp(4.5 * sd * sd)
        site_area = math.sqrt(3.0) / 2.0 * self.island_pitch**2
        self.island_mass_area = (1.0 - s.island_vacancy) * v_site / site_area
        self.isl = self._log_uniform_classes(
            math.log(a_lo), math.log(a_hi), _AGL_STEP, s.island_per_100um2 * _PER_100UM2 * f_max,
            lambda a, b: (self.island_mass_area * _log_uniform_moment(a, b, 1.0),
                          self.island_cover * _log_uniform_moment(a, b, 1.0),
                          math.sqrt(math.sqrt(a * b) / math.pi) * (1.0 + 1.5 * s.island_roughness),
                          math.sqrt(b / math.pi) * (1.0 + 1.5 * s.island_roughness)),
        )  # fmt: skip
        # salt: classes of edge (log-uniform), a factor 2 apart
        e_lo, e_hi = (v * _NM for v in s.salt_edge_nm)
        self.salt = self._log_uniform_classes(
            math.log(e_lo), math.log(e_hi), math.log(2.0),
            s.salt_per_100um2 * _PER_100UM2 * self._drop_max(),
            lambda a, b: (_log_uniform_moment(a, b, 3.0), _log_uniform_moment(a, b, 2.0),
                          math.sqrt(a * b) / math.sqrt(2.0), b / math.sqrt(2.0)),
        )  # fmt: skip
        # phase shares of an aggregate's volume (blobs and fields): shell and catalyst
        self.shell_share = self._mean_shell_share()

    def _agl_count_model(self) -> tuple[float, float]:
        """The log-normal of an agglomerate's aggregate count: (mean, sd) of its log, the
        spec's (``agglomerate_aggregates_median``, ``..._sigma``) or, with
        ``agglomerate_size_by`` "diameter" (particles_on_film presets), the moments of the
        log count of a ball of diameter log-uniform over ``agglomerate_sphere_diameter_um``
        packed at ``agglomerate_packing`` with aggregates of the mean volume (log count
        uniform: mean the midpoint, sd its width over sqrt 12)."""
        s = self.spec
        if s.agglomerate_size_by != "diameter":
            return math.log(s.agglomerate_aggregates_median), s.agglomerate_aggregates_sigma
        lo, hi = (math.pi / 6.0 * s.agglomerate_packing * (d * _UM) ** 3
                  / max(self.mean_agg_mass, 1e-60) for d in s.agglomerate_sphere_diameter_um)
        a, b = math.log(max(lo, 1.0)), math.log(max(hi, 1.0))
        return 0.5 * (a + b), (b - a) / math.sqrt(12.0)

    def _log_uniform_classes(
        self, la: float, lb: float, step: float, rate_max: float,
        moments: Callable[[float, float], tuple[float, float, float, float]],
    ) -> _Classes:  # fmt: skip
        k = max(1, math.ceil((lb - la) / step - 1e-9)) if lb > la else 1
        edges = np.linspace(la, lb, k + 1)
        rows = []
        for a, b in itertools.pairwise(edges):
            p = (b - a) / (lb - la) if lb > la else 1.0
            rows.append((p, *moments(math.exp(a), math.exp(b))))
        arr = np.array(rows)
        return _Classes(
            edges[:-1], edges[1:], arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4],
            np.array([_tile_for(rate_max * p) for p in arr[:, 0]]),
        )  # fmt: skip

    def _drop_max(self) -> float:
        s = self.spec
        if s.drop_count == 0:
            return 1.0
        peak = max(s.drop_centre_level, 1.0) + s.coffee_ring_strength
        return s.outside_level + s.drop_count * peak

    def _factor_max(self) -> float:
        return self._drop_max() * self._q_max()

    def agg_split(self, z: np.ndarray, zn: np.ndarray) -> tuple[np.ndarray, ...]:
        """An aggregate's integer particle count, mean particle diameter and volume from its
        mass class variable z and the count's own normal zn (the joint log-normal model)."""
        z = np.asarray(z, dtype=np.float64)
        zn = np.asarray(zn, dtype=np.float64)
        if self.sig_m > 1e-12:
            log_mc = self.mu_m + self.sig_m * z
            s_cond = self.sig_n * 3.0 * self.sig_db / self.sig_m
            log_n = self.mu_n + (self.sig_n**2 / self.sig_m) * z + s_cond * zn
        else:
            log_mc = np.full(z.shape, self.mu_m)
            log_n = np.full(z.shape, self.mu_n)
        n_int = np.maximum(1.0, np.round(np.exp(log_n)))
        d_a = np.exp((log_mc - math.log(math.pi / 6.0) - log_n) / 3.0)
        mass = n_int * math.pi / 6.0 * d_a**3 * np.where(n_int == 1, self.cw1, self.cw)
        return n_int, d_a, mass

    def agg_from_mass(self, mass: np.ndarray, zn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(count, mean diameter) of aggregates of given volumes (agglomerate members)."""
        if self.sig_m > 1e-12:
            log_mc = np.log(np.maximum(mass, 1e-60) / self.cw)
            z = (log_mc - self.mu_m) / self.sig_m
            s_cond = self.sig_n * 3.0 * self.sig_db / self.sig_m
            log_n = self.mu_n + (self.sig_n**2 / self.sig_m) * z + s_cond * zn
        else:
            log_n = np.full(mass.shape, self.mu_n)
        n_int = np.maximum(1.0, np.round(np.exp(log_n)))
        d_a = np.cbrt(mass / (n_int * math.pi / 6.0 * np.where(n_int == 1, self.cw1, self.cw)))
        return n_int, d_a

    def lone_volume(self, d_a: np.ndarray, h: np.ndarray) -> np.ndarray:
        """The volume of lone particles (aggregates of one) of mean diameter ``d_a``: their own
        within-aggregate factor exp(3 sig_dw z), z hashed and truncated at +-_LONE_Z, so an
        isolated particle's diameter has the full log-sd ``particle_sigma`` about the
        median whatever ``particle_size_correlation`` is (its mean is ``agg_split``'s mass)."""
        u = uniform_cols(np.asarray(h, dtype=np.uint64) ^ np.uint64(0x10E), 1)[:, 0]
        z = P.truncated_normal(u, -_LONE_Z, _LONE_Z)
        return math.pi / 6.0 * d_a**3 * np.exp(3.0 * self.sig_dw * z)

    def _shape_reach(self) -> float:
        """Reach over equivalent diameter of the most reaching shape the spec draws (rods and
        plates at their largest aspect, fragments at their flattest and longest)."""
        s = self.spec
        codes, aspects, flat = [P.SPHERE], [1.0], [1.0]
        for c, f, rng in ((P.ROD, "shape_rod", s.rod_aspect), (P.PLATE, "shape_plate",
                          s.plate_aspect), (P.FRAGMENT, "shape_fragment", s.fragment_aspect),
                          (P.CUBE, "shape_cube", (1.0, 1.0)),
                          (P.OCTAHEDRON, "shape_octahedron", (1.0, 1.0)),
                          (P.DECAHEDRON, "shape_decahedron", (1.0, 1.0))):  # fmt: skip
            if getattr(s, f) > 0.0:
                codes.append(c)
                aspects.append(rng[1])
                flat.append(s.fragment_flatness[0])
        n = len(codes)
        u = np.zeros((n, 2 + P.FRAGMENT_VERTICES))
        u[:, 0] = flat
        u[:, 1] = 1.0  # hexagonal plates reach farther than triangles of one volume? both:
        u[:, 2:] = 1.0  # fragment radii at their largest
        v = np.full(n, math.pi / 6.0)  # unit equivalent diameter
        sh = P.shapes_from_volume(np.array(codes), v, np.array(aspects), u, s.fragment_jitter,
                                  s.fragment_bevel)  # fmt: skip
        u[:, 1] = 0.0
        sh3 = P.shapes_from_volume(np.array(codes), v, np.array(aspects), u, s.fragment_jitter,
                                   s.fragment_bevel)  # fmt: skip
        return float(max(sh.ext.max(), sh3.ext.max(), _habits.habit_reach(s)))

    def draw_shapes(self, u: np.ndarray, vol: np.ndarray) -> tuple[np.ndarray, P.Shapes]:
        """Shape codes and geometry of particles of volumes ``vol`` from their hashed
        uniforms ``u`` (n, 8 + FRAGMENT_VERTICES): column 0 the shape, 2 the aspect, 3 the
        fragment's flatness, 4 a plate's sides, 8- the fragment's outline (1 is the
        orientation, 5-6 the shell, the caller's)."""
        s = self.spec
        code = np.searchsorted(self._shapes_cdf, u[:, 0], side="right").clip(0, len(P.SHAPES) - 1)
        aspect = np.ones(code.size)
        for c, rng in ((P.ROD, s.rod_aspect), (P.PLATE, s.plate_aspect),
                       (P.FRAGMENT, s.fragment_aspect)):  # fmt: skip
            sel = code == c
            aspect[sel] = rng[0] * np.exp(u[sel, 2] * math.log(rng[1] / rng[0]))
        su = np.zeros((code.size, 2 + P.FRAGMENT_VERTICES))
        fl = s.fragment_flatness
        su[:, 0] = fl[0] * np.exp(u[:, 3] * math.log(fl[1] / fl[0]))
        su[:, 1] = np.where(u[:, 4] < s.plate_triangle_fraction, 0.0, 1.0)
        su[:, 2:] = 2.0 * u[:, 8:] - 1.0
        cof = np.flatnonzero(code == P.COFFIN)  # particles_on_film presets: coffins, slabs
        if cof.size:
            aspect[cof], su[cof, 0], su[cof, 1] = _habits.coffin_numbers(s, u[cof])
        sh = P.shapes_from_volume(code, vol, aspect, su, s.fragment_jitter, s.fragment_bevel)
        return code, sh

    def _shape_area_factor(self) -> float:
        """A particle's mean projected area over its equivalent sphere's, over the spec's
        shape weights and parameter ranges (hashed draws, fixed per spec): a plate, a rod or a
        fragment covers more support per volume than a sphere, so ``particle_coverage``
        (projected area) asks for fewer of them."""
        u = uniform_cols(hash_ints(0x5A4EA, np.arange(1024)), 8 + P.FRAGMENT_VERTICES)
        _, sh = self.draw_shapes(u, np.full(1024, math.pi / 6.0))
        return float(np.mean(sh.area)) / (math.pi / 4.0)

    def particle_reach(self, vol: np.ndarray) -> np.ndarray:
        """A strict bound on how far a particle of volume at most ``vol`` reaches."""
        return self.shape_reach * np.cbrt(6.0 * np.asarray(vol) / math.pi)

    def member_reach(self, vol: np.ndarray) -> np.ndarray:
        """A bound on how far an aggregate of volume at most ``vol`` reaches (its count drawn
        at the conditional's +4 sd)."""
        n, d = self.agg_from_mass(np.asarray(vol, dtype=np.float64), np.full(np.shape(vol), 4.0))
        s = self.spec
        g = P.rg(n, d / 2.0, s.aggregate_df, s.aggregate_kf)
        return np.where(n > 1.5, self.ef_agg * g, 0.0) + self.particle_reach(vol)

    def agg_reach(self, n: np.ndarray, d_a: np.ndarray) -> np.ndarray:
        """How far an aggregate's material can lie from its centre (a bound)."""
        s = self.spec
        g = P.rg(n, d_a / 2.0, s.aggregate_df, s.aggregate_kf)
        return np.where(n > 1.5, self.ef_agg * g, 0.0) + self.leaf_k * d_a

    def agg_size(self, n: np.ndarray, d_a: np.ndarray) -> np.ndarray:
        """An aggregate's typical radius: of the sphere of its radius of gyration."""
        s = self.spec
        g = P.rg(n, d_a / 2.0, s.aggregate_df, s.aggregate_kf)
        return np.where(n > 1.5, g * math.sqrt(5.0 / 3.0), d_a / 2.0)

    def agl_reach(self, n: np.ndarray) -> np.ndarray:
        s = self.spec
        a = np.full(np.shape(n), self.a_mem)
        g = P.rg(n, a, s.agglomerate_df, s.agglomerate_kf)
        out = np.where(n > 1.5, self.ef_agl * g, 0.0) + self.r_mem_hi
        if s.agglomerate_sphere_fraction > 0.0:  # particles_on_film presets: dense balls
            out = np.maximum(out, _secondaries.radius(self, n) + self.r_mem_hi)
        return out

    def agl_size(self, n: np.ndarray) -> np.ndarray:
        s = self.spec
        a = np.full(np.shape(n), self.a_mem)
        return P.rg(n, a, s.agglomerate_df, s.agglomerate_kf) * math.sqrt(5.0 / 3.0)

    def halo_volume(self, r: np.ndarray | float) -> np.ndarray:
        """The expected residue halo volume (nm x m^2, the halo fraction included) round an
        aggregate of typical radius r: what a field of unresolved aggregates, or a sub-cluster
        of an agglomerate deposited whole, holds in place of halos drawn one by one."""
        s = self.spec
        r = np.asarray(r, dtype=np.float64)
        if s.residue_halo_fraction <= 0.0:
            return np.zeros(r.shape)
        lo, hi = (v * _UM for v in s.residue_halo_um)
        e_t = _log_uniform_moment(*s.residue_halo_nm, 1.0)
        e_r2 = r * r + 2.0 * r * _log_uniform_moment(lo, hi, 1.0) + _log_uniform_moment(lo, hi, 2.0)
        return s.residue_halo_fraction * (2.0 * math.pi / 3.0) * e_t * e_r2

    def halo_keep(self, overlap: Any) -> np.ndarray:
        """The share of a halo's volume that stays where ``overlap`` halos cover a point on
        average: overlapping ligand shells merge into a coat about ``residue_halo_stack``
        halo thicknesses thick instead of piling up, 1 / (1 + (overlap / stack)^4)^(1/4)
        (1 where halos are apart, stack / overlap where they crowd). It depends on where an
        object lies, never on a view's pixels, so every level of detail holds the same."""
        o = np.asarray(overlap, dtype=np.float64)
        return 1.0 / (1.0 + (o / self.spec.residue_halo_stack) ** 4) ** 0.25

    def halo_overlap_free(self, f: Any) -> np.ndarray:
        """The halos of free aggregates covering a point where the deposit factor is f."""
        return self.spec.residue_halo_fraction * self.rate_free * np.asarray(f) * self.halo_area

    def halo_overlap_agl(self, n: Any) -> np.ndarray:
        """The halos of an agglomerate's n members covering a point of it, on average."""
        n = np.asarray(n, dtype=np.float64)
        big_r = self.agl_size(n) + self.a_mem + math.sqrt(self.halo_area / math.pi)
        return self.spec.residue_halo_fraction * n * self.halo_area / (math.pi * big_r * big_r)

    def _mean_shell_share(self) -> float:
        """The shell's share of the particles' volume (volume-weighted over the sizes:
        what a blob or a field of many particles holds; hashed draws, fixed per spec)."""
        s = self.spec
        if not s.shell_material or s.shell_fraction <= 0.0:
            return 0.0
        u = uniform_cols(hash_ints(0x5E11, np.arange(2048)), 2)
        d = np.exp(self.mu_d + s.particle_sigma * P.norm_ppf(u[:, 0]))
        lo, hi = s.shell_nm
        t = lo * np.exp(u[:, 1] * math.log(hi / lo)) * _NM
        k = np.clip(1.0 - 2.0 * t / d, 0.1, 1.0)
        v = d**3
        return s.shell_fraction * float(np.sum(v * (1.0 - k**3)) / np.sum(v))


# ---------------------------------------------------------------------------------------------
# one render
# ---------------------------------------------------------------------------------------------


@dataclass
class _Roots:
    """Objects drawn from a population's classes in a view."""

    x: np.ndarray
    y: np.ndarray
    h: np.ndarray
    k: np.ndarray
    u: np.ndarray  # spare hashed uniforms (n, m)


class _Render(_RenderBase):
    """Everything one view needs; ``run`` returns its CompactMaterialMap."""

    def __init__(self, world: ParticlesOnFilm, grid: Grid) -> None:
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
        self.phase_ix = {k: i for i, k in enumerate(world.compact_phases)}
        self.parts: list[list[tuple[np.ndarray, np.ndarray]]] = [[] for _ in world.compact_phases]
        self.cov_res: list[tuple[np.ndarray, np.ndarray]] = []
        self.cov_sub: list[tuple[np.ndarray, np.ndarray]] = []
        self.own_agg: list[tuple[np.ndarray, np.ndarray]] = []
        self.own_agl: list[tuple[np.ndarray, np.ndarray]] = []
        self.hydro = np.zeros(self.npix)  # residue halos (stacked thickness, nm)
        self.hydro_film = np.zeros(self.npix)  # the residue film
        # label tables, deferred in hierarchy order at the end
        self.lab_agl: list[dict[str, Any]] = []
        self.lab_agg: list[dict[str, Any]] = []
        self.lab_part: list[tuple] = []
        self.lab_salt: list[tuple] = []
        self.lab_dust: list[tuple] = []
        self.lab_res: list[tuple] = []
        self.lab_ring: list[tuple] = []
        self.centres: list[tuple[np.ndarray, np.ndarray]] = []  # every particle drawn (for nn)
        self.n_centres = 0
        self._px_cache: dict[str, np.ndarray] = {}
        self.field_classes: list[tuple[str, list[int]]] = []
        self.hydro_parts: list[tuple[np.ndarray, np.ndarray]] = []
        self._coarse_mode = False
        #: How far a residue halo reaches beyond its object: views cull objects by it too.
        sp = world.spec
        self.halo_margin = sp.residue_halo_um[1] * _UM if sp.residue_halo_fraction > 0 else 0.0
        #: An object's reach bound times this, plus ``_shift_max``: how far from the view a
        #: drawn object may lie (it may come to rest a rim offset past a rim).
        self.reach_k = 1.0 + max(0.3, sp.hole_rim_offset[1])

    # ----- driver -----------------------------------------------------------------------

    def run(self) -> MaterialMap:
        base = self.w.base.render(self.g)
        self.base = base
        self.opaque = base.opaque
        self.open_flat = 1.0 - base.opaque.ravel().astype(np.float64)
        self._base_maps()
        self._view_density()
        self._agglomerates()
        self._aggregates()
        self._islands()
        self._salt()
        self._dust()
        # nanosheets (2026-10-15): the sheets, their residue, crystals and grains
        self.sheet_out = _sheets.render(self) if self.w.sheets is not None else None
        self._fields()
        self._residue_film()
        self._ring()
        return self._compose()

    # ----- the carrier's maps -------------------------------------------------------------

    def _base_maps(self) -> None:
        n = self.npix
        sq = np.zeros(n)
        sup = np.zeros(n)
        brk = np.zeros(n)
        cells: list[Instance] = []
        self.holes_resolved = True
        for inst in self.base.instances:
            if inst.cls == "square":
                sq[inst.pixels] = inst.weights
                cells.append(inst)
            elif inst.cls in ("support_aC", "support_SiNx"):
                sup[inst.pixels] = inst.weights
                # the films world's own word on whether it drew the holes or their mean
                self.holes_resolved &= bool(inst.attrs.get("holes_resolved", 1))
            elif inst.cls == "support_broken":
                brk[inst.pixels] += inst.weights
        self.in_cell = sq > 0.0
        self.sq_share = np.clip(sq, 0.0, 1.0)
        den = np.maximum(sq, 1e-9)
        self.sup_frac = np.where(self.in_cell, np.clip(sup / den, 0.0, 1.0), 0.0)
        self.broken_frac = np.where(self.in_cell, np.clip(brk / den, 0.0, 1.0), 0.0)
        # squares carry their deposit state; the grid its material
        if cells:
            i = np.array([c.attrs["ix"] for c in cells])
            j = np.array([c.attrs["iy"] for c in cells])
            cf = self.w.cell_factors(i, j)
            for c, q, salt in zip(cells, cf["q"], cf["salt"], strict=True):
                c.attrs["deposit_factor"] = float(q)
                c.attrs["empty"] = int(q == 0.0)
                c.attrs["salt"] = int(salt)
        for inst in self.base.instances:
            if inst.cls == "grid_bar":
                inst.attrs["material"] = self.s.grid_material
        self.ultra_px: np.ndarray | None = None
        self.ut_cell: tuple[np.ndarray, np.ndarray] | None = None
        if self.s.ultrathin:
            self._ultrathin_maps()

    def _ultrathin_maps(self) -> None:
        """The ultrathin film per pixel (``ultra_px``: the share of the pixel's openings it
        spans) and, while the net's openings span ``_UT_CELL_PX`` px or more, the lacey cell
        of every pixel (``ut_cell``, for the openings' instances). Block corners an eighth
        of an opening apart are evaluated exactly (``_lacey_at``); a block whose corners lie
        in one cell, and none near a torn film edge, is that cell's (cells are convex);
        every pixel of the others takes the nearest of its block's corner cells' seeds, and
        near a torn edge the film rule (``_film_at``) on the two nearest. Below that an
        opening's film is the mean (a 3 nm film's absence from a few-pixel opening does not
        show)."""
        s, g, w = self.s, self.g, self.w
        cell_m = s.lacey_cell_um * _UM
        cell_px = cell_m / self.p
        if cell_px < _UT_CELL_PX:
            self.ultra_px = np.full(self.npix, 1.0 - s.ultrathin_missing_fraction)
            return
        f = int(min(max(2, cell_px // 8), 16))
        nbx, nby = -(-g.nx // f), -(-g.ny // f)
        cc = np.arange(nbx + 1, dtype=np.float64) * f
        rr = np.arange(nby + 1, dtype=np.float64) * f
        x, y = g.pixel_to_world(cc[None, :], rr[:, None])
        x, y = (a.ravel() for a in np.broadcast_arrays(x, y))
        e, _, present, _, _, c1, c2 = w._lacey_at(x, y)
        f1 = w.film_of(*c1)
        f2 = w.film_of(*c2)
        # a corner near a torn edge: its film differs from its neighbour's, no strand between
        # (the edge strays at most 0.5 _NODE_SCALE roughness cells: value noise's extreme)
        reach = s.ultrathin_tear_roughness * cell_m * 0.5 * _NODE_SCALE + 1.5 * f * self.p
        tear = (f1 != f2) & ~present & (e < reach)
        shp = (nby + 1, nbx + 1)
        k1 = (c1[1] * np.int64(1 << 32) + c1[0]).reshape(shp)
        t = tear.reshape(shp)
        corner = (k1[:-1, :-1], k1[:-1, 1:], k1[1:, :-1], k1[1:, 1:])
        same = (corner[0] == corner[1]) & (corner[0] == corner[2]) & (corner[0] == corner[3])
        torn_b = t[:-1, :-1] | t[:-1, 1:] | t[1:, :-1] | t[1:, 1:]
        def spread(a: np.ndarray) -> np.ndarray:  # a block's value on its pixels
            b = a.reshape(shp)[:-1, :-1]
            return np.repeat(np.repeat(b, f, axis=0), f, axis=1)[: g.ny, : g.nx].ravel()

        cx = spread(c1[0].astype(np.int32)).astype(np.int64)
        cy = spread(c1[1].astype(np.int32)).astype(np.int64)
        film = spread(f1)
        # the openings' pixels of the other blocks (a strand's pixels need neither)
        opening = (self.sup_frac + self.broken_frac < 1.0 - 1e-6).reshape(g.ny, g.nx)
        for torn in (False, True):
            bad = (torn_b if torn else ~same & ~torn_b).ravel()
            eb = np.flatnonzero(bad)
            if eb.size == 0:
                continue
            by, bx = eb // nbx, eb % nbx
            oi, oj = np.divmod(np.arange(f * f), f)
            pi = np.minimum(by[:, None] * f + oi[None, :], g.ny - 1)
            pj = np.minimum(bx[:, None] * f + oj[None, :], g.nx - 1)
            ok = opening[pi, pj].ravel()
            blk = np.repeat(np.arange(eb.size), f * f)[ok]
            pix = (pi * g.nx + pj).ravel()[ok]
            if pix.size == 0:
                continue
            # candidates: the four corners' nearest cells (and, by a torn edge, second nearest)
            nodes = np.stack([by * (nbx + 1) + bx, by * (nbx + 1) + bx + 1,
                              (by + 1) * (nbx + 1) + bx, (by + 1) * (nbx + 1) + bx + 1], 1)
            cand_x, cand_y = c1[0][nodes], c1[1][nodes]
            if torn:
                cand_x = np.concatenate([cand_x, c2[0][nodes]], 1)
                cand_y = np.concatenate([cand_y, c2[1][nodes]], 1)
            sx, sy = w.lacey_seed(cand_x, cand_y)
            px, py = g.pixel_to_world(pix % g.nx + 0.5, pix // g.nx + 0.5)
            d2 = (px[:, None] - sx[blk]) ** 2 + (py[:, None] - sy[blk]) ** 2
            rows = np.arange(pix.size)
            a1 = np.argmin(d2, axis=1)
            p1 = (cand_x[blk, a1], cand_y[blk, a1])
            cx[pix], cy[pix] = p1
            if not torn:
                film[pix] = w.film_of(*p1)
                continue
            kc = cand_y[blk] * np.int64(1 << 32) + cand_x[blk]
            d2b = np.where(kc == kc[rows, a1][:, None], np.inf, d2)
            a2 = np.argmin(d2b, axis=1)
            p2 = (cand_x[blk, a2], cand_y[blk, a2])
            sep = np.hypot(sx[blk, a2] - sx[blk, a1], sy[blk, a2] - sy[blk, a1])
            ee = (d2b[rows, a2] - d2[rows, a1]) / (2.0 * np.maximum(sep, 1e-15))
            two = np.isfinite(ee)
            fb = w.film_of(*p1)
            if np.any(two):
                q1, q2 = (p1[0][two], p1[1][two]), (p2[0][two], p2[1][two])
                fb[two] = w._film_at(px[two], py[two], ee[two], q1, q2, w.lacey_present(q1, q2))
            film[pix] = fb
        self.ultra_px = film.astype(np.float64)
        self.ut_cell = (cx, cy)

    def _opening_instances(self) -> None:
        """The ultrathin film over each lacey opening in view and each opening it leaves bare,
        as instances (``support_aC`` of kind "ultrathin", ``hole`` of kind "lacey_opening"),
        while the openings span ``_UT_CELL_PX`` px and number at most
        ``_MAX_OTHER_INSTANCES`` pieces: whether a particle lies on 3 nm of carbon or over
        vacuum is what an operator looks for on this support."""
        if self.ut_cell is None or self.ultra_px is None:
            return
        s, w = self.s, self.w
        h = np.clip(1.0 - self.sup_frac - self.broken_frac, 0.0, 1.0) * self.open_flat
        pix = np.flatnonzero((h > 0.01) & self.in_cell)
        if pix.size == 0:
            return
        cx, cy = self.ut_cell[0][pix], self.ut_cell[1][pix]
        fl = self.ultra_px[pix] > 0.5
        # cells of a view are few: a small key, sorted by radix
        x0, y0 = int(cx.min()), int(cy.min())
        ny_ = int(cy.max()) - y0 + 1
        key = ((cx - x0) * ny_ + (cy - y0)) * 2 + fl
        small = int(key.max()) < 32000
        order = np.argsort(key.astype(np.int16) if small else key, kind="stable")
        ks = key[order]
        cut = np.concatenate([[0], np.flatnonzero(np.diff(ks)) + 1, [ks.size]])
        if cut.size - 1 > _MAX_OTHER_INSTANCES:
            return
        first = order[cut[:-1]]
        px, py = self.g.pixel_to_world(pix[first] % self.g.nx + 0.5, pix[first] // self.g.nx + 0.5)
        ci, cj = w.base.cell_of(px, py)
        sq = w.base.ids("square", ci, cj)
        key0 = w.key("opening")
        for q in range(cut.size - 1):
            sel = pix[order[cut[q]:cut[q + 1]]]
            film = bool(fl[first[q]])
            iid = instance_id(key0, int(cx[first[q]]), int(cy[first[q]]), int(film))
            par = int(sq[q])
            self.parent_of[iid] = par
            if film:
                cls, attrs = "support_aC", {"kind": "ultrathin", "thickness_nm": s.ultrathin_nm}
            else:
                cls, attrs = "hole", {"kind": "lacey_opening"}
            self._defer(iid, par, cls, attrs, sel, h[sel])

    def _open_maps(self) -> tuple[np.ndarray, np.ndarray]:
        """Per pixel, shares of its cell area: where the support holds what lands (film,
        strand, the ultrathin film) and where an opening lies under it (broken-out support
        is neither)."""
        h = np.clip(1.0 - self.sup_frac - self.broken_frac, 0.0, 1.0)
        if self.ultra_px is None:
            return self.sup_frac, h
        return self.sup_frac + h * self.ultra_px, h * (1.0 - self.ultra_px)

    # ----- the deposit density over the view ----------------------------------------------

    def _view_density(self) -> None:
        """The mean density factor over the view (8 x 8 samples): what decides, per class,
        between objects and a field."""
        g = self.g
        k = (np.arange(8) + 0.5) * (g.nx / 8)
        r = (np.arange(8) + 0.5) * (g.ny / 8)
        x, y = g.pixel_to_world(k[None, :], r[:, None])
        x, y = (np.broadcast_to(a, (8, 8)).ravel() for a in (x, y))
        self.f_view = float(np.mean(self.w._factor(x, y)))
        self.f_view_drop = float(np.mean(self.w.drop_level(x, y)))
        x0, y0, x1, y1 = self.bounds
        self.view_w, self.view_h = x1 - x0, y1 - y0

    def _decide(self, table: _Classes, rate: float, budget: int, follow: str = "all"
                ) -> tuple[list[int], list[int]]:  # fmt: skip
        """Classes drawn object by object, and classes rendered as a field, in this view:
        resolved classes always (within a generous tile count), unresolved ones while the
        view expects at most ``budget`` such objects (what its support keeps of them), and
        those under ``_TINY_PX`` in radius at most ``_TINY_BUDGET`` (a field is what they
        are at the pixel)."""
        f = self.f_view if follow == "all" else self.f_view_drop
        avail = self.w.availability(table.r_mid)
        objects: list[int] = []
        field: list[int] = []
        spent = 0.0
        spent_tiny = 0.0
        order = np.argsort(-table.r_mid, kind="stable")
        for k in order:
            k = int(k)
            if table.p[k] <= 0.0 or rate <= 0.0:
                continue
            reach = self.reach_k * float(table.r_hi[k]) + self._shift_max()
            area = (self.view_w + 2 * reach) * (self.view_h + 2 * reach)
            lam = rate * table.p[k] * f * float(avail[k]) * area
            tiles = area / table.tile[k] ** 2
            resolved = table.r_mid[k] >= _RESOLVED_PX * self.p
            tiny = table.r_mid[k] < _TINY_PX * self.p
            if resolved and tiles <= 50 * _MAX_TILES:
                objects.append(k)
            elif (tiles <= _MAX_TILES and spent + lam <= budget
                  and (not tiny or spent_tiny + lam <= _TINY_BUDGET)):  # fmt: skip
                objects.append(k)
                spent += lam
                spent_tiny += lam if tiny else 0.0
            else:
                field.append(k)
        return objects, field

    def _shift_max(self) -> float:
        """How far drying can move an object toward a rim, beyond its own reach times
        ``reach_k`` (the rim offset)."""
        s = self.s
        if s.hole_capture_fraction <= 0.0 or s.support == "continuous":
            return 0.0
        return s.hole_capture_um * _UM

    # ----- drawing roots ------------------------------------------------------------------

    def _draw_roots(self, purpose: str, table: _Classes, classes: list[int], rate: float,
                    n_params: int, follow: str = "all", margin: float = 0.0) -> _Roots:  # fmt: skip
        """Poisson objects of the given classes in the tiles round the view (``margin`` more:
        their halos), thinned by the deposit density (``follow``: "all" factors, or "drop"
        alone); hashed parameters."""
        empty = _Roots(np.zeros(0), np.zeros(0), np.zeros(0, np.uint64), np.zeros(0, np.int64),
                       np.zeros((0, n_params)))  # fmt: skip
        if not classes or rate <= 0.0:
            return empty
        txl, tyl, kl, tl = [], [], [], []
        shift = self._shift_max() + margin
        for k in classes:
            t = float(table.tile[k])
            reach = self.reach_k * float(table.r_hi[k]) + shift
            tx, ty = tiles_overlapping(self.g.world_bounds(reach), t)
            txl.append(tx)
            tyl.append(ty)
            kl.append(np.full(tx.size, k, dtype=np.int64))
            tl.append(np.full(tx.size, t))
        tx, ty, kk, tt = (np.concatenate(a) for a in (txl, tyl, kl, tl))
        x0, y0 = tx * tt, ty * tt
        bound = self._bound(x0, y0, x0 + tt, y0 + tt, follow)
        lam = rate * table.p[kk] * tt * tt * bound
        key = self.w.key(purpose)
        cnt = P.poisson_draw(uniform_cols(hash_ints(key, tx, ty, kk), 1)[:, 0], lam)
        tot = int(cnt.sum())
        if tot == 0:
            return empty
        tile = np.repeat(np.arange(tx.size), cnt)
        slot = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        h = _child_hash(hash_ints(key ^ 0x7E57ED, tx, ty, kk)[tile], slot)
        u = uniform_cols(h, n_params + 3)
        x = (tx[tile] + u[:, 0]) * tt[tile]
        y = (ty[tile] + u[:, 1]) * tt[tile]
        if follow == "all":
            f = self.w._factor(x, y)
        elif follow == "drop":
            f = self._salt_factor(x, y)
        else:
            f = np.ones(x.size)
        keep = u[:, 2] * bound[tile] < f
        return _Roots(x[keep], y[keep], h[keep], kk[tile][keep], u[keep, 3:])

    def _salt_factor(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Salt follows the drops, in the squares where it crystallised."""
        cf = self.w.cells_at(x, y)
        ok = cf["salt"] & (cf["q"] > 0.0) & cf["valid"]  # an empty square was never wetted
        return np.where(ok & _in_box(x, y, cf), self.w.drop_level(x, y), 0.0)

    def _bound(self, x0: np.ndarray, y0: np.ndarray, x1: np.ndarray, y1: np.ndarray,
               follow: str) -> np.ndarray:  # fmt: skip
        """An upper bound of the thinning factor over tiles."""
        d = self.w._drop_bound(x0, y0, x1, y1)
        if follow != "all":
            return d if follow == "drop" else np.ones(x0.size)
        pitch = self._pitch()
        qmax = np.full(x0.size, self.w._q_max())
        small = (x1 - x0) <= pitch
        if np.any(small):
            idx = np.flatnonzero(small)
            best = np.zeros(idx.size)
            for cx, cy in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
                cf = self.w.cells_at(cx[idx], cy[idx])
                best = np.maximum(best, cf["q"] * cf["gmax"])
            qmax[idx] = best * self.w.bar_max
        return d * qmax

    def _pitch(self) -> float:
        s = self.s
        return (25.4e-3 / s.mesh_per_inch) if s.carrier == "mesh" else s.chip_window_pitch_um * _UM

    # ----- settling over holes ------------------------------------------------------------

    def _settle(self, x: np.ndarray, y: np.ndarray, reach: np.ndarray, h: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
        """Where drying leaves objects of typical radius ``reach``: (kept, x, y, over_hole)
        (module docstring; ``_settle_exact``).

        Over random holes the films world renders as their mean (under a pixel, or too many
        to draw), objects smaller than the largest hole are kept with the availability of
        their size (``ParticlesOnFilm.availability``) where they landed, by a hashed draw
        of their own: in expectation what the exact rules keep, the same in every view of
        that pixel size, and no millimetre of holes enumerated to settle them."""
        s = self.s
        if s.support == "continuous" and s.square_broken_fraction <= 0.0:
            return np.ones(x.size, dtype=bool), x, y, np.zeros(x.size, dtype=bool)
        if not self.holes_resolved and s.support == "holey" and s.holes == "random":
            small = reach < self.w.hole_r_max()
            if np.any(small):
                kept = np.ones(x.size, dtype=bool)
                over = np.zeros(x.size, dtype=bool)
                i = np.flatnonzero(small)
                u = uniform_cols(h[i] ^ np.uint64(0x5E771E), 1)[:, 0]
                kept[i] = (u < self.w.availability(reach[i])) & ~self.w._broken_at(x[i], y[i])
                big = np.flatnonzero(~small)
                if big.size:
                    k2, x2, y2, o2 = self._settle_exact(x[big], y[big], reach[big], h[big])
                    kept[big], over[big] = k2, o2
                    x, y = x.copy(), y.copy()
                    x[big], y[big] = x2, y2
                return kept, x, y, over
        return self._settle_exact(x, y, reach, h)

    def _settle_exact(self, x: np.ndarray, y: np.ndarray, reach: np.ndarray, h: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
        """Drying's rules at each object's own point: one over an opening that reaches its
        rim is held there (``hole_hold_fraction``); of the rest ``hole_keep_fraction``
        stay suspended, ``hole_capture_fraction`` of those within ``hole_capture_um`` of a
        rim are drawn to it and come to rest with their centre ``hole_rim_offset`` of their
        radius past it (drawn per object; under 1 they overhang the opening), the others
        are lost; broken-out support holds nothing."""
        s = self.s
        sup = self.w.support_at(x, y, reach, signed=False)
        over = ~sup["on"]
        if not np.any(over):
            return np.ones(x.size, dtype=bool), x, y, over
        u = uniform_cols(h ^ np.uint64(0x5E771E), 4)
        held = over & np.isfinite(sup["depth"]) & (reach >= sup["depth"])
        held &= u[:, 0] < s.hole_hold_fraction
        rest = over & ~held
        kept = rest & np.isfinite(sup["depth"]) & (u[:, 1] < s.hole_keep_fraction)
        near = sup["depth"] <= s.hole_capture_um * _UM
        cap = rest & ~kept & sup["rim"] & near & (u[:, 2] < s.hole_capture_fraction)
        lost = rest & ~kept & ~cap
        lo, hi = s.hole_rim_offset
        off = lo * np.exp(u[:, 3] * math.log(hi / lo))
        shift = np.where(cap, sup["depth"] + off * reach, 0.0)
        x = x + shift * sup["dx"]
        y = y + shift * sup["dy"]
        return ~lost, x, y, over & ~cap

    # ----- agglomerates -------------------------------------------------------------------

    def _agglomerates(self) -> None:
        w, s = self.w, self.s
        self.members: dict[str, Any] | None = None
        if w.rate_agl <= 0.0:
            return
        objects, field = self._decide(w.agl, w.rate_agl, _ENUM_BUDGET["agl"])
        self.field_classes.append(("agl", field))
        hm = self.halo_margin
        roots = self._draw_roots("agl", w.agl, objects, w.rate_agl, 2, margin=hm)
        if roots.x.size == 0:
            return
        if s.agglomerate_sphere_fraction > 0.0:  # particles_on_film presets: dense balls
            roots = _secondaries.split_off(self, roots)
            if roots.x.size == 0:
                return
        z = _truncated_by_class(roots.u[:, 0], roots.k, w.agl)
        n = np.maximum(1.0, np.round(np.exp(w.mu_agl + w.sig_agl * z)))
        mass = n * w.mean_agg_mass
        reach = w.agl_reach(n)
        ok, x, y, over = self._settle(roots.x, roots.y, w.agl_size(n) + w.a_mem, roots.h)
        x, y, n, mass, reach, h, over = (a[ok] for a in (x, y, n, mass, reach, roots.h, over))
        vis = self._cull(x, y, reach + hm)
        x, y, n, mass, reach, h, over = (a[vis] for a in (x, y, n, mass, reach, h, over))
        if x.size == 0:
            return
        ids = instance_ids(h)
        sup = self._support_ids(x, y)
        # labels: every agglomerate reaching the view a pixel across (few)
        lab = np.full(x.size, -1, dtype=np.int64)
        big = np.flatnonzero(2.0 * reach >= self.p)
        big = big[np.argsort(-reach[big], kind="stable")][:_MAX_OTHER_INSTANCES]
        for k in big:
            lab[k] = len(self.lab_agl)
            self.lab_agl.append({
                "id": int(ids[k]), "parent": int(sup[k]),
                "attrs": {"n_aggregates": int(n[k]),
                          "diameter_nm": float(2 * (w.agl_size(n[k:k + 1])[0] + w.a_mem) / _NM),
                          "reach_nm": float(reach[k] / _NM),
                          "rg_nm": float(P.rg(n[k:k + 1], np.array([w.a_mem]), s.agglomerate_df,
                                              s.agglomerate_kf)[0] / _NM),
                          "fractal_dimension": s.agglomerate_df, "material": s.material,
                          "over_hole": int(over[k])},
            })  # fmt: skip
        self.parent_of.update(zip(ids.tolist(), sup.tolist(), strict=True))
        L = np.log2(np.maximum(n, 2.0))
        split = w.sig_m / np.sqrt(L)
        nodes = P.expand(x, y, n, mass, h, np.full(x.size, w.a_mem), s.agglomerate_df,
                         s.agglomerate_kf, split, _STOP_RG_PX * self.p, self.bounds,
                         lambda vol, root: w.member_reach(vol) + hm)  # fmt: skip
        blob = nodes.n > 1
        if np.any(blob):
            b = np.flatnonzero(blob)
            g = P.rg(nodes.n[b], np.full(b.size, w.a_mem), s.agglomerate_df, s.agglomerate_kf)
            self._blobs(nodes.x[b], nodes.y[b], nodes.vol[b], g + w.a_mem,
                        nodes.vol[b] * (w.mean_agg_area / max(w.mean_agg_mass, 1e-60)),
                        np.full(b.size, -1), lab[nodes.root[b]])  # fmt: skip
            if w.halo_member > 0.0:
                # the members' residue halos, in expectation, over where the members are:
                # lumps of the sub-cluster's extent and a halo's reach (not one pixel)
                r_px = (g + w.a_mem + w.halo_reach) / self.p
                vol_h = nodes.n[b] * w.halo_member * w.halo_keep(
                    w.halo_overlap_agl(n[nodes.root[b]]))
                vol_h = vol_h * w.halo_keep(w.halo_overlap_free(w._factor(nodes.x[b],
                                                                          nodes.y[b])))  # fmt: skip
                one = r_px < 1.0
                if np.any(one):
                    self._point_hydro(nodes.x[b][one], nodes.y[b][one], vol_h[one])
                if not np.all(one):
                    self._halo_field(nodes.x[b][~one], nodes.y[b][~one], vol_h[~one],
                                     r_px[~one])  # fmt: skip
        m = np.flatnonzero(~blob)
        if m.size:
            r = nodes.root[m]
            self.members = {
                "x": nodes.x[m], "y": nodes.y[m], "mass": nodes.vol[m], "h": nodes.h[m],
                "parent": ids[r], "agl": lab[r], "agl_id": ids[r], "over": over[r],
                "agl_n": n[r],
            }  # fmt: skip

    # ----- aggregates ---------------------------------------------------------------------

    def _aggregates(self) -> None:
        w, s = self.w, self.s
        objects, field = self._decide(w.agg, w.rate_free, _ENUM_BUDGET["agg"])
        self.field_classes.append(("agg", field))
        hm = self.halo_margin
        roots = self._draw_roots("agg", w.agg, objects, w.rate_free, 2, margin=hm)
        xs, ys, ns, ds, ms, hs, par, agl, agl_id, over_l = [], [], [], [], [], [], [], [], [], []
        agl_n: list[np.ndarray] = []  # the count of a member's agglomerate (0: free)
        if roots.x.size:
            z = _truncated_by_class(roots.u[:, 0], roots.k, w.agg)
            n, d_a, mass = w.agg_split(z, P.norm_ppf(roots.u[:, 1]))
            lone = n == 1
            mass = np.where(lone, w.lone_volume(d_a, roots.h), mass)
            reach = np.where(lone, w.particle_reach(mass), w.agg_reach(n, d_a))
            size = np.where(lone, 0.5 * np.cbrt(6.0 * mass / math.pi), w.agg_size(n, d_a))
            ok, x, y, over = self._settle(roots.x, roots.y, size, roots.h)
            x, y, n, d_a, mass, reach, h, over = (
                a[ok] for a in (x, y, n, d_a, mass, reach, roots.h, over)
            )
            vis = self._cull(x, y, np.maximum(reach, w.agg_size(n, d_a) + hm))
            xs.append(x[vis])
            ys.append(y[vis])
            ns.append(n[vis])
            ds.append(d_a[vis])
            ms.append(mass[vis])
            hs.append(h[vis])
            par.append(self._support_ids(x[vis], y[vis]))
            agl.append(np.full(int(vis.sum()), -1, dtype=np.int64))
            agl_id.append(np.zeros(int(vis.sum()), dtype=np.int64))
            agl_n.append(np.zeros(int(vis.sum())))
            over_l.append(over[vis])
        # particles_on_film presets: the dense balls' members join the fractal ones'
        self.members = _secondaries.merge(self.members, getattr(self, "sphere_members", None))
        if self.members is not None:
            mb = self.members
            zn = P.norm_ppf(uniform_cols(mb["h"] ^ np.uint64(0xA66), 1)[:, 0])
            n, d_a = w.agg_from_mass(mb["mass"], zn)
            reach = w.agg_reach(n, d_a)
            vis = self._cull(mb["x"], mb["y"], np.maximum(reach, w.agg_size(n, d_a) + hm))
            xs.append(mb["x"][vis])
            ys.append(mb["y"][vis])
            ns.append(n[vis])
            ds.append(d_a[vis])
            ms.append(mb["mass"][vis])
            hs.append(mb["h"][vis])
            par.append(mb["parent"][vis])
            agl.append(mb["agl"][vis])
            agl_id.append(mb["agl_id"][vis])
            agl_n.append(mb["agl_n"][vis].astype(np.float64))
            over_l.append(mb["over"][vis])
        if not xs:
            return
        x, y, n, d_a, mass, h = (np.concatenate(a) for a in (xs, ys, ns, ds, ms, hs))
        parent, agl_lab, agl_ids = np.concatenate(par), np.concatenate(agl), np.concatenate(agl_id)
        over = np.concatenate(over_l)
        if x.size == 0:
            return
        ids = instance_ids(h)
        reach = w.agg_reach(n, d_a)
        # aggregate labels (two particles or more), the largest first
        lab = np.full(x.size, -1, dtype=np.int64)
        multi = np.flatnonzero((n >= 2) & (2.0 * reach >= self.p))
        multi = multi[np.argsort(-reach[multi], kind="stable")][:_MAX_AGGREGATE_INSTANCES]
        rgs = P.rg(n, d_a / 2.0, s.aggregate_df, s.aggregate_kf)
        sizes = w.agg_size(n, d_a)
        for k in multi:
            lab[k] = len(self.lab_agg)
            self.lab_agg.append({
                "id": int(ids[k]), "parent": int(parent[k]), "kind": "fractal",
                "attrs": {"n_particles": int(n[k]), "rg_nm": float(rgs[k] / _NM),
                          "diameter_nm": float(2.0 * sizes[k] / _NM),
                          "reach_nm": float(reach[k] / _NM),
                          "particle_diameter_nm": float(d_a[k] / _NM),
                          "fractal_dimension": s.aggregate_df, "material": s.material,
                          "agglomerate": int(agl_ids[k]), "over_hole": int(over[k])},
            })  # fmt: skip
        two = n >= 2
        self.parent_of.update(zip(ids[two].tolist(), parent[two].tolist(), strict=True))
        L = np.log2(np.maximum(n, 2.0))
        split = 3.0 * w.sig_dw / np.sqrt(L)
        stop = self._leaf_stops(n, d_a)
        nodes = P.expand(x, y, n, mass, h, d_a / 2.0, s.aggregate_df, s.aggregate_kf, split,
                         stop, self.bounds, lambda vol, root: w.particle_reach(vol))  # fmt: skip
        blob = nodes.n > 1
        if np.any(blob):
            b = np.flatnonzero(blob)
            r = nodes.root[b]
            g = P.rg(nodes.n[b], d_a[r] / 2.0, s.aggregate_df, s.aggregate_kf)
            area = nodes.vol[b] * 1.5 / d_a[r] * math.exp(-2.5 * w.sig_dw**2) * w.area_k
            # a sub-cluster the leaf budget cut is a box of its own extent (a few pixels)
            cap = np.where(g <= _STOP_RG_PX * self.p * (1.0 + 1e-9), self.p, np.inf)
            self._blobs(nodes.x[b], nodes.y[b], nodes.vol[b], g + d_a[r] / 2.0, area,
                        lab[r], agl_lab[r], cap, nodes.n[b], nodes.h[b])  # fmt: skip
            self._add_centres(nodes.x[b], nodes.y[b])  # their particles, for nn distances
        leaf = np.flatnonzero(~blob)
        if leaf.size:
            r = nodes.root[leaf]
            # a lone particle hangs from what its aggregate would have
            par_leaf = np.where(n[r] >= 2, ids[r], parent[r])
            agg_id = np.where(n[r] >= 2, ids[r], 0)
            self._particles(nodes.x[leaf], nodes.y[leaf], nodes.vol[leaf], nodes.h[leaf],
                            lab[r], agl_lab[r], par_leaf, agg_id, agl_ids[r])  # fmt: skip
        # residue halos round aggregates (and isolated particles) a pixel or more across
        if s.residue_halo_fraction > 0.0:
            # halos merge where they crowd: the free ones' density here, an agglomerate's own
            n_agl = np.concatenate(agl_n)
            keep = w.halo_keep(w.halo_overlap_free(w._factor(x, y)))
            keep = keep * np.where(n_agl > 0, w.halo_keep(w.halo_overlap_agl(np.maximum(n_agl, 1.0))),
                                   1.0)  # fmt: skip
            self._halos(x, y, w.agg_size(n, d_a), h, parent, keep)

    # ----- deposits -----------------------------------------------------------------------

    def _blobs(self, x: np.ndarray, y: np.ndarray, vol: np.ndarray, radius: np.ndarray,
               area: np.ndarray, agg_lab: np.ndarray, agl_lab: np.ndarray,
               cap: np.ndarray | float | None = None, units: np.ndarray | None = None,
               h: np.ndarray | None = None) -> None:  # fmt: skip
        """Sub-clusters deposited whole, covered 1 - exp(-particle area / their area)
        (area-weighted Boolean cover). A node cut at under a pixel of radius of gyration is
        a box of at most a pixel (``cap``, default the pixel); one the leaf budget cut
        (``cap`` inf) of at most ``_LUMP_DOTS`` particles (``units``) is that many dots, a
        box of one particle's area and volume each, scattered over its extent by hashes of
        its own (``h``): a crowded film keeps the size of its particles, not a second
        population of dim discs. A larger one is a round lump a pixel or more in radius:
        the geometric mean of the disc its particles' area would fill and its extent
        ``radius`` (a cluster of eight spheres of radius a is a lump of 3.2 a)."""
        cap_ = np.broadcast_to(np.asarray(self.p if cap is None else cap, dtype=float), x.shape)
        is_lump = np.isinf(cap_)
        if units is not None and h is not None and np.any(is_lump):
            dots = np.flatnonzero(is_lump & (units <= _LUMP_DOTS))
            if dots.size:
                m = units[dots].astype(np.int64)
                rep = np.repeat(dots, m)
                slot = np.arange(rep.size) - np.repeat(np.cumsum(m) - m, m)
                u = uniform_cols(_child_hash(h[rep] ^ np.uint64(0xD075), slot), 2)
                rr = (radius[rep] - np.sqrt(area[rep] / m.repeat(m) / math.pi)) * np.sqrt(u[:, 0])
                ang = 2.0 * math.pi * u[:, 1]
                share = 1.0 / m.repeat(m)
                st = P.box_stamp(self.g, x[rep] + rr * np.cos(ang), y[rep] + rr * np.sin(ang),
                                 area[rep] * share)  # fmt: skip
                self._mix(st, vol[rep] * share, "sub", agg_lab[rep], agl_lab[rep])
                is_lump = is_lump.copy()
                is_lump[dots] = False
                keep = np.ones(x.size, dtype=bool)
                keep[dots] = False
                x, y, vol, radius, area = x[keep], y[keep], vol[keep], radius[keep], area[keep]
                agg_lab, agl_lab, cap_, is_lump = (agg_lab[keep], agl_lab[keep], cap_[keep],
                                                   is_lump[keep])  # fmt: skip
        radius = np.where(is_lump, np.sqrt(np.sqrt(area / math.pi) * radius), radius)
        lump = np.flatnonzero(is_lump & (radius >= self.p))
        boxed = np.flatnonzero(~(is_lump & (radius >= self.p)))
        if boxed.size:
            side = np.minimum(math.sqrt(math.pi) * radius[boxed], cap_[boxed])
            st = P.box_stamp(self.g, x[boxed], y[boxed], side * side)
            self._mix(st, vol[boxed], "sub", agg_lab[boxed], agl_lab[boxed],
                      cover_scale=area[boxed] / (side * side))  # fmt: skip
        if lump.size:
            key = np.ceil(2.0 * radius[lump] / self.p).astype(np.int64)
            for kk in np.unique(key):
                grp = lump[key == kk]
                st, _ = P.round_stamp(self.g, x[grp], y[grp], radius[grp])  # >= 1 px: hits
                self._mix(st, vol[grp], "sub", agg_lab[grp], agl_lab[grp],
                          cover_scale=area[grp] / (math.pi * radius[grp] ** 2))  # fmt: skip

    def _leaf_stops(self, n: np.ndarray, d_a: np.ndarray) -> np.ndarray:
        """Per aggregate tree, the radius of gyration its expansion stops at: ``_STOP_RG_PX``
        pixels, or, when the trees in view hold more than ``_MAX_LEAVES`` particles per 512^2
        pixels, that of a sub-cluster of m particles (a power of two) for the trees of
        particles under ``_LEAF_RESOLVE_PX`` across, m the least that brings the count under
        the budget (a quarter of it at least stays for them); a view still over twice the
        budget (a crowded multilayer film) cuts the trees of particles under twice that size
        too, into sub-clusters of at most four. Mass is the same at every cut."""
        s = self.s
        stop = np.full(n.size, _STOP_RG_PX * self.p)
        leaves = float(np.sum(n))
        budget = _MAX_LEAVES * self.npix / 512**2
        if leaves <= budget:
            return stop
        # the trees of particles under _LEAF_RESOLVE_PX first; if the view still holds more
        # than twice the budget, those under twice that too, in sub-clusters of at most four
        for limit, m_max in ((_LEAF_RESOLVE_PX, math.inf), (2.0 * _LEAF_RESOLVE_PX, 4.0)):
            small = d_a < limit * self.p
            n_small = float(np.sum(n[small]))
            room = max(budget - (leaves - n_small), 0.25 * budget)
            if n_small <= room:
                return stop
            m = min(2.0 ** math.ceil(math.log2(n_small / room)), m_max)
            g_m = P.rg(np.full(int(small.sum()), m), d_a[small] / 2.0, s.aggregate_df,
                       s.aggregate_kf)  # fmt: skip
            stop[small] = np.maximum(stop[small], g_m * (1.0 + 1e-9))
            if (leaves - n_small) + n_small / m <= 2.0 * budget:
                break
        return stop

    def _mix(self, st: P.Stamp | P.Entries, vol: np.ndarray, kind: str,
             agg_lab: np.ndarray | None, agl_lab: np.ndarray | None,
             cover_scale: np.ndarray | None = None, phase: str | None = None,
             core_vol: np.ndarray | None = None, catalyst: bool = False) -> None:  # fmt: skip
        """Add a stamp's (or sparse entries') material, its cover and its owners. Without
        ``phase``: an aggregate's volume split into the material, shell and catalyst by their
        mean shares (a blob, a field). With it: the objects' own phase, a core-shell object's
        core (``core_vol``, on the stamp's core shares) and shell, and with ``catalyst`` the
        supported metal mixed in at the loading's volume ratio."""
        e = P.stamp_entries(st) if isinstance(st, P.Stamp) else st
        rows, flat, w = e.row, e.flat, e.weight
        w_ = self.w
        if phase is None:
            main_share = 1.0 - w_.shell_share
            self._add_phase(w_.spec.material, flat, w * (vol * main_share)[rows])
            if w_.shell_share > 0.0:
                self._add_phase(w_.spec.shell_material, flat, w * (vol * w_.shell_share)[rows])
            if w_.catalyst_ratio > 0.0:
                self._add_phase(w_.spec.catalyst_material, flat,
                                w * (vol * w_.catalyst_ratio)[rows])  # fmt: skip
        elif core_vol is not None:
            shell = (core_vol < vol)[rows]
            cw = e.core if e.core is not None else w
            self._add_phase(phase, flat, np.where(shell, cw, w) * core_vol[rows])
            if np.any(shell):
                self._add_phase(w_.spec.shell_material, flat[shell],
                                (w * (vol - core_vol)[rows])[shell])  # fmt: skip
        else:
            self._add_phase(phase, flat, w * vol[rows])
        if catalyst and w_.catalyst_ratio > 0.0:
            self._add_phase(w_.spec.catalyst_material, flat, w * (vol * w_.catalyst_ratio)[rows])
        cov = e.cover
        if cover_scale is not None:
            cov = cov * cover_scale[rows]
        (self.cov_sub if kind == "sub" else self.cov_res).append((flat, cov))
        for lab_arr, store in ((agg_lab, self.own_agg), (agl_lab, self.own_agl)):
            if lab_arr is None:
                continue
            lr = lab_arr[rows]
            ok = lr >= 0
            if np.any(ok):
                store.append((flat[ok], lr[ok]))

    def _add_phase(self, phase: str, flat: np.ndarray, vol_share: np.ndarray) -> None:
        self.parts[self.phase_ix[phase]].append((flat, vol_share))

    def _particles(self, x: np.ndarray, y: np.ndarray, vol: np.ndarray, h: np.ndarray,
                   agg_lab: np.ndarray, agl_lab: np.ndarray, parent: np.ndarray,
                   agg_id: np.ndarray, agl_id: np.ndarray) -> None:  # fmt: skip
        """Primary particles: shapes, shells, catalyst; deposits; labels."""
        w, s = self.w, self.s
        u = uniform_cols(h ^ np.uint64(0x5AA9E), 8 + P.FRAGMENT_VERTICES)
        code, sh = w.draw_shapes(u, vol)
        theta = 2.0 * math.pi * u[:, 1]
        d_eq = np.cbrt(6.0 * vol / math.pi)
        core_scale = None
        core_vol = None
        if s.shell_material and s.shell_fraction > 0.0:
            lo, hi = s.shell_nm
            t = lo * np.exp(u[:, 6] * math.log(hi / lo)) * _NM
            has = u[:, 5] < s.shell_fraction
            core_scale = np.where(has, np.clip(1.0 - 2.0 * t / d_eq, 0.1, 1.0), 0.0)
            core_vol = np.where(has, core_scale**3 * vol, vol)
        cat_resolved = False
        if w.catalyst_ratio > 0.0:
            d_cat = s.catalyst_diameter_nm * _NM
            v_cat = math.pi / 6.0 * d_cat**3 * math.exp(4.5 * s.catalyst_sigma**2)
            n_cat = np.maximum(1, np.round(w.catalyst_ratio * vol / v_cat)).astype(np.int64)
            cat_resolved = d_cat / self.p >= _CATALYST_PX and int(n_cat.sum()) <= _MAX_CATALYST
        # labels: the largest particles in the view, from _PARTICLE_LABEL_PX across
        proj = 2.0 * np.sqrt(sh.area / math.pi)
        inview = self._cull(x, y, sh.ext)
        want = np.flatnonzero(inview & (proj >= _PARTICLE_LABEL_PX * self.p))
        room = _MAX_PARTICLE_INSTANCES - len(self.lab_part)
        want = want[np.argsort(-proj[want], kind="stable")][: max(room, 0)]
        label = np.zeros(x.size, dtype=bool)
        label[want] = True
        first = self._add_centres(x, y)
        pieces = self._deposit_shapes(x, y, vol, theta, sh, core_scale, core_vol, agg_lab,
                                      agl_lab, label, s.material,
                                      mix_catalyst=w.catalyst_ratio > 0.0
                                      and not cat_resolved)  # fmt: skip
        if pieces:
            sup = self.w.support_at(x[want], y[want], sh.ext[want])
            pos = {int(q): i for i, q in enumerate(want)}
            pid = instance_ids(h)
            for k, (pix, wt) in pieces.items():
                i = pos[k]
                attrs = {
                    "diameter_nm": float(d_eq[k] / _NM),
                    "projected_diameter_nm": float(proj[k] / _NM),
                    "thickness_nm": float(sh.tmax[k] / _NM),
                    "shape": P.SHAPES[int(code[k])],
                    "material": s.material,
                    "over_hole": int(not sup["on"][i] or bool(sup["ultrathin"][i])),
                    "on_ultrathin": int(sup["ultrathin"][i]),
                    **_rim_attrs(float(sup["signed"][i]), 0.5 * float(proj[k])),
                    "aggregate": int(agg_id[k]),
                    "agglomerate": int(agl_id[k]),
                    "orientation_deg": float(math.degrees(theta[k]) % 360.0),
                    "crystal": s.material if PHASES[s.material].kind == "crystalline" else "",
                }
                if core_scale is not None and core_scale[k] > 0.0:
                    attrs["shell_material"] = s.shell_material
                    attrs["shell_nm"] = float((1.0 - core_scale[k]) * d_eq[k] / 2.0 / _NM)
                self.lab_part.append((int(pid[k]), int(parent[k]), "particle", attrs, pix, wt,
                                      first + k))  # fmt: skip
        if cat_resolved:
            self._catalyst(x, y, vol, h, sh, agg_lab, agl_lab, parent, agg_id, agl_id)

    def _deposit_shapes(self, x: np.ndarray, y: np.ndarray, vol: np.ndarray,
                        theta: np.ndarray, sh: P.Shapes, core_scale: np.ndarray | None,
                        core_vol: np.ndarray | None, agg_lab: np.ndarray | None,
                        agl_lab: np.ndarray | None, label: np.ndarray, phase: str,
                        mix_catalyst: bool = False
                        ) -> dict[int, tuple[np.ndarray, np.ndarray]]:  # fmt: skip
        """Deposit objects by regime (box, round, shape); return the labelled ones' pieces."""
        ext_px = sh.ext / self.p
        inview = self._cull(x, y, sh.ext)
        out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if agg_lab is None:
            agg_lab = np.full(x.size, -1)
        if agl_lab is None:
            agl_lab = np.full(x.size, -1)

        def put(idx: np.ndarray, st: P.Stamp | P.Entries, kind: str) -> None:
            cv = None if core_vol is None else core_vol[idx]
            e = P.stamp_entries(st) if isinstance(st, P.Stamp) else st
            self._mix(e, vol[idx], kind, agg_lab[idx], agl_lab[idx], phase=phase, core_vol=cv,
                      catalyst=mix_catalyst)  # fmt: skip
            want = np.flatnonzero(label[idx])
            if want.size == 0:
                return
            # entries come grouped by object (row-major per window): cut them per object
            cut = np.searchsorted(e.row, np.arange(idx.size + 1))
            for q in want:
                a, b = cut[q], cut[q + 1]
                if b > a:
                    out[int(idx[q])] = (e.flat[a:b], np.minimum(e.cover[a:b], 1.0))

        box = np.flatnonzero(inview & (ext_px < _BOX_PX))
        rnd = np.flatnonzero(inview & (ext_px >= _BOX_PX) & (ext_px < _SHAPE_PX))
        shp = np.flatnonzero(inview & (ext_px >= _SHAPE_PX) & (ext_px < _CLIP_PX))
        big = np.flatnonzero(inview & (ext_px >= _CLIP_PX))
        heavy = np.concatenate([shp, big])
        if heavy.size and not self._coarse_mode:
            # each object's area in the view, at most the view (its stamp is cut to it)
            tot = float(np.minimum(sh.area[heavy] / self.p**2, self.npix).sum())
            if tot > _MAX_STAMP_AREA * self.npix:
                f = 2 ** math.ceil(0.5 * math.log2(tot / (_MAX_STAMP_AREA * self.npix)))
                self._coarse_particles(int(f), heavy, x, y, vol, theta, sh, core_scale,
                                       core_vol, agg_lab, agl_lab, phase, mix_catalyst)  # fmt: skip
                shp, big = shp[:0], big[:0]
        # large particles: windows of up to _CLIP_MAX_PX of reach stamped together, the
        # outline's pixels supersampled; larger ones on their window cut to the view
        huge = big[ext_px[big] >= _CLIP_MAX_PX]
        big = big[ext_px[big] < _CLIP_MAX_PX]
        if huge.size:
            cs = None if core_scale is None else core_scale[huge]
            e = P.shape_entries_clipped(self.g, x[huge], y[huge], theta[huge], sh, huge,
                                        vol[huge], cs)  # fmt: skip
            put(huge, e, "res")
        for c in np.unique(sh.code[big]):
            grp = big[sh.code[big] == c]
            side = np.ceil(2.0 * ext_px[grp]).astype(np.int64) // 8
            for sz in np.unique(side):
                sub = grp[side == sz]
                chunk = max(1, int(4e6 // (8 * sz + 10) ** 2))
                for a in range(0, sub.size, chunk):
                    part = sub[a:a + chunk]
                    cs = None if core_scale is None else core_scale[part]
                    st, hit = P.shape_stamp(self.g, x[part], y[part], theta[part], sh, part, cs,
                                            False, True)  # fmt: skip
                    if not hit.all():  # cannot happen at 12 px; kept for safety
                        st = P.stamp_rows(st, hit)
                        part = part[hit]
                    if part.size:
                        put(part, st, "res")
        # shapes take 2 x 2 samples a pixel under 5 px of reach, unless a view's shapes need
        # more than _MAX_SHAPE_SAMPLES samples so: then one; and beyond it even so, those
        # under 5 px are round stamps of their area (a crowded film; the mass is exact
        # in every case)
        sides = np.ceil(2.0 * ext_px[shp]) + 2.0
        small = ext_px[shp] < 5.0
        q1 = float(np.sum(sides * sides))
        fine = q1 + 3.0 * float(np.sum((sides * sides)[small])) <= _MAX_SHAPE_SAMPLES
        if q1 > _MAX_SHAPE_SAMPLES:
            rnd = np.concatenate([rnd, shp[small]])
            shp = shp[~small]
        miss: list[np.ndarray] = []
        if rnd.size:
            # one pass per window size: a 1.5 px particle's window is not padded to a 6 px one's
            r_rnd = np.sqrt(sh.area[rnd] / math.pi)
            w_side = np.ceil(2.0 * r_rnd / self.p).astype(np.int64)
            for sz in np.unique(w_side):
                grp = rnd[w_side == sz]
                st, hit = P.round_stamp(self.g, x[grp], y[grp], r_rnd[w_side == sz])
                if not hit.all():
                    miss.append(grp[~hit])
                    st = P.stamp_rows(st, hit)
                    grp = grp[hit]
                if grp.size:
                    put(grp, st, "res")
        for c in np.unique(sh.code[shp]):
            grp = shp[sh.code[shp] == c]
            # one pass per window size (no padding to the largest), in chunks; those under 5 px
            # of reach apart from the rest (shape_stamp samples a chunk by its largest, so a
            # particle's samples must not depend on which others share its chunk)
            side = np.ceil(2.0 * ext_px[grp]).astype(np.int64)
            key = 2 * np.minimum(side // 4, 64) + (ext_px[grp] < 5.0)
            for sz in np.unique(key):
                sub = grp[key == sz]
                for a in range(0, sub.size, 1024):
                    part = sub[a:a + 1024]
                    cs = None if core_scale is None else core_scale[part]
                    st, hit = P.shape_stamp(self.g, x[part], y[part], theta[part], sh, part, cs,
                                            fine)  # fmt: skip
                    if not hit.all():
                        miss.append(part[~hit])
                        st = P.stamp_rows(st, hit)
                        part = part[hit]
                    if part.size:
                        put(part, st, "res")
        if miss:
            box = np.concatenate([box, *miss])
        if box.size:
            st = P.box_stamp(self.g, x[box], y[box], sh.area[box])
            put(box, st, "sub")
        return out

    def _coarse_particles(self, f: int, idx: np.ndarray, x: np.ndarray, y: np.ndarray,
                          vol: np.ndarray, theta: np.ndarray, sh: P.Shapes,
                          core_scale: np.ndarray | None, core_vol: np.ndarray | None,
                          agg_lab: np.ndarray, agl_lab: np.ndarray, phase: str,
                          mix_catalyst: bool) -> None:  # fmt: skip
        """Particles of a deep stack, stamped on the grid f times coarser (as they would be
        on the view's own: box, round or shape by their reach there), accumulated there and
        spread back over the view's pixels: the same mass, owners and cover, at the coarse
        grid's resolution. f is chosen so the coarse grid holds the stack within
        ``_MAX_STAMP_AREA`` views; it does not cut again (``_coarse_mode``)."""
        fine = (self.g, self.p, self.bounds, self.npix, self.shape)
        saved = (self.parts, self.cov_res, self.cov_sub, self.own_agg, self.own_agl)
        cg = self._coarse_grid(f)
        self.parts = [[] for _ in self.w.compact_phases]
        self.cov_res, self.cov_sub, self.own_agg, self.own_agl = [], [], [], []
        try:
            self.g, self.p = cg, cg.pixel_m
            self.bounds = cg.world_bounds(0.0)
            self.npix, self.shape = cg.nx * cg.ny, cg.shape
            self._coarse_mode = True
            sub_core = None if core_scale is None else core_scale[idx]
            sub_cv = None if core_vol is None else core_vol[idx]
            shc = P.Shapes(*(a[idx] for a in sh))
            self._deposit_shapes(x[idx], y[idx], vol[idx], theta[idx], shc, sub_core, sub_cv,
                                 agg_lab[idx], agl_lab[idx], np.zeros(idx.size, dtype=bool),
                                 phase, mix_catalyst)  # fmt: skip
        finally:
            coarse = (self.parts, self.cov_res, self.cov_sub, self.own_agg, self.own_agl)
            self.parts, self.cov_res, self.cov_sub, self.own_agg, self.own_agl = saved
            self.g, self.p, self.bounds, self.npix, self.shape = fine
            self._coarse_mode = False
        nc = cg.nx * cg.ny
        fine_flat = np.arange(self.npix)
        ci = (fine_flat // self.g.nx) // f
        cj = (fine_flat % self.g.nx) // f
        up = ci * cg.nx + cj  # the coarse pixel of every view pixel

        def dense(parts: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
            return np.bincount(np.concatenate([a for a, _ in parts]),
                               np.concatenate([b for _, b in parts]), minlength=nc)  # fmt: skip

        g = self.g
        for k, parts in enumerate(coarse[0]):
            if parts:
                # a coarse pixel's volume over its f x f view pixels, bilinear between the
                # coarse pixels (no f x f tiles), the in-view total kept
                d = (dense(parts) / (f * f)).reshape(cg.ny, cg.nx)
                self.parts[k].append((fine_flat, _upsample(d, f, g.ny, g.nx)))
        for src, dst in ((coarse[1], self.cov_res), (coarse[2], self.cov_sub)):
            if src:
                d = dense(src).reshape(cg.ny, cg.nx)
                dst.append((fine_flat, _upsample(d, f, g.ny, g.nx)))
        for src, dst in ((coarse[3], self.own_agg), (coarse[4], self.own_agl)):
            if src:
                own = np.full(nc, -1, dtype=np.int64)
                for a, b in src:
                    own[a] = b
                o = own[up]
                ok = o >= 0
                dst.append((fine_flat[ok], o[ok]))

    def _catalyst(self, x: np.ndarray, y: np.ndarray, vol: np.ndarray, h: np.ndarray,
                  sh: P.Shapes, agg_lab: np.ndarray, agl_lab: np.ndarray, parent: np.ndarray,
                  agg_id: np.ndarray, agl_id: np.ndarray) -> None:  # fmt: skip
        """Metal particles on each support particle, one by one: their total volume the
        loading's exactly, sizes log-normal, spread over the support's projected disc as
        points uniform on a sphere project (denser toward the rim)."""
        w, s = self.w, self.s
        d_cat = s.catalyst_diameter_nm * _NM
        v_cat = math.pi / 6.0 * d_cat**3 * math.exp(4.5 * s.catalyst_sigma**2)
        v_tot = w.catalyst_ratio * vol
        n_cat = np.maximum(1, np.round(v_tot / v_cat)).astype(np.int64)
        sup = np.repeat(np.arange(x.size), n_cat)
        slot = np.arange(sup.size) - np.repeat(np.cumsum(n_cat) - n_cat, n_cat)
        hc = _child_hash(h[sup] ^ np.uint64(0xCA7), slot)
        u = uniform_cols(hc, 4)
        wgt = np.exp(3.0 * s.catalyst_sigma * P.norm_ppf(u[:, 0]))
        tot = np.bincount(sup, wgt, minlength=x.size)
        v = v_tot[sup] * wgt / tot[sup]
        r_s = np.sqrt(sh.area / math.pi)[sup]
        rho = r_s * np.sqrt(np.maximum(1.0 - (2.0 * u[:, 1] - 1.0) ** 2, 0.0))
        ang = 2.0 * math.pi * u[:, 2]
        cx, cy = x[sup] + rho * np.cos(ang), y[sup] + rho * np.sin(ang)
        code = np.zeros(sup.size, dtype=np.int64)
        shc = P.shapes_from_volume(code, v, np.ones(sup.size),
                                   np.zeros((sup.size, 2 + P.FRAGMENT_VERTICES)))  # fmt: skip
        proj = 2.0 * np.sqrt(shc.area / math.pi)
        inview = self._cull(cx, cy, shc.ext)
        want = np.flatnonzero(inview & (proj >= _PARTICLE_LABEL_PX * self.p))
        room = _MAX_PARTICLE_INSTANCES - len(self.lab_part)
        want = want[np.argsort(-proj[want], kind="stable")][: max(room, 0)]
        label = np.zeros(sup.size, dtype=bool)
        label[want] = True
        first = self._add_centres(cx, cy)
        pieces = self._deposit_shapes(cx, cy, v, np.zeros(sup.size), shc, None, None,
                                      agg_lab[sup], agl_lab[sup], label,
                                      s.catalyst_material)  # fmt: skip
        if not pieces:
            return
        cid = instance_ids(hc)
        sid = instance_ids(h)
        keys = np.array(sorted(pieces), dtype=np.int64)
        sup_at = self.w.support_at(cx[keys], cy[keys], shc.ext[keys])
        pos = {int(k): i for i, k in enumerate(keys)}
        for k, (pix, wt) in pieces.items():
            i = pos[k]
            attrs = {
                "diameter_nm": float(np.cbrt(6.0 * v[k] / math.pi) / _NM),
                "projected_diameter_nm": float(proj[k] / _NM), "shape": "sphere",
                "material": s.catalyst_material, "kind": "catalyst",
                "support_particle": int(sid[sup[k]]),
                "over_hole": int(not sup_at["on"][i] or bool(sup_at["ultrathin"][i])),
                "on_ultrathin": int(sup_at["ultrathin"][i]),
                **_rim_attrs(float(sup_at["signed"][i]), 0.5 * float(proj[k])),
                "aggregate": int(agg_id[sup[k]]), "agglomerate": int(agl_id[sup[k]]),
                "crystal": s.catalyst_material
                if PHASES[s.catalyst_material].kind == "crystalline" else "",
            }  # fmt: skip
            self.lab_part.append((int(cid[k]), int(parent[sup[k]]), "particle", attrs, pix, wt,
                                  first + k))  # fmt: skip

    # ----- islands ------------------------------------------------------------------------

    def _islands(self) -> None:
        w, s = self.w, self.s
        rate = s.island_per_100um2 * _PER_100UM2
        if rate <= 0.0:
            return
        objects, field = self._decide(w.isl, rate, _ENUM_BUDGET["isl"])
        self.field_classes.append(("isl", field))
        roots = self._draw_roots("isl", w.isl, objects, rate, 10)
        if roots.x.size == 0:
            return
        la, lb = w.isl.lo[roots.k], w.isl.hi[roots.k]
        area = np.exp(la + roots.u[:, 0] * (lb - la))
        # the outline: radius modulated by harmonics 2-5, normalised to the area
        m = 48
        ang = np.linspace(0.0, 2.0 * math.pi, m, endpoint=False)
        rad = np.ones((roots.x.size, m))
        for q, harm in enumerate((2, 3, 4, 5)):
            amp = s.island_roughness * (2.0 * roots.u[:, 1 + q] - 1.0) / harm
            ph = 2.0 * math.pi * roots.u[:, 5 + q]
            rad += amp[:, None] * np.cos(harm * ang[None, :] + ph[:, None])
        rad = np.maximum(rad, 0.2)
        a1 = 0.5 * math.sin(2.0 * math.pi / m) * np.sum(rad * np.roll(rad, -1, axis=1), axis=1)
        r0 = np.sqrt(area / a1)
        reach = r0 * rad.max(axis=1)
        ok, x, y, over = self._settle(roots.x, roots.y, np.sqrt(area / math.pi), roots.h)
        vis = self._cull(x, y, reach) & ok
        if not np.any(vis):
            return
        idx = np.flatnonzero(vis)
        x, y, r0, rad, area, reach, h = (a[idx] for a in (x, y, r0, rad, area, reach, roots.h))
        theta = 2.0 * math.pi * roots.u[idx, 9]
        ids = instance_ids(h)
        sup = self._support_ids(x, y)
        mass = area * w.island_mass_area
        d_px = s.particle_diameter_nm * _NM / self.p
        lab = np.full(x.size, -1, dtype=np.int64)
        for k in np.argsort(-area, kind="stable"):
            self.parent_of[int(ids[k])] = int(sup[k])
            if 2.0 * reach[k] >= self.p and len(self.lab_agg) < _MAX_AGGREGATE_INSTANCES + 200:
                lab[k] = len(self.lab_agg)
                self.lab_agg.append({
                    "id": int(ids[k]), "parent": int(sup[k]), "kind": "island",
                    "attrs": {"area_um2": float(area[k] / _UM**2), "material": s.material,
                              "particle_diameter_nm": s.particle_diameter_nm,
                              "packing": w.island_cover, "kind": "island",
                              "over_hole": int(over[idx[k]])},
                })  # fmt: skip
        # islands within a pixel or two: boxes of their area, together
        small = np.flatnonzero(reach < 1.5 * self.p)
        if small.size:
            st = P.box_stamp(self.g, x[small], y[small], area[small])
            self._mix(st, mass[small], "sub", lab[small], np.full(small.size, -1),
                      cover_scale=np.full(small.size, w.island_cover))  # fmt: skip
        for k in np.flatnonzero(reach >= 1.5 * self.p):
            labs = lab[k : k + 1]
            verts = np.stack([x[k] + r0[k] * rad[k] * np.cos(ang + theta[k]),
                              y[k] + r0[k] * rad[k] * np.sin(ang + theta[k])], 1)  # fmt: skip
            if d_px < 1.5:
                # particles under a pixel or so: a layer of the island's mean thickness
                pix, cov = raster.polygon_coverage(self.g, verts)
                if pix.size == 0:
                    continue
                st = P.Stamp(pix[None, :], np.ones((1, pix.size), bool),
                             (cov / max(area[k] / self.p**2, 1e-30))[None, :],
                             cov[None, :])  # fmt: skip
                self._mix(st, mass[k : k + 1], "res", labs, np.array([-1]),
                          cover_scale=np.array([w.island_cover]))  # fmt: skip
                continue
            self._island_sites(x[k], y[k], r0[k], rad[k], theta[k], h[k], int(ids[k]),
                               int(lab[k]))  # fmt: skip

    def _island_sites(self, cx: float, cy: float, r0: float, rad: np.ndarray, theta: float,
                      h: np.uint64, iid: int, lab: int) -> None:  # fmt: skip
        """Resolved islands: particles on a hexagonal lattice inside the outline, within the
        view; vacancies and sizes hashed per site."""
        s = self.s
        a = self.w.island_pitch
        c, sn = math.cos(theta), math.sin(theta)
        bx0, by0, bx1, by1 = self.g.world_bounds(a)
        rmax = r0 * float(rad.max())
        bx0, by0 = max(bx0, cx - rmax), max(by0, cy - rmax)
        bx1, by1 = min(bx1, cx + rmax), min(by1, cy + rmax)
        if bx1 <= bx0 or by1 <= by0:
            return
        # lattice coordinates of the box corners (basis a1 = (a, 0), a2 = (a/2, a sqrt3/2))
        corners = np.array([[bx0, by0], [bx1, by0], [bx0, by1], [bx1, by1]]) - [cx, cy]
        lu = c * corners[:, 0] + sn * corners[:, 1]
        lv = -sn * corners[:, 0] + c * corners[:, 1]
        j2 = lv / (a * math.sqrt(3.0) / 2.0)
        j1 = (lu - j2 * a / 2.0) / a
        i0, i1 = math.floor(j1.min()) - 1, math.ceil(j1.max()) + 1
        k0, k1 = math.floor(j2.min()) - 1, math.ceil(j2.max()) + 1
        if (i1 - i0 + 1) * (k1 - k0 + 1) > 4_000_000:
            return
        ii, kk = np.meshgrid(np.arange(i0, i1 + 1), np.arange(k0, k1 + 1), indexing="ij")
        ii, kk = ii.ravel(), kk.ravel()
        hs = hash_ints(int(h) & ((1 << 63) - 1), ii, kk)
        u = uniform_cols(hs, 4)
        jit = s.island_jitter * a
        lu = (ii + 0.5 * kk) * a + jit * (2 * u[:, 1] - 1)
        lv = kk * a * math.sqrt(3.0) / 2.0 + jit * (2 * u[:, 2] - 1)
        px, py = cx + c * lu - sn * lv, cy + sn * lu + c * lv
        # inside the star-shaped outline (polar test against the vertex radii)
        m = rad.size
        ang = (np.arctan2(py - cy, px - cx) - theta) % (2.0 * math.pi)
        f = ang / (2.0 * math.pi / m)
        q = np.floor(f).astype(np.int64) % m
        t = f - np.floor(f)
        outline = r0 * (rad[q] * (1 - t) + rad[(q + 1) % m] * t)
        keep = (np.hypot(px - cx, py - cy) < outline) & (u[:, 0] >= s.island_vacancy)
        keep &= self._cull(px, py, np.full(px.size, a))
        if not np.any(keep):
            return
        px, py, hs, u = px[keep], py[keep], hs[keep], u[keep]
        d = s.particle_diameter_nm * _NM * np.exp(s.particle_sigma * P.norm_ppf(u[:, 3]))
        vol = math.pi / 6.0 * d**3
        code = np.zeros(px.size, dtype=np.int64)
        sh = P.shapes_from_volume(code, vol, np.ones(px.size),
                                  np.zeros((px.size, 2 + P.FRAGMENT_VERTICES)))  # fmt: skip
        proj = d
        want = np.flatnonzero(proj >= _PARTICLE_LABEL_PX * self.p)
        room = _MAX_PARTICLE_INSTANCES - len(self.lab_part)
        want = want[: max(room, 0)]
        label = np.zeros(px.size, dtype=bool)
        label[want] = True
        first = self._add_centres(px, py)
        labs = np.full(px.size, lab)
        pieces = self._deposit_shapes(px, py, vol, np.zeros(px.size), sh, None, None, labs,
                                      np.full(px.size, -1), label, s.material)  # fmt: skip
        sup = self.w.support_at(px[want], py[want], d[want] / 2.0) if want.size else None
        pos = {int(qq): i for i, qq in enumerate(want)}
        sids = instance_ids(hs)
        for k, (pix, wt) in pieces.items():
            i = pos[k]
            assert sup is not None
            attrs = {"diameter_nm": float(d[k] / _NM), "projected_diameter_nm": float(d[k] / _NM),
                     "thickness_nm": float(d[k] / _NM), "shape": "sphere", "material": s.material,
                     "over_hole": int(not sup["on"][i] or bool(sup["ultrathin"][i])),
                     "on_ultrathin": int(sup["ultrathin"][i]), "aggregate": iid,
                     **_rim_attrs(float(sup["signed"][i]), 0.5 * float(d[k])),
                     "agglomerate": 0, "orientation_deg": 0.0,
                     "crystal": s.material
                     if PHASES[s.material].kind == "crystalline" else ""}  # fmt: skip
            self.lab_part.append((int(sids[k]), iid, "particle", attrs, pix, wt,
                                  first + k))  # fmt: skip

    # ----- salt ---------------------------------------------------------------------------

    def _salt(self) -> None:
        w, s = self.w, self.s
        rate = s.salt_per_100um2 * _PER_100UM2
        if rate <= 0.0:
            return
        objects, field = self._decide(w.salt, rate, _ENUM_BUDGET["salt"], follow="drop")
        self.field_classes.append(("salt", field))
        roots = self._draw_roots("salt", w.salt, objects, rate, 2, follow="drop")
        if roots.x.size == 0:
            return
        la, lb = w.salt.lo[roots.k], w.salt.hi[roots.k]
        edge = np.exp(la + roots.u[:, 0] * (lb - la))
        reach = edge / math.sqrt(2.0)
        ok, x, y, _ = self._settle(roots.x, roots.y, edge / 2.0, roots.h)
        vis = ok & self._cull(x, y, reach)
        x, y, edge, h = x[vis], y[vis], edge[vis], roots.h[vis]
        theta = 2 * math.pi * roots.u[vis, 1]
        if x.size == 0:
            return
        vol = edge**3
        code = np.full(x.size, P.CUBE)
        sh = P.shapes_from_volume(code, vol, np.ones(x.size),
                                  np.zeros((x.size, 2 + P.FRAGMENT_VERTICES)))  # fmt: skip
        label = np.zeros(x.size, dtype=bool)
        order = np.argsort(-edge, kind="stable")[:_MAX_OTHER_INSTANCES]
        label[order[edge[order] >= 0.5 * self.p]] = True
        pieces = self._deposit_shapes(x, y, vol, theta, sh, None, None, None, None, label, "NaCl")
        sup = self._support_ids(x, y)
        ids = instance_ids(h ^ np.uint64(0x5A17))
        for k, (pix, wt) in pieces.items():
            self.parent_of[int(ids[k])] = int(sup[k])
            self.lab_salt.append((int(ids[k]), int(sup[k]), "salt_crystal",
                                  {"edge_nm": float(edge[k] / _NM), "material": "NaCl",
                                   "orientation_deg": float(math.degrees(theta[k]) % 90.0)},
                                  pix, wt))  # fmt: skip

    # ----- dust and fibres ----------------------------------------------------------------

    def _dust(self) -> None:
        s = self.s
        rate = s.dust_per_mm2 * 1e6
        if rate <= 0.0:
            return
        reach = max(s.dust_size_um[1], 0.5 * s.fibre_length_um[1]) * _UM
        tx, ty = tiles_overlapping(self.g.world_bounds(reach), _DUST_TILE_M)
        x, y, u, h = self._draw_dust(tx, ty, rate)
        if x.size == 0:
            return
        r_in = self.w.base._carrier.r_in
        inside = x * x + y * y < r_in * r_in
        x, y, u, h = x[inside], y[inside], u[inside], h[inside]
        fibre = u[:, 0] < s.fibre_fraction
        self._fibres(x[fibre], y[fibre], u[fibre], h[fibre])
        d = ~fibre
        x, y, u, h = x[d], y[d], u[d], h[d]
        if x.size == 0:
            return
        lo, hi = s.dust_size_um
        size = lo * np.exp(u[:, 1] * math.log(hi / lo)) * _UM
        fl = s.dust_flatness
        flat = fl[0] * np.exp(u[:, 2] * math.log(fl[1] / fl[0]))
        su = np.zeros((x.size, 2 + P.FRAGMENT_VERTICES))
        su[:, 0] = flat
        su[:, 2:] = 2.0 * uniform_cols(h ^ np.uint64(0xD057), P.FRAGMENT_VERTICES) - 1.0
        code = np.full(x.size, P.FRAGMENT)
        # the size is the fragment's diameter: its volume from the unit outline
        kb = P.fragment_volume_factor(s.fragment_bevel)
        vol = kb * math.pi * (size / 2.0) ** 2 * flat * size
        al, ah = s.dust_aspect
        aspect = al * np.exp(u[:, 3] * math.log(ah / al))
        sh = P.shapes_from_volume(code, vol, aspect, su, s.fragment_jitter, s.fragment_bevel)
        vis = self._cull(x, y, sh.ext)
        if not np.any(vis):
            return
        idx = np.flatnonzero(vis)
        label = np.zeros(x.size, dtype=bool)
        label[idx[np.argsort(-size[idx], kind="stable")][:_MAX_OTHER_INSTANCES]] = True
        theta = 2.0 * math.pi * u[:, 4]
        pieces = self._deposit_shapes(x, y, vol, theta, sh, None, None, None, None, label,
                                      s.dust_material)  # fmt: skip
        ids = instance_ids(h)
        for k, (pix, wt) in pieces.items():
            self.lab_dust.append((int(ids[k]), self.w.grid_id, "dust",
                                  {"kind": "particle", "size_nm": float(size[k] / _NM),
                                   "material": s.dust_material}, pix, wt))  # fmt: skip

    def _draw_dust(self, tx: np.ndarray, ty: np.ndarray, rate: float) -> tuple[np.ndarray, ...]:
        key = self.w.key("dust")
        cnt = P.poisson_draw(uniform_cols(hash_ints(key, tx, ty), 1)[:, 0],
                             np.full(tx.size, rate * _DUST_TILE_M**2))  # fmt: skip
        tot = int(cnt.sum())
        if tot == 0:
            z = np.zeros(0)
            return z, z, np.zeros((0, 8)), np.zeros(0, np.uint64)
        tile = np.repeat(np.arange(tx.size), cnt)
        slot = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        h = _child_hash(hash_ints(key ^ 0x7E57ED, tx, ty)[tile], slot)
        u = uniform_cols(h, 10)
        x = (tx[tile] + u[:, 0]) * _DUST_TILE_M
        y = (ty[tile] + u[:, 1]) * _DUST_TILE_M
        return x, y, u[:, 2:], h

    def _fibres(self, x: np.ndarray, y: np.ndarray, u: np.ndarray, h: np.ndarray) -> None:
        """Fibres: gently curving polylines with a solid cylinder's cross-section."""
        s = self.s
        if x.size == 0:
            return
        lo, hi = s.fibre_length_um
        length = lo * np.exp(u[:, 1] * math.log(hi / lo)) * _UM
        dl, dh = s.fibre_diameter_um
        dia = dl * np.exp(u[:, 2] * math.log(dh / dl)) * _UM
        k = _FIBRE_VERTS
        turn = s.fibre_turn_rad * (2.0 * uniform_cols(h ^ np.uint64(0xF1B), k) - 1.0)
        head = 2.0 * math.pi * u[:, 3][:, None] + np.cumsum(turn, axis=1)
        seg = (length / (k - 1))[:, None]
        steps = np.stack([seg * np.cos(head[:, :-1]), seg * np.sin(head[:, :-1])], -1)
        pts = np.concatenate([np.zeros((x.size, 1, 2)), np.cumsum(steps, axis=1)], axis=1)
        pts -= pts.mean(axis=1, keepdims=True)
        pts += np.stack([x, y], -1)[:, None, :]
        vis = self._cull(x, y, 0.6 * length + dia)
        if not np.any(vis):
            return
        idx = np.flatnonzero(vis)
        r = dia / 2.0
        mass = math.pi * r * r / _NM  # nm x m per metre of fibre
        ids = instance_ids(h ^ np.uint64(0xF1B2E))
        profiles: dict[int, raster.Profile] = {}

        def prof(i: int) -> raster.Profile:
            if i not in profiles:
                rr = float(r[idx[i]])
                sgrid = np.linspace(-rr, rr, 65)
                profiles[i] = raster.tabulated_profile(
                    sgrid, 2.0 * np.sqrt(np.maximum(rr * rr - sgrid * sgrid, 0.0)) / _NM
                )
            return profiles[i]

        def meta(i: int) -> tuple[str, dict[str, Any]]:
            k_ = int(idx[i])
            return "dust", {"kind": "fibre", "line": 1, "diameter_nm": float(dia[k_] / _NM),
                            "length_nm": float(length[k_] / _NM),
                            "material": s.fibre_material}  # fmt: skip

        for k_ in idx:
            self.parent_of[int(ids[k_])] = self.w.grid_id
        self._line_batch(pts[idx], mass[idx], dia[idx], np.zeros(idx.size), np.ones(idx.size),
                         prof, False, ids[idx], np.full(idx.size, self.w.grid_id),
                         np.ones(idx.size, dtype=bool), meta)  # fmt: skip

    # ----- residue ------------------------------------------------------------------------

    def _halos(self, x: np.ndarray, y: np.ndarray, reach: np.ndarray, h: np.ndarray,
               parent: np.ndarray, keep: np.ndarray | None = None) -> None:  # fmt: skip
        """Ligand / surfactant halos: a thin hydrocarbon lens (a mesa, its flat top
        ``residue_halo_nm`` thick) round some objects, reaching ``residue_halo_um`` beyond
        their typical radius ``reach``, every one holding its exact volume at every pixel
        size (its thickness times ``keep``, ``ParticlesOnFilm.halo_keep`` where halos
        crowd). Under a pixel in radius a halo goes into the pixel of its centre; unlabelled
        ones up to 8 px are squares of their area; labelled ones (from 3 px) are mesa stamps
        under 8 px and the analytic lens at the pixel centres above; larger unlabelled ones
        are stamped on a grid coarse enough that they span 8-16 of its pixels and spread
        back over the view's pixels, so a halo costs the same at every magnification.
        Labelled: in id order while their pixels in view total at most the view's, at most
        ``_MAX_OTHER_INSTANCES``; each records its own material."""
        s = self.s
        if s.residue_halo_fraction <= 0.0 or x.size == 0:
            return
        u = uniform_cols(h ^ np.uint64(0x4A10), 3)
        lo, hi = s.residue_halo_um
        rad = reach + lo * np.exp(u[:, 1] * math.log(hi / lo)) * _UM
        tl, th = s.residue_halo_nm
        t = tl * np.exp(u[:, 2] * math.log(th / tl))
        if keep is not None:
            t = t * keep
        sel = np.flatnonzero((u[:, 0] < s.residue_halo_fraction) & self._cull(x, y, rad))
        if sel.size == 0:
            return
        vol = t[sel] * rad[sel] ** 2 * (2.0 * math.pi / 3.0)  # a mesa lens: nm x m^2
        ids = instance_ids(h[sel] ^ np.uint64(0x4A1))
        r_px = rad[sel] / self.p
        order = np.argsort(ids, kind="stable")
        fits = np.cumsum(np.minimum(math.pi * r_px[order] ** 2, self.npix)) <= self.npix
        label = np.zeros(sel.size, dtype=bool)
        label[order[fits][:_MAX_OTHER_INSTANCES]] = True

        def record(k: int, pix: np.ndarray, cov: np.ndarray, amt: np.ndarray) -> None:
            iid, par = int(ids[k]), int(parent[sel[k]])
            self.parent_of[iid] = par
            self.lab_res.append((iid, par, "residue",
                                 {"thickness_nm": float(t[sel[k]]),
                                  "diameter_nm": float(2 * rad[sel[k]] / _NM), "kind": "halo"},
                                 pix, np.minimum(cov, 1.0), amt))  # fmt: skip

        # halos under a pixel in radius: their volume into the pixel of their centre; labels
        # from 3 px
        label[r_px < 3.0] = False
        tiny = np.flatnonzero(r_px < 1.0)
        if tiny.size:
            self._point_hydro(x[sel[tiny]], y[sel[tiny]], vol[tiny])
        # unlabelled halos of a pixel and more: a field of smooth lumps
        rest = np.flatnonzero((r_px >= 1.0) & ~label)
        if rest.size:
            q = sel[rest]
            self._halo_field(x[q], y[q], vol[rest], r_px[rest])
        small = np.flatnonzero((r_px >= 3.0) & (r_px < 8.0) & label)
        for a in range(0, small.size, 2048):
            part = small[a:a + 2048]
            q = sel[part]
            flat, amt, cov, valid, _ = _stamp_windows(self.g, x[q], y[q], rad[q], "mesa",
                                                      vol[part])  # fmt: skip
            self.hydro_parts.append((flat[valid], amt[valid]))
            for r_, k in enumerate(part):
                if label[k] and np.any(valid[r_]):
                    v = valid[r_]
                    record(int(k), flat[r_][v], cov[r_][v], amt[r_][v])
        big = np.flatnonzero(r_px >= 8.0)
        for k in big[label[big]]:
            q = sel[k]
            pix, cov, rho2 = self._disc_in_view(float(x[q]), float(y[q]), float(rad[q]))
            if pix.size == 0:
                continue
            amt = t[sel[k]] * np.minimum(1.5 * np.maximum(1.0 - rho2, 0.0), 1.0)
            self.hydro_parts.append((pix, amt))
            record(int(k), pix, cov, amt)

    def _halo_field(self, x: np.ndarray, y: np.ndarray, vol: np.ndarray, r_px: np.ndarray
                    ) -> None:  # fmt: skip
        """Halos (volumes in nm x m^2, radii in pixels) as smooth lumps, by bins of radius a
        factor 2 apart: a bin of few halos stamps each (a lens); otherwise the bin's volumes
        are summed at their centres on the view padded by
        the lump's reach (on a grid f times coarser once the bin's radius spans 8 px or
        more, spread back bilinearly with its in-view total kept), then three passes of a
        box filter of the bin's mean radius along each axis (cumulative sums): a quadratic
        B-spline lump, nearly round, with the second moment of the halo's disc. Ten
        thousand overlapping halos cost the view's pixels a bin, not their windows; the
        volume is exact, a halo's size its bin's mean."""
        b = np.floor(np.log2(np.maximum(r_px, 1.0))).astype(np.int64)
        for kb in np.unique(b):
            sel = np.flatnonzero(b == kb)
            r_mean = float(np.mean(r_px[sel]))
            f = 2 ** max(0, math.floor(math.log2(r_mean / 4.0))) if r_mean >= 8.0 else 1
            cg = self._coarse_grid(f)
            side = max(1, round(r_mean / f))
            # a few halos: each its own lens (a sphere profile at the pixel centres, the
            # volume exact), cheaper than filtering the whole view
            direct = sel.size * (2.0 * r_mean + 2.0) ** 2
            if direct < 6.0 * (cg.nx + 4 * side) * (cg.ny + 4 * side):
                win = np.ceil(2.0 * r_px[sel]).astype(np.int64)
                for kw in np.unique(win):
                    grp = sel[win == kw]
                    st, hit = P.round_stamp(self.g, x[grp], y[grp], r_px[grp] * self.p)
                    amt = st.weight * (vol[grp] / self.p**2)[:, None]
                    self.hydro_parts.append((st.flat[st.valid], amt[st.valid]))
                    if not hit.all():  # under a pixel's reach of every centre: its pixel
                        self._point_hydro(x[grp[~hit]], y[grp[~hit]], vol[grp[~hit]])
                continue
            col, row = cg.world_to_pixel(x[sel], y[sel])
            pad = 2 * side
            hh, ww = cg.ny + 2 * pad, cg.nx + 2 * pad
            j = np.floor(col).astype(np.int64) + pad
            i = np.floor(row).astype(np.int64) + pad
            ok = (j >= 0) & (j < ww) & (i >= 0) & (i < hh)
            if not np.any(ok):
                continue
            a = np.bincount(i[ok] * ww + j[ok], vol[sel][ok], minlength=hh * ww)
            a = a.reshape(hh, ww) / (cg.pixel_m**2 * float(side) ** 6)
            lo = (side - 1) // 2
            for _ in range(3):
                a = _box_sum(_box_sum(a, lo, side - 1 - lo, 0), lo, side - 1 - lo, 1)
            dense = a[pad : pad + cg.ny, pad : pad + cg.nx]
            if f == 1:
                self.hydro += dense.ravel()
            else:
                # amounts are per coarse pixel area: the same thickness on the view's pixels
                self.hydro += _upsample(dense, f, self.g.ny, self.g.nx)

    def _point_hydro(self, x: np.ndarray, y: np.ndarray, vol: np.ndarray) -> None:
        """Hydrocarbon volumes (nm x m^2) into the view's pixels holding points (x, y)."""
        col, row = self.g.world_to_pixel(x, y)
        j = np.floor(col).astype(np.int64)
        i = np.floor(row).astype(np.int64)
        ok = (j >= 0) & (j < self.g.nx) & (i >= 0) & (i < self.g.ny)
        if np.any(ok):
            self.hydro_parts.append(((i * self.g.nx + j)[ok], vol[ok] / self.p**2))

    def _disc_in_view(self, x: float, y: float, r: float
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
        """The view's pixels a disc reaches: flat indices, the share of each it covers (a
        one-pixel ramp across the rim) and rho^2 = (distance / r)^2 at their centres."""
        g = self.g
        col, row = g.world_to_pixel(np.array([x]), np.array([y]))
        c, rw, rp = float(col[0]), float(row[0]), r / self.p
        ja, jb = max(math.floor(c - rp - 1.0), 0), min(math.ceil(c + rp + 1.0), g.nx)
        ia, ib = max(math.floor(rw - rp - 1.0), 0), min(math.ceil(rw + rp + 1.0), g.ny)
        if ja >= jb or ia >= ib:
            z = np.zeros(0)
            return z.astype(np.int64), z, z
        dx = (np.arange(ja, jb) + 0.5 - c) / rp
        dy = (np.arange(ia, ib) + 0.5 - rw) / rp
        rho2 = dy[:, None] ** 2 + dx[None, :] ** 2
        cov = np.clip(rp - np.sqrt(rho2) * rp + 0.5, 0.0, 1.0)
        keep = cov > 0.0
        flat = (np.arange(ia, ib)[:, None] * g.nx + np.arange(ja, jb)[None, :])[keep]
        return flat, cov[keep], rho2[keep]

    def _coarse_grid(self, f: int) -> Grid:
        """The view's grid with pixels f times larger: coarse pixel (I, J) covers the view's
        pixels [I f, (I + 1) f) x [J f, (J + 1) f)."""
        g = self.g
        if f == 1:
            return g
        nxc, nyc = -(-g.nx // f), -(-g.ny // f)
        cx, cy = g.pixel_to_world(f * nxc / 2.0, f * nyc / 2.0)
        return Grid(nxc, nyc, g.pixel_m * f, float(cx), float(cy), g.rotation_rad, g.mirror)

    def _residue_film(self) -> None:
        """The dispersant's residue over the drop: residue_film_nm x D x I, at most
        ``residue_film_max`` times it, where the support is (and ``residue_hole_span`` of it
        over the openings: a residue film mostly ruptures over vacuum)."""
        s = self.s
        if s.residue_film_nm <= 0.0:
            return
        di = self._drop_px() * self._patch_px()
        self.hydro_film += s.residue_film_nm * np.minimum(di, s.residue_film_max) * self.in_cell

    def _residue_mask(self) -> np.ndarray:
        """Per pixel, the share of residue that stays: on the support (and the ultrathin
        film), ``residue_hole_span`` over the openings, none on broken-out support; outside
        the squares (a bar) all of it."""
        sup, h = self._open_maps()
        m = sup + self.s.residue_hole_span * h
        return np.where(self.in_cell, m, 1.0)

    # ----- fields -------------------------------------------------------------------------

    def _coarse(self, fn: Callable[[np.ndarray, np.ndarray], np.ndarray], f: int) -> np.ndarray:
        """A smooth world field at the pixel centres: per pixel (f = 1) or on a grid every f
        pixels with bilinear interpolation between its nodes."""
        g = self.g
        if f <= 1:
            col = np.arange(g.nx) + 0.5
            row = np.arange(g.ny) + 0.5
            x, y = g.pixel_to_world(col[None, :], row[:, None])
            x, y = np.broadcast_arrays(x, y)
            return fn(x.ravel(), y.ravel())
        cc = np.arange(0, g.nx + f, f, dtype=np.float64)
        rr = np.arange(0, g.ny + f, f, dtype=np.float64)
        x, y = g.pixel_to_world(cc[None, :], rr[:, None])
        x, y = np.broadcast_arrays(x, y)
        coarse = fn(x.ravel(), y.ravel()).reshape(rr.size, cc.size)
        tj = (np.arange(g.nx) + 0.5) / f
        ti = (np.arange(g.ny) + 0.5) / f
        j0 = np.minimum(np.floor(tj).astype(np.int64), cc.size - 2)
        i0 = np.minimum(np.floor(ti).astype(np.int64), rr.size - 2)
        fj, fi = tj - j0, ti - i0
        across = coarse[:, j0] * (1 - fj) + coarse[:, j0 + 1] * fj
        out = across[i0] * (1 - fi)[:, None] + across[i0 + 1] * fi[:, None]
        return out.ravel()

    def _cached(self, name: str, fn: Callable[[], np.ndarray]) -> np.ndarray:
        """A per-pixel factor computed once per render (callers never write into it)."""
        hit = self._px_cache.get(name)
        if hit is None:
            hit = self._px_cache[name] = fn()
        return hit

    def _drop_px(self) -> np.ndarray:
        """The drops' factor D per pixel (coarse where the narrowest ring spans many pixels)."""
        return self._cached("drop", self._drop_px_eval)

    def _drop_px_eval(self) -> np.ndarray:
        w, s = self.w, self.s
        if s.drop_count == 0:
            return np.ones(self.npix)
        f = int(min(_FIELD_COARSE_MAX, max(1, float(np.min(w.drop_w)) / (2.0 * self.p))))
        return self._coarse(w.drop_level, f)

    def _patch_px(self) -> np.ndarray:
        """The patch factor I per pixel: its octaves of two pixels and more on a grid every
        quarter of the finest of them (bilinear between), their mean below two pixels."""
        return self._cached("patch", self._patch_px_eval)

    def _patch_px_eval(self) -> np.ndarray:
        w, s = self.w, self.s
        if s.patch_sparse_fraction <= 0.0 or s.patch_sparse_level >= 1.0:
            return np.ones(self.npix)
        period = s.patch_um * _UM
        if period < 2.0 * self.p:
            # the factor's mean over the noise (about a standard normal), soft edge included
            z, wz = np.polynomial.hermite_e.hermegauss(40)
            mean = float(np.sum(wz * w._patch_from_noise(z)) / np.sum(wz))
            return np.full(self.npix, mean)
        # the octaves of 8 px and more together on a grid every quarter of the finest of
        # them (bilinear between); those of 2-8 px each the texture's value noise on the view
        # turned by the octave's angle (the lattice noise_at evaluates at points, to float32)
        amp, ang = P.fbm_octaves(w._patch_seed, _PATCH_OCTAVES, s.patch_roughness)
        g = self.g
        pers = period / 2.0 ** np.arange(_PATCH_OCTAVES)
        coarse = pers >= 8.0 * self.p
        n = np.zeros(self.npix)
        if np.any(coarse):
            finest = float(pers[coarse].min())
            f = int(min(_FIELD_COARSE_MAX, finest / (4.0 * self.p)))
            n += self._coarse(
                lambda x, y: P.fbm_at(x, y, w._patch_seed, period, _PATCH_OCTAVES,
                                      s.patch_roughness, 0.999 * finest),
                f,
            )  # fmt: skip
        for k in np.flatnonzero(~coarse & (pers >= 2.0 * self.p)):
            per = float(pers[k])
            if amp[k] == 0.0:
                continue
            c, sn = math.cos(float(ang[k])), math.sin(float(ang[k]))
            gk = Grid(g.nx, g.ny, g.pixel_m, c * g.center_x_m - sn * g.center_y_m,
                      sn * g.center_x_m + c * g.center_y_m, g.rotation_rad + float(ang[k]),
                      g.mirror)  # fmt: skip
            v = texture.value_noise(gk, w._patch_seed ^ (int(k) + 1), per)
            n += amp[k] * v.ravel().astype(np.float64)
        # octaves under 2 px left out: the rest scaled back to unit variance, so the factor
        # keeps its mean over the view (the threshold of a smoother noise would not)
        kept = float(np.sum(amp[pers >= 2.0 * self.p] ** 2))
        if 0.0 < kept < 1.0 - 1e-9:
            n /= math.sqrt(kept)
        return w._patch_from_noise(n)

    def _cell_px(self) -> dict[str, np.ndarray]:
        """Per pixel: the square's density factor Q x gradient G."""
        g = self.g
        col = np.arange(g.nx) + 0.5
        row = np.arange(g.ny) + 0.5
        x, y = g.pixel_to_world(col[None, :], row[:, None])
        x, y = (a.ravel() for a in np.broadcast_arrays(x, y))
        cf = self.w.cells_at(x, y)
        grad = 1.0 + cf["gx"] * (x - cf["cx"]) + cf["gy"] * (y - cf["cy"])
        qg = cf["q"] * np.clip(grad, 0.0, None) * self.w.bar_level(x, y, cf, 0.5 * self.p)
        return {"qg": qg, "salt": cf["salt"], "x": x, "y": y}

    def _lattice_index(self, x: np.ndarray, y: np.ndarray
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
        """Pixel centres' (world) indices on the view's pixel lattice, counted from the
        world's origin along the view's axes, and the lattice's turn (its angle and mirror):
        the same for overlapping views on one lattice, distinct for every pixel of a view
        (the keys of the fields' counts, this world's and the sheets'). The view's first
        pixel centre is indexed on the world-anchored lattice (``_LATTICE_EDGE_PX``), every
        other pixel by its whole steps from it: floored one by one, pixel centres on the
        cells' edges (a view centred on round stage coordinates) fell either side by float
        error, and pairs of them took one index."""
        g = self.g
        c, s_ = math.cos(g.rotation_rad), math.sin(g.rotation_rad)
        sg = -1.0 if g.mirror else 1.0
        x0, y0 = (float(a) for a in g.pixel_to_world(0.5, 0.5))
        u0, v0 = (c * x0 + s_ * y0) / self.p, sg * (-s_ * x0 + c * y0) / self.p
        ix = math.floor(u0 + _LATTICE_EDGE_PX) + np.rint((c * x + s_ * y) / self.p - u0).astype(
            np.int64)
        iy = math.floor(v0 + _LATTICE_EDGE_PX) + np.rint(
            sg * (-s_ * x + c * y) / self.p - v0).astype(np.int64)
        turn = np.array([round(g.rotation_rad * 1e6) * 2 + int(bool(g.mirror))], dtype=np.int64)
        return ix, iy, turn

    def _fields(self) -> None:
        """Classes too many to draw: a Poisson count per pixel with the classes' mean volume,
        covered area and residue halos (module docstring). What lands on the support stays;
        over an opening only what stays suspended stays there, and what a rim holds or
        draws is moved onto the support within ``hole_capture_um`` (``_rim_field``), each
        class by its own share (``ParticlesOnFilm.hole_outcomes``). Classes of objects half
        a pixel or more in radius are spread over a box of their projected extent, not
        piled into one pixel."""
        w, s = self.w, self.s
        todo = [(name, ks) for name, ks in self.field_classes if ks]
        if not todo:
            return
        cp = self._cell_px()
        dd = self._drop_px()
        s_eff, h_eff = self._open_maps()
        # per pixel, by the square's (open) share of it: nothing lands on a bar
        f_all = dd * self._patch_px() * cp["qg"]
        dens = {"all": f_all * self.sq_share, "salt": dd * cp["salt"] * self.sq_share}
        p2 = self.p * self.p
        # per (density, box side): sums over the classes of lam x (1, stay, rim) weighted by
        # count, volume per phase, area and halo
        groups: dict[tuple[str, int], dict[str, np.ndarray]] = {}
        for name, ks in todo:
            ks_ = np.array(ks)
            if name == "agg":
                tab, rate, dk = w.agg, w.rate_free, "all"
            elif name == "agl":
                tab, rate, dk = w.agl, w.rate_agl, "all"
            elif name == "isl":
                tab, rate, dk = w.isl, s.island_per_100um2 * _PER_100UM2, "all"
            else:
                tab, rate, dk = w.salt, s.salt_per_100um2 * _PER_100UM2, "salt"
            stay, rim = w.hole_outcomes(tab.r_mid[ks_])
            shares = self._field_phases(name)
            if name == "agg":
                halo = w.halo_volume(tab.r_mid[ks_])
            elif name == "agl":
                n_cls = tab.mass[ks_] / max(w.mean_agg_mass, 1e-60)
                halo = n_cls * w.halo_member * w.halo_keep(w.halo_overlap_agl(n_cls))
            else:
                halo = np.zeros(ks_.size)
            r_halo = tab.r_mid[ks_] + w.halo_reach  # how far a halo of the class reaches
            side = np.where(tab.r_mid[ks_] >= 0.5 * self.p,
                            np.maximum(1, np.round(math.sqrt(math.pi) * tab.r_mid[ks_] / self.p)),
                            1).astype(np.int64)  # fmt: skip
            for q, k in enumerate(ks_):
                lam = rate * tab.p[k] * p2
                cols = np.array([lam, lam * stay[q], lam * rim[q]])
                acc = groups.setdefault((dk, int(side[q])), {})
                for key, v in (("n", 1.0), ("area", tab.area[k]), ("halo", halo[q]),
                               ("halo_r2", halo[q] * r_halo[q] ** 2),
                               *((ph, tab.mass[k] * sh) for ph, sh in shares.items())):  # fmt: skip
                    acc[key] = acc.get(key, 0.0) + cols * v
        g = self.g
        items = sorted(groups.items())
        # a world-anchored uniform per pixel and group, level by the pixel size: the pixel's
        # index on the view's own lattice counted from the world's origin, and the lattice's
        # turn, so views on one lattice agree pixel for pixel and no two pixels of a turned
        # view share a hash (keyed on the world's axes, up to
        # ~30 % of a turned view's pixels drew a neighbour's count, as twin pixels)
        level = round(math.log2(self.p) * 4)
        live_all = np.flatnonzero(self.in_cell & ((dens["all"] > 0.0) | (dens["salt"] > 0.0)))
        ix, iy, turn = self._lattice_index(cp["x"][live_all], cp["y"][live_all])
        uu = uniform_cols(hash_ints(self.w.key("field"), ix, iy, level, turn),
                          len(items))  # fmt: skip
        rims: dict[str, np.ndarray] = {}
        for gi, ((dk, side), acc) in enumerate(items):
            d = dens[dk]
            if dk not in rims:
                rims[dk] = self._rim_field(d * h_eff, s_eff)
            b0, b1, b2 = d * s_eff, d * h_eff, rims[dk]
            c = acc["n"]
            lam = (b0 * c[0] + b1 * c[1] + b2 * c[2])[live_all]
            on = lam > 0.0
            if not np.any(on):
                continue
            cnt = np.zeros(lam.size)
            cnt[on] = P.poisson_draw(uu[on, gi], lam[on])
            has = np.flatnonzero(cnt > 0)
            if has.size == 0:
                continue
            pix = live_all[has]
            scale = cnt[has] / lam[has]
            q0, q1, q2 = b0[pix] * scale, b1[pix] * scale, b2[pix] * scale
            out = {k: q0 * v[0] + q1 * v[1] + q2 * v[2] for k, v in acc.items()
                   if k not in ("n", "halo", "halo_r2")}  # fmt: skip
            if float(np.sum(acc["halo"])) > 0.0:
                # the halos: a lump of their reach round each count (one box of their mean
                # area, volume exact), not piled into the pixel
                hv = np.zeros(self.npix)
                hv[pix] = q0 * acc["halo"][0] + q1 * acc["halo"][1] + q2 * acc["halo"][2]
                hv[pix] *= w.halo_keep(w.halo_overlap_free(f_all[pix]))  # crowded halos merge
                r_eff = math.sqrt(float(np.sum(acc["halo_r2"])) / float(np.sum(acc["halo"])))
                hs = round(math.sqrt(math.pi) * r_eff / self.p)
                if hs >= 2:
                    lo = (hs - 1) // 2
                    hv = _box_sum(_box_sum(hv.reshape(g.ny, g.nx), lo, hs - 1 - lo, 0), lo,
                                  hs - 1 - lo, 1).ravel() / float(hs * hs)  # fmt: skip
                self.hydro += hv / p2
            if side > 1:
                lo = (side - 1) // 2
                for k, v in list(out.items()):
                    a = np.zeros(self.npix)
                    a[pix] = v
                    a = _box_sum(_box_sum(a.reshape(g.ny, g.nx), lo, side - 1 - lo, 0), lo,
                                 side - 1 - lo, 1).ravel() / float(side * side)  # fmt: skip
                    out[k] = a
                pix = np.flatnonzero(out["area"] > 0.0)
                out = {k: v[pix] for k, v in out.items()}
            for k, v in out.items():
                if k == "area":
                    self.cov_sub.append((pix, v / p2))
                elif k == "halo":
                    if np.any(v > 0.0):
                        self.hydro_parts.append((pix, v / p2))
                else:
                    self._add_phase(k, pix, v)  # m^3 per pixel

    def _field_phases(self, name: str) -> dict[str, float]:
        """How a field population's volume divides into phases: salt is NaCl, islands their
        bare particles, aggregates and agglomerates the material, shell and catalyst."""
        w, s = self.w, self.s
        if name == "salt":
            return {"NaCl": 1.0}
        if name == "isl":
            return {s.material: 1.0}
        out = {s.material: 1.0 - w.shell_share}
        if w.shell_share > 0.0:
            out[s.shell_material] = out.get(s.shell_material, 0.0) + w.shell_share
        if w.catalyst_ratio > 0.0:
            out[s.catalyst_material] = out.get(s.catalyst_material, 0.0) + w.catalyst_ratio
        return out

    def _rim_field(self, src: np.ndarray, sup: np.ndarray) -> np.ndarray:
        """Where what lands over the openings (``src`` per pixel) ends when a rim holds or
        draws it: each source pixel's amount shared among the support within a box of half
        width ``hole_capture_um`` round it (``sup`` the support share per pixel), in
        proportion to that share; the sources with no support so near are taken out and
        the rest scaled to the whole (``hole_outcomes`` already says how much of an
        opening's area a rim draws from). Mass-conserving, two box sums over the view."""
        if not np.any(src > 0.0):
            return np.zeros(self.npix)
        g = self.g
        hw = round(self.s.hole_capture_um * _UM / self.p)
        if hw == 0:
            near = sup > 1e-9
            out = np.where(near, src, 0.0)
        else:
            sm = sup.reshape(g.ny, g.nx)
            bs = _box_sum(_box_sum(sm, hw, hw, 0), hw, hw, 1).ravel()
            near = bs > 1e-9
            q = np.where(near, src / np.maximum(bs, 1e-30), 0.0).reshape(g.ny, g.nx)
            out = sup * _box_sum(_box_sum(q, hw, hw, 0), hw, hw, 1).ravel()
        got = float(np.sum(src[near]))
        return out * (float(np.sum(src)) / got) if got > 0.0 else np.zeros(self.npix)

    # ----- the coffee ring ----------------------------------------------------------------

    def _ring(self) -> None:
        """A coffee_ring instance per drop whose ring band (2 widths inside the edge to half
        a width beyond) crosses the view and is narrower than half of it: a band that fills
        the view is no object in it (the view lies in the ring; its squares say so)."""
        w = self.w
        if self.s.drop_count == 0 or self.s.coffee_ring_strength <= 0.0:
            return
        g = self.g
        x0, y0, x1, y1 = self.bounds
        for k in range(self.s.drop_count):
            cx, cy, big_r, wd = (float(a[k]) for a in (w.drop_x, w.drop_y, w.drop_r, w.drop_w))
            near = math.hypot(max(x0 - cx, cx - x1, 0.0), max(y0 - cy, cy - y1, 0.0))
            far = math.hypot(max(abs(x0 - cx), abs(x1 - cx)), max(abs(y0 - cy), abs(y1 - cy)))
            if near > big_r + 0.5 * wd or far < big_r - 2.0 * wd:
                continue
            if 2.5 * wd > 0.5 * min(self.view_w, self.view_h):
                continue
            col = np.arange(g.nx) + 0.5
            row = np.arange(g.ny) + 0.5
            x, y = g.pixel_to_world(col[None, :], row[:, None])
            r = np.hypot(*(a.ravel() for a in np.broadcast_arrays(x - cx, y - cy)))
            band = (r >= big_r - 2.0 * wd) & (r <= big_r + 0.5 * wd) & self.in_cell
            pix = np.flatnonzero(band)
            if pix.size == 0:
                continue
            iid = instance_id(w.key("ring"), k)
            self.parent_of[iid] = w.grid_id
            self.lab_ring.append((iid, w.grid_id, "coffee_ring",
                                  {"drop": k, "radius_um": big_r / _UM, "width_um": wd / _UM,
                                   "strength": self.s.coffee_ring_strength},
                                  pix, np.ones(pix.size)))  # fmt: skip

    # ----- helpers ------------------------------------------------------------------------

    def _support_ids(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The support (film) instance under each point, its square and the grid registered."""
        base = self.w.base
        i, j = base.cell_of(x, y)
        sup = base.ids("support", i, j)
        sq = base.ids("square", i, j)
        for a, b in set(zip(sup.tolist(), sq.tolist(), strict=True)):
            self.parent_of.setdefault(int(a), int(b))
            self.parent_of.setdefault(int(b), self.w.grid_id)
        return sup

    def _add_centres(self, x: np.ndarray, y: np.ndarray) -> int:
        """Record particle centres for the nearest-neighbour attribute; the first's index."""
        first = self.n_centres
        self.centres.append((x, y))
        self.n_centres += x.size
        return first

    # ----- composition --------------------------------------------------------------------

    def _compose(self) -> CompactMaterialMap:
        w, s = self.w, self.s
        p2 = self.p * self.p
        n = self.npix
        dense: dict[str, np.ndarray] = {}
        for phase, parts in zip(w.compact_phases, self.parts, strict=True):
            if not parts:
                continue
            flat = np.concatenate([a for a, _ in parts])
            val = np.concatenate([b for _, b in parts])
            d = np.bincount(flat, val, minlength=n) / p2 / _NM
            if np.any(d > 0.0):
                dense[phase] = d

        def acc(parts: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
            if not parts:
                return np.zeros(n)
            return np.bincount(np.concatenate([a for a, _ in parts]),
                               np.concatenate([b for _, b in parts]), minlength=n)  # fmt: skip

        cov = 1.0 - (1.0 - np.minimum(acc(self.cov_res), 1.0)) * np.exp(-acc(self.cov_sub))
        # particles_on_film presets: burn craters take matter off the deposit and the film
        burn = _burns.render(self) if s.burn_series_per_square > 0.0 else None
        if burn is not None:
            for d in dense.values():
                d *= burn.f_dep
            cov = cov * burn.f_cov
        self.cov_part = cov  # particle, salt and dust cover, before the fibres
        # fibres (lines): their pieces' mass and band cover
        flat_l, mass_l, cov_l, li = _deposit_lines(self.g, self.lines)
        if flat_l.size:
            fib = np.bincount(flat_l, mass_l, minlength=n)
            dense[s.fibre_material] = dense.get(s.fibre_material, np.zeros(n)) + fib
            band = np.minimum(np.bincount(flat_l, cov_l, minlength=n), 1.0)
            cov = 1.0 - (1.0 - cov) * (1.0 - band)
        opaque = self._opaque(dense, cov)
        amounts = {
            k: np.array(v, dtype=np.float32, copy=True) for k, v in self.base.amounts.items()
        }

        def add(key: str, arr: np.ndarray) -> None:
            a = arr.reshape(self.shape)
            if key in amounts:
                amounts[key] = (amounts[key].astype(np.float64) + a).astype(np.float32)
            else:
                amounts[key] = a.astype(np.float32)

        if self.ultra_px is not None and s.ultrathin_nm > 0.0:
            ut = s.ultrathin_nm * self.ultra_px * self.in_cell * (1.0 - self.broken_frac)
            if np.any(ut):
                add("a-C", ut)
        if s.grating_period_nm > 0.0:  # particles_on_film presets: the grating replica
            for key, arr in _grating.amounts(self).items():
                add(key, arr)
        if burn is not None:  # particles_on_film presets: a burn takes the film with it
            for key in list(amounts):
                amounts[key] = (amounts[key].astype(np.float64)
                                * burn.f_sup.reshape(self.shape)).astype(np.float32)
        if s.metal_film_material:  # particles_on_film presets: a metal island film
            for key, arr in _island_film.amounts(self, burn).items():
                add(key, arr)
        for key, arr in _sheets.amounts(self).items():  # nanosheets (2026-10-15): the sheets
            add(key, arr if burn is None else arr * burn.f_dep)  # (a burn takes them too)
        if self.hydro_parts:
            self.hydro += np.bincount(np.concatenate([a for a, _ in self.hydro_parts]),
                                      np.concatenate([b for _, b in self.hydro_parts]),
                                      minlength=n)  # fmt: skip
        self.res_mask = self._residue_mask()
        self.hydro = (self.hydro + self.hydro_film) * self.res_mask
        if burn is not None:  # particles_on_film presets
            self.hydro = self.hydro * burn.f_dep
        if np.any(self.hydro):
            add("hydrocarbon", self.hydro)
        for key, d in dense.items():
            add(key, d)
        amounts = {k: v for k, v in amounts.items() if np.any(v != 0)}
        footprints = []
        if dense:
            tot = sum(dense.values())
            pix = np.flatnonzero(tot > 0.0)
            if pix.size:
                c = np.clip(cov[pix], 1e-6, 1.0).astype(np.float32)
                # a dense phase can end with nothing left (the opaque limit or a burn takes
                # it all, or its float32 sum vanishes): the map drops it above, and a
                # footprint names only the map's phases (imaging refuses others)
                fp_amounts = {
                    k: d[pix].astype(np.float32) for k, d in dense.items() if k in amounts
                }
                footprints.append(Footprint(pix.astype(np.int64), c, fp_amounts))
        self.cov_total = cov
        self.dense = dense
        self._opening_instances()
        self._labels()
        live = np.ones(n, dtype=bool)
        self._flush_deferred(live)
        if flat_l.size:
            masked = np.zeros(self.n_lines, dtype=bool)
            self._line_instances(flat_l, cov_l, np.sign(mass_l), li, masked, live)
        n_before = len(self.instances)
        _sheets.add_instances(self)  # nanosheets (2026-10-15): the sheets' instances
        if burn is not None:  # particles_on_film presets: what the burns leave of the labels
            _burns.apply_to_instances(self.instances, burn)
            # the sheets' own (their layers went with the deposit's matter, above)
            _burns.apply_to_films(self.instances[n_before:], burn)
        self._crowd()
        _presets_post(self, burn)  # particles_on_film presets (2026-10-15)
        instances = attach_to_present([*self.base.instances, *self.instances], self.parent_of)
        return CompactMaterialMap(
            grid=self.g, amounts=amounts, opaque=opaque, instances=instances,
            compact={}, footprints=footprints,
        )  # fmt: skip

    def _opaque(self, dense: dict[str, np.ndarray], cov: np.ndarray) -> np.ndarray:
        """Matter too thick to pass the beam made opaque (in place on ``dense`` and ``cov``):
        where a pixel's footprint is thicker than ``opaque_ug_cm2`` of mass thickness, the
        share of it beyond ``opaque_fade_start`` of that becomes the map's ``opaque`` (a
        linear fade, so the signal falls continuously to nothing), and what stays open keeps
        its thickness: its coverage and amounts are of the pixel's open part (``Footprint``,
        as the films world's bars). Returns the map's opaque coverage."""
        s, w = self.s, self.w
        base = np.asarray(self.opaque, dtype=np.float32)
        if not dense:
            return base
        tot = sum(dense.values())
        pix = np.flatnonzero(tot > 0.0)
        c = np.clip(cov[pix], 1e-6, 1.0)
        # mass thickness of the footprint, ug/cm^2 (1 nm of 1 g/cm^3 is 0.1 ug/cm^2)
        m = sum(d[pix] * (0.1 * w.rho(k)) for k, d in dense.items()) / c
        m1 = s.opaque_ug_cm2
        m0 = s.opaque_fade_start * m1
        f = np.clip((m - m0) / max(m1 - m0, 1e-12), 0.0, 1.0)
        hit = np.flatnonzero(f > 0.0)
        if hit.size == 0:
            return base
        px = pix[hit]
        o = c[hit] * f[hit]  # the pixel's share that stops the beam
        keep = np.clip((1.0 - o / c[hit]) / np.maximum(1.0 - o, 1e-9), 0.0, None)
        for d in dense.values():
            d[px] *= keep
        cov[px] = np.clip((c[hit] - o) / np.maximum(1.0 - o, 1e-9), 0.0, 1.0)
        out = base.astype(np.float64).ravel().copy()
        out[px] = out[px] + (1.0 - out[px]) * o
        self.opaque_px = (px, o)
        return out.reshape(self.shape).astype(np.float32)

    def _labels(self) -> None:
        """Defer every instance in hierarchy order (parents first)."""
        for iid, par, cls, attrs, pix, wt in self.lab_ring:
            self._defer(iid, par, cls, attrs, pix, wt)
        for iid, par, cls, attrs, pix, wt in self.lab_dust:
            self._defer(iid, par, cls, attrs, pix, wt)
        cov = self.cov_total
        for table, owners, cls in ((self.lab_agl, self.own_agl, "agglomerate"),
                                   (self.lab_agg, self.own_agg, "aggregate")):  # fmt: skip
            if not table or not owners:
                continue
            own = np.full(self.npix, -1, dtype=np.int32)
            for flat, lab in owners:
                own[flat] = lab  # the last deposit into a pixel owns it
            sel = np.flatnonzero(own >= 0)
            key = own[sel].astype(np.int16) if len(table) < 32000 else own[sel]
            order = np.argsort(key, kind="stable")
            sel = sel[order]
            bounds = np.searchsorted(own[sel], np.arange(len(table) + 1))
            for q, row in enumerate(table):
                a, b = bounds[q], bounds[q + 1]
                if b <= a:
                    continue
                pix = sel[a:b]
                wt = np.minimum(cov[pix], 1.0)
                self.parent_of[row["id"]] = row["parent"]
                kind = "island" if row.get("kind") == "island" else cls
                self._defer(row["id"], row["parent"], kind, row["attrs"], pix, wt)
        if self.lab_part:
            xs = np.concatenate([c[0] for c in self.centres])
            ys = np.concatenate([c[1] for c in self.centres])
            idx = np.array([r[6] for r in self.lab_part], dtype=np.int64)
            cell = max(2.0 * self.s.particle_diameter_nm * _NM, self.p)
            nn = P.nearest(xs, ys, idx, cell)
            for (iid, par, cls, attrs, pix, wt, _), d in zip(self.lab_part, nn, strict=True):
                attrs["nn_distance_nm"] = float(d / _NM) if np.isfinite(d) else -1.0
                self.parent_of[iid] = par
                self._defer(iid, par, cls, attrs, pix, wt)
        for iid, par, cls, attrs, pix, wt in self.lab_salt:
            self._defer(iid, par, cls, attrs, pix, wt)
        for iid, par, cls, attrs, pix, wt, own in self.lab_res:
            m = self.res_mask[pix]
            self._defer(iid, par, cls, attrs, pix, wt * m, own={"hydrocarbon": own * m})

    def _crowd(self) -> None:
        """Particle matter no instance claims -- a field's, a crowded film's sub-clusters,
        particles beyond the label cap -- as one instance of class particle with
        ``crowd`` 1 (COCO's iscrowd): the class map says particle there, and an instance
        loss can ignore it. Its weights are the covered share no particle, aggregate,
        agglomerate or island label holds, where particle phases outweigh salt and dust."""
        dense = getattr(self, "dense", {})
        if not dense:
            return
        s, w = self.s, self.w
        n = self.npix
        part_phases = {s.material, s.shell_material, s.catalyst_material} - {""}
        mine = sum((d for k, d in dense.items() if k in part_phases), np.zeros(n))
        other = sum((d for k, d in dense.items() if k not in part_phases), np.zeros(n))
        claimed = np.zeros(n)
        for inst in self.instances:
            if inst.cls in ("particle", "aggregate", "agglomerate", "island"):
                pix = inst.pixels  # unique within an instance
                claimed[pix] = np.maximum(claimed[pix], np.abs(inst.weights))
        rest = np.minimum(self.cov_part, 1.0) * self.open_flat - claimed
        pix = np.flatnonzero((rest >= _CROWD_MIN) & (mine > other))
        if pix.size == 0:
            return
        iid = instance_id(w.key("crowd"), 0)
        self.parent_of[iid] = w.grid_id
        area = float(np.sum(rest[pix])) * self.p * self.p / _UM**2
        attrs = {"crowd": 1, "kind": "crowd", "material": s.material,
                 "particle_diameter_nm": s.particle_diameter_nm, "area_um2": area}  # fmt: skip
        self.instances.append(
            Instance(iid, w.grid_id, "particle", attrs, pix, rest[pix].astype(np.float32))
        )


def _box_sum(a: np.ndarray, lo: int, hi: int, axis: int) -> np.ndarray:
    """Sums of a 2D ``a`` over windows [k - lo, k + hi] along ``axis`` (zero beyond the
    ends), from cumulative sums taken along the array's own memory order."""
    n = a.shape[axis]
    k = np.arange(n)
    up, down = np.minimum(k + hi + 1, n), np.maximum(k - lo, 0)
    if axis == 0:
        c = np.zeros((n + 1, a.shape[1]))
        np.cumsum(a, axis=0, out=c[1:])
        return c[up] - c[down]
    c = np.zeros((a.shape[0], n + 1))
    np.cumsum(a, axis=1, out=c[:, 1:])
    return c[:, up] - c[:, down]


def _upsample(coarse: np.ndarray, f: int, ny: int, nx: int) -> np.ndarray:
    """A coarse grid's values (cny, cnx; its pixel (I, J) covers the view's pixels
    [I f, (I + 1) f) x [J f, (J + 1) f)) at the view's pixels (flat): bilinear between the
    coarse pixels' centres, clamped at the border, scaled to the in-view total of the
    nearest-neighbour copy, so a coarse deposit keeps its amount without f x f tiles."""
    cny, cnx = coarse.shape
    tj = (np.arange(nx) + 0.5) / f - 0.5
    ti = (np.arange(ny) + 0.5) / f - 0.5
    j0 = np.clip(np.floor(tj).astype(np.int64), 0, max(cnx - 2, 0))
    i0 = np.clip(np.floor(ti).astype(np.int64), 0, max(cny - 2, 0))
    j1, i1 = np.minimum(j0 + 1, cnx - 1), np.minimum(i0 + 1, cny - 1)
    fj, fi = np.clip(tj - j0, 0.0, 1.0), np.clip(ti - i0, 0.0, 1.0)
    across = coarse[:, j0] * (1.0 - fj) + coarse[:, j1] * fj
    out = across[i0] * (1.0 - fi)[:, None] + across[i1] * fi[:, None]
    tot = float(coarse[np.arange(ny) // f][:, np.arange(nx) // f].sum())
    got = float(out.sum())
    if got > 0.0:
        out *= tot / got
    return out.ravel()


def _in_box(x: np.ndarray, y: np.ndarray, cf: Mapping[str, np.ndarray]) -> np.ndarray:
    """Whether points lie in their cell's open box (``cells_at``'s x0, y0, x1, y1)."""
    return (x >= cf["x0"]) & (x <= cf["x1"]) & (y >= cf["y0"]) & (y <= cf["y1"])


def _rim_attrs(signed: float, r: float) -> dict[str, float | int]:
    """A particle's place against the nearest rim of an opening: ``at_rim`` (its projected
    disc of radius r crosses the rim) and ``overhang_fraction`` (the share of the disc over
    the opening, the rim taken straight), from its centre's signed distance past the rim
    (``ParticlesOnFilm.support_at``'s ``signed``): a particle on a rim, half over vacuum,
    is the classic place to image it."""
    if not math.isfinite(signed):
        return {"at_rim": 0, "overhang_fraction": 1.0 if signed > 0 else 0.0}
    t = min(max(-signed / max(r, 1e-15), -1.0), 1.0)
    frac = (math.acos(t) - t * math.sqrt(max(1.0 - t * t, 0.0))) / math.pi
    return {"at_rim": int(abs(signed) < r), "overhang_fraction": float(frac)}


def _truncated_by_class(u: np.ndarray, k: np.ndarray, table: _Classes) -> np.ndarray:
    """Standard normal draws truncated to each object's class bounds (z)."""
    fa = np.array([P.norm_cdf(float(a)) for a in table.lo])
    fb = np.array([P.norm_cdf(float(b)) for b in table.hi])
    z = P.norm_ppf(fa[k] + u * (fb[k] - fa[k]))
    return np.clip(z, table.lo[k], table.hi[k])


# ---------------------------------------------------------------------------------------------
# particles_on_film presets (2026-10-15): the checks of the fields appended to the spec
# ---------------------------------------------------------------------------------------------

_GRATING_KINDS = ("waffle", "lines")


def _bounded_classes(lo: np.ndarray, hi: np.ndarray, z: float) -> tuple[np.ndarray, np.ndarray]:
    """Class bounds cut to [-z, z] (classes wholly outside dropped): a count drawn from a
    ball's diameter range stays in it (its log is uniform over mu -+ sqrt3 sigma; the classes
    draw a normal truncated there: the same mean and support, a little narrower)."""
    a, b = np.maximum(lo, -z), np.minimum(hi, z)
    keep = a < b
    return a[keep], b[keep]


def _presets_post(r: _Render, burn: _burns.Burns | None) -> None:
    """The instances' share of the presets' features: burn craters (what they leave of the
    deposit's instances is applied before the crowd is), the grating on its support's
    instances, and the dose a beam-sensitive material takes on every instance of it."""
    s = r.s
    if burn is not None:
        r.instances.extend(burn.instances)
    for on, attrs in ((s.grating_period_nm > 0.0, _grating.instance_attrs),
                      (bool(s.metal_film_material), _island_film.instance_attrs)):  # fmt: skip
        if on:
            for inst in r.base.instances:
                if inst.cls in ("support_aC", "support_SiNx"):
                    inst.attrs.update(attrs(s))
                    if s.grating_period_nm > 0.0:  # what this view shows of the lattice
                        inst.attrs.update(getattr(r, "grating_view", {}))
    for inst in r.instances:
        if inst.cls in ("particle", "aggregate", "agglomerate", "island"):
            key = str(inst.attrs.get("material", ""))
            if key == s.material and s.critical_dose_e_a2 > 0.0:
                inst.attrs.update({"beam_sensitive": 1,
                                   "critical_dose_e_a2": float(s.critical_dose_e_a2)})
            else:
                inst.attrs.update(beam_sensitive_attrs(key))


def _validate_presets_fields(s: ParticlesOnFilmSpec) -> None:
    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise ValueError(msg)

    need(s.grating_kind in _GRATING_KINDS, f"grating_kind must be one of {_GRATING_KINDS}")
    key = s.grating_shadow_material
    need(key == "" or (key in PHASES and PHASES[key].unit == "nm"),
         f"grating_shadow_material {key!r} must be '' or a thickness phase")  # fmt: skip
    for name in ("shape_rhombic_dodecahedron", "shape_coffin", "grating_period_nm",
                 "grating_relief_nm", "grating_shadow_nm", "grating_waviness_nm",
                 "burn_series_per_square", "burn_min_bar_um"):  # fmt: skip
        need(getattr(s, name) >= 0.0, f"{name} must be >= 0")
    for name in ("coffin_slab_fraction", "agglomerate_sphere_fraction", "grating_relief_fill",
                 "grating_missing_fraction", "burn_row_fraction", "burn_support_loss_fraction",
                 "burn_rim_raised_fraction"):  # fmt: skip
        need(0.0 <= getattr(s, name) <= 1.0, f"{name} must lie in [0, 1]")
    need(0.1 <= s.agglomerate_packing <= 0.74, "agglomerate_packing must lie in [0.1, 0.74]")
    need(s.agglomerate_size_by in ("count", "diameter"),
         "agglomerate_size_by must be 'count' or 'diameter'")  # fmt: skip
    need(s.agglomerate_sphere_diameter_um[1] <= 200.0, "agglomerate_sphere_diameter_um <= 200")
    need(s.coffin_aspect[0] >= 1.0 and s.coffin_flatness[1] <= 2.0 and s.coffin_taper[1] < 1.0,
         "coffin_aspect must be >= 1, coffin_flatness <= 2 and coffin_taper < 1")  # fmt: skip
    need(0.05 <= s.grating_land_fraction <= 0.95, "grating_land_fraction must lie in [0.05, 0.95]")
    need(0.0 < s.grating_shadow_angle_deg < 90.0, "grating_shadow_angle_deg must lie in (0, 90)")
    need(s.grating_waviness_um > 0.0, "grating_waviness_um must be > 0")
    need(s.grating_period_nm == 0.0 or s.grating_period_nm >= 20.0,
         "grating_period_nm must be 0 (none) or >= 20")  # fmt: skip
    need(s.grating_period_nm == 0.0 or s.support == "continuous",
         "a grating replica is a continuous film: grating_period_nm > 0 needs support "
         "'continuous'")  # fmt: skip
    need(s.burn_series_per_square <= 20.0, "burn_series_per_square must be <= 20")
    need(s.burn_per_series[1] <= 100.0, "burn_per_series must be <= 100")
    need(s.burn_diameter_um[1] <= 100.0, "burn_diameter_um must be <= 100")
    need(s.burn_aspect[0] >= 1.0 and s.burn_haz_ratio[0] >= 1.0,
         "burn_aspect and burn_haz_ratio must be >= 1")  # fmt: skip
    need(1.0 <= s.burn_haz_coarsening[0] and s.burn_haz_coarsening[1] <= 50.0,
         "burn_haz_coarsening must lie in [1, 50]")  # fmt: skip
    need(s.burn_gap_um[1] <= 1000.0, "burn_gap_um must be <= 1000")
    need(0.0 <= s.critical_dose_e_a2 <= 1e6, "critical_dose_e_a2 must lie in [0, 1e6]")
    need(s.burn_lobe_strength[1] <= 0.6 and s.burn_rim_width[1] <= 1.0,
         "burn_lobe_strength must be <= 0.6 and burn_rim_width <= 1")  # fmt: skip
    need(s.burn_core_loss[1] <= 1.0 and s.burn_haz_coverage_drop[1] <= 1.0,
         "burn_core_loss and burn_haz_coverage_drop must be <= 1")  # fmt: skip
    need(s.burn_rim_excess[1] <= 5.0, "burn_rim_excess must be <= 5")
    need(1 <= s.burn_lobes <= 12, "burn_lobes must lie in [1, 12]")
    key = s.metal_film_material
    need(key == "" or (key in PHASES and PHASES[key].unit == "nm"),
         f"metal_film_material {key!r} must be '' or a thickness phase")  # fmt: skip
    need(0.0 <= s.metal_film_nm <= 200.0, "metal_film_nm must lie in [0, 200]")
    need(0.02 <= s.metal_film_coverage <= 0.99, "metal_film_coverage must lie in [0.02, 0.99]")
    need(s.metal_film_island_nm >= 0.5, "metal_film_island_nm must be >= 0.5")
    need(0.01 <= s.metal_film_edge <= 3.0, "metal_film_edge must lie in [0.01, 3]")
    need(0.0 <= s.metal_film_roughness <= 1.0 and 0.0 <= s.metal_film_over_holes <= 1.0,
         "metal_film_roughness and metal_film_over_holes must lie in [0, 1]")  # fmt: skip


__all__ = [
    "ParticlesOnFilm",
    "ParticlesOnFilmSpec",
    "spec_key_problem",
]
