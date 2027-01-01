"""Support films as products: patterned holey films, gold foils, nets, metal films and overlays.

This module draws the support films a search for a region of interest meets. A films-on-grid
spec has one field for it, ``support_film``: a mapping that describes ONE product -- its base
geometry, material and nominal thickness (vendor facts) and the process
priors no vendor states (defect rates, scatter, net, grain and overlay statistics). With
``support_film`` None (the default) the world is, bit for bit, the world before this
module existed.

What a product can be (``SupportFilm``):

- ``base``: ``"lattice"`` (lithographic holes: Quantifoil, C-flat, CD-flat, UltrAuFoil,
  HexAuFoil, Au-flat, holey SiO2, holey SiN; and, jittered and scattered with big
  holes among them, classic irregular holey carbon), ``"random"`` (the world's own
  random holes: overlapping discs), ``"lacey"`` (a rounded net, ``_supports_net``, with
  optional large round openings: lacey carbon and the foam of conventional holey carbon),
  ``"continuous"`` (a continuous film, optionally of islands: Substratek Au, Pt, Pd,
  TiOx) or ``"none"`` (no base film: an overlay on the bare mesh).
- ``material``: the base film's phase (``a-C``, ``SiNx``, ``SiO2``, ``Au``, ``AuPd``,
  ``Pt``, ``Pd``, ``TiO2``) and ``thickness_nm``, the vendor's (lo, hi) range: a world
  draws its film's thickness uniformly in it, and each square scatters about it by
  ``square_thickness_cv``. The label class follows the material (``SUPPORT_CLASS``):
  ``support_aC``, ``support_SiNx``, ``support_Au`` (gold and gold-alloy foils),
  ``support_metal`` (Pt, Pd) or ``support_oxide`` (SiO2, TiO2).
- a lattice (``lattice``): ``"square"`` or ``"hex"`` arrays of one hole shape
  (``hole_shape``: ``"round"``, ``"square"`` with rounded corners, ``"ellipse"``),
  sized as vendors name them: ``hole_diameter_um`` and the EDGE-TO-EDGE
  ``hole_spacing_um`` (Quantifoil "R 2/1" is 2 um holes 1 um apart, a 3 um period;
  the vendor's periodicity is their sum), all times ``lattice_scale``; or ``"rows"``:
  rows of holes of several shapes and pitches repeating every ``row_period_um``
  (Quantifoil Multi A), each row a mapping {shape, diameter_um, length_um, pitch_um,
  y_um, x_um}.
- lattice process priors: the lattice's angle to the grid bars (``lattice_angle_deg``;
  None draws it per world, uniform over the lattice's symmetry), and per square a
  rotation (``square_angle_deg``, uniform +-) and offset (``square_offset``, a
  fraction of the period, uniform +-) of its own -- zero for one continuous film
  laid over the grid, as a floated film is -- a per-hole diameter scatter
  (``hole_diameter_cv``) and position jitter (``hole_jitter``, a fraction of the
  period), a rim of thicker film round each open hole (``hole_rim_um`` wide,
  ``hole_rim_factor`` thick: template 142's dark rims), and defects: closed holes
  (``closed_fraction``: the film did not open there; ``closed_thickness`` of it is
  left), merged holes (``merged_fraction``: the bridge to a neighbour along a lattice
  vector broke, the two are one opening), broken film (``broken_fraction``: the film
  round a hole tore away over ``broken_size`` (lo, hi) periods across, its outline
  wandering by ``broken_roughness``) and big holes (``big_fraction`` of the nodes are
  candidates for a round hole ``big_size`` (lo, hi) periods across; one opens unless a
  stronger candidate -- a smaller hash -- would overlap it, a hard-core rule the two
  decide alone, and the holes it would touch are film, so it keeps a rim: the broad
  size spread of classic holey carbon, template 142).
- a net (``lacey_*``): cells ``lacey_cell_um`` across, strands ``lacey_strand_nm`` (or
  ``lacey_strand_frac`` of the cell) times ``lacey_strand_scale``, ``lacey_break_fraction``
  of the strands missing, ``lacey_filled_fraction`` of the cells filled with film, and
  large round openings: candidates every ``lacey_big_um``, ``lacey_big_fraction`` of
  them open, ``lacey_big_size`` (lo, hi) of the spacing across, a strand round each
  (template 578).
- islands (``grain_nm`` > 0, continuous films): the cells of a rounded net, each
  ``1 + grain_cv`` x U(-sqrt 3, sqrt 3) thick, with void channels ``void_nm`` wide
  along ``void_fraction`` of their boundaries, widening where three meet (a thin metal
  film still percolating: the bright network of Substratek gold).
- an overlay (``overlay``): a continuous sheet over the whole square -- ``"aC"``
  (ultrathin carbon, ``overlay_nm``), ``"graphene"`` or ``"GO"`` (graphene oxide;
  ``overlay_layers`` (lo, hi) sheets, drawn per square) -- covering
  ``overlay_coverage`` of the squares it is on (``overlay_square_missing`` of them
  have none), with gaps (``overlay_gaps``: hexagonal tears ``overlay_gap_um`` across,
  or, on a lacey base, whole openings of the net), multilayer patches, wrinkles,
  pleat folds and pores (GO's 10-100 nm pores), each at a rate and with sizes of its
  own (``overlay_*``), and a thickness mottle (``overlay_mottle_cv``, GO's).
- ``carrier``: carrier fields of the spec the product comes with (UltrAuFoil R 2/2
  on 200 mesh, a holey SiN chip): any of ``carrier``, ``disc_diameter_um``,
  ``rim_width_um``, ``mesh_per_inch``, ``bar_width_um``, ``chip_windows``,
  ``chip_window_um``, ``chip_window_pitch_um``, and ``grid_template`` with carrier
  ``"catalogue"`` (a grid of the catalogue, ``worlds/_grids.py``: HexAuFoil's hexagonal
  400 mesh, ``hex_400``).

Priors. A scalar field (``_PRIOR_FIELDS``: every float field but the random base's) may
be a per-world prior, ``{"uniform": [a, b]}``, ``{"loguniform": [a, b]}`` or
``{"choice": [...], "weights": [...]}`` (with an optional ``"assumed"`` note): each world
draws it from its seed, a draw of its own per field (``SupportFilm.resolve``), so the
presets give every unknown of a product a range (a lacey net's cell, the irregular
holey carbon's absolute size, island sizes, overlay rates) and keep the vendor's facts
as numbers. A product with priors is valid at both ends of every one.

The spec's side. A product decides the spec's own support fields (``governed_fields``):
``support`` follows the base (``lattice`` and ``random`` -> holey, ``lacey``,
``continuous``, ``none``), ``holes`` is ``random`` for a random base (whose optional
geometry, ``random_*``, replaces the spec's hole fields), the support's thickness is the
product's, and the carrier fields it names are its own; values a spec gives them are the
generic support's (drawn beside the product by a preset) and are replaced. One exception
(``keeps_catalogue``): on a catalogue grid (carrier "catalogue", ``worlds/_grids.py``) a
product made on a mesh that names no more of it than ``carrier`` "mesh" keeps the drawn
template as its grid, and an override of the carrier to "catalogue" keeps such a product;
a product that names its own mesh (``mesh_per_inch``, ``bar_width_um``, ...) still takes
that mesh, and a product on a chip its chip. A preset
draws a product with one ``choice`` over product mappings (weights: how common each is)
and may put priors on single product fields with dotted keys,
``"support_film.closed_fraction": {"uniform": [0, 0.01]}`` (drawn after the product and
applied to whichever product was drawn when it leaves the field unset; with no product
they address nothing and are dropped). a caller's overrides win over a
drawn product (``yield_to_overrides``): an override of a field the product decides, at
another value, drops the product (the generic support the seed drew stands); one of
``support_film.<field>`` sets that field of the drawn product.

How it is drawn, and why (``worlds.base`` holds the general rules):

- Lattice holes are area-averaged in three regimes per sub-lattice, chosen by the pixel
  size alone (a view and its tiles agree): from 2 px across, per pixel, the signed
  distance to the hole under each of its candidate nodes (the nearest; the 2 x 2 round
  it when holes come close or a node is merged) through a one-pixel ramp, every outline
  moved in by pi / 12 over its perimeter so the ramp keeps its area; below that, while
  the pixel is at most ``_SPLAT_PITCH`` of a period, every hole as a square of its area
  at its centre (exact per hole), merged pairs and broken film then opening the film
  part of their pixels and big holes added (disjoint from the holes they leave);
  beyond, the lattice's Fourier series damped by the pixel's box transfer (per square,
  each square's own transfer), defects as their mean: the mean open area measured per
  world on the lattice's own draws (``_LatticeStats``; big holes on a large patch of
  the very rules ``_nodes`` applies, ``_big_stats``), so a scatter capped by the room a
  jittered hole has, merged pairs, broken film (its area less the open holes under it)
  and big holes keep their mass at every pixel size. Per node, a hash of (sub-lattice,
  square when the lattice is per square, lattice indices) gives its scatter, jitter and
  state, so every view of a world agrees. Merged pairs, broken film and big holes are
  polygons covered exactly (``raster``), added to the holes as a union; a per-square
  lattice's defects open film in their own square only. Closed holes keep
  ``closed_thickness`` of the film over their own area (no cross term with the open
  holes); rims thicken the film round open holes (resolved: per pixel; else their mean
  band).
- Nets (``_supports_net``): rounded cells whose strands thicken towards the junctions,
  area-averaged by the box filter of each strand across the pixel (its loss at
  junctions calibrated per pixel size), their mean coverage below 3 px a cell; a foam's
  large openings are discs with a ring of strand, their mean areas below 3 px a
  spacing.
- Imaging: the support where it covers part of a pixel is a ``Footprint`` at its own
  thickness (``footprints``), so a pixel holding a share of a gold foil and the rest
  hole transmits the two's mix, not the mix's mass: an atlas view of a foil is as bright
  as the holes it averages.
- Labels: a resolved lattice hole (from 3 px, at most 4000 in a view) is a ``hole``
  with ``diameter_nm``, ``shape``, ``pitch_nm`` and its lattice index
  (``lattice_i``, ``lattice_j``; and ``row`` for a rows lattice): landmarks. A merged
  pair is one hole (``merged = 1``); broken film is ``support_broken``
  (``kind = "broken_film"``) and the holes inside it are not labelled; a big hole is
  a ``hole`` with ``big = 1`` and its node's lattice index, and the holes it took are
  film; a closed hole is support, not a hole. The overlay is a substrate instance per
  square (``support_graphene``, ``support_GO`` or, ultrathin carbon, ``support_aC``
  with ``overlay = 1``), a sibling of the base support and its holes, whose areas are
  smaller: in ``labels.substrate_map`` the holes and the base support win their
  pixels and the overlay shows where nothing else lies (between lacey strands, over
  a bare mesh; over a continuous film with gaps the sheet is the smaller and shows); a
  hole under it says so (``covered_by``, ``covered_fraction``). Its gaps are ``tear``
  (a whole opening of a net: ``kind = "missing_cell"``), labelled where the sheet is
  not; its multilayer patches carry the sheet's own class (``patch = 1``, ``layers``,
  ``extra_layers``: support, not specimen), its wrinkles ``wrinkle`` and its pleats
  ``fold``, all children of it with ``support_layer = 1``.
- Mass: an overlay's sheets, patches and lines are masked by where it is (its
  square has it, no gap, no pore), the same in every view. Each kind of feature is
  drawn in octave bands of its size (``_bands``), each band a process of its own: a
  band whose largest features reach ``_OVERLAY_DRAW_PX`` pixels is drawn one by one,
  a finer one is its mean -- a choice by the pixel size, so a view and its tiles agree.
- Own contrast: a support of strong structure (a holey gold foil, a lacey net, a
  lattice finer than the label size) gives the ring round a thin feature far more
  contrast than the feature makes, and the labels would credit the feature with it
  (a graphene wrinkle on Au-flat "visible" in a 160 um TEM view). So the overlay's
  patches and lines record their material (``types.Instance.own``) and, with a
  product, so do the film's lines that only add film (``line_own``, the films
  world's hook after its line instances): the labels score the contrast they cause.
  Without a product the world is as it was (its lines keep their ring score).

API (for the films world's hooks and a view sampler; everything else is private):

- ``SupportFilm`` and ``SupportFilm.from_mapping(d)``, ``to_dict()``, ``priors()``,
  ``resolve(key)``; ``SUPPORT_CLASS``, ``SUPPORT_MATERIALS``.
- ``fold_dotted(d)``: a spec mapping with ``support_film.<field>`` keys folded into
  its ``support_film`` mapping; ``key_problem(key)``: why a dotted key addresses
  nothing; ``governed_fields(film)`` and ``yield_to_overrides(spec, overrides)``.
- ``apply_to_spec(spec)``: normalise ``spec.support_film`` and set the spec's own
  support fields from it (in ``FilmsOnGridSpec.__post_init__``).
- ``init_world(world)`` -> the world's plan (or None); sets the support's phase,
  class and thickness.
- ``lattice_holes(r)``, ``lacey_net(r)``, ``after_support(r)``, ``in_holes(r, x, y)``,
  ``in_lacey(r, x, y)``, ``compose(r, amounts)``, ``line_own(r, flat, mass, li, masked,
  keep)``, ``footprints(r)``, ``extra_phases(world)``: the render hooks.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from typing import Any

import numpy as np

from .. import raster
from ..materials import PHASES
from ..types import Grid
from . import _supports_net as nets
from ._common import (
    _NM,
    _PER_100UM2,
    _UM,
    RESOLVE_PX,
    TILE_M,
    _box_windows,
    _centroids,
    _deposit_lines,
    _hexagons,
    _int_uniform,
    _is_real,
    _LineBatch,
    _plain_number,
    _polys_coverage,
    _shoelace,
    mottle,
)
from .base import (
    Footprint,
    hash_ints,
    hash_key,
    instance_ids,
    log_uniform,
    mix64,
    tiles_overlapping,
    uniform_cols,
)

# ---------------------------------------------------------------------------------------------
# vocabulary of a product
# ---------------------------------------------------------------------------------------------

_BASES = ("lattice", "random", "lacey", "continuous", "none")
_LATTICES = ("square", "hex", "rows")
_SHAPES = ("round", "square", "ellipse")
_OVERLAYS = ("none", "aC", "graphene", "GO")
_GAP_MODES = ("blobs", "cells")
#: The spec's ``support`` for each base.
_BASE_SUPPORT = {
    "lattice": "holey",
    "random": "holey",
    "lacey": "lacey",
    "continuous": "continuous",
    "none": "none",
}
#: Base-film material -> label class.
SUPPORT_CLASS: dict[str, str] = {
    "a-C": "support_aC",
    "SiNx": "support_SiNx",
    "Au": "support_Au",
    "AuPd": "support_Au",
    "Pt": "support_metal",
    "Pd": "support_metal",
    "SiO2": "support_oxide",
    "TiO2": "support_oxide",
}
SUPPORT_MATERIALS = tuple(SUPPORT_CLASS)
_OVERLAY_PHASE = {"aC": "a-C", "graphene": "graphene", "GO": "GO"}
_OVERLAY_CLASS = {"aC": "support_aC", "graphene": "support_graphene", "GO": "support_GO"}
#: Spec fields a product may set on the carrier.
_CARRIER_KEYS = (
    "carrier",
    "disc_diameter_um",
    "rim_width_um",
    "mesh_per_inch",
    "bar_width_um",
    "chip_windows",
    "chip_window_um",
    "chip_window_pitch_um",
)
#: A product may name a catalogue template as its grid
#: (``{"carrier": "catalogue", "grid_template": "hex_400"}``: HexAuFoil's hexagonal 400 mesh).
_CARRIER_KEYS = (*_CARRIER_KEYS, "grid_template")
_ROW_KEYS = ("shape", "diameter_um", "length_um", "pitch_um", "y_um", "x_um")


def keeps_catalogue(spec_carrier: str, carrier: Any) -> bool:
    """Whether a product with these carrier fields leaves a catalogue grid in place: on a
    spec whose carrier is "catalogue" (``worlds/_grids.py``), a product made on a mesh that
    names nothing else of its carrier (its ``carrier`` "mesh", or none named, and no other
    carrier field) takes the drawn template as the grid it comes on (the template has its
    own disc, rim, pitch and bars). A product that names its own mesh (``mesh_per_inch``,
    ``bar_width_um``, ...: UltrAuFoil, HexAuFoil, Au-flat, the graphene and graphene-oxide
    products, graphene on 2000 mesh Cu) comes on that mesh, a product on a chip on its
    chip, and a product that names a catalogue template (``grid_template``, with carrier
    "catalogue": HexAuFoil's hexagonal 400 mesh) on that template: the vendor sells it so,
    and the drawn template's cells would not be its grid."""
    items = dict(carrier.items() if isinstance(carrier, Mapping) else (carrier or ()))
    return (spec_carrier == "catalogue" and items.get("carrier", "mesh") == "mesh"
            and set(items) <= {"carrier"})  # fmt: skip
#: The kinds of a per-world prior on a product's scalar field.
_PRIOR_KINDS = ("uniform", "loguniform", "choice")
#: Words a prior mapping may carry beside its kind (documentation only).
_PRIOR_NOTES = ("assumed", "source", "note", "weights")

Range = tuple[float, float]
IntRange = tuple[int, int]

# ---------------------------------------------------------------------------------------------
# level of detail and limits
# ---------------------------------------------------------------------------------------------

#: Lattice holes at least this many pixels across are drawn per pixel (signed distance).
_RESOLVED_PX = 2.0
#: Holes at least this many pixels across are labelled, at most this many per view.
_HOLE_LABEL_PX = 3.0
_MAX_HOLE_LABELS = 4000
#: Unresolved holes are deposited one by one while the pixel is at most this share of the
#: lattice's period (a choice by the pixel size alone, so a view and its tiles agree), and
#: the view holds at most this many nodes (a guard on cost); beyond, the lattice's Fourier
#: series (whose harmonics the pixel's transfer damps there).
_SPLAT_PITCH = 0.3
_MAX_SPLAT_NODES = 160000
#: Fourier series of an unresolved lattice: harmonics up to this order, at most this many
#: terms, none weaker than this (open fraction).
_MOIRE_ORDER = 4
_MOIRE_MAX_TERMS = 16
_MOIRE_FLOOR = 1e-3
#: ... and with a lattice per square (evaluated per pixel), at most this many terms in all
#: (shared among a rows lattice's sub-lattices, at least 3 each).
_MOIRE_SQUARE_TERMS = 8
#: Overlay features are drawn in octave bands of their size, each band a process of its
#: own: a band whose largest features reach this many pixels is drawn one by one (up to
#: ``_MAX_OVERLAY_FEATURES`` of it in a view), a finer one is its mean -- a choice by the
#: pixel size alone, so a view and its tiles agree.
_OVERLAY_DRAW_PX = 2.0
_MAX_OVERLAY_FEATURES = 20000
#: At most this many of an overlay feature class labelled in a view (the largest).
_MAX_OVERLAY_LABELS = 600
#: Overlay polygons (gaps, patches) up to this many pixels across are covered in vectorised
#: groups of similar size, each group's windows at most this many pixels in all.
_VEC_HEX_MAX_PX = 256.0
_VEC_HEX_CELLS = 1 << 22
#: Side of the sub-tiles pores are drawn in (metres).
_PORE_TILE_M = 2e-6
#: A wrinkle of the overlay is a polyline of this many segments (a discretisation).
_WRINKLE_SEGMENTS = 3
#: Salts of the per-cell draws on a net's cells.
_CELL_SALT_GRAIN = 0x6A1F
_CELL_SALT_SHEET = 0x5EE7


# ---------------------------------------------------------------------------------------------
# the product
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SupportFilm:
    """One support-film product: vendor facts and the process priors no vendor states.

    See the module docstring for what every field means. Lengths carry their unit in
    the name; ``(lo, hi)`` pairs are ranges a feature (or, for ``thickness_nm``, the
    world) draws from; fractions are 0..1. A scalar field in ``_PRIOR_FIELDS`` may also be
    a per-world prior, ``{"uniform": [a, b]}``, ``{"loguniform": [a, b]}`` or
    ``{"choice": [...], "weights": [...]}`` (plus an optional ``"assumed"`` note): each
    world draws it from its seed (``resolve``). Defaults are generic, not any vendor's.
    """

    name: str = ""
    base: str = "lattice"
    material: str = "a-C"
    thickness_nm: Range = (12.0, 12.0)
    # per-square scatter of the film's thickness (a factor's cv; the vendor's range is the
    # world's draw, this the square-to-square spread within one grid)
    square_thickness_cv: float = 0.03
    # carrier fields the product comes with: ((field, value), ...), sorted
    carrier: tuple[tuple[str, Any], ...] = ()
    # a lattice of holes
    lattice: str = "square"
    hole_shape: str = "round"
    hole_diameter_um: float = 2.0
    hole_length_um: float = 0.0
    hole_spacing_um: float = 2.0
    rows: tuple[tuple[str, float, float, float, float, float], ...] = ()
    row_period_um: float = 0.0
    # every length of the lattice times this (an unknown absolute scale as one prior)
    lattice_scale: float = 1.0
    # lattice process priors
    lattice_angle_deg: float | None = None
    square_angle_deg: float = 0.0
    square_offset: float = 0.0
    hole_diameter_cv: float = 0.02
    hole_jitter: float = 0.01
    hole_aspect: Range = (1.0, 1.0)
    hole_corner: float = 0.1
    # a rim of thicker film round each open hole: width (um) and thickness factor
    hole_rim_um: float = 0.0
    hole_rim_factor: float = 1.0
    closed_fraction: float = 0.0
    closed_thickness: float = 0.3
    merged_fraction: float = 0.0
    broken_fraction: float = 0.0
    broken_size: Range = (1.0, 2.5)
    # how far broken film's outline wanders from round (its hexagon's radii 1 - this .. 1)
    broken_roughness: float = 0.3
    big_fraction: float = 0.0
    big_size: Range = (2.0, 4.0)
    # a random base's geometry (None keeps the spec's own fields; no per-world priors)
    random_diameter_um: float | None = None
    random_cv: float | None = None
    random_open_fraction: float | None = None
    # a lacey base's net (``_supports_net``; None takes the spec's lacey fields); its
    # strands either in nm or (``lacey_strand_frac``) as a share of the cell, times
    # ``lacey_strand_scale`` (one world's strands thicker or thinner than another's)
    lacey_cell_um: float | None = None
    lacey_strand_nm: Range | None = None
    lacey_strand_frac: Range | None = None
    lacey_strand_scale: float = 1.0
    lacey_break_fraction: float | None = None
    lacey_filled_fraction: float = 0.0
    # ... and large round openings in it, a strand round each (a foam): candidates on a
    # lattice of this spacing (0: none), this share of them open, their diameters this
    # share of the spacing
    lacey_big_um: float = 0.0
    lacey_big_fraction: float = 0.0
    lacey_big_size: Range = (0.5, 0.9)
    # grains and voids of a continuous film
    grain_nm: float = 0.0
    grain_cv: float = 0.3
    void_fraction: float = 0.0
    void_nm: Range = (1.0, 3.0)
    # an overlay sheet
    overlay: str = "none"
    overlay_layers: IntRange = (1, 1)
    overlay_nm: float = 2.0
    overlay_coverage: float = 0.9
    overlay_square_missing: float = 0.0
    # gaps: hexagonal tears ("blobs") or, on a lacey base, whole openings ("cells")
    overlay_gaps: str = "blobs"
    overlay_gap_um: Range = (1.0, 10.0)
    overlay_roughness: float = 0.4
    overlay_patch_per_100um2: float = 0.0
    overlay_patch_um: Range = (0.5, 5.0)
    overlay_patch_layers: IntRange = (1, 2)
    overlay_wrinkle_per_100um2: float = 0.0
    overlay_wrinkle_um: Range = (1.0, 10.0)
    overlay_wrinkle_nm: Range = (2.0, 30.0)
    overlay_wrinkle_turn_deg: float = 20.0
    overlay_wrinkle_width_nm: float = 3.0
    overlay_fold_per_100um2: float = 0.0
    overlay_fold_um: Range = (2.0, 15.0)
    overlay_fold_width_um: Range = (0.05, 0.5)
    overlay_pore_per_um2: float = 0.0
    overlay_pore_nm: Range = (10.0, 100.0)
    # thickness mottle of the sheet (graphene oxide's flake-to-flake texture)
    overlay_mottle_cv: float = 0.0
    overlay_mottle_um: float = 0.3

    def __post_init__(self) -> None:
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name == "carrier":
                v = _carrier_items(v)
            elif f.name == "rows":
                v = _rows(v)
            elif f.name in _PRIOR_FIELDS and (isinstance(v, Mapping) or _is_prior(v)):
                v = _prior(self.name, f.name, v)
            else:
                v = _plain_number(v)
                if isinstance(v, list):
                    v = tuple(v)
            object.__setattr__(self, f.name, v)
        priors = self.priors()
        if not priors:
            _validate(self)
            return
        # a product with priors is valid when it is at each end of every one of them
        for end in (0, 1):
            replace(self, **{k: _prior_end(v, end) for k, v in priors.items()})

    @classmethod
    def from_mapping(cls, d: Mapping[str, Any]) -> SupportFilm:
        """A product from its mapping; unknown keys are an error."""
        if not isinstance(d, Mapping):
            raise TypeError(f"support_film must be a mapping, got {d!r}")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(
                f"unknown support_film field(s): {', '.join(unknown)}; "
                f"known: {', '.join(sorted(known))}"
            )
        return cls(**dict(d))

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready values (ranges as lists, rows as mappings, priors as their mappings),
        the inverse of from_mapping."""
        out: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name == "carrier":
                out[f.name] = {k: x for k, x in v}
            elif f.name == "rows":
                out[f.name] = [dict(zip(_ROW_KEYS, r, strict=True)) for r in v]
            elif _is_prior(v):
                out[f.name] = _prior_dict(v)
            else:
                out[f.name] = list(v) if isinstance(v, tuple) else v
        return out

    def priors(self) -> dict[str, tuple]:
        """The fields that are per-world priors, name -> prior."""
        return {f.name: getattr(self, f.name) for f in fields(self)
                if _is_prior(getattr(self, f.name))}  # fmt: skip

    def resolve(self, key: int) -> SupportFilm:
        """This product with every prior drawn (``key``: the world's; each field a draw of
        its own, so adding a prior moves no other field's draw)."""
        priors = self.priors()
        if not priors:
            return self
        vals = {}
        for name, p in priors.items():
            u = float(uniform_cols(hash_ints(hash_key(key, "prior", name)), 1)[0, 0])
            vals[name] = _draw_prior(p, u)
        return replace(self, **vals)

    @property
    def pitch_um(self) -> float:
        """The period of a square or hex lattice (hole plus spacing), um (lattice_scale
        applied; priors at their low end)."""
        d, s, k = (_prior_end(getattr(self, n), 0) for n in
                   ("hole_diameter_um", "hole_spacing_um", "lattice_scale"))  # fmt: skip
        return (d + s) * k


#: Scalar fields a product may give as a per-world prior. The random base's fields go to the
#: spec before any world exists, so they are numbers (a preset's dotted prior draws them).
_PRIOR_FIELDS = frozenset(
    f.name
    for f in fields(SupportFilm)
    if (isinstance(f.default, float) or f.name in ("lattice_angle_deg", "lacey_cell_um",
                                                   "lacey_break_fraction"))
    and not f.name.startswith("random_")
)  # fmt: skip


def _is_prior(v: Any) -> bool:
    return isinstance(v, tuple) and len(v) == 3 and isinstance(v[0], str) and v[0] in _PRIOR_KINDS


def _prior(product: str, name: str, v: Any) -> tuple:
    """A prior mapping (or its tuple) -> ``(kind, a, b)`` / ``("choice", values, weights)``."""

    def bad(msg: str) -> ValueError:
        return ValueError(f"support_film {product!r}: {name}: {msg}")

    if _is_prior(v):
        kind, a, b = v
        v = {kind: list(a) if kind == "choice" else [a, b]}
        if kind == "choice":
            v["weights"] = list(b)
    kinds = [k for k in v if k in _PRIOR_KINDS]
    extra = [k for k in v if k not in _PRIOR_KINDS and k not in _PRIOR_NOTES]
    if len(kinds) != 1 or extra:
        raise bad(f"a prior has one of {_PRIOR_KINDS} (and notes {_PRIOR_NOTES}), got {dict(v)}")
    kind = kinds[0]
    if kind == "choice":
        opts = tuple(_plain_number(x) for x in v["choice"])
        if not opts or not all(_is_real(x) for x in opts):
            raise bad("a choice is a non-empty list of numbers")
        w = v.get("weights")
        ws = tuple(float(x) for x in (w if w is not None else [1.0] * len(opts)))
        if len(ws) != len(opts) or not all(math.isfinite(x) and x >= 0.0 for x in ws) or (
            sum(ws) <= 0.0
        ):
            raise bad("weights must match the choices, >= 0, not all 0")
        return ("choice", opts, ws)
    if "weights" in v:
        raise bad("weights go with a choice only")
    ab = v[kind]
    if not (isinstance(ab, (list, tuple)) and len(ab) == 2):
        raise bad(f"{kind} needs [lo, hi]")
    a, b = (_plain_number(x) for x in ab)
    if not (_is_real(a) and _is_real(b) and a <= b):
        raise bad(f"{kind} needs finite lo <= hi")
    if kind == "loguniform" and a <= 0.0:
        raise bad("loguniform needs 0 < lo")
    return (kind, float(a), float(b))


def _prior_dict(p: tuple) -> dict[str, Any]:
    kind, a, b = p
    if kind == "choice":
        return {"choice": list(a), "weights": list(b)}
    return {kind: [a, b]}


def _prior_end(v: Any, end: int) -> Any:
    """A prior's low (0) or high (1) end; a plain value is itself."""
    if not _is_prior(v):
        return v
    kind, a, b = v
    if kind == "choice":
        return min(a) if end == 0 else max(a)
    return a if end == 0 else b


def _draw_prior(p: tuple, u: float) -> float:
    kind, a, b = p
    if kind == "uniform":
        return a + (b - a) * u
    if kind == "loguniform":
        return a * math.exp(u * math.log(b / a)) if b > a else a
    w = np.cumsum(np.asarray(b, dtype=np.float64))
    return a[min(int(np.searchsorted(w, u * w[-1], side="right")), len(a) - 1)]


def _carrier_items(v: Any) -> tuple[tuple[str, Any], ...]:
    if v is None:
        return ()
    if isinstance(v, Mapping):
        items = list(v.items())
    else:
        items = [tuple(x) for x in v]
    out = []
    for k, x in items:
        if k not in _CARRIER_KEYS:
            raise ValueError(f"support_film.carrier: {k!r} is not one of {_CARRIER_KEYS}")
        out.append((str(k), _plain_number(x)))
    return tuple(sorted(out))


def _rows(v: Any) -> tuple[tuple[str, float, float, float, float, float], ...]:
    out = []
    for r in v or ():
        if isinstance(r, Mapping):
            unknown = set(r) - set(_ROW_KEYS)
            if unknown:
                raise ValueError(f"support_film.rows: unknown key(s) {sorted(unknown)}")
            if "pitch_um" not in r or "diameter_um" not in r:
                raise ValueError("support_film.rows: a row needs diameter_um and pitch_um")
            r = (
                r.get("shape", "round"),
                r["diameter_um"],
                r.get("length_um", 0.0),
                r["pitch_um"],
                r.get("y_um", 0.0),
                r.get("x_um", 0.0),
            )
        r = tuple(_plain_number(x) for x in r)
        if len(r) != 6:
            raise ValueError("support_film.rows: a row is (shape, d, length, pitch, y, x)")
        out.append(r)
    return tuple(out)  # type: ignore[return-value]


def _validate(s: SupportFilm) -> None:
    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise ValueError(f"support_film {s.name!r}: {msg}")

    def num(name: str, lo: float = 0.0, hi: float = math.inf, open_lo: bool = False) -> None:
        v = getattr(s, name)
        need(_is_real(v), f"{name} must be a finite number, got {v!r}")
        need((v > lo if open_lo else v >= lo) and v <= hi, f"{name} must lie in [{lo}, {hi}]")

    def rng(name: str, lo_min: float = 0.0, hi_max: float = math.inf, ints: bool = False) -> None:
        v = getattr(s, name)
        need(isinstance(v, tuple) and len(v) == 2, f"{name} must be a (lo, hi) pair")
        a, b = v
        need(_is_real(a) and _is_real(b) and lo_min < a <= b <= hi_max, f"{name}: 0 < lo <= hi")
        if ints:
            need(int(a) == a and int(b) == b, f"{name} must be integers")

    need(isinstance(s.name, str), "name must be a string")
    need(s.base in _BASES, f"base must be one of {_BASES}")
    need(s.material in SUPPORT_CLASS, f"material must be one of {SUPPORT_MATERIALS}")
    need(s.material in PHASES, f"material {s.material!r} is not a phase")
    need(s.lattice in _LATTICES, f"lattice must be one of {_LATTICES}")
    need(s.hole_shape in _SHAPES, f"hole_shape must be one of {_SHAPES}")
    need(s.overlay in _OVERLAYS, f"overlay must be one of {_OVERLAYS}")
    need(s.overlay_gaps in _GAP_MODES, f"overlay_gaps must be one of {_GAP_MODES}")
    need(s.overlay_gaps == "blobs" or s.base == "lacey", "overlay_gaps 'cells' needs a lacey base")
    rng("thickness_nm")
    num("square_thickness_cv", 0.0, 0.5)
    num("hole_diameter_um", open_lo=True)
    num("hole_length_um")
    num("hole_spacing_um", open_lo=True)
    num("row_period_um")
    num("lattice_scale", 0.0, 100.0, open_lo=True)
    if s.lattice_angle_deg is not None:
        num("lattice_angle_deg", -360.0, 360.0)
    num("square_angle_deg", 0.0, 45.0)
    num("square_offset", 0.0, 0.5)
    num("hole_diameter_cv", 0.0, 0.6)
    num("hole_jitter", 0.0, 0.4)
    rng("hole_aspect", 0.0, 4.0)
    need(s.hole_aspect[0] >= 1.0, "hole_aspect must be >= 1 (long axis over short)")
    num("hole_corner", 0.0, 0.5)
    num("hole_rim_um")
    num("hole_rim_factor", 0.0, 10.0)
    for name in ("closed_fraction", "closed_thickness", "merged_fraction", "broken_fraction"):
        num(name, 0.0, 1.0)
    rng("broken_size", 0.0, 10.0)
    num("broken_roughness", 0.0, 0.9)
    num("big_fraction", 0.0, 0.5)
    rng("big_size", 0.0, 20.0)
    need(s.big_fraction == 0.0 or s.merged_fraction == 0.0,
         "big holes and merged pairs do not combine (set merged_fraction 0)")  # fmt: skip
    need(s.big_size[0] >= 1.0, "big_size (periods across) must be at least 1")
    if s.hole_shape == "ellipse" and s.lattice != "rows":
        need(s.hole_length_um >= s.hole_diameter_um, "an ellipse's length is >= its diameter")
    if s.base == "lattice" and s.lattice == "rows":
        need(len(s.rows) >= 1 and s.row_period_um > 0.0, "a rows lattice needs rows and a period")
        for shape, d, length, pitch, y, x in s.rows:
            need(shape in _SHAPES, f"a row's shape must be one of {_SHAPES}")
            need(all(_is_real(v) for v in (d, length, pitch, y, x)), "a row holds finite numbers")
            need(0.0 < d < pitch and length >= 0.0, "a row's holes are smaller than its pitch")
            need(max(d, length) < pitch or shape != "ellipse", "a row's ellipses fit its pitch")
    for name in ("random_diameter_um", "lacey_cell_um"):
        if getattr(s, name) is not None:
            num(name, open_lo=True)
    if s.random_cv is not None:
        num("random_cv", 0.0, 2.0)
    if s.random_open_fraction is not None:
        num("random_open_fraction", 0.0, 0.95, open_lo=True)
    if s.lacey_break_fraction is not None:
        num("lacey_break_fraction", 0.0, 0.89)
    if s.lacey_strand_nm is not None:
        rng("lacey_strand_nm")
    num("lacey_filled_fraction", 0.0, 0.5)
    if s.lacey_strand_frac is not None:
        rng("lacey_strand_frac", 0.0, 0.9)
    num("lacey_strand_scale", 0.0, 10.0, open_lo=True)
    need(s.lacey_strand_frac is None or s.lacey_strand_nm is None,
         "give lacey_strand_nm or lacey_strand_frac, not both")  # fmt: skip
    num("lacey_big_um")
    num("lacey_big_fraction", 0.0, 1.0)
    rng("lacey_big_size", 0.0, 0.9)
    if s.lacey_big_um > 0.0 and s.lacey_cell_um is not None:
        need(s.lacey_big_um > 2.0 * s.lacey_cell_um, "lacey_big_um is coarser than the net")
    num("grain_nm")
    num("grain_cv", 0.0, 0.5)
    num("void_fraction", 0.0, 0.99)
    rng("void_nm")
    rng("overlay_layers", 0.0, 100.0, ints=True)
    rng("overlay_patch_layers", 0.0, 100.0, ints=True)
    num("overlay_nm", open_lo=True)
    num("overlay_coverage", 0.0, 1.0, open_lo=True)
    num("overlay_square_missing", 0.0, 1.0)
    num("overlay_roughness", 0.0, 0.9)
    num("overlay_wrinkle_turn_deg", 0.0, 90.0)
    num("overlay_wrinkle_width_nm", open_lo=True)
    num("overlay_mottle_cv", 0.0, 0.5)
    num("overlay_mottle_um", open_lo=True)
    for name in (
        "overlay_patch_per_100um2",
        "overlay_wrinkle_per_100um2",
        "overlay_fold_per_100um2",
        "overlay_pore_per_um2",
    ):
        num(name)
    for name in (
        "overlay_gap_um",
        "overlay_patch_um",
        "overlay_wrinkle_um",
        "overlay_wrinkle_nm",
        "overlay_fold_um",
        "overlay_fold_width_um",
        "overlay_pore_nm",
    ):
        rng(name)
    need(s.overlay_gap_um[1] <= 500.0, "overlay_gap_um must stay below 500 um")
    if s.base == "lattice" and s.lattice != "rows":
        need(s.hole_diameter_um < 1000.0 and s.pitch_um < 1000.0, "holes below 1 mm")
        if s.lattice == "hex":
            need(s.hole_shape == "round", "a hex lattice holds round holes")


# ---------------------------------------------------------------------------------------------
# the spec's side: dotted keys, the spec's own support fields, overrides
# ---------------------------------------------------------------------------------------------

_PREFIX = "support_film."


def key_problem(key: str) -> str | None:
    """Why a dotted ``support_film.<field>`` key addresses nothing, or None."""
    name = str(key)[len(_PREFIX) :]
    known = {f.name for f in fields(SupportFilm)}
    if name not in known:
        return f"{key!r}: no support_film field {name!r}; known: {', '.join(sorted(known))}"
    return None


def fold_dotted(d: Mapping[str, Any]) -> Mapping[str, Any]:
    """``d`` with its ``support_film.<field>`` keys folded into ``support_film``: each fills
    the field for a product that leaves it unset (a product's own value -- the irregular
    holey carbon's closed holes -- is the product's), and all are dropped when there is no
    product (they address nothing then). So a preset's dotted priors are the process priors
    of every product that states none; to pin a field of a product, give the product (or,
    in a view sampler, override the dotted key: ``yield_to_overrides``)."""
    dotted = [k for k in d if str(k).startswith(_PREFIX)]
    if not dotted:
        return d
    out = {k: v for k, v in d.items() if k not in dotted}
    for k in dotted:
        problem = key_problem(k)
        if problem:
            raise ValueError(problem)
    base = out.get("support_film")
    if base is None:
        return out
    if isinstance(base, SupportFilm):
        # a built product: the fields it holds at their defaults count as unset
        default = SupportFilm().to_dict()
        film = {k: v for k, v in base.to_dict().items() if v != default[k]}
    else:
        film = dict(base)
    for k in sorted(dotted):
        film.setdefault(str(k)[len(_PREFIX) :], d[k])
    out["support_film"] = film
    return out


#: A spec field the product replaces whatever value the spec holds.
_ANY = object()


def governed_fields(film: Mapping[str, Any] | SupportFilm) -> dict[str, Any]:
    """The films-world spec fields a product decides, field -> the value it gives them
    (``_ANY``: it ignores the spec's value; a spec value equal to the product's agrees
    with it): the support, its thickness, the generic holes for a lattice, the random
    holes' or lacey net's geometry it states, and the carrier fields it names."""
    f = film.to_dict() if isinstance(film, SupportFilm) else dict(film)
    base = f.get("base", "lattice")
    out: dict[str, Any] = {"support": _BASE_SUPPORT.get(base, _ANY), "support_nm": _ANY,
                           "membrane_nm": _ANY}  # fmt: skip
    if base == "lattice":
        out["holes"] = "regular"
        for k in ("hole_diameter_um", "hole_pitch_um", "hole_open_fraction", "hole_diameter_cv"):
            out[k] = _ANY
    elif base == "random":
        out["holes"] = "random"
        for mine, theirs in (("random_diameter_um", "hole_diameter_um"),
                             ("random_cv", "hole_diameter_cv"),
                             ("random_open_fraction", "hole_open_fraction")):  # fmt: skip
            if f.get(mine) is not None:
                out[theirs] = f[mine]
    elif base == "lacey":
        for k in ("lacey_cell_um", "lacey_strand_nm", "lacey_break_fraction"):
            if f.get(k) is not None:
                out[k] = _ANY
    carrier = f.get("carrier") or {}
    items = carrier.items() if isinstance(carrier, Mapping) else carrier
    for k, v in items:
        out[str(k)] = v
    return out


def yield_to_overrides(spec: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """A drawn spec under a caller's overrides (a view sampler's hook): an
    override of a field the drawn product decides, at another value than the product's,
    drops the product and its drawn ``support_film.*`` keys (the generic support the seed
    drew then stands, the override on it); an override of ``support_film.<field>`` sets
    that field of the drawn product (a product's own value included). Overriding
    ``support_film`` itself pins the product."""
    out = dict(spec)
    film = out.get("support_film")
    if "support_film" in overrides or not isinstance(film, (Mapping, SupportFilm)):
        return out
    gov = governed_fields(film)
    carrier = (film.to_dict() if isinstance(film, SupportFilm) else dict(film)).get("carrier")
    for k, v in overrides.items():
        if k == "carrier" and keeps_catalogue(v, carrier):
            continue  # a catalogue grid carries a product naming no mesh (``keeps_catalogue``)
        if k in gov and (gov[k] is _ANY or _plain_json(v) != _plain_json(gov[k])):
            for drawn in [d for d in out if str(d).startswith(_PREFIX)]:
                del out[drawn]
            out["support_film"] = None
            return out
    pinned = {str(k)[len(_PREFIX) :]: v for k, v in overrides.items()
              if str(k).startswith(_PREFIX)}  # fmt: skip
    if pinned:
        base = film.to_dict() if isinstance(film, SupportFilm) else dict(film)
        out["support_film"] = dict(base, **pinned)
        for k in pinned:
            out.pop(_PREFIX + k, None)
    return out


def _plain_json(v: Any) -> Any:
    if isinstance(v, (list, tuple)):
        return [_plain_json(x) for x in v]
    if isinstance(v, Mapping):
        return {k: _plain_json(x) for k, x in v.items()}
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return v


def apply_to_spec(spec: Any) -> None:
    """Normalise ``spec.support_film`` to a :class:`SupportFilm` and set the spec's own
    support fields from it (``support``, ``holes``, the random holes' geometry, the carrier
    fields it names). A no-op without a product. The product decides these fields (see
    ``governed_fields``): a spec value given for them is the generic support's, drawn
    beside the product by a preset, and is replaced."""
    v = spec.support_film
    if v is None:
        return
    if isinstance(v, Mapping):
        v = SupportFilm.from_mapping(v)
    elif not isinstance(v, SupportFilm):
        raise TypeError(f"support_film must be a mapping or None, got {v!r}")
    put = object.__setattr__
    put(spec, "support_film", v)
    put(spec, "support", _BASE_SUPPORT[v.base])
    if v.base == "random":
        put(spec, "holes", "random")
        for mine, theirs in (
            ("random_diameter_um", "hole_diameter_um"),
            ("random_cv", "hole_diameter_cv"),
            ("random_open_fraction", "hole_open_fraction"),
        ):
            x = getattr(v, mine)
            if x is not None:
                put(spec, theirs, float(x))
        # the spec's lattice check (diameter below the pitch) means nothing for random holes
        if spec.hole_diameter_um >= spec.hole_pitch_um:
            put(spec, "hole_pitch_um", 2.0 * spec.hole_diameter_um)
    if not keeps_catalogue(spec.carrier, v.carrier):
        for k, x in v.carrier:
            put(spec, k, x)


# ---------------------------------------------------------------------------------------------
# a world's plan: the per-world draws and the sub-lattices
# ---------------------------------------------------------------------------------------------


@dataclass
class _Element:
    """One sub-lattice: basis b (columns b1, b2; lattice frame, metres), the hole's offset
    in the cell, its shape and half sizes (metres), the directions a merge may take."""

    k: int
    b: np.ndarray
    binv: np.ndarray
    off: np.ndarray
    shape: str
    hx: float
    hy: float
    corner: float
    dirs: tuple[tuple[int, int], ...]
    area: float
    cell_area: float
    hex: bool
    row: bool

    def __post_init__(self) -> None:
        #: The shorter lattice vector (metres): the period a hole's neighbours lie at.
        self.pitch_min = float(min(np.hypot(*self.b[:, 0]), np.hypot(*self.b[:, 1])))

    def one_node_ok(self, margin_m: float) -> bool:
        """Whether a hole (with ``margin_m``: jitter, a pixel) lies inside its node's
        Voronoi cell, so the nearest node is the only candidate."""
        if self.hex:
            return max(self.hx, self.hy) + margin_m < 0.5 * self.pitch_min
        return (
            self.hx + margin_m < 0.5 * float(np.hypot(*self.b[:, 0]))
            and self.hy + margin_m < 0.5 * float(np.hypot(*self.b[:, 1]))
        )

    def perimeter(self, asp: float = 1.0) -> float:
        """The hole's perimeter (metres; a round hole of aspect ``asp`` an ellipse of its
        area)."""
        if self.shape == "square":
            c = self.corner
            return 4.0 * (self.hx + self.hy) - (8.0 - 2.0 * math.pi) * c
        if self.shape == "round":
            q = math.sqrt(asp)
            return _ellipse_perimeter(self.hx * q, self.hy / q)
        return _ellipse_perimeter(self.hx, self.hy)


def _ellipse_perimeter(a: Any, b: Any) -> Any:
    """Ramanujan's approximation (exact for a circle, within 0.04 % to aspect 5)."""
    return math.pi * (3.0 * (a + b) - np.sqrt((3.0 * a + b) * (a + 3.0 * b)))


def _shape_area(shape: str, hx: float, hy: float, corner: float) -> float:
    if shape == "square":
        return 4.0 * hx * hy - (4.0 - math.pi) * corner * corner
    return math.pi * hx * hy


def _elements(sf: SupportFilm) -> list[_Element]:
    out = []
    k_s = sf.lattice_scale * _UM
    if sf.lattice == "rows":
        period = sf.row_period_um * k_s
        for k, (shape, d, length, pitch, y, x) in enumerate(sf.rows):
            b = np.array([[pitch * k_s, 0.0], [0.0, period]])
            hx = max(length, d) * k_s / 2 if shape == "ellipse" else d * k_s / 2
            hy = d * k_s / 2
            corner = sf.hole_corner * d * k_s if shape == "square" else 0.0
            out.append(
                _Element(
                    k, b, np.linalg.inv(b), np.array([x * k_s, y * k_s]), shape, hx, hy, corner,
                    ((1, 0),), _shape_area(shape, hx, hy, corner), abs(np.linalg.det(b)),
                    False, True,
                )
            )  # fmt: skip
        return out
    a = (sf.hole_diameter_um + sf.hole_spacing_um) * k_s
    d = sf.hole_diameter_um * k_s
    if sf.lattice == "hex":
        b = np.array([[a, 0.5 * a], [0.0, 0.5 * math.sqrt(3.0) * a]])
        dirs: tuple[tuple[int, int], ...] = ((1, 0), (0, 1), (1, -1))
    else:
        b = np.array([[a, 0.0], [0.0, a]])
        dirs = ((1, 0), (0, 1))
    shape = sf.hole_shape
    hx = max(sf.hole_length_um * k_s, d) / 2 if shape == "ellipse" else d / 2
    hy = d / 2
    corner = sf.hole_corner * d if shape == "square" else 0.0
    out.append(
        _Element(
            0, b, np.linalg.inv(b), np.zeros(2), shape, hx, hy, corner, dirs,
            _shape_area(shape, hx, hy, corner), abs(np.linalg.det(b)), sf.lattice == "hex", False,
        )
    )  # fmt: skip
    return out


@dataclass
class _LatticeStats:
    """One sub-lattice's mean open area per cell, measured on hashed draws: ``hole`` the
    holes' (their scatter and the room a jittered hole keeps included, closed or not;
    ``_STAT_NODES`` of the world's own nodes), ``bridge`` the merged pairs' bridges,
    ``broken`` the area of broken film (holes inside it included; ``broken_own`` the open
    holes of its own lattice under it), ``big`` the big holes'
    area and ``taken`` the share of hole area big holes take (``_big_stats``: a large patch
    of the lattice's draws, the very rules ``_nodes`` applies); ``own`` the open holes'
    area (closed and taken ones out), ``rim`` the open area's rim band (``hole_rim_um``),
    and ``open`` everything open, as the Fourier regime draws it (set by the plan: broken
    film round a node of one row of a rows lattice also opens the other rows' film)."""

    hole: float
    bridge: float
    broken: float
    big: float = 0.0
    taken: float = 0.0
    own: float = 0.0
    rim: float = 0.0
    open: float = 0.0
    #: The open holes of its own lattice broken film covers, per cell.
    broken_own: float = 0.0


#: Nodes a sub-lattice's mean hole area is measured on (the world's own draws).
_STAT_NODES = 1024
#: ... and the broken film round this many of them (its area and the holes under it).
_STAT_BROKEN = 256
#: Big holes' statistics: measured on this many nodes a side (plus the reach of big holes),
#: once per lattice shape (they do not depend on the world's seed or the lattice's scale).
_BIG_STAT_SIDE = 384
#: The product fields big holes' statistics depend on (their cache key; scale-free).
_BIG_KEY_FIELDS = (
    "lattice", "hole_shape", "hole_diameter_um", "hole_length_um", "hole_spacing_um", "rows",
    "row_period_um", "hole_diameter_cv", "hole_jitter", "hole_aspect", "hole_corner",
    "big_fraction", "big_size",
)  # fmt: skip


class _StatWorld:
    """The world a plan for statistics belongs to: a fixed seed and the films world's tag,
    so the statistics (cached per process) are the same whatever a scene's tags are."""

    seed = 0x5EED
    tag = "films_on_grid"


def _lattice_stats(plan: _Plan, e: _Element) -> _LatticeStats:
    """The mean open area of sub-lattice ``e`` per cell, from the node draws themselves
    (so a scatter capped by the room a jittered hole has, as the irregular holey carbon's,
    keeps its true mean): the holes, per merged node its bridge (a rectangle 2 w wide from
    centre to centre, less the two half holes inside it) and per broken node its film (the
    mean hexagon; the plan takes off the holes it already held); big holes from
    ``_big_stats``."""
    sf = plan.film
    n = _STAT_NODES
    z = np.full(n, -99, dtype=np.int64)  # a square no view meets: a fresh, fixed sample
    k = np.arange(n, dtype=np.int64)
    fac, *_ = _node_draws(plan, e, z, z, k % 64, k // 64)
    hole = e.area * float(np.mean(fac * fac)) / e.cell_area
    keep = 1.0 - sf.closed_fraction
    bridge = broken = 0.0
    if sf.merged_fraction > 0.0:
        dist = float(np.mean([np.hypot(*(e.b @ np.array(d, dtype=float))) for d in e.dirs]))
        f2 = np.roll(fac, 1)
        w = min(e.hx, e.hy) * np.minimum(fac, f2)
        extra = np.maximum(2.0 * w * dist - 0.5 * e.area * (fac * fac + f2 * f2), 0.0)
        rate = sf.merged_fraction * keep * (1.0 - sf.broken_fraction)
        bridge = rate * float(np.mean(extra)) / e.cell_area
    broken_own = 0.0
    if sf.broken_fraction > 0.0:
        nb = _STAT_BROKEN
        kb = k[:nb]
        iu, iv = kb % 64, kb // 64
        draws = _node_draws(plan, e, z[:nb], z[:nb], iu, iv)
        nd = _point_nodes(iu, iv, draws)
        v, rad = _broken_polys(plan, e, nd, kb, np.zeros(nb), np.zeros(nb))
        broken = sf.broken_fraction * float(np.mean(np.abs(_shoelace(v)))) / e.cell_area
        # the open holes of its own lattice it covers (its own hole among them)
        span = math.ceil(float(rad.max()) / e.pitch_min) + 1
        da, db = np.meshgrid(np.arange(-span, span + 1), np.arange(-span, span + 1))
        da, db = da.ravel()[None, :], db.ravel()[None, :]
        ju, jv = iu[:, None] + da, iv[:, None] + db
        zz = np.full(ju.size, -99, dtype=np.int64)
        d = [a.reshape(ju.shape) for a in _node_draws(plan, e, zz, zz, ju.ravel(), jv.ravel())]
        cx = e.b[0, 0] * da + e.b[0, 1] * db + d[1] - draws[1][:, None]
        cy = e.b[1, 0] * da + e.b[1, 1] * db + d[2] - draws[2][:, None]
        over = _open_overlap(e, v, cx, cy, d[0], ~d[3])
        broken_own = sf.broken_fraction * float(np.mean(over)) / e.cell_area
    big = taken = rad_node = n_node = 0.0
    if sf.big_fraction > 0.0:
        key = tuple(getattr(sf, f) for f in _BIG_KEY_FIELDS)
        big, taken, rad_node, n_node = _big_stats(key, e.k)
        # a broken node is no candidate (the patch has no broken film)
        big, taken, rad_node, n_node = (v * (1.0 - sf.broken_fraction)
                                        for v in (big, taken, rad_node, n_node))  # fmt: skip
    own = hole * keep * (1.0 - taken)
    rim = 0.0
    if sf.hole_rim_um > 0.0 and sf.hole_rim_factor != 1.0:
        # the band round every open hole (a convex outline grown by w adds P w + pi w^2)
        w = sf.hole_rim_um * _UM
        asp = 0.5 * (sf.hole_aspect[0] + sf.hole_aspect[1])
        per = e.perimeter(asp) * float(np.mean(fac))
        rim = keep * (1.0 - taken) * (per * w + math.pi * w * w) / e.cell_area
        # ... and round every big hole (radius in periods per node, holes per node)
        rim += (2.0 * math.pi * rad_node * e.pitch_min * w + n_node * math.pi * w * w) / (
            e.cell_area
        )
    return _LatticeStats(hole, bridge, broken, big, taken, own, rim, broken_own=broken_own)


@lru_cache(maxsize=256)
def _big_stats(key: tuple, k: int) -> tuple[float, float, float, float]:
    """(big holes' area per cell, the share of hole area they take, their radii summed per
    node in periods, their number per node) of sub-lattice ``k`` of a lattice shape: big
    holes opened and holes taken by ``_nodes``'s own rules over a patch of
    ``_BIG_STAT_SIDE`` nodes a side (a fixed seed, with the reach of a big hole round it),
    so the mean is the rules' and not an approximation of them; scale-free."""
    sf = SupportFilm(**dict(zip(_BIG_KEY_FIELDS, key, strict=True)), name="stats")
    plan = _Plan(_StatWorld(), sf, stats=False)
    e = plan.elements[k]
    grow = 1.0 + sf.hole_diameter_cv * math.sqrt(3.0)
    reach = 2.0 * _big_reach(plan, e) + 2.0 * max(e.hx, e.hy) * grow * math.sqrt(sf.hole_aspect[1])
    m = math.ceil(reach / e.pitch_min) + 2
    side = _BIG_STAT_SIDE
    one = np.ones(1)
    z = np.zeros(1, np.int64)
    fr = _Frames(one, 0.0 * one, 0.0 * one, 0.0 * one, z, z, z, np.zeros((1, 4)), None)
    lo = -(side // 2) - m
    nd = _nodes(plan, e, fr, 0, ranges=(lo, lo, side + 2 * m, side + 2 * m))
    inner = (nd.iu >= -(side // 2)) & (nd.iu < side - side // 2)
    inner &= (nd.iv >= -(side // 2)) & (nd.iv < side - side // 2)
    area = e.area * nd.fac * nd.fac
    gone = nd.gone if nd.gone is not None else np.zeros(nd.iu.size, dtype=bool)
    taken = float(area[inner & gone].sum() / area[inner].sum())
    kb = np.flatnonzero(inner & nd.big)
    big = rad_node = 0.0
    if kb.size:
        lx, ly = _node_centres(fr, e, nd)
        _, rad = _big_polys(plan, e, nd, kb, lx, ly)
        big = float(np.sum(math.pi * rad * rad)) / (side * side * e.cell_area)
        rad_node = float(np.sum(rad)) / e.pitch_min / (side * side)
    return big, taken, rad_node, kb.size / (side * side)


class _Plan:
    """A world's support film: the product (its priors drawn) and what the world draws of
    it once, hashed under the world's seed and tag (``world.seed``, ``world.tag``)."""

    def __init__(self, world: Any, sf: SupportFilm, stats: bool = True) -> None:
        self.film = sf
        self.key = hash_key(world.seed, world.tag, "support_film")
        u = uniform_cols(hash_ints(self.key, 1), 6)[0]
        lo, hi = sf.thickness_nm
        self.thickness_nm = float(lo + (hi - lo) * u[0])
        self.elements = _elements(sf) if sf.base == "lattice" else []
        sym = 60.0 if sf.lattice == "hex" else 180.0 if sf.lattice == "rows" else 90.0
        ang = sf.lattice_angle_deg if sf.lattice_angle_deg is not None else u[1] * sym
        self.angle = math.radians(float(ang))
        self.per_square = sf.square_angle_deg > 0.0 or sf.square_offset > 0.0
        # hashed keys of the parts (one per purpose, so a part's draws never move another's)
        self.k_node = [hash_key(self.key, "node", e.k) for e in self.elements]
        self.k_broken = hash_key(self.key, "broken")
        self.k_big = hash_key(self.key, "big")
        #: Per sub-lattice, node hash -> whether that big-hole candidate opens.
        self.big_cache: dict[int, dict[int, bool]] = {}
        #: Per sub-lattice, the mean open area per cell (``_LatticeStats``).
        self.stats: list[_LatticeStats] = []
        self.open_fraction = 0.0
        self.rim_fraction = 0.0
        self.origin = (0.0, 0.0)
        if self.elements:
            b0 = self.elements[0].b
            q = b0 @ np.array([u[2], u[3]])
            c, s = math.cos(self.angle), math.sin(self.angle)
            self.origin = (c * q[0] - s * q[1], s * q[0] + c * q[1])
        if self.elements and stats:
            self.stats = [_lattice_stats(self, e) for e in self.elements]
            own = sum(st.own for st in self.stats)
            for st in self.stats:
                # broken film opens its area less the open holes under it: its own lattice's
                # counted, the other rows' (a rows lattice) as their mean
                excess = st.broken - st.broken_own - st.broken * (own - st.own)
                st.open = min(st.own + st.bridge + max(excess, 0.0) + st.big, 1.0)
            self.open_fraction = sum(st.open for st in self.stats)
            self.rim_fraction = min(sum(st.rim for st in self.stats), 1.0 - self.open_fraction)
        self.k_square = hash_key(self.key, "square")
        self.k_overlay = hash_key(self.key, "overlay")
        self.net: nets.Net | None = None
        self.foam: tuple[float, float, float, float, float] | None = None
        self.voids: nets.Net | None = None
        spec = getattr(world, "spec", None)
        if sf.base == "lacey":
            cell = sf.lacey_cell_um if sf.lacey_cell_um is not None else spec.lacey_cell_um
            strand = sf.lacey_strand_nm if sf.lacey_strand_nm is not None else spec.lacey_strand_nm
            brk = (sf.lacey_break_fraction if sf.lacey_break_fraction is not None
                   else spec.lacey_break_fraction)  # fmt: skip
            seed = int(hash_key(self.key, "lacey") & 0x7FFFFFFF)
            if sf.lacey_strand_frac is not None:
                w_lo, w_hi = (f * cell * _UM * sf.lacey_strand_scale for f in sf.lacey_strand_frac)
            else:
                w_lo, w_hi = (v * _NM * sf.lacey_strand_scale for v in strand)
            self.net = nets.Net(seed, cell * _UM, w_lo, w_hi, 1.0 - brk, sf.lacey_filled_fraction)
            if sf.lacey_big_um > 0.0 and sf.lacey_big_fraction > 0.0:
                # (spacing, share open, diameter lo, hi as shares of the spacing, rim width)
                self.foam = (sf.lacey_big_um * _UM, sf.lacey_big_fraction, *sf.lacey_big_size,
                             math.sqrt(w_lo * w_hi))  # fmt: skip
                self.k_foam = hash_key(self.key, "foam")
        if sf.base == "continuous" and sf.grain_nm > 0.0:
            seed = int(hash_key(self.key, "grain") & 0x7FFFFFFF)
            lo_v, hi_v = sf.void_nm
            self.voids = nets.Net(seed, sf.grain_nm * _NM, lo_v * _NM, hi_v * _NM,
                                  sf.void_fraction, 0.0)  # fmt: skip
        if sf.overlay != "none":
            self._overlay_means(sf)

    def _overlay_means(self, sf: SupportFilm) -> None:
        """Per size band (``_bands``) of the gaps, patches and pores: rate and mean area
        (hexagons of the drawn sizes, fixed hashed draws), so the gaps' rate gives the
        coverage and an undrawn band its mean."""
        n = 1024
        u = uniform_cols(hash_ints(0x5F11, np.arange(n)), 9)
        z = np.zeros(n)
        rough = sf.overlay_roughness

        def hex_area(lo: float, hi: float) -> float:
            r = log_uniform(u[:, 0], lo, hi) * _UM / 2
            radii = r[:, None] * (1.0 - rough + rough * u[:, 2:8])
            v = _hexagons(z, z, u[:, 1] * math.pi / 3, radii)
            return float(np.mean(np.abs(_shoelace(v))))

        self.gap_bands = [(lo, hi, share, hex_area(lo, hi)) for lo, hi, share in
                          _bands(*sf.overlay_gap_um)]  # fmt: skip
        self.gap_area = sum(share * a for _, _, share, a in self.gap_bands)
        # Boolean gaps leave exp(-lam <A>) covered
        self.gap_rate = -math.log(sf.overlay_coverage) / self.gap_area
        self.patch_bands = [(lo, hi, share, hex_area(lo, hi)) for lo, hi, share in
                            _bands(*sf.overlay_patch_um)]  # fmt: skip
        lo, hi = (float(x) for x in sf.overlay_patch_layers)
        self.patch_mean_layers = 0.5 * (lo + hi)


def _bands(lo: float, hi: float) -> list[tuple[float, float, float]]:
    """Octave bands of a log-uniform size range: (lo, hi, share of the features)."""
    if hi <= lo * (1.0 + 1e-9):
        return [(lo, hi, 1.0)]
    edges = [lo]
    while edges[-1] * 2.0 < hi * (1.0 - 1e-9):
        edges.append(edges[-1] * 2.0)
    edges.append(hi)
    tot = math.log(hi / lo)
    return [(a, b, math.log(b / a) / tot) for a, b in itertools.pairwise(edges)]


def init_world(world: Any) -> _Plan | None:
    """The world's plan, or None without a product: the product's priors drawn from the
    world's seed under its tag; sets the support's phase, class and thickness on the world."""
    sf = world.spec.support_film
    if sf is None:
        return None
    sf = sf.resolve(hash_key(world.seed, world.tag, "support_film", "priors"))
    plan = _Plan(world, sf)
    world.support_phase = sf.material
    world.support_cls = SUPPORT_CLASS[sf.material]
    world.support_nm = plan.thickness_nm
    return plan


def extra_phases(world: Any) -> list[str]:
    """Phases the product adds to the world's (an overlay's)."""
    plan = world.sf_plan
    if plan is None or plan.film.overlay == "none":
        return []
    return [_OVERLAY_PHASE[plan.film.overlay], "hydrocarbon"]


# ---------------------------------------------------------------------------------------------
# lattice frames: one continuous film, or one lattice per square
# ---------------------------------------------------------------------------------------------


@dataclass
class _Frames:
    """Lattice frames of a view: rotation (c, s) and origin (ox, oy) per frame, the
    square indices hashed into a node's draws (0, 0 for one continuous film) and its
    square's instance id (0: the square under each hole), and each pixel's frame
    (``idx``; None: every pixel in frame 0)."""

    c: np.ndarray
    s: np.ndarray
    ox: np.ndarray
    oy: np.ndarray
    si: np.ndarray
    sj: np.ndarray
    sq: np.ndarray
    box: np.ndarray
    idx: np.ndarray | None


def _square_frames(
    plan: _Plan, carrier: Any, i: np.ndarray, j: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-square lattice frames (c, s, ox, oy) of squares (i, j): each square's lattice is
    the continuous film's, turned about the square's centre and shifted (hashed)."""
    sf = plan.film
    u = uniform_cols(hash_ints(plan.k_square, i, j), 3)
    th = plan.angle + math.radians(sf.square_angle_deg) * (2.0 * u[:, 0] - 1.0)
    x0, y0, x1, y1 = carrier.open_box(i, j)
    cx, cy = 0.5 * (np.asarray(x0) + x1), 0.5 * (np.asarray(y0) + y1)
    c0, s0 = math.cos(plan.angle), math.sin(plan.angle)
    # the continuous film's origin seen from the square's centre, in its lattice frame
    dx, dy = plan.origin[0] - cx, plan.origin[1] - cy
    qx, qy = c0 * dx + s0 * dy, -s0 * dx + c0 * dy
    b0 = plan.elements[0].b
    du = sf.square_offset * (2.0 * u[:, 1] - 1.0)
    dv = sf.square_offset * (2.0 * u[:, 2] - 1.0)
    qx = qx + b0[0, 0] * du + b0[0, 1] * dv
    qy = qy + b0[1, 0] * du + b0[1, 1] * dv
    c, s = np.cos(th), np.sin(th)
    return c, s, cx + c * qx - s * qy, cy + s * qx + c * qy


def _frames(r: Any, plan: _Plan, margin_m: float) -> _Frames:
    b = r.g.world_bounds(margin_m)
    if not plan.per_square:
        one = np.ones(1)
        return _Frames(
            one * math.cos(plan.angle),
            one * math.sin(plan.angle),
            one * plan.origin[0],
            one * plan.origin[1],
            np.zeros(1, np.int64),
            np.zeros(1, np.int64),
            np.zeros(1, np.int64),
            np.array([b]),
            None,
        )
    st = r.st
    carrier = r.w._carrier
    c, s, ox, oy = _square_frames(plan, carrier, st.i, st.j)
    fx0, fy0, fx1, fy1 = (np.asarray(v, dtype=np.float64) for v in carrier.full_box(st.i, st.j))
    # a square's lattice is drawn inside its own cell only, but a node within the reach of
    # a defect beyond the cell (its own lattice's) may open film inside it (``in_holes``
    # asks every node of the point's lattice): the cell grown by the margin, cut to the view
    lo_x = np.maximum(fx0 - margin_m, b[0])
    lo_y = np.maximum(fy0 - margin_m, b[1])
    box = np.stack(
        [lo_x, lo_y, np.minimum(fx1 + margin_m, b[2]), np.minimum(fy1 + margin_m, b[3])], axis=1
    )
    return _Frames(c, s, ox, oy, st.i, st.j, r.sq_id, box, r.cell_px.ravel())


def _xi(r: Any, fr: _Frames) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lattice-frame coordinates (metres, before the basis) of every pixel centre, and
    which pixels have a frame."""
    x = r.X.ravel()
    y = r.Y.ravel()
    if fr.idx is None:
        c, s, ox, oy = fr.c[0], fr.s[0], fr.ox[0], fr.oy[0]
        dx, dy = x - ox, y - oy
        return c * dx + s * dy, -s * dx + c * dy, np.ones(x.size, dtype=bool)
    ok = fr.idx >= 0
    k = np.where(ok, fr.idx, 0)
    c, s = fr.c[k], fr.s[k]
    dx, dy = x - fr.ox[k], y - fr.oy[k]
    return c * dx + s * dy, -s * dx + c * dy, ok


@dataclass
class _Nodes:
    """The nodes of one sub-lattice a view needs, per frame: index ranges, the table's
    offsets, and per node its draws (lattice frame metres for the jitter)."""

    iu0: np.ndarray
    iv0: np.ndarray
    nu: np.ndarray
    nv: np.ndarray
    base: np.ndarray
    frame: np.ndarray
    iu: np.ndarray
    iv: np.ndarray
    fac: np.ndarray
    jx: np.ndarray
    jy: np.ndarray
    closed: np.ndarray
    merged: np.ndarray
    mdir: np.ndarray
    broken: np.ndarray
    h: np.ndarray
    ang: np.ndarray
    asp: np.ndarray
    big: np.ndarray
    #: Nodes whose hole a big hole nearby took (film there; None: no big holes).
    gone: np.ndarray | None = None

    def index(self, f: Any, iu: np.ndarray, iv: np.ndarray) -> np.ndarray:
        """Table index of nodes (iu, iv) of frames f, or -1 outside the table; ``f`` may also
        be the frames' (iu0, iv0, nu, nv, base) gathered once (``frame_params``)."""
        iu0, iv0, nu, nv, base = f if isinstance(f, tuple) else self.frame_params(f)
        a = iu - iu0
        b = iv - iv0
        ok = (a >= 0) & (a < nu) & (b >= 0) & (b < nv)
        return np.where(ok, base + a * nv + b, -1)

    def frame_params(self, f: Any) -> tuple[Any, ...]:
        """The table's (iu0, iv0, nu, nv, base) of frames f."""
        return self.iu0[f], self.iv0[f], self.nu[f], self.nv[f], self.base[f]


def _node_draws(
    plan: _Plan, e: _Element, si: np.ndarray, sj: np.ndarray, iu: np.ndarray, iv: np.ndarray
) -> tuple[np.ndarray, ...]:
    """Every node's hashed draws: (size factor, jitter x, jitter y (m), closed, merged,
    merge direction, broken, hash, orientation (rad), aspect, a big-hole candidate). A
    round hole is an ellipse of its own area at its own orientation when ``hole_aspect``
    exceeds 1, and kept inside its node's Voronoi cell (half a period from the node, less
    its jitter), so holes never overlap however large the scatter and jitter."""
    sf = plan.film
    h = hash_ints(plan.k_node[e.k], si, sj, iu, iv)
    u = uniform_cols(h, 9)
    fac = np.maximum(1.0 + sf.hole_diameter_cv * math.sqrt(3.0) * (2.0 * u[:, 0] - 1.0), 0.2)
    jit = sf.hole_jitter * e.pitch_min
    jx = jit * (2.0 * u[:, 1] - 1.0)
    jy = jit * (2.0 * u[:, 2] - 1.0)
    closed = u[:, 3] < sf.closed_fraction
    merged = (u[:, 4] < sf.merged_fraction) & ~closed
    mdir = np.minimum((u[:, 5] * len(e.dirs)).astype(np.int64), len(e.dirs) - 1)
    broken = u[:, 6] < sf.broken_fraction
    ang = u[:, 7] * math.pi
    lo, hi = sf.hole_aspect
    asp = lo + (hi - lo) * u[:, 8]
    # a candidate big hole (``_big_wins`` decides whether it opens) is never a merged pair
    big = (_big_u(h) < sf.big_fraction) & ~broken
    merged &= ~big
    if e.shape == "round":
        room = 0.97 * (0.5 * e.pitch_min - np.hypot(jx, jy))
        fac = np.minimum(fac, room / (e.hx * np.sqrt(asp)))
    return fac, jx, jy, closed, merged, mdir, broken, h, ang, asp, big


def _nodes(
    plan: _Plan, e: _Element, fr: _Frames, margin_nodes: int, ranges: tuple | None = None
) -> _Nodes:
    """The node table of sub-lattice ``e`` over each frame's box (plus ``margin_nodes``), or
    over the index ``ranges`` (iu0, iv0, nu, nv) of one frame."""
    nf = fr.c.size
    if ranges is not None:
        iu0, iv0, nu, nv = (np.full(1, v, dtype=np.int64) for v in ranges)
    else:
        box = np.asarray(fr.box, dtype=np.float64).reshape(nf, 4)
        ok = (box[:, 2] > box[:, 0]) & (box[:, 3] > box[:, 1])
        # every frame's box corners in its lattice's coordinates, all frames at once
        cx = box[:, [0, 2, 0, 2]] - fr.ox[:, None]
        cy = box[:, [1, 1, 3, 3]] - fr.oy[:, None]
        xi = fr.c[:, None] * cx + fr.s[:, None] * cy - e.off[0]
        yi = -fr.s[:, None] * cx + fr.c[:, None] * cy - e.off[1]
        u = e.binv[0, 0] * xi + e.binv[0, 1] * yi
        v = e.binv[1, 0] * xi + e.binv[1, 1] * yi
        iu0 = np.where(ok, np.floor(u.min(axis=1)).astype(np.int64) - 1 - margin_nodes, 0)
        iv0 = np.where(ok, np.floor(v.min(axis=1)).astype(np.int64) - 1 - margin_nodes, 0)
        nu = np.where(ok, np.ceil(u.max(axis=1)).astype(np.int64) + 2 + margin_nodes - iu0, 0)
        nv = np.where(ok, np.ceil(v.max(axis=1)).astype(np.int64) + 2 + margin_nodes - iv0, 0)
    size = nu * nv
    base = np.concatenate([[0], np.cumsum(size)[:-1]]).astype(np.int64)
    tot = int(size.sum())
    frame = np.repeat(np.arange(nf), size)
    loc = np.arange(tot) - np.repeat(base, size)
    iu = iu0[frame] + loc // np.maximum(nv[frame], 1)
    iv = iv0[frame] + loc % np.maximum(nv[frame], 1)
    draws = _node_draws(plan, e, fr.si[frame], fr.sj[frame], iu, iv)
    nd = _Nodes(iu0, iv0, nu, nv, base, frame, iu, iv, *draws)
    if plan.film.big_fraction > 0.0 and np.any(nd.big):
        lx, ly = _node_centres(fr, e, nd)
        kb = np.flatnonzero(nd.big)
        _, rad = _big_polys(plan, e, nd, kb, lx, ly)
        f = nd.frame[kb]
        wins = _big_wins(plan, e, fr.si[f], fr.sj[f], nd.iu[kb], nd.iv[kb], lx[kb], ly[kb], rad,
                         nd.h[kb])  # fmt: skip
        nd.big[kb[~wins]] = False
        kb = kb[wins]
        nd.gone = np.zeros(iu.size, dtype=bool)
        if kb.size:
            c, near = _taken(plan, e, nd, kb, lx, ly)
            nd.gone[c[near]] = True
    return nd


def _offsets(e: _Element, reach: float, centre: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Lattice offsets (a, b) whose node lies within ``reach`` (metres) of a node: the
    window a neighbourhood scan visits (``centre``: (0, 0) included)."""
    span = math.ceil(reach / (0.5 * e.pitch_min)) + 1
    a, b = np.meshgrid(np.arange(-span, span + 1), np.arange(-span, span + 1))
    a, b = a.ravel(), b.ravel()
    d = np.hypot(e.b[0, 0] * a + e.b[0, 1] * b, e.b[1, 0] * a + e.b[1, 1] * b)
    keep = d <= reach
    if not centre:
        keep &= (a != 0) | (b != 0)
    return a[keep].astype(np.int64), b[keep].astype(np.int64)


def _big_reach(plan: _Plan, e: _Element) -> float:
    """The largest radius a big hole of sub-lattice ``e`` can have (metres)."""
    sf = plan.film
    grow = 1.0 + sf.hole_diameter_cv * math.sqrt(3.0)
    return max(0.5 * sf.big_size[1] * e.pitch_min, 1.05 * max(e.hx, e.hy) * grow)


def _big_wins(
    plan: _Plan,
    e: _Element,
    si: np.ndarray,
    sj: np.ndarray,
    iu: np.ndarray,
    iv: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    rad: np.ndarray,
    h: np.ndarray,
) -> np.ndarray:
    """Which candidate big holes (nodes (iu, iv) of squares (si, sj), hashes ``h``, centred
    at (bx, by) with radii ``rad``) open: none that a stronger candidate (a smaller hash
    uniform) would overlap does -- Matern's second hard core, decided by the two alone, so
    every view and every point agrees. A pure function of the world, kept per plan."""
    sf = plan.film
    out = np.ones(iu.shape, dtype=bool)
    if iu.size == 0:
        return out
    cache = plan.big_cache.setdefault(e.k, {})
    keys = h.tolist()
    known = np.array([k in cache for k in keys], dtype=bool)
    todo = np.flatnonzero(~known)
    for q in np.flatnonzero(known).tolist():
        out[q] = cache[keys[q]]
    if todo.size == 0:
        return out
    u = _big_u(h[todo])
    jit = 2.0 * math.sqrt(2.0) * sf.hole_jitter * e.pitch_min
    oa, ob = _offsets(e, float(rad[todo].max()) + _big_reach(plan, e) + jit, centre=False)
    ju = iu[todo][:, None] + oa[None, :]
    jv = iv[todo][:, None] + ob[None, :]
    hh = hash_ints(plan.k_node[e.k], si[todo][:, None], sj[todo][:, None], ju, jv)
    uj = _big_u(hh)
    kk, mm = np.nonzero((uj < sf.big_fraction) & (uj < u[:, None]))
    ok = _uniform_col(hh[kk, mm], 6) >= sf.broken_fraction  # a broken node is no candidate
    kk, mm = kk[ok], mm[ok]
    win = np.ones(todo.size, dtype=bool)
    if kk.size:
        siq, sjq = si[todo][kk], sj[todo][kk]
        juq, jvq = ju[kk, mm], jv[kk, mm]
        d = _node_draws(plan, e, siq, sjq, juq, jvq)
        cx = e.b[0, 0] * juq + e.b[0, 1] * jvq + e.off[0] + d[1]
        cy = e.b[1, 0] * juq + e.b[1, 1] * jvq + e.off[1] + d[2]
        _, rj = _big_polys(plan, e, _point_nodes(juq, jvq, d), np.arange(kk.size), cx, cy)
        bxq, byq, rq = bx[todo][kk], by[todo][kk], rad[todo][kk]
        lose = np.hypot(bxq - cx, byq - cy) < rq + rj
        win[kk[lose]] = False
    out[todo] = win
    if len(cache) > _BIG_CACHE:
        cache.clear()
    for q, w in zip(todo.tolist(), win.tolist(), strict=True):
        cache[keys[q]] = w
    return out


def _extent(e: _Element, fac: np.ndarray, asp: np.ndarray) -> np.ndarray:
    """How far a hole reaches from its centre (metres): its longest half axis."""
    if e.shape == "round":
        return e.hx * fac * np.sqrt(asp)
    if e.shape == "square":
        return math.hypot(e.hx, e.hy) * fac
    return max(e.hx, e.hy) * fac


def _taken(
    plan: _Plan, e: _Element, nd: _Nodes, kb: np.ndarray, lx: np.ndarray, ly: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The table nodes round big nodes ``kb`` whose holes the big holes take (any part of
    the hole within the big disc: the film keeps a rim round it, as a foam does): the
    candidates (kb.size, window) and which of them are taken. ``in_holes`` applies the
    same rule to points."""
    _, rad = _big_polys(plan, e, nd, kb, lx, ly)
    grow = 1.0 + plan.film.hole_diameter_cv * math.sqrt(3.0)
    reach = float(rad.max()) + float(np.max(_extent(e, np.array([grow]),
                                                    np.array([plan.film.hole_aspect[1]]))))
    span = math.ceil(reach / e.pitch_min) + 1
    da, db = np.meshgrid(np.arange(-span, span + 1), np.arange(-span, span + 1))
    da, db = da.ravel(), db.ravel()
    cand = nd.index(nd.frame[kb][:, None], nd.iu[kb][:, None] + da, nd.iv[kb][:, None] + db)
    ok = cand >= 0
    c = np.where(ok, cand, 0)
    d = np.hypot(lx[c] - lx[kb][:, None], ly[c] - ly[kb][:, None])
    near = ok & (d < rad[:, None] + _extent(e, nd.fac[c], nd.asp[c]))
    return c, near


def _node_world(fr: _Frames, e: _Element, f: np.ndarray, lx: np.ndarray, ly: np.ndarray) -> tuple:
    """World coordinates of lattice-frame points (lx, ly) (metres) of frames f."""
    c, s = fr.c[f], fr.s[f]
    return fr.ox[f] + c * lx - s * ly, fr.oy[f] + s * lx + c * ly


def _node_centres(fr: _Frames, e: _Element, nd: _Nodes) -> tuple[np.ndarray, np.ndarray]:
    """Lattice-frame centres (metres) of every table node, jitter included."""
    lx = e.b[0, 0] * nd.iu + e.b[0, 1] * nd.iv + e.off[0] + nd.jx
    ly = e.b[1, 0] * nd.iu + e.b[1, 1] * nd.iv + e.off[1] + nd.jy
    return lx, ly


# ---------------------------------------------------------------------------------------------
# hole shapes: signed distances and outlines
# ---------------------------------------------------------------------------------------------


def _ellipse_sdf(dx: Any, dy: Any, ax: Any, by: Any) -> Any:
    """The k0 (k0 - 1) / k1 approximation of an axis-aligned ellipse's signed distance:
    exact on the axes and near the rim."""
    k0 = np.sqrt((dx / ax) ** 2 + (dy / by) ** 2)
    k1 = np.sqrt((dx / (ax * ax)) ** 2 + (dy / (by * by)) ** 2)
    return np.where(k1 > 0.0, k0 * (k0 - 1.0) / np.maximum(k1, 1e-30), -np.minimum(ax, by))


#: A one-pixel ramp clip(0.5 - d) across a convex outline adds this area (pixels^2) whatever
#: the outline: (A + P t + pi t^2) integrated against the ramp gives A + pi / 12.
_RAMP_EXCESS = math.pi / 12.0


def _sdf(
    e: _Element,
    dx: np.ndarray,
    dy: np.ndarray,
    fac: Any,
    p: float,
    ramp: bool = True,
    ang: np.ndarray | None = None,
    asp: np.ndarray | None = None,
) -> np.ndarray:
    """Signed distance (pixels; < 0 inside) from lattice-frame offsets (dx, dy) in pixels to
    a hole of sub-lattice ``e`` scaled by ``fac``; with ``ramp``, the outline is moved in by
    ``pi / 12`` over its perimeter (a round hole's radius shrunk to keep pi r^2 exactly), so
    the one-pixel ramp keeps every hole's area. Given ``ang`` and ``asp``, a round hole is
    an ellipse of the same area, aspect ``asp``, turned by ``ang``."""
    if e.shape == "round":
        r = (e.hx / p) * fac
        if asp is not None:
            c, s = np.cos(ang), np.sin(ang)
            q = np.sqrt(asp)
            d = _ellipse_sdf(c * dx + s * dy, -s * dx + c * dy, r * q, r / q)
            if ramp:
                d = d + np.float32(_RAMP_EXCESS) / _ellipse_perimeter(r * q, r / q)
            return d
        if ramp:
            r = np.sqrt(np.maximum(r * r - np.float32(1.0 / 12.0), np.float32(0.0)))
        return np.sqrt(dx * dx + dy * dy) - r
    if e.shape == "square":
        rc = (e.corner / p) * fac
        hx = (e.hx / p) * fac
        hy = (e.hy / p) * fac
        qx = np.abs(dx) - (hx - rc)
        qy = np.abs(dy) - (hy - rc)
        out = np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2)
        out += np.minimum(np.maximum(qx, qy), 0.0)
        out -= rc
        if ramp:
            per = np.float32(4.0) * (hx + hy) - np.float32(8.0 - 2.0 * math.pi) * rc
            out = out + np.float32(_RAMP_EXCESS) / per
        return out
    ax, by = (e.hx / p) * fac, (e.hy / p) * fac
    d = _ellipse_sdf(dx, dy, ax, by)
    if ramp:
        d = d + np.float32(_RAMP_EXCESS) / _ellipse_perimeter(ax, by)
    return d


# ---------------------------------------------------------------------------------------------
# the lattice holes of one view
# ---------------------------------------------------------------------------------------------


@dataclass
class _Defect:
    """A merged pair's bridge (``cls`` "bridge": labelled with its pair's holes), broken
    film round a hole (``support_broken``) or a big hole: a polygon (world vertices).
    ``skip``: table indices of the holes it swallows; ``pair``: (first node, partner node or
    -1, partner's lattice indices) of a bridge; ``ek``: its sub-lattice; ``frame``: its
    lattice's frame (a per-square lattice opens film in its own square only); ``add``: in
    the counted regime (it opens the film part of its pixels there); ``rim``: a big hole's
    polygon grown by the film's rim (None: no rim)."""

    poly: np.ndarray
    cls: str
    iid: int
    parent: int
    attrs: dict
    skip: list
    ek: int
    pair: tuple[int, int, int, int] | None
    frame: int = 0
    add: bool = False
    rim: np.ndarray | None = None


def _square_scatter(r: Any, plan: _Plan) -> None:
    """The film's per-square thickness scatter is the product's (``square_thickness_cv``),
    not the generic support's (``support_thickness_cv``): the squares' factors are rescaled
    about 1."""
    cv = r.s.support_thickness_cv
    if cv <= 0.0 or not np.any(r.sup_factor):
        return
    k = plan.film.square_thickness_cv / cv
    ok = r.sup_factor > 0
    r.sup_factor = np.where(ok, 1.0 + (r.sup_factor - 1.0) * np.float32(k), r.sup_factor).astype(
        np.float32
    )


def lattice_holes(r: Any) -> None:
    """The lattice's holes in view (the films world's ``_support`` step for a lattice
    product): ``r.hole_cov`` (open), the thinner support of closed holes and the thicker
    one of hole rims in ``r.sup_factor``, hole and broken-film instances, and
    ``r.hole_meta``."""
    plan: _Plan = r.w.sf_plan
    sf = plan.film
    _square_scatter(r, plan)
    g = r.g
    p = r.p
    npix = r.npix
    hole = np.zeros(npix, dtype=np.float32)
    closed = np.zeros(npix, dtype=np.float32)
    rim_on = sf.hole_rim_um > 0.0 and sf.hole_rim_factor != 1.0
    rim = np.zeros(npix, dtype=np.float32) if rim_on else None
    rim_mean = 0.0
    resolved = 0
    labels: list[tuple] = []
    defects: list[_Defect] = []
    fov_area = g.fov_x_m * g.fov_y_m
    # how far a node's defect (broken film, a merged neighbour) reaches beyond its own hole
    pitch = max(e.pitch_min for e in plan.elements)
    reach = 0.0
    if sf.broken_fraction > 0.0:
        reach = 0.5 * sf.broken_size[1] * pitch / math.cos(math.pi / 6)
    if sf.merged_fraction > 0.0:
        reach = max(reach, pitch)
    if sf.big_fraction > 0.0:
        reach = max(reach, 0.55 * sf.big_size[1] * pitch + sf.hole_rim_um * _UM)
    fr = _frames(r, plan, reach + 2 * max(max(e.hx, e.hy) for e in plan.elements))
    xi = None
    series: np.ndarray | None = None
    for e in plan.elements:
        d_px = 2.0 * min(e.hx, e.hy) / p
        n_view = fov_area / e.cell_area
        if d_px >= _RESOLVED_PX:
            if xi is None and fr.idx is not None:
                xi = _xi(r, fr)
            # the frames' boxes already reach as far as a defect or a hole does
            nd = _nodes(plan, e, fr, 0)
            resolved = 1
            want = d_px >= _HOLE_LABEL_PX and n_view <= _MAX_HOLE_LABELS
            _resolved(r, plan, e, fr, nd, xi, hole, closed, rim, labels if want else None)
            defects += _defects(r, plan, e, fr, nd, counted=False)
        elif p <= _SPLAT_PITCH * e.pitch_min and n_view <= _MAX_SPLAT_NODES:
            nd = _nodes(plan, e, fr, 0)
            _splat(r, plan, e, fr, nd, hole, closed)
            defects += _defects(r, plan, e, fr, nd, counted=True)
            rim_mean += plan.stats[e.k].rim
        else:
            if xi is None and fr.idx is not None:
                xi = _xi(r, fr)
            s = _moire(r, plan, e, fr, closed, xi)
            series = s if series is None else series + s
            rim_mean += plan.stats[e.k].rim
    if series is not None:
        # the sub-lattices' series summed, then clipped once (a rows lattice's sparse rows
        # undershoot one by one where another row's holes lie)
        hole += (np.clip(series, 0.0, 1.0) * r.sup_ok).astype(np.float32)
    covers: list[tuple[np.ndarray, np.ndarray]] = []
    if defects:
        covers = r._cover([d.poly for d in defects])
        if fr.idx is not None:
            # a per-square lattice exists in its own square only: its defects open film there
            masked = []
            for (pix, cov), d in zip(covers, defects, strict=True):
                m = fr.idx[pix] == d.frame
                masked.append((pix[m], cov[m]))
            covers = masked
        for d, (pix, cov) in zip(defects, covers, strict=True):
            if not pix.size:
                continue
            if d.add and d.cls == "hole":
                # counted: a big hole and the holes it leaves are disjoint (it took the rest)
                hole[pix] += cov.astype(np.float32)
            elif d.add:
                # counted: broken film or a bridge opens the film part of its share of each
                # pixel, the holes already there taken as spread evenly over the pixel (its
                # polygon spans pixels: at least a third of a period a pixel, a period across)
                hole[pix] += (cov * (1.0 - hole[pix])).astype(np.float32)
            else:
                hole[pix] = np.maximum(hole[pix], cov.astype(np.float32))
        if rim is not None:
            grown = [d for d in defects if d.rim is not None]
            if grown:
                out = r._cover([d.rim for d in grown])
                for d, (pix, cov) in zip(grown, out, strict=True):
                    if fr.idx is not None:
                        m = fr.idx[pix] == d.frame
                        pix, cov = pix[m], cov[m]
                    rim[pix] += cov.astype(np.float32)  # its own part comes off with the holes
    np.minimum(hole, 1.0, out=hole)
    r.hole_cov = hole
    film = np.maximum(np.float32(1.0) - hole, np.float32(1e-6))
    factor = None
    if np.any(closed):
        # closed holes keep closed_thickness of the film: their share of the film left
        thin = np.minimum(closed / film, 1.0) * np.float32(1.0 - sf.closed_thickness)
        factor = np.float32(1.0) - thin
    if rim is not None:
        rim_px = np.clip(rim - hole, 0.0, 1.0) if np.any(rim) else rim
        share = np.minimum(rim_px / film + np.float32(rim_mean / max(1.0 - plan.open_fraction,
                                                                     1e-6)), 1.0)  # fmt: skip
        thick = np.float32(1.0) + share * np.float32(sf.hole_rim_factor - 1.0)
        factor = thick if factor is None else factor * thick
    if factor is not None:
        r.sup_factor = (r.sup_factor * factor).astype(np.float32)
    _label_holes(r, plan, labels, defects, covers)
    r.hole_meta = _hole_meta(plan, resolved)


def _hole_meta(plan: _Plan, resolved: int) -> dict[str, Any]:
    sf = plan.film
    out: dict[str, Any] = {
        "open_fraction": plan.open_fraction,
        "holes_resolved": resolved,
        "product": sf.name,
        "lattice": sf.lattice,
        "hole_shape": sf.hole_shape if sf.lattice != "rows" else "rows",
        "lattice_angle_deg": math.degrees(plan.angle),
    }
    if sf.lattice != "rows":
        out["pitch_nm"] = sf.pitch_um * 1e3
        out["hole_diameter_nm"] = sf.hole_diameter_um * sf.lattice_scale * 1e3
    return out


def _resolved(
    r: Any,
    plan: _Plan,
    e: _Element,
    fr: _Frames,
    nd: _Nodes,
    xi: tuple[np.ndarray, np.ndarray, np.ndarray],
    hole: np.ndarray,
    closed: np.ndarray,
    rim: np.ndarray | None,
    labels: list | None,
) -> None:
    """Resolved holes per pixel: the signed distance to each candidate node's hole (and,
    with a rim, the band ``hole_rim_um`` round each open hole into ``rim``).

    One continuous film: the pixels' lattice coordinates are affine in their indices,
    evaluated in float32 about an integer base (exact to ~1e-5 of a period over a view);
    per-square lattices: per pixel from its square's frame (float64, then float32)."""
    sf = plan.film
    p = r.p
    g = r.g
    if fr.idx is None:
        u00, v00 = _lattice_uv(fr, e, 0, *g.pixel_to_world(0.5, 0.5))
        col_step, row_step = _pixel_steps(g)
        du_c, dv_c = _lattice_step(e, fr.c[0], fr.s[0], col_step)
        du_r, dv_r = _lattice_step(e, fr.c[0], fr.s[0], row_step)
        bu, bv = math.floor(u00), math.floor(v00)
        jj = np.arange(g.nx, dtype=np.float32)[None, :]
        ii = np.arange(g.ny, dtype=np.float32)[:, None]
        u = (np.float32(u00 - bu) + np.float32(du_c) * jj + np.float32(du_r) * ii).ravel()
        v = (np.float32(v00 - bv) + np.float32(dv_c) * jj + np.float32(dv_r) * ii).ravel()
        sel = None
        f: Any = 0
    else:
        xx, yy, ok = xi
        sel = np.flatnonzero(ok & (r.sup_ok > 0))
        lx = xx[sel] - e.off[0]
        ly = yy[sel] - e.off[1]
        u = (e.binv[0, 0] * lx + e.binv[0, 1] * ly).astype(np.float32)
        v = (e.binv[1, 0] * lx + e.binv[1, 1] * ly).astype(np.float32)
        bu = bv = 0
        f = None  # the pixels' frames' table parameters, gathered once the near filter ran
    jit = sf.hole_jitter * e.pitch_min
    grow = 1.0 + sf.hole_diameter_cv * math.sqrt(3.0)
    if e.shape == "round":
        grow *= math.sqrt(sf.hole_aspect[1])
    w_rim = sf.hole_rim_um * _UM if rim is not None else 0.0
    single = e.one_node_ok(max(e.hx, e.hy) * (grow - 1.0) + 1.5 * jit + 1.5 * p + w_rim)
    if not e.hex:
        # only pixels near a node along both lattice axes can lie in a hole: a sparse
        # lattice (R 1.2/20) or a row of small holes (Multi A) skips most of the view
        ext = max(e.hx, e.hy) * grow + 1.5 * jit + 1.5 * p + w_rim
        hu = ext / float(np.hypot(*e.b[:, 0]))
        hv = ext / float(np.hypot(*e.b[:, 1]))
        if min(2.0 * hu, 1.0) * min(2.0 * hv, 1.0) < 0.5:
            near = (np.abs(u - np.round(u)) <= hu) & (np.abs(v - np.round(v)) <= hv)
            if sel is None:
                k = np.flatnonzero(near & (r.sup_ok > 0))
                sel = k
            else:
                k = np.flatnonzero(near)
                sel = sel[k]
            u, v = u[k], v[k]
    if f is None:
        f = nd.frame_params(fr.idx[sel])
    if single:
        cands = [_hex_round(u, v)] if e.hex else [(np.round(u), np.round(v))]
    else:
        fu, fv = np.floor(u), np.floor(v)
        cands = [(fu + a, fv + b) for a in (0.0, 1.0) for b in (0.0, 1.0)]
    b = e.b.astype(np.float32) / np.float32(p)  # lattice units -> pixels
    inv_p = np.float32(1.0 / p)
    jx = (nd.jx * inv_p).astype(np.float32) if jit > 0.0 else None
    jy = (nd.jy * inv_p).astype(np.float32) if jit > 0.0 else None
    fac = nd.fac.astype(np.float32)
    tilt = sf.hole_aspect[1] > 1.0 and e.shape == "round"
    ang = nd.ang.astype(np.float32) if tilt else None
    asp = nd.asp.astype(np.float32) if tilt else None
    any_closed = sf.closed_fraction > 0.0
    w_px = np.float32(w_rim / p)
    # with 2 x 2 candidates, a pixel farther from a node than any of its holes reaches (plus
    # the ramp and a rim) is not in it: only the near ones are evaluated
    far2 = None
    if not single:
        half = math.hypot(e.hx, e.hy) if e.shape == "square" else max(e.hx, e.hy)
        reach = (half * grow + 1.5 * jit + w_rim) / p + 1.0
        far2 = np.float32(reach * reach)
    for cu, cv in cands:
        n = nd.index(f, cu.astype(np.int64) + bu, cv.astype(np.int64) + bv)
        good = n >= 0
        n = np.where(good, n, 0)
        du = u - cu
        dv = v - cv
        dx = b[0, 0] * du + b[0, 1] * dv
        dy = b[1, 0] * du + b[1, 1] * dv
        if jx is not None:
            dx -= jx[n]
            dy -= jy[n]
        pick = None
        if far2 is not None:
            pick = np.flatnonzero((dx * dx + dy * dy < far2) & good)
            dx, dy, n, good = dx[pick], dy[pick], n[pick], good[pick]
        fn = fac[n]
        dist = _sdf(e, dx, dy, fn, p, True, None if ang is None else ang[n],
                    None if asp is None else asp[n])  # fmt: skip
        cov = np.clip(np.float32(0.5) - dist, np.float32(0), np.float32(1))
        cov *= good
        # the evaluated pixels' indices into the view (``sel``) or the frame's pixels
        at = (np.arange(n.size) if sel is None else sel) if pick is None else (
            pick if sel is None else sel[pick])
        if sel is None:
            cov *= r.sup_ok[at]
        hit = np.flatnonzero(cov > 0)
        shut = nd.closed[n[hit]] if any_closed else np.zeros(hit.size, dtype=bool)
        if nd.gone is not None:  # a big hole took these: film
            kept = ~nd.gone[n[hit]]
            hit, shut = hit[kept], shut[kept]
        o, c = hit[~shut], hit[shut]
        tgt_o = at[o]
        # one candidate reaches each pixel once: plain fancy-index sums are exact
        hole[tgt_o] += cov[o]
        if c.size:
            closed[at[c]] += cov[c]
        if rim is not None:
            # the hole grown by w (its own part comes off with the holes, below)
            band = np.clip(np.float32(0.5) + w_px - dist, np.float32(0), np.float32(1))
            band *= good
            if sel is None:
                band *= r.sup_ok[at]
            open_node = ~nd.closed[n] if any_closed else np.ones(n.size, dtype=bool)
            if nd.gone is not None:
                open_node &= ~nd.gone[n]
            m = np.flatnonzero((band > 0) & open_node)
            rim[at[m]] += band[m]
        if labels is not None and o.size:
            labels.append((e, tgt_o, n[o], cov[o], nd, fr))


def _hex_round(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest node of a hex lattice (basis a1 = (1, 0), a2 = (1/2, sqrt 3 / 2)) in axial
    coordinates: cube rounding."""
    x, z = u, v
    y = -x - z
    rx, ry, rz = np.round(x), np.round(y), np.round(z)
    ex, ey, ez = np.abs(rx - x), np.abs(ry - y), np.abs(rz - z)
    fix_x = (ex > ey) & (ex > ez)
    fix_z = ~fix_x & (ez > ey)
    rx = np.where(fix_x, -ry - rz, rx)
    rz = np.where(fix_z, -rx - ry, rz)
    return rx, rz


def _splat(
    r: Any,
    plan: _Plan,
    e: _Element,
    fr: _Frames,
    nd: _Nodes,
    hole: np.ndarray,
    closed: np.ndarray,
) -> None:
    """Unresolved but countable holes: each a square of its own area at its centre (those a
    big hole took are film; broken film adds what it opens beyond them, ``_Defect``)."""
    if nd.iu.size == 0:
        return
    lx, ly = _node_centres(fr, e, nd)
    wx, wy = _node_world(fr, e, nd.frame, lx, ly)
    side = np.sqrt(e.area) * nd.fac
    bx0, by0, bx1, by1 = r.bounds
    vis = (wx + side > bx0) & (wx - side < bx1) & (wy + side > by0) & (wy - side < by1)
    if fr.idx is not None:
        # a per-square lattice exists inside its own square only
        ci, cj = r.w._carrier.cell_of(wx, wy)
        vis &= (ci == fr.si[nd.frame]) & (cj == fr.sj[nd.frame])
    if nd.gone is not None:  # a big hole took these: film
        vis &= ~nd.gone
    for target, which in ((hole, vis & ~nd.closed), (closed, vis & nd.closed)):
        k = np.flatnonzero(which)
        if k.size == 0:
            continue
        flat, cov, valid = _box_windows(r.g, wx[k], wy[k], side[k])
        raster.accumulate(target, flat[valid], cov[valid])
    np.multiply(hole, r.sup_ok, out=hole)


def _moire(
    r: Any,
    plan: _Plan,
    e: _Element,
    fr: _Frames,
    closed: np.ndarray,
    xi: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Too many holes to count: the lattice's Fourier series (flat, unclipped: the caller
    sums the sub-lattices and clips), damped by the pixel's box transfer; defects as their
    means (closed holes thin the support instead). The mean is the plan's
    (``_LatticeStats.open``); the harmonics are those of the open holes (their amplitude
    the holes' mean less the closed and taken ones)."""
    sf = plan.film
    g = r.g
    st = plan.stats[e.k]
    mean = st.open
    col_step, row_step = _pixel_steps(g)
    jit = sf.hole_jitter * e.pitch_min
    terms = _harmonics(e, st.own, jit)
    if fr.idx is None:
        c, s = fr.c[0], fr.s[0]
        u00, v00 = _lattice_uv(fr, e, 0, *g.pixel_to_world(0.5, 0.5))
        du_c, dv_c = _lattice_step(e, c, s, col_step)
        du_r, dv_r = _lattice_step(e, c, s, row_step)
        amp = [(a_g * _transfer(m, n, du_c, dv_c, du_r, dv_r), m, n) for a_g, m, n in terms]
        amp = [t for t in amp if abs(t[0]) >= _MOIRE_FLOOR]
        amp.sort(key=lambda t: -abs(t[0]))
        out = np.full(g.shape, mean, dtype=np.float64)
        jj = np.arange(g.nx)
        ii = np.arange(g.ny)
        for a_g, m, n in amp[:_MOIRE_MAX_TERMS]:
            ph0 = 2.0 * math.pi * ((m * u00 + n * v00) % 1.0)
            pj = ph0 + 2.0 * math.pi * (m * du_c + n * dv_c) * jj
            pi = 2.0 * math.pi * (m * du_r + n * dv_r) * ii
            out += a_g * (
                np.cos(pi)[:, None] * np.cos(pj)[None, :]
                - np.sin(pi)[:, None] * np.sin(pj)[None, :]
            )
        cov = out.ravel()
    else:
        xx, yy, ok = xi if xi is not None else _xi(r, fr)
        sel = np.flatnonzero(ok & (r.sup_ok > 0))
        lx, ly = xx[sel] - e.off[0], yy[sel] - e.off[1]
        u = e.binv[0, 0] * lx + e.binv[0, 1] * ly
        v = e.binv[1, 0] * lx + e.binv[1, 1] * ly
        # per pixel (each square its own lattice): each term damped by the transfer of its
        # own square's frame; the strongest terms over the squares in view, in float32 on
        # the fractional lattice coordinates (the series is periodic in them)
        frame = fr.idx[sel]
        du_c, dv_c = _lattice_step(e, fr.c, fr.s, col_step)
        du_r, dv_r = _lattice_step(e, fr.c, fr.s, row_step)
        tr = np.empty((len(terms), fr.c.size))
        for q, (_, m, n) in enumerate(terms):
            tr[q] = np.sinc(m * du_c + n * dv_c) * np.sinc(m * du_r + n * dv_r)
        a_all = np.array([t[0] for t in terms])[:, None] * tr if terms else np.zeros((0, 1))
        # the terms kept: the strongest for the film's own angle (not the squares in view,
        # so a view and its tiles keep the same ones)
        c0, s0 = math.cos(plan.angle), math.sin(plan.angle)
        du0, dv0 = _lattice_step(e, c0, s0, col_step)
        du1, dv1 = _lattice_step(e, c0, s0, row_step)
        strength = np.array([abs(a_g * _transfer(m, n, du0, dv0, du1, dv1))
                             for a_g, m, n in terms])  # fmt: skip
        order = [q for q in np.argsort(-strength, kind="stable") if strength[q] >= _MOIRE_FLOOR]
        uf = (u - np.floor(u)).astype(np.float32)
        vf = (v - np.floor(v)).astype(np.float32)
        out = np.full(sel.size, mean, dtype=np.float32)
        tau = 2.0 * math.pi
        for q in order[: max(3, _MOIRE_SQUARE_TERMS // len(plan.elements))]:
            _, m, n = terms[q]
            ph = np.float32(tau * m) * uf
            ph += np.float32(tau * n) * vf
            out += a_all[q].astype(np.float32)[frame] * np.cos(ph)
        cov = np.zeros(r.npix, dtype=np.float64)
        cov[sel] = out
    if sf.closed_fraction > 0.0:
        closed += np.float32(st.hole * sf.closed_fraction * (1.0 - st.taken)) * r.sup_ok
    return cov


def _pixel_steps(g: Grid) -> tuple[tuple[float, float], tuple[float, float]]:
    """World displacement (metres) of one column and one row."""
    x0, y0 = g.pixel_to_world(0.5, 0.5)
    x1, y1 = g.pixel_to_world(1.5, 0.5)
    x2, y2 = g.pixel_to_world(0.5, 1.5)
    return (float(x1 - x0), float(y1 - y0)), (float(x2 - x0), float(y2 - y0))


def _lattice_step(e: _Element, c: Any, s: Any, d: tuple[float, float]) -> tuple[Any, Any]:
    """Lattice coordinates (u, v) of a world displacement ``d`` in frames (c, s) (scalars or
    arrays)."""
    xi = c * d[0] + s * d[1]
    yi = -s * d[0] + c * d[1]
    return e.binv[0, 0] * xi + e.binv[0, 1] * yi, e.binv[1, 0] * xi + e.binv[1, 1] * yi


def _lattice_uv(fr: _Frames, e: _Element, f: int, x: Any, y: Any) -> tuple[float, float]:
    dx, dy = float(x) - fr.ox[f], float(y) - fr.oy[f]
    xi = fr.c[f] * dx + fr.s[f] * dy - e.off[0]
    yi = -fr.s[f] * dx + fr.c[f] * dy - e.off[1]
    return (
        float(e.binv[0, 0] * xi + e.binv[0, 1] * yi),
        float(e.binv[1, 0] * xi + e.binv[1, 1] * yi),
    )


def _bessel_j1(x: float) -> float:
    """J1(x) by its power series (x <= ~40 here)."""
    term = x / 2.0
    total = term
    q = -(x * x) / 4.0
    for k in range(1, 300):
        term *= q / (k * (k + 1))
        total += term
        if abs(term) < 1e-17 * max(1.0, abs(total)):
            break
    return total


def _sinc(z: float) -> float:
    return 1.0 if abs(z) < 1e-12 else math.sin(z) / z


def _form(e: _Element, gx: float, gy: float) -> float:
    """The hole's normalised Fourier transform at G (lattice frame, rad / m)."""
    if e.shape == "square":
        return _sinc(gx * e.hx) * _sinc(gy * e.hy)
    q = math.hypot(gx * e.hx, gy * e.hy)
    return 1.0 if q < 1e-12 else 2.0 * _bessel_j1(q) / q


def _transfer(m: int, n: int, du_c: float, dv_c: float, du_r: float, dv_r: float) -> float:
    """The pixel's box transfer of harmonic (m, n): sinc x sinc along its column and row."""
    return _sinc(math.pi * (m * du_c + n * dv_c)) * _sinc(math.pi * (m * du_r + n * dv_r))


def _harmonics(e: _Element, f0: float, jitter_m: float = 0.0) -> list[tuple[float, int, int]]:
    """(2 c_G, m, n) of the harmonics G = m g1 + n g2 (half plane) up to ``_MOIRE_ORDER``, of
    holes of mean area fraction ``f0``; a uniform jitter of +- ``jitter_m`` per axis damps
    each by its characteristic function. Before the pixel's transfer (``_transfer``)."""
    g1 = 2.0 * math.pi * e.binv[0]
    g2 = 2.0 * math.pi * e.binv[1]
    out = []
    for m in range(-_MOIRE_ORDER, _MOIRE_ORDER + 1):
        for n in range(_MOIRE_ORDER + 1):
            if n == 0 and m <= 0:
                continue
            gx = m * g1[0] + n * g2[0]
            gy = m * g1[1] + n * g2[1]
            c_g = f0 * _form(e, gx, gy) * _sinc(gx * jitter_m) * _sinc(gy * jitter_m)
            if abs(2.0 * c_g) >= _MOIRE_FLOOR:
                out.append((2.0 * c_g, m, n))
    return out


def _defects(
    r: Any, plan: _Plan, e: _Element, fr: _Frames, nd: _Nodes, counted: bool
) -> list[_Defect]:
    """Merged pairs (the bridge between the two holes), broken film and big holes round the
    table's nodes, as polygons that reach the view (world vertices), with what they label;
    ``counted``: for the counted regime (added to the holes, see ``_Defect``)."""
    sf = plan.film
    out: list[_Defect] = []
    if nd.iu.size == 0 or max(sf.merged_fraction, sf.broken_fraction, sf.big_fraction) <= 0.0:
        return out
    bx0, by0, bx1, by1 = r.bounds
    lx, ly = _node_centres(fr, e, nd)

    def reaches(wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
        return (
            (wx.max(axis=1) >= bx0) & (wx.min(axis=1) <= bx1)
            & (wy.max(axis=1) >= by0) & (wy.min(axis=1) <= by1)
        )  # fmt: skip

    m = np.flatnonzero(nd.merged & ~nd.broken & ~nd.big)
    if m.size:
        a, b, kb, bx, by, _ = _bridges(plan, e, fr, nd, m, lx, ly)
        f = nd.frame[m]
        wx, wy = _node_world(fr, e, np.repeat(f, 4).reshape(-1, 4), a, b)
        q = np.flatnonzero(reaches(wx, wy))
        parents = _hole_squares(r, fr, f[q], lx[m[q]], ly[m[q]], e)
        for j, qq in enumerate(q.tolist()):
            out.append(
                _Defect(np.stack([wx[qq], wy[qq]], 1), "bridge", 0, int(parents[j]), {}, [],
                        e.k, (int(m[qq]), int(kb[qq]), int(bx[qq]), int(by[qq])),
                        int(f[qq]), counted)
            )  # fmt: skip
    for kind, which in (("broken", nd.broken), ("big", nd.big)):
        k = np.flatnonzero(which)
        if k.size:
            out += _swallowing(r, plan, e, fr, nd, k, lx, ly, kind, reaches, counted)
    return out


def _swallowing(
    r: Any,
    plan: _Plan,
    e: _Element,
    fr: _Frames,
    nd: _Nodes,
    k: np.ndarray,
    lx: np.ndarray,
    ly: np.ndarray,
    kind: str,
    reaches: Any,
    counted: bool,
) -> list[_Defect]:
    """Openings round nodes ``k`` that swallow the holes inside them: broken film
    (``support_broken``, ``kind = "broken_film"``) or a big hole (a ``hole`` with
    ``big = 1``, its diameter and its node's lattice index)."""
    sf = plan.film
    polys = _broken_polys if kind == "broken" else _big_polys
    v, rad = polys(plan, e, nd, k, lx, ly)
    nv = v.shape[1]
    f = nd.frame[k]
    wx, wy = _node_world(fr, e, np.repeat(f, nv).reshape(-1, nv), v[..., 0], v[..., 1])
    q = np.flatnonzero(reaches(wx, wy))
    if q.size == 0:
        return []
    k, v, f, wx, wy, rad = k[q], v[q], f[q], wx[q], wy[q], rad[q]
    if kind == "big":
        # the holes a big hole took are film, not holes (the table's rule, ``_taken``)
        c, inside = _taken(plan, e, nd, k, lx, ly)
    else:
        # the holes inside broken film are part of it, not holes of their own: the table
        # nodes in a window round each node, tested against its polygon
        span = math.ceil(float(rad.max()) / e.pitch_min) + 1
        da, db = np.meshgrid(np.arange(-span, span + 1), np.arange(-span, span + 1))
        da, db = da.ravel(), db.ravel()
        cand = nd.index(f[:, None], nd.iu[k][:, None] + da, nd.iv[k][:, None] + db)
        okc = cand >= 0
        c = np.where(okc, cand, 0)
        inside = okc & _in_polys(
            np.repeat(v, da.size, axis=0), lx[c].ravel(), ly[c].ravel()
        ).reshape(c.shape)
    parents = _hole_squares(r, fr, f, lx[k], ly[k], e)
    out: list[_Defect] = []
    if kind == "broken":
        ids = instance_ids(nd.h[k] ^ np.uint64(0xB40C))
        area = np.abs(_shoelace(v)) / _UM**2
        for j in range(k.size):
            attrs = {
                "kind": "broken_film",
                "lattice_i": int(nd.iu[k[j]]),
                "lattice_j": int(nd.iv[k[j]]),
                "area_um2": float(area[j]),
            }
            out.append(
                _Defect(np.stack([wx[j], wy[j]], 1), "support_broken", int(ids[j]),
                        int(parents[j]), attrs, c[j][inside[j]].tolist(), e.k, None,
                        int(f[j]), counted)
            )  # fmt: skip
        return out
    ids = instance_ids(nd.h[k] ^ np.uint64(0xB16B))
    base = _hole_attrs(plan, e, 0, 0, 1.0)
    base.pop("length_nm", None)
    # a resolved big hole's rim is drawn round it (counted, the rims are the plan's mean)
    rim_m = sf.hole_rim_um * _UM if sf.hole_rim_factor != 1.0 and not counted else 0.0
    for j in range(k.size):
        attrs = dict(base, diameter_nm=2.0 * float(rad[j]) / _NM, shape="round", big=1,
                     lattice_i=int(nd.iu[k[j]]), lattice_j=int(nd.iv[k[j]]))  # fmt: skip
        poly = np.stack([wx[j], wy[j]], 1)
        grown = None
        if rim_m > 0.0:
            cx, cy = poly.mean(axis=0)
            grown = np.stack([cx, cy]) + (poly - np.stack([cx, cy])) * ((rad[j] + rim_m) / rad[j])
        out.append(
            _Defect(poly, "hole", int(ids[j]), int(parents[j]), attrs, c[j][inside[j]].tolist(),
                    e.k, None, int(f[j]), counted, grown)
        )  # fmt: skip
    return out


def _open_overlap(
    e: _Element, v: np.ndarray, cx: np.ndarray, cy: np.ndarray, fac: np.ndarray, is_open: Any
) -> np.ndarray:
    """The area of open holes (centres (cx, cy) (n, w), size factors ``fac``, a mask)
    inside convex polygons ``v`` (n, m, 2), each hole a disc of its area cut by the nearest
    edge (exact for a straight edge, close at a corner)."""
    nxt = np.roll(v, -1, axis=1)
    ex, ey = nxt[..., 0] - v[..., 0], nxt[..., 1] - v[..., 1]
    ln = np.maximum(np.hypot(ex, ey), 1e-30)
    sgn = np.sign(_shoelace(v))[:, None]  # counter-clockwise: the inside is on the left
    nx, ny = -ey / ln * sgn, ex / ln * sgn
    depth = np.min(
        (cx[..., None] - v[:, None, :, 0]) * nx[:, None, :]
        + (cy[..., None] - v[:, None, :, 1]) * ny[:, None, :],
        axis=2,
    )
    area = e.area * fac * fac
    t = np.clip(depth / np.sqrt(area / math.pi), -1.0, 1.0)
    inside = 1.0 - (np.arccos(t) - t * np.sqrt(1.0 - t * t)) / math.pi
    return np.sum(area * inside * is_open, axis=1)


def _hole_squares(
    r: Any, fr: _Frames, f: np.ndarray, lx: np.ndarray, ly: np.ndarray, e: _Element
) -> np.ndarray:
    """The square instances holes (or defects) at lattice-frame (lx, ly) of frames f belong
    to: their frame's square, or (one film) the square each centre lies in."""
    if fr.idx is not None:
        return fr.sq[f]
    x, y = _node_world(fr, e, f, lx, ly)
    ci, cj = r.w._carrier.cell_of(x, y)
    sq = r.w.ids("square", ci, cj)
    for s in np.unique(sq).tolist():
        r.parent_of.setdefault(int(s), r.grid_id)
    return sq


def _bridges(
    plan: _Plan, e: _Element, fr: _Frames, nd: _Nodes, m: np.ndarray, lx: np.ndarray,
    ly: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """The bridge rectangles (lattice frame, (n, 4) x and y) between merged nodes ``m`` and
    their partners, the partners' table indices (-1 outside the table), lattice indices and
    size factors. With the two holes, a bridge as wide as the holes is their convex hull
    (round holes of one size; square and elliptical holes merged along an axis)."""
    dirs = np.array(e.dirs, dtype=np.int64)
    d = dirs[nd.mdir[m]]
    f = nd.frame[m]
    iu2, iv2 = nd.iu[m] + d[:, 0], nd.iv[m] + d[:, 1]
    fac2, jx2, jy2, *_ = _node_draws(plan, e, fr.si[f], fr.sj[f], iu2, iv2)
    c2x = e.b[0, 0] * iu2 + e.b[0, 1] * iv2 + e.off[0] + jx2
    c2y = e.b[1, 0] * iu2 + e.b[1, 1] * iv2 + e.off[1] + jy2
    ax, ay = lx[m], ly[m]
    dx, dy = c2x - ax, c2y - ay
    ln = np.maximum(np.hypot(dx, dy), 1e-30)
    nx, ny = -dy / ln, dx / ln
    w = min(e.hx, e.hy) * np.minimum(nd.fac[m], fac2)
    xs = np.stack([ax + w * nx, ax - w * nx, c2x - w * nx, c2x + w * nx], axis=1)
    ys = np.stack([ay + w * ny, ay - w * ny, c2y - w * ny, c2y + w * ny], axis=1)
    return xs, ys, nd.index(f, iu2, iv2), iu2, iv2, fac2


def _broken_polys(
    plan: _Plan, e: _Element, nd: _Nodes, k: np.ndarray, lx: np.ndarray, ly: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Broken film round nodes ``k``: hexagons (lattice frame, (n, 6, 2)) ``broken_size``
    periods across (at least the hole), their radii wandering by ``broken_roughness``."""
    sf = plan.film
    u = uniform_cols(hash_ints(plan.k_broken, nd.h[k]), 8)
    lo, hi = sf.broken_size
    rad = 0.5 * (lo + (hi - lo) * u[:, 0]) * e.pitch_min
    rad = np.maximum(rad, 1.05 * max(e.hx, e.hy) * nd.fac[k])
    rough = sf.broken_roughness
    v = _hexagons(lx[k], ly[k], u[:, 1] * math.pi / 3,
                  rad[:, None] * (1.0 - rough + rough * u[:, 2:8]))  # fmt: skip
    return v, rad


#: Vertices of a big hole's polygon (a regular polygon of the circle's area).
_BIG_VERTS = 24
#: Decisions on big-hole candidates a plan keeps (per sub-lattice; cleared beyond).
_BIG_CACHE = 1 << 20


def _big_polys(
    plan: _Plan, e: _Element, nd: _Nodes, k: np.ndarray, lx: np.ndarray, ly: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Big holes at nodes ``k``: round (regular ``_BIG_VERTS``-gons of the circle's area,
    lattice frame, (n, _BIG_VERTS, 2)) ``big_size`` periods across (at least the node's own
    hole), and their radii."""
    sf = plan.film
    u = uniform_cols(hash_ints(plan.k_big, nd.h[k]), 2)
    lo, hi = sf.big_size
    rad = 0.5 * (lo + (hi - lo) * u[:, 0]) * e.pitch_min
    rad = np.maximum(rad, 1.05 * max(e.hx, e.hy) * nd.fac[k])
    n = _BIG_VERTS
    rv = rad * math.sqrt(2.0 * math.pi / (n * math.sin(2.0 * math.pi / n)))
    t = 2.0 * math.pi * (np.arange(n)[None, :] + u[:, 1:2]) / n
    v = np.stack([lx[k][:, None] + rv[:, None] * np.cos(t),
                  ly[k][:, None] + rv[:, None] * np.sin(t)], axis=-1)  # fmt: skip
    return v, rad


def _hole_attrs(plan: _Plan, e: _Element, iu: int, iv: int, fac: float) -> dict[str, Any]:
    out: dict[str, Any] = {
        "diameter_nm": 2.0 * e.hy * fac / _NM,
        "shape": e.shape,
        "lattice_i": iu,
        "lattice_j": iv,
        "pitch_nm": e.pitch_min / _NM,
        "lattice": plan.film.lattice,
    }
    if e.shape == "ellipse":
        out["length_nm"] = 2.0 * e.hx * fac / _NM
    if e.row:
        out["row"] = e.k
    return out


def _label_holes(
    r: Any, plan: _Plan, labels: list, defects: list[_Defect], covers: list
) -> None:
    """Hole instances, one per node; a merged pair is one (its two holes and the bridge,
    under the first node's id), the holes in broken film are none, broken film is
    ``support_broken``."""
    skip: dict[int, set[int]] = {}
    alias: dict[int, dict[int, int]] = {}
    bridge: dict[int, dict[int, list]] = {}
    partner: dict[int, dict[int, tuple[int, int]]] = {}
    for d, (pix, cov) in zip(defects, covers, strict=True):
        if d.cls == "bridge":
            ka, kb, iu2, iv2 = d.pair
            alias.setdefault(d.ek, {})[kb] = ka
            bridge.setdefault(d.ek, {}).setdefault(ka, []).append((pix, cov))
            partner.setdefault(d.ek, {})[ka] = (iu2, iv2)
            continue
        skip.setdefault(d.ek, set()).update(d.skip)
        w = cov * r.sup_ok[pix]
        if pix.size == 0 or not np.any(w > 1e-6):
            continue
        r.parent_of[d.iid] = d.parent
        r._defer(d.iid, d.parent, d.cls, d.attrs, pix, w)
    if not labels:
        return
    by_e: dict[int, list] = {}
    for part in labels:
        by_e.setdefault(part[0].k, []).append(part)
    carrier = r.w._carrier
    for ek, parts in by_e.items():
        e, _, _, _, nd, fr = parts[0]
        pix = np.concatenate([q[1] for q in parts])
        n = np.concatenate([q[2] for q in parts])
        cov = np.concatenate([q[3] for q in parts])
        al = alias.get(ek, {})
        if al:
            n = n.copy()
            for kb, ka in al.items():
                n[n == kb] = ka
        order = np.argsort(n, kind="stable")
        pix, n, cov = pix[order], n[order], cov[order]
        cut = np.flatnonzero(np.diff(n)) + 1
        starts = np.concatenate([[0], cut])
        ends = np.concatenate([cut, [n.size]])
        nodes = n[starts]
        lx = e.b[0, 0] * nd.iu[nodes] + e.b[0, 1] * nd.iv[nodes] + e.off[0] + nd.jx[nodes]
        ly = e.b[1, 0] * nd.iu[nodes] + e.b[1, 1] * nd.iv[nodes] + e.off[1] + nd.jy[nodes]
        if fr.idx is None:
            wx, wy = _node_world(fr, e, nd.frame[nodes], lx, ly)
            ci, cj = carrier.cell_of(wx, wy)
            sq = r.w.ids("square", ci, cj)
        else:
            sq = fr.sq[nd.frame[nodes]]
        ids = instance_ids(nd.h[nodes]).tolist()
        sq = np.asarray(sq).tolist()
        for s in set(sq):
            r.parent_of.setdefault(s, r.grid_id)
        sk = skip.get(ek, set())
        br = bridge.get(ek, {})
        pa = partner.get(ek, {})
        # per hole: plain Python numbers, one small dict on a shared template
        base = _hole_attrs(plan, e, 0, 0, 1.0)
        d_nm = 2.0 * e.hy / _NM
        l_nm = 2.0 * e.hx / _NM if e.shape == "ellipse" else 0.0
        iu_l, iv_l = nd.iu[nodes].tolist(), nd.iv[nodes].tolist()
        fac_l = nd.fac[nodes].tolist()
        defer, parent_of = r._defer, r.parent_of
        for q, (k, a, b) in enumerate(zip(nodes.tolist(), starts.tolist(), ends.tolist(),
                                          strict=True)):  # fmt: skip
            if k in sk:
                continue
            p, w = pix[a:b], cov[a:b]
            attrs = dict(base, diameter_nm=d_nm * fac_l[q], lattice_i=iu_l[q], lattice_j=iv_l[q])
            if l_nm:
                attrs["length_nm"] = l_nm * fac_l[q]
            if k in br:
                # the pair's holes and its bridge: one opening, overlaps summed and clipped
                p = np.concatenate([p] + [x[0] for x in br[k]])
                w = np.concatenate([w] + [(x[1] * r.sup_ok[x[0]]).astype(np.float32)
                                          for x in br[k]])  # fmt: skip
                p, inv = np.unique(p, return_inverse=True)
                w = np.minimum(np.bincount(inv, w), 1.0)
                attrs.update(merged=1, partner_i=pa[k][0], partner_j=pa[k][1])
            parent_of[ids[q]] = sq[q]
            defer(ids[q], sq[q], "hole", attrs, p, w)


# ---------------------------------------------------------------------------------------------
# where the holes are, at points (the world's ``_suspended``)
# ---------------------------------------------------------------------------------------------


def _in_polys(v: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Whether points (n,) lie in convex polygons (n, m, 2), one polygon per point (either
    orientation)."""
    nxt = np.roll(v, -1, axis=1)
    cross = (nxt[..., 0] - v[..., 0]) * (y[:, None] - v[..., 1]) - (nxt[..., 1] - v[..., 1]) * (
        x[:, None] - v[..., 0]
    )
    return np.all(cross >= 0.0, axis=1) | np.all(cross <= 0.0, axis=1)


def in_holes(r: Any, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Whether world points lie in an open lattice hole (closed holes are film; merged pairs,
    broken film and big holes are openings). A pure function of the world."""
    plan: _Plan = r.w.sf_plan
    sf = plan.film
    out = np.zeros(x.shape, dtype=bool)
    if x.size == 0:
        return out
    carrier = r.w._carrier
    if plan.per_square:
        ci, cj = carrier.cell_of(x, y)
        c, s, ox, oy = _square_frames(plan, carrier, ci, cj)
        si, sj = ci, cj
    else:
        c = np.full(x.size, math.cos(plan.angle))
        s = np.full(x.size, math.sin(plan.angle))
        ox = np.full(x.size, plan.origin[0])
        oy = np.full(x.size, plan.origin[1])
        si = sj = np.zeros(x.size, np.int64)
    dx0, dy0 = x - ox, y - oy
    xx, yy = c * dx0 + s * dy0, -s * dx0 + c * dy0
    for e in plan.elements:
        lx, ly = xx - e.off[0], yy - e.off[1]
        u = e.binv[0, 0] * lx + e.binv[0, 1] * ly
        v = e.binv[1, 0] * lx + e.binv[1, 1] * ly
        fu, fv = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        tilt = sf.hole_aspect[1] > 1.0 and e.shape == "round"
        big_on = sf.big_fraction > 0.0
        if big_on:
            # the hole a point lies in (holes never overlap), for the big holes to take
            inside = np.zeros(x.size, dtype=bool)
            hx = np.zeros(x.size)
            hy = np.zeros(x.size)
            hext = np.zeros(x.size)
        # the 2 x 2 nodes round a point: its hole, and a bridge it may lie on
        for a in (0, 1):
            for b in (0, 1):
                iu, iv = fu + a, fv + b
                d = _node_draws(plan, e, si, sj, iu, iv)
                fac, jx, jy, shut, merged, _, broken, _, ang, asp, big = d
                cx = e.b[0, 0] * iu + e.b[0, 1] * iv + e.off[0] + jx
                cy = e.b[1, 0] * iu + e.b[1, 1] * iv + e.off[1] + jy
                dist = _sdf(e, xx - cx, yy - cy, fac, 1.0, False,
                            ang if tilt else None, asp if tilt else None)  # fmt: skip
                hole = (dist < 0.0) & ~shut
                if big_on:  # a big hole nearby may take it: decided below
                    q = np.flatnonzero(hole)
                    inside[q] = True
                    hx[q], hy[q] = cx[q], cy[q]
                    hext[q] = _extent(e, fac[q], asp[q])
                    continue  # no merged pairs with big holes (``_validate``)
                out |= hole
                k = np.flatnonzero(merged & ~broken & ~big & ~out)
                if k.size:
                    nd = _point_nodes(iu[k], iv[k], [x[k] for x in d])
                    fr = _Frames(np.ones(1), np.zeros(1), np.zeros(1), np.zeros(1), si[k], sj[k],
                                 np.zeros(1, np.int64), np.zeros((1, 4)), None)  # fmt: skip
                    bx, by, *_ = _bridges(plan, e, fr, nd, np.arange(k.size), cx[k], cy[k])
                    out[k] |= _in_polys(np.stack([bx, by], axis=-1), xx[k], yy[k])
        # broken film and big holes round any node within their reach: one hash per node
        # says whether it opened one, the full draws only for those that did
        if sf.broken_fraction > 0.0:
            # every node within reach of each point at once (one hash per pair); the full
            # draws only for the broken ones
            reach = 0.5 * sf.broken_size[1] * e.pitch_min / math.cos(math.pi / 6)
            su = math.ceil(reach / float(np.hypot(*e.b[:, 0]))) + 1
            sv = math.ceil(reach / float(np.hypot(*e.b[:, 1]))) + 1
            da, db = np.meshgrid(np.arange(-su + 1, su + 1), np.arange(-sv + 1, sv + 1))
            da, db = da.ravel()[None, :], db.ravel()[None, :]
            rest = np.flatnonzero(~out)
            if rest.size:
                iu, iv = fu[rest][:, None] + da, fv[rest][:, None] + db
                h = hash_ints(plan.k_node[e.k], si[rest][:, None], sj[rest][:, None], iu, iv)
                kp, ko = np.nonzero(_uniform_col(h, 6) < sf.broken_fraction)
                if kp.size:
                    q = rest[kp]
                    ju, jv = iu[kp, ko], iv[kp, ko]
                    d = _node_draws(plan, e, si[q], sj[q], ju, jv)
                    cx = e.b[0, 0] * ju + e.b[0, 1] * jv + e.off[0] + d[1]
                    cy = e.b[1, 0] * ju + e.b[1, 1] * jv + e.off[1] + d[2]
                    nd = _point_nodes(ju, jv, d)
                    poly, _ = _broken_polys(plan, e, nd, np.arange(kp.size), cx, cy)
                    np.logical_or.at(out, q, _in_polys(poly, xx[q], yy[q]))
        if big_on:
            # the big holes that open near each point, found once: a point lies in one, or
            # in a hole none of them takes (its node within the big radius plus its reach)
            grow = 1.0 + sf.hole_diameter_cv * math.sqrt(3.0)
            ext_max = float(np.max(_extent(e, np.array([grow]),
                                           np.array([sf.hole_aspect[1]]))))  # fmt: skip
            jit = 2.0 * math.sqrt(2.0) * sf.hole_jitter * e.pitch_min
            near = 2.0 * ext_max + jit  # a point in a hole to a node the hole could touch
            reach = _big_reach(plan, e) + near + float(np.hypot(*e.b.sum(1)))
            kb, ib, bigs = _near_big(plan, e, si, sj, fu, fv, reach, xx, yy, near)
            taken = np.zeros(x.size, dtype=bool)
            sel = inside[kb]
            k, ix = kb[sel], ib[sel]
            d_b = np.hypot(hx[k] - bigs.bx[ix], hy[k] - bigs.by[ix])
            taken[k[d_b < bigs.rad[ix] + hext[k]]] = True
            out |= inside & ~taken
            out[kb[_in_polys(bigs.poly[ib], xx[kb], yy[kb])]] = True
    return out


# ---------------------------------------------------------------------------------------------
# the lattice's holes for the film over them
# ---------------------------------------------------------------------------------------------


def lattice_plan(world: Any) -> _Plan | None:
    """The world's plan when a lattice product draws its holes, else None."""
    plan = getattr(world, "sf_plan", None)
    return plan if plan is not None and plan.film.base == "lattice" else None


def lattice_hole_radius(sf: SupportFilm) -> float:
    """The nominal radius of a lattice product's holes (m; ``_crumple.hole_radius``): the
    vendor's diameter times ``lattice_scale`` for round holes of one size on a square or hex
    lattice; 0 where the holes have no single round size (a rows lattice, square or
    elliptic holes, elongated round ones, a size still a prior: a product resolved per
    world has none)."""
    if sf.base != "lattice" or sf.lattice == "rows" or sf.hole_shape != "round":
        return 0.0
    d, k = sf.hole_diameter_um, sf.lattice_scale
    if _is_prior(d) or _is_prior(k) or sf.hole_aspect[1] > 1.0:
        return 0.0
    return 0.5 * float(d) * float(k) * _UM


def _inscribed(e: _Element, fac: np.ndarray, asp: np.ndarray | None) -> np.ndarray:
    """The radius of the largest disc inside each hole of sub-lattice ``e`` scaled by ``fac``
    (a round hole of aspect ``asp`` an ellipse of its area)."""
    rad = min(e.hx, e.hy) * fac
    if asp is not None and e.shape == "round":
        rad = rad / np.sqrt(asp)
    return rad


def lattice_hole_list(r: Any, cap: int, margin: float) -> tuple[np.ndarray, ...] | None:
    """The lattice's open holes that reach the view widened by ``margin`` (the films world's
    ``_hole_list`` for a lattice product): (x, y, radius, hash), each node's hole as the
    largest disc inside it (``_inscribed``) about its node, jitter included, hashed per node
    as its draws are, so every view agrees. Closed holes and those a big hole took are film;
    merged pairs' bridges, broken film and big holes are openings of the support, not holes,
    and are left out. None when the view's node tables would hold more than ``cap``."""
    plan: _Plan = r.w.sf_plan
    sf = plan.film
    tilt = sf.hole_aspect[1] > 1.0
    grow = (1.0 + sf.hole_diameter_cv * math.sqrt(3.0)) * math.sqrt(sf.hole_aspect[1])
    pitch = max(e.pitch_min for e in plan.elements)
    reach = max(max(e.hx, e.hy) for e in plan.elements) * grow + sf.hole_jitter * pitch
    fr = _frames(r, plan, margin + reach)
    box = np.asarray(fr.box, dtype=np.float64).reshape(-1, 4)
    sides = np.maximum(box[:, 2:] - box[:, :2], 0.0) + 3.0 * pitch  # the tables' margins
    if sum(float(np.sum(np.prod(sides, axis=1))) / e.cell_area for e in plan.elements) > cap:
        return None
    carrier = r.w._carrier
    parts = []
    for e in plan.elements:
        nd = _nodes(plan, e, fr, 0)
        lx, ly = _node_centres(fr, e, nd)
        x, y = _node_world(fr, e, nd.frame, lx, ly)
        rad = _inscribed(e, nd.fac, nd.asp if tilt else None)
        ok = ~nd.closed
        if nd.gone is not None:
            ok &= ~nd.gone
        if plan.per_square:  # a square's lattice has holes in its own square only
            ci, cj = carrier.cell_of(x, y)
            ok &= (ci == fr.si[nd.frame]) & (cj == fr.sj[nd.frame])
        ok &= r._cull(x, y, rad + margin)
        parts.append((x[ok], y[ok], rad[ok], nd.h[ok]))
    return tuple(np.concatenate([p[k] for p in parts]) for k in range(4))


def lattice_hole_rho(r: Any, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Distance from world points to the centre of the nearest open lattice hole (of the
    2 x 2 nodes round each point, per sub-lattice) over that hole's radius
    (``lattice_hole_list``'s disc), inf where none is near; a pure function of the world.
    Big holes are not told apart: a point is measured to its node's hole."""
    plan: _Plan = r.w.sf_plan
    sf = plan.film
    out = np.full(x.shape, np.inf)
    if x.size == 0:
        return out
    carrier = r.w._carrier
    if plan.per_square:
        si, sj = carrier.cell_of(x, y)
        c, s, ox, oy = _square_frames(plan, carrier, si, sj)
    else:
        c, s = math.cos(plan.angle), math.sin(plan.angle)
        ox, oy = plan.origin
        si = sj = np.zeros(x.size, np.int64)
    dx0, dy0 = x - ox, y - oy
    xx, yy = c * dx0 + s * dy0, -s * dx0 + c * dy0
    tilt = sf.hole_aspect[1] > 1.0
    for e in plan.elements:
        lx, ly = xx - e.off[0], yy - e.off[1]
        u = e.binv[0, 0] * lx + e.binv[0, 1] * ly
        v = e.binv[1, 0] * lx + e.binv[1, 1] * ly
        fu, fv = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        # each node's draws once, from a table of the nodes round the points, when one film's
        # nodes are fewer than the points (a view's pixels); else per point (the same values)
        tab = None
        if not plan.per_square:
            iu0, iv0 = int(fu.min()), int(fv.min())
            nv = int(fv.max()) - iv0 + 2
            nn = (int(fu.max()) - iu0 + 2) * nv
            if nn <= fu.size:
                k = np.arange(nn, dtype=np.int64)
                z = np.zeros(nn, dtype=np.int64)
                tab = _hole_nodes(plan, e, z, z, iu0 + k // nv, iv0 + k % nv, tilt)
        for a in (0, 1):
            for b in (0, 1):
                iu, iv = fu + a, fv + b
                if tab is None:
                    cx, cy, rad, shut = _hole_nodes(plan, e, si, sj, iu, iv, tilt)
                else:
                    k = (iu - iu0) * nv + (iv - iv0)
                    cx, cy, rad, shut = (q[k] for q in tab)
                rho = np.where(shut, np.inf, np.hypot(xx - cx, yy - cy) / rad)
                np.minimum(out, rho, out=out)
    return out


def _hole_nodes(
    plan: _Plan, e: _Element, si: np.ndarray, sj: np.ndarray, iu: np.ndarray, iv: np.ndarray,
    tilt: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Nodes' holes (``lattice_hole_rho``): lattice-frame centre (jitter included), the
    largest disc's radius inside each, and whether it is closed."""
    d = _node_draws(plan, e, si, sj, iu, iv)
    fac, jx, jy, shut, asp = d[0], d[1], d[2], d[3], d[9]
    cx = e.b[0, 0] * iu + e.b[0, 1] * iv + e.off[0] + jx
    cy = e.b[1, 0] * iu + e.b[1, 1] * iv + e.off[1] + jy
    return cx, cy, _inscribed(e, fac, asp if tilt else None), shut


@dataclass
class _Bigs:
    """Candidate big holes (unique nodes): centre (lattice frame), radius, polygon, and
    whether each opens (``_big_wins``)."""

    bx: np.ndarray
    by: np.ndarray
    rad: np.ndarray
    poly: np.ndarray
    wins: np.ndarray


def _near_big(
    plan: _Plan,
    e: _Element,
    si: np.ndarray,
    sj: np.ndarray,
    iu: np.ndarray,
    iv: np.ndarray,
    reach: float,
    px: np.ndarray | None = None,
    py: np.ndarray | None = None,
    margin: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, _Bigs]:
    """The big holes that open within ``reach`` (metres) of nodes (iu, iv) of squares
    (si, sj): per (node, big hole) pair the node's index and the big hole's (into the
    unique big holes, each decided once). Given points (px, py) (lattice frame), only
    the big holes within their radius plus ``margin`` of the point are decided and kept:
    the rest cannot matter to it, and deciding is the costly part."""
    sf = plan.film
    z = np.zeros(0)
    empty = (np.zeros(0, np.int64), np.zeros(0, np.int64), _Bigs(z, z, z, z, z.astype(bool)))
    if iu.size == 0:
        return empty
    oa, ob = _offsets(e, reach)
    k_all, h_all, ju_all, jv_all = [], [], [], []
    step = max(1, (1 << 21) // max(oa.size, 1))
    for at in range(0, iu.size, step):  # bounded memory: (points x window) at a time
        sl = slice(at, at + step)
        ju = iu[sl][:, None] + oa[None, :]
        jv = iv[sl][:, None] + ob[None, :]
        h = hash_ints(plan.k_node[e.k], si[sl][:, None], sj[sl][:, None], ju, jv)
        kk, mm = np.nonzero(_big_u(h) < sf.big_fraction)
        ok = _uniform_col(h[kk, mm], 6) >= sf.broken_fraction  # a broken node is no candidate
        kk, mm = kk[ok], mm[ok]
        k_all.append(kk + at)
        h_all.append(h[kk, mm])
        ju_all.append(ju[kk, mm])
        jv_all.append(jv[kk, mm])
    k = np.concatenate(k_all)
    if k.size == 0:
        return empty
    _, first, inv = np.unique(np.concatenate(h_all), return_index=True, return_inverse=True)
    usi, usj = si[k][first], sj[k][first]
    uju, ujv = np.concatenate(ju_all)[first], np.concatenate(jv_all)[first]
    d = _node_draws(plan, e, usi, usj, uju, ujv)
    bx = e.b[0, 0] * uju + e.b[0, 1] * ujv + e.off[0] + d[1]
    by = e.b[1, 0] * uju + e.b[1, 1] * ujv + e.off[1] + d[2]
    poly, rad = _big_polys(plan, e, _point_nodes(uju, ujv, d), np.arange(uju.size), bx, by)
    inv = inv.ravel()
    wins = np.zeros(uju.size, dtype=bool)
    if px is not None and py is not None:
        near = np.hypot(px[k] - bx[inv], py[k] - by[inv]) < rad[inv] + margin
        k, inv = k[near], inv[near]
    need = np.unique(inv)
    if need.size:
        wins[need] = _big_wins(plan, e, usi[need], usj[need], uju[need], ujv[need], bx[need],
                               by[need], rad[need], d[7][need])  # fmt: skip
    keep = wins[inv]  # only the pairs with a big hole that opens
    return k[keep], inv[keep], _Bigs(bx, by, rad, poly, wins)


def _big_u(h: np.ndarray) -> np.ndarray:
    """A node's big-hole uniform: the top 21 bits of its hash itself (no further mix, so a
    neighbourhood scan pays for the hash alone; the draws' columns are mixes of it)."""
    bits = np.asarray(h, dtype=np.uint64) >> np.uint64(43)
    return (bits.astype(np.float64) + 0.5) * (1.0 / (1 << 21))


def _uniform_col(h: np.ndarray, c: int) -> np.ndarray:
    """Column ``c`` of ``uniform_cols(h, n)`` (any n > c) alone: one mix, not n / 3."""
    j, s = divmod(c, 3)
    m = mix64(h + np.uint64((0xD1B54A32D192ED03 * (j + 1)) & ((1 << 64) - 1)))
    bits = (m >> np.uint64(21 * s)) & np.uint64((1 << 21) - 1)
    return (bits.astype(np.float64) + 0.5) * (1.0 / (1 << 21))


def _point_nodes(iu: np.ndarray, iv: np.ndarray, draws: Any) -> _Nodes:
    """A node table of the given nodes (their ``_node_draws``), one frame each (node i in
    frame i; empty index ranges: for points, not views)."""
    z = np.zeros(iu.size, np.int64)
    return _Nodes(z, z, z, z, z, np.arange(iu.size), iu, iv, *draws)


# ---------------------------------------------------------------------------------------------
# lacey nets and continuous films: rounded networks (``_supports_net``)
# ---------------------------------------------------------------------------------------------


def lacey_net(r: Any) -> None:
    """The lacey base's net (the films world's ``_support`` step for a lacey product): a
    rounded net (``_supports_net``) and, with ``lacey_big_um``, large round openings cut
    into it, a strand round each (``_foam``: a foam of small and large openings).
    ``r.sup_cov`` its coverage; ``r.sf_cells`` each pixel's cell of the net (None when
    unresolved), for the overlay's per-opening gaps."""
    plan: _Plan = r.w.sf_plan
    _square_scatter(r, plan)
    cov, cells = nets.coverage(r.g, plan.net)
    if plan.foam is not None:
        inside, ring = _foam(plan, r.X.ravel(), r.Y.ravel(), r.p)
        cov = (1.0 - (1.0 - cov * (1.0 - inside)) * (1.0 - ring)).astype(np.float32)
    r.sup_cov = r.sup_ok * cov
    r.sf_cells = cells
    r.hole_meta = dict(r.hole_meta, lacey_cell_nm=plan.net.cell_m / _NM,
                       lacey_mean_coverage=lacey_mean(plan))  # fmt: skip


#: Large openings of a foam under this many pixels across their spacing: their mean.
_FOAM_MIN_PX = 3.0


def _foam(plan: _Plan, x: np.ndarray, y: np.ndarray, p: float) -> tuple[np.ndarray, np.ndarray]:
    """(opening, rim strand) coverage of world points as pixel centres of size ``p`` (0: the
    exact rule at points): one candidate per cell of a world lattice of the foam's spacing,
    open with the foam's share, its disc and rim kept inside its cell (so the pixel's own
    cell decides); a one-pixel ramp across each circle (box-filtered annulus). Under
    ``_FOAM_MIN_PX`` pixels a spacing: their mean areas."""
    s, frac, lo, hi, rim = plan.foam
    if p > 0.0 and s < _FOAM_MIN_PX * p:
        a_open, a_rim = _foam_means(plan.foam)
        return np.full(x.size, a_open), np.full(x.size, a_rim)
    off = uniform_cols(hash_ints(plan.k_foam, 0), 2)[0]
    gu = x / s + off[0]
    gv = y / s + off[1]
    iu, iv = np.floor(gu).astype(np.int64), np.floor(gv).astype(np.int64)
    u = uniform_cols(hash_ints(plan.k_foam, iu, iv), 4)
    present = u[:, 0] < frac
    d = (lo + (hi - lo) * u[:, 1]) * s
    room = np.maximum(0.5 * s - 0.5 * d - rim - 0.02 * s, 0.0)
    cx = (iu + 0.5) * s + (2.0 * u[:, 2] - 1.0) * room
    cy = (iv + 0.5) * s + (2.0 * u[:, 3] - 1.0) * room
    dist = np.hypot(gu * s - cx, gv * s - cy)
    big_r = 0.5 * d
    if p <= 0.0:
        inside = (dist < big_r) & present
        ring = (dist >= big_r) & (dist < big_r + rim) & present
        return inside.astype(np.float64), ring.astype(np.float64)
    a = np.clip(0.5 + (big_r - dist) / p, 0.0, 1.0)
    b = np.clip(0.5 + (big_r + rim - dist) / p, 0.0, 1.0)
    # a rim narrower than a pixel keeps its area (the box filter of the annulus)
    lo_e = np.maximum(dist - 0.5 * p, big_r)
    hi_e = np.minimum(dist + 0.5 * p, big_r + rim)
    ring = np.clip((hi_e - lo_e) / p, 0.0, 1.0)
    ring = np.where(rim < p, ring, b - a)
    return np.where(present, a, 0.0), np.where(present, ring, 0.0)


@lru_cache(maxsize=256)
def _foam_means(foam: tuple[float, float, float, float, float]) -> tuple[float, float]:
    """The foam's mean opening and rim areas per unit area (its diameters uniform)."""
    s, frac, lo, hi, rim = foam
    d = (lo + (hi - lo) * (np.arange(256) + 0.5) / 256) * s
    a_open = frac * float(np.mean(math.pi * d * d / 4.0)) / (s * s)
    a_rim = frac * float(np.mean(math.pi * ((d / 2 + rim) ** 2 - (d / 2) ** 2))) / (s * s)
    return a_open, a_rim


def lacey_mean(plan: _Plan) -> float:
    """The lacey base's mean coverage (the net, the foam's openings and rims)."""
    m = nets.mean_coverage(plan.net)
    if plan.foam is None:
        return m
    a_open, a_rim = _foam_means(plan.foam)
    return 1.0 - (1.0 - m * (1.0 - a_open)) * (1.0 - a_rim)


def in_lacey(r: Any, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Whether world points lie off the lacey base's net (the film is free there): the
    films world's ``_suspended`` for a lacey product. A pure function of the world."""
    plan: _Plan = r.w.sf_plan
    on, _ = nets.on_net(plan.net, x, y)
    if plan.foam is not None:
        inside, ring = _foam(plan, np.ravel(x), np.ravel(y), 0.0)
        on = (on & (inside.reshape(on.shape) < 0.5)) | (ring.reshape(on.shape) > 0.5)
    return ~on


def after_support(r: Any) -> None:
    """After the support step: the per-square thickness scatter of a non-lattice product, a
    continuous film's grains and voids, and the product's name on the support's attrs."""
    plan: _Plan = r.w.sf_plan
    sf = plan.film
    if sf.base != "lattice":
        r.hole_meta = dict(r.hole_meta, product=sf.name)
        if sf.base != "lacey":  # the lattice and lacey steps rescale it themselves
            _square_scatter(r, plan)
    if plan.voids is None or not np.any(r.sup_ok > 0):
        return
    void, factor = _grains(r.g, plan)
    r.sup_cov = (r.sup_cov * (1.0 - void)).astype(np.float32)
    r.sup_factor = (r.sup_factor * factor).astype(np.float32)
    r.hole_meta = dict(r.hole_meta, grain_nm=sf.grain_nm, void_fraction=sf.void_fraction)


def _grains(g: Grid, plan: _Plan) -> tuple[np.ndarray, np.ndarray]:
    """(void coverage, grain thickness factor), flat: rounded islands (the cells of a
    ``_supports_net`` net) with void channels along ``void_fraction`` of their boundaries,
    widening where three meet; each island ``1 + grain_cv`` x U(-sqrt 3, sqrt 3) thick.
    Islands under ``_supports_net.MIN_CELL_PX`` pixels: the voids' mean, a factor of 1."""
    sf = plan.film
    void, cells = nets.coverage(g, plan.voids)
    if cells is None:
        return void, np.ones(void.size, np.float32)
    u = nets.cell_uniform(cells, _CELL_SALT_GRAIN)
    fac = 1.0 + sf.grain_cv * math.sqrt(3.0) * (2.0 * u - 1.0)
    return void, np.maximum(fac, 0.0).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# the overlay sheet
# ---------------------------------------------------------------------------------------------


def compose(r: Any, amounts: dict[str, np.ndarray]) -> None:
    """The overlay's amounts (sheet, patches, lines, adsorbate) and instances, and the
    holes it covers (the films world's ``_compose`` hook)."""
    plan: _Plan = r.w.sf_plan
    sf = plan.film
    if sf.overlay == "none":
        return
    ov = _Overlay(r, plan)
    ov.run(amounts)


def _drawn(lo_um: float, hi_um: float, p: float) -> bool:
    """Whether a size band is drawn feature by feature at pixel ``p`` (metres)."""
    return hi_um * _UM >= _OVERLAY_DRAW_PX * p


class _Overlay:
    """One view of the overlay sheet."""

    def __init__(self, r: Any, plan: _Plan) -> None:
        self.r = r
        self.plan = plan
        self.sf = plan.film
        self.w = r.w
        self.children: list[tuple] = []

    def run(self, amounts: dict[str, np.ndarray]) -> None:
        r, sf = self.r, self.sf
        st = r.st
        cell = r.cell_px.ravel()
        incell = cell >= 0
        # per square: the sheet there or not, and its sheets (layers)
        u = uniform_cols(hash_ints(self.plan.k_overlay, st.i, st.j), 2)
        has = st.valid & (u[:, 0] >= sf.overlay_square_missing)
        lay = _int_uniform(u[:, 1], int(sf.overlay_layers[0]), int(sf.overlay_layers[1]))
        k = np.where(incell, cell, 0)
        here = (incell & has[k]).astype(np.float64) * r.d_out.ravel()
        self.here = here
        self.layers = np.where(incell, lay[k], 0).astype(np.float64)
        self.ov_id = self.w.ids("sf_overlay", st.i, st.j)
        for q in np.flatnonzero(st.valid):
            r.parent_of[int(self.ov_id[q])] = int(r.sq_id[q])
        gap = self._cell_gaps() if sf.overlay_gaps == "cells" else self._gaps()
        pores = self._pores()
        self.presence = here * (1.0 - gap) * (1.0 - pores)
        r.sf_overlay_presence = self.presence  # contamination marks settle on it
        self._instances(has, lay)
        extra = self._patches()
        line_mass = self._lines()
        texture = 1.0
        if sf.overlay_mottle_cv > 0.0:
            seed = int(hash_key(self.plan.k_overlay, "mottle") & 0x7FFFFFFF)
            texture = mottle(r.g, seed, sf.overlay_mottle_um * _UM, sf.overlay_mottle_cv, 3)
        if sf.overlay == "aC":
            amount = sf.overlay_nm * self.presence * texture
        else:
            amount = (self.layers + extra) * self.presence * texture + line_mass
        phase = _OVERLAY_PHASE[sf.overlay]
        self._add(amounts, phase, amount)
        if sf.overlay != "aC":
            self._add(amounts, "hydrocarbon", r.s.adsorbate_nm_per_sheet * self.presence)
        self._flush_children()
        self._covered_holes()

    # --- helpers ---

    def _add(self, amounts: dict[str, np.ndarray], key: str, arr: np.ndarray) -> None:
        if not np.any(arr):
            return
        a = arr.reshape(self.r.shape).astype(np.float32)
        amounts[key] = amounts[key] + a if key in amounts else a

    def _square_of(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(overlay id, has the sheet) of the squares holding world points."""
        ci, cj = self.w._carrier.cell_of(x, y)
        u = uniform_cols(hash_ints(self.plan.k_overlay, ci, cj), 2)
        valid = self.w._carrier.cell_valid(ci, cj)
        ids = self.w.ids("sf_overlay", ci, cj)
        sq = self.w.ids("square", ci, cj)
        for a, b in zip(ids.tolist(), sq.tolist(), strict=True):
            self.r.parent_of.setdefault(a, b)
            self.r.parent_of.setdefault(b, self.r.grid_id)
        return ids, valid & (u[:, 0] >= self.sf.overlay_square_missing)

    def _tiles(self, reach: float) -> tuple[np.ndarray, np.ndarray, float]:
        b = self.r.g.world_bounds(reach)
        tx, ty = tiles_overlapping(b, TILE_M)
        return tx, ty, (b[2] - b[0]) * (b[3] - b[1])

    # --- gaps (tears of the sheet) ---

    def _gaps(self) -> np.ndarray:
        """Hexagonal tears, a Boolean model in octave bands of their size (``_bands``):
        bands that reach ``_OVERLAY_DRAW_PX`` pixels drawn, the rest their mean."""
        r, sf, plan = self.r, self.sf, self.plan
        n = r.npix
        if sf.overlay_coverage >= 1.0:
            return np.zeros(n)
        cov = np.zeros(n)
        mean_lam_a = 0.0
        for kb, (lo, hi, share, area) in enumerate(plan.gap_bands):
            rate = plan.gap_rate * share
            reach = hi * _UM / 2 / math.cos(math.pi / 6)
            tx, ty, view = self._tiles(reach)
            if not _drawn(lo, hi, r.p) or rate * view > _MAX_OVERLAY_FEATURES:
                mean_lam_a += rate * area
                continue
            x, y, u, h = r._draw(f"sf_gap{kb}", tx, ty, rate, 8)
            rad = log_uniform(u[:, 0], lo, hi) * _UM / 2
            vis = r._cull(x, y, rad / math.cos(math.pi / 6))
            x, y, u, h, rad = x[vis], y[vis], u[vis], h[vis], rad[vis]
            if x.size == 0:
                continue
            rough = sf.overlay_roughness
            verts = _hexagons(x, y, u[:, 1] * math.pi / 3,
                              rad[:, None] * (1.0 - rough + rough * u[:, 2:8]))  # fmt: skip
            ext = 2 * rad / math.cos(math.pi / 6) / r.p
            area_um2 = np.abs(_shoelace(verts)) / _UM**2
            ids = instance_ids(h)
            owner, ok = self._square_of(x, y)
            want = _largest(ok & (ext >= RESOLVE_PX), area_um2)
            for q, pix, cv in _cover_hexes(r, verts, ext, np.ones(x.size), cov, want):
                if ok[q]:
                    attrs = {"area_um2": float(area_um2[q]), "support_layer": 1}
                    self.children.append((int(ids[q]), int(owner[q]), "tear", attrs, pix, cv,
                                          None))  # fmt: skip
        drawn = np.minimum(cov, 1.0)
        return 1.0 - (1.0 - drawn) * math.exp(-mean_lam_a)

    def _cell_gaps(self) -> np.ndarray:
        """On a lacey base: the sheet is missing from whole openings of the net (it tears
        across an opening and draws back to the strands), ``1 - overlay_coverage`` of them;
        a missing opening is a ``tear`` (``kind = "missing_cell"``) once resolved."""
        r, sf = self.r, self.sf
        miss = 1.0 - sf.overlay_coverage
        cells = getattr(r, "sf_cells", None)
        if cells is None or miss <= 0.0:
            return np.full(r.npix, miss)
        u = nets.cell_uniform(cells, _CELL_SALT_SHEET)
        gap = (u < miss).astype(np.float64)
        if self.plan.net.cell_m >= RESOLVE_PX * r.p:
            sel = np.flatnonzero((gap > 0) & (r.cell_px.ravel() >= 0))
            if sel.size:
                order = np.argsort(cells[sel], kind="stable")
                sel = sel[order]
                ck = cells[sel]
                cut = np.flatnonzero(np.diff(ck)) + 1
                starts = np.concatenate([[0], cut])
                ends = np.concatenate([cut, [sel.size]])
                if starts.size > _MAX_OVERLAY_LABELS:  # the largest openings
                    big = np.argsort(-(ends - starts), kind="stable")[:_MAX_OVERLAY_LABELS]
                    starts, ends = starts[big], ends[big]
                keys = ck[starts]
                ids = instance_ids(np.asarray(keys, dtype=np.int64).view(np.uint64)
                                   ^ np.uint64(0x7EA2))  # fmt: skip
                x, y = r.X.ravel()[sel[starts]], r.Y.ravel()[sel[starts]]
                owner, ok = self._square_of(x, y)
                for q in range(starts.size):
                    if ok[q]:
                        pix = sel[starts[q] : ends[q]]
                        attrs = {"kind": "missing_cell", "support_layer": 1,
                                 "area_um2": float(pix.size * r.p * r.p / _UM**2)}  # fmt: skip
                        self.children.append((int(ids[q]), int(owner[q]), "tear", attrs, pix,
                                              np.ones(pix.size), None))  # fmt: skip
        return gap

    # --- pores (GO) ---

    def _pores(self) -> np.ndarray:
        """Pores (discs), a Boolean model: drawn where the largest reach
        ``_OVERLAY_DRAW_PX`` pixels (and are few enough), else their mean."""
        r, sf = self.r, self.sf
        n = r.npix
        rate = sf.overlay_pore_per_um2 / (_UM * _UM)
        if rate <= 0.0:
            return np.zeros(n)
        lo, hi = (v * _NM for v in sf.overlay_pore_nm)
        # a log-uniform diameter: E[d^2] = (hi^2 - lo^2) / (2 ln(hi / lo))
        mean_d2 = (hi * hi - lo * lo) / (2.0 * math.log(hi / lo)) if hi > lo else lo * lo
        mean_area = math.pi / 4 * mean_d2
        b = r.g.world_bounds(hi)
        area = (b[2] - b[0]) * (b[3] - b[1])
        if rate * area > _MAX_OVERLAY_FEATURES or hi < _OVERLAY_DRAW_PX * r.p:
            return np.full(n, 1.0 - math.exp(-rate * mean_area))
        tx, ty = tiles_overlapping(b, _PORE_TILE_M)
        x, y, u, _ = r._draw("sf_pore", tx, ty, rate, 1, _PORE_TILE_M)
        d = log_uniform(u[:, 0], lo, hi)
        vis = r._cull(x, y, d / 2)
        if not np.any(vis):
            return np.zeros(n)
        return raster.discs_coverage(r.g, x[vis], y[vis], d[vis] / 2).ravel().astype(np.float64)

    # --- the overlay instance per square ---

    def _instances(self, has: np.ndarray, lay: np.ndarray) -> None:
        r, sf = self.r, self.sf
        cell = r.cell_px.ravel()
        sel = np.flatnonzero((cell >= 0) & (self.presence > 1e-6) & (r.open_flat > 1e-6))
        if sel.size == 0:
            return
        order = np.argsort(cell[sel], kind="stable")
        sel = sel[order]
        cs = cell[sel]
        bounds = np.searchsorted(cs, np.arange(r.ni * r.nj + 1))
        cls = _OVERLAY_CLASS[sf.overlay]
        for q in np.flatnonzero(np.diff(bounds) > 0):
            a, b = bounds[q], bounds[q + 1]
            attrs: dict[str, Any] = {
                "overlay": 1,
                "phase": _OVERLAY_PHASE[sf.overlay],
                "product": sf.name,
                "coverage": sf.overlay_coverage,
            }
            if sf.overlay == "aC":
                attrs["thickness_nm"] = sf.overlay_nm
            else:
                attrs["layers"] = int(lay[q])
            pix = sel[a:b]
            r._defer(int(self.ov_id[q]), int(r.sq_id[q]), cls, attrs, pix, self.presence[pix])

    def _flush_children(self) -> None:
        """Hold every child (gap, patch, line) for the world's flush, its weights masked by
        where the sheet is in one pass (the flush drops what that leaves empty); a tear is
        where the sheet is NOT, so it is masked by the square having the sheet only."""
        if not self.children:
            return
        sizes = np.array([c[4].size for c in self.children])
        pix = np.concatenate([c[4] for c in self.children])
        w = np.concatenate([np.asarray(c[5], dtype=np.float64) for c in self.children])
        tear = np.repeat(np.array([c[2] == "tear" for c in self.children]), sizes)
        mask = np.where(tear, self.here[pix], self.presence[pix])
        w = np.minimum(w * mask, 1.0)
        ends = np.cumsum(sizes)
        starts = ends - sizes
        # at most _MAX_OVERLAY_LABELS of a class labelled in a view: the largest (by their
        # in-view weight), as the world caps its boxed features
        keep = np.ones(sizes.size, dtype=bool)
        size = np.add.reduceat(np.abs(w), starts) if w.size else np.zeros(0)
        cls_of = np.array([c[2] for c in self.children])
        for cls in np.unique(cls_of):
            k = np.flatnonzero(cls_of == cls)
            if k.size > _MAX_OVERLAY_LABELS:
                keep[k] = False
                keep[k[np.argsort(-size[k], kind="stable")[:_MAX_OVERLAY_LABELS]]] = True
        r = self.r
        for q in np.flatnonzero(keep & (sizes > 0)):
            iid, parent, cls, attrs, _, _, own = self.children[q]
            p = pix[starts[q] : ends[q]]
            if own is not None:
                # the material it adds where the sheet is (``types.Instance.own``): the
                # labels score its own contrast, not the structured support's under it
                own = {k: (np.asarray(v) * self.presence[p]).astype(np.float32)
                       for k, v in own.items()}  # fmt: skip
            r.parent_of[iid] = parent
            r._defer(iid, parent, cls, attrs, p, w[starts[q] : ends[q]], False, own)

    # --- multilayer patches ---

    def _patches(self) -> np.ndarray:
        """Patches of extra sheets (``overlay_patch_layers``), in octave bands of their size:
        drawn and labelled with the sheet's class (``patch = 1``, ``layers``,
        ``extra_layers``), or their mean."""
        r, sf, plan = self.r, self.sf, self.plan
        n = r.npix
        extra = np.zeros(n)
        rate_all = sf.overlay_patch_per_100um2 * _PER_100UM2
        if rate_all <= 0.0 or sf.overlay == "aC":
            return extra
        cls = _OVERLAY_CLASS[sf.overlay]
        phase = _OVERLAY_PHASE[sf.overlay]
        mean = 0.0
        for kb, (lo, hi, share, area) in enumerate(plan.patch_bands):
            rate = rate_all * share
            reach = hi * _UM / 2 / math.cos(math.pi / 6)
            tx, ty, view = self._tiles(reach)
            if not _drawn(lo, hi, r.p) or rate * view > _MAX_OVERLAY_FEATURES:
                mean += rate * area * plan.patch_mean_layers
                continue
            x, y, u, h = r._draw(f"sf_patch{kb}", tx, ty, rate, 9)
            rad = log_uniform(u[:, 0], lo, hi) * _UM / 2
            vis = r._cull(x, y, rad / math.cos(math.pi / 6))
            x, y, u, h, rad = x[vis], y[vis], u[vis], h[vis], rad[vis]
            if x.size == 0:
                continue
            rough = sf.overlay_roughness
            verts = _hexagons(x, y, u[:, 1] * math.pi / 3,
                              rad[:, None] * (1.0 - rough + rough * u[:, 2:8]))  # fmt: skip
            add = _int_uniform(u[:, 8], *(int(v) for v in sf.overlay_patch_layers)).astype(float)
            ext = 2 * rad / math.cos(math.pi / 6) / r.p
            area_um2 = np.abs(_shoelace(verts)) / _UM**2
            ids = instance_ids(h)
            owner, _ = self._square_of(x, y)
            base = self._layers_at(x, y)
            want = _largest(ext >= RESOLVE_PX, area_um2)
            for q, pix, cv in _cover_hexes(r, verts, ext, add, extra, want):
                attrs = {
                    "patch": 1,
                    "layers": int(base[q] + add[q]),
                    "extra_layers": int(add[q]),
                    "area_um2": float(area_um2[q]),
                    "phase": phase,
                    "support_layer": 1,
                }
                own = {phase: add[q] * cv}
                self.children.append((int(ids[q]), int(owner[q]), cls, attrs, pix, cv, own))
        return extra + mean

    # --- wrinkles and pleats ---

    def _lines(self) -> np.ndarray:
        """Wrinkles and pleat folds of the sheet, in octave bands of their length: their
        mass (layers, masked by where the sheet is) per pixel, drawn or as their mean; the
        drawn ones' instances join the children."""
        r, sf = self.r, self.sf
        n = r.npix
        out = np.zeros(n)
        if sf.overlay == "aC":
            return out
        batches: list[_LineBatch] = []
        metas: list[tuple] = []
        first = 0
        lay_mean = 0.5 * (sf.overlay_layers[0] + sf.overlay_layers[1])
        turn = math.radians(sf.overlay_wrinkle_turn_deg)
        width3 = sf.overlay_wrinkle_width_nm * _NM
        # wrinkles: a few segments turning a little, a standing ridge of height h (2 h film)
        rate_all = sf.overlay_wrinkle_per_100um2 * _PER_100UM2
        hlo, hhi = sf.overlay_wrinkle_nm
        mean_h = (hhi - hlo) / math.log(hhi / hlo) * _NM if hhi > hlo else hlo * _NM
        for kb, (lo, hi, share) in enumerate(_bands(*sf.overlay_wrinkle_um) if rate_all else []):
            rate = rate_all * share
            tx, ty, view = self._tiles(0.6 * hi * _UM)
            if not _drawn(lo, hi, r.p) or rate * view > _MAX_OVERLAY_FEATURES:
                mean_len = (hi - lo) / math.log(hi / lo) * _UM if hi > lo else lo * _UM
                out += rate * mean_len * 2.0 * mean_h * lay_mean * self.presence
                continue
            x, y, u, h = r._draw(f"sf_wrinkle{kb}", tx, ty, rate, 3 + _WRINKLE_SEGMENTS)
            length = log_uniform(u[:, 0], lo, hi) * _UM
            vis = r._cull(x, y, 0.6 * length)
            x, y, u, h, length = x[vis], y[vis], u[vis], h[vis], length[vis]
            if not x.size:
                continue
            hgt = log_uniform(u[:, 1], hlo, hhi) * _NM
            verts = _polylines(x, y, u[:, 2] * 2 * math.pi, u[:, 3:], length, turn)
            owner, _ = self._square_of(x, y)
            lay = self._layers_at(x, y)
            mass = 2.0 * hgt * lay
            ids = instance_ids(h)
            m = x.size
            batches.append(
                _LineBatch(
                    verts, mass, np.full(m, width3), np.zeros(m), lay,
                    lambda i, hg=hgt: raster.wrinkle_profile(float(hg[i]), width3), True,
                    ids, owner, _largest(length / r.p >= RESOLVE_PX, length),
                    lambda i: ("wrinkle", {}), first,
                )
            )  # fmt: skip
            for i in range(m):
                metas.append((
                    "wrinkle",
                    {"height_nm": float(hgt[i]) / _NM, "length_nm": float(length[i]) / _NM,
                     "line_mass_layer_nm": float(mass[i]) / _NM, "line": 1,
                     "support_layer": 1},
                ))  # fmt: skip
            first += m
        rate_all = sf.overlay_fold_per_100um2 * _PER_100UM2
        wlo, whi = sf.overlay_fold_width_um
        mean_w = (whi - wlo) / math.log(whi / wlo) * _UM if whi > wlo else wlo * _UM
        for kb, (lo, hi, share) in enumerate(_bands(*sf.overlay_fold_um) if rate_all else []):
            rate = rate_all * share
            tx, ty, view = self._tiles(0.5 * hi * _UM + whi * _UM)
            if not _drawn(lo, hi, r.p) or rate * view > _MAX_OVERLAY_FEATURES:
                mean_len = (hi - lo) / math.log(hi / lo) * _UM if hi > lo else lo * _UM
                out += rate * mean_len * 2.0 * mean_w * lay_mean * self.presence
                continue
            x, y, u, h = r._draw(f"sf_fold{kb}", tx, ty, rate, 3)
            length = log_uniform(u[:, 0], lo, hi) * _UM
            width = log_uniform(u[:, 1], wlo, whi) * _UM
            vis = r._cull(x, y, 0.5 * length + width)
            x, y, u, h = x[vis], y[vis], u[vis], h[vis]
            length, width = length[vis], width[vis]
            if not x.size:
                continue
            th = u[:, 2] * math.pi
            dx, dy = 0.5 * length * np.cos(th), 0.5 * length * np.sin(th)
            verts = np.stack(
                [np.stack([x - dx, y - dy], 1), np.stack([x + dx, y + dy], 1)], axis=1
            )
            owner, _ = self._square_of(x, y)
            lay = self._layers_at(x, y)
            mass = 2.0 * width * lay
            ids = instance_ids(h)
            m = x.size
            batches.append(
                _LineBatch(
                    verts, mass, width, np.zeros(m), 2.0 * lay,
                    lambda i, wd=width: raster.ramp_profile(float(wd[i]), 1.0), True,
                    ids, owner,
                    _largest(np.maximum(length, width) / r.p >= RESOLVE_PX, length),
                    lambda i: ("fold", {}), first,
                )
            )  # fmt: skip
            for i in range(m):
                metas.append((
                    "fold",
                    {"form": "pleat", "width_nm": float(width[i]) / _NM,
                     "length_nm": float(length[i]) / _NM,
                     "line_mass_layer_nm": float(mass[i]) / _NM, "line": 1,
                     "support_layer": 1},
                ))  # fmt: skip
            first += m
        if not batches:
            return out
        flat, mass_px, cov, li = _deposit_lines(r.g, batches)
        if flat.size == 0:
            return out
        out += np.bincount(flat, mass_px * self.presence[flat], minlength=n)
        ids = np.concatenate([b.ids for b in batches]).astype(np.int64)
        parents = np.concatenate([b.parents for b in batches]).astype(np.int64)
        label = np.concatenate([b.label for b in batches])
        sel = np.flatnonzero(label[li])
        if sel.size:
            key = li[sel].astype(np.int64) * n + flat[sel]
            uk, inv = np.unique(key, return_inverse=True)
            cv = np.bincount(inv, cov[sel])
            mv = np.maximum(np.bincount(inv, mass_px[sel]), 0.0)
            line, pix = uk // n, uk % n
            cut = np.flatnonzero(np.diff(line)) + 1
            phase = _OVERLAY_PHASE[sf.overlay]
            for a, b in zip(np.concatenate([[0], cut]), np.concatenate([cut, [line.size]]),
                            strict=True):  # fmt: skip
                q = int(line[a])
                cls, attrs = metas[q]
                own = {phase: mv[a:b]}
                self.children.append(
                    (int(ids[q]), int(parents[q]), cls, attrs, pix[a:b], cv[a:b], own)
                )
        return out

    def _layers_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The sheet's layers at world points (its square's draw)."""
        ci, cj = self.w._carrier.cell_of(x, y)
        u = uniform_cols(hash_ints(self.plan.k_overlay, ci, cj), 2)
        sf = self.sf
        return _int_uniform(u[:, 1], int(sf.overlay_layers[0]), int(sf.overlay_layers[1])).astype(
            np.float64
        )

    # --- holes under the sheet ---

    def _covered_holes(self) -> None:
        """A hole under the sheet says so: ``covered_by`` and the share of it covered."""
        r = self.r
        cls = _OVERLAY_CLASS[self.sf.overlay]
        q = [k for k, d in enumerate(r.deferred) if d[2] == "hole"]
        if not q:
            return
        sizes = np.array([r.deferred[k][4].size for k in q])
        keep = sizes > 0
        frac = np.zeros(len(q))
        if np.any(keep):
            pix = np.concatenate([r.deferred[k][4] for k in q])
            w = np.abs(np.concatenate([np.asarray(r.deferred[k][5], dtype=np.float64)
                                       for k in q]))  # fmt: skip
            starts = (np.cumsum(sizes) - sizes)[keep]
            tot = np.add.reduceat(w, starts)
            cov = np.add.reduceat(w * self.presence[pix], starts)
            frac[keep] = np.where(tot > 0.0, cov / np.where(tot > 0.0, tot, 1.0), 0.0)
        for k, f in zip(q, frac.tolist(), strict=True):
            d = r.deferred[k]
            attrs = dict(d[3], covered_by=cls, covered_fraction=f)
            r.deferred[k] = (d[0], d[1], d[2], attrs, *d[4:])


# ---------------------------------------------------------------------------------------------
# the film's lines record their own material
# ---------------------------------------------------------------------------------------------


def line_own(
    r: Any,
    flat: np.ndarray,
    mass: np.ndarray,
    li: np.ndarray,
    masked: np.ndarray,
    keep: np.ndarray,
) -> None:
    """Every line instance of the film (wrinkles, scrolls, ...) whose pieces all ADD film
    records that film and its adsorbate as its own material (``types.Instance.own``): on a
    structured support (a holey gold foil, a lacey net, a lattice finer than the label
    size) its ring holds far more contrast than a graphene wrinkle makes, and the labels
    would credit the line with it. A line that also removes film (a flap fold's vacated
    strip) keeps its ring score (own material is never negative)."""
    if flat.size == 0 or not r.lines:
        return
    ids = np.concatenate([b.ids for b in r.lines]).astype(np.int64)
    label = np.concatenate([b.label for b in r.lines])
    sel = np.flatnonzero(label[li])
    if sel.size == 0:
        return
    uid, line_inst = np.unique(ids, return_inverse=True)
    f = flat[sel]
    m = np.where(masked[li[sel]], mass[sel] * keep[f], mass[sel])
    neg = np.zeros(uid.size, dtype=bool)
    neg[line_inst[li[sel][m < 0.0]]] = True
    key = line_inst[li[sel]].astype(np.int64) * r.npix + f
    uk, inv = np.unique(key, return_inverse=True)
    mk = np.bincount(inv, m)
    o = uk // r.npix
    starts = np.searchsorted(o, np.arange(uid.size))
    ends = np.searchsorted(o, np.arange(uid.size), side="right")
    s = r.s
    hydro_per = s.adsorbate_nm_per_sheet / float(r.w.layers)
    pos = {int(v): k for k, v in enumerate(uid.tolist())}
    for inst in r.instances:
        k = pos.get(inst.id)
        if k is None or neg[k] or getattr(inst, "own", None):
            continue
        a, b = starts[k], ends[k]
        if b <= a:
            continue
        pix = uk[a:b] % r.npix
        at = np.minimum(np.searchsorted(pix, inst.pixels), pix.size - 1)
        film = np.where(pix[at] == inst.pixels, np.maximum(mk[a:b][at], 0.0), 0.0)
        if not np.any(film > 0.0):
            continue
        own = {s.film_phase: film.astype(np.float32)}
        if hydro_per > 0.0:
            own["hydrocarbon"] = (film * hydro_per).astype(np.float32)
        inst.own = own


def _largest(want: np.ndarray, size: np.ndarray, cap: int = 0) -> np.ndarray:
    """``want`` cut to its ``cap`` (default ``_MAX_OVERLAY_LABELS``) largest by ``size``."""
    cap = cap or _MAX_OVERLAY_LABELS
    k = np.flatnonzero(want)
    if k.size <= cap:
        return want
    out = np.zeros(want.shape, dtype=bool)
    out[k[np.argsort(-size[k], kind="stable")[:cap]]] = True
    return out


def _cover_hexes(
    r: Any,
    verts: np.ndarray,
    ext: np.ndarray,
    weight: np.ndarray,
    dense: np.ndarray,
    want: np.ndarray,
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Polygons (n, m, 2) of ``ext`` pixels across into ``dense`` (coverage x weight): from
    ``_VEC_HEX_MAX_PX`` one by one, from ``RESOLVE_PX`` in vectorised groups of similar size
    (at most ``_VEC_HEX_CELLS`` window pixels a group), both exact, smaller ones as
    view-aligned boxes of their area. Returns (index, pixels, coverage) of the resolved ones
    ``want`` marks, for their labels."""
    out: list[tuple[int, np.ndarray, np.ndarray]] = []
    for k in np.flatnonzero(ext >= _VEC_HEX_MAX_PX):
        pix, cv = raster.polygon_coverage(r.g, verts[k])
        if pix.size:
            dense[pix] += weight[k] * cv
            if want[k]:
                out.append((int(k), pix, cv))
    mid = np.flatnonzero((ext >= RESOLVE_PX) & (ext < _VEC_HEX_MAX_PX))
    lo = RESOLVE_PX
    while lo < _VEC_HEX_MAX_PX:
        grp = mid[(ext[mid] >= lo) & (ext[mid] < 2 * lo)]
        chunk = max(1, int(_VEC_HEX_CELLS // (2 * lo + 2) ** 2))
        lo *= 2
        for at in range(0, grp.size, chunk):
            part = grp[at : at + chunk]
            flat, cov, valid = _polys_coverage(r.g, [verts[k] for k in part])
            raster.accumulate(dense, flat[valid], (cov * weight[part][:, None])[valid])
            for q in np.flatnonzero(want[part] & valid.any(axis=1)):
                v = valid[q]
                out.append((int(part[q]), flat[q][v], cov[q][v]))
    small = np.flatnonzero(ext < RESOLVE_PX)
    if small.size:
        c = _centroids(verts[small])
        side = np.sqrt(np.abs(_shoelace(verts[small])))
        flat, cv, valid = _box_windows(r.g, c[:, 0], c[:, 1], side)
        raster.accumulate(dense, flat[valid], (cv * weight[small][:, None])[valid])
    return out


def _polylines(
    x: np.ndarray,
    y: np.ndarray,
    heading: np.ndarray,
    turns: np.ndarray,
    length: np.ndarray,
    turn_rad: float,
) -> np.ndarray:
    """Polylines (n, segments + 1, 2) centred on (x, y): ``turns`` uniforms bend each segment
    by up to +- ``turn_rad``."""
    n, k = turns.shape
    ang = heading[:, None] + np.cumsum((turns - 0.5) * 2.0 * turn_rad, axis=1)
    step = (length / k)[:, None]
    seg = np.stack([np.cos(ang) * step, np.sin(ang) * step], axis=-1)
    pts = np.concatenate([np.zeros((n, 1, 2)), np.cumsum(seg, axis=1)], axis=1)
    pts += (np.stack([x, y], axis=1) - pts.mean(axis=1))[:, None, :]
    return pts


# ---------------------------------------------------------------------------------------------
# the support at its own thickness (imaging)
# ---------------------------------------------------------------------------------------------


def footprints(r: Any) -> list[Footprint]:
    """The support where it covers part of a pixel, as a footprint at its own thickness
    (``worlds.base.Footprint``): a pixel holding a share c of a 45 nm gold foil and 1 - c
    of hole transmits c T(foil) + (1 - c) T(none), not T(c x foil). Averaging the mass
    first made a HexAuFoil square 6.7x too dark in an atlas view; with this the square's mean
    transmission holds at every pixel size. The films world's map carries it (its ``render`` hook);
    no product, no footprints."""
    plan = getattr(r.w, "sf_plan", None)
    sup = getattr(r, "sf_support", None)
    if plan is None or sup is None or r.s.support == "none":
        return []
    sup = np.asarray(sup).ravel()
    c = np.clip(r.sup_cov * (1.0 - r.broken_cov), 0.0, 1.0)
    pix = np.flatnonzero((c > 1e-6) & (c < 1.0 - 1e-6) & (sup > 0.0))
    if pix.size == 0:
        return []
    amount = sup[pix].astype(np.float32)
    return [Footprint(pix.astype(np.int64), c[pix].astype(np.float32),
                      {r.w.support_phase: amount})]  # fmt: skip


__all__ = [
    "SUPPORT_CLASS",
    "SUPPORT_MATERIALS",
    "SupportFilm",
    "after_support",
    "apply_to_spec",
    "compose",
    "extra_phases",
    "fold_dotted",
    "footprints",
    "governed_fields",
    "in_holes",
    "in_lacey",
    "init_world",
    "keeps_catalogue",
    "key_problem",
    "lacey_net",
    "lattice_hole_list",
    "lattice_hole_radius",
    "lattice_hole_rho",
    "lattice_holes",
    "lattice_plan",
    "line_own",
    "yield_to_overrides",
]
