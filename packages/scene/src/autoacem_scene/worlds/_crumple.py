"""Crumpled suspended film: a fold network per hole, a taut rim band, openings.

Added to the films world (``worlds/films_on_grid.py``, run from ``worlds/_tmd.py``) for
monolayer MoS2 over the 2 um holes of a perforated SiNx membrane. STEM HAADF
frames show the film over a hole as a draped, crumpled sheet: sharp, bright, knotted fold lines
(folds and collapsed wrinkles, many layers in projection) bounding faint multilayer facets that
step in level across them, dense knotted clusters, small polygonal tears to vacuum, a taut band
inside the rim whose ridges run radially, and a few ridges running on across the rim. Every
number is a ``FilmsOnGridSpec`` field (``crumple_net_*``, ``crumple_rim_*``,
``crumple_open_*``) with a neutral default; with them at their defaults nothing here runs and
the world is bit for bit the one before.

The ridge network of one hole (``hole_nets``)
---------------------------------------------

A planar crease network grown in birth order (a Gilbert-type process: ridges grow until they
meet an earlier one, as creases in a crumpled sheet end on each other):

- creases: seeds over the hole with density 1 + kappa exp(-|x - c|^2 / (2 s^2 R^2))
  (``centre_ratio`` the density at the peak over the background, ``centre_radius`` s; the peak
  c at ``cluster_offset`` R from the hole's centre in a direction hashed per hole), times
  ``crumple_rim_band_net_level`` in the rim band (``seed_profile``), a heading
  (isotropic, or ordered round the hole's own direction by ``orientation_order``; radial with
  ``crumple_rim_radial_order`` for seeds in the rim band), and two tips that grow in steps of
  ``STEP_M``, turning by ``turn_deg`` (sd per 10 nm) a step, each up to a log-normal length
  (median ``tip_m`` of the solved knobs, sd ``edge_length_ln_sd``). A tip stops where it meets
  an earlier ridge (a T junction, degree 3), or crosses it (with probability ``cross``: an X
  junction, degree 4), or at the rim; else it ends free. The stops are resolved by fixed-point
  passes over the crossings of the ridges' planned paths, each pass taking the earlier
  ridges' extents from the last;
- branches, born after the creases: each starts on a crease (uniform along their length: a T
  junction by construction) at an angle in ``branch_angle_deg`` either side of it and grows
  one tip as a crease's do, stopping on creases and earlier branches;
- the hole's ridge length is exactly ``density`` x pi R^2: creases and then branches are
  kept in birth order until their length reaches their share of it;
- line masses (sheets of the film x nm): a share ``light_fraction`` light (thin standing
  wrinkles, log-uniform in ``light_mass_nm``), the rest ``line_mass_min`` + an exponential of
  mean ``line_mass_mean``; the quantile a ridge draws is tied to its birth rank by a Gaussian
  copula of correlation ``mass_rank_corr`` (the first creases are the heavy folds, the late
  branches the light wrinkles, so heavy ridges end on heavy ones); a Gaussian cross-section of
  FWHM ``fwhm_at_100_nm`` (m / 100)^``fwhm_mass_exponent`` x LogNormal(0, ``fwhm_scatter``),
  at most ``fwhm_max_nm``; along a ridge the line mass varies by a smooth log-normal factor
  (``mass_along_cv``, correlation length ``mass_along_corr_nm``) and falls linearly to 0 over
  ``end_taper_nm`` toward a free end, renormalised so the ridge holds m times its tapered
  length;
- a share ``flap_fraction`` of the heavy ridges are fold edges: a flap of
  ``flap_layers`` sheets lies on one side of them (hashed), ``flap_width_nm`` wide, flat over
  the first 1 - ``flap_grade`` of its width and falling linearly to 0 over the rest (a sheet
  folded over and draped: the level steps up across the ridge and fades away from it);
- ``crumple_rim_cross_per_um`` ridges per um of rim run radially from
  ``crumple_rim_cross_depth_nm`` inside the rim across it onto the supported film,
  ``crumple_rim_cross_length_nm`` past it.

The knobs (``NetKnobs``, ``solve_knobs``): how far tips grow (``tip_m``), the share of the
length in branches (``branch``) and the crossing probability (``cross``) are solved so the
network holds ``knots_per_um`` junctions per um of ridge, ``end_fraction`` free ends among its
edges' ends and ``degree4_fraction`` crossings among its junctions, from a mean-field model of
the process (a tip's stop rate grows with the length of the ridges born before it; the hole's
centred density profile in rings). The three statistics and the mean edge length L are tied by
d k L = 2 (1 - e) (d the mean junction degree), so the edge length is not a field: it follows,
``NetKnobs.edge_mean_m``. A target the process cannot reach gives the nearest one it can; the
knobs record what the model expects. Finite holes, the band's order, the cluster's offset and
the passes leave the realised statistics within ~20 % of the model's
(``tests/test_films_crumple.py``).

Mass: the folds are made of the hole's slack
--------------------------------------------

A crumpled sheet spanning a hole holds more film than the hole's area: its slack, which the
``crumple_fill_*`` bunches draw as faint multilayer patches. The network (ridges and flaps)
takes its film from that slack: over every hole with a network a share q of the bunches
anchored in it (hashed, the same in every view) give up their film to it, q = min(
``max_share``, M / S) for a network of nominal mass M over a slack S, and the network is
scaled to hold exactly what they gave up, so the hole holds the same film with the network as
without it. A hole without slack (``crumple_fill_share`` 0, or no bunch anchored in it) has no
network: a taut film does not crumple. Bunches drawn as their mean (survey views) give up the
share q of their expectation over the hole's nominal disc.

The rim band and the openings
-----------------------------

``crumple_rim_band_nm`` > 0 marks a band inside every rim: bunches anchored in it are kept with
probability ``crumple_rim_band_level`` (the taut annulus reads thinner), crease seeds in it
with probability ``crumple_rim_band_net_level``, and those take radial headings
(``crumple_rim_radial_order``). ``crumple_open_fraction`` > 0 tears
openings to vacuum in the film over every whole hole: star polygons of ``crumple_open_sides``
sides (angles jittered by ``crumple_open_angle_jitter`` of a sector) whose radii scatter
log-normally by the amount that gives ``crumple_open_convexity`` (area over hull, tabulated
for the sides and jitter, ``_open_convexity``), equivalent diameters log-normal, at most
``crumple_open_max_radius_share`` of the hole's radius, a share ``crumple_open_rim_share``
within ``crumple_open_rim_width_nm`` of the rim, the rest anywhere inside. They remove the
film over them (bunches and ridges too); label ``tear`` with ``kind`` "opening".

Drawing (``_render``): every ridge is cut into bands, one per step and part (its Gaussian
cross-section, its flap), sampled on the pixel centres between the bisectors of its vertices
(consecutive steps share no pixel and leave no gap at a bend). A vertex owns a hat over its
two steps (1 at the vertex, 0 at the next), so the line mass varies linearly between vertices,
and each vertex's film (its line mass times half its steps' lengths) is scaled to the hat's
sampled sum over every pixel of its steps, in the view or not: the film is exact, smooth along
the ridge, and the same in every view. Each part is drawn where its own band reaches the view
(a wide flap does not drag its ridge's off-view steps in), on a lattice of every k-th pixel
with ``_NODES_PER_FEATURE`` nodes across its narrowest feature, spread on the pixels
bilinearly (``_spread``). A ridge's sd is widened to at least ``_SIGMA_FLOOR_PX``
pixel (a pixel's own box) and a flap to ``_FLAP_FLOOR_PX``, so no ridge falls between pixel
centres. Labels: a ridge long enough is a ``wrinkle`` (a ``fold`` when it has a flap) over its
FWHM band and its flap's rising edge, with ``crumple`` 1, ``net`` 1, ``kind`` "crease",
"branch" or "rim_cross", ``line_mass_layer_nm``, ``fwhm_nm``, ``peak_layers``, ``layers``,
``height_nm`` (m / 2: a standing wrinkle's reading), ``length_nm``, ``knots``, ``free_ends``
(and ``flap_layers``, ``flap_width_nm``), a child of the film over its hole, scored on its own
contrast (``Instance.own``: the film it holds on its pixels, ridge and flap, masked as the
film is).

Level of detail, by the pixel size: full networks over holes at least ``_NET_FULL_HOLE_PX``
pixels across (while at most ``_MAX_NET_HOLES`` reach the view); below, a sketch
(``sketch_nets``: the same masses, flaps and density profile as straight edges of the mean
edge length, at least ``_SKETCH_MIN_PX`` pixels, no growth, unlabelled; drawn as points along
the edges spread bilinearly, ``_splat``) over holes at least ``_NET_SKETCH_HOLE_PX`` across
(while at most ``_MAX_SKETCH_HOLES`` reach the view); otherwise the bunches hold the slack as
before (the same mass). The hole counts are cost caps: a view near a cap may draw its holes a
tier lower than its neighbour does. Openings are drawn one by one while their holes are listed
(``_MAX_OPEN_HOLES``) and they number at most ``_MAX_OPENINGS`` in expectation (a large hole
holds many), else their expected share is removed over the whole holes. An opening's label
covers the film it opened: the pixels the film held before the openings
(``_tmd.Morph.cut_openings``). Networks are drawn over the regular holes of a window grid (a
square, hexagonal or staggered perforation), a holey film or a lattice support-film product of
round holes (``hole_radius``; holes of one size that never overlap), not over random holes.

Everything is hashed from the world's seed and the hole's hash under purposes of its own
("crumple_net", "crumple_open"), so no existing draw moves.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .. import raster
from ._common import (
    _NM,
    _UM,
    RESOLVE_PX,
    _centroids,
    _gauss,
    _hexagons,
    _poisson_vec,
    _shoelace,
)
from ._supports import lattice_hole_radius
from .base import hash_ints, instance_ids, log_uniform, tiles_overlapping, uniform_cols

#: A ridge's path is drawn in steps of this length (``crumple_net_turn_deg`` is per 10 nm).
STEP_M = 20e-9
#: Level of detail (pixel-size rules; the hole counts are cost caps): full networks over holes
#: at least this many pixels across, while at most this many holes reach the view ...
_NET_FULL_HOLE_PX = 192.0
_MAX_NET_HOLES = 4
#: ... sketches from this many pixels across, while at most this many reach the view, their
#: edges at least this many pixels long.
_NET_SKETCH_HOLE_PX = 16.0
_MAX_SKETCH_HOLES = 120
_SKETCH_MIN_PX = 2.0
#: Candidate ridges drawn per ridge expected to be kept (plus a few), and the most passes
#: of the stop resolution (it stops when nothing changes).
_GROW = 1.25
_PASSES = 8
#: Cost bounds: a tip's planned length is cut at this many hole radii (it leaves the hole
#: long before), and a hole draws at most this many candidate creases or branches (a denser
#: target is cut short).
_PLAN_RADII = 4.0
_MAX_CANDIDATES = 8000
#: A tip grows at least this many steps (``solve_knobs``).
_MIN_TIP_STEPS = 2.0
#: The model's quadratures: Gauss-Hermite nodes over the log-normal tip length, rings over
#: the hole's density profile, and the knots' grid of branch shares.
_GH = 12
_RINGS = 8
_BRANCH_GRID = 13
#: Openings are drawn hole by hole while at most this many whole holes reach the view, and
#: while those hold at most _MAX_OPENINGS openings in expectation (~0.6 us each at 512^2 on
#: a laptop core: ~12 ms; without the limit a support film's large holes at a wide field
#: draw 140 000, 90 ms).
_MAX_OPEN_HOLES = 2000
_MAX_OPENINGS = 20000
#: A flap is at most this share of the distance at which, inside a bend of its fold, the
#: offset of the fold line would fold over itself (a geometric bound, ``_bend_room``).
_FLAP_BEND_SHARE = 0.8
_EULER = 0.5772156649015329


# ---------------------------------------------------------------------------------------------
# the spec
# ---------------------------------------------------------------------------------------------


def validate(s: Any, need: Callable[[bool, str], None]) -> None:
    """The checks of the ``crumple_net_*``, ``crumple_rim_*`` and ``crumple_open_*`` fields (and
    the bunches' shape fields). Settings whose cost has no bound are refused (a target asking
    for too short ridges is held to two steps instead, ``solve_knobs``)."""
    for name in (
        "crumple_net_density_um_per_um2",
        "crumple_net_line_mass_min",
        "crumple_rim_band_nm",
        "crumple_rim_cross_per_um",
        "crumple_open_fraction",
        "crumple_net_end_taper_nm",
        "crumple_supported_fwhm_nm",
        "crumple_open_rim_width_nm",
        "crumple_net_mass_along_cv",
    ):
        need(getattr(s, name) >= 0.0, f"{name} must be >= 0")
    for name in (
        "crumple_net_line_mass_mean",
        "crumple_net_fwhm_at_100_nm",
        "crumple_net_fwhm_max_nm",
        "crumple_net_knots_per_um",
        "crumple_net_centre_radius",
        "crumple_open_diam_nm",
        "crumple_net_mass_along_corr_nm",
    ):
        need(getattr(s, name) > 0.0, f"{name} must be > 0")
    for name in (
        "crumple_net_degree4_fraction",
        "crumple_net_orientation_order",
        "crumple_rim_band_level",
        "crumple_rim_band_net_level",
        "crumple_rim_radial_order",
        "crumple_open_rim_share",
        "crumple_net_flap_fraction",
        "crumple_net_flap_grade",
    ):
        need(0.0 <= getattr(s, name) <= 1.0, f"{name} must lie in [0, 1]")
    need(s.crumple_net_degree4_fraction < 0.9, "crumple_net_degree4_fraction must be < 0.9")
    need(0.0 <= s.crumple_net_light_fraction < 1.0, "crumple_net_light_fraction must lie in [0, 1)")
    need(s.crumple_net_light_mass_nm[0] > 0.0, "crumple_net_light_mass_nm must be > 0")
    need(0.0 < s.crumple_net_end_fraction < 1.0, "crumple_net_end_fraction must lie in (0, 1)")
    need(0.0 < s.crumple_net_max_share <= 1.0, "crumple_net_max_share must lie in (0, 1]")
    need(0.0 <= s.crumple_net_fill_drop <= 1.0, "crumple_net_fill_drop must lie in [0, 1]")
    need(0.0 <= s.crumple_supported_rim_boost <= 50.0,
         "crumple_supported_rim_boost must lie in [0, 50]")  # fmt: skip
    need(s.crumple_supported_rim_nm > 0.0, "crumple_supported_rim_nm must be > 0")
    need(0.0 <= s.crumple_net_mass_rank_corr < 1.0,
         "crumple_net_mass_rank_corr must lie in [0, 1)")  # fmt: skip
    need(s.crumple_net_mass_along_cv <= 1.5, "crumple_net_mass_along_cv must lie in [0, 1.5]")
    need(0.0 <= s.crumple_net_cluster_offset <= 0.9,
         "crumple_net_cluster_offset must lie in [0, 0.9]")  # fmt: skip
    need(0.0 <= s.crumple_net_fwhm_mass_exponent <= 1.5,
         "crumple_net_fwhm_mass_exponent must lie in [0, 1.5]")  # fmt: skip
    for name in ("crumple_net_fwhm_scatter", "crumple_open_diam_ln_sd"):
        need(0.0 <= getattr(s, name) <= 2.0, f"{name} must lie in [0, 2]")
    need(0.0 <= s.crumple_net_edge_length_ln_sd <= 1.2,
         "crumple_net_edge_length_ln_sd must lie in [0, 1.2]")  # fmt: skip
    need(0.0 <= s.crumple_net_turn_deg <= 60.0, "crumple_net_turn_deg must lie in [0, 60]")
    need(s.crumple_net_centre_ratio >= 1.0, "crumple_net_centre_ratio must be >= 1")
    need(
        s.crumple_net_centre_ratio * math.exp(-0.5 / s.crumple_net_centre_radius**2) < 0.999,
        "crumple_net_centre_ratio: a centre excess this narrow cannot be that much denser "
        "than the rim (raise crumple_net_centre_radius or lower the ratio)",
    )
    need(s.crumple_net_density_um_per_um2 <= 30.0, "crumple_net_density_um_per_um2: at most 30")
    need(s.crumple_net_fwhm_at_100_nm <= 50.0, "crumple_net_fwhm_at_100_nm: at most 50")
    need(s.crumple_net_fwhm_max_nm <= 100.0, "crumple_net_fwhm_max_nm: at most 100")
    lo, hi = s.crumple_net_branch_angle_deg
    need(0.0 < lo <= hi < 180.0, "crumple_net_branch_angle_deg must lie in (0, 180)")
    lo, hi = s.crumple_net_flap_layers
    need(0.0 < lo and hi <= 40.0, "crumple_net_flap_layers must lie in (0, 40]")
    lo, hi = s.crumple_net_flap_width_nm
    need(0.0 < lo and hi <= 400.0, "crumple_net_flap_width_nm must lie in (0, 400]")
    need(0.0 < s.crumple_net_flap_rise <= 10.0, "crumple_net_flap_rise must lie in (0, 10]")
    need(0.0 <= s.crumple_net_flap_light_fraction <= 1.0,
         "crumple_net_flap_light_fraction must lie in [0, 1]")  # fmt: skip
    need(0.0 < s.crumple_net_flap_corner_deg <= 90.0,
         "crumple_net_flap_corner_deg must lie in (0, 90]")  # fmt: skip
    need(s.crumple_net_kink_per_um >= 0.0, "crumple_net_kink_per_um must be >= 0")
    need(s.crumple_net_kink_per_um * STEP_M / _UM <= 1.0, "crumple_net_kink_per_um: at most 50")
    need(0.0 <= s.crumple_net_kink_deg <= 90.0, "crumple_net_kink_deg must lie in [0, 90]")
    need(s.crumple_rim_cross_length_nm[0] > 0.0, "crumple_rim_cross_length_nm must be > 0")
    need(s.crumple_rim_cross_depth_nm[0] > 0.0, "crumple_rim_cross_depth_nm must be > 0")
    need(s.crumple_open_fraction <= 0.5, "crumple_open_fraction must lie in [0, 0.5]")
    need(0.6 <= s.crumple_open_convexity <= 1.0, "crumple_open_convexity must lie in [0.6, 1]")
    need(3 <= s.crumple_open_sides <= 16, "crumple_open_sides must lie in [3, 16]")
    need(0.0 <= s.crumple_open_angle_jitter <= 0.9,
         "crumple_open_angle_jitter must lie in [0, 0.9]")  # fmt: skip
    need(0.0 < s.crumple_open_max_radius_share <= 0.5,
         "crumple_open_max_radius_share must lie in (0, 0.5]")  # fmt: skip
    need(0.0 <= s.crumple_fill_angle_jitter <= 0.9,
         "crumple_fill_angle_jitter must lie in [0, 0.9]")  # fmt: skip
    lo, hi = s.crumple_fill_elongation
    need(1.0 <= lo and hi <= 6.0, "crumple_fill_elongation must lie in [1, 6]")


def fill_reach(s: Any) -> float:
    """How far a bunch's corners can reach, over a regular hexagon's circumradius: its
    elongation's stretch (sqrt(e)), and room for its jittered corners' rescaling."""
    return math.sqrt(s.crumple_fill_elongation[1]) * (1.5 if s.crumple_fill_angle_jitter else 1.0)


def fill_shaped(s: Any) -> bool:
    """Whether the bunches are drawn as irregular polygons (``crumple_fill_angle_jitter``,
    ``crumple_fill_elongation``), not as the regular hexagons of the films world before."""
    lo, hi = s.crumple_fill_elongation
    return s.crumple_fill_angle_jitter > 0.0 or lo > 1.0 or hi > 1.0


# ---------------------------------------------------------------------------------------------
# the knobs: a mean-field model of the crease network
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class NetKnobs:
    """The process knobs solved from a spec (``solve_knobs``) and what the model expects.

    ``tip_m``: the median of a tip's log-normal growth length (m); ``branch``: the share of
    the ridge length in branches; ``cross``: the probability a tip crosses a ridge it meets;
    ``crease_len_m`` and ``branch_len_m``: the mean kept length of a crease (two tips) and of a
    branch (one); then the model's knots per um, free-end fraction, degree-4 share and mean
    edge length, and whether the targets were met (``feasible``)."""

    tip_m: float
    branch: float
    cross: float
    crease_len_m: float
    branch_len_m: float
    knots_per_um: float
    end_fraction: float
    degree4_fraction: float
    edge_mean_m: float
    feasible: bool


def profile_kappa(ratio: float, radius: float) -> float:
    """The centre excess kappa of the density 1 + kappa exp(-rho^2 / (2 s^2)) whose value at
    the centre is ``ratio`` times that at the rim (rho = 1)."""
    if ratio <= 1.0:
        return 0.0
    return (ratio - 1.0) / (1.0 - ratio * math.exp(-0.5 / radius**2))


def profile_mean(kappa: float, radius: float) -> float:
    """The density profile's mean over the disc (rho <= 1)."""
    s2 = radius * radius
    return 1.0 + kappa * 2.0 * s2 * (1.0 - math.exp(-0.5 / s2))


@functools.lru_cache(maxsize=256)
def profile_disc_mean(
    kappa: float, radius: float, offset: float, band: float = 0.0, level: float = 1.0
) -> float:
    """The density profile's mean over the unit disc with its peak ``offset`` from the centre,
    times ``level`` in the band beyond 1 - ``band`` (a quadrature over 64 x 64 equal-area
    cells; exact when the peak is centred and there is no band)."""
    if (offset <= 0.0 or kappa <= 0.0) and (band <= 0.0 or level >= 1.0):
        return profile_mean(kappa, radius)
    rr = np.sqrt((np.arange(64) + 0.5) / 64.0)
    th = 2.0 * math.pi * (np.arange(64) + 0.5) / 64.0
    x = rr[:, None] * np.cos(th)[None, :] - offset
    y = rr[:, None] * np.sin(th)[None, :]
    g = 1.0 + kappa * np.exp(-0.5 * (x * x + y * y) / radius**2)
    if band > 0.0 and level < 1.0:
        g = np.where(rr[:, None] > 1.0 - band, level * g, g)
    return float(np.mean(g))


def seed_profile(s: Any, rad: np.ndarray) -> tuple[float, float, np.ndarray]:
    """The crease seeds' density profile over holes of radii ``rad``: its centre excess kappa,
    its peak (the most a seed is accepted with: 1 + kappa) and its mean over each hole (the
    rim band's level ``crumple_rim_band_net_level`` included)."""
    kappa = profile_kappa(s.crumple_net_centre_ratio, s.crumple_net_centre_radius)
    band = s.crumple_rim_band_nm * _NM
    out = np.empty(rad.size)
    for r_ in np.unique(rad):
        out[rad == r_] = profile_disc_mean(
            kappa, float(s.crumple_net_centre_radius), float(s.crumple_net_cluster_offset),
            min(band / float(r_), 1.0) if r_ > 0.0 else 0.0, float(s.crumple_rim_band_net_level),
        )  # fmt: skip
    return kappa, 1.0 + kappa, out


def _seed_accept(
    s: Any, kappa: float, d2: np.ndarray, rr: np.ndarray, rad: np.ndarray
) -> np.ndarray:
    """The density profile at seeds ``d2`` (squared distance from the peak over the radius
    squared) ``rr`` from their holes' centres (radius ``rad``): the rim band's at its level."""
    g = 1.0 + kappa * np.exp(-0.5 * d2 / s.crumple_net_centre_radius**2)
    band = s.crumple_rim_band_nm * _NM
    if band > 0.0 and s.crumple_rim_band_net_level < 1.0:
        g = np.where(rr > rad - band, s.crumple_rim_band_net_level * g, g)
    return g


def _ein(z: np.ndarray) -> np.ndarray:
    """Ein(z) = int_0^z (1 - e^-u) / u du (the entire exponential integral), z >= 0: its
    series below 1, ln z + gamma + E1(z) from 1 (E1 by Abramowitz-Stegun 5.1.56, |error|
    < 5e-5 e^-z / z)."""
    z = np.asarray(z, dtype=np.float64)
    small = z < 1.0
    zs = np.where(small, z, 0.0)
    term = zs.copy()
    acc = zs.copy()
    for k in range(2, 16):
        term = term * (-zs / k)
        acc = acc + term / k
    zl = np.where(small, 1.0, z)
    e1 = np.exp(-zl) / zl * (zl * zl + 2.334733 * zl + 0.250621) / (
        zl * zl + 3.330657 * zl + 1.681534
    )
    return np.where(small, acc, np.log(zl) + _EULER + e1)


def _gh_lognormal(sd: float) -> tuple[np.ndarray, np.ndarray]:
    """Nodes (length over median) and weights of a log-normal of ln sd ``sd``."""
    x, w = np.polynomial.hermite_e.hermegauss(_GH)
    return np.exp(sd * x), w / w.sum()


def _model(
    z: np.ndarray, fb: np.ndarray, rel: np.ndarray, xl: np.ndarray, wl: np.ndarray
) -> tuple[np.ndarray, ...]:
    """The mean-field network at dimensionless growth z = (1 - cross) beta rho tip and branch
    share fb (1-d, alike), over equal-area rings of relative density ``rel`` and log-normal
    nodes ``xl`` (weights ``wl``): per unit of rho / tip, the junctions without crossings (T),
    the tip stops a crossing may replace (S) and the free ends (F), and the mean kept length
    over the tip of a crease (two tips) and of a branch (one).

    A crease born at s (0..1 of the creases) meets earlier ones at a rate a s (a its share of
    rho times z); a branch, born after every crease, at a + b s. A tip grows up to its
    log-normal length; its stop probability and mean length then have closed forms in Ein."""
    z = z[:, None, None]
    fb = fb[:, None, None]
    fa = 1.0 - fb
    zr = z * rel[None, :, None]
    za = np.maximum(zr * fa, 1e-12)
    zb = np.maximum(zr * fb, 1e-12)
    a = za * xl
    b = zb * xl
    ea = _ein(a)
    pa = 1.0 - (-np.expm1(-a)) / a
    la = ea / za
    pb = 1.0 - np.exp(-a) * (-np.expm1(-b)) / b
    lb = (_ein(a + b) - ea) / zb
    pa, la, pb, lb = ((v * wl).sum(-1) for v in (pa, la, pb, lb))
    na = fa[:, :, 0] / (2.0 * la)
    nb = fb[:, :, 0] / lb
    t = 2.0 * na * pa + nb * (pb + 1.0)
    s = 2.0 * na * pa + nb * pb
    f = 2.0 * na * (1.0 - pa) + nb * (1.0 - pb)
    w = rel / rel.sum()  # rings by their length
    return (t * w).sum(-1), (s * w).sum(-1), (f * w).sum(-1), (2.0 * la).mean(-1), lb.mean(-1)


def _derive(
    z: np.ndarray, fb: np.ndarray, rho: float, d4: float, beta: float, consts: tuple
) -> tuple[np.ndarray, ...]:
    """(free-end fraction, knots per m, crossing probability, tip median m, crease and branch
    mean lengths over the tip, T, X per unit) of the model at (z, fb)."""
    t, s, f, lc, lb = _model(z, fb, *consts)
    q = d4 * t / np.maximum((1.0 - d4) * s, 1e-300)
    cross = q / (1.0 + q)
    tip = z / ((1.0 - cross) * beta * rho)
    x = q * s
    return f / (f + 3.0 * t + 4.0 * x), (t + x) / tip, cross, tip, lc, lb, t, x


@functools.lru_cache(maxsize=512)
def _solve(
    rho: float,
    k: float,
    e: float,
    d4: float,
    sd: float,
    order: float,
    kappa: float,
    rad: float,
    band: float = 0.0,
    level: float = 1.0,
) -> NetKnobs:
    xl, wl = _gh_lognormal(sd)
    edges = (np.arange(_RINGS + 1) / _RINGS) ** 0.5  # rings of equal area
    mid = np.sqrt(0.5 * (edges[1:] ** 2 + edges[:-1] ** 2))
    g = 1.0 + kappa * np.exp(-0.5 * mid**2 / rad**2)
    if band > 0.0 and level < 1.0:
        g = np.where(mid > 1.0 - band, level * g, g)
    consts = (g / g.mean(), xl, wl)
    beta = (2.0 / math.pi) * (1.0 - 2.0 * min(order, 0.5) ** 2 / 3.0)
    fbg = np.linspace(0.0, 0.9, _BRANCH_GRID)
    # the free-end fraction falls with z at every branch share: bisect each on log z
    lo = np.full(fbg.size, math.log(1e-4))
    hi = np.full(fbg.size, math.log(1e3))
    for _ in range(26):
        mz = 0.5 * (lo + hi)
        big = _derive(np.exp(mz), fbg, rho, d4, beta, consts)[0] > e
        lo = np.where(big, mz, lo)
        hi = np.where(big, hi, mz)
    lz = 0.5 * (lo + hi)
    eg, kk = _derive(np.exp(lz), fbg, rho, d4, beta, consts)[:2]
    # the branch share whose knot rate is the target, among those reaching the end fraction
    ok = np.abs(eg - e) < 0.01
    if not np.any(ok):
        ok = np.abs(eg - e) <= np.min(np.abs(eg - e)) + 1e-9
    j = np.flatnonzero(ok)
    lk = np.log(kk[j] / (k * 1e6))
    fb, z = float(fbg[j[np.argmin(np.abs(lk))]]), float(np.exp(lz[j[np.argmin(np.abs(lk))]]))
    for q in range(j.size - 1):  # a sign change between neighbours: interpolate in log k
        if j[q + 1] == j[q] + 1 and lk[q] * lk[q + 1] <= 0.0 and lk[q] != lk[q + 1]:
            w = lk[q] / (lk[q] - lk[q + 1])
            fb = float(fbg[j[q]] + w * (fbg[j[q + 1]] - fbg[j[q]]))
            z = float(np.exp(lz[j[q]] + w * (lz[j[q + 1]] - lz[j[q]])))
            break
    # the end fraction again at that branch share (secant on log z)
    fv = np.array([fb])
    l0, l1 = math.log(z), math.log(z) + 0.05
    e0 = float(_derive(np.array([math.exp(l0)]), fv, rho, d4, beta, consts)[0][0]) - e
    for _ in range(6):
        e1 = float(_derive(np.array([math.exp(l1)]), fv, rho, d4, beta, consts)[0][0]) - e
        if abs(e1) < 1e-6 or e1 == e0:
            l0 = l1
            break
        l0, l1, e0 = l1, l1 - e1 * (l1 - l0) / (e1 - e0), e1
        l1 = min(max(l1, math.log(1e-4)), math.log(1e3))
    else:
        l0 = l1
    out = _derive(np.array([math.exp(l0)]), fv, rho, d4, beta, consts)
    e_got, kk1, cross, tip, lc, lb, t, x = (float(v[0]) for v in out)
    deg = (3.0 * t + 4.0 * x) / max(t + x, 1e-300)
    return NetKnobs(
        tip_m=tip,
        branch=fb,
        cross=cross,
        crease_len_m=lc * tip,
        branch_len_m=lb * tip,
        knots_per_um=kk1 * 1e-6,
        end_fraction=e_got,
        degree4_fraction=x / (t + x) if t + x > 0.0 else 0.0,
        edge_mean_m=2.0 * (1.0 - e_got) / max(deg * kk1, 1e-300),
        feasible=abs(e_got - e) < 0.02 and abs(math.log(max(kk1, 1e-300) / (k * 1e6))) < 0.05,
    )


def solve_knobs(s: Any, rn: float | None = None) -> NetKnobs:
    """The network's process knobs for a spec (cached on its values; ``rn`` the holes'
    nominal radius, a world's ``hole_radius``, None the spec's). Tips grow at least
    ``_MIN_TIP_STEPS`` steps: a target asking for shorter ones (many knots and many free ends
    at once) gets the nearest network that grows so, marked infeasible (its cost bounded: a
    hole holds at most its ridge length over that many steps of ridges)."""
    kn = _solve_spec(s, rn)
    floor = _MIN_TIP_STEPS * STEP_M
    if kn.tip_m >= floor:
        return kn
    k = floor / kn.tip_m
    return NetKnobs(floor, kn.branch, kn.cross, kn.crease_len_m * k, kn.branch_len_m * k,
                    kn.knots_per_um / k, kn.end_fraction, kn.degree4_fraction,
                    kn.edge_mean_m * k, False)  # fmt: skip


def _solve_spec(s: Any, rn: float | None = None) -> NetKnobs:
    kappa = profile_kappa(s.crumple_net_centre_ratio, s.crumple_net_centre_radius)
    rn = hole_radius(s) if rn is None else rn
    band = min(s.crumple_rim_band_nm * _NM / rn, 1.0) if rn > 0.0 else 0.0
    return _solve(
        float(s.crumple_net_density_um_per_um2) * 1e6,
        float(s.crumple_net_knots_per_um),
        float(s.crumple_net_end_fraction),
        float(s.crumple_net_degree4_fraction),
        float(s.crumple_net_edge_length_ln_sd),
        float(s.crumple_net_orientation_order),
        float(kappa),
        float(s.crumple_net_centre_radius),
        float(band),
        float(s.crumple_rim_band_net_level),
    )


# ---------------------------------------------------------------------------------------------
# small samplers
# ---------------------------------------------------------------------------------------------


def axial_offset(u: np.ndarray, order: float) -> np.ndarray:
    """Angles (-pi/2, pi/2] about a direction with <cos 2 delta> = ``order``: density
    (1 + 2 a cos 2 delta) / pi up to 1/2, beyond it a share 2 order - 1 exactly along it."""
    if order <= 0.0:
        return math.pi * (u - 0.5)
    q = max(2.0 * order - 1.0, 0.0)
    if q >= 1.0:  # all of them along it
        return np.zeros(np.shape(u))
    a = min(order, 0.5)
    v = u / (1.0 - q) if q > 0.0 else u
    x = math.pi * (np.minimum(v, 1.0) - 0.5)
    for _ in range(8):  # Newton on F(x) = (x + pi/2 + a sin 2x) / pi = v
        f = (x + 0.5 * math.pi + a * np.sin(2.0 * x)) / math.pi - v
        x = x - f / np.maximum((1.0 + 2.0 * a * np.cos(2.0 * x)) / math.pi, 1e-3)
        x = np.clip(x, -0.5 * math.pi, 0.5 * math.pi)
    return np.where(u < 1.0 - q, x, 0.0) if q > 0.0 else x


def _erf(x: np.ndarray) -> np.ndarray:
    """erf by Abramowitz-Stegun 7.1.26 (|error| < 1.5e-7)."""
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
               + 0.254829592) * t * np.exp(-a * a)  # fmt: skip
    return s * y


def norm_cdf(z: np.ndarray) -> np.ndarray:
    """The standard normal's distribution function."""
    return 0.5 * (1.0 + _erf(np.asarray(z, dtype=np.float64) / math.sqrt(2.0)))


def norm_ppf(p: np.ndarray) -> np.ndarray:
    """The standard normal's quantile function, p in (0, 1) (Acklam's rational approximation,
    relative error < 1.2e-9)."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-300, 1.0 - 1e-16)
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)  # fmt: skip
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)  # fmt: skip
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)  # fmt: skip
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00)  # fmt: skip
    lo = 0.02425
    out = np.empty(p.shape)
    m = (p >= lo) & (p <= 1.0 - lo)
    q = p[m] - 0.5
    r = q * q
    out[m] = ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
              / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0))  # fmt: skip
    for tail, sign in ((p < lo, 1.0), (p > 1.0 - lo, -1.0)):
        if not np.any(tail):
            continue
        pt = p[tail] if sign > 0.0 else 1.0 - p[tail]
        qq = np.sqrt(-2.0 * np.log(pt))
        out[tail] = sign * ((((((c[0] * qq + c[1]) * qq + c[2]) * qq + c[3]) * qq + c[4]) * qq
                             + c[5]) / ((((d[0] * qq + d[1]) * qq + d[2]) * qq + d[3]) * qq
                                        + 1.0))  # fmt: skip
    return out


# ---------------------------------------------------------------------------------------------
# the networks of some holes
# ---------------------------------------------------------------------------------------------


@dataclass
class Nets:
    """Ridges of the networks of some holes, as flat arrays over ridges and their vertices.

    Per ridge: ``hole`` (index into the holes given), ``kind`` (0 crease, 1 branch, 2 rim
    crossing), ``length`` (m), ``mass`` (line mass, sheets x m: m x 1e-9 of the spec's
    sheets x nm), ``fwhm`` (m), ``knots``, ``free`` (free ends), ``hid`` (hash, for the
    ids), its flap (``flap_side`` 0 none, +-1 the side, ``flap_layers`` its sheets,
    ``flap_width`` its width, m); its vertices are ``vx``, ``vy`` [``v0`` : ``v0`` + ``vn``]
    with the line mass's factor ``vfac`` at each (taper and variation along, a ridge's mean
    over its tapered length 1) and the flap's width there ``vfw`` (m: its width, narrowing
    to 0 over as much at the ridge's ends). Per hole: ``ridge_mass`` (sheets x m^2, ridges
    and flaps),
    ``length`` (m) and the junction counts ``n_t``, ``n_x``, ``n_free``, ``n_rim`` (tips
    ending at the rim) of its network (rim crossings left out). ``labelled``: whether its
    ridges are labels (a sketch's are not)."""

    hole: np.ndarray
    kind: np.ndarray
    length: np.ndarray
    mass: np.ndarray
    fwhm: np.ndarray
    knots: np.ndarray
    free: np.ndarray
    hid: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    v0: np.ndarray
    vn: np.ndarray
    ridge_mass: np.ndarray
    hole_length: np.ndarray
    n_t: np.ndarray
    n_x: np.ndarray
    n_free: np.ndarray
    n_rim: np.ndarray
    vfac: np.ndarray
    flap_side: np.ndarray
    flap_layers: np.ndarray
    flap_width: np.ndarray
    vfw: np.ndarray
    labelled: bool = True

    def flap_line_mass(self, s: Any) -> np.ndarray:
        """Each vertex's flap line mass (sheets x m): its sheets times its width there times
        the share of the width its profile holds (``crumple_net_flap_grade``)."""
        vr = np.repeat(np.arange(self.vn.size), self.vn)
        return self.flap_layers[vr] * self.vfw * (1.0 - 0.5 * s.crumple_net_flap_grade)

    def polyline(self, i: int) -> np.ndarray:
        a, n = int(self.v0[i]), int(self.vn[i])
        return np.stack([self.vx[a : a + n], self.vy[a : a + n]], axis=1)


@dataclass
class _Tips:
    """Planned paths of some ridges' tips (flat over steps)."""

    ridge: np.ndarray  # per tip
    sign: np.ndarray  # +1: the plus tip, -1: the minus tip (a branch has only +1)
    plan: np.ndarray  # planned length (m)
    rim: np.ndarray  # arclength where it leaves the disc (inf: never)
    first: np.ndarray  # first step index of the tip in the flat step arrays
    count: np.ndarray  # steps (segments)
    x: np.ndarray  # step vertices: (sum(count) + tips) points, a tip's count + 1 in a row
    y: np.ndarray
    s: np.ndarray  # arclength at each vertex


def _grow(
    ridge: np.ndarray,
    sign: np.ndarray,
    x0: np.ndarray,
    y0: np.ndarray,
    heading: np.ndarray,
    plan: np.ndarray,
    th: np.ndarray,
    turn: tuple[float, float, float],
    cx: np.ndarray,
    cy: np.ndarray,
    rad: np.ndarray,
) -> _Tips:
    """Every tip's planned path: steps of ``STEP_M`` (the last one short), the heading turning
    by normals of sd ``turn[0]`` (rad per step) and, with probability ``turn[1]`` a step, by
    a kink of sd ``turn[2]`` (``_turning``), hashed from (``th``, step), and where it first
    leaves its hole's disc (centre ``cx``, ``cy``, radius ``rad``, per tip)."""
    n = np.maximum(np.ceil(plan / STEP_M - 1e-9), 1).astype(np.int64)
    tot = int(n.sum())
    tip = np.repeat(np.arange(ridge.size), n)
    first = np.concatenate([[0], np.cumsum(n)[:-1]]).astype(np.int64)
    step = np.arange(tot) - first[tip]
    tsd, kp, ksd = turn
    if tsd > 0.0 or kp > 0.0:
        u = uniform_cols(hash_ints(0x5EED, th[tip].view(np.int64), step), 5)
        dth = tsd * _gauss(u[:, 0], u[:, 1])
        if kp > 0.0:
            dth = dth + np.where(u[:, 2] < kp, ksd * _gauss(u[:, 3], u[:, 4]), 0.0)
        ang = heading[tip] + group_cumsum(dth, n)  # the walk restarts at every tip
    else:
        ang = heading[tip] + np.zeros(tot)
    ln = np.minimum(STEP_M, plan[tip] - step * STEP_M)
    dx = ln * np.cos(ang)
    dy = ln * np.sin(ang)
    # vertices: the seed, then each step's end (one more per tip than steps)
    vi = np.arange(tot) + tip + 1  # where each step's end goes
    nv = tot + ridge.size
    x = np.empty(nv)
    y = np.empty(nv)
    s = np.empty(nv)
    starts = first + np.arange(ridge.size)
    x[starts], y[starts], s[starts] = x0, y0, 0.0
    x[vi] = x0[tip] + group_cumsum(dx, n)
    y[vi] = y0[tip] + group_cumsum(dy, n)
    s[vi] = group_cumsum(ln, n)
    # where the tip first leaves the disc: the first step ending outside
    tipv = np.repeat(np.arange(ridge.size), n + 1)
    r2 = (x - cx[tipv]) ** 2 + (y - cy[tipv]) ** 2
    out = r2 > rad[tipv] ** 2
    rim = np.full(ridge.size, np.inf)
    k = np.flatnonzero(out[vi])  # steps whose end is outside
    if k.size:
        a_ = vi[k] - 1  # the step's start vertex
        b_ = vi[k]
        ins = ~out[a_]
        k, a_, b_ = k[ins], a_[ins], b_[ins]
        t_ = tip[k]
        # the circle crossing on the step: |p + f d - c| = R, f in [0, 1]
        px, py = x[a_] - cx[t_], y[a_] - cy[t_]
        qx, qy = x[b_] - x[a_], y[b_] - y[a_]
        aa = qx * qx + qy * qy
        bb = 2.0 * (px * qx + py * qy)
        cc = px * px + py * py - rad[t_] ** 2
        f = (-bb + np.sqrt(np.maximum(bb * bb - 4.0 * aa * cc, 0.0))) / np.maximum(2.0 * aa, 1e-300)
        sr = s[a_] + np.clip(f, 0.0, 1.0) * (s[b_] - s[a_])
        np.minimum.at(rim, t_, sr)
    return _Tips(ridge, sign, plan, rim, first + np.arange(ridge.size), n, x, y, s)


def _crossings(
    a: _Tips, b: _Tips, later: Callable[[np.ndarray, np.ndarray], np.ndarray]
) -> tuple[np.ndarray, ...]:
    """Where the steps of tips ``a`` cross the steps of tips ``b`` (pairs kept by
    ``later(ridge_a, ridge_b)``): (tip of a, arclength on it, tip of b, arclength on b)."""
    cell = STEP_M

    def segs(t: _Tips) -> tuple[np.ndarray, ...]:
        tot = int(t.count.sum())
        tip = np.repeat(np.arange(t.ridge.size), t.count)
        st = np.arange(tot) - np.repeat(np.cumsum(t.count) - t.count, t.count)
        i0 = t.first[tip] + st
        return tip, t.x[i0], t.y[i0], t.x[i0 + 1], t.y[i0 + 1], t.s[i0], t.s[i0 + 1]

    ta, ax0, ay0, ax1, ay1, as0, as1 = segs(a)
    tb, bx0, by0, bx1, by1, bs0, bs1 = segs(b)
    z = np.zeros(0)
    zi = np.zeros(0, dtype=np.int64)
    if ta.size == 0 or tb.size == 0:
        return zi, z, zi, z
    kx_a = np.floor(0.5 * (ax0 + ax1) / cell).astype(np.int64)
    ky_a = np.floor(0.5 * (ay0 + ay1) / cell).astype(np.int64)
    kx_b = np.floor(0.5 * (bx0 + bx1) / cell).astype(np.int64)
    ky_b = np.floor(0.5 * (by0 + by1) / cell).astype(np.int64)
    ox = min(int(kx_a.min()), int(kx_b.min())) - 2
    oy = min(int(ky_a.min()), int(ky_b.min())) - 2
    span = max(int(ky_a.max()), int(ky_b.max())) - oy + 3
    key_b = (kx_b - ox) * span + (ky_b - oy)
    order = np.argsort(key_b, kind="stable")
    kb_sorted = key_b[order]
    pa, pb = [], []
    for dx_ in (-1, 0, 1):
        for dy_ in (-1, 0, 1):
            key = (kx_a + dx_ - ox) * span + (ky_a + dy_ - oy)
            lo = np.searchsorted(kb_sorted, key, side="left")
            cnt = np.searchsorted(kb_sorted, key, side="right") - lo
            tot = int(cnt.sum())
            if tot == 0:
                continue
            ia = np.repeat(np.arange(key.size), cnt)
            ib = order[np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt) + lo[ia]]
            pa.append(ia)
            pb.append(ib)
    if not pa:
        return zi, z, zi, z
    ia = np.concatenate(pa)
    ib = np.concatenate(pb)
    keep = later(a.ridge[ta[ia]], b.ridge[tb[ib]])
    ia, ib = ia[keep], ib[keep]
    # segment intersection: a0 + t (a1 - a0) = b0 + u (b1 - b0)
    rx, ry = ax1[ia] - ax0[ia], ay1[ia] - ay0[ia]
    sx, sy = bx1[ib] - bx0[ib], by1[ib] - by0[ib]
    den = rx * sy - ry * sx
    qx, qy = bx0[ib] - ax0[ia], by0[ib] - ay0[ia]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (qx * sy - qy * sx) / den
        u = (qx * ry - qy * rx) / den
    hit = (np.abs(den) > 1e-30) & (t >= 0.0) & (t <= 1.0) & (u >= 0.0) & (u <= 1.0)
    ia, ib, t, u = ia[hit], ib[hit], t[hit], u[hit]
    sa = as0[ia] + t * (as1[ia] - as0[ia])
    sb = bs0[ib] + u * (bs1[ib] - bs0[ib])
    return ta[ia], sa, tb[ib], sb


def _resolve(
    tips: _Tips,
    ca: np.ndarray,
    sa: np.ndarray,
    cb: np.ndarray,
    sb: np.ndarray,
    passes_through: np.ndarray,
    other_ext: Callable[[np.ndarray, np.ndarray], np.ndarray],
    own: bool,
) -> np.ndarray:
    """Each tip's kept length: its plan, its rim, or the first crossing (not passed through)
    with a ridge that exists there (``other_ext(tip of b, extents)``: b's extent at the last
    pass). With ``own`` the other ridges are these tips' own (their extents change with the
    passes)."""
    ext = np.minimum(tips.plan, tips.rim)
    stoppable = ~passes_through
    for _ in range(_PASSES if own else 1):
        exists = sb <= other_ext(cb, ext)
        cand = stoppable & exists
        new = np.minimum(tips.plan, tips.rim)
        np.minimum.at(new, ca[cand], sa[cand])
        if np.array_equal(new, ext) and own:
            ext = new
            break
        ext = new
    return ext


def _turning(s: Any) -> tuple[float, float, float]:
    """A ridge's turning per step: the sd of its smooth turn (``crumple_net_turn_deg`` per 10
    nm, a random walk), the probability of a kink (``crumple_net_kink_per_um``) and a kink's
    sd (``crumple_net_kink_deg``), radians."""
    return (math.radians(s.crumple_net_turn_deg) * math.sqrt(STEP_M / 10e-9),
            min(s.crumple_net_kink_per_um * STEP_M / _UM, 1.0),
            math.radians(s.crumple_net_kink_deg))  # fmt: skip


def _bump(s: Any, key: int, cx: np.ndarray, cy: np.ndarray, rad: np.ndarray, hv: np.ndarray):
    """Each hole's density peak (x, y): ``crumple_net_cluster_offset`` of its radius from its
    centre, in a direction hashed from the hole."""
    off = s.crumple_net_cluster_offset
    if off <= 0.0 or cx.size == 0:
        return cx, cy
    phi = 2.0 * math.pi * uniform_cols(hash_ints(key ^ 0x0C1A, hv), 1)[:, 0]
    return cx + off * rad * np.cos(phi), cy + off * rad * np.sin(phi)


def hole_nets(
    s: Any,
    kn: NetKnobs,
    key: int,
    cx: np.ndarray,
    cy: np.ndarray,
    rad: np.ndarray,
    hh: np.ndarray,
) -> Nets:
    """The ridge networks of holes (centres ``cx``, ``cy``, radii ``rad``, hashes ``hh``) under
    the world's key ``key``: a pure function of them and the spec (module docstring)."""
    h_n = cx.size
    rho = s.crumple_net_density_um_per_um2 * 1e6
    area = math.pi * rad * rad
    target = rho * area
    kappa, gmax, gbar = seed_profile(s, rad)
    sd = s.crumple_net_edge_length_ln_sd
    turn = _turning(s)
    band = s.crumple_rim_band_nm * _NM
    hv = np.asarray(hh, dtype=np.uint64).view(np.int64)
    psi = math.pi * uniform_cols(hash_ints(key ^ 0x0D1E, hv), 1)[:, 0]  # each hole's direction
    bx_, by_ = _bump(s, key, cx, cy, rad, hv)
    # --- creases: candidates in birth order, kept where the density profile accepts them ---
    t_a = (1.0 - kn.branch) * target
    n_c = np.ceil(_GROW * t_a / max(kn.crease_len_m, 1e-12) * gmax / gbar).astype(np.int64) + 4
    n_c = np.minimum(n_c, _MAX_CANDIDATES)
    hole = np.repeat(np.arange(h_n), n_c)
    idx = np.arange(hole.size) - np.repeat(np.cumsum(n_c) - n_c, n_c)
    hc = hash_ints(key, hv[hole], idx)
    u = uniform_cols(hc, 12)
    rr = np.sqrt(u[:, 0]) * rad[hole]
    phi = 2.0 * math.pi * u[:, 1]
    x0 = cx[hole] + rr * np.cos(phi)
    y0 = cy[hole] + rr * np.sin(phi)
    d2 = ((x0 - bx_[hole]) ** 2 + (y0 - by_[hole]) ** 2) / rad[hole] ** 2
    acc = u[:, 2] * gmax < _seed_accept(s, kappa, d2, rr, rad[hole])
    hole, idx, hc, u, rr, phi = hole[acc], idx[acc], hc[acc], u[acc], rr[acc], phi[acc]
    x0, y0 = x0[acc], y0[acc]
    in_band = rr > rad[hole] - band if band > 0.0 else np.zeros(hole.size, dtype=bool)
    head = psi[hole] + axial_offset(u[:, 3], s.crumple_net_orientation_order)
    if np.any(in_band):
        head = np.where(in_band, phi + axial_offset(u[:, 3], s.crumple_rim_radial_order), head)
    cap = _PLAN_RADII * rad[hole]
    lp = np.minimum(kn.tip_m * np.exp(sd * _gauss(u[:, 4], u[:, 5])), cap)
    lm = np.minimum(kn.tip_m * np.exp(sd * _gauss(u[:, 6], u[:, 7])), cap)
    n_a = hole.size
    rid_a = np.arange(n_a)
    # the creases' tips (+ then -), their paths and crossings with earlier creases
    t_ridge = np.concatenate([rid_a, rid_a])
    t_sign = np.concatenate([np.ones(n_a), -np.ones(n_a)])
    th = np.concatenate([hc, hc ^ np.uint64(0x9E3779B97F4A7C15)])
    tips = _grow(
        t_ridge, t_sign, np.concatenate([x0, x0]), np.concatenate([y0, y0]),
        np.concatenate([head, head + math.pi]), np.concatenate([lp, lm]), th, turn,
        cx[hole][t_ridge], cy[hole][t_ridge], rad[hole][t_ridge],
    )  # fmt: skip
    ca, sa, cb, sb = _crossings(tips, tips, lambda ra, rb: ra > rb)
    # the ridges of one hole only meet each other (holes never overlap)
    pass_x = _passes(hc, t_ridge, ca, cb, kn.cross)

    def own_ext(c: np.ndarray, ext: np.ndarray) -> np.ndarray:
        return ext[c]

    ext = _resolve(tips, ca, sa, cb, sb, pass_x, own_ext, True)
    # keep creases in birth order until their length reaches their share of the target
    ridge_len = ext[:n_a] + ext[n_a:]
    keep_a = _cutoff(hole, ridge_len, t_a[hole])
    # --- branches: born after the creases, each on a kept crease ---------------------------
    kept = np.flatnonzero(keep_a)
    real_a = np.bincount(hole[kept], ridge_len[kept], minlength=h_n)
    t_b = np.maximum(target - real_a, 0.0)
    n_bc = np.where(
        t_b > 0.0, np.ceil(_GROW * t_b / max(kn.branch_len_m, 1e-12)).astype(np.int64) + 4, 0
    )
    n_bc = np.minimum(np.where(real_a > 0.0, n_bc, 0), _MAX_CANDIDATES)
    b_hole = np.repeat(np.arange(h_n), n_bc)
    b_idx = np.arange(b_hole.size) - np.repeat(np.cumsum(n_bc) - n_bc, n_bc)
    b_hc = hash_ints(key ^ 0xB4A1, hv[b_hole], b_idx)
    ub = uniform_cols(b_hc, 9)
    # a point uniform along the hole's kept creases (both tips, by length)
    seg_len = np.concatenate([ext[kept], ext[kept + n_a]])  # the kept tips
    seg_tip = np.concatenate([kept, kept + n_a])
    seg_hole = hole[seg_tip % n_a] if n_a else np.zeros(0, dtype=np.int64)
    order = np.lexsort((np.arange(seg_tip.size), seg_hole))
    seg_len, seg_tip, seg_hole = seg_len[order], seg_tip[order], seg_hole[order]
    h_start = np.searchsorted(seg_hole, np.arange(h_n), side="left")
    h_end = np.searchsorted(seg_hole, np.arange(h_n), side="right")
    csum = group_cumsum(seg_len, h_end - h_start)  # each hole's own, from its first tip
    j = np.zeros(b_hole.size, dtype=np.int64)
    pos = np.zeros(b_hole.size)
    for h in np.unique(b_hole):
        q = np.flatnonzero(b_hole == h)
        a_, e_ = int(h_start[h]), int(h_end[h])
        pos[q] = ub[q, 0] * csum[e_ - 1]
        j[q] = np.clip(np.searchsorted(csum[a_:e_], pos[q], side="right"), 0, e_ - a_ - 1) + a_
    p_tip = seg_tip[j] if j.size else np.zeros(0, dtype=np.int64)
    p_s = np.minimum(pos - (csum[j] - seg_len[j]), seg_len[j]) if j.size else np.zeros(0)
    bx, by, bt = _point_on(tips, p_tip, p_s)
    lo_ang, hi_ang = (math.radians(v) for v in s.crumple_net_branch_angle_deg)
    side = np.where(ub[:, 1] < 0.5, 1.0, -1.0)
    b_head = bt + side * (lo_ang + (hi_ang - lo_ang) * ub[:, 2])
    b_len = np.minimum(kn.tip_m * np.exp(sd * _gauss(ub[:, 3], ub[:, 4])),
                       _PLAN_RADII * rad[b_hole])  # fmt: skip
    n_b = b_hole.size
    btips = _grow(
        np.arange(n_b), np.ones(n_b), bx, by, b_head, b_len, b_hc, turn,
        cx[b_hole], cy[b_hole], rad[b_hole],
    )  # fmt: skip
    b_parent = p_tip % n_a if n_b else np.zeros(0, dtype=np.int64)
    # branches stop on kept creases, and on earlier branches
    ca2, sa2, cb2, sb2 = _crossings(btips, tips, lambda ra, rb: keep_a[rb % n_a])
    # (a branch leaves its own crease where it starts: no crossing there)
    start = (sa2 < 1e-3 * STEP_M) & ((cb2 % n_a) == b_parent[ca2]) if n_a else sa2 < 0.0
    ca2, sa2, cb2, sb2 = ca2[~start], sa2[~start], cb2[~start], sb2[~start]
    ca3, sa3, cb3, sb3 = _crossings(btips, btips, lambda ra, rb: ra > rb)
    px2 = _passes(b_hc, np.arange(n_b), ca2, cb2, kn.cross, other=hc[np.arange(2 * n_a) % n_a])
    px3 = _passes(b_hc, np.arange(n_b), ca3, cb3, kn.cross)
    # crease extents are final: stop on them first, then resolve the branches among each other
    crease_ext = ext

    def crease_extent(c: np.ndarray, _ext: np.ndarray) -> np.ndarray:
        return crease_ext[c]

    ext_b0 = _resolve(btips, ca2, sa2, cb2, sb2, px2, crease_extent, False)
    btips_cut = _Tips(btips.ridge, btips.sign, ext_b0, btips.rim, btips.first, btips.count,
                      btips.x, btips.y, btips.s)  # fmt: skip
    ext_b = _resolve(btips_cut, ca3, sa3, cb3, sb3, px3, own_ext, True)
    keep_b = _cutoff(b_hole, ext_b, t_b[b_hole]) if n_b else np.zeros(0, dtype=bool)
    # --- junctions and ends ----------------------------------------------------------------
    alive_a = np.concatenate([keep_a, keep_a])
    stats = _junctions(
        h_n, hole, n_a, ext, keep_a, alive_a, ca, sa, cb, sb, pass_x, tips,
        b_hole, ext_b, keep_b, ca2, sa2, cb2, sb2, px2, ca3, sa3, cb3, sb3, px3, btips, b_parent,
    )  # fmt: skip
    # --- polylines --------------------------------------------------------------------------
    ka = np.flatnonzero(keep_a)
    kb = np.flatnonzero(keep_b)
    va = _polylines(tips, ext, ka, ka + n_a)
    vb = _polylines(btips, ext_b, kb, None)
    # --- rim crossings ----------------------------------------------------------------------
    rc = _rim_crossings(s, key, cx, cy, rad, hv)
    # --- assemble ---------------------------------------------------------------------------
    hole_all = np.concatenate([hole[ka], b_hole[kb], rc[0]])
    kind = np.concatenate([np.zeros(ka.size, np.int64), np.ones(kb.size, np.int64),
                           np.full(rc[0].size, 2, np.int64)])  # fmt: skip
    hid = np.concatenate([hc[ka], b_hc[kb], rc[1]])
    vx = np.concatenate([va[0], vb[0], rc[2][0]])
    vy = np.concatenate([va[1], vb[1], rc[2][1]])
    vn = np.concatenate([va[2], vb[2], rc[2][2]]).astype(np.int64)
    v0 = np.concatenate([[0], np.cumsum(vn)[:-1]]).astype(np.int64)
    # birth rank within each hole: its creases, then its branches (rim crossings: none)
    rank = np.full(hole_all.size, np.nan)
    net = np.flatnonzero(kind < 2)
    if net.size:
        o = net[np.argsort(hole_all[net], kind="stable")]  # by hole, birth order kept
        cnt = np.bincount(hole_all[o], minlength=h_n)
        pos_in = np.arange(o.size) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        rank[o] = (pos_in + 0.5) / cnt[hole_all[o]]
    knots = np.concatenate([stats["knots_a"][ka], stats["knots_b"][kb],
                            np.zeros(rc[0].size, np.int64)])  # fmt: skip
    free = np.concatenate([stats["free_a"][ka], stats["free_b"][kb],
                           np.ones(rc[0].size, np.int64)])  # fmt: skip
    fs = np.concatenate([stats["tip_free"][ka + n_a], np.zeros(kb.size, bool),
                         np.ones(rc[0].size, bool)])  # fmt: skip
    fe = np.concatenate([stats["tip_free"][ka], stats["b_free"][kb], np.ones(rc[0].size, bool)])
    return _assemble(s, h_n, hole_all, kind, hid, rank, vx, vy, v0, vn, fs, fe, knots, free,
                     stats["n_t"], stats["n_x"], stats["n_free"], stats["n_rim"], True)  # fmt: skip


def _assemble(
    s: Any,
    h_n: int,
    hole: np.ndarray,
    kind: np.ndarray,
    hid: np.ndarray,
    rank: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    v0: np.ndarray,
    vn: np.ndarray,
    fs: np.ndarray,
    fe: np.ndarray,
    knots: np.ndarray,
    free: np.ndarray,
    n_t: np.ndarray,
    n_x: np.ndarray,
    n_free: np.ndarray,
    n_rim: np.ndarray,
    labelled: bool,
) -> Nets:
    """Ridges' masses, widths, flaps and vertex factors from their polylines (``Nets``)."""
    u = uniform_cols(hid ^ np.uint64(0x3A55), 10) if hid.size else np.zeros((0, 10))
    length = _lengths(vx, vy, vn)
    mass, fwhm, light = _line_masses(s, u, rank)
    a0, a1, sl, rid = steps(v0, vn, vx, vy)
    vfac, sv, total = _vertex_factors(s, v0, vn, a0, a1, sl, rid, fs, fe, hid)
    # the flaps: a share of the heavy ridges (and of the light ones: faint sheet edges),
    # narrowing to nothing at the ridge's ends
    share = np.where(light, s.crumple_net_flap_light_fraction, s.crumple_net_flap_fraction)
    fl = u[:, 4] < share
    side = np.where(fl, np.where(u[:, 5] < 0.5, 1, -1), 0).astype(np.int64)
    lo, hi = s.crumple_net_flap_layers
    layers = np.where(fl, lo + (hi - lo) * u[:, 6], 0.0)
    w_lo, w_hi = (v * _NM for v in s.crumple_net_flap_width_nm)
    width = np.where(fl, log_uniform(u[:, 7], w_lo, w_hi), 0.0)
    vr = np.repeat(np.arange(vn.size), vn)
    wv = width[vr]
    corner = math.radians(s.crumple_net_flap_corner_deg)
    if corner < 0.5 * math.pi:  # its ends narrow at this angle to the fold line
        end = wv / math.tan(corner)
        vfw = wv * np.clip(np.minimum(sv, total - sv) / np.maximum(end, 1e-300), 0.0, 1.0)
    else:
        vfw = wv.copy()
    if np.any(fl):
        vfw = np.minimum(vfw, _bend_room(vx, vy, a0, a1, sl, rid, side, vx.size))
    # the hole's film: each step's mean of (ridge + flap) line mass x factor, times its length
    lm = (mass[vr] + layers[vr] * vfw * (1.0 - 0.5 * s.crumple_net_flap_grade)) * vfac
    rmass = np.bincount(hole[rid], 0.5 * sl * (lm[a0] + lm[a1]), minlength=h_n)
    hlen = np.bincount(hole[kind < 2], length[kind < 2], minlength=h_n)
    return Nets(
        hole, kind, length, mass, fwhm, knots, free, hid, vx, vy, v0, vn, rmass, hlen,
        n_t, n_x, n_free, n_rim, vfac, side, layers, width, vfw, labelled,
    )  # fmt: skip


def _bend_room(
    vx: np.ndarray,
    vy: np.ndarray,
    a0: np.ndarray,
    a1: np.ndarray,
    sl: np.ndarray,
    rid: np.ndarray,
    side: np.ndarray,
    nv: int,
) -> np.ndarray:
    """How wide (m) a flap may be at each vertex: ``_FLAP_BEND_SHARE`` of the distance at
    which, on the flap's side of the fold, the bisectors at its steps' two ends meet (where
    the fold bends toward the flap, the flap cannot be offset farther than that without
    folding over itself); infinite on the outer side of every bend."""
    out = np.full(nv, np.inf)
    if sl.size == 0:
        return out
    tx = (vx[a1] - vx[a0]) / np.maximum(sl, 1e-300)
    ty = (vy[a1] - vy[a0]) / np.maximum(sl, 1e-300)
    # each interior vertex's signed turn (left positive), from its step in to its step out
    turn = np.zeros(nv)
    nxt = np.flatnonzero(rid[1:] == rid[:-1])  # step k and k + 1 of one ridge meet at a1[k]
    ang = np.arctan2(tx[nxt] * ty[nxt + 1] - ty[nxt] * tx[nxt + 1],
                     tx[nxt] * tx[nxt + 1] + ty[nxt] * ty[nxt + 1])  # fmt: skip
    turn[a1[nxt]] = ang
    sd = side[rid].astype(np.float64)
    # tan of the half-turn toward the flap's side at each end of each step
    t0 = np.tan(0.5 * np.clip(turn[a0] * sd, 0.0, 0.99 * math.pi))
    t1 = np.tan(0.5 * np.clip(turn[a1] * sd, 0.0, 0.99 * math.pi))
    cross = sl / np.maximum(t0 + t1, 1e-300)
    np.minimum.at(out, a0, _FLAP_BEND_SHARE * cross)
    np.minimum.at(out, a1, _FLAP_BEND_SHARE * cross)
    return out


def steps(
    v0: np.ndarray, vn: np.ndarray, vx: np.ndarray, vy: np.ndarray
) -> tuple[np.ndarray, ...]:
    """The steps of flat polylines: (first vertex, second vertex, length, ridge) each."""
    ns = np.maximum(vn - 1, 0)
    rid = np.repeat(np.arange(vn.size), ns)
    a0 = v0[rid] + (np.arange(rid.size) - np.repeat(np.cumsum(ns) - ns, ns))
    a1 = a0 + 1
    return a0, a1, np.hypot(vx[a1] - vx[a0], vy[a1] - vy[a0]), rid


def _vertex_factors(
    s: Any,
    v0: np.ndarray,
    vn: np.ndarray,
    a0: np.ndarray,
    a1: np.ndarray,
    sl: np.ndarray,
    rid: np.ndarray,
    fs: np.ndarray,
    fe: np.ndarray,
    hid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each vertex's line-mass factor: 1, falling linearly to 0 over ``end_taper_nm`` toward a
    free end, times a smooth log-normal factor along the ridge (``mass_along_cv``: hashed
    normals every ``mass_along_corr_nm``, interpolated at unit variance), the latter
    renormalised so a ridge holds its tapered length's worth (the trapezoid over its steps);
    with each vertex's arclength from its ridge's start and its ridge's length."""
    nv = int(vn.sum()) if vn.size else 0
    f = np.ones(nv)
    sv = np.zeros(nv)
    if nv == 0 or sl.size == 0:
        return f, sv, sv.copy()
    sv[a1] = group_cumsum(sl, np.maximum(vn - 1, 0))  # arclength from the ridge's start
    vr = np.repeat(np.arange(vn.size), vn)
    total = np.bincount(rid, sl, minlength=vn.size)[vr]
    taper = s.crumple_net_end_taper_nm * _NM
    if taper > 0.0:
        f = np.where(fs[vr], np.minimum(f, sv / taper), f)
        f = np.where(fe[vr], np.minimum(f, (total - sv) / taper), f)
        f = np.clip(f, 0.0, 1.0)
    cv = s.crumple_net_mass_along_cv
    if cv > 0.0:
        corr = s.crumple_net_mass_along_corr_nm * _NM
        sig = math.sqrt(math.log1p(cv * cv))
        ph = uniform_cols(hid ^ np.uint64(0xA10C), 1)[:, 0]
        t = sv / corr + ph[vr]
        k = np.floor(t).astype(np.int64)
        w = t - k
        hv = hid.view(np.int64)[vr]
        g0 = uniform_cols(hash_ints(0xA10D, hv, k), 2)
        g1 = uniform_cols(hash_ints(0xA10D, hv, k + 1), 2)
        z = ((1.0 - w) * _gauss(g0[:, 0], g0[:, 1]) + w * _gauss(g1[:, 0], g1[:, 1])) / np.sqrt(
            (1.0 - w) ** 2 + w * w
        )
        a = np.exp(sig * z - 0.5 * sig * sig)
        base = np.bincount(rid, 0.5 * sl * (f[a0] + f[a1]), minlength=vn.size)
        fa = f * a
        got = np.bincount(rid, 0.5 * sl * (fa[a0] + fa[a1]), minlength=vn.size)
        norm = np.divide(base, got, out=np.ones(vn.size), where=got > 0.0)
        f = fa * norm[vr]
    return f, sv, total


def _passes(
    hc: np.ndarray,
    ridge_of_tip: np.ndarray,
    ca: np.ndarray,
    cb: np.ndarray,
    p: float,
    other: np.ndarray | None = None,
) -> np.ndarray:
    """Whether a tip passes through each ridge it meets (probability ``p``), hashed from the
    pair of ridges' hashes."""
    if ca.size == 0 or p <= 0.0:
        return np.zeros(ca.size, dtype=bool)
    ha = hc[ridge_of_tip[ca] % hc.size] if other is None else hc[ca]
    hb = hc[ridge_of_tip[cb] % hc.size] if other is None else other[cb]
    u = uniform_cols(hash_ints(0xC2055, ha.view(np.int64), hb.view(np.int64)), 1)[:, 0]
    return u < p


def _cutoff(hole: np.ndarray, length: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Ridges kept in birth order (their order within each hole) until their summed length
    reaches the hole's target: a ridge is kept while the length before it falls short."""
    if hole.size == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(hole, kind="stable")
    counts = np.bincount(hole, minlength=int(hole.max()) + 1)
    lo = length[order]
    before = group_cumsum(lo, counts) - lo  # each hole's own sum, in birth order
    keep = np.zeros(hole.size, dtype=bool)
    keep[order] = before < target[order]
    return keep


def group_cumsum(v: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Cumulative sums of ``v`` restarting at each of its groups (``n`` elements each, in
    order), each group summed on its own: no rounding carries from one group (a hole, a tip)
    into the next, so a hole's network is the same whichever holes are drawn with it. Groups
    are padded to the next power of two of their own length, bucket by bucket (memory at most
    twice the data's)."""
    v = np.asarray(v, dtype=np.float64)
    n = np.asarray(n, dtype=np.int64)
    if v.size == 0:
        return v.copy()
    rows = np.repeat(np.arange(n.size), n)
    cols = np.arange(v.size) - np.repeat(np.cumsum(n) - n, n)
    out = np.empty(v.size)
    width = np.ones(n.size, dtype=np.int64)
    big = n > 1
    width[big] = 1 << np.ceil(np.log2(n[big])).astype(np.int64)
    for wd in np.unique(width[n > 0]):
        g = np.flatnonzero(width == wd)
        slot = np.full(n.size, -1, dtype=np.int64)
        slot[g] = np.arange(g.size)
        el = slot[rows] >= 0
        pad = np.zeros((g.size, int(wd)))
        pad[slot[rows[el]], cols[el]] = v[el]
        out[el] = np.cumsum(pad, axis=1)[slot[rows[el]], cols[el]]
    return out


def _point_on(tips: _Tips, tip: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, ...]:
    """Points at arclength ``s`` along tips, and the tips' headings there (radians)."""
    if tip.size == 0:
        z = np.zeros(0)
        return z, z, z
    st = np.clip(np.floor(s / STEP_M).astype(np.int64), 0, tips.count[tip] - 1)
    i0 = tips.first[tip] + st
    x0, y0, s0 = tips.x[i0], tips.y[i0], tips.s[i0]
    x1, y1, s1 = tips.x[i0 + 1], tips.y[i0 + 1], tips.s[i0 + 1]
    f = np.clip((s - s0) / np.maximum(s1 - s0, 1e-300), 0.0, 1.0)
    return x0 + f * (x1 - x0), y0 + f * (y1 - y0), np.arctan2(y1 - y0, x1 - x0)


def _polylines(
    tips: _Tips, ext: np.ndarray, plus: np.ndarray, minus: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each kept ridge's polyline (its minus tip reversed, then its plus tip, each cut at its
    extent), as flat vertices and a count per ridge: (x, y, count)."""
    nv = tips.x.size
    n = tips.count
    # vertices strictly before a tip's extent (the seed at least), then its cut end
    k = np.clip(np.ceil(ext / STEP_M - 1e-9).astype(np.int64), 1, n)
    a = tips.first + k - 1
    f = np.clip((ext - tips.s[a]) / np.maximum(tips.s[a + 1] - tips.s[a], 1e-300), 0.0, 1.0)
    cx = np.concatenate([tips.x, tips.x[a] + f * (tips.x[a + 1] - tips.x[a])])
    cy = np.concatenate([tips.y, tips.y[a] + f * (tips.y[a + 1] - tips.y[a])])
    kp, ap = k[plus], tips.first[plus]
    if minus is None:
        cnt = kp + 1
        r = np.repeat(np.arange(plus.size), cnt)
        pos = np.arange(r.size) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        idx = np.where(pos < kp[r], ap[r] + pos, nv + plus[r])
    else:
        km, am = k[minus], tips.first[minus]
        cnt = km + kp + 1
        r = np.repeat(np.arange(plus.size), cnt)
        pos = np.arange(r.size) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        idx = np.where(
            pos == 0,
            nv + minus[r],
            np.where(
                pos <= km[r],
                am[r] + km[r] - pos,
                np.where(pos < cnt[r] - 1, ap[r] + pos - km[r], nv + plus[r]),
            ),
        )
    return cx[idx], cy[idx], cnt


def _lengths(x: np.ndarray, y: np.ndarray, cnt: np.ndarray) -> np.ndarray:
    """Each polyline's length, from flat vertices and counts."""
    if cnt.size == 0:
        return np.zeros(0)
    r = np.repeat(np.arange(cnt.size), cnt)
    d = np.hypot(np.diff(x), np.diff(y))
    same = r[1:] == r[:-1]
    return np.bincount(r[1:][same], d[same], minlength=cnt.size)


def _line_masses(
    s: Any, u: np.ndarray, rank: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Line mass (sheets x m), FWHM (m) and lightness of ridges from their uniforms and birth
    ranks (nan: none): the quantile q = Phi(r z_rank + sqrt(1 - r^2) z) (r the rank
    correlation, z_rank the normal quantile of 1 - rank, z the ridge's own normal); q below
    ``light_fraction`` a light ridge (log-uniform in ``light_mass_nm``), else ``line_mass_min``
    + the exponential's quantile of (q - light) / (1 - light)."""
    zu = _gauss(u[:, 0], u[:, 3])
    rc = s.crumple_net_mass_rank_corr
    if rc > 0.0 and u.shape[0]:
        has = np.isfinite(rank)
        zr = norm_ppf(np.where(has, 1.0 - rank, 0.5))
        zu = np.where(has, rc * zr + math.sqrt(1.0 - rc * rc) * zu, zu)
    q = np.clip(norm_cdf(zu), 1e-12, 1.0 - 1e-12)
    fl = s.crumple_net_light_fraction
    light = q < fl
    qh = np.clip((q - fl) / (1.0 - fl), 0.0, 1.0 - 1e-12)
    m_nm = s.crumple_net_line_mass_min - s.crumple_net_line_mass_mean * np.log1p(-qh)
    if fl > 0.0:
        lo, hi = s.crumple_net_light_mass_nm
        v = np.clip(q / fl, 0.0, 1.0)
        m_nm = np.where(light, log_uniform(v, lo, hi), m_nm)
    fwhm = np.minimum(
        s.crumple_net_fwhm_at_100_nm
        * (np.maximum(m_nm, 1e-6) / 100.0) ** s.crumple_net_fwhm_mass_exponent
        * np.exp(s.crumple_net_fwhm_scatter * _gauss(u[:, 1], u[:, 2])),
        s.crumple_net_fwhm_max_nm,
    )
    return m_nm * _NM, fwhm * _NM, light


def _rim_crossings(
    s: Any, key: int, cx: np.ndarray, cy: np.ndarray, rad: np.ndarray, hv: np.ndarray
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    """Ridges running from inside the rim across it, radial where they start: (hole, hash,
    polylines as (x, y, count))."""
    rate = s.crumple_rim_cross_per_um
    if rate <= 0.0 or cx.size == 0:
        z = np.zeros(0)
        return np.zeros(0, np.int64), np.zeros(0, np.uint64), (z, z, np.zeros(0, np.int64))
    lam = rate * 2.0 * math.pi * rad / _UM
    un = uniform_cols(hash_ints(key ^ 0x41C0, hv), 1)[:, 0]
    n = _poisson_vec(un, lam).astype(np.int64)
    hole = np.repeat(np.arange(cx.size), n)
    idx = np.arange(hole.size) - np.repeat(np.cumsum(n) - n, n)
    h = hash_ints(key ^ 0x41C1, hv[hole], idx)
    u = uniform_cols(h, 4)
    d_lo, d_hi = (v * _NM for v in s.crumple_rim_cross_depth_nm)
    depth = np.minimum(d_lo + (d_hi - d_lo) * u[:, 0], 0.5 * rad[hole])
    lo, hi = (v * _NM for v in s.crumple_rim_cross_length_nm)
    out_len = lo * (hi / lo) ** u[:, 1] if hi > lo else np.full(hole.size, lo)
    phi = 2.0 * math.pi * u[:, 2]
    r0 = rad[hole] - depth
    x0 = cx[hole] + r0 * np.cos(phi)
    y0 = cy[hole] + r0 * np.sin(phi)
    # radial at its start, then turning as every ridge does
    turn = _turning(s)
    far = np.full(hole.size, np.inf)
    tips = _grow(np.arange(hole.size), np.ones(hole.size), x0, y0, phi, depth + out_len,
                 h, turn, cx[hole], cy[hole], far)  # fmt: skip
    polys = _polylines(tips, tips.plan, np.arange(hole.size), None)
    return hole, h, polys


def _junctions(
    h_n: int,
    hole: np.ndarray,
    n_a: int,
    ext: np.ndarray,
    keep_a: np.ndarray,
    alive_a: np.ndarray,
    ca: np.ndarray,
    sa: np.ndarray,
    cb: np.ndarray,
    sb: np.ndarray,
    pass_x: np.ndarray,
    tips: _Tips,
    b_hole: np.ndarray,
    ext_b: np.ndarray,
    keep_b: np.ndarray,
    ca2: np.ndarray,
    sa2: np.ndarray,
    cb2: np.ndarray,
    sb2: np.ndarray,
    px2: np.ndarray,
    ca3: np.ndarray,
    sa3: np.ndarray,
    cb3: np.ndarray,
    sb3: np.ndarray,
    px3: np.ndarray,
    btips: _Tips,
    b_parent: np.ndarray,
) -> dict[str, np.ndarray]:
    """Junctions (T: a tip stopped on a ridge, or a branch's start; X: a tip passing through
    one) and free ends of the kept network, per hole and per ridge."""
    n_b = b_hole.size
    knots_a = np.zeros(n_a, np.int64)
    knots_b = np.zeros(n_b, np.int64)
    free_a = np.zeros(n_a, np.int64)
    free_b = np.zeros(n_b, np.int64)
    n_t = np.zeros(h_n, np.int64)
    n_x = np.zeros(h_n, np.int64)
    n_free = np.zeros(h_n, np.int64)
    n_rim = np.zeros(h_n, np.int64)
    eps = 1e-12
    # crease tips: stopped at a crossing (T), at the rim, or free
    tip_r = np.arange(2 * n_a) % max(n_a, 1)
    plan = tips.plan
    on = alive_a
    end_rim = on & (ext >= tips.rim - eps) & (tips.rim < plan)
    stopped = on & ~end_rim & (ext < plan - eps)
    free = on & ~end_rim & ~stopped
    np.add.at(free_a, tip_r[free], 1)
    np.add.at(n_free, hole[tip_r[free]], 1)
    np.add.at(n_rim, hole[tip_r[end_rim]], 1)
    np.add.at(n_t, hole[tip_r[stopped]], 1)
    np.add.at(knots_a, tip_r[stopped], 1)
    # ... and on the ridge each stopped on (the crossing at its extent)
    hit = (sa >= ext[ca] - 1e-12) & (sa <= ext[ca] + 1e-12) & ~pass_x & alive_a[ca]
    hit &= alive_a[cb] & (sb <= ext[cb])
    np.add.at(knots_a, tip_r[cb[hit]], 1)
    # crossings passed through, both ridges there: X
    xx = pass_x & alive_a[ca] & alive_a[cb] & (sa <= ext[ca]) & (sb <= ext[cb])
    np.add.at(n_x, hole[tip_r[ca[xx]]], 1)
    np.add.at(knots_a, tip_r[ca[xx]], 1)
    np.add.at(knots_a, tip_r[cb[xx]], 1)
    b_free = np.zeros(n_b, dtype=bool)
    if n_b:
        bb = keep_b
        b_end_rim = bb & (ext_b >= btips.rim - eps) & (btips.rim < btips.plan)
        b_stop = bb & ~b_end_rim & (ext_b < btips.plan - eps)
        b_free = bb & ~b_end_rim & ~b_stop
        np.add.at(free_b, np.flatnonzero(b_free), 1)
        np.add.at(n_free, b_hole[b_free], 1)
        np.add.at(n_rim, b_hole[b_end_rim], 1)
        np.add.at(n_t, b_hole[b_stop], 1)
        knots_b[b_stop] += 1
        # every kept branch starts on its crease: a T
        np.add.at(n_t, b_hole[bb], 1)
        knots_b[bb] += 1
        np.add.at(knots_a, b_parent[bb], 1)
        # branch tips ending on creases or earlier branches
        h2 = (sa2 >= ext_b[ca2] - 1e-12) & (sa2 <= ext_b[ca2] + 1e-12) & ~px2 & bb[ca2]
        h2 &= alive_a[cb2] & (sb2 <= ext[cb2])
        np.add.at(knots_a, tip_r[cb2[h2]], 1)
        h3 = (sa3 >= ext_b[ca3] - 1e-12) & (sa3 <= ext_b[ca3] + 1e-12) & ~px3 & bb[ca3]
        h3 &= bb[cb3] & (sb3 <= ext_b[cb3])
        np.add.at(knots_b, cb3[h3], 1)
        x2 = px2 & bb[ca2] & alive_a[cb2] & (sa2 <= ext_b[ca2]) & (sb2 <= ext[cb2])
        x3 = px3 & bb[ca3] & bb[cb3] & (sa3 <= ext_b[ca3]) & (sb3 <= ext_b[cb3])
        np.add.at(n_x, b_hole[ca2[x2]], 1)
        np.add.at(n_x, b_hole[ca3[x3]], 1)
        np.add.at(knots_b, ca2[x2], 1)
        np.add.at(knots_a, tip_r[cb2[x2]], 1)
        np.add.at(knots_b, ca3[x3], 1)
        np.add.at(knots_b, cb3[x3], 1)
    return {
        "tip_free": free, "b_free": b_free,
        "knots_a": knots_a, "knots_b": knots_b, "free_a": free_a, "free_b": free_b,
        "n_t": n_t, "n_x": n_x, "n_free": n_free, "n_rim": n_rim,
    }  # fmt: skip


def sketch_nets(
    s: Any,
    kn: NetKnobs,
    key: int,
    cx: np.ndarray,
    cy: np.ndarray,
    rad: np.ndarray,
    hh: np.ndarray,
    min_len: float = 0.0,
) -> Nets:
    """A cheap stand-in for ``hole_nets`` where ridges are a pixel or less wide: the hole's
    ridge length as straight edges (log-normal lengths of the knobs' mean edge length, sd
    ``edge_length_ln_sd``, their median at least ``min_len``: edges far shorter than a pixel
    are drawn as fewer, longer ones) seeded on the density profile, cut at the rim, with the
    network's masses (birth rank: the seed order), flaps and rim crossings; no junctions, no
    taper, no labels. The same ridge length and, on average, the same mass as a full
    network."""
    h_n = cx.size
    rho = s.crumple_net_density_um_per_um2 * 1e6
    target = rho * math.pi * rad * rad
    kappa, gmax, gbar = seed_profile(s, rad)
    sd = s.crumple_net_edge_length_ln_sd
    med = max(kn.edge_mean_m * math.exp(-0.5 * sd * sd), min_len)
    mean_len = med * math.exp(0.5 * sd * sd)
    band = s.crumple_rim_band_nm * _NM
    hv = np.asarray(hh, dtype=np.uint64).view(np.int64)
    k2 = key ^ 0x5E7C
    psi = math.pi * uniform_cols(hash_ints(key ^ 0x0D1E, hv), 1)[:, 0]
    bx_, by_ = _bump(s, key, cx, cy, rad, hv)
    n_c = np.minimum(np.ceil(_GROW * target / max(mean_len, 1e-12) * gmax / gbar), 4.0 *
                     _MAX_CANDIDATES).astype(np.int64) + 4  # fmt: skip
    hole = np.repeat(np.arange(h_n), n_c)
    idx = np.arange(hole.size) - np.repeat(np.cumsum(n_c) - n_c, n_c)
    hc = hash_ints(k2, hv[hole], idx)
    u = uniform_cols(hc, 6)
    rr = np.sqrt(u[:, 0]) * rad[hole]
    phi = 2.0 * math.pi * u[:, 1]
    x0 = cx[hole] + rr * np.cos(phi)
    y0 = cy[hole] + rr * np.sin(phi)
    d2 = ((x0 - bx_[hole]) ** 2 + (y0 - by_[hole]) ** 2) / rad[hole] ** 2
    acc = u[:, 2] * gmax < _seed_accept(s, kappa, d2, rr, rad[hole])
    hole, hc, u, rr, phi, x0, y0 = (v[acc] for v in (hole, hc, u, rr, phi, x0, y0))
    in_band = rr > rad[hole] - band if band > 0.0 else np.zeros(hole.size, dtype=bool)
    head = psi[hole] + axial_offset(u[:, 3], s.crumple_net_orientation_order)
    head = np.where(in_band, phi + axial_offset(u[:, 3], s.crumple_rim_radial_order), head)
    ln = med * np.exp(sd * _gauss(u[:, 4], u[:, 5]))
    tx, ty = np.cos(head), np.sin(head)
    # the segment's two ends, cut at the rim: |p + t d - c| = R for t in [-l/2, l/2]
    px, py = x0 - cx[hole], y0 - cy[hole]
    b_ = px * tx + py * ty
    c_ = px * px + py * py - rad[hole] ** 2
    root = np.sqrt(np.maximum(b_ * b_ - c_, 0.0))
    t0 = np.maximum(-0.5 * ln, -b_ - root)
    t1 = np.minimum(0.5 * ln, -b_ + root)
    seg = np.maximum(t1 - t0, 0.0)
    keep = _cutoff(hole, seg, target[hole]) & (seg > 0.0)
    hole, hc, x0, y0, tx, ty, t0, t1 = (v[keep] for v in (hole, hc, x0, y0, tx, ty, t0, t1))
    n = hole.size
    rank = np.full(n, np.nan)
    if n:
        cnt = np.bincount(hole, minlength=h_n)
        pos_in = np.arange(n) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        rank = (pos_in + 0.5) / cnt[hole]
    vx = np.stack([x0 + t0 * tx, x0 + t1 * tx], 1).ravel()
    vy = np.stack([y0 + t0 * ty, y0 + t1 * ty], 1).ravel()
    vn = np.full(n, 2, dtype=np.int64)
    rc = _rim_crossings(s, key, cx, cy, rad, hv)
    hole_all = np.concatenate([hole, rc[0]])
    m_rc = rc[0].size
    kind = np.concatenate([np.zeros(n, np.int64), np.full(m_rc, 2, np.int64)])
    vx = np.concatenate([vx, rc[2][0]])
    vy = np.concatenate([vy, rc[2][1]])
    vn = np.concatenate([vn, rc[2][2]]).astype(np.int64)
    v0 = np.concatenate([[0], np.cumsum(vn)[:-1]]).astype(np.int64)
    nr = hole_all.size
    z_h = np.zeros(h_n, np.int64)
    no = np.zeros(nr, dtype=bool)
    return _assemble(s, h_n, hole_all, kind, np.concatenate([hc, rc[1]]),
                     np.concatenate([rank, np.full(m_rc, np.nan)]), vx, vy, v0, vn, no, no,
                     np.zeros(nr, np.int64), np.zeros(nr, np.int64), z_h, z_h, z_h, z_h,
                     False)  # fmt: skip


def net_ids(nets: Nets) -> np.ndarray:
    """Instance ids of the ridges (from their hashes)."""
    return instance_ids(nets.hid ^ np.uint64(0x7E7))


# ---------------------------------------------------------------------------------------------
# one view: the bunches with the band, the networks, the openings (run by worlds/_tmd.py)
# ---------------------------------------------------------------------------------------------

#: A ridge is labelled from this many pixels long; at most this many ridges a view (the
#: longest of those reaching it).
_RIDGE_LABEL_PX = 4.0
_MAX_RIDGE_INSTANCES = 3000
#: A ridge's cross-section is cut at this many sd; its sd is widened to at least this many
#: pixels (sigma^2 + floor^2: a pixel's own box), a flap to at least this many pixels wide,
#: so no ridge or flap falls between the pixel centres.
GAUSS_CUT = 2.5
_SIGMA_FLOOR_PX = 0.5
_FLAP_FLOOR_PX = 1.5
#: A band reaches past its step's ends by its half-width times the tangent of the half-turn
#: there, at most this (a sharper bend leaves its outer corner to the bisector's other side).
_MITER_TAN = 1.0


#: A window grid's perforations drawn as hole lattices ("staggered":
#: the grouped path), every hole ``grid_pore_um`` across; "single" is one pore, not a lattice.
_LATTICE_PERFORATIONS = ("square", "hex", "staggered")


def hole_radius(s: Any, w: Any = None) -> float:
    """The nominal radius of the support's holes (m): a window grid's pores, a holey film's
    regular holes, a lattice support-film product's (``_supports.lattice_hole_radius``: the
    world's ``w`` own product, its priors drawn, else the spec's); 0 where holes have no
    single size (random holes, lacey, none, a single pore)."""
    if s.carrier == "window_grid":
        return 0.5 * s.grid_pore_um * _UM if s.grid_perforation in _LATTICE_PERFORATIONS else 0.0
    plan = getattr(w, "sf_plan", None)
    sf = plan.film if plan is not None else s.support_film
    if sf is not None and sf.base == "lattice":  # support films: the product's holes
        return lattice_hole_radius(sf)
    if s.support == "holey" and s.holes == "regular":
        return 0.5 * s.hole_diameter_um * _UM
    return 0.0


def band_mean(gain: float, band: float, level: float) -> float:
    """The mean over a hole of the bunches' density profile 1 + gain (1 - 2 rho^2) times the
    band's level (rho > 1 - ``band``, a share of the radius)."""
    if band <= 0.0 or level >= 1.0:
        return 1.0
    r0 = max(1.0 - band, 0.0)
    part = (1.0 + gain) * (1.0 - r0 * r0) - gain * (1.0 - r0**4)
    return 1.0 - (1.0 - level) * part


def _intact(m: Any, x: np.ndarray, y: np.ndarray, hh: np.ndarray) -> np.ndarray:
    """Whether each hole's (first) film is whole: the state ``_tmd.Morph._hole_tears`` draws
    from the same hash (a film thicker than ``hole_tear_max_layers`` never tears)."""
    s, w = m.s, m.w
    f1 = s.hole_film_intact_fraction
    if f1 >= 1.0 or x.size == 0:
        return np.ones(x.size, dtype=bool)
    u = uniform_cols(hash_ints(w.key("hole_film"), np.asarray(hh, np.uint64).view(np.int64)), 4)
    ok = u[:, 0] < f1
    if s.hole_tear_max_layers > 0 and not np.all(ok):
        q = np.flatnonzero(~ok)
        ok[q] = m.layers_at(x[q], y[q]) > s.hole_tear_max_layers
    return ok


def _disc_pixels(g: Any, cx: float, cy: float, r: float) -> np.ndarray:
    """Flat indices of the pixels whose centres lie within ``r`` of (cx, cy)."""
    corners_x = np.array([cx - r, cx + r, cx - r, cx + r])
    corners_y = np.array([cy - r, cy - r, cy + r, cy + r])
    col, row = g.world_to_pixel(corners_x, corners_y)
    j0, j1 = max(math.floor(col.min()) - 1, 0), min(math.ceil(col.max()) + 1, g.nx)
    i0, i1 = max(math.floor(row.min()) - 1, 0), min(math.ceil(row.max()) + 1, g.ny)
    if j1 <= j0 or i1 <= i0:
        return np.zeros(0, dtype=np.int64)
    cc = np.arange(j0, j1, dtype=np.float64) + 0.5
    rr = np.arange(i0, i1, dtype=np.float64) + 0.5
    xx, yy = g.pixel_to_world(cc[None, :], rr[:, None])
    xx, yy = np.broadcast_to(xx, (rr.size, cc.size)), np.broadcast_to(yy, (rr.size, cc.size))
    inside = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    flat = np.arange(i0, i1)[:, None] * g.nx + np.arange(j0, j1)[None, :]
    return flat[inside].astype(np.int64)


def net_reach(s: Any) -> float:
    """How far past its hole's rim any part of a network can reach (m): a rim crossing's
    length past the rim, then a flap's width or a ridge's cut cross-section at its widest
    (``crumple_net_fwhm_max_nm``) or a flap's width or rounded end (the pixel floors add to it
    in ``_render``)."""
    sig = s.crumple_net_fwhm_max_nm * _NM / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    flap = 0.0
    if s.crumple_net_flap_fraction > 0.0:  # its width, or its rounded end
        rise = s.crumple_net_flap_rise * s.crumple_net_fwhm_max_nm * _NM
        flap = max(s.crumple_net_flap_width_nm[1] * _NM, GAUSS_CUT * rise)
    cross = s.crumple_rim_cross_length_nm[1] * _NM if s.crumple_rim_cross_per_um > 0.0 else 0.0
    return cross + max(GAUSS_CUT * sig, flap)


class _ViewNets:
    """The holes whose networks may reach a view and their networks, full or sketched by the
    pixel size (module docstring; drawn before the film test, ``finish`` keeps those over
    whole film)."""

    def __init__(self, m: Any) -> None:
        r, s, w = m.r, m.s, m.w
        self.ok = False
        rn = hole_radius(s, w)
        if rn <= 0.0:
            return
        size = 2.0 * rn / r.p
        if size >= _NET_FULL_HOLE_PX:
            cap, full = _MAX_NET_HOLES, True
        elif size >= _NET_SKETCH_HOLE_PX:
            cap, full = _MAX_SKETCH_HOLES, False
        else:
            return
        # a hole's network reaches its rim plus this, the pixel floors and a pixel included
        margin = net_reach(s) + (GAUSS_CUT * _SIGMA_FLOOR_PX + _FLAP_FLOOR_PX + 2.0) * r.p
        holes = r._hole_list(max(4 * cap, 64), margin)  # (a box count: culled below)
        if holes is None:
            return
        x, y, rad, hh = holes
        near = r._cull(x, y, rad + margin)
        x, y, rad, hh = x[near], y[near], rad[near], hh[near]
        if x.size == 0:
            return
        if x.size > cap:
            if not full or x.size > _MAX_SKETCH_HOLES:
                return
            full = False  # too many for full networks: sketches
        keep = _intact(m, x, y, hh)
        if s.crumple_max_layers > 0 and np.any(keep):
            k = np.flatnonzero(keep)
            keep[k] = m.crumple_ok(x[k], y[k])
        x, y, rad, hh = x[keep], y[keep], rad[keep], hh[keep]
        if x.size == 0:
            return
        self.x, self.y, self.rad, self.hh = x, y, rad, hh
        kn = solve_knobs(s, rn)
        if full:
            self.nets = hole_nets(s, kn, w.key("crumple_net"), x, y, rad, hh)
        else:
            self.nets = sketch_nets(s, kn, w.key("crumple_net"), x, y, rad, hh,
                                    _SKETCH_MIN_PX * r.p)  # fmt: skip
        self.ok = True

    def member(self, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        """The index of the hole holding each point, -1 for none (holes of one radius that
        never overlap: a grid of cells a radius wide holds at most one centre each)."""
        out = np.full(px.shape, -1, dtype=np.int64)
        if px.size == 0:
            return out
        cell = float(self.rad.min())
        hx = np.floor(self.x / cell).astype(np.int64)
        hy = np.floor(self.y / cell).astype(np.int64)
        ox, oy = int(hx.min()) - 2, int(hy.min()) - 2
        span = int(hy.max()) - oy + 3
        hk = (hx - ox) * span + (hy - oy)
        order = np.argsort(hk, kind="stable")
        sk = hk[order]
        qx = np.floor(px / cell).astype(np.int64)
        qy = np.floor(py / cell).astype(np.int64)
        reach = math.ceil(float(self.rad.max()) / cell)
        for dx_ in range(-reach, reach + 1):
            for dy_ in range(-reach, reach + 1):
                kx, ky = qx + dx_ - ox, qy + dy_ - oy
                ok = (kx >= 0) & (ky >= 0) & (ky < span)
                key = np.where(ok, kx * span + ky, -1)
                at = np.clip(np.searchsorted(sk, key), 0, sk.size - 1)
                hit = ok & (sk[at] == key)
                h = order[at]
                inside = hit & ((px - self.x[h]) ** 2 + (py - self.y[h]) ** 2 < self.rad[h] ** 2)
                out[inside] = h[inside]
        return out


def pending(m: Any) -> list:
    """The crumpled bunches (``_tmd.Morph.pending``'s, with the rim band and their shapes) and
    the ridge networks over whole holes, made of a share of the bunches anchored in them
    (module docstring)."""
    from ._tmd import _FILL_TILE_M, _MAX_FILL, _SQRT3, _mean_lu, _mean_lu2

    s, r = m.s, m.r
    if s.crumple_fill_share <= 0.0:
        return []
    lay = float(m.w.layers)
    irr = s.crumple_fill_irregularity
    mu, var = 1.0 - 0.5 * irr, irr * irr / 12.0
    lo, hi = (v * _UM for v in s.crumple_fill_size_um)
    mean_area = _SQRT3 / 2.0 * _mean_lu2(lo, hi) * (mu * mu - var)
    lam = -math.log(1.0 - s.crumple_fill_share) / mean_area
    mean_extra = -math.log(1.0 - s.crumple_fill_share) * _mean_lu(*s.crumple_fill_layers) * lay
    gain = s.crumple_fill_centre_gain
    reach = 0.5 * hi * 2.0 / _SQRT3 * fill_reach(s)
    rn = hole_radius(s, m.w)
    band = s.crumple_rim_band_nm * _NM / rn if rn > 0.0 and s.crumple_rim_band_nm > 0.0 else 0.0
    level = s.crumple_rim_band_level
    vn = _ViewNets(m) if s.crumple_net_density_um_per_um2 > 0.0 else None
    if vn is not None and not vn.ok:
        vn = None
    nh = vn.x.size if vn is not None else 0
    b = r.g.world_bounds(reach)
    area = (b[2] - b[0]) * (b[3] - b[1])
    mean_regime = lam * (1.0 + gain) * area > _MAX_FILL
    if not mean_regime:
        if nh:  # every bunch anchored in a hole with a network: its slack
            b = (
                min(b[0], float((vn.x - vn.rad).min())),
                min(b[1], float((vn.y - vn.rad).min())),
                max(b[2], float((vn.x + vn.rad).max())),
                max(b[3], float((vn.y + vn.rad).max())),
            )
        tx, ty = tiles_overlapping(b, _FILL_TILE_M)
        x, y, u, h = r._draw("crumple_fill", tx, ty, lam * (1.0 + gain), 9, _FILL_TILE_M)
        d = lo * (hi / lo) ** u[:, 0] if hi > lo else np.full(x.size, lo)
        sel = r._cull(x, y, 0.5 * d * 2.0 / _SQRT3 * fill_reach(s))
        hole_of = vn.member(x, y) if nh else np.full(x.size, -1, dtype=np.int64)
        sel |= hole_of >= 0
        x, y, u, h, d, hole_of = x[sel], y[sel], u[sel], h[sel], d[sel], hole_of[sel]
        sus = r._suspended(x, y)
        rho = m._rho_at(x, y) if (gain > 0.0 or band > 0.0) and x.size else None
        if gain > 0.0 and x.size:
            gg = 1.0 + gain * (1.0 - 2.0 * np.minimum(rho, 1.0) ** 2)
            gg = np.where(np.isfinite(rho), gg, 1.0)
            sus &= u[:, 1] * (1.0 + gain) < gg
        if band > 0.0 and x.size:
            in_band = np.isfinite(rho) & (rho > 1.0 - band) & (rho <= 1.0)
            sus &= ~in_band | (u[:, 4] < level)
        x, y, u, h, d, hole_of = x[sus], y[sus], u[sus], h[sus], d[sus], hole_of[sus]
        if s.crumple_max_layers > 0 and x.size:
            ok = m.crumple_ok(x, y)
            x, y, u, h, d, hole_of = x[ok], y[ok], u[ok], h[ok], d[ok], hole_of[ok]
    else:
        x = y = d = np.zeros(0)
        u = np.zeros((0, 9))
        h = np.zeros(0, dtype=np.uint64)
        hole_of = np.zeros(0, dtype=np.int64)
    nb = x.size
    px = np.concatenate([x, vn.x]) if nh else x
    py = np.concatenate([y, vn.y]) if nh else y

    def finish(ok: np.ndarray, film: np.ndarray) -> None:
        okb, filmb = ok[:nb], film[:nb]
        oh, filmh = (ok[nb:], film[nb:]) if nh else (np.zeros(0, bool), np.zeros(0, np.int64))
        give = np.zeros(nb, dtype=bool)  # bunches whose film the networks take whole
        thin = None  # the others' layers' factor (what thinning leaves them)
        scale = np.zeros(nh)
        contract = np.ones(nh)
        if nh:
            net = vn.nets.ridge_mass * lay
            if mean_regime:
                slack = mean_extra * math.pi * vn.rad**2 * band_mean(gain, band, level)
                share = np.minimum(s.crumple_net_max_share, net / np.maximum(slack, 1e-300))
                q = np.where(slack > 0.0, share, 0.0)
                q = np.where(oh & (net > 0.0), q, 0.0)
                contract = 1.0 - q
                scale = np.where(net > 0.0, q * slack / np.maximum(net, 1e-300), 0.0)
            else:
                _, barea, blayers, _ = bunch_shapes(s, irr, u, h, d, x, y)
                bm = lay * blayers * np.abs(barea)
                inh = okb & (hole_of >= 0)
                hk = np.maximum(hole_of, 0)
                slack = np.bincount(hk[inh], bm[inh], minlength=nh)
                share = np.minimum(s.crumple_net_max_share, net / np.maximum(slack, 1e-300))
                q = np.where(slack > 0.0, share, 0.0)
                q = np.where(oh & (net > 0.0), q, 0.0)
                # a share fill_drop of the take as whole bunches (hashed), the rest by thinning
                # the others alike: exactly q of the slack, whatever the draw
                ud = uniform_cols(h ^ np.uint64(0xD20F), 1)[:, 0]
                give = inh & (ud < s.crumple_net_fill_drop * q[hk])
                gave = np.bincount(hk[give], bm[give], minlength=nh)
                rest = slack - gave
                c = np.clip(1.0 - (q * slack - gave) / np.maximum(rest, 1e-300), 0.0, 1.0)
                c = np.where(rest > 0.0, c, 1.0)
                took = gave + (1.0 - c) * rest
                thin = np.where(inh & ~give, c[hk], 1.0)
                scale = np.where(net > 0.0, took / np.maximum(net, 1e-300), 0.0)
        if mean_regime:
            void = r._void_share() * m.film_share()
            prof = m._rho_profile(gain)
            add = mean_extra * void * (prof if prof is not None else 1.0)
            if band > 0.0:
                rho_px = m._hole_centres(r.X.ravel(), r.Y.ravel())
                add = np.where((rho_px > 1.0 - band) & (rho_px <= 1.0), add * level, add)
            for k in np.flatnonzero(contract < 1.0):
                pix = _disc_pixels(r.g, float(vn.x[k]), float(vn.y[k]), float(vn.rad[k]))
                add[pix] *= contract[k]
            thin = m.thin_share(s.crumple_max_layers)
            r.film_area += add * thin if thin is not None else add
        elif nb:
            _deposit_bunches(m, s, irr, u, h, d, x, y, okb & ~give, filmb, thin)
        if nh and np.any(scale > 0.0):
            if vn.nets.labelled:
                _render(m, vn.nets, scale, filmh)
            else:  # sketches: a pixel or less wide, unlabelled
                _splat(m, vn.nets, scale)

    return [(px, py, finish)]


def bunch_shapes(
    s: Any, irr: float, u: np.ndarray, h: np.ndarray, d: np.ndarray, x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The bunches' polygons: (vertices, signed area, extra sheets, extent). Regular hexagons
    as ``_tmd.Morph.pending`` draws them (their offsets ``crumple_fill_irregularity``); with
    ``crumple_fill_angle_jitter`` their corners' angles jittered by that share of a sector and
    rescaled to the regular hexagon's area, and with ``crumple_fill_elongation`` stretched
    along a hashed axis by sqrt(e) and shrunk across it by as much (e log-uniform: the area
    kept), so the bunches' mean area, hence their share, stays the hexagons'."""
    hk = 0.5 * d[:, None] * ((1.0 - irr) + irr * uniform_cols(h ^ np.uint64(0xB0C4), 6))
    verts = _hexagons(x, y, u[:, 2] * (math.pi / 3.0), hk)
    layers = log_uniform(u[:, 3], *s.crumple_fill_layers)
    ext = 2.0 * hk.max(axis=1) * 2.0 / math.sqrt(3.0)
    if fill_shaped(s) and x.size:
        jit = s.crumple_fill_angle_jitter
        uu = uniform_cols(h ^ np.uint64(0xB0C5), 8)
        rel = verts - np.stack([x, y], -1)[:, None, :]
        if jit > 0.0:
            ang = np.arctan2(rel[..., 1], rel[..., 0])
            rad = np.hypot(rel[..., 0], rel[..., 1])
            ang = ang + jit * (math.pi / 3.0) * (uu[:, :6] - 0.5)
            # corners in angular order round the centre: a simple, star-shaped outline
            o = np.argsort(np.mod(ang - ang[:, :1], 2.0 * math.pi), axis=1, kind="stable")
            ang = np.take_along_axis(ang, o, 1)
            rad = np.take_along_axis(rad, o, 1)
            new = np.stack([rad * np.cos(ang), rad * np.sin(ang)], -1)
            a_old, a_new = _shoelace(rel), _shoelace(new)
            rel = new * np.sqrt(np.abs(a_old) / np.maximum(np.abs(a_new), 1e-300))[:, None, None]
        e_lo, e_hi = s.crumple_fill_elongation
        e = log_uniform(uu[:, 6], e_lo, e_hi)
        if e_hi > 1.0:
            th = math.pi * uu[:, 7]
            c, sn = np.cos(th)[:, None], np.sin(th)[:, None]
            a_ = (rel[..., 0] * c + rel[..., 1] * sn) * np.sqrt(e)[:, None]
            b_ = (-rel[..., 0] * sn + rel[..., 1] * c) / np.sqrt(e)[:, None]
            rel = np.stack([a_ * c - b_ * sn, a_ * sn + b_ * c], -1)
        verts = rel + np.stack([x, y], -1)[:, None, :]
        ext = 2.0 * np.hypot(rel[..., 0], rel[..., 1]).max(axis=1)
    return verts, _shoelace(verts), layers, ext


def _deposit_bunches(
    m: Any,
    s: Any,
    irr: float,
    u: np.ndarray,
    h: np.ndarray,
    d: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    ok: np.ndarray,
    film: np.ndarray,
    thin: np.ndarray | None = None,
) -> None:
    """The bunches reaching the view, as ``_tmd.Morph.pending`` deposits them (those whose
    film went to a network left out, the others' layers times ``thin``)."""
    r = m.r
    vis = ok & r._cull(x, y, 0.5 * d * 2.0 / math.sqrt(3.0) * fill_reach(s))
    if not np.any(vis):
        return
    verts, area_, layers, ext = bunch_shapes(s, irr, u[vis], h[vis], d[vis], x[vis], y[vis])
    if thin is not None:
        layers = layers * thin[vis]
    ds, fl = d[vis], film[vis]
    amount = layers * m.w.layers

    def meta(k: int) -> tuple[str, dict[str, Any]]:
        return "wrinkle", {
            "crumple": 1,
            "bunch": 1,
            "extra_layers": float(layers[k]),
            "diameter_nm": float(ds[k]) / _NM,
            "area_um2": float(area_[k]) / _UM**2,
        }

    ids = instance_ids(h[vis])
    big = np.flatnonzero(ext / r.p >= RESOLVE_PX)
    for k in big:  # resolved bunches are labelled (with their own material)
        m.own_fns[int(ids[k])] = m._sheet_own(s.film_phase, float(amount[k]), "k",
                                              float(layers[k]))  # fmt: skip
    if big.size:  # exact coverage, polygons of similar size in vectorised groups
        m._deposit(verts[big], area_[big], ext[big], amount[big], ids[big], fl[big],
                   lambda k: meta(int(big[k])), r.film_area, True)  # fmt: skip
    small = np.flatnonzero(ext / r.p < RESOLVE_PX)
    if small.size:  # a texture of the free film: its mass, no labels
        cxy = _centroids(verts[small])
        r._box_deposit(small, cxy[:, 0], cxy[:, 1], np.sqrt(np.abs(area_[small])),
                       amount[small], r.film_area, np.zeros(small.size, dtype=bool),
                       ext[small] / r.p, ids, fl, meta, True)  # fmt: skip


# ---------------------------------------------------------------------------------------------
# drawing the networks: bands sampled on lattices, each vertex's film exact
# ---------------------------------------------------------------------------------------------

#: A band is sampled on a lattice of every k-th pixel (k a power of two, anchored in the
#: world so overlapping views share it) with at least this many nodes across its narrowest
#: feature (a ridge's sd, a flap's rise and fall), then spread on the pixels bilinearly.
_NODES_PER_FEATURE = 2.0


def _pixel_frame(g: Any) -> tuple[float, float, int, int]:
    """The world-to-pixel map's scale (pixels per m) and orientation (+1, or -1 mirrored), and
    the view's pixel (0, 0) as an index of the world's own pixel lattice at this pixel size
    and rotation (so views shifted by whole pixels share the coarse lattices)."""
    c, r = g.world_to_pixel(np.array([0.0, 1e-6, 0.0]), np.array([0.0, 0.0, 1e-6]))
    ax, ay = c[1] - c[0], r[1] - r[0]
    bx, by = c[2] - c[0], r[2] - r[0]
    x, y = g.pixel_to_world(np.array([0.5, 1.5, 0.5]), np.array([0.5, 0.5, 1.5]))
    ux, uy = x[1] - x[0], y[1] - y[0]
    vx, vy = x[2] - x[0], y[2] - y[0]
    oc = (x[0] * ux + y[0] * uy) / (ux * ux + uy * uy)
    orow = (x[0] * vx + y[0] * vy) / (vx * vx + vy * vy)
    return (math.hypot(ax, ay) / 1e-6, 1.0 if ax * by - ay * bx > 0.0 else -1.0,
            math.floor(oc + 0.5), math.floor(orow + 0.5))  # fmt: skip


def _band_pairs(
    c0: np.ndarray,
    r0: np.ndarray,
    c1: np.ndarray,
    r1: np.ndarray,
    tc: np.ndarray,
    tr: np.ndarray,
    vlo: np.ndarray,
    vhi: np.ndarray,
    b0c: np.ndarray,
    b0r: np.ndarray,
    b1c: np.ndarray,
    b1r: np.ndarray,
    lim: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The lattice points (integers k, m, at (k + 1/2, m + 1/2) in these coordinates) in each
    band: from start (c0, r0) to end (c1, r1), unit tangent (tc, tr), lateral range [vlo, vhi]
    along the left normal (-tr, tc), cut at the lines through its ends normal to (b0c, b0r)
    and (b1c, b1r) (its vertices' bisectors). Walked column by column along the band's major
    axis, each column's points from its exact interval (a row of slack either side; the
    caller's tests settle the edges); ``lim`` (k0, k1, m0, m1) keeps those in a box. Returns
    per point (band, m, k)."""
    xmaj = np.abs(tc) >= np.abs(tr)
    nc, nr_ = -tr, tc
    # four half-planes a_c q_c + a_r q_r + g >= 0: lateral low, lateral high, start, end
    hp = (
        (nc, nr_, -(nc * c0 + nr_ * r0) - vlo),
        (-nc, -nr_, (nc * c0 + nr_ * r0) + vhi),
        (b0c, b0r, -(b0c * c0 + b0r * r0)),
        (-b1c, -b1r, b1c * c1 + b1r * r1),
    )
    # the band's corners (lateral lines meet the cuts; a cut nearly along the band is held
    # within _MITER_TAN of its half-width) bound its columns
    us = []
    for pc, pr, bc, br in ((c0, r0, b0c, b0r), (c1, r1, b1c, b1r)):
        cos = tc * bc + tr * br
        for v in (vlo, vhi):
            a = -v * (nc * bc + nr_ * br) / np.where(np.abs(cos) > 1e-9, cos, 1e-9)
            a = np.clip(a, -np.abs(v) * _MITER_TAN, np.abs(v) * _MITER_TAN)
            us.append(np.where(xmaj, pc + a * tc + v * nc, pr + a * tr + v * nr_))
    k0 = np.ceil(np.minimum.reduce(us) - 0.5).astype(np.int64)
    k1 = np.floor(np.maximum.reduce(us) - 0.5).astype(np.int64)
    if lim is not None:
        k0 = np.maximum(k0, np.where(xmaj, lim[0], lim[2]))
        k1 = np.minimum(k1, np.where(xmaj, lim[1], lim[3]))
    ncol = np.maximum(k1 - k0 + 1, 0)
    bc_ = np.repeat(np.arange(c0.size), ncol)
    kk = k0[bc_] + (np.arange(bc_.size) - np.repeat(np.cumsum(ncol) - ncol, ncol))
    uc = kk + 0.5
    xm = xmaj[bc_]
    lo = np.full(bc_.size, -np.inf)
    hi = np.full(bc_.size, np.inf)
    for a_c, a_r, g_ in hp:
        au = np.where(xm, a_c[bc_], a_r[bc_])
        aw = np.where(xm, a_r[bc_], a_c[bc_])
        rest = au * uc + g_[bc_]
        with np.errstate(divide="ignore", invalid="ignore"):
            w = -rest / aw
        pos, neg = aw > 1e-12, aw < -1e-12
        lo = np.where(pos, np.maximum(lo, w), lo)
        hi = np.where(neg, np.minimum(hi, w), hi)
        flat_ = ~pos & ~neg
        lo = np.where(flat_ & (rest < 0.0), np.inf, lo)
    m0 = np.ceil(lo - 0.5).astype(np.int64) - 1
    m1 = np.floor(hi - 0.5).astype(np.int64) + 1
    if lim is not None:
        m0 = np.maximum(m0, np.where(xm, lim[2], lim[0]))
        m1 = np.minimum(m1, np.where(xm, lim[3], lim[1]))
    nrow = np.where(np.isfinite(lo) & np.isfinite(hi), np.maximum(m1 - m0 + 1, 0), 0)
    pc_ = np.repeat(np.arange(bc_.size), nrow)
    mm = m0[pc_] + (np.arange(pc_.size) - np.repeat(np.cumsum(nrow) - nrow, nrow))
    band = bc_[pc_]
    xm = xm[pc_]
    k = kk[pc_]
    return band, np.where(xm, mm, k), np.where(xm, k, mm)


def _profile(
    part: np.ndarray,
    v: np.ndarray,
    sig: np.ndarray,
    side: np.ndarray,
    wloc: np.ndarray,
    rise: np.ndarray,
    grade: float,
    bl0: np.ndarray | float = np.inf,
    blw: np.ndarray | float = 1.0,
) -> np.ndarray:
    """A point's lateral weight: the ridge's Gaussian (part 0, sd ``sig``, less its value at
    the cut so it meets 0 there), or its flap's profile (rising from the fold line over
    ``rise``, flat to 1 - ``grade`` of its local width ``wloc``, falling linearly to 0 at it;
    nothing on the other side), handed over from its edge band (part 1) to its body band
    (part 2) linearly from ``bl0`` over ``blw`` from the fold line."""
    floor = math.exp(-0.5 * GAUSS_CUT**2)
    gauss = np.maximum(np.exp(-0.5 * (v / sig) ** 2) - floor, 0.0) / (1.0 - floor)
    if not np.any(part >= 1):
        return gauss
    vv = v * side
    fall = (wloc - vv) / np.maximum(grade * wloc, 1e-12)
    flap = np.clip(np.minimum(np.minimum(vv / np.maximum(rise, 1e-12), 1.0), fall), 0.0, 1.0)
    edge = np.clip((bl0 + blw - vv) / blw, 0.0, 1.0)
    flap = flap * np.where(part == 2, 1.0 - edge, edge)
    return np.where(part == 0, gauss, flap)


def _render(m: Any, nets: Nets, scale: np.ndarray, film: np.ndarray) -> None:
    """The networks' ridges and flaps reaching the view (module docstring): into the film's
    extra sheet (``film_area``, masked by the film), labelled with their own material."""
    r = m.r
    g = r.g
    s = m.s
    if nets.hole.size == 0:
        return
    lay = float(m.w.layers)
    ppm, orient, gc, gr = _pixel_frame(g)
    p = 1.0 / ppm
    a0, a1, sl, rid = steps(nets.v0, nets.vn, nets.vx, nets.vy)
    if sl.size == 0:
        return
    sc = scale[nets.hole]
    fw_n = nets.fwhm * ppm  # pixels
    sig = np.sqrt((fw_n / (2.0 * math.sqrt(2.0 * math.log(2.0)))) ** 2 + _SIGMA_FLOOR_PX**2)
    hw = GAUSS_CUT * sig
    has_f = nets.flap_side != 0
    fwv = np.where(has_f[np.repeat(np.arange(nets.vn.size), nets.vn)],
                   np.maximum(nets.vfw * ppm, _FLAP_FLOOR_PX), 0.0)  # fmt: skip
    fwr = np.where(has_f, np.maximum(nets.flap_width * ppm, _FLAP_FLOOR_PX), 0.0)
    rise = np.maximum(s.crumple_net_flap_rise * fw_n, _FLAP_FLOOR_PX)
    grade = s.crumple_net_flap_grade
    reach_f = np.where(has_f, np.maximum(fwr, GAUSS_CUT * rise), 0.0)
    # per part (the ridge, its flap): the steps whose band reaches the view, and their
    # neighbours (so every vertex's hat is whole); a part's band reaches no farther than its
    # own width, so a wide flap does not drag its ridge's off-view steps in
    cv, rv = g.world_to_pixel(nets.vx, nets.vy)
    cv, rv = np.asarray(cv, dtype=np.float64), np.asarray(rv, dtype=np.float64)
    valid = (sc[rid] > 0.0) & (sl > 0.0)
    c_lo, c_hi = np.minimum(cv[a0], cv[a1]), np.maximum(cv[a0], cv[a1])
    r_lo, r_hi = np.minimum(rv[a0], rv[a1]), np.maximum(rv[a0], rv[a1])
    nv = nets.vx.size
    vlive = np.zeros(2 * nv, dtype=bool)  # per vertex and part: [2 v] ridge, [2 v + 1] flap
    st_parts = []
    for q, (rch, ok) in enumerate(((hw, valid), (reach_f, valid & has_f[rid]))):
        pad = rch[rid] * (1.0 + _MITER_TAN) + 2.0
        live = ok & (c_hi + pad > 0.0) & (c_lo - pad < g.nx) & (r_hi + pad > 0.0)
        live &= r_lo - pad < g.ny
        vl = np.zeros(nv, dtype=bool)
        vl[a0[live]] = True
        vl[a1[live]] = True
        vlive[q::2] = vl
        st_parts.append(np.flatnonzero((vl[a0] | vl[a1]) & ok))
    if not any(v.size for v in st_parts):
        return
    st, st_f = st_parts
    # every vertex's film, ridge and flap (fine-pixel units): line mass x factor x half steps
    hl = np.zeros(nets.vx.size)
    np.add.at(hl, a0, 0.5 * sl)
    np.add.at(hl, a1, 0.5 * sl)
    vr = np.repeat(np.arange(nets.vn.size), nets.vn)
    w_v = nets.vfac * hl * sc[vr] * lay / (p * p)
    mv = np.stack([nets.mass[vr] * w_v, nets.flap_line_mass(s) * w_v], 1).ravel()
    # pixel-space tangents and bisectors
    lp = np.hypot(cv[a1] - cv[a0], rv[a1] - rv[a0])
    tcs = (cv[a1] - cv[a0]) / np.maximum(lp, 1e-12)
    trs = (rv[a1] - rv[a0]) / np.maximum(lp, 1e-12)
    bx = np.zeros(nets.vx.size)
    by = np.zeros(nets.vx.size)
    np.add.at(bx, a0, tcs)
    np.add.at(by, a0, trs)
    np.add.at(bx, a1, tcs)
    np.add.at(by, a1, trs)
    bn = np.maximum(np.hypot(bx, by), 1e-12)
    bx, by = bx / bn, by / bn
    # bands: each live step's ridge part and (with a flap) its flap's edge part and, for a
    # flap wide enough, its body part (the two blended from 2 rises out over a quarter of its
    # width or 2 rises, whichever is wider), ridge by ridge, each on the coarsest lattice its
    # narrowest feature allows: the body, smooth, samples coarser than the fold's edge
    bl0 = 2.0 * rise
    blw = np.maximum(2.0 * rise, 0.25 * fwr)
    split = has_f & (fwr > bl0 + blw)
    bl0 = np.where(split, bl0, np.inf)
    corner = math.radians(s.crumple_net_flap_corner_deg)
    ends = fwr / math.tan(corner) if corner < 0.5 * math.pi - 1e-9 else np.full(fwr.size, np.inf)
    fb = split[rid[st_f]]
    sb = np.concatenate([st, st_f, st_f[fb]])
    part = np.concatenate([np.zeros(st.size, np.int64), np.ones(st_f.size, np.int64),
                           np.full(int(fb.sum()), 2, np.int64)])  # fmt: skip
    order = np.lexsort((sb, part, rid[sb]))
    sb, part = sb[order], part[order]
    rb = rid[sb]
    mpart = np.minimum(part, 1)
    side = (nets.flap_side[rb] * orient).astype(np.float64)
    g_w = np.where(grade > 0.0, grade * fwr[rb], np.inf)
    feat = np.where(part == 0, sig[rb], np.where(
        part == 1, np.where(split[rb], rise[rb], np.minimum(rise[rb], g_w)),
        np.minimum(np.minimum(blw[rb], g_w), ends[rb])))  # fmt: skip
    lat = np.exp2(np.floor(np.log2(np.maximum(feat / _NODES_PER_FEATURE, 1.0)))).astype(np.int64)
    flo = np.where(part == 2, bl0[rb], 0.0)
    fhi = np.where(part == 1, np.minimum(fwr[rb], bl0[rb] + blw[rb]), fwr[rb])
    vlo = np.where(part == 0, -hw[rb], np.where(side > 0, flo, -fhi))
    vhi = np.where(part == 0, hw[rb], np.where(side > 0, fhi, -flo))
    ia, ib = a0[sb], a1[sb]
    # a ridge's ends are rounded: its cross-section fades past its end vertex (a Gaussian of
    # its own sd, a flap's of its rise), within that vertex's hat
    csd = np.where(part == 0, sig[rb], rise[rb])
    clen = GAUSS_CUT * csd
    e0 = np.where(ia == nets.v0[rb], clen, 0.0)
    e1 = np.where(ib == nets.v0[rb] + nets.vn[rb] - 1, clen, 0.0)
    groups = []
    for q in np.unique(lat):
        q = int(q)
        bs = np.flatnonzero(lat == q)
        ac, ar = (-gc) % q, (-gr) % q
        # lattice coordinates: node (k, m) at fine pixel (k q + ac, m q + ar), centre + 1/2
        f_ = 1.0 / q
        tcb, trb = tcs[sb[bs]], trs[sb[bs]]
        band, mrow, kcol = _band_pairs(
            (cv[ia[bs]] - e0[bs] * tcb - ac - 0.5) * f_ + 0.5,
            (rv[ia[bs]] - e0[bs] * trb - ar - 0.5) * f_ + 0.5,
            (cv[ib[bs]] + e1[bs] * tcb - ac - 0.5) * f_ + 0.5,
            (rv[ib[bs]] + e1[bs] * trb - ar - 0.5) * f_ + 0.5,
            tcb, trb, vlo[bs] * f_, vhi[bs] * f_,
            bx[ia[bs]], by[ia[bs]], bx[ib[bs]], by[ib[bs]],
        )  # fmt: skip
        if band.size == 0:
            continue
        band = bs[band]
        col = kcol * q + ac
        row = mrow * q + ar
        c_a, c_b, ok = _hat(band, row, col, cv, rv, ia, ib, sb, tcs, trs, bx, by, vlo, vhi,
                            part, rb, side, sig, fwv, rise, grade, e0, e1, csd, bl0,
                            blw)  # fmt: skip
        groups.append((q, ac, ar, band[ok], row[ok], col[ok], c_a * (q * q), c_b * (q * q)))
    if not groups:
        return
    norm = np.zeros(mv.size)
    for _, _, _, band, _, _, c_a, c_b in groups:
        norm += np.bincount(2 * ia[band] + mpart[band], c_a, minlength=mv.size)
        norm += np.bincount(2 * ib[band] + mpart[band], c_b, minlength=mv.size)
    f = np.divide(mv, norm, out=np.zeros(mv.size), where=norm > 0.0)
    drawn = np.zeros(r.npix)  # the networks' film (their labels' own material is its share)
    for q, ac, ar, band, row, col, c_a, c_b in groups:
        val = c_a * f[2 * ia[band] + mpart[band]] + c_b * f[2 * ib[band] + mpart[band]]
        if q == 1:
            inv = (row >= 0) & (row < g.ny) & (col >= 0) & (col < g.nx)
            drawn += np.bincount(row[inv] * g.nx + col[inv], val[inv], minlength=r.npix)
        else:
            drawn += _spread(g, q, ac, ar, row, col, val)
    # a vertex whose hat holds no lattice point (a step far shorter than its lattice): its
    # film in the pixel under it
    lost = np.flatnonzero((norm <= 0.0) & (mv > 0.0) & vlive)
    if lost.size:
        vi = lost // 2
        ci, ri = np.floor(cv[vi]).astype(np.int64), np.floor(rv[vi]).astype(np.int64)
        okl = (ci >= 0) & (ci < g.nx) & (ri >= 0) & (ri < g.ny)
        np.add.at(drawn, ri[okl] * g.nx + ci[okl], mv[lost][okl])
    r.film_area += drawn
    if nets.labelled:
        _labels(m, nets, scale, film, sb, part, rb, side, ia, ib, cv, rv, tcs, trs, bx, by,
                sig, fwv, fwr, rise, f, p, drawn)  # fmt: skip


def _hat(
    band: np.ndarray,
    row: np.ndarray,
    col: np.ndarray,
    cv: np.ndarray,
    rv: np.ndarray,
    ia: np.ndarray,
    ib: np.ndarray,
    sb: np.ndarray,
    tcs: np.ndarray,
    trs: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    vlo: np.ndarray,
    vhi: np.ndarray,
    part: np.ndarray,
    rb: np.ndarray,
    side: np.ndarray,
    sig: np.ndarray,
    fwv: np.ndarray,
    rise: np.ndarray,
    grade: float,
    e0: np.ndarray,
    e1: np.ndarray,
    csd: np.ndarray,
    bl0: np.ndarray,
    blw: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """The points (pixel or lattice node centres) of bands inside each (laterally, and
    between its vertices' bisectors, half open; up to ``e0``, ``e1`` past a ridge's end
    vertices): their weights toward the band's two vertices ((1 - tau) and tau times the
    lateral profile; tau the share of the way from the start bisector to the end one, so the
    film is continuous across a bend; past an end, faded by a Gaussian of sd ``csd``), and
    which they are."""
    qc, qr = col + 0.5, row + 0.5
    i0, i1 = ia[band], ib[band]
    dc, dr = qc - cv[i0], qr - rv[i0]
    t_ = sb[band]
    v = tcs[t_] * dr - trs[t_] * dc
    d0 = dc * bx[i0] + dr * by[i0]
    d1 = (cv[i1] - qc) * bx[i1] + (rv[i1] - qr) * by[i1]
    ok = (v >= vlo[band]) & (v <= vhi[band]) & (d0 >= -e0[band]) & (d1 > -e1[band])
    k = np.flatnonzero(ok)
    band, v, d0, d1 = band[k], v[k], d0[k], d1[k]
    p0, p1 = np.maximum(d0, 0.0), np.maximum(d1, 0.0)
    tau = p0 / np.maximum(p0 + p1, 1e-300)
    r_ = rb[band]
    pt = part[band]
    wloc = (1.0 - tau) * fwv[ia[band]] + tau * fwv[ib[band]]
    wl = _profile(pt, v, sig[r_], side[band], wloc, rise[r_], grade, bl0[r_], blw[r_])
    out = np.minimum(d0, 0.0) ** 2 + np.minimum(d1, 0.0) ** 2
    if np.any(out > 0.0):
        wl = wl * np.exp(-0.5 * out / csd[band] ** 2)
    return (1.0 - tau) * wl, tau * wl, k


def _spread(g: Any, q: int, ac: int, ar: int, row: np.ndarray, col: np.ndarray,
            val: np.ndarray) -> np.ndarray:  # fmt: skip
    """Lattice nodes' film (at fine pixels (col, row), every q-th from (ac, ar)) spread on the
    view's pixels bilinearly (each node's film over the (2q - 1)^2 pixels round it, whole)."""
    nx, ny = g.nx, g.ny
    k = (col - ac) // q
    mm = (row - ar) // q
    k0, k1 = (0 - ac) // q - 1, (nx - 1 - ac) // q + 1
    m0, m1 = (0 - ar) // q - 1, (ny - 1 - ar) // q + 1
    keep = (k >= k0) & (k <= k1) & (mm >= m0) & (mm <= m1)
    nk, nm = k1 - k0 + 1, m1 - m0 + 1
    coarse = np.bincount((mm[keep] - m0) * nk + (k[keep] - k0), val[keep],
                         minlength=nk * nm).reshape(nm, nk) / float(q * q)  # fmt: skip
    t = (np.arange(nx) - ac) / q
    kf = np.floor(t).astype(np.int64)
    wk = t - kf
    t = (np.arange(ny) - ar) / q
    mf = np.floor(t).astype(np.int64)
    wm = t - mf
    rows = coarse[mf - m0] * (1.0 - wm)[:, None] + coarse[mf + 1 - m0] * wm[:, None]
    out = rows[:, kf - k0] * (1.0 - wk)[None, :] + rows[:, kf + 1 - k0] * wk[None, :]
    return out.ravel()


#: Sketched networks are drawn as points along their steps at most this many pixels apart (and
#: a flap as such lines across it, as far apart), each spread on the pixels bilinearly.
_SPLAT_STEP_PX = 1.0


def _flap_weights(v: np.ndarray, width: np.ndarray, rise: np.ndarray, grade: float) -> np.ndarray:
    """A flap's lateral profile at offsets ``v`` from its fold line (m): rising over ``rise``,
    flat to 1 - ``grade`` of its local ``width``, falling linearly to 0 at it."""
    fall = (width - v) / np.maximum(grade * width, 1e-300)
    return np.clip(np.minimum(np.minimum(v / np.maximum(rise, 1e-300), 1.0), fall), 0.0, 1.0)


def _splat(m: Any, nets: Nets, scale: np.ndarray) -> None:
    """Sketched networks (``sketch_nets``: unlabelled; their ridges a pixel or less wide): each
    step's ridge film as points along it at most ``_SPLAT_STEP_PX`` apart (the line mass
    linear between its vertices, so a step holds the trapezoid of its ends' film, as in
    ``_render``), its flap's as such lines across the flap's width weighted by its profile,
    every point spread on the four pixels round it bilinearly: the film is exact (the weights
    sum to 1; what falls outside the view is not in it), at a cost of a few points a pixel of
    ridge."""
    r = m.r
    g = r.g
    s = m.s
    a0, a1, sl, rid = steps(nets.v0, nets.vn, nets.vx, nets.vy)
    if sl.size == 0:
        return
    sc = scale[nets.hole]
    ppm = 1.0 / r.p
    lay = float(m.w.layers)
    vr = np.repeat(np.arange(nets.vn.size), nets.vn)
    has_f = nets.flap_side != 0
    fwmax = float(nets.vfw[has_f[vr]].max()) if np.any(has_f) else 0.0
    # steps whose points can reach the view (a flap's width and a pixel round it)
    pad = (fwmax * ppm + 2.0) * r.p
    b = g.world_bounds(pad)
    x0, x1 = nets.vx[a0], nets.vx[a1]
    y0, y1 = nets.vy[a0], nets.vy[a1]
    live = (np.maximum(x0, x1) > b[0]) & (np.minimum(x0, x1) < b[2])
    live &= (np.maximum(y0, y1) > b[1]) & (np.minimum(y0, y1) < b[3])
    live &= (sc[rid] > 0.0) & (sl > 0.0)
    st = np.flatnonzero(live)
    if st.size == 0:
        return
    # each vertex's line masses (sheets x m, times the view's layers): ridge and flap
    lr = nets.mass[vr] * nets.vfac * sc[vr] * lay
    lf = nets.flap_line_mass(s) * nets.vfac * sc[vr] * lay
    n = np.maximum(np.ceil(sl[st] * ppm / _SPLAT_STEP_PX), 1).astype(np.int64)
    k = np.repeat(np.arange(st.size), n)
    t = (np.arange(k.size) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[k]
    j = st[k]
    ia, ib = a0[j], a1[j]
    px = nets.vx[ia] + t * (nets.vx[ib] - nets.vx[ia])
    py = nets.vy[ia] + t * (nets.vy[ib] - nets.vy[ia])
    dl = sl[j] / n[k]  # each point's share of its step's length
    xs, ys, ms = [px], [py], [((1.0 - t) * lr[ia] + t * lr[ib]) * dl]
    fk = np.flatnonzero(has_f[rid[j]])
    if fk.size:
        # the flap: lines across it at its local width, on its side (+1: the world left)
        wloc = (1.0 - t[fk]) * nets.vfw[ia[fk]] + t[fk] * nets.vfw[ib[fk]]
        nk = np.maximum(np.ceil(wloc * ppm / _SPLAT_STEP_PX), 1).astype(np.int64)
        q = np.repeat(np.arange(fk.size), nk)
        u = (np.arange(q.size) - np.repeat(np.cumsum(nk) - nk, nk) + 0.5) / nk[q]
        jq = j[fk][q]
        rise = np.maximum(s.crumple_net_flap_rise * nets.fwhm[rid[jq]], 0.5 * r.p)
        wq = wloc[q]
        wt = _flap_weights(u * wq, wq, rise, s.crumple_net_flap_grade)
        tot = np.bincount(q, wt, minlength=fk.size)
        wt = np.where(tot[q] > 0.0, wt / np.maximum(tot[q], 1e-300), 1.0 / nk[q])
        tx = (nets.vx[a1[jq]] - nets.vx[a0[jq]]) / sl[jq]
        ty = (nets.vy[a1[jq]] - nets.vy[a0[jq]]) / sl[jq]
        off = nets.flap_side[rid[jq]] * u * wq
        tf = t[fk][q]
        xs.append(px[fk][q] - off * ty)
        ys.append(py[fk][q] + off * tx)
        ms.append(((1.0 - tf) * lf[ia[fk]][q] + tf * lf[ib[fk]][q]) * dl[fk][q] * wt)
    x, y, mass = np.concatenate(xs), np.concatenate(ys), np.concatenate(ms)
    col, row = g.world_to_pixel(x, y)
    c = np.asarray(col, dtype=np.float64) - 0.5
    rr = np.asarray(row, dtype=np.float64) - 0.5
    c0 = np.floor(c).astype(np.int64)
    r0 = np.floor(rr).astype(np.int64)
    fc, fr = c - c0, rr - r0
    amt = mass * (ppm * ppm)  # film a pixel
    for dc, dr, wgt in ((0, 0, (1.0 - fc) * (1.0 - fr)), (1, 0, fc * (1.0 - fr)),
                        (0, 1, (1.0 - fc) * fr), (1, 1, fc * fr)):  # fmt: skip
        cc, rw = c0 + dc, r0 + dr
        ok = (cc >= 0) & (cc < g.nx) & (rw >= 0) & (rw < g.ny)
        r.film_area += np.bincount(rw[ok] * g.nx + cc[ok], amt[ok] * wgt[ok], minlength=r.npix)


def _labels(
    m: Any,
    nets: Nets,
    scale: np.ndarray,
    film: np.ndarray,
    sb: np.ndarray,
    part: np.ndarray,
    rb: np.ndarray,
    side: np.ndarray,
    ia: np.ndarray,
    ib: np.ndarray,
    cv: np.ndarray,
    rv: np.ndarray,
    tcs: np.ndarray,
    trs: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    sig: np.ndarray,
    fwv: np.ndarray,
    fwr: np.ndarray,
    rise: np.ndarray,
    f: np.ndarray,
    p: float,
    drawn: np.ndarray,
) -> None:
    """One instance per ridge long enough reaching the view (the longest first, at most
    ``_MAX_RIDGE_INSTANCES``): the pixels of its FWHM band and of its flap from there out to
    the fold's rising edge (a rise, or the flap's half-mass width if less; each pixel once;
    its rounded ends too), with ``own`` the film the ridge and its flap hold there: their
    profiles times their vertices' scales and their ends' fades, as drawn but for the coarse
    lattices' interpolation, cut where the labelled ridges together would hold more than the
    networks deposited on the pixel (``drawn``) to their shares of it, so a pixel's ridges
    never own more than is there."""
    r = m.r
    g = r.g
    s = m.s
    grade = s.crumple_net_flap_grade
    here = np.unique(rb)
    long_ = here[nets.length[here] / p >= _RIDGE_LABEL_PX]
    if long_.size > _MAX_RIDGE_INSTANCES:
        long_ = long_[np.argsort(-nets.length[long_], kind="stable")[:_MAX_RIDGE_INSTANCES]]
    if long_.size == 0:
        return
    lab = np.zeros(nets.hole.size, dtype=bool)
    lab[long_] = True
    half = math.sqrt(2.0 * math.log(2.0)) * sig  # half the FWHM (pixel floor included)
    bs = np.flatnonzero(lab[rb] & (part < 2))
    if bs.size == 0:
        return
    pt = part[bs]
    rr_ = rb[bs]
    sd = side[bs]
    core = np.minimum(fwr * (1.0 - 0.5 * grade), rise)  # the fold's rising edge
    vlo = np.where(pt == 0, -half[rr_], np.where(sd > 0, half[rr_], -core[rr_]))
    vhi = np.where(pt == 0, half[rr_], np.where(sd > 0, core[rr_], -half[rr_]))
    use = vhi > vlo
    bs, vlo, vhi = bs[use], vlo[use], vhi[use]
    if bs.size == 0:
        return
    ja, jb = ia[bs], ib[bs]
    # a ridge's rounded ends (as drawn: its cross-section fading past its end vertices) are
    # in its label: the bands reach past them by their own half-width
    first = ja == nets.v0[rb[bs]]
    last = jb == nets.v0[rb[bs]] + nets.vn[rb[bs]] - 1
    ext = np.where(pt[use] == 0, half[rr_[use]], np.minimum(core[rr_[use]], rise[rr_[use]]))
    e0, e1 = np.where(first, ext, 0.0), np.where(last, ext, 0.0)
    tcb, trb = tcs[sb[bs]], trs[sb[bs]]
    band, row, col = _band_pairs(
        cv[ja] - e0 * tcb, rv[ja] - e0 * trb, cv[jb] + e1 * tcb, rv[jb] + e1 * trb, tcb, trb,
        vlo, vhi, bx[ja], by[ja], bx[jb], by[jb], (0, g.nx - 1, 0, g.ny - 1),
    )  # fmt: skip
    if band.size == 0:
        return
    qc, qr = col + 0.5, row + 0.5
    b_ = bs[band]
    i0, i1 = ia[b_], ib[b_]
    dc, dr = qc - cv[i0], qr - rv[i0]
    t_ = sb[b_]
    v = tcs[t_] * dr - trs[t_] * dc
    d0 = dc * bx[i0] + dr * by[i0]
    d1 = (cv[i1] - qc) * bx[i1] + (rv[i1] - qr) * by[i1]
    ok = (v >= vlo[band]) & (v <= vhi[band]) & (d0 >= -e0[band]) & (d1 > -e1[band])
    k = np.flatnonzero(ok)
    b_, row, col, v, d0, d1 = b_[k], row[k], col[k], v[k], d0[k], d1[k]
    p0, p1 = np.maximum(d0, 0.0), np.maximum(d1, 0.0)
    tau = p0 / np.maximum(p0 + p1, 1e-300)
    out2 = np.minimum(d0, 0.0) ** 2 + np.minimum(d1, 0.0) ** 2  # past an end vertex
    ridge = rb[b_]
    i0, i1 = ia[b_], ib[b_]
    # both parts' film at each pixel (``_profile``'s: the ridge's cut Gaussian, the flap's
    # only on its side, within its width), each faded past the ridge's ends as it is drawn
    # (its own sd: the ridge's, the flap's rise)
    sg = sig[ridge]
    cut0 = math.exp(-0.5 * GAUSS_CUT**2)
    own0 = np.maximum(np.exp(-0.5 * (v / sg) ** 2) - cut0, 0.0) / (1.0 - cut0)
    own0 *= (1.0 - tau) * f[2 * i0] + tau * f[2 * i1]
    own1 = np.zeros(ridge.size)
    fl = np.flatnonzero((nets.flap_side[ridge] != 0) & (v * side[b_] > 0.0))
    if fl.size:
        rf, tf = ridge[fl], tau[fl]
        vv = v[fl] * side[b_][fl]
        wl_ = (1.0 - tf) * fwv[i0[fl]] + tf * fwv[i1[fl]]
        fall = (wl_ - vv) / np.maximum(grade * wl_, 1e-12)
        fp = np.clip(np.minimum(np.minimum(vv / np.maximum(rise[rf], 1e-12), 1.0), fall), 0.0, 1.0)
        own1[fl] = fp * ((1.0 - tf) * f[2 * i0[fl] + 1] + tf * f[2 * i1[fl] + 1])
    own = own0 + own1
    e = np.flatnonzero(out2 > 0.0)  # past an end vertex
    if e.size:
        re_, o2 = ridge[e], out2[e]
        at_end = (i0[e] == nets.v0[re_]) | (i1[e] == nets.v0[re_] + nets.vn[re_] - 1)
        fade = []
        for csd in (sg[e], rise[re_]):
            ok_ = at_end & (o2 <= (GAUSS_CUT * csd) ** 2)
            fade.append(np.where(ok_, np.exp(-0.5 * o2 / csd**2), 0.0))
        own[e] = own0[e] * fade[0] + own1[e] * fade[1]
    pix_all = row * g.nx + col
    held = np.bincount(pix_all, own, minlength=r.npix)[pix_all]
    there = drawn[pix_all]
    own = np.where(held > there, own * there / np.maximum(held, 1e-300), own)
    # a pixel two bands of one ridge reach (a flap's at a bend, a rounded end) is listed once,
    # holding what both give it (as ``held`` counts it);
    # pixels come ridge by ridge, in order: cut them apart
    key = ridge.astype(np.int64) * r.npix + pix_all
    uk, inv = np.unique(key, return_inverse=True)
    own = np.bincount(inv, own)
    ridge, pix = uk // r.npix, uk % r.npix
    cut = np.flatnonzero(np.diff(ridge)) + 1
    starts = np.concatenate([[0], cut])
    ends = np.concatenate([cut, [ridge.size]])
    ids = net_ids(nets)
    lay = float(m.w.layers)
    ads = s.adsorbate_nm_per_sheet / lay
    film_phase = s.film_phase
    for a_, e_ in zip(starts.tolist(), ends.tolist(), strict=True):
        i = int(ridge[a_])
        sc = float(scale[nets.hole[i]])
        m_nm = float(nets.mass[i]) * sc / _NM
        fwn = float(nets.fwhm[i]) / _NM
        peak = m_nm / (fwn * math.sqrt(math.pi / (4.0 * math.log(2.0))))
        attrs: dict[str, Any] = {
            "crumple": 1, "net": 1, "line": 1, "over_hole": 1,
            "kind": ("crease", "branch", "rim_cross")[int(nets.kind[i])],
            "line_mass_layer_nm": m_nm * lay, "fwhm_nm": fwn,
            "peak_layers": peak * lay, "layers": round(peak * lay),
            "height_nm": 0.5 * m_nm, "length_nm": float(nets.length[i]) / _NM,
            "knots": int(nets.knots[i]), "free_ends": int(nets.free[i]),
        }  # fmt: skip
        cls = "wrinkle"
        if nets.flap_side[i] != 0:
            cls = "fold"
            attrs["flap_width_nm"] = float(nets.flap_width[i]) / _NM
            attrs["flap_layers"] = float(nets.flap_layers[i]) * sc
        iid, par = int(ids[i]), int(film[nets.hole[i]])
        r.parent_of[iid] = par
        r._defer(iid, par, cls, attrs, pix[a_:e_], np.ones(e_ - a_), True)
        m.own_fns[iid] = _own_fn(m, film_phase, ads, own[a_:e_])


def _own_fn(m: Any, phase: str, ads: float, own: np.ndarray) -> Callable:
    """A ridge's own-material function: the film it deposited on its pixels (in their order),
    masked as the film is (the keep map), and its adsorbate."""

    def fn(pix: np.ndarray, w: np.ndarray) -> dict[str, np.ndarray]:
        del w
        a = own * m._k["k"][pix]
        out = {phase: a}
        if ads > 0.0:
            out["hydrocarbon"] = ads * a
        return out

    return fn


# ---------------------------------------------------------------------------------------------
# openings
# ---------------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=64)
def _open_convexity(sides: int, angle_jitter: float) -> tuple[np.ndarray, np.ndarray]:
    """Star polygons of ``sides`` sides (angles jittered by ``angle_jitter`` of a sector) whose
    radii scatter log-normally by j: (j, their mean convexity, area over hull), measured on
    400 hashed polygons a value (a hull edge is a pair of corners every other lies left of)."""
    jit = np.linspace(0.0, 1.0, 11)
    n = 400
    uv = uniform_cols(hash_ints(0x0C0F, np.arange(n), np.array([sides])), 3 * sides)
    th = 2.0 * math.pi * (np.arange(sides)[None, :]
                          + angle_jitter * (uv[:, :sides] - 0.5)) / sides  # fmt: skip
    z = _gauss(uv[:, sides : 2 * sides], uv[:, 2 * sides :])
    out = np.zeros(jit.size)
    for q, j in enumerate(jit):
        rv = np.exp(j * z)
        x, y = rv * np.cos(th), rv * np.sin(th)
        area = 0.5 * np.sum(x * np.roll(y, -1, 1) - y * np.roll(x, -1, 1), axis=1)
        ex = x[:, None, :] - x[:, :, None]  # (poly, i, j): p_j - p_i
        ey = y[:, None, :] - y[:, :, None]
        cr = ex[:, :, :, None] * ey[:, :, None, :] - ey[:, :, :, None] * ex[:, :, None, :]
        # edge i -> j: every corner k left of it (cross(p_j - p_i, p_k - p_i) >= 0)
        edge = np.all(cr >= -1e-12, axis=3) & ~np.eye(sides, dtype=bool)[None]
        xi, yi = x[:, :, None], y[:, :, None]
        xj, yj = x[:, None, :], y[:, None, :]
        hull = 0.5 * np.sum(np.where(edge, xi * yj - yi * xj, 0.0), axis=(1, 2))
        out[q] = float(np.mean(area / np.maximum(hull, 1e-300)))
    return jit, np.minimum.accumulate(out)


def openings(m: Any) -> None:
    """Openings to vacuum in the film over every whole hole (module docstring): their film
    removed (``removal``), labelled ``tear`` (``kind`` "opening"). An opening tears the film,
    so one whose centre the film does not reach (a hole no domain or flake spans, the part of
    one they leave bare: ``_on_film``, a pure function of the world) is none, and its label
    covers only the film it opened (``Morph.cut_openings``: a free tear drawn later, a
    domain's edge, may have taken the film under part of it)."""
    r, s, w = m.r, m.s, m.w
    frac = s.crumple_open_fraction
    holes = r._hole_list(_MAX_OPEN_HOLES)
    if holes is None:
        _open_share(m)
        return
    x, y, rad, hh = holes
    if x.size == 0:
        return
    keep = _intact(m, x, y, hh)
    if s.crumple_max_layers > 0 and np.any(keep):
        k = np.flatnonzero(keep)
        keep[k] = m.crumple_ok(x[k], y[k])
    x, y, rad, hh = x[keep], y[keep], rad[keep], hh[keep]
    if x.size == 0:
        return
    hv = np.asarray(hh, np.uint64).view(np.int64)
    key = w.key("crumple_open")
    dm = s.crumple_open_diam_nm * _NM
    sd = s.crumple_open_diam_ln_sd
    e_area = 0.25 * math.pi * dm * dm * math.exp(2.0 * sd * sd)
    lam = frac * math.pi * rad * rad / e_area
    if float(np.sum(lam)) > _MAX_OPENINGS:
        _open_share(m, (x, y, rad))
        return
    n = _poisson_vec(uniform_cols(hash_ints(key, hv), 1)[:, 0], lam)
    hole = np.repeat(np.arange(x.size), n)
    idx = np.arange(hole.size) - np.repeat(np.cumsum(n) - n, n)
    if hole.size == 0:
        return
    ho = hash_ints(key ^ 0x0E11, hv[hole], idx)
    u = uniform_cols(ho, 6)
    diam = dm * np.exp(sd * _gauss(u[:, 0], u[:, 1]))
    rh = rad[hole]
    re = np.minimum(0.5 * diam, s.crumple_open_max_radius_share * rh)
    rim_w = s.crumple_open_rim_width_nm * _NM
    at_rim = u[:, 2] < s.crumple_open_rim_share
    r_rim = rh - re - rim_w * u[:, 3]
    r_in = (rh - re) * np.sqrt(u[:, 3])
    rr = np.maximum(np.where(at_rim, r_rim, r_in), 0.0)
    phi = 2.0 * math.pi * u[:, 4]
    cx = x[hole] + rr * np.cos(phi)
    cy = y[hole] + rr * np.sin(phi)
    sides = int(s.crumple_open_sides)
    tj, tc = _open_convexity(sides, float(s.crumple_open_angle_jitter))
    jit = float(np.interp(s.crumple_open_convexity, tc[::-1], tj[::-1]))
    uv = uniform_cols(ho ^ np.uint64(0x5AD), 3 * sides)
    jit_a = s.crumple_open_angle_jitter * (uv[:, :sides] - 0.5)
    th = 2.0 * math.pi * (np.arange(sides)[None, :] + jit_a) / sides
    rv = np.exp(jit * _gauss(uv[:, sides : 2 * sides], uv[:, 2 * sides :]))
    px_ = rv * np.cos(th)
    py_ = rv * np.sin(th)
    a0 = 0.5 * np.abs(np.sum(px_ * np.roll(py_, -1, 1) - py_ * np.roll(px_, -1, 1), axis=1))
    sc = re * math.sqrt(math.pi) / np.sqrt(a0)  # the polygon's area is that of its diameter
    verts = np.stack([cx[:, None] + sc[:, None] * px_, cy[:, None] + sc[:, None] * py_], -1)
    area = math.pi * re * re
    ext = 2.0 * sc * rv.max(axis=1)
    sel = np.flatnonzero(r._cull(cx, cy, 0.5 * ext))
    on, film_on = r._on_film(cx[sel], cy[sel])  # the film at its centre: else none
    sel = sel[on]
    if sel.size == 0:
        return
    film = np.zeros(cx.size, dtype=np.int64)
    film[sel] = film_on[on]
    pix, cov, obj = m._pairs(verts[sel], area[sel], ext[sel])
    obj = sel[obj]
    np.add.at(r.removal, pix, cov)
    ids = instance_ids(ho ^ np.uint64(0x0FE))
    lab = (ext / r.p >= 1.0)[obj] & (cov > 1e-6)

    def meta(k: int) -> tuple[str, dict[str, Any]]:
        return "tear", {"over_hole": 1, "kind": "opening",
                        "diameter_nm": float(2.0 * re[k]) / _NM,
                        "area_um2": float(area[k]) / _UM**2, "at_rim": int(at_rim[k])}  # fmt: skip

    first = len(r.deferred)
    m._defer_groups(pix[lab], cov[lab], obj[lab], ids, film, meta, False)
    m.opened(first, np.bincount(pix, cov, minlength=r.npix))


def _open_share(m: Any, holes: tuple[np.ndarray, ...] | None = None) -> None:
    """Openings too many to draw: their expected share of the film over the whole holes. With
    the holes listed (``holes``: x, y, radius of those whose film is whole), over their
    discs, where the drawn openings would lie (a share of film where there is none takes
    nothing); else, too many holes to list, over every hole's area times the share of holes
    whose film is whole. That is exact in expectation where the holes' tears take their
    expected share too (``_tmd.Morph._hole_tears`` past ``_MAX_HOLES``); where they are drawn
    hole by hole, the torn holes' part takes nothing, so the whole holes lose the intact
    fraction of their openings' film only (a cost cap's approximation, as it was)."""
    s, r = m.s, m.r
    if holes is None:
        r.removal += s.crumple_open_fraction * s.hole_film_intact_fraction * r._hole_share()
        return
    x, y, rad = holes
    r.removal += s.crumple_open_fraction * raster.discs_coverage(r.g, x, y, rad).ravel()


__all__ = [
    "GAUSS_CUT",
    "STEP_M",
    "NetKnobs",
    "Nets",
    "axial_offset",
    "band_mean",
    "bunch_shapes",
    "fill_reach",
    "fill_shaped",
    "group_cumsum",
    "hole_nets",
    "hole_radius",
    "net_ids",
    "net_reach",
    "norm_cdf",
    "norm_ppf",
    "openings",
    "pending",
    "profile_disc_mean",
    "profile_kappa",
    "profile_mean",
    "sketch_nets",
    "solve_knobs",
    "steps",
    "validate",
]
