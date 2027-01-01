"""Layered lamellae: what a cross-section lift-out of a device or a film stack holds.

Feature "layered lamellae" of the FIB half grid. A homogeneous lamella is one
phase with a thickness map; a LAYERED one is a cross-section of a stack: the specimen's
original top surface sits under the Pt/C cap, so its layers run parallel to the cap, in
depth z below it (the slab frame's q less the cap band), and every window, wedge, terrace
and curtain the world draws cuts through them. This module draws, per lamella, what the
stack is; :mod:`.lamella_layers` renders it into a view.

A stack is a list of :class:`Band` objects from the top surface down, the last one (the
substrate) unbounded. A band holds a matrix (volume fractions of phases per unit thickness:
less than 1 where the band is porous) and optionally

- a periodic array of :class:`Lines` (metal lines in a dielectric, transistor gates, fins)
  that the lamella cuts ACROSS (a row of rectangles along the cap) or ALONG (the lamella
  plane holds a slice of the array: a continuous stripe whose metal content follows the
  local thickness, ``lamella_layers``), and
- discrete :class:`Objects` in the slab plane (s along the cap, z down): rectangles (vias,
  contacts, isolation trenches, gate feet and heads, ohmic contacts), ellipses (cathode
  particles, their inner pores, voids at a buried interface) and turned strips (the
  segments of cracks), each holding its own fill over a chord along the beam (a 100 nm
  via in a 300 nm frame fills a third of the column; a 10 um particle fills all of it).

A band's matrix or a batch's objects may be a polycrystal (:class:`Grains`: a Voronoi
tessellation of seeds jittered on a lattice, each grain its own TEM diffraction contrast;
cathode particles' primary grains, foils, electrodes, the TCO, the absorber).

Every interface below the top surface may be rough: a broadband sum of
``rough_harmonics`` sinusoids along s (self-affine: amplitudes grow as the wavelength to
``rough_hurst``; faceted, each a triangle wave), anchored in the lamella (so every view
agrees), with the rms and correlation length of its archetype's priors, optionally
CONFORMAL to the interface below it (it follows that interface's waviness with a ratio: a
compact TiO2 layer on rough FTO). Interfaces never cross: a layer thinner than its
neighbours' waviness follows them (``rough_max_fraction``), the top layer (under the flat
top surface) included.

Archetypes (``ARCHETYPES``), one per lamella with the ``weight_*`` fields; every rate,
size, ratio, relation and phase is a :class:`LayeredSpec` field with a generic default,
and the presets put sourced priors on them:

- ``cmos_device``: a Si die (cut on its <110> zone) with its device row (shallow trench
  isolation, optional fins, gate dielectric (SiO2, or HfO2 on interfacial SiO2 below a
  pitch), poly or metal gates, W contacts with TiN liners and seams) under ``cmos_levels``
  metal levels in a pitch hierarchy (local, intermediate and global tiers of ratios to
  M1), each a capped level of lines (Cu with TaN barriers; Al, or Co for the finest, by
  pitch thresholds) in a dielectric (SiO2, dense SiCOH or porous SiCOH by pitch
  thresholds, air gaps in a pitch window) over a via level whose vias stand on a line
  below and under one above; a finished die's thick top metal under its passivation;
  delayered to ``cmos_top_level``, and, with ``cmos_roi_in_window_fraction``, to put the
  device row inside the first window (an operator thins where the ROI is). Patterned
  levels alternate their direction (``alternate_fraction``; Manhattan routing), so a
  lamella shows rows of rectangles between continuous stripes.
- ``oxide_film``: an epitaxial film (YBCO, LSMO, BaTiO3, SrRuO3, LaAlO3, or a two-phase
  superlattice; never the substrate's own phase) on an oxide substrate, with an optional
  bottom electrode, a buffer that follows the substrate (CeO2 on sapphire, a SrTiO3 seed on
  MgO) and a cap.
- ``gan_hemt``: AlGaN/GaN on Si(111), SiC or sapphire: AlN nucleation, graded AlGaN
  transitions (Al falling toward GaN; on Si), GaN buffer and channel (their thicknesses by
  substrate), the AlGaN barrier (the 2DEG interface is the ROI), an optional GaN cap, SiNx
  passivation, a Ni/Au T-gate (its foot through the passivation, its head on it) and
  Ti/Al/Ni/Au ohmic contacts their metal stack's height, under an encapsulation. Cut
  across the fingers (``hemt_across_fraction``), or along the gate finger. An AlGaN alloy
  is a volume mixture of the binaries (Vegard) and the crystal of its majority binary.
- ``battery_cathode``: a porous composite of cathode particles (NMC811 agglomerates of
  primary grains, or monolithic LiCoO2; spheres cut at random heights, jittered on a
  lattice to the drawn porosity, cut by the foil), binder and carbon in the pores, the
  rest epoxy (infiltrated) or vacuum, inner pores, and cracks along the primary grains'
  boundaries, on a current-collector foil a particle diameter or two below the top.
- ``perovskite_cell``: glass / SiO2 / SnO2 / FTO (rough, faceted) / compact TiO2 and
  mesoporous TiO2 (conformal to the FTO) / MAPbI3 (with voids on its rough buried
  interface) / spiro-OMeTAD / Au.

Crystalline bands (``Band.crystal``: the substrate, and the epitaxial films with
``crystals.CRYSTALS`` entries) bend with the lamella: the plate is solved with the
substrate's elastic constants (``mechanics.PLATE_MATERIALS``; a substrate without them,
glass or foil, shows no contours), and each crystal is oriented with its ``crystal_axes``
(zone along the beam, growth direction along the slab's depth axis; per archetype where
the epitaxy needs it) and the lamella's drawn misorientation, so a film and its substrate
share their tilt field (epitaxy). Amorphous bands show none.

Randomness: a lamella's stack is drawn from a hash stream of its own (the world's key
``"layered"`` and the lamella's index, then a counter), so the world's other draws are
the same with the feature on or off, and with ``fraction`` 0 nothing is drawn at all.

API: :class:`LayeredSpec` (``from_dict``, ``to_dict``, ``key_problem``), ``ARCHETYPES``,
:class:`Band`, :class:`Lines`, :class:`Objects`, :class:`Grains`, :class:`Rough`,
:class:`Stack`, :func:`draw_stack`, :func:`displacement`, :func:`grain_seeds`,
:func:`possible_phases`, :func:`epitaxial_orientation`, :func:`crystal_axes`.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np

from ..crystals import CRYSTALS, direct_basis
from ..materials import CRYSTAL_KEY, LATTICE_D_NM, PHASES
from ..mechanics import PLATE_MATERIALS
from ._common import IntRange, Range, _is_real, _plain_number
from .base import hash_ints, log_uniform, poisson_counts, uniform_cols

_UM = 1e-6
_NM = 1e-9

#: The stack archetypes, each drawn with its ``weight_<name>`` field.
ARCHETYPES = (
    "cmos_device", "oxide_film", "gan_hemt", "battery_cathode", "perovskite_cell", "custom",
)  # fmt: skip
#: A composition: phase -> volume fraction per unit thickness (sum <= 1; the rest vacuum).
Comp = dict[str, float]
Pairs = tuple[tuple[str, Any], ...]


# ---------------------------------------------------------------------------------------------
# the spec
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LayeredSpec:
    """Every number of the layered lamellae (module docstring); generic defaults.

    Mapping fields (``*_weights``, ``oxide_film_nm``, ``oxide_cap_nm``, ``crystal_axes``)
    are stored as sorted (key, value) pairs and given as JSON objects; a preset addresses
    one entry as ``layered.<field>.<key>``. Ranges are drawn per lamella, log-uniformly for
    sizes and pitches (``*_nm``, ``*_um``) and uniformly otherwise.
    """

    # --- which lamellae are layered, and as what ---
    #: Share of the half grid's lamellae that are layered (0: none, the world as before).
    fraction: float = 0.0
    weight_cmos_device: float = 1.0
    weight_oxide_film: float = 1.0
    weight_gan_hemt: float = 1.0
    weight_battery_cathode: float = 1.0
    weight_perovskite_cell: float = 1.0
    #: A stack of one's own (``custom_layers`` on ``custom_substrate``); weight 0 by default.
    weight_custom: float = 0.0
    #: The first patterned level is cut across its lines with this probability; each next
    #: level turns 90 deg with ``alternate_fraction`` (Manhattan routing).
    across_fraction: float = 0.5
    alternate_fraction: float = 1.0
    #: Interface waviness: harmonics per rough interface, their wavelengths as multiples
    #: of its correlation length (log-uniform over this broad band, so the profile is
    #: broadband rather than a few regular wiggles), each harmonic's amplitude growing as
    #: its wavelength to the ``rough_hurst`` power (a self-affine profile), and the largest
    #: share of a layer's thickness its two interfaces may approach each other by (they
    #: never cross).
    rough_harmonics: int = 8
    rough_wavelength_spread: Range = (0.2, 5.0)
    rough_hurst: float = 0.8
    rough_max_fraction: float = 0.45
    #: An electron-beam carbon layer between the specimen and the Pt/C cap.
    top_carbon_fraction: float = 0.0
    top_carbon_nm: Range = (10.0, 50.0)
    #: A crystal's [zone, growth] (direct-lattice indices; the zone along the beam, the
    #: growth direction along the slab's depth axis) unless ``crystal_axes`` names it: as
    #: ``<crystal>`` or, for one archetype only, ``<archetype>:<crystal>`` (looked up
    #: first). The generic defaults: a Si device cut on its <110> zone (the usual
    #: cross-section of a (001) wafer), GaN on Si(111) with GaN [11-20] along Si [1-10],
    #: and on c-plane sapphire along sapphire [1-100] (3-index [120]: the 30 deg
    #: in-plane rotation of that epitaxy); hexagonal crystals' default [100] is <11-20>.
    default_zone_uvw: tuple[int, int, int] = (1, 0, 0)
    default_growth_uvw: tuple[int, int, int] = (0, 0, 1)
    crystal_axes: Pairs = (
        ("cmos_device:Si", ((1, 1, 0), (0, 0, 1))),
        ("gan_hemt:Al2O3", ((1, 2, 0), (0, 0, 1))),
        ("gan_hemt:Si", ((1, -1, 0), (1, 1, 1))),
    )  # fmt: skip
    #: Share of single-crystal films (epitaxial) among those that could be (else
    #: polycrystalline: no contours).
    epitaxial_fraction: float = 1.0
    #: An interface is labelled where both layers it divides are at least this many
    #: pixels thick (a thinner layer's step is not that interface's own contrast).
    interface_min_px: float = 1.0
    #: Polycrystalline grain contrast (TEM bright field): the share of a grain's electrons
    #: its crystal diffracts, uniform in [0, this] per grain (``Footprint.bragg``), with
    #: grains of the sizes below (log-uniform per lamella and layer); 0 turns it off.
    #: Grains finer than 2 pixels take their mean. The shares and sizes are assumed
    #: (a procedural stand-in, as the half grid's painted contours).
    grain_contrast: Range = (0.1, 0.4)
    grain_metal_nm: Range = (50.0, 500.0)
    grain_oxide_nm: Range = (20.0, 200.0)
    # --- cmos_device ---
    cmos_substrate: str = "Si"
    cmos_m1_pitch_nm: Range = (36.0, 500.0)
    cmos_levels: IntRange = (3, 13)
    cmos_local_levels: IntRange = (3, 5)
    cmos_intermediate_levels: IntRange = (2, 4)
    cmos_local_ratio: Range = (1.0, 1.3)
    cmos_intermediate_ratio: Range = (1.3, 2.5)
    cmos_global_ratio: Range = (2.8, 5.0)
    #: The highest metal level left after delayering (0: down to the contacts).
    cmos_top_level: IntRange = (0, 13)
    #: Share of lamellae delayered so the device row lies in the first window, at a depth
    #: uniform in this share of the window's length.
    cmos_roi_in_window_fraction: float = 0.0
    cmos_roi_depth_fraction: Range = (0.2, 0.8)
    cmos_line_width_fraction: Range = (0.4, 0.6)
    cmos_line_aspect_ratio: Range = (1.5, 2.0)
    cmos_via_height_ratio: Range = (0.8, 1.2)
    cmos_cap_nm: Range = (10.0, 80.0)
    cmos_cap_phase: str = "SiNx"
    cmos_barrier_nm: Range = (2.0, 10.0)
    cmos_barrier_phase: str = "TaN"
    cmos_line_phase: str = "Cu"
    #: An Al process (Al lines, W via plugs, TiN barriers) with this probability when M1
    #: is at least ``cmos_al_above_pitch_nm``; Co for the local levels finer than
    #: ``cmos_co_below_pitch_nm``.
    cmos_al_fraction: float = 0.5
    cmos_al_above_pitch_nm: float = 400.0
    cmos_co_below_pitch_nm: float = 45.0
    cmos_al_phase: str = "Al"
    cmos_co_phase: str = "Co"
    cmos_plug_phase: str = "W"
    #: The liner of Al lines, Co lines, plugs and contacts, and the gates' work-function
    #: metal.
    cmos_liner_phase: str = "TiN"
    #: Dielectrics by pitch: SiO2 (``cmos_ild_phase``), dense SiCOH (``cmos_lowk_phase``)
    #: below the first, porous SiCOH (a vacuum share ``cmos_porosity``) below the second.
    cmos_lowk_below_pitch_nm: float = 250.0
    cmos_porous_below_pitch_nm: float = 100.0
    cmos_porosity: Range = (0.25, 0.4)
    cmos_ild_phase: str = "SiO2"
    cmos_lowk_phase: str = "SiCOH"
    #: A finished die (not delayered: ``cmos_top_level`` at the last level) carries, with
    #: this probability, a thick top metal level (lines of this pitch, width share and
    #: thickness, in the ILD) under a passivation layer (top levels of um scale: Intel 45 nm
    #: M9 7 um thick at 30.5 um pitch, 10 nm TM1 11 um).
    cmos_thick_top_fraction: float = 0.5
    cmos_thick_top_um: Range = (1.0, 4.0)
    cmos_thick_top_pitch_um: Range = (2.0, 30.0)
    cmos_thick_top_width_fraction: Range = (0.3, 0.7)
    cmos_thick_top_phase: str = "Cu"
    cmos_passivation_nm: Range = (300.0, 1500.0)
    cmos_passivation_phase: str = "SiNx"
    #: Air gaps between the lines of levels whose pitch lies in the window, per level with
    #: ``cmos_air_gap_fraction``, voiding this share of the space.
    cmos_air_gap_fraction: float = 0.0
    cmos_air_gap_pitch_nm: Range = (80.0, 160.0)
    cmos_air_gap_share: Range = (0.3, 0.6)
    #: Vias per line of the level below (along the cap), their diameter over that line's
    #: width; they sit on its lines (the association between vias and lines).
    cmos_via_per_line: Range = (0.05, 0.3)
    cmos_via_diameter_fraction: Range = (0.8, 1.0)
    #: The device row: gate pitch over M1's, gate length over gate pitch, gate height
    #: over gate pitch, the dielectric over the gates, metal gates below a pitch.
    cmos_gate_pitch_ratio: Range = (0.9, 1.45)
    cmos_gate_width_fraction: Range = (0.2, 0.4)
    cmos_gate_height_ratio: Range = (0.4, 0.8)
    cmos_ild0_nm: Range = (20.0, 100.0)
    cmos_metal_gate_below_pitch_nm: float = 200.0
    cmos_poly_gate_phase: str = "Si"
    cmos_metal_gate_phase: str = "W"
    cmos_workfunction_nm: Range = (2.0, 6.0)
    cmos_highk_below_pitch_nm: float = 200.0
    cmos_gate_oxide_nm: Range = (1.2, 4.0)
    cmos_highk_nm: Range = (1.5, 2.5)
    cmos_interfacial_nm: Range = (0.5, 1.0)
    cmos_highk_phase: str = "HfO2"
    #: Contacts in the share of the gate spaces, their width over the space, their TiN
    #: liner, and the share with a seam (a void along the axis, of this width share).
    cmos_contact_fraction: Range = (0.3, 0.8)
    cmos_contact_width_fraction: Range = (0.3, 0.6)
    cmos_contact_phase: str = "W"
    cmos_liner_nm: Range = (5.0, 20.0)
    cmos_seam_fraction: Range = (0.0, 0.3)
    cmos_seam_width_fraction: Range = (0.05, 0.2)
    #: FinFETs below an M1 pitch: fin pitch over gate pitch, width over fin pitch,
    #: height over fin pitch.
    cmos_fin_below_pitch_nm: float = 80.0
    cmos_fin_pitch_ratio: Range = (0.5, 0.65)
    cmos_fin_width_fraction: Range = (0.15, 0.3)
    cmos_fin_height_ratio: Range = (0.8, 1.3)
    #: Shallow trench isolation: trenches per um along the cap, width over gate pitch,
    #: depth (trenches never overlap: a later one that would is left out).
    cmos_sti_per_um: Range = (0.3, 2.0)
    cmos_sti_width_ratio: Range = (0.5, 3.0)
    cmos_sti_depth_nm: Range = (200.0, 400.0)
    cmos_sti_phase: str = "SiO2"
    cmos_rough_nm: Range = (0.3, 2.0)
    cmos_rough_corr_um: Range = (0.1, 1.0)
    # --- oxide_film ---
    oxide_substrate_weights: Pairs = (("SrTiO3", 1.0),)
    oxide_film_weights: Pairs = (
        ("BaTiO3", 1.0), ("LSMO", 1.0), ("LaAlO3", 1.0), ("SrRuO3", 1.0), ("YBCO", 1.0),
        ("superlattice", 1.0),
    )  # fmt: skip
    oxide_film_nm: Pairs = (
        ("BaTiO3", (3.0, 30.0)), ("LSMO", (5.0, 60.0)), ("LaAlO3", (1.5, 10.0)),
        ("SrRuO3", (10.0, 60.0)), ("YBCO", (30.0, 300.0)),
    )  # fmt: skip
    oxide_superlattice_a: str = "BaTiO3"
    oxide_superlattice_b: str = "SrTiO3"
    oxide_superlattice_period_nm: Range = (4.0, 10.0)
    oxide_superlattice_a_fraction: Range = (0.4, 0.6)
    oxide_superlattice_count: IntRange = (5, 20)
    oxide_electrode_fraction: float = 0.0
    oxide_electrode_phase: str = "SrRuO3"
    oxide_electrode_nm: Range = (10.0, 60.0)
    #: A buffer under the film with ``oxide_buffer_fraction``, of ``oxide_buffer_phase``;
    #: on a substrate ``oxide_buffer_by_substrate`` names, with that probability instead,
    #: of the phase ``oxide_buffer_phase_by_substrate`` names (the association between a
    #: substrate and its buffer: CeO2 on sapphire, a SrTiO3 seed on MgO).
    oxide_buffer_fraction: float = 0.0
    oxide_buffer_phase: str = "CeO2"
    oxide_buffer_nm: Range = (5.0, 30.0)
    oxide_buffer_by_substrate: Pairs = (("Al2O3", 1.0), ("MgO", 0.5))
    oxide_buffer_phase_by_substrate: Pairs = (("Al2O3", "CeO2"), ("MgO", "SrTiO3"))
    oxide_cap_weights: Pairs = (("Au", 0.0), ("SrRuO3", 0.0), ("none", 1.0))
    oxide_cap_nm: Pairs = (("Au", (20.0, 100.0)), ("SrRuO3", (2.0, 10.0)))
    oxide_rough_nm: Range = (0.3, 3.0)
    oxide_rough_corr_um: Range = (0.05, 1.0)
    # --- gan_hemt ---
    hemt_substrate_weights: Pairs = (("Al2O3", 1.0), ("Si", 1.0), ("SiC", 1.0))
    #: The buffer stack depends on the substrate (the association): per substrate named
    #: in a ``*_by_substrate`` mapping its value, else the plain field. The nucleation
    #: layer's thickness (285 nm optimised on Si, 15-120 nm seeds on SiC; on sapphire
    #: assumed thin); the probability of graded AlGaN transitions (strain management on
    #: Si); the GaN buffer's thickness (~3 um on Si, 0.15-2 um on SiC, ~3 um on sapphire).
    hemt_nucleation_nm: Range = (15.0, 300.0)
    hemt_nucleation_nm_by_substrate: Pairs = (
        ("Al2O3", (15.0, 50.0)), ("Si", (100.0, 300.0)), ("SiC", (15.0, 120.0)),
    )  # fmt: skip
    hemt_transition_steps: IntRange = (0, 4)
    hemt_transition_by_substrate: Pairs = (("Al2O3", 0.0), ("Si", 1.0), ("SiC", 0.0))
    hemt_transition_nm: Range = (100.0, 300.0)
    #: Al fraction of the lowest transition step (on the nucleation layer); the steps fall
    #: evenly toward GaN above it.
    hemt_transition_al: Range = (0.5, 0.8)
    hemt_buffer_um: Range = (1.0, 5.0)
    hemt_buffer_um_by_substrate: Pairs = (
        ("Al2O3", (1.0, 4.0)), ("Si", (1.5, 5.0)), ("SiC", (0.15, 2.0)),
    )  # fmt: skip
    hemt_channel_nm: Range = (150.0, 400.0)
    hemt_barrier_nm: Range = (15.0, 25.0)
    hemt_barrier_al: Range = (0.18, 0.30)
    hemt_cap_nm: Range = (0.0, 3.0)
    hemt_passivation_nm: Range = (50.0, 300.0)
    hemt_passivation_phase: str = "SiNx"
    #: The lamella is cut across the gate and ohmic fingers (the usual cross-section)
    #: with this probability, else along the gate finger.
    hemt_across_fraction: float = 0.9
    #: A T-gate: its foot (``hemt_gate_length_um`` long, through the passivation, with
    #: ``hemt_gate_foot_nm`` of ``hemt_gate_foot_phase`` at the bottom) under a head this
    #: many times longer and ``hemt_gate_nm`` thick on the passivation, at this share of
    #: the slab's width.
    hemt_gate_fraction: float = 1.0
    hemt_gate_position: Range = (0.25, 0.75)
    hemt_gate_length_um: Range = (0.25, 1.0)
    hemt_gate_head_ratio: Range = (2.0, 4.0)
    hemt_gate_nm: Range = (100.0, 300.0)
    hemt_gate_foot_nm: Range = (10.0, 30.0)
    hemt_gate_foot_phase: str = "Ni"
    hemt_gate_phase: str = "Au"
    hemt_ohmic_fraction: float = 0.5
    hemt_ohmic_gap_um: Range = (1.0, 5.0)
    hemt_ohmic_um: Range = (1.0, 4.0)
    #: The ohmic metal stack, nm of each metal (its column's composition, after the anneal
    #: mixes it; its thickness the sum): the textbook Ti/Al/Ni/Au.
    hemt_ohmic_nm: Pairs = (("Al", 120.0), ("Au", 50.0), ("Ni", 40.0), ("Ti", 20.0))
    #: The encapsulation over the gate head and the ohmics: this much above the highest.
    hemt_encapsulation_nm: Range = (50.0, 300.0)
    hemt_encapsulation_phase: str = "SiNx"
    hemt_rough_nm: Range = (0.3, 3.0)
    hemt_rough_corr_um: Range = (0.1, 1.0)
    # --- battery_cathode ---
    battery_active_weights: Pairs = (("LiCoO2", 1.0), ("NMC811", 1.0))
    battery_particle_um: Range = (5.0, 15.0)
    battery_size_cv: Range = (0.2, 0.4)
    battery_porosity: Range = (0.25, 0.45)
    #: Lattice jitter of the particles' centres (share of their spacing).
    battery_jitter: Range = (0.1, 0.35)
    battery_binder_fraction: Range = (0.05, 0.2)
    battery_carbon_share: Range = (0.3, 0.6)
    battery_epoxy_fraction: float = 0.7
    battery_binder_phase: str = "PVDF"
    battery_carbon_phase: str = "a-C"
    battery_fill_phase: str = "epoxy"
    #: Secondary particles are agglomerates of primary grains this size (a Voronoi
    #: tessellation, each grain its own diffraction contrast, ``grain_contrast``; NMC
    #: primaries 0.2-3.6 um), or, with the probability
    #: ``battery_monolithic_weights`` gives their phase, one crystal (assumed: LiCoO2's
    #: particles monolithic).
    battery_primary_um: Range = (0.3, 2.0)
    battery_monolithic_weights: Pairs = (("LiCoO2", 1.0), ("NMC811", 0.0))
    battery_inner_porosity: Range = (0.0, 0.05)
    battery_inner_pore_nm: Range = (20.0, 300.0)
    #: Intergranular cracks: per particle, their width, and their length over the
    #: particle's diameter; they run along the primary grains' boundaries (a walk on the
    #: tessellation's edges, turning toward its drawn direction with this persistence).
    battery_crack_per_particle: Range = (0.0, 2.0)
    battery_crack_nm: Range = (10.0, 100.0)
    battery_crack_length_fraction: Range = (0.3, 1.0)
    battery_crack_persistence: Range = (0.5, 0.9)
    #: A crack starts within this share of its particle's radius from its centre (a walk on
    #: the boundaries), or, through a monolithic particle, runs along a chord at most this
    #: share of the radius off its centre.
    battery_crack_offset_fraction: float = 0.8
    #: The collector lies under the composite in this share of lamellae (an operator cuts
    #: across the cathode-collector interface; else it is out of reach), the composite
    #: this many particle diameters thick (a coating holds whole particles; the spheres
    #: are cut by the foil).
    battery_collector_fraction: float = 0.5
    battery_composite_ratio: Range = (0.6, 2.0)
    battery_collector_weights: Pairs = (("Al", 1.0),)
    battery_collector_um: Range = (8.0, 20.0)
    battery_rough_nm: Range = (20.0, 200.0)
    battery_rough_corr_um: Range = (0.5, 3.0)
    # --- perovskite_cell ---
    pv_electrode_phase: str = "Au"
    pv_htl_phase: str = "spiro_OMeTAD"
    pv_absorber_phase: str = "MAPbI3"
    pv_etl_phase: str = "TiO2"
    pv_tco_phase: str = "FTO"
    pv_sno2_phase: str = "FTO"
    pv_sio2_phase: str = "SiO2"
    pv_substrate_phase: str = "soda_lime_glass"
    pv_au_nm: Range = (26.0, 100.0)
    pv_htl_nm: Range = (150.0, 250.0)
    pv_absorber_nm: Range = (300.0, 600.0)
    pv_mesoporous_fraction: float = 1.0
    pv_mesoporous_nm: Range = (100.0, 300.0)
    pv_mesoporous_tio2: Range = (0.36, 0.5)
    pv_compact_nm: Range = (10.0, 80.0)
    pv_fto_nm: Range = (400.0, 600.0)
    pv_fto_rough_nm: Range = (30.0, 60.0)
    pv_fto_rough_corr_um: Range = (0.05, 0.2)
    #: The FTO's top is faceted (its grains' pyramids: each harmonic a triangle wave)
    #: with this probability.
    pv_fto_facet_fraction: float = 1.0
    #: The TiO2 layers follow the FTO's waviness (with this share) with this probability.
    pv_conformal_fraction: float = 1.0
    pv_conformal_ratio: Range = (0.6, 1.0)
    pv_absorber_rough_nm: Range = (2.0, 20.0)
    pv_rough_corr_um: Range = (0.1, 1.0)
    pv_underlayer_fraction: float = 1.0
    pv_sno2_nm: Range = (20.0, 40.0)
    pv_sio2_nm: Range = (20.0, 40.0)
    #: Voids at the absorber's buried interface: per um along the cap, their width, and
    #: their height over their width (flattened pockets).
    pv_void_per_um: Range = (0.0, 3.0)
    pv_void_nm: Range = (50.0, 300.0)
    pv_void_aspect: Range = (0.2, 0.6)
    # --- custom: any stack, from the top surface down ---
    #: Layers as JSON objects: ``phase``, ``nm`` [lo, hi] (log-uniform per lamella), and
    #: optionally ``fill`` (the phase's volume share, the rest vacuum; default 1),
    #: ``rough_nm`` and ``rough_corr_um`` [lo, hi] (its top interface's waviness; the
    #: correlation length defaults to ``custom_rough_corr_um``), ``conformal`` (the share
    #: of the waviness below it its top follows), ``crystalline`` (a single crystal that
    #: bends with the substrate) and ``roi`` (its top is an ROI).
    custom_layers: tuple[tuple[tuple[str, Any], ...], ...] = ()
    custom_substrate: str = "Si"
    custom_rough_corr_um: Range = (0.1, 1.0)

    def __post_init__(self) -> None:
        _validate(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> LayeredSpec:
        """A spec from field values (JSON: lists for pairs, objects for mappings); keys
        ``<mapping field>.<entry>`` patch one entry. Unknown keys are an error."""
        d = dict(d or {})
        names = {f.name: f for f in fields(cls)}
        out: dict[str, Any] = {}
        patches: list[tuple[str, str, Any]] = []
        for k in sorted(d):
            v = _plain_number(d[k])
            if "." in k:
                head, entry = k.split(".", 1)
                if head not in _MAPPINGS or not entry:
                    raise ValueError(f"unknown LayeredSpec key {k!r} (dotted keys address "
                                     f"one entry of {sorted(_MAPPINGS)})")  # fmt: skip
                patches.append((head, entry, v))
                continue
            if k not in names:
                raise ValueError(f"unknown LayeredSpec field {k!r}")
            out[k] = _parse(k, v)
        for head, entry, v in patches:
            base = dict(out.get(head, getattr(cls, head, ())) or ())
            if v is None:
                base.pop(entry, None)
            else:
                base[entry] = _parse_entry(head, v)
            out[head] = tuple(sorted(base.items()))
        return cls(**out)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready values (mappings as objects, ranges as lists): ``from_dict``'s inverse."""
        out: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name in _MAPPINGS:
                v = {k: (list(x) if isinstance(x, tuple) else x) for k, x in v}
                if f.name == "crystal_axes":
                    v = {k: [list(a), list(b)] for k, (a, b) in v.items()}
            elif f.name == "custom_layers":
                v = [{k: (list(x) if isinstance(x, tuple) else x) for k, x in layer}
                     for layer in v]  # fmt: skip
            elif isinstance(v, tuple):
                v = list(v)
            out[f.name] = v
        return out

    def mapping(self, name: str) -> dict[str, Any]:
        """A mapping field as a dict."""
        return dict(getattr(self, name))

    def archetype_weights(self) -> dict[str, float]:
        return {a: float(getattr(self, f"weight_{a}")) for a in ARCHETYPES}


def key_problem(key: str) -> str | None:
    """Why ``key`` (a LayeredSpec field, or ``<mapping field>.<entry>``) addresses nothing,
    or None."""
    names = {f.name for f in fields(LayeredSpec)}
    head, dot, entry = str(key).partition(".")
    if head not in names:
        return f"unknown LayeredSpec field {head!r}"
    if dot and (head not in _MAPPINGS or not entry or "." in entry):
        return f"{key!r}: only mapping fields take an entry ({', '.join(sorted(_MAPPINGS))})"
    return None


#: Mapping fields: field -> the kind of each entry's value (a weight >= 0, a share in
#: [0, 1], a (lo, hi) range, a phase key, or a crystal's [zone, growth]).
_MAPPINGS = {
    "crystal_axes": "axes",
    "oxide_substrate_weights": "weight",
    "oxide_film_weights": "weight",
    "oxide_film_nm": "range",
    "oxide_cap_weights": "weight",
    "oxide_cap_nm": "range",
    "hemt_substrate_weights": "weight",
    "battery_active_weights": "weight",
    "battery_collector_weights": "weight",
    "hemt_ohmic_nm": "weight",
    "oxide_buffer_by_substrate": "share",
    "oxide_buffer_phase_by_substrate": "phase",
    "hemt_nucleation_nm_by_substrate": "range",
    "hemt_transition_by_substrate": "share",
    "hemt_buffer_um_by_substrate": "range",
    "battery_monolithic_weights": "share",
}
_INT_RANGES = (
    "cmos_levels", "cmos_local_levels", "cmos_intermediate_levels", "cmos_top_level",
    "oxide_superlattice_count", "hemt_transition_steps",
)  # fmt: skip
#: Ranges that may start at 0 (a feature that may be absent).
_ZERO_RANGES = (
    "cmos_seam_fraction", "hemt_cap_nm", "battery_inner_porosity",
    "battery_crack_per_particle", "pv_void_per_um", "grain_contrast",
)  # fmt: skip
_FRACTIONS = (
    "fraction", "across_fraction", "alternate_fraction", "rough_max_fraction",
    "top_carbon_fraction", "epitaxial_fraction", "cmos_roi_in_window_fraction",
    "cmos_al_fraction", "cmos_air_gap_fraction", "oxide_electrode_fraction",
    "oxide_buffer_fraction", "hemt_gate_fraction", "hemt_ohmic_fraction",
    "battery_epoxy_fraction", "battery_collector_fraction", "pv_mesoporous_fraction",
    "pv_conformal_fraction", "pv_underlayer_fraction", "hemt_across_fraction",
    "cmos_thick_top_fraction", "pv_fto_facet_fraction", "battery_crack_offset_fraction",
)  # fmt: skip
#: Ranges of shares (hi <= 1).
_SHARE_RANGES = (
    "cmos_roi_depth_fraction", "cmos_line_width_fraction", "cmos_porosity",
    "cmos_air_gap_share", "cmos_via_diameter_fraction", "cmos_gate_width_fraction",
    "cmos_contact_fraction", "cmos_contact_width_fraction", "cmos_seam_fraction",
    "cmos_seam_width_fraction", "cmos_fin_width_fraction", "oxide_superlattice_a_fraction",
    "hemt_transition_al", "hemt_barrier_al", "battery_size_cv", "battery_porosity",
    "battery_jitter", "battery_binder_fraction", "battery_carbon_share",
    "battery_inner_porosity", "battery_crack_length_fraction", "pv_mesoporous_tio2",
    "pv_conformal_ratio", "pv_void_aspect", "grain_contrast", "battery_crack_persistence",
    "hemt_gate_position", "cmos_thick_top_width_fraction",
)  # fmt: skip
_PHASE_FIELDS = (
    "cmos_substrate", "cmos_cap_phase", "cmos_barrier_phase", "cmos_line_phase",
    "cmos_poly_gate_phase", "cmos_metal_gate_phase", "cmos_contact_phase",
    "oxide_superlattice_a", "oxide_superlattice_b", "oxide_electrode_phase",
    "oxide_buffer_phase", "custom_substrate", "cmos_al_phase", "cmos_co_phase",
    "cmos_plug_phase", "cmos_liner_phase", "cmos_ild_phase", "cmos_lowk_phase",
    "cmos_thick_top_phase", "cmos_passivation_phase", "cmos_highk_phase", "cmos_sti_phase",
    "hemt_passivation_phase", "hemt_gate_foot_phase", "hemt_gate_phase",
    "hemt_encapsulation_phase", "battery_binder_phase", "battery_carbon_phase",
    "battery_fill_phase", "pv_electrode_phase", "pv_htl_phase", "pv_absorber_phase",
    "pv_etl_phase", "pv_tco_phase", "pv_sno2_phase", "pv_sio2_phase", "pv_substrate_phase",
)  # fmt: skip
_UVW = ("default_zone_uvw", "default_growth_uvw")
#: The keys of a custom layer, and the kind of each value.
_CUSTOM_KEYS = {"phase": "phase", "nm": "range", "fill": "share", "rough_nm": "range",
                "rough_corr_um": "range", "conformal": "share", "crystalline": "bool",
                "roi": "bool"}  # fmt: skip


def _parse(name: str, v: Any) -> Any:
    if name == "custom_layers" and isinstance(v, (list, tuple)):
        out = []
        for layer in v:
            items = layer.items() if isinstance(layer, Mapping) else layer
            out.append(tuple(sorted(
                (str(k), tuple(_plain_number(x) for x in val) if isinstance(val, (list, tuple))
                 else _plain_number(val)) for k, val in items)))  # fmt: skip
        return tuple(out)
    if name in _MAPPINGS:
        if isinstance(v, Mapping):
            items = v.items()
        elif isinstance(v, (list, tuple)):
            items = [tuple(x) for x in v]
        else:
            return v
        return tuple(sorted((str(k), _parse_entry(name, x)) for k, x in items))
    if name in _UVW and isinstance(v, (list, tuple)):
        return tuple(_plain_number(x) for x in v)
    return tuple(v) if isinstance(v, list) else v


def _parse_entry(name: str, v: Any) -> Any:
    kind = _MAPPINGS[name]
    v = _plain_number(v)
    if kind == "range" and isinstance(v, (list, tuple)):
        return tuple(v)
    if kind == "axes" and isinstance(v, (list, tuple)):
        return tuple(tuple(_plain_number(c) for c in a) if isinstance(a, (list, tuple)) else a
                     for a in v)  # fmt: skip
    return v


def _validate(s: LayeredSpec) -> None:
    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise ValueError(f"layered.{msg}")

    special = set(_MAPPINGS) | set(_INT_RANGES) | set(_ZERO_RANGES) | set(_PHASE_FIELDS)
    special |= set(_UVW) | {"rough_harmonics", "custom_layers"}
    for f in fields(s):
        v = getattr(s, f.name)
        if f.name in special:
            continue
        if f.type == "Range":
            need(isinstance(v, tuple) and len(v) == 2 and all(_is_real(x) for x in v)
                 and 0.0 < v[0] <= v[1], f"{f.name} must be a (lo, hi) pair with 0 < lo <= hi")
        else:
            need(_is_real(v), f"{f.name} must be a finite number, got {v!r}")  # fmt: skip
    for name in _ZERO_RANGES:
        v = getattr(s, name)
        need(isinstance(v, tuple) and len(v) == 2 and all(_is_real(x) for x in v)
             and 0.0 <= v[0] <= v[1], f"{name} must be a (lo, hi) pair with 0 <= lo <= hi")
    for name in _INT_RANGES:
        v = getattr(s, name)
        need(isinstance(v, tuple) and len(v) == 2
             and all(isinstance(x, int) and not isinstance(x, bool) for x in v)
             and 0 <= v[0] <= v[1], f"{name} must be integers 0 <= lo <= hi")  # fmt: skip
    need(isinstance(s.rough_harmonics, int) and not isinstance(s.rough_harmonics, bool)
         and 1 <= s.rough_harmonics <= 16, "rough_harmonics must be an integer in [1, 16]")
    for name in _FRACTIONS:
        need(0.0 <= getattr(s, name) <= 1.0, f"{name} must lie in [0, 1]")
    need(s.rough_max_fraction < 0.5, "rough_max_fraction must lie in [0, 0.5)")
    need(0.0 <= s.rough_hurst <= 2.0, "rough_hurst must lie in [0, 2]")
    need(s.interface_min_px >= 0.0, "interface_min_px must be >= 0")
    for name in _SHARE_RANGES:
        need(getattr(s, name)[1] <= 1.0, f"{name} must lie in [0, 1]")
    need(s.cmos_porosity[1] < 1.0 and s.battery_porosity[1] < 1.0, "porosities must be < 1")
    for a in ARCHETYPES:
        need(getattr(s, f"weight_{a}") >= 0.0, f"weight_{a} must be >= 0")
    if s.fraction > 0.0:
        need(sum(s.archetype_weights().values()) > 0.0, "weight_*: some archetype needs weight")
    for name in (
        "cmos_al_above_pitch_nm", "cmos_co_below_pitch_nm", "cmos_lowk_below_pitch_nm",
        "cmos_porous_below_pitch_nm", "cmos_metal_gate_below_pitch_nm",
        "cmos_highk_below_pitch_nm", "cmos_fin_below_pitch_nm",
    ):  # fmt: skip
        need(getattr(s, name) >= 0.0, f"{name} must be >= 0")
    need(s.cmos_levels[0] >= 1, "cmos_levels must be at least 1")
    for name in _PHASE_FIELDS:
        key = getattr(s, name)
        need(isinstance(key, str) and key in PHASES and PHASES[key].unit == "nm",
             f"{name} must be a thickness phase of materials.PHASES, got {key!r}")  # fmt: skip
    for name in _UVW:
        need(_uvw_ok(getattr(s, name)), f"{name} must be three integers, not all 0")
    need(_axes_ok(None, s.default_zone_uvw, s.default_growth_uvw),
         "default_zone_uvw and default_growth_uvw are parallel")  # fmt: skip
    for name, kind in _MAPPINGS.items():
        v = getattr(s, name)
        need(isinstance(v, tuple) and all(isinstance(e, tuple) and len(e) == 2 for e in v),
             f"{name} must be a mapping")  # fmt: skip
        for key, x in v:
            where = f"{name}.{key}"
            if kind == "weight":
                need(_is_real(x) and x >= 0.0, f"{where} must be a weight >= 0")
            elif kind == "share":
                need(_is_real(x) and 0.0 <= x <= 1.0, f"{where} must lie in [0, 1]")
            elif kind == "range":
                need(isinstance(x, tuple) and len(x) == 2 and all(_is_real(c) for c in x)
                     and 0.0 < x[0] <= x[1], f"{where} must be a (lo, hi) pair, 0 < lo <= hi")
            elif kind == "phase":
                need(isinstance(x, str) and x in PHASES and PHASES[x].unit == "nm",
                     f"{where} must be a thickness phase of materials.PHASES")  # fmt: skip
            else:
                arch, _, crystal = str(key).rpartition(":")
                need(arch == "" or arch in ARCHETYPES,
                     f"{where}: no archetype {arch!r} (one of {', '.join(ARCHETYPES)})")
                need(crystal in CRYSTALS, f"{where}: no crystal {crystal!r} in crystals.CRYSTALS")
                need(isinstance(x, tuple) and len(x) == 2 and all(_uvw_ok(a) for a in x),
                     f"{where} must be [zone uvw, growth uvw]")  # fmt: skip
                need(_axes_ok(crystal, x[0], x[1]), f"{where}: zone and growth are parallel")
    # every phase a mapping names must exist (and the film choices be crystalline or the
    # superlattice), and the weights of an archetype in use must not all be 0
    for name, extra in (
        ("oxide_substrate_weights", ()), ("oxide_film_weights", ("superlattice",)),
        ("oxide_cap_weights", ("none",)), ("hemt_substrate_weights", ()),
        ("battery_active_weights", ()), ("battery_collector_weights", ()),
        ("oxide_film_nm", ()), ("oxide_cap_nm", ()), ("hemt_ohmic_nm", ()),
        ("oxide_buffer_by_substrate", ()), ("oxide_buffer_phase_by_substrate", ()),
        ("hemt_nucleation_nm_by_substrate", ()), ("hemt_transition_by_substrate", ()),
        ("hemt_buffer_um_by_substrate", ()), ("battery_monolithic_weights", ()),
    ):  # fmt: skip
        for key, _ in getattr(s, name):
            need(key in extra or (key in PHASES and PHASES[key].unit == "nm"),
                 f"{name}.{key}: not a thickness phase of materials.PHASES")  # fmt: skip
    need(isinstance(s.custom_layers, tuple), "custom_layers must be a list of layers")
    for k, layer in enumerate(s.custom_layers):
        where = f"custom_layers[{k}]"
        need(isinstance(layer, tuple) and all(isinstance(e, tuple) and len(e) == 2
                                              for e in layer), f"{where} must be a mapping")
        entry = dict(layer)
        unknown = sorted(set(entry) - set(_CUSTOM_KEYS))
        need(not unknown, f"{where}: unknown keys {unknown}; known: {sorted(_CUSTOM_KEYS)}")
        need("phase" in entry and "nm" in entry, f"{where} needs a phase and nm")
        for key, val in entry.items():
            kind = _CUSTOM_KEYS[key]
            if kind == "phase":
                need(isinstance(val, str) and val in PHASES and PHASES[val].unit == "nm",
                     f"{where}.phase must be a thickness phase of materials.PHASES")  # fmt: skip
            elif kind == "range":
                need(isinstance(val, tuple) and len(val) == 2 and all(_is_real(c) for c in val)
                     and 0.0 < val[0] <= val[1], f"{where}.{key} must be [lo, hi], 0 < lo <= hi")
            elif kind == "share":
                need(_is_real(val) and 0.0 <= val <= 1.0, f"{where}.{key} must lie in [0, 1]")
            else:
                need(isinstance(val, bool), f"{where}.{key} must be true or false")
    films = {k for k, w in s.oxide_film_weights if w > 0.0 and k != "superlattice"}
    need(films <= {k for k, _ in s.oxide_film_nm}, "oxide_film_nm needs every weighted film")
    caps = {k for k, w in s.oxide_cap_weights if w > 0.0 and k != "none"}
    need(caps <= {k for k, _ in s.oxide_cap_nm}, "oxide_cap_nm needs every weighted cap")
    if s.fraction > 0.0:
        for arch, names in (
            ("oxide_film", ("oxide_substrate_weights", "oxide_film_weights",
                            "oxide_cap_weights")),
            ("gan_hemt", ("hemt_substrate_weights",)),
            ("battery_cathode", ("battery_active_weights", "battery_collector_weights")),
            ("gan_hemt", ("hemt_ohmic_nm",)),
        ):  # fmt: skip
            if getattr(s, f"weight_{arch}") > 0.0:
                for name in names:
                    need(sum(w for _, w in getattr(s, name)) > 0.0, f"{name}: all weights 0")


def _uvw_ok(v: Any) -> bool:
    return (isinstance(v, tuple) and len(v) == 3 and all(_is_real(c) for c in v)
            and all(float(c).is_integer() for c in v) and any(c != 0 for c in v))  # fmt: skip


def _axes_ok(crystal: str | None, zone: Any, growth: Any) -> bool:
    """Whether zone and growth are not parallel (in any lattice: a non-singular basis keeps
    independent indices independent; ``crystal`` None checks the indices themselves)."""
    basis = np.eye(3) if crystal is None else direct_basis(CRYSTALS[crystal])
    z = np.asarray(zone, dtype=np.float64) @ basis
    g = np.asarray(growth, dtype=np.float64) @ basis
    cross = float(np.linalg.norm(np.cross(z, g)))
    return cross > 1e-6 * float(np.linalg.norm(z) * np.linalg.norm(g))


# ---------------------------------------------------------------------------------------------
# what a stack is
# ---------------------------------------------------------------------------------------------


@dataclass
class Rough:
    """An interface's waviness along s: its own harmonics (amplitude, wavelength, phase;
    metres and radians) plus ``rho`` times the waviness of the interface below it; ``bound``
    is the largest |displacement| (m) and ``rms`` its standard deviation. ``terms``: every
    harmonic of the whole sum (its own and, scaled, those it follows), as (amp, wl, ph)."""

    amp: np.ndarray
    wl: np.ndarray
    ph: np.ndarray
    rho: float = 0.0
    bound: float = 0.0
    rms: float = 0.0
    terms: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None


@dataclass
class Lines:
    """A periodic array of lines in a band (module docstring): line k is centred at
    ``offset`` + k ``pitch`` along s when cut ``across``; cut ``along``, the lines run in the
    slab plane and the slab's mid-plane sits at ``y_mid`` in the array's own coordinate
    (line k occupies [k pitch, k pitch + width) across the beam). Lines cut along are
    labelled as one stripe per band and window; ``tag`` makes stripes of two bands one
    instance (a T-gate's foot and head)."""

    pitch: float
    width: float
    offset: float
    along: bool
    y_mid: float
    fill: Comp
    cls: str
    attrs: dict[str, Any] = field(default_factory=dict)
    tag: str = ""


@dataclass
class Grains:
    """Polycrystalline grains of a band's matrix or of a batch's objects: a Voronoi
    tessellation of seeds jittered on a lattice of pitch ``size`` (m) in the slab frame
    (hashed from ``key``), each grain diffracting the share ``strength`` x u (u uniform,
    hashed per grain) of its electrons by the lattice spacing ``d_m``; ``mono``: each
    object is one grain."""

    size: float
    strength: float
    key: int
    d_m: float
    mono: bool = False


@dataclass
class Objects:
    """A batch of objects of one kind in a band (module docstring), metres.

    ``shape`` "rect" (axis-aligned in the slab frame: centre (s, z), z below the band's
    top, half sizes (hs, hz); ``seam``: the half width of a void along the axis, 0 for
    none), "ellipse" (semi-axes (hs, hz) turned by ``ang`` rad from the s axis) or "strip"
    (a rectangle of half length hs and half width hz turned by ``ang``: a crack's
    segment). ``chord`` is the object's half extent along the beam about ``y`` (its offset
    from the slab's mid-plane): the column holds its fill over the overlap of
    [y - chord, y + chord] with the slab (inf: all of it). ``parent`` names the batch
    (index in the band's ``objects``) whose objects hold these (``parent_slot``), -1 the
    band. ``tag`` and ``slot`` make the instance id: batches in two bands with one tag and
    slot are one object (a contact through two bands); ``label_slot`` (default ``slot``)
    makes the label (a crack's segments are one crack). ``cls`` is its label class (""
    none). ``follow_bottom``: z is from the band's nominal bottom and follows its rough
    bottom interface (voids at a buried interface). ``grains``: their polycrystal."""

    kind: str
    cls: str
    shape: str
    s: np.ndarray
    z: np.ndarray
    hs: np.ndarray
    hz: np.ndarray
    chord: np.ndarray
    y: np.ndarray
    fill: Comp
    tag: str
    slot: np.ndarray
    ang: np.ndarray | None = None
    seam: np.ndarray | None = None
    parent: int = -1
    parent_slot: np.ndarray | None = None
    attrs: Callable[[int], dict[str, Any]] | None = None
    follow_bottom: bool = False
    grains: Grains | None = None
    label_slot: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.s.size)


@dataclass
class Band:
    """One layer of a stack: from ``top`` (m below the top surface, nominal) for ``thick``
    (m; inf for the substrate), its matrix, and what it holds (module docstring).
    ``material`` names it for labels where its matrix's main phase does not (an alloy, a
    mixture); ``nominal`` is the phase it is labelled as (default: the largest share);
    ``facet``: its top's waviness is faceted (triangle waves); ``grains``: its matrix is a
    polycrystal."""

    name: str
    kind: str
    thick: float
    matrix: Comp
    crystal: str | None = None
    rough_rms: float = 0.0
    rough_corr: float = 0.0
    conformal: float = 0.0
    roi: bool = False
    lines: Lines | None = None
    objects: list[Objects] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)
    top: float = 0.0
    rough: Rough | None = None
    material: str = ""
    nominal: str | None = None
    facet: bool = False
    grains: Grains | None = None

    @property
    def phase(self) -> str:
        """The band's main phase (``nominal``, else its matrix's largest share; the lines'
        fill when the matrix is empty)."""
        if self.nominal is not None:
            return self.nominal
        comp = self.matrix or (self.lines.fill if self.lines else {})
        return max(comp, key=comp.get) if comp else "vacuum"

    @property
    def label_material(self) -> str:
        return self.material or self.phase


@dataclass
class Stack:
    """A lamella's stack (module docstring): bands from the top surface down, the
    substrate's phase, the crystals and their orientation (crystal -> world)."""

    archetype: str
    bands: list[Band]
    substrate: str
    crystals: dict[str, np.ndarray]
    attrs: dict[str, Any]
    phases: tuple[str, ...]


# ---------------------------------------------------------------------------------------------
# drawing a stack
# ---------------------------------------------------------------------------------------------


class _Draw:
    """Hashed uniforms of one lamella's stack: (key, lamella index, counter)."""

    def __init__(self, key: int, index: int) -> None:
        self.key, self.index, self.n = key, int(index), 0

    def arr(self, n: int) -> np.ndarray:
        if n <= 0:
            return np.zeros(0)
        h = hash_ints(self.key, self.index, self.n + np.arange(n))
        self.n += n
        return uniform_cols(h, 1)[:, 0]

    def u(self) -> float:
        return float(self.arr(1)[0])

    def lin(self, r: tuple[float, float]) -> float:
        return float(r[0] + self.u() * (r[1] - r[0]))

    def logu(self, r: tuple[float, float]) -> float:
        if r[0] <= 0.0:
            return self.lin(r)
        return float(log_uniform(np.array(self.u()), *r))

    def int_(self, r: tuple[int, int]) -> int:
        return int(min(r[0] + math.floor(self.u() * (r[1] - r[0] + 1)), r[1]))

    def bern(self, p: float) -> bool:
        return self.u() < p

    def pick(self, weights: Mapping[str, float]) -> str:
        keys = [k for k in sorted(weights) if weights[k] > 0.0]
        w = np.array([weights[k] for k in keys], dtype=np.float64)
        u = self.u()
        k = int(np.searchsorted(np.cumsum(w) / w.sum(), u, side="right"))
        return keys[min(k, len(keys) - 1)]

    def poisson(self, lam: float) -> int:
        return int(poisson_counts(np.array([self.u()]), max(lam, 0.0))[0])

    def stream(self) -> int:
        """A key for a stream of its own (a lattice's sites, a tessellation's seeds)."""
        return int(self.arr(1)[0] * (1 << 52))


@dataclass
class Geometry:
    """What a stack needs to know of its lamella: the slab's s range and depth below the
    top surface (m), the frame's thickness (nm), the windows' s ranges and lengths (m)."""

    s0: float
    s1: float
    depth: float
    frame_nm: float
    windows: list[tuple[float, float, float]]


def draw_stack(key: int, index: int, ls: LayeredSpec, geo: Geometry) -> Stack | None:
    """The stack of lamella ``index`` (None when it is not layered): whether it is
    layered, its archetype, its bands (module docstring); from the world's ``"layered"``
    key and the lamella's index alone."""
    d = _Draw(key, index)
    if not d.bern(ls.fraction):
        return None
    arch = d.pick(ls.archetype_weights())
    bands, sub, attrs = _BUILDERS[arch](ls, d, geo)
    if d.bern(ls.top_carbon_fraction):
        bands.insert(0, Band("e-beam carbon", "protective", d.logu(ls.top_carbon_nm) * _NM,
                             {"a-C": 1.0}))  # fmt: skip
    bands = [b for b in bands if b.thick > 0.0]
    top = 0.0
    for b in bands:
        b.top = top
        top += b.thick
    _roughen(bands, ls, d)
    # objects at a band's rough bottom follow it (voids at a buried interface)
    for j, b in enumerate(bands[:-1]):
        for o in b.objects:
            if o.follow_bottom and len(o):
                disp, _ = displacement(bands, j + 1, o.s)
                o.z = o.z + disp
    phases: dict[str, None] = {}
    for b in bands:
        comps = [b.matrix] + ([b.lines.fill] if b.lines else []) + [o.fill for o in b.objects]
        for c in comps:
            phases.update(dict.fromkeys(k for k, v in c.items() if v > 0.0))
    return Stack(arch, bands, sub, {}, {"archetype": arch, **attrs}, tuple(phases))


def displacement(
    bands: list[Band], j: int, s: np.ndarray, ps: tuple[float, float] | None = None,
    tol: float = 0.0,
) -> tuple[np.ndarray, float]:  # fmt: skip
    """Interface j's (band j's top) displacement at ``s`` (m, down positive), and, given
    a pixel's projection widths on s (``ps``), as the pixel sees it (each harmonic damped
    by its box transfer along s) with the variance it averages out; harmonics whose damped
    amplitude is under ``tol`` (m) are left out of the displacement (their variance
    stays)."""
    s = np.asarray(s, dtype=np.float64)
    r = bands[j].rough
    if r is None or r.terms is None:
        return np.zeros(s.shape), 0.0
    amp, wl, ph = r.terms
    damp = np.ones(amp.size) if ps is None else np.sinc(ps[0] / wl) * np.sinc(ps[1] / wl)
    seen = amp * damp
    disp = np.zeros(s.shape)
    for k in np.flatnonzero(np.abs(seen) > tol):
        disp += seen[k] * np.sin((2.0 * math.pi / wl[k]) * s + ph[k])
    var = float(np.sum(amp * amp * 0.5 * (1.0 - damp * damp)))
    return disp, var


def possible_phases(ls: LayeredSpec) -> tuple[str, ...]:
    """Every phase a layered lamella of this spec can hold (archetypes with weight)."""
    out: list[str] = []
    w = ls.archetype_weights()
    if ls.top_carbon_fraction > 0.0:
        out.append("a-C")
    if w["cmos_device"] > 0.0:
        out += [ls.cmos_substrate, ls.cmos_ild_phase, ls.cmos_lowk_phase, ls.cmos_cap_phase,
                ls.cmos_line_phase, ls.cmos_barrier_phase, ls.cmos_al_phase, ls.cmos_liner_phase,
                ls.cmos_co_phase, ls.cmos_plug_phase, ls.cmos_highk_phase,
                ls.cmos_poly_gate_phase, ls.cmos_metal_gate_phase, ls.cmos_contact_phase,
                ls.cmos_sti_phase, ls.cmos_thick_top_phase, ls.cmos_passivation_phase]  # fmt: skip
    if w["oxide_film"] > 0.0:
        out += [k for k, v in ls.oxide_substrate_weights if v > 0.0]
        out += [k for k, v in ls.oxide_film_weights if v > 0.0 and k != "superlattice"]
        out += [ls.oxide_superlattice_a, ls.oxide_superlattice_b, ls.oxide_electrode_phase,
                ls.oxide_buffer_phase]  # fmt: skip
        out += [v for _, v in ls.oxide_buffer_phase_by_substrate]
        out += [k for k, v in ls.oxide_cap_weights if v > 0.0 and k != "none"]
    if w["gan_hemt"] > 0.0:
        out += [k for k, v in ls.hemt_substrate_weights if v > 0.0]
        out += ["AlN", "GaN", ls.hemt_passivation_phase, ls.hemt_encapsulation_phase,
                ls.hemt_gate_foot_phase, ls.hemt_gate_phase,
                *(k for k, v in ls.hemt_ohmic_nm if v > 0.0)]  # fmt: skip
    if w["battery_cathode"] > 0.0:
        out += [k for k, v in ls.battery_active_weights if v > 0.0]
        out += [k for k, v in ls.battery_collector_weights if v > 0.0]
        out += [ls.battery_binder_phase, ls.battery_carbon_phase, ls.battery_fill_phase]
    if w["custom"] > 0.0:
        out += [dict(layer)["phase"] for layer in ls.custom_layers] + [ls.custom_substrate]
    if w["perovskite_cell"] > 0.0:
        out += [ls.pv_electrode_phase, ls.pv_htl_phase, ls.pv_absorber_phase, ls.pv_etl_phase,
                ls.pv_tco_phase, ls.pv_sno2_phase, ls.pv_sio2_phase, ls.pv_substrate_phase]
    return tuple(dict.fromkeys(out))


def epitaxial_orientation(
    crystal: str,
    zone_uvw: tuple[int, int, int],
    growth_uvw: tuple[int, int, int],
    depth_axis: tuple[float, float],
    misorientation_rad: float,
    azimuth_rad: float,
) -> np.ndarray:
    """The crystal -> world rotation (3, 3) of a crystal whose ``zone_uvw`` lies along the
    beam (+z) and ``growth_uvw`` (made normal to it) along the slab's depth axis (a world
    unit vector in the plane), the whole then tilted by ``misorientation_rad`` about the
    in-plane axis at ``azimuth_rad`` (as ``lamella_bending.lamella_orientation``)."""
    basis = direct_basis(CRYSTALS[crystal])
    e3 = np.asarray(zone_uvw, dtype=np.float64) @ basis
    e3 /= np.linalg.norm(e3)
    g = np.asarray(growth_uvw, dtype=np.float64) @ basis
    e1 = g - float(g @ e3) * e3
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(e3, e1)
    w1 = np.array([depth_axis[0], depth_axis[1], 0.0])
    w1 /= np.linalg.norm(w1)
    w3 = np.array([0.0, 0.0, 1.0])
    w2 = np.cross(w3, w1)
    u = np.stack([w1, w2, w3], axis=1) @ np.stack([e1, e2, e3], axis=0)
    a = np.array([math.cos(azimuth_rad), math.sin(azimuth_rad), 0.0])
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    m = float(misorientation_rad)
    tilt = np.eye(3) * math.cos(m) + math.sin(m) * k + (1.0 - math.cos(m)) * np.outer(a, a)
    return tilt @ u


def crystal_axes(
    ls: LayeredSpec, crystal: str, archetype: str = ""
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """[zone, growth] of a crystal in an archetype's stack (``crystal_axes`` as
    ``<archetype>:<crystal>``, then as ``<crystal>``, else the defaults)."""
    table = ls.mapping("crystal_axes")
    axes = table.get(f"{archetype}:{crystal}") if archetype else None
    if axes is None:
        axes = table.get(crystal)
    if axes is None:
        return ls.default_zone_uvw, ls.default_growth_uvw
    return axes


def plate_crystal(phase: str) -> str | None:
    """The crystal of a substrate phase whose plate can be solved (a crystal and elastic
    constants), or None."""
    name = CRYSTAL_KEY.get(phase)
    return name if name in CRYSTALS and phase in PLATE_MATERIALS else None


def band_crystal(phase: str) -> str | None:
    """The crystal of a single-crystal band's phase, or None (amorphous, or untabulated)."""
    name = CRYSTAL_KEY.get(phase)
    return name if name in CRYSTALS else None


# ---------------------------------------------------------------------------------------------
# rough interfaces
# ---------------------------------------------------------------------------------------------


def _harmonics(b: Band, ls: LayeredSpec, d: _Draw) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A band's top's own waviness, rms ``rough_rms``: ``rough_harmonics`` sinusoids whose
    wavelengths are log-uniform over ``rough_wavelength_spread`` times the correlation
    length and whose amplitudes grow as wavelength^``rough_hurst`` (broadband, self-affine);
    faceted (``facet``), each is a triangle wave (its odd overtones, 1/m^2, alternating)."""
    n = ls.rough_harmonics
    ratio = log_uniform(d.arr(n), *ls.rough_wavelength_spread)
    wl = b.rough_corr * ratio
    ph = 2.0 * math.pi * d.arr(n)
    amp = (0.5 + d.arr(n)) * ratio**ls.rough_hurst
    if b.facet:
        m = np.array([1.0, 3.0, 5.0, 7.0])
        sign = np.array([1.0, -1.0, 1.0, -1.0])
        amp = (amp[:, None] * sign / (m * m)).ravel()
        wl = (wl[:, None] / m).ravel()
        ph = (ph[:, None] * m).ravel()
    amp = amp * (b.rough_rms / math.sqrt(0.5 * float(np.sum(amp * amp))))
    return amp, wl, ph


def _roughen(bands: list[Band], ls: LayeredSpec, d: _Draw) -> None:
    """Each band's top interface (the top surface stays flat), bottom up: its own harmonics
    (``_harmonics``) plus ``rho`` times the interface below it (its ``conformal`` share),
    bounded so that the layer between them never thins by more than ``rough_max_fraction``
    of itself: a layer thinner than its neighbours' waviness follows them (its interfaces
    turn conformal) instead of crossing them. The top layer lies under the flat top
    surface, so its bottom interface is held within that share of it too (the layer below
    it takes the waviness up)."""
    below: Rough | None = None  # the interface under the one being drawn
    for j in range(len(bands) - 1, 0, -1):
        b = bands[j]
        rho = b.conformal if below is not None else 0.0
        own = b.rough_rms if b.conformal <= 0.0 else 0.0
        amp, wl, ph = np.zeros(1), np.ones(1), np.zeros(1)
        if own > 0.0:
            amp, wl, ph = _harmonics(b, ls, d)
        own_bound = float(np.sum(np.abs(amp)))
        below_bound = below.bound if below is not None else 0.0
        limit = ls.rough_max_fraction * b.thick  # inf for the substrate
        if (1.0 - rho) * below_bound + own_bound > limit:
            if own_bound > 0.5 * limit:
                amp = amp * (0.5 * limit / own_bound)
                own_bound = 0.5 * limit
            if below_bound > 0.0:
                rho = min(1.0, max(rho, 1.0 - (limit - own_bound) / below_bound))
        if j == 1:
            # band 0 lies under the flat top surface: its bottom may move by at most its own
            # share too. Both layers together hold what the waviness below may bring (else
            # every interface below is calmed to fit), the own waviness what is left, and
            # rho the share that keeps both
            top = ls.rough_max_fraction * bands[0].thick
            room = top + limit
            if below_bound > room:
                _scale_roughs(bands[2:], room / below_bound)
                below_bound = room
            o_max = min(top, 0.5 * (room - below_bound)) if math.isfinite(room) else top
            if own_bound > o_max:
                amp = amp * (o_max / own_bound)
                own_bound = o_max
            if below_bound > 0.0:
                lo_r = max(0.0, 1.0 - (limit - own_bound) / below_bound)
                hi_r = min(1.0, (top - own_bound) / below_bound)
                rho = min(max(rho, lo_r), hi_r)
        bound = rho * below_bound + own_bound
        rms = math.sqrt(float(np.sum(amp * amp)) / 2.0 + (rho * (below.rms if below else 0.0)) ** 2)
        b.rough = None
        if bound > 0.0:
            terms = (amp, wl, ph)
            if rho > 0.0 and below is not None and below.terms is not None:
                ba, bw, bp = below.terms
                terms = (np.concatenate([amp, rho * ba]), np.concatenate([wl, bw]),
                         np.concatenate([ph, bp]))  # fmt: skip
            b.rough = Rough(amp, wl, ph, rho, bound, rms, terms)
        below = b.rough


def _scale_roughs(bands: list[Band], f: float) -> None:
    """Scale the waviness of these bands' top interfaces by ``f`` (every term of it)."""
    for b in bands:
        r = b.rough
        if r is None:
            continue
        r.amp = r.amp * f
        r.bound *= f
        r.rms *= f
        if r.terms is not None:
            r.terms = (r.terms[0] * f, r.terms[1], r.terms[2])


# ---------------------------------------------------------------------------------------------
# grains: a Voronoi tessellation of seeds jittered on a lattice
# ---------------------------------------------------------------------------------------------


def grain_seeds(
    key: int, i: np.ndarray, j: np.ndarray, size: float
) -> tuple[np.ndarray, np.ndarray]:
    """(s, z) of the seeds of lattice cells (i, j) of pitch ``size``: each in the middle
    half of its cell, so a point's nearest seed is one of the 2 x 2 cells around its
    nearest lattice corner."""
    i = np.asarray(i, dtype=np.int64)
    j = np.asarray(j, dtype=np.int64)
    u = uniform_cols(hash_ints(key, i, j), 2)
    return (i + 0.25 + 0.5 * u[..., 0]) * size, (j + 0.25 + 0.5 * u[..., 1]) * size


def _circumcentre(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    d = 2.0 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
    a2, b2, c2 = a @ a, b @ b, c @ c
    return np.array([(a2 * (b[1] - c[1]) + b2 * (c[1] - a[1]) + c2 * (a[1] - b[1])) / d,
                     (a2 * (c[0] - b[0]) + b2 * (a[0] - c[0]) + c2 * (b[0] - a[0])) / d])


class _Tessellation:
    """The Voronoi graph of a grain lattice's seeds (``grain_seeds``), built on demand.

    The Delaunay triangulation of seeds jittered within their cells' middle halves is the
    lattice's quads, each split along one diagonal (the one whose triangles' circles hold
    no fourth seed), so the Voronoi vertices are those triangles' circumcentres: vertex
    (i, j, t) is triangle t of the quad of seeds A (i, j), B (i + 1, j), C (i, j + 1) and
    D (i + 1, j + 1) (diagonal BC: ABC, BCD; else ABD, ACD), with three edges each: to
    the quad's other triangle (across the diagonal) and to the neighbouring quads'
    triangles that share its other two sides."""

    def __init__(self, key: int, size: float) -> None:
        self.key, self.size = key, size
        self._quads: dict[tuple[int, int], tuple[bool, tuple[np.ndarray, np.ndarray]]] = {}

    def quad(self, i: int, j: int) -> tuple[bool, tuple[np.ndarray, np.ndarray]]:
        q = self._quads.get((i, j))
        if q is None:
            s, z = grain_seeds(self.key, np.array([i, i + 1, i, i + 1]),
                               np.array([j, j, j + 1, j + 1]), self.size)  # fmt: skip
            a, b, c, dd = (np.array([s[k], z[k]]) for k in range(4))
            o = _circumcentre(a, b, c)
            bc = float(np.sum((dd - o) ** 2)) >= float(np.sum((a - o) ** 2))
            tris = ((a, b, c), (b, c, dd)) if bc else ((a, b, dd), (a, c, dd))
            q = (bc, (_circumcentre(*tris[0]), _circumcentre(*tris[1])))
            self._quads[(i, j)] = q
        return q

    def position(self, v: tuple[int, int, int]) -> np.ndarray:
        return self.quad(v[0], v[1])[1][v[2]]

    def neighbours(self, v: tuple[int, int, int]) -> list[tuple[int, int, int]]:
        i, j, t = v
        bc = self.quad(i, j)[0]
        out = [(i, j, 1 - t)]

        def t_ac(ci: int, cj: int) -> int:  # the triangle holding a quad's A and C
            return 0 if self.quad(ci, cj)[0] else 1

        def t_bd(ci: int, cj: int) -> int:  # the triangle holding a quad's B and D
            return 1 if self.quad(ci, cj)[0] else 0

        if bc and t == 0:  # ABC: sides AB and AC
            out += [(i, j - 1, 1), (i - 1, j, t_bd(i - 1, j))]
        elif bc:  # BCD: BD and CD
            out += [(i + 1, j, t_ac(i + 1, j)), (i, j + 1, 0)]
        elif t == 0:  # ABD: AB and BD
            out += [(i, j - 1, 1), (i + 1, j, t_ac(i + 1, j))]
        else:  # ACD: AC and CD
            out += [(i - 1, j, t_bd(i - 1, j)), (i, j + 1, 0)]
        return out

    def nearest_vertex(self, p: np.ndarray) -> tuple[int, int, int]:
        i = math.floor(p[0] / self.size - 0.5)
        j = math.floor(p[1] / self.size - 0.5)
        best, best_d = (i, j, 0), math.inf
        for di in (0, 1):
            for dj in (0, 1):
                for t in (0, 1):
                    v = (i + di - 1, j + dj - 1, t)
                    dist = float(np.sum((self.position(v) - p) ** 2))
                    if dist < best_d:
                        best, best_d = v, dist
        return best

    def walk(
        self, start: tuple[int, int, int], heading: np.ndarray, budget: float,
        centre: np.ndarray, radius: float, persistence: float, noise: np.ndarray,
    ) -> list[np.ndarray]:  # fmt: skip
        """Vertices along grain boundaries from ``start``, at each choosing the edge most
        aligned with ``heading`` (scored with ``(1 - persistence)`` of noise), until the
        path is ``budget`` long or would leave the circle (``centre``, ``radius``)."""
        out: list[np.ndarray] = []
        prev, cur = None, start
        used = 0.0
        for k in range(noise.shape[0]):
            p_cur = self.position(cur)
            best, best_score = None, -math.inf
            for n_i, c in enumerate(self.neighbours(cur)):
                if c == prev:
                    continue
                step = self.position(c) - p_cur
                length = math.hypot(step[0], step[1])
                if length <= 0.0:
                    continue
                score = float(step @ heading) / length
                score += (1.0 - persistence) * (2.0 * float(noise[k, n_i]) - 1.0)
                if score > best_score:
                    best, best_score = c, score
            if best is None:
                break
            p = self.position(best)
            if float(np.sum((p - centre) ** 2)) > radius * radius:
                break
            used += float(np.hypot(*(p - p_cur)))
            out.append(p)
            prev, cur = cur, best
            if used >= budget:
                break
        return out


def _grains(ls: LayeredSpec, d: _Draw, size: float, phase: str, mono: bool = False
            ) -> Grains | None:  # fmt: skip
    """A polycrystal of ``phase`` with grains of ``size`` (m), its contrast drawn from
    ``grain_contrast``; None when that is 0 or the phase has no tabulated spacing."""
    strength = d.lin(ls.grain_contrast) if ls.grain_contrast[1] > 0.0 else 0.0
    d_nm = LATTICE_D_NM.get(phase)
    if strength <= 0.0 or d_nm is None:
        return None
    return Grains(size, strength, d.stream(), d_nm * _NM, mono)


# ---------------------------------------------------------------------------------------------
# archetypes
# ---------------------------------------------------------------------------------------------


def _span(geo: Geometry) -> tuple[float, float]:
    """The s range objects are drawn over: the slab with a margin."""
    m = 0.05 * (geo.s1 - geo.s0)
    return geo.s0 - m, geo.s1 + m


def _ymax(geo: Geometry, chord: np.ndarray | float) -> np.ndarray | float:
    """How far from the mid-plane an object of this half chord still reaches the frame."""
    return 0.5 * geo.frame_nm * _NM + chord


def _rough(b: Band, d: _Draw, rms: Range, corr_um: Range) -> Band:
    b.rough_rms = d.logu(rms) * _NM
    b.rough_corr = d.logu(corr_um) * _UM
    return b


def _directions(ls: LayeredSpec, d: _Draw, n: int) -> list[bool]:
    """Whether each of n patterned levels (top down) is cut along its lines."""
    along = not d.bern(ls.across_fraction)
    out = []
    for _ in range(n):
        out.append(along)
        if d.bern(ls.alternate_fraction):
            along = not along
    return out


def _lines(pitch: float, width: float, along: bool, fill: Comp, cls: str, d: _Draw,
           **attrs: Any) -> Lines:  # fmt: skip
    return Lines(pitch, width, d.u() * pitch, along, d.u() * pitch, fill, cls,
                 {"pitch_nm": pitch / _NM, "width_nm": width / _NM, "along": int(along),
                  **attrs})  # fmt: skip


def _no_overlap(s: np.ndarray, half: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
    """Which of the objects (s centres, half widths), taken in order, overlap none kept
    before them (on the same line across the beam, ``y``, when given)."""
    keep = np.ones(s.size, dtype=bool)
    for k in range(s.size):
        prior = np.flatnonzero(keep[:k])
        if y is not None:
            prior = prior[y[prior] == y[k]]
        if prior.size and np.any(np.abs(s[prior] - s[k]) < half[prior] + half[k]):
            keep[k] = False
    return keep


def _posts(
    lower: Lines, upper: Lines | None, d: _Draw, geo: Geometry, per_line: float,
    diameter: float, chord: float, between: bool = False,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """(s, y) of posts (vias, contacts) standing on (or ``between``) the lines of the level
    below and under a line of the level above (a via joins two lines): along s at a line
    of whichever level is cut across, across the beam at a line of whichever is cut along
    (else anywhere in reach). Cut across, each line below holds one with ``per_line``; cut
    along, ``per_line`` per pitch, none overlapping another on its line."""
    a, b = _span(geo)
    ymax = float(_ymax(geo, chord))
    shift = 0.5 * lower.pitch if between else 0.0

    def across_beam(n: int, lines: Lines | None, off: float = 0.0) -> np.ndarray:
        u = 2.0 * d.arr(n) - 1.0
        if lines is not None and lines.along:  # line k's centre: k p + w / 2 - y_mid
            kk = np.floor((u * ymax + lines.y_mid - off) / lines.pitch)
            return kk * lines.pitch + 0.5 * lines.width - lines.y_mid + off
        return u * ymax

    if not lower.along:
        k = np.arange(math.ceil((a - lower.offset - shift) / lower.pitch),
                      math.floor((b - lower.offset - shift) / lower.pitch) + 1)  # fmt: skip
        s = lower.offset + shift + lower.pitch * k[d.arr(k.size) < per_line]
        return s, across_beam(s.size, upper)
    n = d.poisson(per_line * (b - a) / lower.pitch)
    if upper is not None and not upper.along:
        k0 = math.ceil((a - upper.offset) / upper.pitch)
        k1 = math.floor((b - upper.offset) / upper.pitch)
        s = upper.offset + upper.pitch * np.minimum(k0 + np.floor(d.arr(n) * (k1 - k0 + 1)), k1)
    else:
        s = a + d.arr(n) * (b - a)
    y = across_beam(n, lower, shift)
    keep = _no_overlap(s, np.full(n, 0.5 * diameter), y)
    return s[keep], y[keep]


def _cmos(ls: LayeredSpec, d: _Draw, geo: Geometry) -> tuple[list[Band], str, dict[str, Any]]:
    p1 = d.logu(ls.cmos_m1_pitch_nm) * _NM
    n_lev = d.int_(ls.cmos_levels)
    n_loc = min(d.int_(ls.cmos_local_levels), n_lev)
    n_int = min(d.int_(ls.cmos_intermediate_levels), n_lev - n_loc)
    ratios = [1.0] + sorted(d.lin(ls.cmos_local_ratio) for _ in range(n_loc - 1))
    ratios += sorted(d.lin(ls.cmos_intermediate_ratio) for _ in range(n_int))
    ratios += sorted(d.lin(ls.cmos_global_ratio) for _ in range(n_lev - n_loc - n_int))
    pitch = p1 * np.maximum.accumulate(np.array(ratios[:n_lev]))
    wf = d.lin(ls.cmos_line_width_fraction)
    ar = d.lin(ls.cmos_line_aspect_ratio)
    vr = d.lin(ls.cmos_via_height_ratio)
    cap = d.logu(ls.cmos_cap_nm) * _NM
    barrier = d.logu(ls.cmos_barrier_nm) * _NM
    al = p1 >= ls.cmos_al_above_pitch_nm * _NM and d.bern(ls.cmos_al_fraction)
    porosity = d.lin(ls.cmos_porosity)
    pg = p1 * d.lin(ls.cmos_gate_pitch_ratio)
    wg = pg * d.lin(ls.cmos_gate_width_fraction)
    hg = pg * d.lin(ls.cmos_gate_height_ratio)
    ild0 = d.logu(ls.cmos_ild0_nm) * _NM
    fin = p1 < ls.cmos_fin_below_pitch_nm * _NM
    highk = p1 < ls.cmos_highk_below_pitch_nm * _NM
    metal_gate = p1 < ls.cmos_metal_gate_below_pitch_nm * _NM
    width = pitch * wf
    height = width * ar
    top = min(d.int_(ls.cmos_top_level), n_lev)
    ild, lowk, liner = ls.cmos_ild_phase, ls.cmos_lowk_phase, ls.cmos_liner_phase
    # the device row's dielectric and gate stack
    if highk:
        t_hk, t_il = d.logu(ls.cmos_highk_nm) * _NM, d.logu(ls.cmos_interfacial_nm) * _NM
        gd_t = t_hk + t_il
        gd_fill = {ls.cmos_highk_phase: t_hk / gd_t, ild: t_il / gd_t}
    else:
        gd_t, gd_fill = d.logu(ls.cmos_gate_oxide_nm) * _NM, {ild: 1.0}
    if metal_gate:
        wfm = min(d.logu(ls.cmos_workfunction_nm) * _NM, 0.3 * wg)
        f_tin = 1.0 - (wg - 2.0 * wfm) * (hg - wfm) / (wg * hg)
        gate_fill = {ls.cmos_metal_gate_phase: 1.0 - f_tin, liner: f_tin}
    else:
        gate_fill = {ls.cmos_poly_gate_phase: 1.0}
    rough = (ls.cmos_rough_nm, ls.cmos_rough_corr_um)
    # levels' depth to the device row: delayer to put the row in the first window
    level_h = [cap + height[m] + (vr * height[m - 1] if m > 0 else 0.0) for m in range(n_lev)]
    if geo.windows and d.bern(ls.cmos_roi_in_window_fraction):
        target = d.lin(ls.cmos_roi_depth_fraction) * geo.windows[0][2]
        depth, top = 0.0, 0
        for m in range(n_lev):
            if depth + level_h[m] + ild0 > target:
                break
            depth += level_h[m]
            top = m + 1
    n_pat = top + 2 + int(fin)
    dirs = _directions(ls, d, n_pat)
    bands: list[Band] = []
    level_lines: dict[int, Lines] = {}
    # a finished die: a thick top metal level under the passivation
    thick_top = top == n_lev and d.bern(ls.cmos_thick_top_fraction)
    if thick_top:
        pt = d.logu(ls.cmos_thick_top_pitch_um) * _UM
        wt = pt * d.lin(ls.cmos_thick_top_width_fraction)
        ht = d.logu(ls.cmos_thick_top_um) * _UM
        tl = _lines(pt, wt, not d.bern(ls.across_fraction), {ls.cmos_thick_top_phase: 1.0},
                    "metal_line", d, level=n_lev + 1, phase=ls.cmos_thick_top_phase,
                    height_nm=ht / _NM)  # fmt: skip
        bands.append(_rough(Band("passivation", "passivation", d.logu(ls.cmos_passivation_nm)
                                 * _NM, {ls.cmos_passivation_phase: 1.0}), d, *rough))  # fmt: skip
        bands.append(_rough(Band(f"M{n_lev + 1} (top metal)", "metal_level", ht, {ild: 1.0},
                                 lines=tl, attrs={"level": n_lev + 1, "thick_top": 1,
                                                  "line_phase": ls.cmos_thick_top_phase,
                                                  "dielectric": ild}), d, *rough))  # fmt: skip

    def co_level(m: int) -> bool:
        return float(pitch[m]) < ls.cmos_co_below_pitch_nm * _NM and m < n_loc

    for m in range(top - 1, -1, -1):  # level m + 1, top down
        along = dirs[top - 1 - m]
        p, w, h = float(pitch[m]), float(width[m]), float(height[m])
        if al:
            metal, bar = ls.cmos_al_phase, liner
            fb = min(2.0 * barrier / h, 0.5)
        else:
            metal = ls.cmos_co_phase if co_level(m) else ls.cmos_line_phase
            bar = liner if co_level(m) else ls.cmos_barrier_phase
            b = min(barrier, 0.25 * w)
            fb = 1.0 - (w - 2.0 * b) * (h - b) / (w * h)
        material = ""
        if al or p >= ls.cmos_lowk_below_pitch_nm * _NM:
            diel: Comp = {ild: 1.0}
        elif p >= ls.cmos_porous_below_pitch_nm * _NM:
            diel = {lowk: 1.0}
        else:
            diel = {lowk: 1.0 - porosity}
            material = f"porous {lowk}"
        space = dict(diel)
        lo_ag, hi_ag = ls.cmos_air_gap_pitch_nm
        if lo_ag * _NM <= p <= hi_ag * _NM and d.bern(ls.cmos_air_gap_fraction):
            share = d.lin(ls.cmos_air_gap_share)
            space = {k: v * (1.0 - share) for k, v in diel.items()}
            material = f"{material or next(iter(diel))} with air gaps"
        lines = _lines(p, w, along, {metal: 1.0 - fb, bar: fb}, "metal_line", d,
                       level=m + 1, phase=metal, height_nm=h / _NM)  # fmt: skip
        level_lines[m] = lines
        bands.append(_rough(Band(f"M{m + 1} cap", "cap", cap, {ls.cmos_cap_phase: 1.0}),
                            d, *rough))  # fmt: skip
        bands.append(_rough(Band(f"M{m + 1}", "metal_level", h, space, lines=lines,
                                 material=material,
                                 attrs={"level": m + 1, "line_phase": metal,
                                        "dielectric": next(iter(diel))}), d, *rough))  # fmt: skip
        if m > 0:
            vh = vr * float(height[m - 1])
            bands.append(_rough(Band(f"V{m}", "via_level", vh, dict(diel), material=material,
                                     attrs={"level": m}), d, *rough))  # fmt: skip
    # the vias: on a line of the level below and under one of the level above each via
    # level (drawn once the levels are); filled with the level above's metal (damascene)
    for bnd in bands:
        if bnd.kind != "via_level":
            continue
        m = bnd.attrs["level"] - 1  # the level below, 0-based
        below, above = level_lines[m], level_lines.get(m + 1)
        dv = float(width[m]) * d.lin(ls.cmos_via_diameter_fraction)
        chord = math.pi * dv / 8.0  # the mean half chord of a round via
        s, y = _posts(below, above, d, geo, d.lin(ls.cmos_via_per_line), dv, chord)
        keep = np.abs(y) < _ymax(geo, chord)
        s, y = s[keep], y[keep]
        if al:
            fl = 1.0 - ((dv - 2.0 * min(d.logu(ls.cmos_liner_nm) * _NM, 0.25 * dv)) / dv) ** 2
            fill = {ls.cmos_plug_phase: 1.0 - fl, liner: fl}
        else:
            co = co_level(m + 1) if m + 1 < n_lev else co_level(m)
            via_metal = ls.cmos_co_phase if co else ls.cmos_line_phase
            bar = liner if co else ls.cmos_barrier_phase
            fb = 1.0 - ((dv - 2.0 * min(barrier, 0.25 * dv)) / dv) ** 2
            fill = {via_metal: 1.0 - fb, bar: fb}
        n = s.size
        bnd.objects.append(Objects(
            "via", "via", "rect", s, np.full(n, 0.5 * bnd.thick), np.full(n, 0.5 * dv),
            np.full(n, 0.5 * bnd.thick), np.full(n, chord), y, fill, f"via{m + 1}",
            np.arange(n), attrs=_attrs({"level": m + 1, "diameter_nm": dv / _NM,
                                        "height_nm": bnd.thick / _NM,
                                        "phase": next(iter(fill))}),
        ))  # fmt: skip
    # the device row
    g_along = dirs[top]
    gates = _lines(pg, wg, g_along, gate_fill, "gate", d, phase=next(iter(gate_fill)),
                   height_nm=hg / _NM)  # fmt: skip
    gd_lines = Lines(pg, wg, gates.offset, g_along, gates.y_mid, gd_fill, "", {})
    contact = Band("contact level", "contact_level", ild0, {ild: 1.0})
    gate = Band("gates", "gate_level", hg, {ild: 1.0}, lines=gates,
                attrs={"gate_pitch_nm": pg / _NM, "gate_length_nm": wg / _NM,
                       "metal_gate": int(metal_gate)})  # fmt: skip
    gdiel = Band("gate dielectric", "gate_dielectric", gd_t, {ild: 1.0}, lines=gd_lines,
                 material="high-k stack" if highk else ild, attrs={"high_k": int(highk)})
    for bnd in (contact, gate, gdiel):
        _rough(bnd, d, *rough)
    # contacts in the gate spaces, through the contact level and the gate level
    wc = (pg - wg) * d.lin(ls.cmos_contact_width_fraction)
    chord = math.pi * wc / 8.0
    s, y = _posts(gates, None, d, geo, d.lin(ls.cmos_contact_fraction), wc, chord, between=True)
    keep = np.abs(y) < _ymax(geo, chord)
    s, y = s[keep], y[keep]
    fl = 1.0 - ((wc - 2.0 * min(d.logu(ls.cmos_liner_nm) * _NM, 0.25 * wc)) / wc) ** 2
    seamed = d.arr(s.size) < d.lin(ls.cmos_seam_fraction)
    seam = np.where(seamed, 0.5 * wc * d.lin(ls.cmos_seam_width_fraction), 0.0)
    fill_c = {ls.cmos_contact_phase: 1.0 - fl, liner: fl}
    meta = _attrs({"phase": ls.cmos_contact_phase, "diameter_nm": wc / _NM,
                   "height_nm": (ild0 + hg) / _NM, "level": 0},
                  seam=seamed.astype(int))  # fmt: skip
    for bnd in (contact, gate):
        n = s.size
        bnd.objects.append(Objects(
            "contact", "contact", "rect", s.copy(), np.full(n, 0.5 * bnd.thick),
            np.full(n, 0.5 * wc), np.full(n, 0.5 * bnd.thick), np.full(n, chord), y.copy(),
            fill_c, "contact", np.arange(n), seam=seam.copy(), attrs=meta,
        ))  # fmt: skip
    bands += [contact, gate, gdiel]
    if fin:
        pf = pg * d.lin(ls.cmos_fin_pitch_ratio)
        wf_ = pf * d.lin(ls.cmos_fin_width_fraction)
        hf = pf * d.lin(ls.cmos_fin_height_ratio)
        fins = _lines(pf, wf_, not g_along, {ls.cmos_substrate: 1.0}, "", d,
                      fin_height_nm=hf / _NM)  # fmt: skip
        bands.append(_rough(Band("fins", "fin_level", hf, {ild: 1.0}, lines=fins,
                                 roi=True), d, *rough))  # fmt: skip
    sub = Band("substrate", "substrate", math.inf, {ls.cmos_substrate: 1.0},
               crystal=band_crystal(ls.cmos_substrate), roi=not fin)  # fmt: skip
    _rough(sub, d, *rough)
    # shallow trench isolation in the substrate's top: Poisson-placed, never overlapping
    a, b = _span(geo)
    n = d.poisson(d.logu(ls.cmos_sti_per_um) * (b - a) / _UM)
    if n:
        ws = pg * log_uniform(d.arr(n), *ls.cmos_sti_width_ratio)
        ds = log_uniform(d.arr(n), *ls.cmos_sti_depth_nm) * _NM
        sc = a + d.arr(n) * (b - a)
        keep = _no_overlap(sc, 0.5 * ws)
        ws, ds, sc = ws[keep], ds[keep], sc[keep]
        n = sc.size
        sub.objects.append(Objects(
            "sti", "", "rect", sc, 0.5 * ds, 0.5 * ws, 0.5 * ds, np.full(n, np.inf),
            np.zeros(n), {ls.cmos_sti_phase: 1.0}, "sti", np.arange(n),
        ))  # fmt: skip
    bands.append(sub)
    attrs = {"m1_pitch_nm": p1 / _NM, "levels": n_lev, "top_level": top,
             "gate_pitch_nm": pg / _NM, "finfet": int(fin), "high_k": int(highk),
             "al_process": int(al), "thick_top": int(thick_top)}  # fmt: skip
    return bands, ls.cmos_substrate, attrs


def _attrs(base: dict[str, Any], **per: np.ndarray) -> Callable[[int], dict[str, Any]]:
    def meta(k: int) -> dict[str, Any]:
        return {**base, **{name: int(v[k]) for name, v in per.items()}}

    return meta


def _oxide(ls: LayeredSpec, d: _Draw, geo: Geometry) -> tuple[list[Band], str, dict[str, Any]]:
    sub_phase = d.pick(ls.mapping("oxide_substrate_weights"))
    # a film on a substrate of its own phase is no film: the substrate's phase is left out
    films = {k: v for k, v in ls.mapping("oxide_film_weights").items() if k != sub_phase}
    film = d.pick(films if any(v > 0.0 for v in films.values())
                  else ls.mapping("oxide_film_weights"))  # fmt: skip
    cap = d.pick(ls.mapping("oxide_cap_weights"))
    rough = (ls.oxide_rough_nm, ls.oxide_rough_corr_um)
    bands: list[Band] = []

    def crystal_of(phase: str) -> str | None:
        name = band_crystal(phase)
        return name if name is not None and d.bern(ls.epitaxial_fraction) else None

    if cap != "none":
        nm = d.logu(ls.mapping("oxide_cap_nm")[cap])
        grains = _grains(ls, d, d.logu(ls.grain_metal_nm) * _NM, cap)
        bands.append(_rough(Band(f"{cap} cap", "cap", nm * _NM, {cap: 1.0}, grains=grains),
                            d, *rough))  # fmt: skip
    if film == "superlattice":
        n = d.int_(ls.oxide_superlattice_count)
        period = d.logu(ls.oxide_superlattice_period_nm) * _NM
        fa = d.lin(ls.oxide_superlattice_a_fraction)
        a, b = ls.oxide_superlattice_a, ls.oxide_superlattice_b
        ca, cb = crystal_of(a), crystal_of(b)
        for k in range(n):
            for ph, t, cr in ((a, fa * period, ca), (b, (1.0 - fa) * period, cb)):
                bands.append(_rough(Band(f"{ph} {k + 1}", "superlattice", t, {ph: 1.0},
                                         crystal=cr, attrs={"period": k + 1,
                                                            "period_nm": period / _NM}),
                                    d, *rough))  # fmt: skip
        attrs = {"film": "superlattice", "period_nm": period / _NM, "periods": n}
    else:
        nm = d.logu(ls.mapping("oxide_film_nm")[film])
        bands.append(_rough(Band(film, "film", nm * _NM, {film: 1.0}, crystal=crystal_of(film)),
                            d, *rough))  # fmt: skip
        attrs = {"film": film, "film_nm": nm}
    if d.bern(ls.oxide_electrode_fraction):
        ph = ls.oxide_electrode_phase
        bands.append(_rough(Band(f"{ph} electrode", "electrode",
                                 d.logu(ls.oxide_electrode_nm) * _NM, {ph: 1.0},
                                 crystal=crystal_of(ph)), d, *rough))  # fmt: skip
    # the buffer: by the substrate where the association names it
    p_buf = ls.mapping("oxide_buffer_by_substrate").get(sub_phase, ls.oxide_buffer_fraction)
    if d.bern(p_buf):
        ph = ls.mapping("oxide_buffer_phase_by_substrate").get(sub_phase, ls.oxide_buffer_phase)
        bands.append(_rough(Band(f"{ph} buffer", "buffer", d.logu(ls.oxide_buffer_nm) * _NM,
                                 {ph: 1.0}, crystal=crystal_of(ph)), d, *rough))  # fmt: skip
        attrs["buffer"] = ph
    sub = _rough(Band("substrate", "substrate", math.inf, {sub_phase: 1.0},
                      crystal=band_crystal(sub_phase), roi=True), d, *rough)  # fmt: skip
    bands.append(sub)
    attrs["cap"] = cap
    return bands, sub_phase, attrs


def _alloy_band(name: str, kind: str, thick: float, al: float, **kw: Any) -> Band:
    """Al_x Ga_(1-x) N: a volume mixture of AlN and GaN (Vegard), the crystal of its
    majority binary (it is epitaxial: it bends with its neighbours)."""
    comp = {"AlN": al, "GaN": 1.0 - al} if al > 0.0 else {"GaN": 1.0}
    major = "AlN" if al > 0.5 else "GaN"
    return Band(name, kind, thick, comp, crystal=band_crystal(major), nominal=major,
                material=f"Al{al:.2f}Ga{1.0 - al:.2f}N", **kw)  # fmt: skip


def _hemt(ls: LayeredSpec, d: _Draw, geo: Geometry) -> tuple[list[Band], str, dict[str, Any]]:
    sub_phase = d.pick(ls.mapping("hemt_substrate_weights"))
    rough = (ls.hemt_rough_nm, ls.hemt_rough_corr_um)

    def by_sub(name: str, default: Any) -> Any:  # the substrate's association, else default
        return ls.mapping(name).get(sub_phase, default)

    gan = band_crystal("GaN")
    pas_t = d.logu(ls.hemt_passivation_nm) * _NM
    pas = _rough(Band("passivation", "passivation", pas_t, {ls.hemt_passivation_phase: 1.0}),
                 d, *rough)  # fmt: skip
    cap_t = d.lin(ls.hemt_cap_nm) * _NM
    x_b = d.lin(ls.hemt_barrier_al)
    barrier = _rough(_alloy_band("AlGaN barrier", "barrier", d.logu(ls.hemt_barrier_nm) * _NM,
                                 x_b, attrs={"al_fraction": x_b}), d, *rough)  # fmt: skip
    channel = _rough(Band("GaN channel", "channel", d.logu(ls.hemt_channel_nm) * _NM,
                          {"GaN": 1.0}, crystal=gan, roi=True), d, *rough)  # fmt: skip
    buffer = _rough(Band("GaN buffer", "buffer",
                         d.logu(by_sub("hemt_buffer_um_by_substrate", ls.hemt_buffer_um)) * _UM,
                         {"GaN": 1.0}, crystal=gan), d, *rough)  # fmt: skip
    device: list[Band] = [pas]
    if cap_t > 0.0:
        device.append(_rough(Band("GaN cap", "cap", cap_t, {"GaN": 1.0}, crystal=gan), d, *rough))
    bands = device + [barrier, channel, buffer]
    steps = d.int_(ls.hemt_transition_steps)
    if not d.bern(by_sub("hemt_transition_by_substrate", 1.0)):
        steps = 0
    x0 = d.lin(ls.hemt_transition_al)
    for k in range(steps, 0, -1):  # top down: Al falls toward the GaN buffer above them
        x = x0 * (steps - k + 1) / steps
        bands.append(_rough(_alloy_band(f"AlGaN transition {k}", "transition",
                                        d.logu(ls.hemt_transition_nm) * _NM, x,
                                        attrs={"al_fraction": x}), d, *rough))  # fmt: skip
    nuc = d.logu(by_sub("hemt_nucleation_nm_by_substrate", ls.hemt_nucleation_nm)) * _NM
    bands.append(_rough(Band("AlN nucleation", "nucleation", nuc, {"AlN": 1.0},
                             crystal=band_crystal("AlN")), d, *rough))  # fmt: skip
    bands.append(_rough(Band("substrate", "substrate", math.inf, {sub_phase: 1.0},
                             crystal=band_crystal(sub_phase)), d, *rough))  # fmt: skip
    # the T-gate and the ohmic contacts stand on the barrier (or cap): the gate's foot
    # through the passivation, its head on it; the ohmics' metal from the barrier up,
    # through the passivation and above it; an encapsulation over the highest metal. Cut
    # across the fingers (the usual cross-section), rectangles side by side along the cap;
    # cut along the gate finger, the lamella holds a slice across it: stripes whose metal
    # follows the local thickness (the ohmics, microns aside, are out of the slab then)
    along = not d.bern(ls.hemt_across_fraction)
    a, b = geo.s0, geo.s1
    sc = a + d.lin(ls.hemt_gate_position) * (b - a)
    head_t = ohm_up = 0.0
    stem: Objects | Lines | None = None
    head: Objects | Lines | None = None
    attrs: dict[str, Any] = {"barrier_al": x_b, "transition_steps": steps,
                             "cut": "along" if along else "across"}  # fmt: skip
    gate_ph, foot_ph = ls.hemt_gate_phase, ls.hemt_gate_foot_phase
    if d.bern(ls.hemt_gate_fraction):
        lg = d.logu(ls.hemt_gate_length_um) * _UM
        lh = lg * d.lin(ls.hemt_gate_head_ratio)
        head_t = d.logu(ls.hemt_gate_nm) * _NM
        foot = min(d.logu(ls.hemt_gate_foot_nm) * _NM, pas_t)
        stem_fill = {foot_ph: foot / pas_t, gate_ph: 1.0 - foot / pas_t}
        meta = {"phase": gate_ph, "kind": "t_gate", "length_um": lg / _UM, "head_um": lh / _UM,
                "height_nm": (pas_t + head_t) / _NM, "along": int(along)}  # fmt: skip
        if along:
            y_gate = (2.0 * d.u() - 1.0) * 0.5 * geo.frame_nm * _NM  # the finger in the frame
            stem = Lines(1.0, lg, 0.0, True, 0.5 * lg - y_gate, stem_fill, "gate", meta, "gate")
            head = Lines(1.0, lh, 0.0, True, 0.5 * lh - y_gate, {gate_ph: 1.0}, "gate", meta,
                         "gate")  # fmt: skip
        else:
            stem = Objects(
                "gate", "gate", "rect", np.array([sc]), np.array([0.5 * pas_t]),
                np.array([0.5 * lg]), np.array([0.5 * pas_t]), np.array([np.inf]), np.zeros(1),
                stem_fill, "gate", np.zeros(1, dtype=np.int64), attrs=_attrs(meta),
            )  # fmt: skip
            head = Objects(
                "gate", "gate", "rect", np.array([sc]), np.array([0.5 * head_t]),
                np.array([0.5 * lh]), np.array([0.5 * head_t]), np.array([np.inf]),
                np.zeros(1), {gate_ph: 1.0}, "gate", np.zeros(1, dtype=np.int64),
                attrs=_attrs(meta),
            )  # fmt: skip
        attrs["gate_length_um"] = lg / _UM
    ohmics: list[Objects] = []
    if not along and d.bern(ls.hemt_ohmic_fraction):
        gap = d.logu(ls.hemt_ohmic_gap_um) * _UM
        wo = d.logu(ls.hemt_ohmic_um) * _UM
        stack = ls.mapping("hemt_ohmic_nm")
        total = sum(stack.values())
        fill = {k: v / total for k, v in stack.items() if v > 0.0}
        ohm_t = total * _NM
        ohm_up = max(ohm_t - pas_t, 0.0)
        s_o = sc + np.array([-1.0, 1.0]) * (gap + 0.5 * wo)
        meta_o = _attrs({"phase": max(fill, key=fill.get), "kind": "ohmic",
                         "length_um": wo / _UM, "height_nm": ohm_t / _NM})  # fmt: skip
        for h in (min(ohm_t, pas_t), ohm_up):  # in the passivation, and above it
            if h > 0.0:
                ohmics.append(Objects(
                    "ohmic", "contact", "rect", s_o.copy(), np.full(2, 0.5 * h),
                    np.full(2, 0.5 * wo), np.full(2, 0.5 * h), np.full(2, np.inf), np.zeros(2),
                    fill, "ohmic", np.arange(2), attrs=meta_o,
                ))  # fmt: skip
    if isinstance(stem, Lines):
        pas.lines, pas.kind = stem, "gate_level"
    elif stem is not None:
        pas.objects.append(stem)
    if ohmics:
        pas.objects.append(ohmics[0])
    metal_t = max(head_t, ohm_up)
    if metal_t > 0.0:  # the level of the gate head and the ohmics' tops, then encapsulation
        enc_ph = ls.hemt_encapsulation_phase
        level = _rough(Band("gate head level", "encapsulation", metal_t, {enc_ph: 1.0}), d,
                       *rough)  # fmt: skip
        if isinstance(head, Lines):
            level.lines = head
            if head_t < metal_t:  # a stripe holds the head's height only: scale its fill
                level.lines.fill = {gate_ph: head_t / metal_t}
        elif head is not None:
            head.z = head.z + (metal_t - head_t)  # standing on the passivation
            level.objects.append(head)
        if len(ohmics) > 1:
            ohmics[1].z = ohmics[1].z + (metal_t - ohm_up)
            level.objects.append(ohmics[1])
        enc = _rough(Band("encapsulation", "encapsulation",
                          d.logu(ls.hemt_encapsulation_nm) * _NM, {enc_ph: 1.0}), d, *rough)
        bands = [enc, level] + bands
    return bands, sub_phase, attrs


def _battery(ls: LayeredSpec, d: _Draw, geo: Geometry) -> tuple[list[Band], str, dict[str, Any]]:
    active = d.pick(ls.mapping("battery_active_weights"))
    epoxy = d.bern(ls.battery_epoxy_fraction)
    bf = d.lin(ls.battery_binder_fraction)
    cs = d.lin(ls.battery_carbon_share)
    matrix: Comp = {ls.battery_binder_phase: bf * (1.0 - cs), ls.battery_carbon_phase: bf * cs}
    if epoxy:
        matrix[ls.battery_fill_phase] = 1.0 - bf
    dm = d.logu(ls.battery_particle_um) * _UM
    collector = d.bern(ls.battery_collector_fraction)
    comp_t = d.lin(ls.battery_composite_ratio) * dm if collector else math.inf
    rough = (ls.battery_rough_nm, ls.battery_rough_corr_um)
    comp = _rough(Band("composite", "composite", comp_t, matrix, material="composite",
                       attrs={"active": active, "epoxy": int(epoxy)}), d, *rough)  # fmt: skip
    bands = [comp]
    sub = active
    if collector:
        foil = d.pick(ls.mapping("battery_collector_weights"))
        grains = _grains(ls, d, d.logu(ls.grain_metal_nm) * _NM, foil)
        bands.append(_rough(Band(f"{foil} collector", "collector",
                                 d.logu(ls.battery_collector_um) * _UM, {foil: 1.0}, roi=True,
                                 grains=grains), d, *rough))  # fmt: skip
        bands.append(Band("composite (far side)", "composite", math.inf, dict(matrix),
                          material="composite"))  # fmt: skip
        sub = foil
    # particles: sections of spheres (cut at a random height) on a jittered hexagonal
    # lattice, grown in a hashed order to touch but never overlap, their centres above the
    # foil (the foil cuts the spheres), the lattice spacing calibrated (up to six passes)
    # so that they hold the drawn solid share of the composite
    cv = d.lin(ls.battery_size_cv)
    phi = 1.0 - d.lin(ls.battery_porosity)
    jit = d.lin(ls.battery_jitter)
    site = d.stream()  # the lattice sites' own draws: keyed by site
    depth = min(comp_t, geo.depth)
    e_r2 = 0.25 * dm * dm * (1.0 + cv * cv)  # E[R^2] of the log-normal radii below
    spacing = math.sqrt((2.0 / 3.0) * math.pi * e_r2 / (phi * math.sqrt(3.0) / 2.0))
    for _ in range(6):
        s, z, r = _particles(site, spacing, dm, cv, jit, geo, comp_t)
        share = _solid_share(s, z, r, geo, depth)
        if abs(share / phi - 1.0) < 0.05:
            break
        spacing *= math.sqrt(min(max(share / phi, 0.5), 2.0))
    s, z, r = _particles(site, spacing, dm, cv, jit, geo, comp_t)
    n = s.size
    mono = d.bern(ls.mapping("battery_monolithic_weights").get(active, 0.0))
    primary = dm if mono else d.logu(ls.battery_primary_um) * _UM
    grains = _grains(ls, d, primary, active, mono)
    comp.objects.append(Objects(
        "particle", "particle", "ellipse", s, z, r.copy(), r.copy(), np.full(n, np.inf),
        np.zeros(n), {active: 1.0}, "particle", np.arange(n), ang=np.zeros(n),
        attrs=_attrs({"kind": "cathode", "phase": active, "monolithic": int(mono),
                      "primary_um": primary / _UM}), grains=grains,
    ))  # fmt: skip
    # inner pores (closed: vacuum) in particles
    area = math.pi * float(np.sum(r * r))
    por = d.lin(ls.battery_inner_porosity)
    if por > 0.0 and n:
        rp_lo, rp_hi = (0.5 * v * _NM for v in ls.battery_inner_pore_nm)
        mean_a = math.pi * rp_lo * rp_hi  # E[r^2] of log-uniform radii, about
        m = d.poisson(por * area / mean_a)
        host = np.minimum((d.arr(m) * n).astype(np.int64), n - 1)
        rp = log_uniform(d.arr(m), rp_lo, rp_hi)
        rr = np.sqrt(d.arr(m)) * np.maximum(r[host] - rp, 0.0)
        th = 2.0 * math.pi * d.arr(m)
        ok = rr + rp < r[host]
        host, rp, rr, th = host[ok], rp[ok], rr[ok], th[ok]
        m = host.size
        comp.objects.append(Objects(
            "inner_pore", "pore", "ellipse", s[host] + rr * np.cos(th), z[host] + rr * np.sin(th),
            rp, rp, math.pi * rp / 4.0, (2.0 * d.arr(m) - 1.0) * float(_ymax(geo, 0.0)), {},
            "inner_pore", np.arange(m), ang=np.zeros(m), parent=0, parent_slot=host,
            attrs=_attrs({"kind": "inner"}),
        ))  # fmt: skip
    # cracks (open to the infiltrated pores): along the primary grains' boundaries, or,
    # through a monolithic particle, straight across it
    rate = d.lin(ls.battery_crack_per_particle)
    if rate > 0.0 and n:
        cnt = poisson_counts(d.arr(n), rate)
        host = np.repeat(np.arange(n), cnt)
        fill = {ls.battery_fill_phase: 1.0} if epoxy else {}
        seg = _cracks(ls, d, host, s, z, r, primary, mono, grains)
        if seg is not None:
            cs_, cz_, hl, ang, wc, hidx, lab = seg
            m = cs_.size
            comp.objects.append(Objects(
                "crack", "pore", "strip", cs_, cz_, hl, 0.5 * wc, np.full(m, np.inf),
                np.zeros(m), fill, "crack", np.arange(m), ang=ang, parent=0,
                parent_slot=host[hidx], attrs=_attrs({"kind": "crack"}), label_slot=lab,
            ))  # fmt: skip
    share = _solid_share(s, z, r, geo, depth)
    attrs = {"active": active, "epoxy": int(epoxy), "particle_um": dm / _UM,
             "porosity": 1.0 - phi, "particle_share": share, "monolithic": int(mono),
             "primary_um": primary / _UM}  # fmt: skip
    return bands, sub, attrs


def _cracks(
    ls: LayeredSpec, d: _Draw, host: np.ndarray, s: np.ndarray, z: np.ndarray, r: np.ndarray,
    primary: float, mono: bool, grains: Grains | None,
) -> tuple[np.ndarray, ...] | None:  # fmt: skip
    """The segments of the cracks in particles ``host`` (one crack per entry): (s, z,
    half length, angle, width, crack index, label) per segment. Along the primary grains'
    boundaries (a walk on the tessellation of the grains' seeds, so the cracks are
    intergranular), or straight across a monolithic particle."""
    m = host.size
    if m == 0:
        return None
    length = r[host] * 2.0 * log_uniform(d.arr(m), *ls.battery_crack_length_fraction)
    wc = log_uniform(d.arr(m), *ls.battery_crack_nm) * _NM
    th = math.pi * d.arr(m)
    start = d.arr(2 * m).reshape(m, 2)
    out: list[tuple[float, float, float, float, float, int]] = []
    if mono or grains is None:
        for k in range(m):
            h = host[k]
            off = (2.0 * start[k, 0] - 1.0) * ls.battery_crack_offset_fraction * r[h]
            half = min(0.5 * length[k], math.sqrt(max(r[h] ** 2 - off * off, 0.0)))
            c, sn = math.cos(th[k]), math.sin(th[k])
            out.append((s[h] - off * sn, z[h] + off * c, half, th[k], wc[k], k))
    else:
        tess = _Tessellation(grains.key, primary)
        persistence = d.lin(ls.battery_crack_persistence)
        for k in range(m):
            h = host[k]
            centre = np.array([s[h], z[h]])
            # a start uniform in the inner disc
            rad = math.sqrt(start[k, 0]) * ls.battery_crack_offset_fraction * r[h]
            ang0 = 2.0 * math.pi * start[k, 1]
            p0 = centre + rad * np.array([math.cos(ang0), math.sin(ang0)])
            v0 = tess.nearest_vertex(p0)
            heading = np.array([math.cos(th[k]), math.sin(th[k])])
            steps = int(min(4.0 * length[k] / primary + 8.0, 400.0))
            fwd = tess.walk(v0, heading, 0.5 * length[k], centre, r[h], persistence,
                            d.arr(3 * steps).reshape(steps, 3))  # fmt: skip
            back = tess.walk(v0, -heading, 0.5 * length[k], centre, r[h], persistence,
                             d.arr(3 * steps).reshape(steps, 3))  # fmt: skip
            path = back[::-1] + [tess.position(v0)] + fwd
            for p, q in itertools.pairwise(path):
                dv = q - p
                half = 0.5 * math.hypot(dv[0], dv[1])
                if half > 0.0:
                    mid = 0.5 * (p + q)
                    out.append((mid[0], mid[1], half, math.atan2(dv[1], dv[0]), wc[k], k))
    if not out:
        return None
    arr = np.array(out)
    idx = arr[:, 5].astype(np.int64)
    return arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], idx, idx.copy()


def _particles(
    site: int, spacing: float, dm: float, cv: float, jit: float, geo: Geometry, comp_t: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(s, z, r) of the particle sections over the slab (see ``_battery``)."""
    s_a, s_b = geo.s0 - spacing, geo.s1 + spacing
    z_b = min(comp_t, geo.depth) + spacing
    dz = 0.5 * math.sqrt(3.0) * spacing
    ii, jj = np.meshgrid(np.arange(-1, math.ceil(z_b / dz) + 1),
                         np.arange(math.floor(s_a / spacing) - 1, math.ceil(s_b / spacing) + 2),
                         indexing="ij")  # fmt: skip
    ii, jj = ii.ravel(), jj.ravel()
    u = uniform_cols(hash_ints(site, ii, jj), 6)
    s = (jj + 0.5 * (ii % 2) + (2.0 * u[:, 0] - 1.0) * jit) * spacing
    z = (ii + (2.0 * u[:, 1] - 1.0) * jit) * dz
    sig = math.sqrt(math.log1p(cv * cv))
    gauss = np.sqrt(-2.0 * np.log(u[:, 2])) * np.cos(2.0 * math.pi * u[:, 3])
    r = 0.5 * dm * np.exp(sig * gauss - 0.5 * sig * sig) * np.sqrt(1.0 - u[:, 4] ** 2)
    if math.isfinite(comp_t):
        r = np.where(z < comp_t, r, 0.0)  # centres above the foil, which cuts the spheres
    # grown in a hashed order, each at most touching those placed before it: only lattice
    # neighbours within reach can touch (a grid of the lattice's own indices)
    i0, j0 = int(ii.min()), int(jj.min())
    grid = np.full((int(ii.max()) - i0 + 1, int(jj.max()) - j0 + 1), -1, dtype=np.int64)
    grid[ii - i0, jj - j0] = np.arange(ii.size)
    reach = math.ceil((2.0 * float(r.max(initial=0.0)) + 2.0 * jit * spacing) / dz) + 1
    di, dj = np.meshgrid(np.arange(-reach, reach + 1), np.arange(-reach - 1, reach + 2),
                         indexing="ij")  # fmt: skip
    di, dj = di.ravel(), dj.ravel()
    placed = np.zeros(r.size, dtype=bool)
    for k in np.argsort(u[:, 5], kind="stable"):
        if r[k] <= 0.0:
            continue
        ni, nj = ii[k] - i0 + di, jj[k] - j0 + dj
        ok = (ni >= 0) & (ni < grid.shape[0]) & (nj >= 0) & (nj < grid.shape[1])
        nb = grid[ni[ok], nj[ok]]
        nb = nb[placed[nb]]
        if nb.size:
            gap = np.hypot(s[nb] - s[k], z[nb] - z[k]) - r[nb]
            r[k] = min(r[k], max(float(gap.min()), 0.0))
        placed[k] = True
    keep = (r > 0.02 * dm) & (z - r < min(comp_t, geo.depth)) & (s + r > s_a) & (s - r < s_b)
    return s[keep], z[keep], r[keep]


def _solid_share(s: np.ndarray, z: np.ndarray, r: np.ndarray, geo: Geometry,
                 depth: float) -> float:  # fmt: skip
    """The particles' share of the slab's composite, on a 48 x 48 sampling."""
    n = 48
    gs = geo.s0 + (np.arange(n) + 0.5) / n * (geo.s1 - geo.s0)
    gz = (np.arange(n) + 0.5) / n * depth
    hit = np.zeros((n, n), dtype=bool)
    ds, dz = (geo.s1 - geo.s0) / n, depth / n
    for k in range(s.size):  # each particle marks the samples in its box
        a0 = max(int((s[k] - r[k] - geo.s0) / ds), 0)
        a1 = min(int((s[k] + r[k] - geo.s0) / ds) + 1, n)
        b0 = max(int((z[k] - r[k]) / dz), 0)
        b1 = min(int((z[k] + r[k]) / dz) + 1, n)
        if a1 > a0 and b1 > b0:
            hit[b0:b1, a0:a1] |= ((gs[None, a0:a1] - s[k]) ** 2
                                  + (gz[b0:b1, None] - z[k]) ** 2 < r[k] ** 2)  # fmt: skip
    return float(hit.mean())


def _perovskite(
    ls: LayeredSpec, d: _Draw, geo: Geometry
) -> tuple[list[Band], str, dict[str, Any]]:
    """An n-i-p cell (module docstring). Interfaces, each a band's top: electrode / HTL and
    HTL / absorber nearly flat (``pv_absorber_rough_nm``: the absorber smooths the TCO's
    texture), absorber / mesoporous and mesoporous / compact ETL conformal to the TCO's
    rough (faceted) top (``pv_conformal_*``), the rest flat. The ROIs: the absorber / HTL
    interface and the absorber's buried interface (with its voids)."""
    corr = ls.pv_rough_corr_um
    smooth = ls.pv_absorber_rough_nm
    el, htl_ph, ab = ls.pv_electrode_phase, ls.pv_htl_phase, ls.pv_absorber_phase
    etl, tco = ls.pv_etl_phase, ls.pv_tco_phase
    au = Band("electrode", "electrode", d.logu(ls.pv_au_nm) * _NM, {el: 1.0},
              grains=_grains(ls, d, d.logu(ls.grain_metal_nm) * _NM, el))  # fmt: skip
    htl = _rough(Band("hole transport layer", "htl", d.logu(ls.pv_htl_nm) * _NM,
                      {htl_ph: 1.0}), d, smooth, corr)  # fmt: skip
    absorber = _rough(Band("absorber", "absorber", d.logu(ls.pv_absorber_nm) * _NM,
                           {ab: 1.0}, roi=True,
                           grains=_grains(ls, d, d.logu(ls.grain_oxide_nm) * _NM, ab)),
                      d, smooth, corr)  # fmt: skip
    bands = [au, htl, absorber]
    if d.bern(ls.pv_mesoporous_fraction):
        f = d.lin(ls.pv_mesoporous_tio2)
        bands.append(Band("mesoporous ETL", "mesoporous", d.logu(ls.pv_mesoporous_nm) * _NM,
                          {etl: f, ab: 1.0 - f}, nominal=etl, material=f"mesoporous {etl} + {ab}",
                          attrs={"etl_fraction": f}))  # fmt: skip
    bands.append(Band("compact ETL", "compact", d.logu(ls.pv_compact_nm) * _NM, {etl: 1.0},
                      grains=_grains(ls, d, d.logu(ls.grain_oxide_nm) * _NM, etl)))  # fmt: skip
    bands[3].roi = True  # the absorber's buried interface
    conformal = d.bern(ls.pv_conformal_fraction)
    for b in bands[3:]:
        if conformal:
            b.conformal = d.lin(ls.pv_conformal_ratio)
        else:
            _rough(b, d, ls.pv_fto_rough_nm, ls.pv_fto_rough_corr_um)
    tco_band = Band("TCO", "tco", d.logu(ls.pv_fto_nm) * _NM, {tco: 1.0},
                    facet=d.bern(ls.pv_fto_facet_fraction),
                    grains=_grains(ls, d, d.logu(ls.grain_oxide_nm) * _NM, tco))  # fmt: skip
    bands.append(_rough(tco_band, d, ls.pv_fto_rough_nm, ls.pv_fto_rough_corr_um))
    if d.bern(ls.pv_underlayer_fraction):
        bands.append(Band("SnO2 underlayer", "underlayer", d.logu(ls.pv_sno2_nm) * _NM,
                          {ls.pv_sno2_phase: 1.0}, material="SnO2"))  # fmt: skip
        bands.append(Band("SiO2 underlayer", "underlayer", d.logu(ls.pv_sio2_nm) * _NM,
                          {ls.pv_sio2_phase: 1.0}))  # fmt: skip
    bands.append(Band("glass", "substrate", math.inf, {ls.pv_substrate_phase: 1.0}))
    # voids at the absorber's buried interface (its bottom, following its waviness):
    # flattened pockets
    a, b = _span(geo)
    n = d.poisson(d.lin(ls.pv_void_per_um) * (b - a) / _UM)
    if n:
        w = log_uniform(d.arr(n), *ls.pv_void_nm) * _NM
        lo, hi = ls.pv_void_aspect
        h = w * (lo + d.arr(n) * (hi - lo))
        chord = math.pi * w / 8.0
        absorber.objects.append(Objects(
            "void", "pore", "ellipse", a + d.arr(n) * (b - a), absorber.thick - 0.5 * h,
            0.5 * w, 0.5 * h, chord, (2.0 * d.arr(n) - 1.0) * _ymax(geo, chord), {}, "void",
            np.arange(n), ang=np.zeros(n), attrs=_attrs({"kind": "buried_void"}),
            follow_bottom=True,
        ))  # fmt: skip
    return bands, ls.pv_substrate_phase, {"conformal": int(conformal)}


def _custom(ls: LayeredSpec, d: _Draw, geo: Geometry) -> tuple[list[Band], str, dict[str, Any]]:
    """A stack of one's own (``custom_layers`` on ``custom_substrate``)."""
    bands = []
    for k, layer in enumerate(ls.custom_layers):
        e = dict(layer)
        ph = e["phase"]
        b = Band(f"{ph} {k + 1}", "film", d.logu(e["nm"]) * _NM, {ph: float(e.get("fill", 1.0))},
                 crystal=band_crystal(ph) if e.get("crystalline", False) else None,
                 conformal=float(e.get("conformal", 0.0)), roi=bool(e.get("roi", False)))
        if "rough_nm" in e:
            _rough(b, d, e["rough_nm"], e.get("rough_corr_um", ls.custom_rough_corr_um))
        bands.append(b)
    bands.append(Band("substrate", "substrate", math.inf, {ls.custom_substrate: 1.0},
                      crystal=band_crystal(ls.custom_substrate)))  # fmt: skip
    return bands, ls.custom_substrate, {"layers_drawn": len(ls.custom_layers)}


_BUILDERS: dict[str, Callable[[LayeredSpec, _Draw, Geometry],
                              tuple[list[Band], str, dict[str, Any]]]] = {
    "cmos_device": _cmos,
    "oxide_film": _oxide,
    "gan_hemt": _hemt,
    "battery_cathode": _battery,
    "perovskite_cell": _perovskite,
    "custom": _custom,
}  # fmt: skip


__all__ = [
    "ARCHETYPES",
    "Band",
    "Geometry",
    "Grains",
    "LayeredSpec",
    "Lines",
    "Objects",
    "Rough",
    "Stack",
    "band_crystal",
    "crystal_axes",
    "displacement",
    "draw_stack",
    "epitaxial_orientation",
    "grain_seeds",
    "key_problem",
    "plate_crystal",
    "possible_phases",
]
