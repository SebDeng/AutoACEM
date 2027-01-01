"""Labels: the instance table, maps derived from it, and visibility at the view's dose.

Training a model to find what the dose makes invisible teaches it to
hallucinate, so every instance carries, per channel, whether it is VISIBLE in
this view: whether an observer could tell it from the background around it IN
THIS FRAME, with the detector's own noise. Absolute levels are not observable
(the model input is normalised per frame), so an instance is judged only against
an in-frame reference, and one with none (a film that fills the view, a support
whose every neighbour is a bar) is neither visible nor invisible: it is ignored.

The score is a two-sample matched filter. With the instance's template t_i
(its weights, times a known per-pixel scale such as the TEM illumination), its
contrast beta (the projection of lambda_i - R s_i on t_i, R the reference level
per unit scale read on the ring of background around it) and the noise variance
var_i = F lambda_i + sigma_e^2 of the recording,

  SNR^2 = beta^2 S2 / (1 + U^2 V / (N S2)),   S2 = sum t^2 / var,  U = sum t s / var,

where N is the number of reference pixels and V their mean var / s^2: the first
term is the instance's own information, the second the noise of estimating the
background from N pixels (a symmetric fold, whose template sums to zero, needs
no reference at all). ``visible`` is 1 for SNR >= hi, 0 for SNR < lo, -1
(ignore: neither a positive nor a negative in training) in between and when
there is no reference (SNR NaN); lo/hi come from the preset (defaults 3 and 5).

API:

- ``VOCABULARY``: tuple of class names, versioned (``VOCABULARY_VERSION``):
  vacuum, grid_bar, square, support_aC, support_SiNx, support_broken, hole,
  film_1L, film_2L, film_few, flake_multi, fold, scroll, curled_edge, wrinkle,
  tear, pmma, bubble, particle, contamination, lamella, thin_window, carrier,
  post, label_mark, pt_cap, weld, redeposition (version 3 appended the last six
  for the lift-out half grid; indices 0-21 are those of version 2), aggregate,
  agglomerate, coffee_ring, residue, salt_crystal, dust, island (version 4, the
  particles-on-film world; indices 0-27 are those of version 3).
- MEMS-chip world (not in this package): version 5 appended chip_frame, membrane,
  window, heater, electrode, lead, viewing_hole, flake, crack (indices 0-34 are those
  of version 4; its residue is version 4's class, shared with the particles world);
  chip_frame, membrane, window, viewing_hole, heater, electrode and lead are also
  ``SUBSTRATE_CLASSES``.
- Layered lamellae (``worlds/layer_stacks.py``, ``worlds/lamella_layers.py``): version 6
  appended layer, interface, metal_line, via, gate, pore, contact (indices 0-43 are
  those of version 5); none is substrate.
- Thinned disc (not in this package): version 7 appended disc, perforation,
  thin_area, grain, twin, precipitate, etch_pit (indices 0-50 are those of version 6;
  its crack is version 5's class, shared with the MEMS-chip world); disc and thin_area
  are also ``SUBSTRATE_CLASSES``, perforation and crack ``ABSENCE_CLASSES``.
- Films on chips and TMD morphologies (``worlds/films_on_grid.py``, ``worlds/_tmd.py``):
  version 8 appended domain (a CVD grain) and heterostack (a second film's phase over
  the first) (indices 0-57 are those of version 7); neither is substrate.
- Particles-on-film presets (``worlds/_burns.py``): version 9 appended burn_crater
  (laser or beam burns; indices 0-59 are those of version 8); not substrate.
- Ultramicrotomed sections (not in this package): version 10 appended
  slot, support_formvar, ribbon, section, chatter, knife_mark, pull_out, debris and
  roi (indices 0-60 are those of version 9; its domain is version 8's class, shared
  with the films world); slot, support_formvar, ribbon and section are also
  ``SUBSTRATE_CLASSES``.
- Grid catalogue (``worlds/_grids.py``, the films world's ``catalogue`` carrier):
  version 11 appended finder_mark and orientation_mark (indices 0-69 are those of
  version 10; its slot is version 10's class, shared with the microtome sections'
  slot grids); both are also ``SUBSTRATE_CLASSES``.
- Support-film products (``worlds/_supports.py``, the films world's ``support_film``):
  version 12 appended support_Au, support_metal, support_oxide, support_graphene and
  support_GO (indices 0-71 are those of version 11); all are also
  ``SUBSTRATE_CLASSES``.
- Lift-out templates (``worlds/_liftout.py``, the half grid's ``liftout.*``): version 13
  appended post_label and fiducial (indices 0-76 are those of version 12; its electrode
  and lead are version 5's classes, shared with the MEMS chips' and split as theirs are:
  a strip's part on the lift-out chip's membrane is the electrode, its run over the frame
  and its pad the lead); post_label and fiducial are also
  ``SUBSTRATE_CLASSES``, cut into the carrier as a label_mark is.
- Window-layout templates (the MEMS-chip world's, not in this package,
  ``layout_template``): version 14 appended index_mark (an index or alignment mark on a
  window grid's membrane; indices 0-78 are those of version 13), also a
  ``SUBSTRATE_CLASSES`` class.
- Finder carriers (``finder.py``, 2026-10-15): no new class. A ``finder_mark`` may be an
  index glyph drawn as holes (the NH050D2's letters and numerals): the union of its dot
  ``hole`` instances and their sibling, so while the holes are labelled one by one they win
  its pixels in the maps (the smaller area wins at equal depth) and at low magnification it
  paints them; a mesh finder's code may be one ``finder_mark`` per character.
  ``render.render_view`` writes what the view shows of the glyph on it.
- ``instance_visibility(instances, expected_blurred, variance_e, grid, channel,
  lo=3.0, hi=5.0, *, expected_sharp, blur_px, scale, transmit, post_blur_px,
  fast_axis_lag1, readout_var_e, clip_e, imap, simap)`` -> None (the keywords
  optional: ``Channel``'s fields); writes ``attrs["snr_<channel>"]`` and
  ``attrs["visible_<channel>"]``. ``visibility(..., own_contrast=...)`` takes, per
  instance id, the contrast an instance causes itself (``imaging.instance_contrast``).
- ``instance_map(instances, grid, min_line_px=1)`` -> int32 (ny, nx): each pixel
  the id of the deepest instance covering at least half of it; lines (weights
  that are mass shares or band coverage) claim the pixels they touch.
- ``semantic_map(instances, grid)`` -> uint8 class index per pixel (VOCABULARY).
- ``instance_table(instances)`` -> list of plain dicts (id, parent_id, cls,
  attrs, n_pixels), JSON-serialisable (a NaN SNR becomes null).

Also: ``CLASS_INDEX`` (class name -> index), ``is_line(instance)``,
``Channel`` and ``visibility(instances, grid, channels, lo, hi)`` (every channel
of a view in one pass, sharing the per-instance geometry), and the SUBSTRATE
layer: ``SUBSTRATE_CLASSES`` (grid_bar, square, support_aC, support_SiNx,
support_broken, hole, thin_window, lamella, carrier, post, label_mark; chip_frame,
membrane, window, viewing_hole, heater, electrode and lead from version 5; disc and
thin_area from version 7; slot, support_formvar, ribbon and section from version 10;
finder_mark and orientation_mark from version 11; support_Au, support_metal,
support_oxide, support_graphene and support_GO from version 12; post_label and fiducial
from version 13; index_mark from version 14) and
``substrate_map(instances, grid)``, the class map of those alone. The film lies over the holes and the support, so in
``semantic_map`` it claims them (deepest wins); ``substrate_map`` says what is
under it, and suspended film is ``semantic_map`` in a film class where
``substrate_map`` is ``hole``. ``instance_map(..., classes=...)`` paints only
the named classes.

How the formula above is evaluated, and why:

- **Which instances are lines.** An instance is a line when its ``attrs`` hold
  ``line_mass_layer_nm``, ``line == 1`` or ``geometry == "line"``; its
  ``weights`` are then mass shares or band coverage, and every pixel they reach
  is the line's, however little.
- **Signed weights.** Weights may be negative where an instance REMOVES
  material: a fold's vacated strip is -1 beside its doubled strip at +1. The
  template and the projection use the sign (so the two strips are one contrast
  pattern, not two that cancel); which pixels an instance claims, its ring and
  its own share use the magnitude.
- **Depth and paint order.** Depth follows ``parent_id`` (0 or an id not in the
  list is the root): deeper means more specific (grid > square > support > film
  > feature). At equal depth the instance with the smaller area (sum of
  |weights|) wins a pixel, so a particle is not painted over by the wrinkle or
  contamination mark it sits on; equal areas go to the later instance.
- **The instance's own pixels.** The sums run over the pixels the instance
  touches minus those its descendants claim in the instance map (a film region
  is not made visible by the gold particle sitting on it), as long as those
  hold at least half its weight (``OWN_SHARE``); an instance mostly made of its
  children (a square tiled by its support regions) uses all its pixels, since
  what fills it is what it looks like.
- **The template is the instance's own contrast, not every deviation inside
  it.** The per-pixel contrast is projected onto the template: beta = sum t
  (lambda - R s) / sum t^2. Texture would otherwise count as signal: a
  100 000-pixel film region on carbon with 5 % thickness texture at 100 e/px
  would score SNR ~160 with no contrast of its own.
- **Background by substrate.** A film or a feature over a holey support has two
  backgrounds, the holes and the support between them, and its ring samples
  them in other proportions than the instance does; one reference would read
  the hole fraction as the film's contrast. So a non-substrate instance's own
  and ring pixels are grouped by the SUBSTRATE class under them
  (``substrate_map``), each group is scored against its own reference, and the
  groups add in quadrature; a group with no reference pixels contributes
  nothing. Substrate instances (holes, supports, squares) are one group: their
  background IS another substrate.
- **Scale.** ``Channel.scale`` is a known multiplicative factor of the signal
  per pixel (the TEM illumination profile: an instance half outside the beam has
  no contrast in its dark half). The reference is read per unit scale and the
  template is the weights times the scale; pixels at scale 0 carry nothing and
  cannot be reference, and an instance entirely at scale 0 is invisible (SNR 0),
  not unknown. Without it the scale is 1.
- **Opaque pixels.** A film or a feature lies on the open part of its pixels (its
  weights already carry the open share), and the signal of a partly opaque pixel
  (a bar's or a frame's edge) is its open share times that of the open part. Given
  ``Channel.transmit`` (the open share, 1 - opaque), the reference of an instance
  that is not substrate is read per unit open share, on ring pixels at least
  ``MIN_REF_TRANSMIT`` open, and its background in its own pixels is that level
  times their open share: a few-pixel line across a bar's edge is no longer scored
  against a ring of bar (0) and film levels. Substrate instances (the bars among
  them) are scored as before.
- **Blur.** Given the sharp expectation and the blur (``Channel.expected_sharp``,
  ``Channel.blur_px``), the contrast is read on the sharp image, and the share of
  the template's matched-filter energy that survives the blur (sum (Bt)^2 / var
  over sum t^2 / var, B the Gaussian of ``detectors.gaussian_blur``, mirrored
  edges) multiplies the score; without them the contrast is read on
  ``expected_blurred``. Only blur that acts BEFORE the noise belongs here (the
  STEM probe). ``variance_e`` is the per-pixel noise of the recording in
  electrons, its counting noise taken before the filters that act after it
  (``detectors.noise_variance_e``).
- **Filters after the noise.** The STEM fast-axis filter and the TEM camera
  PSF act AFTER the counting noise but BEFORE the white read and quantisation
  noise (``Channel.post_blur_px``, ``fast_axis_lag1``, ``readout_var_e``). Were
  there no readout noise they would be invertible (they act on signal and
  noise alike, and a model sees through a known blur of the recording); with
  it, the frequencies where |H|^2 F lambda falls below sigma^2 are lost. So the
  score is multiplied by the share of the template's information they leave,
  sum |T|^2 g / sum |T|^2 with g = |H|^2 / (a |H|^2 + 1 - a) and a the
  counting noise's share of the instance's noise (the ideal observer of
  counting noise -> filter -> readout noise for a noise level uniform over the
  template; T the template after the blur before the noise): 1 with no readout
  noise, the blur share sum (H t)^2 / sum t^2 with no counting noise. It is
  computed on the template zero-padded, so where the view's edge cuts a
  template (the recording mirrors there, or starts a line at steady state) it
  is within a few per cent; a uniform template keeps 1 only when the view's
  edges stop the filter on every side it reaches (the whole view under the
  PSF, whole lines under the fast axis). Taken as
  invertible, the PSF over-stated the SNR of features
  under its size up to ~2.6x on TEM views (112 of 1799 TEM
  positives over 17 views were not visible to the ideal observer; now 20, the
  rest from noise levels that vary inside the PSF: the shot noise of a bright
  surround that the PSF spreads into a small dark feature is not modelled).
- **Readout range.** The recording clips at its range's ends (0 counts and
  full scale; ``Channel.clip_e`` in electrons). Where the recording's
  expectation (``expected_blurred`` through the filters after the noise)
  lies beyond the range, a pixel records the range's end, and an instance's
  contrast is what the recording keeps: its own level against its
  background's, each as the recording has it (the label's level plus what the
  blurs add at that pixel, the same for both) and clipped to the range. An
  instance white on white
  (a hole on a saturated film) has no contrast and is not visible; a dark
  particle on a saturated film is seen by the part of its contrast below full
  scale. The noise stays the counting and readout noise at the view's dose.
  Groups the range does not touch are scored as before, bit for bit.
  Frames exposed past full scale on purpose (the presets'
  ``exposure_off`` and ``contrast_off`` draws) labelled up to 1933 of 2020
  positives white on white.
- **Reference.** The ring is the instance's touched pixels dilated by 3 px
  (Chebyshev), minus those pixels, kept where the instance map says the parent
  or one of its descendants (siblings included: a hole's background is the
  support film beside it) claims the pixel, but not the instance's own
  descendants (the ring of a film along a torn edge would otherwise be the
  scroll rolled from that film) unless they are absences (``ABSENCE_CLASSES``:
  a tear is where the film is not, its background). A substrate instance's
  ring is read on the substrate map instead (a support's background is the
  holes in it, which the film over them claims in the instance map), its own
  descendants included (the substrate tree is containment: the grid bars'
  background is the squares they hold). What stands free in vacuum
  (``VACUUM_REFERENCE_CLASSES``: a post, a lamella cantilevered off it) is
  judged against the vacuum beside it: its ring keeps only the pixels with no
  substrate under them (vacuum, and whatever thin debris hangs in it). A class in ``REFERENCE_VIA`` takes the ring of its nearest
  ancestor of the named class: a lamella's thinned window is judged against the
  vacuum beside the lamella (does it read as thin material or as a hole?) AND
  against the frame round it (is it a window at all?), and keeps the lower of the
  two scores, or the one that has a reference when only one does (a window
  that fills the view is still judged against its frame); a Pt cap is an
  ordinary feature judged against the lamella. With fewer than 8 such pixels the
  ring widens to 12 px, and with fewer still there is no reference (SNR NaN,
  verdict -1). Root instances use the ring unrestricted. The level R is the
  median, on the sharp expectation when given, of at most 64 evenly spaced ring
  pixels per group (``RING_SAMPLES``: a noise-free level, not a statistic); N
  and V count every ring pixel of the group. The observer is assumed to compare
  an instance with the background immediately around it, so a large faint
  object is limited by its ring, not by its whole area.
- **Own contrast.** A thin deposit on a structured background (a weld pad, Cu
  redeposition or a scan mark on a lamella, where cap, frame and window differ by
  far more than the deposit adds) would be credited with its ring's structure: a
  scan mark of 0.001 nm of hydrocarbon straddling a cap's edge scored SNR 14-158.
  For an instance with ``own_contrast`` (the expected electrons it adds on each
  of its pixels, ``imaging.instance_contrast``) the contrast is that, projected
  on its template per substrate group (beta = sum t delta / sum t^2), and the
  ring only adds the noise of the observer's background estimate (it needs
  none to exist: the score is never NaN).
- Ids must fit the int32 instance map (worlds hash ids to 31 bits).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from typing import Any, NamedTuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .detectors import fast_axis_filter, gaussian_blur
from .types import Grid, Instance

#: 2: visibility is a two-sample score grouped by substrate with an ignore verdict where
#: no in-frame reference exists, weights may be signed, and the substrate map exists.
#: 3: the lift-out half grid's classes appended (carrier ... redeposition); lamella, post,
#: carrier and label_mark are substrate; posts and lamellae are judged against vacuum.
#: 4: the particles-on-film world's classes appended (aggregate ... island), none substrate.
#: 5: the MEMS-chip world's classes appended (chip_frame ... crack; its residue is version
#: 4's); chip_frame, membrane, window, viewing_hole, heater, electrode and lead are substrate.
#: 6: layered lamellae (feature "layered lamellae", 2026-10-15): layer, interface,
#: metal_line, via, gate, pore and contact appended (indices 0-43 are those of version 5).
#: 7: the thinned disc's classes appended (disc ... etch_pit; its crack is version 5's);
#: disc and thin_area are substrate, a thin area is judged against the vacuum beside its
#: disc and against the thicker disc round it (the lower score), perforations and cracks
#: (the MEMS world's too) are absences.
#: 8: the films world's TMD morphologies appended (domain, heterostack; films on chips).
#: 9: burn_crater appended (particles-on-film presets: laser or beam burns), not substrate.
#: 10: the ultramicrotomed sections' classes appended (slot ... roi; microtome_sections;
#: its domain is version 8's); slot, support_formvar, ribbon and section are substrate.
#: 11: the grid catalogue's classes appended (finder_mark, orientation_mark: catalogue
#: grids' letters, numbers and symbols, their orientation and centre marks; its slot, the
#: openings of slot, aperture and hole grids, is version 10's); both are substrate.
#: 12: the support-film products' classes appended (support_Au ... support_GO: gold and
#: other metal, oxide, graphene and graphene-oxide supports), all substrate.
#: 13: the lift-out templates' classes appended (post_label, fiducial; its electrode and
#: lead are version 5's, substrate); both are substrate, cut into the carrier as a
#: label_mark is.
#: 14: index_mark appended (window-layout templates: index and alignment marks on a
#: window grid's membrane), substrate as well.
VOCABULARY_VERSION = 14

#: Class names, in index order. Changing it is a new VOCABULARY_VERSION.
VOCABULARY: tuple[str, ...] = (
    "vacuum",
    "grid_bar",
    "square",
    "support_aC",
    "support_SiNx",
    "support_broken",
    "hole",
    "film_1L",
    "film_2L",
    "film_few",
    "flake_multi",
    "fold",
    "scroll",
    "curled_edge",
    "wrinkle",
    "tear",
    "pmma",
    "bubble",
    "particle",
    "contamination",
    "lamella",
    "thin_window",
    "carrier",
    "post",
    "label_mark",
    "pt_cap",
    "weld",
    "redeposition",
    # particles_on_film world (version 4)
    "aggregate",
    "agglomerate",
    "coffee_ring",
    "residue",
    "salt_crystal",
    "dust",
    "island",
    # --- MEMS-chip world (version 5; its residue is version 4's) ---
    "chip_frame",
    "membrane",
    "window",
    "heater",
    "electrode",
    "lead",
    "viewing_hole",
    "flake",
    "crack",
    # BEGIN feature "layered lamellae" (version 6): lamella > window > layer > feature
    "layer",
    "interface",
    "metal_line",
    "via",
    "gate",
    "pore",
    "contact",
    # END feature "layered lamellae"
    # --- thinned_disc (VOCABULARY_VERSION 7): the self-supporting thinned disc; its crack
    # is version 5's ---
    "disc",
    "perforation",
    "thin_area",
    "grain",
    "twin",
    "precipitate",
    "etch_pit",
    # --- end thinned_disc ---
    # --- films on chips and TMD morphologies (version 8) ---
    "domain",
    "heterostack",
    # particles_on_film presets (version 9)
    "burn_crater",
    # --- microtome_sections (version 10; its domain is version 8's) ---
    "slot",
    "support_formvar",
    "ribbon",
    "section",
    "chatter",
    "knife_mark",
    "pull_out",
    "debris",
    "roi",
    # --- end microtome_sections ---
    # --- grid catalogue (version 11; its slot is version 10's) ---
    "finder_mark",
    "orientation_mark",
    # --- end grid catalogue ---
    # --- support-film products (version 12): supports other than a-C and SiNx ---
    "support_Au",  # gold and gold-alloy foils and films (UltrAuFoil, HexAuFoil, Au-flat)
    "support_metal",  # other metal films (Pt, Pd; attrs["phase"] says which)
    "support_oxide",  # oxide films (holey SiO2, TiOx; attrs["phase"] says which)
    "support_graphene",  # a graphene support layer over another support
    "support_GO",  # a graphene-oxide support layer over another support
    # --- end support-film products ---
    # --- lift-out templates (version 13; its electrode and lead are version 5's) ---
    "post_label",
    "fiducial",
    # --- end lift-out templates ---
    # --- window-layout templates (version 14) ---
    "index_mark",
)

CLASS_INDEX: dict[str, int] = {name: i for i, name in enumerate(VOCABULARY)}

#: The classes of the substrate layer: what a specimen lies on (see ``substrate_map``).
SUBSTRATE_CLASSES: tuple[str, ...] = (
    "grid_bar",
    "square",
    "support_aC",
    "support_SiNx",
    "support_broken",
    "hole",
    "thin_window",
    "lamella",
    "carrier",
    "post",
    "label_mark",
    # --- MEMS-chip world (version 5) ---
    "chip_frame",
    "membrane",
    "window",
    "viewing_hole",
    "heater",
    "electrode",
    "lead",
    # --- thinned_disc (VOCABULARY_VERSION 7) ---
    "disc",
    "thin_area",
    # --- end thinned_disc ---
    # --- microtome_sections (version 10) ---
    "slot",
    "support_formvar",
    "ribbon",
    "section",
    # --- end microtome_sections ---
    # --- grid catalogue (version 11; slot is above) ---
    "finder_mark",
    "orientation_mark",
    # --- end grid catalogue ---
    # --- support-film products (version 12) ---
    "support_Au",
    "support_metal",
    "support_oxide",
    "support_graphene",
    "support_GO",
    # --- end support-film products ---
    # --- lift-out templates (version 13): cut into the carrier, as a label_mark is ---
    "post_label",
    "fiducial",
    # --- end lift-out templates ---
    # --- window-layout templates (version 14) ---
    "index_mark",
)
#: Substrate class -> compact code 1..K (0: no substrate under the pixel).
_SUB_CODE: dict[str, int] = {c: k + 1 for k, c in enumerate(SUBSTRATE_CLASSES)}
_N_CODES = len(SUBSTRATE_CLASSES) + 1
#: Classes that REMOVE their parent's material: background, not part, for its reference.
ABSENCE_CLASSES: frozenset[str] = frozenset({"tear"})
#: Classes that stand free in vacuum (a post, a lamella cantilevered off it): their ring
#: keeps only the pixels with no substrate under them, whatever their parent.
VACUUM_REFERENCE_CLASSES: frozenset[str] = frozenset({"post", "lamella"})
#: Class -> the class of the ancestor whose ring it is judged against as well as its own,
#: the lower score kept (a thinned window: the vacuum beside its lamella, and its frame).
REFERENCE_VIA: dict[str, str] = {"thin_window": "lamella"}

# --- thinned_disc (VOCABULARY_VERSION 7): a perforation and a crack are where the disc is
# not (background for their ancestors); a disc is judged against the vacuum beside it, and
# its thin area like a lamella's thinned window: against that vacuum (does it read as
# material at all?) and against the thicker disc round it (is it thinner?), the lower
# score kept ---
ABSENCE_CLASSES = ABSENCE_CLASSES | {"perforation", "crack"}
VACUUM_REFERENCE_CLASSES = VACUUM_REFERENCE_CLASSES | {"disc"}
REFERENCE_VIA = {**REFERENCE_VIA, "thin_area": "disc"}
# --- end thinned_disc ---

#: An area instance claims a pixel it covers at least this much of.
COVER_CLAIM = 0.5
#: A line claims the pixels holding at least this share of its largest pixel mass
#: (drops the rounding dust a profile's tails leave in a neighbour pixel).
LINE_DUST = 1e-3
#: A ring pixel is reference for a film or a feature only when at least this share of it is
#: open (not bar or frame): its level is read per unit open share.
MIN_REF_TRANSMIT = 0.5
#: Ring around an instance for its reference level: width (px), wider retry, fewest pixels.
RING_PX = 3
RING_WIDE_PX = 12
MIN_RING_PIXELS = 8
#: The reference median uses at most this many ring pixels per group, evenly spaced: a
#: level, not a statistic, and a long line's ring would otherwise cost a large sort.
RING_SAMPLES = 64
#: Below this blur (px) the template is not blurred (as ``detectors.gaussian_blur``).
MIN_BLUR_PX = 0.05
#: Windows up to this many pixels a side are blurred by small matrix products.
_MATRIX_BLUR_MAX = 128
#: An instance's template is its own pixels (not its descendants') while they hold at
#: least this share of its weight; below it, the instance is mostly its children.
OWN_SHARE = 0.5
#: Variance floor, electrons^2: a noiseless pixel is not infinitely informative.
_VAR_FLOOR = 1e-12


def is_line(instance: Instance) -> bool:
    """True when the instance's weights are mass shares of a line, not area coverage."""
    a = instance.attrs
    return "line_mass_layer_nm" in a or a.get("line") == 1 or a.get("geometry") == "line"


class Channel(NamedTuple):
    """One recorded channel's noise-free images, for visibility.

    ``expected_blurred``: expected electrons after every blur that acts BEFORE
    the noise. ``variance_e``: the recording's per-pixel noise variance,
    electrons^2. ``expected_sharp`` and ``blur_px``: the expectation before that
    blur and the blur's Gaussian sigma in pixels (optional). ``scale``: a known
    per-pixel factor of the signal, such as the TEM illumination profile
    (optional; see the module docstring). ``transmit``: the open (non-opaque)
    share of each pixel, a known factor of the BACKGROUND of every instance that
    is not substrate (optional; see "Opaque pixels" in the module docstring).

    The filters that act AFTER the counting noise and before the white readout noise
    (optional; see "Filters after the noise"): ``post_blur_px``, the Gaussian sigma in
    pixels of a blur (the TEM camera's PSF, as ``detectors.gaussian_blur``),
    ``fast_axis_lag1``, the lag-1 of a one-pole low-pass along axis 1 (the STEM
    amplifier, as ``detectors.fast_axis_filter``), and ``readout_var_e``, the variance
    in electrons^2 of the white noise added after them (read noise and quantisation; a
    part of ``variance_e``). ``clip_e``: the readout's range in electrons, (lo, hi):
    a recording whose expectation lies beyond it reads that end (optional; see
    "Readout range").
    """

    expected_blurred: np.ndarray
    variance_e: np.ndarray
    expected_sharp: np.ndarray | None = None
    blur_px: float = 0.0
    scale: np.ndarray | None = None
    transmit: np.ndarray | None = None
    post_blur_px: float = 0.0
    fast_axis_lag1: float = 0.0
    readout_var_e: float = 0.0
    clip_e: tuple[float, float] | None = None


# ---------------------------------------------------------------------------------------------
# hierarchy
# ---------------------------------------------------------------------------------------------


class _Hierarchy:
    """Index, depth and ancestors of every instance, with vectorised id lookups."""

    def __init__(self, instances: Sequence[Instance]) -> None:
        self.instances = list(instances)
        n = len(self.instances)
        self.ids = np.array([int(i.id) for i in self.instances], dtype=np.int64)
        index: dict[int, int] = {}
        for j, inst in enumerate(self.instances):
            if int(inst.id) == 0:
                raise ValueError("instance id 0 is reserved for the root (no instance)")
            if int(inst.id) in index:
                raise ValueError(f"duplicate instance id {inst.id}")
            index[int(inst.id)] = j
        self.index = index
        parent = np.full(n, -1, dtype=np.int64)
        for j, inst in enumerate(self.instances):
            parent[j] = index.get(int(inst.parent_id), -1)
        self.parent = parent
        depth = np.full(n, -1, dtype=np.int64)
        for j in range(n):
            chain = []
            k = j
            while k >= 0 and depth[k] < 0:
                if k in chain:
                    raise ValueError(f"instance {self.ids[k]} is its own ancestor")
                chain.append(k)
                k = int(parent[k])
            base = -1 if k < 0 else int(depth[k])
            for m in reversed(chain):
                base += 1
                depth[m] = base
        self.depth = depth
        dmax = int(depth.max()) if n else 0
        anc = np.full((n + 1, dmax + 1), -1, dtype=np.int64)  # row n: "no instance"
        for j in range(n):
            k = j
            while k >= 0:
                anc[j, depth[k]] = k
                k = int(parent[k])
        self.anc = anc
        self.depth_ext = np.append(depth, -1)  # index n: "no instance"
        order = np.argsort(self.ids, kind="stable")
        self._sorted_ids = self.ids[order]
        self._sorted_index = order
        self.is_sub = np.array([i.cls in _SUB_CODE for i in self.instances], dtype=bool)
        self.vacuum_ref = np.array(
            [i.cls in VACUUM_REFERENCE_CLASSES for i in self.instances], dtype=bool
        )
        # index n: "no instance"; an absence (a tear) is background for its ancestors
        self.absence_ext = np.append(
            np.array([i.cls in ABSENCE_CLASSES for i in self.instances], dtype=bool), False
        )
        self._area: np.ndarray | None = None

    @property
    def area(self) -> np.ndarray:
        """Sum of |weights| of every instance (its size, for the paint order)."""
        if self._area is None:
            lens = np.array([np.size(i.weights) for i in self.instances], dtype=np.int64)
            out = np.zeros(lens.size)
            have = np.flatnonzero(lens)
            if have.size:
                w = np.abs(np.concatenate([self.instances[k].weights for k in have]))
                starts = np.concatenate([[0], np.cumsum(lens[have])[:-1]])
                out[have] = np.add.reduceat(w.astype(np.float64), starts)
            self._area = out
        return self._area

    def index_of(self, ids: np.ndarray) -> np.ndarray:
        """Instance index of each id; ``len(instances)`` for 0 and unknown ids."""
        n = len(self.instances)
        ids = np.asarray(ids, dtype=np.int64)
        if n == 0:
            return np.zeros(ids.shape, dtype=np.int64)
        pos = np.searchsorted(self._sorted_ids, ids)
        pos = np.minimum(pos, n - 1)
        hit = self._sorted_ids[pos] == ids
        return np.where(hit, self._sorted_index[pos], n)

    def under(self, idx: np.ndarray, k: int, *, strict: bool) -> np.ndarray:
        """Whether each instance index lies under instance ``k`` (or is ``k``, unless strict)."""
        d = int(self.depth[k])
        deep = self.depth_ext[idx] > d if strict else self.depth_ext[idx] >= d
        return deep & (self.anc[idx, d] == k)


# ---------------------------------------------------------------------------------------------
# pixel-set helpers
# ---------------------------------------------------------------------------------------------


def _check_grid(inst: Instance, grid: Grid) -> None:
    pix = inst.pixels
    if pix.size and (int(pix.min()) < 0 or int(pix.max()) >= grid.nx * grid.ny):
        raise ValueError(f"instance {inst.id} has pixels outside the {grid.ny} x {grid.nx} view")
    if inst.weights.shape != pix.shape:
        raise ValueError(f"instance {inst.id}: pixels and weights differ in shape")


def _touched(inst: Instance) -> tuple[np.ndarray, np.ndarray]:
    """(pixels, signed weights) the instance actually puts something into."""
    pix = np.asarray(inst.pixels, dtype=np.int64)
    w = np.asarray(inst.weights, dtype=np.float64)
    keep = w != 0.0
    return pix[keep], w[keep]


def _claimed(inst: Instance, grid: Grid, min_line_px: int) -> np.ndarray:
    pix, w = _touched(inst)
    if pix.size == 0:
        return pix
    w = np.abs(w)
    if is_line(inst):
        sel = pix[w >= LINE_DUST * w.max()]
        half = math.ceil((min_line_px - 1) / 2) if min_line_px > 1 else 0
        if half > 0:
            sel = _dilate(sel, grid, half)
        return sel
    sel = pix[w >= COVER_CLAIM]
    if sel.size == 0:
        # smaller than half a pixel everywhere: the pixel(s) holding most of it,
        # so an object never vanishes from the map
        sel = pix[w >= 0.5 * w.max()]
    return sel


class _Pixels(NamedTuple):
    """A flat pixel set with its rows and columns (computed once, used by every helper)."""

    flat: np.ndarray
    rows: np.ndarray
    cols: np.ndarray


def _split(flat: np.ndarray, grid: Grid) -> _Pixels:
    rows = flat // grid.nx
    return _Pixels(flat, rows, flat - rows * grid.nx)


def _window(px: _Pixels, grid: Grid, pad: int) -> tuple[int, int, int, int]:
    return (
        max(int(px.rows.min()) - pad, 0),
        min(int(px.rows.max()) + pad + 1, grid.ny),
        max(int(px.cols.min()) - pad, 0),
        min(int(px.cols.max()) + pad + 1, grid.nx),
    )


def _mask(px: _Pixels, win: tuple[int, int, int, int]) -> np.ndarray:
    i0, i1, j0, j1 = win
    m = np.zeros((i1 - i0, j1 - j0), dtype=bool)
    m[px.rows - i0, px.cols - j0] = True
    return m


def _flat(mask: np.ndarray, grid: Grid, win: tuple[int, int, int, int]) -> np.ndarray:
    r, c = np.nonzero(mask)
    return (r + win[0]).astype(np.int64) * grid.nx + (c + win[2])


def _shift_or(m: np.ndarray, b: int, axis: int) -> np.ndarray:
    """``m`` OR ``m`` shifted by +-b along ``axis`` (-1: columns, -2: rows)."""
    out = m.copy()
    if axis == -1:
        out[..., b:] |= m[..., :-b]
        out[..., :-b] |= m[..., b:]
    else:
        out[..., b:, :] |= m[..., :-b, :]
        out[..., :-b, :] |= m[..., b:, :]
    return out


def _dilate_mask(mask: np.ndarray, r: int) -> np.ndarray:
    """Box (Chebyshev) dilation of the last two axes by ``r`` px, by doubling.

    box(a) + {-b, 0, b} = box(a + b) while b <= 2a + 1, so each step ORs two
    shifted copies per axis and radius r costs ~2 log2(r) steps instead of 2r.
    A 3-D stack dilates every mask in it at once.
    """
    out, a = mask, 0
    while a < r:
        b = min(2 * a + 1, r - a)
        out = _shift_or(_shift_or(out, b, -1), b, -2)
        a += b
    return out


def _dilate(pixels: np.ndarray, grid: Grid, r: int) -> np.ndarray:
    px = _split(pixels, grid)
    win = _window(px, grid, r)
    return _flat(_dilate_mask(_mask(px, win), r), grid, win)


# ---------------------------------------------------------------------------------------------
# maps and table
# ---------------------------------------------------------------------------------------------


def _check_ids_int32(h: _Hierarchy) -> None:
    if h.ids.size and (int(h.ids.max()) > np.iinfo(np.int32).max or int(h.ids.min()) < 1):
        raise ValueError("instance ids must lie in 1 .. 2^31 - 1 to fit the int32 instance map")


def _paint(
    h: _Hierarchy, grid: Grid, min_line_px: int, classes: frozenset[str] | None = None
) -> np.ndarray:
    """Flat int32 map of each pixel's claiming instance id (0: none).

    Deepest wins; at equal depth the smaller instance (sum of |weights|), then the
    later one. ``classes`` restricts the painting to instances of those classes.
    """
    _check_ids_int32(h)
    out = np.zeros(grid.nx * grid.ny, dtype=np.int32)
    n = len(h.instances)
    for j in np.lexsort((np.arange(n), -h.area, h.depth)):
        inst = h.instances[int(j)]
        _check_grid(inst, grid)
        if classes is not None and inst.cls not in classes:
            continue
        out[_claimed(inst, grid, min_line_px)] = int(inst.id)
    return out


def instance_map(
    instances: Sequence[Instance],
    grid: Grid,
    min_line_px: int = 1,
    *,
    classes: Iterable[str] | None = None,
) -> np.ndarray:
    """Each pixel's deepest claiming instance id (0: none), int32 of ``grid.shape``.

    An area instance claims the pixels it covers at least half of (one smaller
    than half a pixel everywhere claims the pixel(s) holding most of it); a line
    claims every pixel it puts mass into, widened to a band at least
    ``min_line_px`` pixels across. At equal depth the smaller instance wins, then
    the later one. ``classes`` paints only instances of those classes (depth is
    still taken in the whole hierarchy).
    """
    if int(min_line_px) < 1:
        raise ValueError("min_line_px must be >= 1")
    sel = None if classes is None else frozenset(classes)
    return _paint(_Hierarchy(instances), grid, int(min_line_px), sel).reshape(grid.shape)


def semantic_map(
    instances: Sequence[Instance], grid: Grid, *, imap: np.ndarray | None = None
) -> np.ndarray:
    """uint8 VOCABULARY index of each pixel's instance (0, ``vacuum``, where none claims it).

    ``imap`` reuses an instance map already computed for these instances.
    """
    if imap is None:
        imap = instance_map(instances, grid)
    lut_ids = np.array([0] + [int(i.id) for i in instances], dtype=np.int64)
    classes = [0]
    for inst in instances:
        if inst.cls not in CLASS_INDEX:
            raise ValueError(
                f"instance {inst.id} has class {inst.cls!r}, not in VOCABULARY v{VOCABULARY_VERSION}"
            )
        classes.append(CLASS_INDEX[inst.cls])
    lut_cls = np.array(classes, dtype=np.uint8)
    order = np.argsort(lut_ids, kind="stable")
    flat = np.asarray(imap, dtype=np.int64).ravel()
    pos = np.searchsorted(lut_ids[order], flat)
    pos = np.minimum(pos, lut_ids.size - 1)
    hit = lut_ids[order][pos] == flat
    out = np.where(hit, lut_cls[order][pos], np.uint8(0)).astype(np.uint8)
    return out.reshape(grid.shape)


def substrate_map(
    instances: Sequence[Instance], grid: Grid, *, imap: np.ndarray | None = None
) -> np.ndarray:
    """uint8 VOCABULARY index of each pixel's SUBSTRATE (grid bar, square, support, hole...).

    The class map of the ``SUBSTRATE_CLASSES`` instances alone (0, ``vacuum``,
    where none claims the pixel): what lies under the film and its features.
    ``imap`` reuses ``instance_map(instances, grid, classes=SUBSTRATE_CLASSES)``.
    """
    if imap is None:
        imap = instance_map(instances, grid, classes=SUBSTRATE_CLASSES)
    return semantic_map(instances, grid, imap=imap)


def _plain(value: Any) -> Any:
    """A JSON-ready copy: numpy scalars and arrays to Python, non-finite floats to None."""
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def instance_table(instances: Iterable[Instance]) -> list[dict[str, Any]]:
    """One plain dict per instance: id, parent_id, cls, attrs, n_pixels (touched pixels)."""
    return [
        {
            "id": int(inst.id),
            "parent_id": int(inst.parent_id),
            "cls": str(inst.cls),
            "attrs": _plain(dict(inst.attrs)),
            "n_pixels": int(np.count_nonzero(np.asarray(inst.weights))),
        }
        for inst in instances
    ]


# ---------------------------------------------------------------------------------------------
# visibility: blur operators
# ---------------------------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _kernel(sigma_px: float) -> np.ndarray:
    """The 1-D taps ``detectors.gaussian_blur`` uses at this sigma (blur of a delta)."""
    half = math.ceil(4.0 * sigma_px + 0.5) + 2
    delta = np.zeros((1, 2 * half + 1), dtype=np.float32)
    delta[0, half] = 1.0
    taps = gaussian_blur(delta, sigma_px)[0].astype(np.float64)
    nz = np.flatnonzero(taps)
    r = int(max(half - nz[0], nz[-1] - half))
    return taps[half - r : half + r + 1]


#: Bounded: the probe sigma is a continuous per-view draw, so a large cache would fill
#: with matrices of sizes up to 128 x 128 that no later view reuses.
@lru_cache(maxsize=64)
def _blur_matrix(n: int, sigma_px: float) -> np.ndarray:
    """(n, n) operator of the blur along one axis, edges mirrored as in ``gaussian_blur``."""
    k = _kernel(sigma_px)
    r = k.size // 2
    i = np.arange(n)[:, None]
    j = i + np.arange(-r, r + 1)[None, :]
    m = np.mod(j, 2 * n)
    j = np.where(m < n, m, 2 * n - 1 - m)  # half-sample mirror, any number of times
    out = np.zeros(n * n, dtype=np.float64)
    np.add.at(out, (i * n + j).ravel(), np.broadcast_to(k, j.shape).ravel())
    return out.reshape(n, n)


def _blur_window(w: np.ndarray, sigma_px: float) -> np.ndarray:
    ny, nx = w.shape
    if max(ny, nx) <= _MATRIX_BLUR_MAX:
        return _blur_matrix(ny, sigma_px) @ w @ _blur_matrix(nx, sigma_px).T
    return gaussian_blur(w.astype(np.float32), sigma_px).astype(np.float64)


def _blur_stack(t: np.ndarray, sigma_px: float) -> np.ndarray:
    """Blur every (side, side) window of a stack, edges mirrored as ``gaussian_blur``'s."""
    k = _kernel(sigma_px)
    r = k.size // 2
    for axis in (2, 1):
        pad = [(0, 0)] * 3
        pad[axis] = (r, r)
        tp = np.pad(t, pad, mode="symmetric")
        n = t.shape[axis]

        def part(a: int, tp: np.ndarray = tp, n: int = n, axis: int = axis) -> np.ndarray:
            return tp[:, a : a + n, :] if axis == 1 else tp[:, :, a : a + n]

        out = part(r) * k[r]
        for j in range(1, r + 1):
            out += (part(r - j) + part(r + j)) * k[r + j]
        t = out
    return t


# ---------------------------------------------------------------------------------------------
# visibility: filters after the noise
# ---------------------------------------------------------------------------------------------

#: The fast-axis filter's DFT padding ends where its impulse response a^t falls below this.
_POLE_TAIL = 1e-2
#: Below this lag-1 the fast-axis filter is the identity (``detectors.fast_axis_filter``).
_MIN_POLE = 1e-7


@lru_cache(maxsize=256)
def _fft_len(n: int) -> int:
    """The least length >= n with no prime factor above 5 (a fast DFT length)."""
    m = n
    while True:
        k = m
        for p in (2, 3, 5):
            while k % p == 0:
                k //= p
        if k == 1:
            return m
        m += 1


class _Post(NamedTuple):
    """A channel's filters between the counting noise and the white readout noise."""

    blur_px: float  # a Gaussian blur (the TEM camera's PSF), as detectors.gaussian_blur
    lag1: float  # a one-pole low-pass along axis 1 (the STEM amplifier's fast axis)
    readout_var: float  # electrons^2 of the white noise added after them


def _post_pad(p: _Post) -> int:
    """The zero padding (px) a template's DFT needs round it for the filters' reach."""
    pad = _kernel(p.blur_px).size // 2 if p.blur_px >= MIN_BLUR_PX else 0
    if p.lag1 > 0.0:
        pad = max(pad, math.ceil(math.log(_POLE_TAIL) / math.log(p.lag1)))
    return pad


def _post_keeps(p: _Post, win: tuple[int, int, int, int], grid: Grid) -> bool:
    """Whether the filters ``p`` leave a uniform template that fills the window ``win``
    (rows i0:i1, columns j0:j1) as it is, so that it keeps all its information: when the
    view's edges stop the filters on every side they reach. The PSF reaches every side and
    mirrors at the view's edges: the window must be the whole view. The fast-axis filter
    acts along rows and starts each at steady state on its first sample
    (``detectors.fast_axis_filter``): the window must hold whole rows. Anything less (an
    axis-aligned band or line inside the view) has edges the filter blurs before the
    readout noise. (The test was the window alone, which with no blur
    before the noise is the box of any filled rectangle.)"""
    i0, i1, j0, j1 = win
    rows = j0 == 0 and j1 == grid.nx
    if p.blur_px > 0.0:
        return rows and i0 == 0 and i1 == grid.ny
    return rows


@lru_cache(maxsize=64)
def _gauss_power(sigma_px: float, n: int, half: bool) -> np.ndarray:
    """|h(f)|^2 of ``detectors.gaussian_blur``'s 1-D kernel at an n-point DFT's frequencies
    (``half``: a real DFT's)."""
    k = _kernel(sigma_px)
    r = k.size // 2
    f = np.fft.rfftfreq(n) if half else np.fft.fftfreq(n)
    taps = np.arange(1, r + 1)
    h = k[r] + 2.0 * (np.cos(2.0 * np.pi * f[:, None] * taps[None, :]) * k[r + 1 :]).sum(axis=1)
    return h * h


@lru_cache(maxsize=64)
def _pole_power(lag1: float, n: int) -> np.ndarray:
    """|H(f)|^2 of the one-pole low-pass y[k] = (1 - a) x[k] + a y[k-1], a = ``lag1``, at an
    n-point real DFT's frequencies."""
    f = np.fft.rfftfreq(n)
    b = 1.0 - lag1
    return b * b / (1.0 - 2.0 * lag1 * np.cos(2.0 * np.pi * f) + lag1 * lag1)


def _post_info(t: np.ndarray, posts: list[_Post], a: np.ndarray, pad: int) -> np.ndarray:
    """(m, len(posts)): the share of each template's information that survives filters
    acting after the counting noise, white readout noise following them.

    ``t`` (m, ny, nx): the templates (after any blur before the noise) in their windows,
    zero-padded by at least ``pad`` px for the DFT (``_post_pad``: the filters' reach);
    ``a`` (m, len(posts)): the counting noise's share of each instance's noise per channel.
    With counting noise of variance D before a filter H and readout noise sigma^2 after it,
    a frequency f of the template carries |T|^2 |H|^2 / (|H|^2 D + sigma^2) = |T|^2 g /
    (D + sigma^2), g = |H|^2 / (a |H|^2 + 1 - a), a = D / (D + sigma^2); so the share is
    sum |T|^2 g / sum |T|^2: 1 with no readout noise (the filter is then invertible: a
    model sees through it), sum (H t)^2 / sum t^2 with no counting noise (the filter acts
    as a blur of the beam would), between the two otherwise. D is taken uniform over the
    template (``a`` from its own pixels' variance). The DFT zero-pads: a template the view's
    edge cuts is taken to end there, where the recording mirrors (the PSF) or starts a line
    at steady state (the fast axis), so its share there is approximate (within 2 % of the
    ideal observer's in ``tests/test_labels.py``, low under the PSF); a uniform template
    the view's edges stop on every side a filter reaches keeps 1 (``_single``,
    ``_post_keeps``).
    """
    m = t.shape[0]
    ny, nx = (_fft_len(n + 2 * pad) for n in t.shape[1:])
    wc = np.full(nx // 2 + 1, 2.0)  # a real DFT holds the other half's columns once
    wc[0] = 1.0
    if nx % 2 == 0:
        wc[-1] = 1.0
    two_d = any(p.blur_px >= MIN_BLUR_PX for p in posts)
    if two_d:
        ft = np.fft.rfft2(t, s=(ny, nx))
        p2 = ft.real**2 + ft.imag**2
        p2 *= wc
        px = p2.sum(axis=1)
    else:  # filters along axis 1 alone: the power summed over axis 0's frequencies
        ft = np.fft.rfft(t, n=nx, axis=2)
        px = (ft.real**2 + ft.imag**2).sum(axis=1) * wc
    tot = px.sum(axis=1)
    ok = tot > 0.0
    out = np.ones((m, len(posts)))
    for j, p in enumerate(posts):
        x = _pole_power(p.lag1, nx) if p.lag1 > 0.0 else np.ones(nx // 2 + 1)
        aj = np.minimum(a[:, j], 1.0 - 1e-12)
        if p.blur_px >= MIN_BLUR_PX:
            x2 = _gauss_power(p.blur_px, ny, False)[:, None] * (
                _gauss_power(p.blur_px, nx, True) * x
            )
            g = x2 / (aj[:, None, None] * x2 + (1.0 - aj)[:, None, None])
            num = np.einsum("mij,mij->m", p2, g)
        else:
            num = (px * (x / (aj[:, None] * x + (1.0 - aj)[:, None]))).sum(axis=1)
        out[ok, j] = num[ok] / tot[ok]
    return np.minimum(out, 1.0)


def _channel_readout(
    name: str, ch: Channel
) -> tuple[_Post | None, tuple[float, float, np.ndarray] | None]:
    """A channel's filters after the noise (None when none acts, or no readout noise
    follows them: they are then invertible), and its readout range (lo, hi) with, per
    pixel, what the blurs add to the label's expectation in the recording's (the
    recording's expectation less the label's; None when the recording never leaves the
    range)."""
    blur, lag1, rvar = float(ch.post_blur_px), float(ch.fast_axis_lag1), float(ch.readout_var_e)
    if not (math.isfinite(blur) and blur >= 0.0):
        raise ValueError(f"channel {name!r}: post_blur_px must be finite and >= 0")
    if not (math.isfinite(lag1) and 0.0 <= lag1 < 1.0):
        raise ValueError(f"channel {name!r}: fast_axis_lag1 must lie in [0, 1)")
    if not (math.isfinite(rvar) and rvar >= 0.0):
        raise ValueError(f"channel {name!r}: readout_var_e must be finite and >= 0")
    blur = blur if blur >= MIN_BLUR_PX else 0.0
    lag1 = lag1 if lag1 >= _MIN_POLE else 0.0
    post = _Post(blur, lag1, rvar) if rvar > 0.0 and (blur > 0.0 or lag1 > 0.0) else None
    if ch.clip_e is None:
        return post, None
    lo, hi = (float(v) for v in ch.clip_e)
    if not lo < hi:
        raise ValueError(f"channel {name!r}: clip_e needs lo < hi, got {ch.clip_e}")
    rec = np.asarray(ch.expected_blurred, dtype=np.float32)
    if not (float(rec.max()) > hi or float(rec.min()) < lo):  # the filters only average
        return post, None
    # the expectation of the recording: through the filters after the noise too
    if blur > 0.0:
        rec = gaussian_blur(rec, blur)
    if lag1 > 0.0:
        rec = fast_axis_filter(rec, lag1, axis=1)
    if not (float(rec.max()) > hi or float(rec.min()) < lo):
        return post, None
    # what the blurs add to each pixel of the expectation the contrast is read on
    lam = ch.expected_sharp if ch.expected_sharp is not None else ch.expected_blurred
    shift = rec.astype(np.float64) - np.asarray(lam, dtype=np.float64)
    return post, (lo, hi, shift.ravel())


# ---------------------------------------------------------------------------------------------
# visibility: the view's channels
# ---------------------------------------------------------------------------------------------


class _Stack:
    """Every channel of a view, stacked so one gather serves them all."""

    def __init__(
        self,
        lam: np.ndarray,
        var: np.ndarray,
        scale: np.ndarray | None,
        groups: dict[float, np.ndarray],
        shape: tuple[int, int],
    ) -> None:
        self.lam = lam  # (C, N) float32: the expectation the contrast is read from
        self.var = var  # (C, N) float32: variance of the recording (floored)
        self.scale = scale  # (C, N) float32 or None (1 everywhere)
        self.tr64: np.ndarray | None = None  # (N,) float64 open share, or None (1)
        self.groups = groups  # blur sigma (0: none) -> channel indices
        self.n_ch = lam.shape[0]
        # per channel: its filters after the noise when white readout noise follows them
        # (None: nothing lost to them), and its readout range when the recording reaches it
        # ((lo, hi, (N,) float64 recording's expectation - lam), None: never reached)
        self.post: list[_Post | None] = [None] * self.n_ch
        self.post_pad = 0  # px of zero padding a template's DFT needs for those filters
        self.clip: list[tuple[float, float, np.ndarray] | None] = [None] * self.n_ch
        self.inv_var = (1.0 / var).reshape(self.n_ch, *shape)  # for the blur windows
        # float64 copies for the sums: a contrast is a small difference of large sums
        self.lam64 = lam.astype(np.float64)
        self.iv64 = self.inv_var.reshape(self.n_ch, -1).astype(np.float64)
        self.scale64 = None if scale is None else scale.astype(np.float64)

    def template(self, c: int, flat: np.ndarray, w: np.ndarray) -> np.ndarray:
        """The template t = w s of channel ``c`` at ``flat``."""
        return w if self.scale is None else w * self.scale[c, flat]

    @property
    def any_post(self) -> bool:
        return any(p is not None for p in self.post)

    def shot_share(self, c: int, inst: np.ndarray | None, flat: np.ndarray, w: np.ndarray,
                   m: int) -> np.ndarray:  # fmt: skip
        """(m,) the share of the counting noise in each instance's noise in channel ``c``:
        a = 1 - readout variance / its variance (the harmonic mean over its own pixels,
        weighted by t^2); ``inst`` numbers the pixels' instances 0 .. m - 1 (None: one)."""
        tt = self.template(c, flat, w) ** 2
        if inst is None:
            stt, s2 = np.array([tt.sum()]), np.array([np.dot(tt, self.iv64[c, flat])])
        else:
            stt = np.bincount(inst, tt, minlength=m)
            s2 = np.bincount(inst, tt * self.iv64[c, flat], minlength=m)
        a = np.zeros(m)
        ok = (stt > 0.0) & (s2 > 0.0)
        post = self.post[c]
        if post is not None:
            a[ok] = 1.0 - post.readout_var * s2[ok] / stt[ok]
        return np.clip(a, 0.0, 1.0)


class _Geom(NamedTuple):
    """What the score needs from one batch of instances (indices into the view's list)."""

    own_k: np.ndarray  # instance of each own entry
    own_flat: np.ndarray
    own_w: np.ndarray  # signed weights
    ring_k: np.ndarray  # instance of each ring entry
    ring_flat: np.ndarray
    blur_k: np.ndarray  # instances with a blurred-template energy below
    blur_s2: np.ndarray  # (len(blur_k), C): sum (B t)^2 / var (0 for unblurred channels)
    single: bool = False  # one (large) instance: its sums go by dot products
    # (len(blur_k), C): the share of their information that the filters after the noise
    # leave (_post_info; 1 for channels without them), or None
    kappa: np.ndarray | None = None


def _verdict(snr: float, lo: float, hi: float) -> int:
    if not math.isfinite(snr):
        return -1
    if snr >= hi:
        return 1
    if snr < lo:
        return 0
    return -1


def _group_median(
    values: np.ndarray, group: np.ndarray, starts: np.ndarray, counts: np.ndarray
) -> np.ndarray:
    """Median of ``values`` within each group (rows of ``values`` are channels).

    ``group`` is sorted and dense (0, 1, 2, ...). One sort of the key group +
    value scaled into [0, 0.5) orders the values inside every group (float64
    leaves ~40 bits for the value, far more than float32 holds), so each group's
    middle elements sit at fixed offsets from its start.
    """
    out = np.empty((values.shape[0], counts.size))
    lo = starts + (counts - 1) // 2
    hi = starts + counts // 2
    g = group.astype(np.float64)
    for c in range(values.shape[0]):
        v = values[c].astype(np.float64)
        vmin = float(v.min())
        span = float(v.max()) - vmin
        scale = 0.5 / span if span > 0.0 else 0.0
        key = np.sort(g + (v - vmin) * scale)
        sv = (key - np.floor(key)) / scale + vmin if scale > 0.0 else np.full(key.size, vmin)
        out[c] = 0.5 * (sv[lo] + sv[hi])
    return out


# ---------------------------------------------------------------------------------------------
# visibility: geometry (own pixels, ring, blurred-template energy)
# ---------------------------------------------------------------------------------------------


def _single(
    h: _Hierarchy,
    k: int,
    grid: Grid,
    imap_idx: np.ndarray,
    sub_idx: np.ndarray,
    st: _Stack,
    pix: np.ndarray,
    w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """(own pixels, own signed weights, ring pixels, blurred-template energy (C,), the share
    of its information the filters after the noise leave (C,) or None) of one instance of
    any size: the general path."""
    aw = np.abs(w)
    desc = h.under(imap_idx[pix], k, strict=True)
    # its own pixels, unless its descendants hold most of it (a square tiled by its
    # supports looks like what fills it)
    if np.any(desc) and aw[~desc].sum() >= OWN_SHARE * aw.sum():
        own, wown = pix[~desc], w[~desc]
    else:
        own, wown = pix, w
    ring = np.zeros(0, dtype=np.int64)
    if pix.size < grid.nx * grid.ny:  # an instance that fills the view has no ring
        par = int(h.parent[k])
        touched = _split(pix, grid)
        for r in (RING_PX, RING_WIDE_PX):
            win = _window(touched, grid, r)
            mask = _mask(touched, win)
            cand = _flat(_dilate_mask(mask, r) & ~mask, grid, win)
            if cand.size and h.vacuum_ref[k]:  # free in vacuum: no substrate under it
                cand = cand[sub_idx[cand] == len(h.instances)]
            elif cand.size:
                # never its own descendants (a film's ring along a torn edge is mostly
                # the scroll rolled from it), and only its parent's subtree
                if h.is_sub[k]:  # the substrate tree is containment: a bar's ring is squares
                    cj = sub_idx[cand]
                    keep = np.ones(cand.size, dtype=bool)
                else:
                    cj = imap_idx[cand]
                    keep = ~h.under(cj, k, strict=False) | h.absence_ext[cj]
                if par >= 0:
                    keep &= h.under(cj, par, strict=False)
                cand = cand[keep]
            if cand.size >= MIN_RING_PIXELS:
                ring = cand
                break
    s2 = np.zeros(st.n_ch)
    kap = np.ones(st.n_ch) if st.any_post else None
    opx = _split(own, grid)
    for blur, cs in st.groups.items():
        posts = [int(c) for c in cs if st.post[c] is not None]
        if blur <= 0.0 and not posts:
            continue
        pad = _kernel(blur).size // 2 if blur > 0.0 else 0
        i0, i1, j0, j1 = _window(opx, grid, pad)
        fills = own.size == (i1 - i0) * (j1 - j0)
        for c in cs if st.scale is not None else cs[:1]:
            t = np.zeros((i1 - i0, j1 - j0), dtype=np.float64)
            tw = st.template(int(c), own, wown)
            targets = [int(c)] if st.scale is not None else [int(x) for x in cs]
            # a uniform template filling its window: the blur before the noise leaves it as
            # it is (the window then reaches the view's edges, which mirror), and so does a
            # filter after the noise that the view's edges stop wherever it reaches
            # (_post_keeps); any other filter after the noise takes its share below
            # (otherwise a long straight line inside a TEM view kept all its information)
            flat = fills and bool(np.all(tw == tw[0]))
            tp = [x for x in targets if st.post[x] is not None
                  and not (flat and _post_keeps(st.post[x], (i0, i1, j0, j1), grid))]  # fmt: skip
            if flat and not tp:
                if blur > 0.0:
                    t.fill(tw[0] * tw[0])
                    s2[targets] = np.einsum("ij,cij->c", t, st.inv_var[targets, i0:i1, j0:j1])
                continue
            t[opx.rows - i0, opx.cols - j0] = tw
            if blur > 0.0:
                t = _blur_window(t, blur)
            if tp and kap is not None:
                a = np.array([st.shot_share(x, None, own, wown, 1)[0] for x in tp])
                kap[tp] = _post_info(t[None], [st.post[x] for x in tp], a[None], st.post_pad)[0]
            if blur > 0.0:
                t *= t
                s2[targets] = np.einsum("ij,cij->c", t, st.inv_var[targets, i0:i1, j0:j1])
    return own, wown, ring, s2, kap


def _batch(
    h: _Hierarchy,
    ks: np.ndarray,
    side: int,
    grid: Grid,
    imap_idx: np.ndarray,
    sub_idx: np.ndarray,
    st: _Stack,
    touched: list[tuple[np.ndarray, np.ndarray]],
    ring_px: int,
) -> tuple[_Geom, np.ndarray]:
    """The geometry of many small instances at once, in ``side`` x ``side`` windows.

    The same computation as :func:`_single`, vectorised: every instance's touched
    pixels sit in its own window (its box plus the ring and blur margins, moved
    inside the view), stacked into (m, side, side) arrays. Returns the geometry of
    the instances whose ``ring_px`` ring is thick enough, and the positions in
    ``ks`` whose ring was too thin (for a retry at the wide ring). At the wide ring
    (``RING_WIDE_PX``) a thin ring means no reference: those instances are
    returned with their own pixels and no ring, and nothing is left to retry.
    """
    nx, ny = grid.nx, grid.ny
    m = ks.size
    lens = np.array([touched[k][0].size for k in ks])
    inst = np.repeat(np.arange(m), lens)
    flat = np.concatenate([touched[k][0] for k in ks])
    w = np.concatenate([touched[k][1] for k in ks])
    aw = np.abs(w)
    rows = flat // nx
    cols = flat - rows * nx
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    rc = (np.minimum.reduceat(rows, starts) + np.maximum.reduceat(rows, starts) + 1) // 2
    cc = (np.minimum.reduceat(cols, starts) + np.maximum.reduceat(cols, starts) + 1) // 2
    i0 = np.clip(rc - side // 2, 0, ny - side)
    j0 = np.clip(cc - side // 2, 0, nx - side)
    lr, lc = rows - i0[inst], cols - j0[inst]

    # reference ring: dilate, drop the instance, keep the parent's pixels
    mask = np.zeros((m, side, side), dtype=bool)
    mask[inst, lr, lc] = True
    bi, rr, cr = np.nonzero(_dilate_mask(mask, ring_px) & ~mask)
    ring = (i0[bi] + rr) * nx + (j0[bi] + cr)
    par = h.parent[ks][bi]
    has = par >= 0
    d = h.depth[np.maximum(par, 0)]
    sub = h.is_sub[ks][bi]
    cj = np.where(sub, sub_idx[ring], imap_idx[ring])
    keep = ~has | ((h.depth_ext[cj] >= d) & (h.anc[cj, d] == par))
    ko, dko = ks[bi], h.depth[ks[bi]]
    # not its own descendants, but for absences (a tear in a film is the film's background);
    # the substrate tree is containment (a bar's ring is the squares it holds)
    own_desc = (h.depth_ext[cj] >= dko) & (h.anc[cj, dko] == ko)
    keep &= sub | ~own_desc | h.absence_ext[cj]
    vac = h.vacuum_ref[ks][bi]
    if np.any(vac):  # free in vacuum: no substrate under it
        keep = np.where(vac, sub_idx[ring] == len(h.instances), keep)
    bi, ring = bi[keep], ring[keep]
    thin = np.bincount(bi, minlength=m) < MIN_RING_PIXELS
    last = ring_px >= RING_WIDE_PX
    done = np.ones(m, dtype=bool) if last else ~thin
    ok = done[bi] & ~thin[bi]
    bi, ring = bi[ok], ring[ok]

    # own pixels: not claimed by a descendant, unless descendants hold most of it
    k_of = ks[inst]
    dk = h.depth[k_of]
    cj = imap_idx[flat]
    desc = (h.depth_ext[cj] > dk) & (h.anc[cj, dk] == k_of)
    tot = np.bincount(inst, aw, minlength=m)
    own_w = np.bincount(inst, np.where(desc, 0.0, aw), minlength=m)
    any_desc = np.bincount(inst, desc, minlength=m) > 0
    use_own = any_desc & (own_w >= OWN_SHARE * tot)
    sel = ~(use_own[inst] & desc) & done[inst]
    inst_s, flat_s, w_s = inst[sel], flat[sel], w[sel]

    s2 = np.zeros((m, st.n_ch))
    kap = np.ones((m, st.n_ch)) if st.any_post else None
    for blur, cs in st.groups.items():
        if blur <= 0.0 and not any(st.post[c] is not None for c in cs):
            continue
        for c in cs if st.scale is not None else cs[:1]:
            t = np.zeros((m, side, side))
            t[inst_s, lr[sel], lc[sel]] = st.template(int(c), flat_s, w_s)
            if blur > 0.0:
                if side <= _MATRIX_STACK_MAX:
                    gm = _blur_matrix(side, blur)
                    t = gm @ t @ gm.T
                else:
                    t = _blur_stack(t, blur)
            targets = np.array([c]) if st.scale is not None else cs
            tp = [int(x) for x in targets if st.post[x] is not None]
            if tp and kap is not None:
                a = np.stack([st.shot_share(x, inst_s, flat_s, w_s, m) for x in tp], axis=1)
                kap[:, tp] = _post_info(t, [st.post[x] for x in tp], a, st.post_pad)
            if blur <= 0.0:
                continue
            t *= t
            windows = sliding_window_view(st.inv_var[targets], (side, side), axis=(1, 2))
            s2[:, targets] = np.einsum("mij,cmij->mc", t, windows[:, i0, j0])
    geom = _Geom(ks[inst_s], flat_s, w_s, ks[bi], ring, ks[done], s2[done],
                 kappa=None if kap is None else kap[done])  # fmt: skip
    return geom, (np.zeros(0, np.int64) if last else np.flatnonzero(thin))


#: Window sides of the batched path, smallest first; bigger instances go one by one.
_BATCH_SIDES = (16, 32, 64, 128)
#: Elements per batch array (m x side x side): 4 M float64 is 32 MB.
_BATCH_ELEMENTS = 1 << 22
#: Up to this side the batched blur is two small matrix products; above, shifted adds.
_MATRIX_STACK_MAX = 32


# ---------------------------------------------------------------------------------------------
# visibility: the score
# ---------------------------------------------------------------------------------------------


def _runs(sorted_keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(values, starts, counts) of the runs of a sorted array (``np.unique`` without a sort)."""
    if sorted_keys.size == 0:
        z = np.zeros(0, dtype=np.int64)
        return sorted_keys[:0], z, z
    starts = np.concatenate([[0], np.flatnonzero(np.diff(sorted_keys)) + 1])
    counts = np.diff(np.append(starts, sorted_keys.size))
    return sorted_keys[starts], starts, counts


def _own_sums(
    geoms: list[_Geom], st: _Stack, codes: np.ndarray, is_sub: np.ndarray, n_groups: int
) -> tuple[np.ndarray, ...]:
    """Per (instance, substrate code) group and channel: sum t^2, sum t s, sum t lambda,
    sum t^2 / var and sum t s / var over the instances' own pixels, each (C, n_groups).

    Batches of small instances go by one bincount per sum over all their pixels; a
    single large instance (a square, a support, a film that fills the view) by
    dot products over its pixels sorted by substrate code, a few passes instead of
    a dozen, in float64 (a contrast is a small difference of large sums).
    """
    n_ch = st.n_ch
    out = [np.zeros((n_ch, n_groups)) for _ in range(5)]
    stt, sts, stl, s2, u = out
    scaled = st.scale64 is not None
    many = [g for g in geoms if not g.single]
    if many:
        own_k = np.concatenate([g.own_k for g in many])
        flat = np.concatenate([g.own_flat for g in many])
        w = np.concatenate([g.own_w for g in many])
        key = own_k * _N_CODES + np.where(is_sub[own_k], 0, codes[flat])
        o = None if st.tr64 is None else np.where(is_sub[own_k], 1.0, st.tr64[flat])
        for c in range(n_ch):
            s = st.scale64[c, flat] if scaled else None
            t = w * s if scaled else w
            # the background's factor: the scale, and the open share for a non-substrate one
            bg = s if o is None else (o if s is None else s * o)
            ts = t * bg if bg is not None else t
            iv = st.iv64[c, flat]
            if c == 0 or scaled:
                stt[c] = np.bincount(key, t * t, minlength=n_groups)
                sts[c] = np.bincount(key, ts, minlength=n_groups)
            else:
                stt[c], sts[c] = stt[0], sts[0]
            stl[c] = np.bincount(key, t * st.lam64[c, flat], minlength=n_groups)
            iv *= t
            s2[c] = np.bincount(key, iv * t, minlength=n_groups)
            u[c] = np.bincount(key, iv * bg if bg is not None else iv, minlength=n_groups)
    for g in geoms:
        if not g.single or g.own_flat.size == 0:
            continue
        k = int(g.own_k[0])
        flat, w = g.own_flat, g.own_w
        n_pix = st.lam64.shape[1]
        whole = flat.size == n_pix and flat[0] == 0 and flat[-1] == n_pix - 1  # in order
        if is_sub[k]:
            segs = [(0, flat.size, 0)]
        else:
            cd = codes[flat]
            order = np.argsort(cd, kind="stable")
            flat, w, cd = flat[order], w[order], cd[order]
            whole = False
            cut = np.flatnonzero(np.diff(cd)) + 1
            starts = np.concatenate([[0], cut])
            ends = np.concatenate([cut, [cd.size]])
            segs = [(int(a), int(b), int(cd[a])) for a, b in zip(starts, ends, strict=True)]
        o = None if (st.tr64 is None or is_sub[k]) else st.tr64[flat]
        for c in range(n_ch):
            s = st.scale64[c, flat] if scaled else None
            t = w * s if scaled else w
            bg = s if o is None else (o if s is None else s * o)
            ts = t * bg if bg is not None else t
            # a substrate instance over the whole view, in pixel order: no gather
            lam = st.lam64[c] if whole else st.lam64[c, flat]
            tiv = st.iv64[c] * t if whole else st.iv64[c, flat] * t
            for a, b, code in segs:
                j = k * _N_CODES + code
                tt = t[a:b]
                if c == 0 or scaled:
                    stt[c, j] = np.dot(tt, tt)
                    sts[c, j] = ts[a:b].sum()
                else:
                    stt[c, j], sts[c, j] = stt[0, j], sts[0, j]
                stl[c, j] = np.dot(tt, lam[a:b])
                s2[c, j] = np.dot(tiv[a:b], tt)
                u[c, j] = np.dot(tiv[a:b], bg[a:b]) if bg is not None else tiv[a:b].sum()
    return stt, sts, stl, s2, u


def _own_contrast_sums(
    h: _Hierarchy,
    names: list[str],
    st: _Stack,
    codes: np.ndarray,
    own_contrast: Mapping[int, Mapping[str, np.ndarray]] | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Per (instance, substrate code) group and channel, sum t delta over the instance's
    pixels (delta: the contrast it causes itself), and which instances have one; None
    when no instance does."""
    if not own_contrast:
        return None
    n = len(h.instances)
    n_groups = n * _N_CODES
    dt = np.zeros((st.n_ch, n_groups))
    has = np.zeros(n, dtype=bool)
    for iid, per_ch in own_contrast.items():
        k = h.index.get(int(iid))
        if k is None:
            continue
        inst = h.instances[k]
        flat = np.asarray(inst.pixels, dtype=np.int64)
        w = np.asarray(inst.weights, dtype=np.float64)
        if flat.size == 0:
            continue
        has[k] = True
        key = k * _N_CODES + (0 if h.is_sub[k] else codes[flat].astype(np.int64))
        key = np.broadcast_to(key, flat.shape)
        for c, name in enumerate(names):
            delta = np.asarray(per_ch[name], dtype=np.float64)
            if delta.shape != flat.shape:
                raise ValueError(f"own contrast of instance {iid}: one value per pixel")
            t = w * st.scale64[c, flat] if st.scale64 is not None else w
            clip = st.clip[c]
            if clip is not None:
                # what the recording keeps of it where the readout's range is reached
                lo, hi, shift = clip
                with_ = st.lam64[c, flat] + shift[flat]
                without = with_ - delta
                at = (with_ > hi) | (with_ < lo) | (without > hi) | (without < lo)
                if np.any(at):
                    kept = np.clip(with_, lo, hi) - np.clip(without, lo, hi)
                    delta = np.where(at, kept, delta)
            dt[c] += np.bincount(key, t * delta, minlength=n_groups)
    return dt, has


def _clipped_sums(
    geoms: list[_Geom],
    st: _Stack,
    codes: np.ndarray,
    is_sub: np.ndarray,
    n_groups: int,
    ref: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """For the channels whose recording reaches the readout's range (``st.clip``), per
    (instance, substrate code) group: sum t d over the own pixels, d the contrast the
    recording keeps (module docstring, "Readout range"), and whether the range touches the
    group at all (its level or its background's beyond the range at one of its pixels); each
    (C, n_groups). Elsewhere the contrast is the usual projection, bit for bit."""
    n_ch = st.n_ch
    sd = np.zeros((n_ch, n_groups))
    hit = np.zeros((n_ch, n_groups), dtype=bool)
    live = [g for g in geoms if g.own_flat.size]
    if not live:
        return sd, hit
    own_k = np.concatenate([g.own_k for g in live])
    flat = np.concatenate([g.own_flat for g in live])
    w = np.concatenate([g.own_w for g in live])
    key = own_k * _N_CODES + np.where(is_sub[own_k], 0, codes[flat])
    o = None if st.tr64 is None else np.where(is_sub[own_k], 1.0, st.tr64[flat])
    for c, clip in enumerate(st.clip):
        if clip is None:
            continue
        lo, hi, shift = clip
        s = st.scale64[c, flat] if st.scale64 is not None else None
        t = w * s if s is not None else w
        bg = s if o is None else (o if s is None else s * o)
        # the instance's level and its background's, as the recording has them (what the
        # blurs add at the pixel, the same for both), each clipped to the range
        sh = shift[flat]
        level = (ref[c, key] if bg is None else ref[c, key] * bg) + sh
        own = st.lam64[c, flat] + sh
        d = np.clip(own, lo, hi) - np.clip(level, lo, hi)
        at = (own > hi) | (own < lo) | (level > hi) | (level < lo)
        sd[c] = np.bincount(key, t * d, minlength=n_groups)
        hit[c] = np.bincount(key, at, minlength=n_groups) > 0
    return sd, hit


def _score(
    n: int,
    geoms: list[_Geom],
    st: _Stack,
    codes: np.ndarray,
    is_sub: np.ndarray,
    own: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """(n, C) SNR of every instance from its geometry (NaN: no reference in the frame);
    ``own``: the contrast instances cause themselves (``_own_contrast_sums``)."""
    n_ch = st.n_ch
    ring_k = np.concatenate([g.ring_k for g in geoms])
    ring_flat = np.concatenate([g.ring_flat for g in geoms])
    n_groups = n * _N_CODES
    ring_key = ring_k * _N_CODES + np.where(is_sub[ring_k], 0, codes[ring_flat])

    # reference: count, mean var / s^2, and the median level per unit scale, per group
    if st.scale is not None:
        lit = np.all(st.scale[:, ring_flat] > 0.0, axis=0)  # dark pixels are no reference
        ring_key, ring_flat, ring_k = ring_key[lit], ring_flat[lit], ring_k[lit]
    tr_ring = None
    if st.tr64 is not None:
        # a film or a feature lies on the open part of its pixels: its background is read
        # per unit open share, on ring pixels at least half open (a bar's edge is not it)
        good = is_sub[ring_k] | (st.tr64[ring_flat] >= MIN_REF_TRANSMIT)
        ring_key, ring_flat, ring_k = ring_key[good], ring_flat[good], ring_k[good]
        tr_ring = np.where(is_sub[ring_k], 1.0, st.tr64[ring_flat])
    n_ref = np.bincount(ring_key, minlength=n_groups).astype(np.float64)
    order = np.argsort(ring_key, kind="stable")  # runs per instance: cheap to merge
    rk, rf = ring_key[order], ring_flat[order]
    rt = None if tr_ring is None else tr_ring[order]
    ukeys, rstart, rcount = _runs(rk)
    step = np.maximum(-(-rcount // RING_SAMPLES), 1)
    dense = np.repeat(np.arange(ukeys.size), rcount)
    take = (np.arange(rk.size) - rstart[dense]) % step[dense] == 0
    sub_g, sub_f = dense[take], rf[take]
    _, sstart, scount = _runs(sub_g)
    level = st.lam[:, sub_f]
    if st.scale is not None:
        level = level / st.scale[:, sub_f]
    if rt is not None:
        level = level / rt[take].astype(np.float32)
    ref = np.zeros((n_ch, n_groups))
    if ukeys.size:
        ref[:, ukeys] = _group_median(level, sub_g, sstart, scount)

    sums = _own_sums(geoms, st, codes, is_sub, n_groups)
    clipped = None
    if any(cl is not None for cl in st.clip):
        clipped = _clipped_sums(geoms, st, codes, is_sub, n_groups, ref)
    snr2 = np.zeros((n, n_ch))
    s2_all = np.zeros((n, n_ch))
    lit = np.zeros((n, n_ch), dtype=bool)
    has_ref = np.zeros(n, dtype=bool)
    grp_inst = np.arange(n_groups) // _N_CODES
    for c in range(n_ch):
        stt, sts, stl, s2, u = (a[c] for a in sums)
        rvar = st.var[c, ring_flat].astype(np.float64)
        if st.scale is not None:
            rvar = rvar / st.scale[c, ring_flat].astype(np.float64) ** 2
        if tr_ring is not None:
            rvar = rvar / tr_ring**2
        v = np.bincount(ring_key, rvar, minlength=n_groups) / np.maximum(n_ref, 1.0)
        valid = (n_ref > 0) & (stt > 0) & (s2 > 0)
        beta = np.zeros(n_groups)
        beta[valid] = (stl[valid] - ref[c, valid] * sts[valid]) / stt[valid]
        if clipped is not None and st.clip[c] is not None:
            # where the readout's range is reached: the contrast the recording keeps
            at = clipped[1][c] & valid
            beta[at] = clipped[0][c, at] / stt[at]
        part = np.zeros(n_groups)
        part[valid] = (
            beta[valid] ** 2
            * s2[valid]
            / (1.0 + u[valid] ** 2 * v[valid] / (n_ref[valid] * s2[valid]))
        )
        if own is not None:
            # the contrast an instance causes itself: no reference needed, the ring (if
            # any) adds the noise of the observer's background estimate
            og = own[1][grp_inst] & (stt > 0) & (s2 > 0)
            b_o = own[0][c, og] / stt[og]
            ref_noise = np.where(
                n_ref[og] > 0, u[og] ** 2 * v[og] / (np.maximum(n_ref[og], 1.0) * s2[og]), 0.0
            )
            part[og] = b_o**2 * s2[og] / (1.0 + ref_noise)
            part[own[1][grp_inst] & ~og] = 0.0
            has_ref |= own[1]
        snr2[:, c] = np.bincount(grp_inst, part, minlength=n)
        s2_all[:, c] = np.bincount(grp_inst, s2, minlength=n)
        lit[:, c] = np.bincount(grp_inst, stt, minlength=n) > 0
        has_ref |= np.bincount(grp_inst, valid, minlength=n) > 0

    # the share of the template's matched-filter energy that survives a pre-noise blur
    blur_k = np.concatenate([g.blur_k for g in geoms])
    blur_s2 = np.concatenate([g.blur_s2 for g in geoms])
    blurred = [c for b, cs in st.groups.items() if b > 0.0 for c in cs]
    if blurred and blur_k.size:
        cs = np.array(blurred)
        eta = np.ones((n, n_ch))
        with np.errstate(divide="ignore", invalid="ignore"):
            e = blur_s2[:, cs] / s2_all[blur_k][:, cs]
        eta[np.ix_(blur_k, cs)] = np.where(np.isfinite(e), e, 0.0)
        snr2 *= eta
    # the share of the information that survives the filters after the noise (the readout
    # noise comes after them): _post_info
    with_kappa = [g for g in geoms if g.kappa is not None and g.blur_k.size]
    if with_kappa:
        kappa = np.ones((n, n_ch))
        kappa[np.concatenate([g.blur_k for g in with_kappa])] = np.concatenate(
            [g.kappa for g in with_kappa]
        )
        snr2 *= kappa
    out = np.sqrt(np.maximum(snr2, 0.0))
    out[~has_ref] = np.nan
    out[~lit] = 0.0  # nothing of it is lit (TEM, outside the beam): invisible, not unknown
    return out


def _rings_via(h: _Hierarchy, geoms: list[_Geom], n_ch: int) -> tuple[list[_Geom], np.ndarray]:
    """Give each instance of a ``REFERENCE_VIA`` class the ring of its nearest ancestor
    of the named class, when that ancestor is in the view (its own ring otherwise);
    also returns the indices of the instances whose ring moved."""
    pairs = []
    for k, inst in enumerate(h.instances):
        want = REFERENCE_VIA.get(inst.cls)
        a = int(h.parent[k]) if want else -1
        while a >= 0 and h.instances[a].cls != want:
            a = int(h.parent[a])
        if a >= 0:
            pairs.append((k, a))
    if not pairs or not geoms:
        return geoms, np.zeros(0, dtype=np.int64)
    ring_k = np.concatenate([g.ring_k for g in geoms])
    ring_flat = np.concatenate([g.ring_flat for g in geoms])
    moved = np.array([k for k, _ in pairs], dtype=np.int64)
    new_k, new_f = [], []
    for k, a in pairs:
        f = ring_flat[ring_k == a]
        new_k.append(np.full(f.size, k, dtype=np.int64))
        new_f.append(f)
    out = []
    for g in geoms:
        keep = ~np.isin(g.ring_k, moved)
        out.append(g._replace(ring_k=g.ring_k[keep], ring_flat=g.ring_flat[keep]))
    e = np.zeros(0, dtype=np.int64)
    rk, rf = np.concatenate(new_k), np.concatenate(new_f)
    out.append(_Geom(e, e, np.zeros(0), rk, rf, e, np.zeros((0, n_ch))))
    return out, moved


def visibility(
    instances: Sequence[Instance],
    grid: Grid,
    channels: Mapping[str, Channel],
    lo: float = 3.0,
    hi: float = 5.0,
    *,
    imap: np.ndarray | None = None,
    simap: np.ndarray | None = None,
    own_contrast: Mapping[int, Mapping[str, np.ndarray]] | None = None,
) -> None:
    """Write ``snr_<channel>`` and ``visible_<channel>`` into every instance's attrs.

    Channels are evaluated together (one gather per channel for every instance,
    one partition for every reference). Instances whose box plus the ring and
    blur margins fits a 128 px window get their geometry in batches (an LM view of
    a film may label thousands of short wrinkles and flakes); larger ones one by
    one. ``imap`` reuses an instance map computed with ``min_line_px=1`` for these
    instances, ``simap`` their substrate instance map (``instance_map(...,
    classes=SUBSTRATE_CLASSES)``). A NaN SNR (verdict -1) means no in-frame reference.
    A substrate instance's ring is read on the substrate map (a support's
    background is the holes in it, which the film over them claims in ``imap``).
    ``own_contrast`` maps an instance id to, per channel, the expected electrons the
    instance adds on each of its pixels (aligned with its ``pixels``): its contrast
    is then that, not its pixels against its ring (module docstring).
    """
    if not (0.0 <= lo <= hi):
        raise ValueError(f"need 0 <= lo <= hi, got lo={lo}, hi={hi}")
    h = _Hierarchy(instances)
    for inst in h.instances:
        _check_grid(inst, grid)
    if imap is None:
        imap = _paint(h, grid, 1).reshape(grid.shape)
    if np.shape(imap) != grid.shape:
        raise ValueError(f"instance map has shape {np.shape(imap)}, expected {grid.shape}")
    if not channels:
        return
    if simap is None:
        simap = _paint(h, grid, 1, frozenset(SUBSTRATE_CLASSES))
    elif np.shape(simap) != grid.shape:
        raise ValueError(f"substrate map has shape {np.shape(simap)}, expected {grid.shape}")
    sub_idx = h.index_of(np.asarray(simap).ravel())
    lut = np.append(
        np.array([_SUB_CODE.get(i.cls, 0) for i in h.instances], dtype=np.uint8), np.uint8(0)
    )
    codes = lut[sub_idx]
    imap_idx = h.index_of(np.asarray(imap).ravel())
    names = list(channels)
    lams, variances, scales, groups = [], [], [], {}
    any_scale = any(channels[nm].scale is not None for nm in names)
    for c, name in enumerate(names):
        ch = channels[name]
        if np.shape(ch.expected_blurred) != grid.shape or np.shape(ch.variance_e) != grid.shape:
            raise ValueError(f"channel {name!r}: images must have the view's shape {grid.shape}")
        sharp = ch.expected_sharp is not None
        if sharp and np.shape(ch.expected_sharp) != grid.shape:
            raise ValueError(f"channel {name!r}: expected_sharp must have shape {grid.shape}")
        if ch.scale is not None and np.shape(ch.scale) != grid.shape:
            raise ValueError(f"channel {name!r}: scale must have shape {grid.shape}")
        blur = float(ch.blur_px)
        if not (math.isfinite(blur) and blur >= 0.0):
            raise ValueError(f"channel {name!r}: blur_px must be finite and >= 0")
        lams.append(np.asarray(ch.expected_sharp if sharp else ch.expected_blurred, np.float32))
        variances.append(np.maximum(np.asarray(ch.variance_e, np.float32), np.float32(_VAR_FLOOR)))
        if any_scale:
            s = np.ones(grid.shape, np.float32) if ch.scale is None else ch.scale
            scales.append(np.maximum(np.asarray(s, np.float32), np.float32(0.0)))
        groups.setdefault(blur if sharp and blur >= MIN_BLUR_PX else 0.0, []).append(c)
    n_ch = len(names)
    st = _Stack(
        np.stack(lams).reshape(n_ch, -1),
        np.stack(variances).reshape(n_ch, -1),
        np.stack(scales).reshape(n_ch, -1) if any_scale else None,
        {b: np.array(cs, dtype=np.intp) for b, cs in groups.items()},
        grid.shape,
    )
    transmits = [channels[nm].transmit for nm in names if channels[nm].transmit is not None]
    if transmits:
        tr = np.asarray(transmits[0], dtype=np.float64)
        if tr.shape != grid.shape:
            raise ValueError(f"transmit must have the view's shape {grid.shape}")
        st.tr64 = np.clip(tr, 0.0, 1.0).ravel()
    for c, name in enumerate(names):
        st.post[c], st.clip[c] = _channel_readout(name, channels[name])
    st.post_pad = max([0] + [_post_pad(p) for p in st.post if p is not None])
    blur_pad = max([0] + [_kernel(b).size // 2 for b in st.groups if b > 0.0])
    touched = [_touched(inst) for inst in h.instances]
    n = len(h.instances)
    lens = np.array([t[0].size for t in touched], dtype=np.int64)
    present = np.flatnonzero(lens)
    extent = np.zeros(n, dtype=np.int64)
    if present.size:
        flat = np.concatenate([touched[k][0] for k in present])
        rows = flat // grid.nx
        cols = flat - rows * grid.nx
        starts = np.concatenate([[0], np.cumsum(lens[present])[:-1]])
        extent[present] = 1 + np.maximum(
            np.maximum.reduceat(rows, starts) - np.minimum.reduceat(rows, starts),
            np.maximum.reduceat(cols, starts) - np.minimum.reduceat(cols, starts),
        )
    single: list[int] = []
    geoms: list[_Geom] = []
    todo = present
    # the 3 px ring first; instances whose ring is too thin retry at 12 px
    for ring_px in (RING_PX, RING_WIDE_PX):
        need = extent[todo] + 2 * max(ring_px, blur_pad)
        side = np.zeros(todo.size, dtype=np.int64)
        for s_ in reversed(_BATCH_SIDES):
            if s_ <= min(grid.nx, grid.ny):
                side[need <= s_] = s_
        single.extend(int(k) for k in todo[side == 0] if ring_px == RING_PX)
        retry: list[np.ndarray] = []
        for s_ in _BATCH_SIDES:
            members = todo[side == s_]
            per = max(1, _BATCH_ELEMENTS // (s_ * s_))
            for b0 in range(0, members.size, per):
                ks = members[b0 : b0 + per]
                geom, thin = _batch(h, ks, s_, grid, imap_idx, sub_idx, st, touched, ring_px)
                geoms.append(geom)
                retry.append(ks[thin])
        todo = np.concatenate(retry) if retry else np.zeros(0, np.int64)
        if ring_px == RING_PX:
            wide_side = np.zeros(todo.size, dtype=bool)
            need = extent[todo] + 2 * max(RING_WIDE_PX, blur_pad)
            for s_ in _BATCH_SIDES:
                wide_side |= (need <= s_) & (s_ <= min(grid.nx, grid.ny))
            single.extend(int(k) for k in todo[~wide_side])  # too big for a window
            todo = todo[wide_side]
    for k in single:
        own, wown, ring, s2, kap = _single(h, k, grid, imap_idx, sub_idx, st, *touched[k])
        geoms.append(
            _Geom(
                np.full(own.size, k, np.int64),
                own,
                wown,
                np.full(ring.size, k, np.int64),
                ring,
                np.array([k], np.int64),
                s2[None, :],
                True,
                None if kap is None else kap[None, :],
            )
        )
    own = _own_contrast_sums(h, names, st, codes, own_contrast)
    via, via_k = _rings_via(h, geoms, n_ch)
    if not via:
        snr = np.zeros((n, n_ch))
    else:
        snr = _score(n, via, st, codes, h.is_sub, own)
    if via_k.size:
        # a thinned window: the lower of its scores against the vacuum beside its
        # lamella and against its own frame, or the one that has a reference
        frame = _score(n, geoms, st, codes, h.is_sub, own)[via_k]
        a = snr[via_k]
        lower = np.where(np.isnan(frame), a, np.minimum(a, frame))
        snr[via_k] = np.where(np.isnan(a), frame, lower)
    absent = lens == 0
    snr[absent] = 0.0  # nothing in the view: invisible, not unknown
    for k, inst in enumerate(h.instances):
        for c, name in enumerate(names):
            value = float(snr[k, c])
            inst.attrs[f"snr_{name}"] = round(value, 4) if math.isfinite(value) else math.nan
            inst.attrs[f"visible_{name}"] = _verdict(value, lo, hi)


def instance_visibility(
    instances: Sequence[Instance],
    expected_blurred: np.ndarray,
    variance_e: np.ndarray,
    grid: Grid,
    channel: str,
    lo: float = 3.0,
    hi: float = 5.0,
    *,
    expected_sharp: np.ndarray | None = None,
    blur_px: float = 0.0,
    scale: np.ndarray | None = None,
    transmit: np.ndarray | None = None,
    post_blur_px: float = 0.0,
    fast_axis_lag1: float = 0.0,
    readout_var_e: float = 0.0,
    clip_e: tuple[float, float] | None = None,
    imap: np.ndarray | None = None,
    simap: np.ndarray | None = None,
) -> None:
    """Visibility of every instance in one channel (see :func:`visibility`); the keywords
    are :class:`Channel`'s fields, the filters after the noise and the readout range among
    them (without them the filters are taken as invertible and the range as unbounded)."""
    ch = Channel(
        expected_blurred, variance_e, expected_sharp, blur_px, scale, transmit,
        post_blur_px, fast_axis_lag1, readout_var_e, clip_e,
    )  # fmt: skip
    visibility(instances, grid, {channel: ch}, lo, hi, imap=imap, simap=simap)


__all__ = [
    "ABSENCE_CLASSES",
    "CLASS_INDEX",
    "COVER_CLAIM",
    "REFERENCE_VIA",
    "SUBSTRATE_CLASSES",
    "VACUUM_REFERENCE_CLASSES",
    "VOCABULARY",
    "VOCABULARY_VERSION",
    "Channel",
    "instance_map",
    "instance_table",
    "instance_visibility",
    "is_line",
    "semantic_map",
    "substrate_map",
    "visibility",
]
