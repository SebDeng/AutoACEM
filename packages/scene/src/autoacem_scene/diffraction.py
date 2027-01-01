"""Diffraction contrast from a local tilt field: bend contours and thickness fringes.

A crystal that bends rotates its lattice from place to place; where a set of
planes reaches the Bragg condition it sends electrons into a Bragg beam, and
where the contrast aperture stops that beam the bright-field image darkens. A
thinned FIB lamella bends under the stress of its Pt/C cap, its weld and its
FIB-damaged surface layers (gravity is negligible), so its bend
contours follow from its deflection. This module computes them per pixel from
the local lattice tilt, never paints them: given the crystal, its orientation,
the thickness and the tilt field, the contours fall where the physics puts
them.

Physics, per pixel and reflection g (column approximation, two-beam):

- Excitation error, the exact Ewald-sphere form for an incident wave vector k
  along the lab beam axis (|k| = K = 1/lambda): s_g = (K^2 - |k + g|^2) / (2K)
  = -(g_z + lambda |g|^2 / 2), positive when g lies inside the Ewald sphere
  (Williams & Carter's sign), with g_z the beam-axis component of g after the
  zone orientation AND the pixel's tilt, both applied as exact rotations (no
  small-angle expansion, so tilts of 15 degrees and more are fine).
- Two-beam dynamical theory with anomalous absorption (Hirsch, Howie, Nicholson,
  Pashley & Whelan, Electron Microscopy of Thin Crystals, 1977, ch. 8): the
  Howie-Whelan equations with the mean absorption removed,
      d phi_0 / dz = i pi q phi_g,   d phi_g / dz = i pi q phi_0 + 2 pi i s phi_g,
  q = (1 + iA) / xi_g, A = xi_g / xi'_g (``absorption_ratio``; ~0.1 is the
  usual value). With w = s xi_g, tau = t / xi_g, p = w^2 + 1 - A^2,
  D = sqrt(p^2 + 4 A^2), sigma = sqrt((D + p) / 2), mu = A / sigma,
  a2 = 2 pi tau sigma and b2 = 2 pi tau mu, their exact solution is
      T_g = |phi_g|^2 = (1 + A^2) (cosh b2 - cos a2) / (2 D),
      T_0 = |phi_0|^2 = (cosh b2 + cos a2) / 2 + (w / D)(sigma sinh b2 - mu sin a2)
                        + w^2 (cosh b2 - cos a2) / (2 D)
  (:func:`two_beam_intensities`). Without absorption T_0 = 1 - T_g and
  T_g = sin^2(pi t sqrt(s^2 + xi^-2)) / (1 + w^2), i.e. sin^2(pi t / xi) at
  s = 0. With absorption three things appear that the bright field shows:
  the rocking curve is ASYMMETRIC (the odd term: for s > 0 the weakly absorbed
  Bloch wave dominates and the crystal transmits more, for s < 0 less); the
  pair's total N = T_0 + T_g differs from 1 (anomalous absorption: at s = 0,
  N = cosh(2 pi A tau), the Borrmann gain of a thick crystal at Bragg); and
  far from Bragg T_0 - 1 tends to sign(w) 2 pi A tau / |w| (the dominant Bloch
  wave's extra or missing absorption falls off only as 1 / |w|). All of it is
  relative to the off-Bragg level, because the mean absorption is the phase
  tables' business (``phasetable``; integration note 1).
- The symmetric share I_g = T_g / (T_g + <T_0>), with <T_0> the average of T_0
  over +s and -s (:func:`two_beam`), is the earlier, simpler model: symmetric
  in s, in [0, 1], 1/2 at s = 0 in thick crystals. It is exact without
  absorption, kept as ``bf_model="symmetric"``, and used by the STEM path
  (below). With absorption it is wrong for the bright field from about one
  extinction distance on (A = 0.1, relative to off Bragg):
  at tau = 1, w = -1 / +1 the textbook gives 0.31 / 0.92 where it gives
  0.55 / 0.55, and from tau ~ 2 on it draws a dark contour at s = 0
  (0.76 at tau = 2) where the textbook has a bright one (1.45).
- Several reflections at once (both models): per reflection j the pair's share
  e_j = T_g / N_j (``"symmetric"``: e_j = I_g, N_j = 1) and norm N_j. The
  shares combine as independent channels: the transmitted beam keeps
  prod_j (1 - e_j), and the loss L = 1 - prod_j (1 - e_j) is shared in
  proportion to e_j (D_j = e_j L / sum e), so B = 1 - sum_{outside} D_j lies
  in [0, 1]. The norms multiply like independent filters of the transmitted
  beam, N = prod_j N_j, so the bright and dark 1/|w| tails of different
  reflections balance, but N never exceeds the largest single two-beam gain,
  max(1, max_j N_j): a gain is the weakly absorbed Bloch wave escaping the
  mean absorption, and the gains of reflections excited together are not
  independent (the plain product gave x130 for Au [001] at 120 nm and far
  more in a micrometre-thick frame near a zone axis). (Dropping all gains but
  the largest while compounding the losses instead was tried and rejected: it
  darkened a 120 nm Si lamella's mean from 0.73 to 0.48.) The bright-field
  factor is N B: one reflection outside the acceptance gives exactly T_0, one
  inside exactly T_0 + T_g, and any number outside exactly prod_j T_0,j as
  long as at most one of them gains. Without absorption N = 1 and both models
  coincide. Near a zone axis, where many beams are strong together, this is a
  stand-in for many-beam theory, not a replacement.
- Borrmann gain (``borrmann``): N B exceeds 1 on the bright side of a contour
  (by 2 pi A tau / |w| far out, so ~10% at tau = 1 and |w| ~ 6) and at Bragg
  in thick crystals (cosh(2 pi A tau) / 2 at s = 0: 1.1 at tau = 1, 6 at
  tau = 5). That is physics relative to the off-Bragg level, but multiplied by
  an amorphous-model transmission that loses fewer electrons than the crystal
  absorbs (a large acceptance) it can exceed the incident beam. By default
  (``borrmann=False``) the factors are therefore clipped to [0, 1]: positions,
  the dark side and the s = 0 brightness of thick crystals keep their sign,
  the bright halo above 1 is cut off. The cost: the s > 0 side of a contour
  sits above 1 from ~0.6 xi on (at w = +1) and turns flat white, its
  fringes with it, as do the s = 0 fringes beyond ~2 xi; and the mean
  darkens (a bent Si [011] lamella, 120 nm, 300 kV, +-25 mrad of tilt:
  0.73 / 0.77 / 0.88 / 0.91 clipped against 0.81 / 0.87 / 1.06 / 1.11
  unclipped at 8 / 12 / 20 / 30 mrad acceptance, 2026-10-14).
  ``borrmann=True`` keeps the gain, bounded per pixel by the largest
  two-beam gain present (of order exp(2 pi A t / xi): 1.7 in that lamella,
  ~8 in 120 nm Au, ~650 in 1 um of Si); the caller then owns the bound on
  the product with the phase tables (integration note 1).
- TEM (``bend_contrast``): a reflection whose Bragg angle 2 theta_B lies
  inside the contrast acceptance passes the aperture with the transmitted
  beam (it shows through N only); the others are lost from bright field. The
  factor multiplies the crystalline phase's transmitted fraction (integration
  note 1). The illumination is parallel; a convergent LM beam would blur the
  contours (integration note 7).
- STEM (``stem_bend_factors``): the probe's incident directions fill a disc of
  semi-angle alpha. The two-beam response depends only on the component
  kappa_par of the incident direction along g's transverse direction (s =
  s0 - |g_perp| kappa_par, s0 the axial excitation error), so the disc is
  integrated exactly along each chord perpendicular to g (chord-annulus
  intersections) and by a midpoint rule across chords (in phi, kappa_par =
  alpha sin(phi), which keeps the disc's square-root edge smooth), with at
  least K = ``n_directions`` chords, raised automatically until the chords are
  four times finer than the table's s grid (so a narrow contour is never
  replicated K times; K = 1 and K = 4096 then agree to 1e-4). An electron
  diffracted from incident direction kappa leaves at kappa + lambda g_perp
  and is counted by whichever annulus (scaled by 1 / cl_scale, displaced by
  the descan offset) contains that direction; the transmitted one at kappa.
  Per reflection this is a convolution in s, tabulated once per call on an
  (s0, tau) grid of fixed step (tau = t / xi up to ~16, beyond which a
  fringe-averaged row stands in, so one thick pixel never coarsens the grid of
  the others) and gathered per pixel, so the per-pixel cost does not grow
  with K. Reflections are combined additively (different incident directions
  excite different reflections), with the total Bragg loss capped at 1.
  STEM uses the symmetric share: the redistribution between rings is what it
  models, and the asymmetric transmitted beam averages over the disc. At this
  column's survey geometry (alpha 30 mrad, BF-S 0-9.8 mrad, DF-S
  10.1-51.7 mrad, HAADF 61-200 mrad, 300 kV) the HAADF ring is untouched
  (Bragg beams of the default reflections, |g| <= 0.75 1/A, leave at
  2 theta_B <= 15 mrad, so even the disc's edge plus 2 theta_B stays below
  61 mrad), and BF-S and DF-S change weakly: one Si 220 reflection at 150 nm
  moves at most 1.7% of the beam between them (only a chord of the disc is at
  Bragg, and its Bragg beam lands inside the same disc), and a Friedel pair
  +-g nearly cancels (< 1e-4): the Bragg beam of each pair member lands on the
  other's Bragg chord, so the electrons are swapped, not lost. The pair's
  contrast survives only where 2 theta_B exceeds what the disc can return
  (lower high tension, larger g, alpha < 2 theta_B) or where the probe and
  detectors are not concentric. Orientation-dependent channelling into high
  angles (zone-axis HAADF contrast) is many-beam physics and is not modelled;
  the anomalous absorption it would feed is estimated below 1% of the beam at
  alpha = 30 mrad.

Conventions, and why:

- Lab frame: z is the electron propagation direction; x and y are the view's
  columns and rows (``types.Grid``), so a world-frame orientation must be
  brought into the view first (:func:`orientation_in_view`).
- ``orientation`` (3, 3) maps crystal Cartesian vectors (``crystals``' frame)
  to the lab: v_lab = U @ v_crys. :func:`orientation_from_zone` puts the zone
  axis [uvw] along +z (electron travel; Williams & Carter's B points the other
  way, which changes nothing for the centrosymmetric crystals of
  ``crystals.CRYSTALS`` nor for two-beam intensities, by Friedel's law).
- Per-pixel tilt: (tilt_x_rad, tilt_y_rad) rotate the crystal, on top of the
  orientation, by T = R_x(-tilt_y) R_y(tilt_x): a positive tilt_x turns the
  crystal's local normal towards +x, a positive tilt_y towards +y. For a plate
  whose mid-plane is deflected by h(x, y) along +z (the beam direction), pure
  bending rotates the lattice with the normal, so tilt_x = -dh/dx and
  tilt_y = -dh/dy (:func:`tilt_from_height`). In-plane twist about z changes
  no excitation error to first order and is not modelled.
- Units: s in 1/angstrom, xi and thickness inside the kernels in angstrom
  (crystallography's unit), the public thickness in nm (the phases' unit,
  ``materials``), angles in rad. A thickness of +inf is held at 1 mm (opaque
  long before); NaN is refused, like a NaN tilt (0 is vacuum).
- Float32 for all per-pixel work, vectorised and processed in chunks of
  pixels; STEM tables are built in float64 and stored as float32.

The default reflection set (:func:`default_reflections`), and why: every allowed
reflection up to a |g| that reaches ``DEFAULT_G_BAND_INV_A`` beyond the
acceptance edge (so reflections outside a large acceptance exist at all), cut
first to those the tilt range brings within ``REACH_MARGIN_W`` rocking-curve
widths of Bragg, and only then capped: the reflections outside the acceptance
by extinction distance, shortest first (strongest and widest contours), at
``DEFAULT_MAX_REFLECTIONS``; those inside likewise at ``DEFAULT_MAX_INSIDE``
(they act through N and the normalisation only). Caps keep whole groups of
equal xi, so a family is never split. An earlier version capped before the
reach cut at |g| <= 0.75 1/A, which left no reflection outside acceptances
above ~10 mrad (Si) or ~14 mrad (Au) at 300 kV, and so no bend contours at
all across most of a 0.5-30 mrad acceptance prior
(``tests/test_diffraction.py`` now guards it).

API:

- ``orientation_from_zone(crystal, zone_uvw, inplane_rad=0.0)`` -> (3, 3).
- ``tilt_matrix(tilt_x_rad, tilt_y_rad)`` -> (3, 3); ``tilt_rows(tilt_x_rad,
  tilt_y_rad)`` -> the lab-z row of the per-pixel tilt matrix as three float32
  arrays; ``tilt_from_height(height_m, pixel_m)`` -> (tilt_x, tilt_y);
  ``orientation_in_view(orientation, grid)``.
- ``excitation_errors(reflections, orientation, tilt_x_rad, tilt_y_rad, ht_v)``
  -> float32 (n_refl, *shape), 1/angstrom.
- ``two_beam_intensities(s, xi_a, thickness_a, absorption_ratio=0.1)`` ->
  (T_0, T_g); ``two_beam(s, xi_a, thickness_a, absorption_ratio=0.1)`` -> the
  symmetric share I_g.
- ``reachable_reflections(reflections, orientation, max_tilt_rad)`` and
  ``default_reflections(crystal, ht_v, orientation, max_tilt_rad,
  acceptance_rad=None, ...)``.
- ``bend_contrast(crystal, orientation, ht_v, thickness_nm, tilt_x_rad,
  tilt_y_rad, acceptance_rad, reflections=None, absorption_ratio=0.1,
  mode="TEM", *, bf_model="dynamical", borrmann=False, return_df=True)`` ->
  (bf_factor float32, df dict hkl -> float32).
- ``stem_bend_factors(crystal, orientation, ht_v, thickness_nm, tilt_x_rad,
  tilt_y_rad, alpha_rad, detectors, cl_scale=1.0, *, reflections=None,
  absorption_ratio=0.1, n_directions=64, descan_offset_rad=0.0)`` -> dict
  channel -> float32 additive change of the coherent beam's fraction on that
  detector.

Speed (one core of a 2026 laptop):
``bend_contrast`` at 512^2 with 12 reflections takes 28 ms with the dynamical
model (18 ms symmetric; ``return_df=False`` saves ~1 ms and one map per
reflection); each reflection adds ~2.3 ms at 512^2. The default set on a bent
Si [011] field (+-25 mrad, 300 kV) holds 16 reflections at 3-5 mrad
acceptance (37 ms) and 22 at 12-30 mrad (50 ms); its caps (16 outside + 8
inside, whole groups) bound it. ``stem_bend_factors`` with 12 reflections and
the three survey detectors takes ~50 ms (70-80 ms under load), of which
~15 ms build the per-reflection tables.

Integration notes (what a caller does; ``contours`` and ``worlds/lamella_bending.py`` do:
note 1 with the gain
kept, the anomalous absorption tied to the phase tables' mean absorption at the
acceptance (``mean_absorption_per_nm``: with no objective aperture A = 0.1 had made it
3.6-8 times the mean), the compounded anomalous loss bounded (``anomalous_loss_bound``)
and the product bounded at the open level as a guard; note 2 behind a reflection cap that
is 0 by default, less the deltas' own orientation average; notes 3-6 as written; note 7
not yet; and, beyond them, the Bragg images of reflections inside the acceptance
displaced by the image's defocus, ``contours``):

1. TEM: for a pixel holding a crystalline phase of thickness t (its amount,
   nm), multiply that phase's transmitted fraction by ``bf_factor``. With one
   crystal over an amorphous support: I = tem_signal(table, amounts, opaque)
   * bf_factor is close enough (the support's own scattering is unchanged by
   Bragg diffraction to first order). If ``borrmann=True``, the phase
   tables' mean loss must cover the anomalous gain, and the amorphous model
   does not at large acceptances (Si at 30 mrad keeps ~0.8 of the beam at
   250 nm, while 1 um of Si at Bragg gains up to ~650): either clip the
   product at the unscattered level, or multiply by the crystal's own mean
   absorption exp(-2 pi A t / xi_min) (A_0 >= A is what makes the pair
   dissipative, so N B times it stays below 1 rigorously). Double count:
   ``phasetable`` already removes the
   crystal's elastic scattering beyond the acceptance as if it were amorphous,
   and the orientation-averaged Bragg loss is part of that. Sized for Si at
   300 kV, all 536 reflections with |g| <= 1.6 1/A, 4000 uniformly random beam
   directions, 50-250 nm (400 random rotations of the symmetric model
   agree): the mean bf_factor is 0.88-0.92 at 3-10 mrad
   acceptance (symmetric 0.87-0.92) and 0.95-0.99 at 30 mrad (symmetric
   0.995; unclipped 1.00-1.08), so crystalline regions come out ~10% too dark
   on average at small acceptances. Fix: divide by the orientation average of
   ``bf_factor`` for the same crystal, high tension, acceptance and model, a
   cheap 1-D table in thickness. Random directions are tilts, since
   ``tilt_rows`` covers the sphere: with the identity orientation, tilt_x
   uniform in (-pi, pi] and tilt_y = arcsin(uniform(-1, 1)), one
   ``bend_contrast`` call with a fixed reflection list computes it (< 1 s).
2. STEM: per channel d, add clear * exp(-M) * delta_d to
   ``phasetable.stem_signal``'s output, M = sum_p a_p mu_p (``StemTable.mu``):
   only the coherent, unscattered electrons (the n = 0 term, whose disc
   fraction is K_d) Bragg-diffract. As a factor on that term:
   (K_d + delta_d) / K_d where K_d > 0.
3. The FIB half-grid world supplies thickness (nm), the deflection h (m,
   along the beam) and the masks; ``tilt_from_height(h, grid.pixel_m)`` gives
   the tilts in the view frame; ``orientation_in_view`` turns the lamella's
   world-frame orientation into the view frame (rotation and mirror of the
   grid). A mirrored view gives an improper matrix, which every function here
   accepts: it is only ever applied to vectors. The mechanics module of the
   parallel branch (``mechanics.solve_plate``) returns tilt_x = arctan(dw/dx)
   (the surface rising along +x), the opposite sign of this module's tilt
   (the normal turning towards +x): with the plate's +z along the beam, pass
   -tilt (or ``tilt_from_height(w)``); with +z against the beam, w -> -w,
   which flips the sign back (and any in-plane mirror of the lamella frame
   flips that axis' component again).
4. ``thickness_nm`` is the CRYSTALLINE core only: subtract the amorphous FIB
   damage layers on both faces and any Pt/C cap or redeposit over the window
   (they scatter, but as amorphous phases in the phase tables).
5. ``materials.Phase`` has no link to a :class:`~.crystals.Crystal`; the
   integration either adds one or keeps a phase-key -> crystal map in the world.
6. A preset needs priors for ``absorption_ratio`` (0.05-0.15), the zone (or a
   random orientation), the ``borrmann`` choice, and optionally the default
   set's caps (``DEFAULT_MAX_REFLECTIONS``, ``DEFAULT_MAX_INSIDE``) as a
   speed/fidelity knob.
7. TEM here is parallel illumination. A convergent LM beam of semi-angle
   beta averages each contour over beta (blurring contours narrower than
   beta); the STEM path's chord average over the illumination disc is the
   template if that matters.

Deviations from a full treatment, on purpose: two-beam per reflection (no
many-beam Bloch waves, no systematic-row coupling); the diffracted beam's exit
angle is taken at the Bragg condition (the s dependence of its direction is
below 1e-4 rad); in STEM the per-pixel tilt moves s0 but not g's transverse
direction (a second-order change of where a Bragg beam lands); reflections
that never come within ``REACH_MARGIN_W`` rocking-curve widths of Bragg are
dropped from the default set (each would add a smooth darkening below
1 / (1 + REACH_MARGIN_W^2), 1%, in the symmetric model, and an odd-in-s tail
below 2 pi A tau / REACH_MARGIN_W in the dynamical one, which a Friedel pair
far from Bragg cancels to first order, their s having opposite signs); in
STEM, the far tails beyond |w| = 15 are dropped (about 0.2% per reflection).
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from .crystals import Crystal, Reflections, direct_basis, low_order_reflections
from .scattering import wavelength_a
from .types import Grid, Mode, StemDetector

#: The two bright-field models (module docstring): textbook asymmetric, or the ±s-symmetric share.
BfModel = Literal["dynamical", "symmetric"]

#: Default |g| range when no acceptance is given (STEM), and the floor of the TEM range, 1/A:
#: d >= 1.33 A holds the reflections whose contours dominate (Si 111/220/311/400, fcc 111-220).
DEFAULT_G_MAX_INV_A = 0.75
#: TEM default: the |g| range reaches this far beyond the acceptance edge, 1/A (about 15 mrad
#: of scattering angle at 300 kV): enough for the strongest few shells outside the aperture.
DEFAULT_G_BAND_INV_A = 0.75
#: Default cap on reflections outside the acceptance (TEM) or on all (STEM), shortest xi first.
DEFAULT_MAX_REFLECTIONS = 16
#: Default cap on reflections inside the acceptance (TEM), shortest xi first.
DEFAULT_MAX_INSIDE = 8
#: A reflection is "reachable" if the tilt range brings it within this many
#: rocking-curve half-widths (|w| = |s| xi) of the Bragg condition.
REACH_MARGIN_W = 10.0
#: The default |g| range never exceeds this, 1/A (d = 0.33 A; beyond it the Debye-Waller
#: factor and f(g) leave only reflections with xi of micrometres).
_G_MAX_CAP_INV_A = 3.0
#: Pixels per chunk of the per-pixel kernels (cache-sized; measured flat 16k-256k).
_CHUNK = 65536
#: Cap on the running product of the per-reflection norms: times one more norm
#: (<= cosh(_BETA_CAP), 5.3e12) it stays inside float32's range (3.4e38). The product is then
#: bounded by the largest single norm anyway, which never exceeds 5.3e12.
_NORM_CAP = 1.0e25
#: Thickness that stands in for +inf, nm (1 mm: opaque long before).
_MAX_THICKNESS_NM = 1.0e6
#: Cap on the anomalous-absorption exponent b2 = 2 pi tau A / sigma (cosh b2 ~ 5e12): keeps
#: float32 finite for absurd thicknesses; such a pixel transmits nothing anyway.
_BETA_CAP = 30.0

#: STEM tables: the s0 window holds |w| <= _STEM_W_CUT beyond the probe's reach.
_STEM_W_CUT = 15.0
#: STEM tables: s step <= 1/8 of the rocking curve (1 / xi) and of its fringes (1 / t),
#: so linear interpolation of the unsmoothed curve errs by <~2% (worst case, alpha -> 0).
_STEM_STEPS_PER_PERIOD = 8.0
#: STEM tables: tau = t / xi step, fixed; the interpolation error is ~ pi^2 dtau^2 / 2 (0.5%).
_STEM_DTAU = 1.0 / 32.0
_STEM_MAX_S = 4096
#: STEM tables: rows (tau up to (_STEM_MAX_TAU - 3) dtau ~ 15.9, plus a fringe-averaged row).
_STEM_MAX_TAU = 512
#: Above this thickness (in units of xi) the s = 0 fringes are damped to below
#: this fraction by the anomalous absorption, and the table holds its last row.
_STEM_FRINGE_FLOOR = 1e-4
#: Thicker pixels than the table use the mean of its last _STEM_THICK_WINDOW xi (8 fringe
#: periods at s = 0; the disc average washes the finer s fringes of thick pixels out).
_STEM_THICK_WINDOW = 8.0
#: A disc spanning less than this many rocking-curve widths (alpha |g_perp| xi)
#: moves as a whole: the response is evaluated per pixel, without a table.
_STEM_NARROW = 0.25


# --------------------------------------------------------------------------- orientation


def _rot_z(phi: float) -> np.ndarray:
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def orientation_from_zone(
    cr: Crystal, zone_uvw: Sequence[float], inplane_rad: float = 0.0
) -> np.ndarray:
    """The rotation (3, 3) taking crystal vectors to the lab with [uvw] along the beam (+z).

    ``zone_uvw`` is a direct-lattice direction u a1 + v a2 + w a3. Before the
    in-plane turn, lab +x is the projection of the crystal's Cartesian +x (its
    +y if +x lies within ~25 degrees of the zone) onto the plane normal to the
    zone; ``inplane_rad`` then turns the crystal counter-clockwise about +z.
    For a cubic crystal on [001] the 100 direction lies along +x at 0.
    """
    z = np.asarray(zone_uvw, dtype=np.float64) @ direct_basis(cr)
    nz = float(np.linalg.norm(z))
    if not nz > 0.0:
        raise ValueError("zone_uvw must not be 000")
    zhat = z / nz
    ref = np.array([1.0, 0.0, 0.0]) if abs(zhat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    xhat = ref - float(ref @ zhat) * zhat
    xhat /= np.linalg.norm(xhat)
    yhat = np.cross(zhat, xhat)
    return _rot_z(float(inplane_rad)) @ np.stack([xhat, yhat, zhat])


def tilt_matrix(tilt_x_rad: float, tilt_y_rad: float) -> np.ndarray:
    """T = R_x(-tilt_y) R_y(tilt_x) (3, 3): the per-pixel tilt applied after the orientation.

    A positive ``tilt_x_rad`` turns the crystal's local normal (+z) towards +x;
    a positive ``tilt_y_rad`` towards +y.
    """
    cx, sx = math.cos(tilt_x_rad), math.sin(tilt_x_rad)
    cy, sy = math.cos(tilt_y_rad), math.sin(tilt_y_rad)
    r_y = np.array([[cx, 0.0, sx], [0.0, 1.0, 0.0], [-sx, 0.0, cx]])
    r_x = np.array([[1.0, 0.0, 0.0], [0.0, cy, sy], [0.0, -sy, cy]])
    return r_x @ r_y


def tilt_rows(tilt_x_rad: Any, tilt_y_rad: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The lab-z row (rx, ry, rz) of :func:`tilt_matrix` per pixel, float32, broadcast.

    The beam-axis component of a tilted lab vector v is rx vx + ry vy + rz vz,
    with rx = -sin(tx) cos(ty), ry = -sin(ty), rz = cos(tx) cos(ty): exact, any
    tilt (tx in (-pi, pi] and ty in [-pi/2, pi/2] reach every beam direction).
    """
    tx = np.asarray(tilt_x_rad, dtype=np.float32)
    ty = np.asarray(tilt_y_rad, dtype=np.float32)
    tx, ty = np.broadcast_arrays(tx, ty)
    cy = np.cos(ty)
    return (
        (-np.sin(tx) * cy).astype(np.float32),
        (-np.sin(ty)).astype(np.float32),
        (np.cos(tx) * cy).astype(np.float32),
    )


def tilt_from_height(height_m: Any, pixel_m: float) -> tuple[np.ndarray, np.ndarray]:
    """(tilt_x_rad, tilt_y_rad) float32 of a plate deflected by ``height_m`` along the beam.

    Pure bending rotates the lattice with the plate's normal (-dh/dx, -dh/dy, 1),
    so tilt_x = -dh/dx and tilt_y = -dh/dy (small-slope; central differences,
    one-sided at the edges). Columns are +x and rows +y, as in ``types.Grid``.
    A deflection measured AGAINST the beam flips both signs.
    """
    h = np.asarray(height_m, dtype=np.float64)
    if h.ndim != 2:
        raise ValueError("height_m must be a 2-D (ny, nx) array")
    if not pixel_m > 0.0:
        raise ValueError("pixel_m must be positive")
    if min(h.shape) < 2:
        raise ValueError("height_m needs at least 2 pixels each way")
    dh_dy, dh_dx = np.gradient(h, float(pixel_m))
    return (-dh_dx).astype(np.float32), (-dh_dy).astype(np.float32)


def orientation_in_view(orientation: np.ndarray, grid: Grid) -> np.ndarray:
    """A world-frame (stage) orientation expressed in the view frame of ``grid``.

    The view's (u, v) map to the world through the grid's rotation and mirror
    (``Grid.pixel_to_world``); this applies the inverse to the lab x, y axes:
    U_view = M R_z(-rotation) U_world, M = diag(1, -1, 1) for a mirrored view.
    """
    out = _rot_z(-grid.rotation_rad) @ np.asarray(orientation, dtype=np.float64)
    if grid.mirror:
        out = np.diag([1.0, -1.0, 1.0]) @ out
    return out


def _lab_vectors(reflections: Reflections, orientation: np.ndarray) -> np.ndarray:
    u = np.asarray(orientation, dtype=np.float64)
    if u.shape != (3, 3):
        raise ValueError("orientation must be a (3, 3) matrix")
    return reflections.g @ u.T


# --------------------------------------------------------------------------- excitation errors


def excitation_errors(
    reflections: Reflections,
    orientation: np.ndarray,
    tilt_x_rad: Any,
    tilt_y_rad: Any,
    ht_v: float,
) -> np.ndarray:
    """s_g per reflection and pixel, float32 (n_refl, *shape), 1/angstrom.

    The exact Ewald form s = (K^2 - |k + g|^2) / (2K) = -(g_z + lambda g^2 / 2),
    k along the lab beam axis, g rotated by the orientation and then by each
    pixel's :func:`tilt_matrix`; positive inside the Ewald sphere.
    """
    v = _lab_vectors(reflections, orientation)
    rx, ry, rz = tilt_rows(tilt_x_rad, tilt_y_rad)
    half_lg2 = 0.5 * wavelength_a(ht_v) * np.einsum("ij,ij->i", reflections.g, reflections.g)
    out = np.empty((len(reflections), *rx.shape), dtype=np.float32)
    for j in range(len(reflections)):
        vx, vy, vz = (np.float32(c) for c in v[j])
        out[j] = -(rx * vx + ry * vy + rz * vz + np.float32(half_lg2[j]))
    return out


# --------------------------------------------------------------------------- two-beam


def _check_absorption(absorption_ratio: float) -> float:
    a = float(absorption_ratio)
    if not 0.0 <= a < 1.0:
        raise ValueError("absorption_ratio (xi_g / xi'_g) must lie in [0, 1)")
    return a


def _float_inputs(
    s: Any, xi_a: Any, thickness_a: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.dtype]:
    """(w, tau, finite xi, safe xi, dtype) for the two-beam functions; float32 unless any is f64."""
    dtype = np.result_type(np.asarray(s), np.asarray(xi_a), np.asarray(thickness_a), np.float32)
    if dtype not in (np.float32, np.float64):
        dtype = np.dtype(np.float64)
    s_arr = np.asarray(s, dtype=dtype)
    xi = np.asarray(xi_a, dtype=dtype)
    t = np.maximum(np.asarray(thickness_a, dtype=dtype), 0)
    finite = np.isfinite(xi) & (xi > 0)
    xi_safe = np.where(finite, xi, 1)
    return s_arr * xi_safe, t / xi_safe, finite, xi_safe, np.dtype(dtype)


def two_beam(s: Any, xi_a: Any, thickness_a: Any, absorption_ratio: float = 0.1) -> np.ndarray:
    """The symmetric diffracted share I_g of the two-beam pair (module docstring), broadcast.

    ``s`` excitation error (1/A), ``xi_a`` extinction distance (A; inf gives 0),
    ``thickness_a`` (A, negative counts as 0), ``absorption_ratio`` A = xi_g /
    xi'_g. I_g = T_g / (T_g + <T_0>_{+-s}): symmetric in s and in [0, 1].
    Computed in float64 if any input is float64, else float32. Without
    absorption it is sin^2(pi t sqrt(s^2 + xi^-2)) / (1 + (s xi)^2) exactly.
    """
    a = _check_absorption(absorption_ratio)
    w, tau, finite, _, dtype = _float_inputs(s, xi_a, thickness_a)
    f = _two_beam_w(w, (2.0 * math.pi) * tau, a)
    return np.where(finite, f, 0).astype(dtype, copy=False)


def _two_beam_w(w: np.ndarray, tt: np.ndarray, a: float) -> np.ndarray:
    """I_g from w = s xi and tt = 2 pi t / xi (allocating; any float dtype)."""
    w2 = w * w
    p = w2 + (1.0 - a * a)
    d = np.sqrt(p * p + 4.0 * a * a)
    sig = np.sqrt(0.5 * (d + p))
    r = np.cos(tt * sig)
    if a > 0.0:
        e = np.exp(-(tt * a) / sig)
        r = r * (2.0 * e / (1.0 + e * e))
    one_m = 1.0 - r
    return (1.0 + a * a) * one_m / ((1.0 + a * a + w2) * one_m + d * (1.0 + r))


def two_beam_intensities(
    s: Any, xi_a: Any, thickness_a: Any, absorption_ratio: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """(T_0, T_g): the textbook two-beam intensities with the mean absorption removed, broadcast.

    The exact solution of the Howie-Whelan equations with anomalous absorption
    (module docstring): T_0 = |phi_0|^2 (the bright field, asymmetric in s,
    brighter for s > 0) and T_g = |phi_g|^2 (the dark field, symmetric), both
    relative to the off-Bragg level, so T_0 + T_g = 1 only without absorption.
    ``xi_a`` = inf (a forbidden reflection) gives (1, 0); thickness in A,
    negative counts as 0. float64 if any input is float64, else float32.
    """
    a = _check_absorption(absorption_ratio)
    w, tau, finite, _, dtype = _float_inputs(s, xi_a, thickness_a)
    w2 = w * w
    p = w2 + (1.0 - a * a)
    d = np.sqrt(p * p + 4.0 * a * a)
    sig = np.sqrt(0.5 * (d + p))
    a2 = (2.0 * math.pi) * tau * sig
    b2 = np.minimum((2.0 * math.pi * a) * tau / sig, _BETA_CAP)
    ch, sh = np.cosh(b2), np.sinh(b2)
    ca, sa = np.cos(a2), np.sin(a2)
    half_diff = 0.5 * (ch - ca)
    t_g = (1.0 + a * a) * half_diff / d
    t_0 = 0.5 * (ch + ca) + (w / d) * (sig * sh - (a / sig) * sa) + w2 * half_diff / d
    t_0 = np.where(finite, np.maximum(t_0, 0), 1).astype(dtype, copy=False)
    t_g = np.where(finite, t_g, 0).astype(dtype, copy=False)
    return t_0, t_g


class _Kernel:
    """In-place float32 evaluation of the two-beam models on one chunk of pixels."""

    def __init__(self, n: int, a: float) -> None:
        self.a = a
        self.w2 = np.empty(n, np.float32)
        self.d = np.empty(n, np.float32)
        self.sig = np.empty(n, np.float32)
        self.c = np.empty(n, np.float32)
        self.e = np.empty(n, np.float32)
        self.tmp = np.empty(n, np.float32)
        self.sn = np.empty(n, np.float32)
        self.sh = np.empty(n, np.float32)
        self.w = np.empty(n, np.float32)

    def excitation(
        self,
        rows: tuple[np.ndarray, np.ndarray, np.ndarray],
        v: np.ndarray,
        half_lg2: float,
        n: int,
    ) -> np.ndarray:
        """s (1/A) into self.w[:n] from the tilt rows of the chunk and the lab vector v."""
        w, tmp = self.w[:n], self.tmp[:n]
        rx, ry, rz = rows
        np.multiply(rz, np.float32(v[2]), out=w)
        np.multiply(rx, np.float32(v[0]), out=tmp)
        w += tmp
        np.multiply(ry, np.float32(v[1]), out=tmp)
        w += tmp
        w += np.float32(half_lg2)
        np.negative(w, out=w)
        return w

    def _sigma(self, s: np.ndarray, xi: float, n: int) -> None:
        """w (in s), w^2, p (tmp), D and sigma for the chunk."""
        a = self.a
        w2, d, sig, tmp = self.w2[:n], self.d[:n], self.sig[:n], self.tmp[:n]
        s *= np.float32(xi)  # w
        np.multiply(s, s, out=w2)
        np.add(w2, np.float32(1.0 - a * a), out=tmp)  # p
        np.multiply(tmp, tmp, out=d)
        d += np.float32(4.0 * a * a)
        np.sqrt(d, out=d)
        np.add(d, tmp, out=sig)
        sig *= np.float32(0.5)
        np.sqrt(sig, out=sig)

    def share(self, s: np.ndarray, xi: float, two_pi_t: np.ndarray, out: np.ndarray) -> None:
        """out = symmetric I_g for excitation errors s (overwritten) at thickness 2 pi t (A)."""
        n = len(out)
        a = self.a
        self._sigma(s, xi, n)
        w2, d, sig, c, e, tmp = (
            b[:n] for b in (self.w2, self.d, self.sig, self.c, self.e, self.tmp)
        )
        np.multiply(two_pi_t, sig, out=c)
        c *= np.float32(1.0 / xi)
        np.cos(c, out=c)  # r without absorption
        if a > 0.0:
            np.divide(two_pi_t, sig, out=e)
            e *= np.float32(-a / xi)
            np.exp(e, out=e)
            np.multiply(e, e, out=tmp)
            tmp += np.float32(1.0)
            np.divide(e, tmp, out=e)
            e *= np.float32(2.0)  # sech
            c *= e  # r
        np.subtract(np.float32(1.0), c, out=tmp)  # 1 - r
        w2 += np.float32(1.0 + a * a)
        w2 *= tmp
        c += np.float32(1.0)
        c *= d
        w2 += c  # denominator
        np.multiply(tmp, np.float32(1.0 + a * a), out=out)
        out /= w2

    def pair(
        self,
        s: np.ndarray,
        xi: float,
        two_pi_t: np.ndarray,
        share_out: np.ndarray,
        norm_out: np.ndarray,
    ) -> None:
        """Dynamical pair: share_out = T_g / N, norm_out = N = T_0 + T_g (needs A > 0).

        Same closed form as :func:`two_beam_intensities`, in place. cosh and
        sinh come from one expm1 (exact for small b2, where exp would cancel).
        """
        n = len(share_out)
        a = self.a
        self._sigma(s, xi, n)
        w2, d, sig, c, e, tmp, sn, sh = (
            b[:n] for b in (self.w2, self.d, self.sig, self.c, self.e, self.tmp, self.sn, self.sh)
        )
        np.multiply(two_pi_t, sig, out=c)
        c *= np.float32(1.0 / xi)  # a2 = 2 pi tau sigma
        np.sin(c, out=sn)
        np.cos(c, out=c)
        np.divide(two_pi_t, sig, out=e)
        e *= np.float32(a / xi)  # b2 = 2 pi tau A / sigma
        np.minimum(e, np.float32(_BETA_CAP), out=e)
        np.expm1(e, out=e)  # E - 1, E = exp(b2)
        np.add(e, np.float32(1.0), out=tmp)
        np.reciprocal(tmp, out=tmp)  # 1 / E
        np.add(tmp, np.float32(1.0), out=sh)
        sh *= e
        sh *= np.float32(0.5)  # sinh b2 = (E - 1)(1 + 1/E) / 2
        e *= e
        e *= tmp
        e *= np.float32(0.5)
        e += np.float32(1.0)  # cosh b2 = 1 + (E - 1)^2 / (2E)
        sh *= sig  # sigma sinh b2
        sn /= sig
        sn *= np.float32(a)  # mu sin a2
        sh -= sn
        sh *= s  # w (sigma sinh b2 - mu sin a2)
        np.reciprocal(d, out=d)  # 1 / D
        sh *= d  # the odd term
        np.subtract(e, c, out=tmp)
        tmp *= np.float32(0.5)
        tmp *= d  # (cosh - cos) / (2 D)
        c += e
        c *= np.float32(0.5)  # (cosh + cos) / 2
        np.multiply(tmp, np.float32(1.0 + a * a), out=share_out)  # T_g
        w2 += np.float32(1.0 + a * a)
        w2 *= tmp
        np.add(c, sh, out=norm_out)
        norm_out += w2  # N = T_0 + T_g
        np.maximum(norm_out, np.float32(1e-30), out=norm_out)
        share_out /= norm_out
        np.minimum(share_out, np.float32(1.0), out=share_out)


# --------------------------------------------------------------------------- reflection sets


def reachable_reflections(
    reflections: Reflections,
    orientation: np.ndarray,
    max_tilt_rad: float,
    margin_w: float = REACH_MARGIN_W,
) -> Reflections:
    """The reflections a tilt of at most ``max_tilt_rad`` can bring near the Bragg condition.

    g makes an angle phi with the plane normal to the beam; Bragg needs
    phi = -theta_B, and a rotation by delta moves phi by at most delta. Kept:
    |phi + theta_B| <= max_tilt + margin_w / (|g| xi) (``margin_w`` rocking-curve
    half-widths). Forbidden reflections (xi = inf) are dropped.
    """
    v = _lab_vectors(reflections, orientation)
    gn = np.linalg.norm(v, axis=1)
    phi = np.arcsin(np.clip(v[:, 2] / gn, -1.0, 1.0))
    with np.errstate(divide="ignore"):
        width = margin_w / (gn * reflections.xi_a)
    keep = np.isfinite(reflections.xi_a) & (
        np.abs(phi + 0.5 * reflections.two_theta_rad) <= float(max_tilt_rad) + width
    )
    return reflections.subset(np.flatnonzero(keep))


def default_g_max_inv_a(acceptance_rad: float | None, ht_v: float) -> float:
    """The default |g| range of :func:`default_reflections`, 1/A.

    ``DEFAULT_G_MAX_INV_A`` without an acceptance (STEM) or for an infinite
    one; otherwise the |g| of a Bragg beam at the acceptance edge,
    2 sin(acceptance / 2) / lambda, plus ``DEFAULT_G_BAND_INV_A``, at least the
    former and at most 3 1/A.
    """
    if acceptance_rad is None or math.isinf(acceptance_rad):
        return DEFAULT_G_MAX_INV_A
    g_edge = 2.0 * math.sin(0.5 * min(float(acceptance_rad), math.pi)) / wavelength_a(ht_v)
    return min(max(DEFAULT_G_MAX_INV_A, g_edge + DEFAULT_G_BAND_INV_A), _G_MAX_CAP_INV_A)


@functools.lru_cache(maxsize=64)
def _reflection_pool(cr: Crystal, ht_v: float, g_max_inv_a: float) -> Reflections:
    """Every allowed reflection up to ``g_max_inv_a`` (cached: Reflections are read-only)."""
    return low_order_reflections(cr, ht_v, g_max_inv_a, max_count=None)


def _strongest_groups(xi: np.ndarray, cap: int | None) -> np.ndarray:
    """Indices of the shortest-xi reflections, whole groups of equal xi, at most ``cap``.

    The first group is kept even if it alone exceeds ``cap`` (> 0); ``cap`` 0
    keeps none, ``None`` all. Ties are broken by index, so the result is
    deterministic; it is returned sorted.
    """
    n = len(xi)
    if cap is None or n == 0:
        return np.arange(n)
    if cap < 0:
        raise ValueError("reflection caps must be >= 0 (or None)")
    if cap == 0:
        return np.zeros(0, dtype=np.intp)
    key = np.round(np.log(xi), 9)
    order = np.lexsort((np.arange(n), key))
    group = np.concatenate([[0], np.cumsum(np.diff(key[order]) != 0)])
    total = np.cumsum(np.bincount(group))
    n_groups = max(1, int(np.searchsorted(total, cap, side="right")))
    return np.sort(order[: int(total[n_groups - 1])])


def default_reflections(
    cr: Crystal,
    ht_v: float,
    orientation: np.ndarray,
    max_tilt_rad: float,
    acceptance_rad: float | None = None,
    *,
    g_max_inv_a: float | None = None,
    max_count: int | None = DEFAULT_MAX_REFLECTIONS,
    max_inside: int | None = DEFAULT_MAX_INSIDE,
) -> Reflections:
    """The reflections worth computing for this orientation, tilt range and acceptance.

    Every allowed reflection up to ``g_max_inv_a`` (default
    :func:`default_g_max_inv_a`), cut to those a tilt of up to
    ``max_tilt_rad`` brings within ``REACH_MARGIN_W`` rocking-curve widths of
    Bragg, then capped by extinction distance, shortest first, in whole groups
    of equal xi: those whose 2 theta_B is at or beyond ``acceptance_rad`` at
    ``max_count``, those inside at ``max_inside``. Without an acceptance (STEM:
    every Bragg beam moves electrons) all count as outside. Rows keep the
    order of :func:`~.crystals.low_order_reflections` (by |g|), so the result
    is deterministic.
    """
    g_max = default_g_max_inv_a(acceptance_rad, ht_v) if g_max_inv_a is None else g_max_inv_a
    pool = _reflection_pool(cr, float(ht_v), float(g_max))
    reach = reachable_reflections(pool, orientation, max_tilt_rad)
    if acceptance_rad is None:
        outside = np.ones(len(reach), dtype=bool)
    else:
        outside = reach.two_theta_rad >= float(acceptance_rad)
    keep = np.zeros(len(reach), dtype=bool)
    out_idx = np.flatnonzero(outside)
    keep[out_idx[_strongest_groups(reach.xi_a[out_idx], max_count)]] = True
    in_idx = np.flatnonzero(~outside)
    keep[in_idx[_strongest_groups(reach.xi_a[in_idx], max_inside)]] = True
    return reach.subset(np.flatnonzero(keep))


def _prepare(
    cr: Crystal,
    orientation: np.ndarray,
    ht_v: float,
    thickness_nm: Any,
    tilt_x_rad: Any,
    tilt_y_rad: Any,
    reflections: Reflections | None,
    extra_reach_rad: float,
    acceptance_rad: float | None,
) -> tuple[Reflections, tuple[int, ...], np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Validate and broadcast the per-pixel inputs, flatten them, and settle the reflection set."""
    t_nm = np.asarray(thickness_nm, dtype=np.float32)
    tx = np.asarray(tilt_x_rad, dtype=np.float32)
    ty = np.asarray(tilt_y_rad, dtype=np.float32)
    shape = np.broadcast_shapes(t_nm.shape, tx.shape, ty.shape)
    if np.any(np.isnan(t_nm)):
        raise ValueError("thickness_nm must not be NaN (0 is vacuum)")
    t_a = np.broadcast_to(t_nm, shape).reshape(-1).astype(np.float32)
    np.clip(t_a, np.float32(0.0), np.float32(_MAX_THICKNESS_NM), out=t_a)
    t_a *= np.float32(10.0)
    txf = np.broadcast_to(tx, shape).reshape(-1)
    tyf = np.broadcast_to(ty, shape).reshape(-1)
    if not (np.all(np.isfinite(txf)) and np.all(np.isfinite(tyf))):
        raise ValueError("tilts must be finite")
    if reflections is None:
        max_tilt = float(np.max(np.hypot(txf, tyf))) if txf.size else 0.0
        reflections = default_reflections(
            cr, ht_v, orientation, max_tilt + extra_reach_rad, acceptance_rad
        )
    else:
        if not math.isclose(reflections.ht_v, float(ht_v), rel_tol=1e-9):
            raise ValueError(
                f"reflections were computed for {reflections.ht_v} V, not {ht_v} V "
                "(extinction distances depend on the high tension)"
            )
        if reflections.crystal_name != cr.name:
            raise ValueError(
                f"reflections were computed for {reflections.crystal_name!r}, not {cr.name!r}"
            )
    return reflections, shape, t_a, tilt_rows(txf, tyf)


# --------------------------------------------------------------------------- TEM


def bend_contrast(
    cr: Crystal,
    orientation: np.ndarray,
    ht_v: float,
    thickness_nm: Any,
    tilt_x_rad: Any,
    tilt_y_rad: Any,
    acceptance_rad: float,
    reflections: Reflections | None = None,
    absorption_ratio: float = 0.1,
    mode: Mode = "TEM",
    *,
    bf_model: BfModel = "dynamical",
    borrmann: bool = False,
    return_df: bool = True,
    mean_absorption_per_nm: float | None = None,
    anomalous_loss_bound: float | None = None,
    df_only: Sequence[int] | None = None,
) -> tuple[np.ndarray, dict[tuple[int, int, int], np.ndarray]]:
    """TEM bright-field factor and per-reflection diffracted intensities of a bent crystal.

    ``thickness_nm`` (the crystalline core), ``tilt_x_rad`` and ``tilt_y_rad``
    broadcast to the output shape (scalars or (ny, nx) arrays); reflections
    whose 2 theta_B is at or beyond ``acceptance_rad`` (>= 0; inf passes all)
    leave bright field. Returns ``bf_factor`` float32, N B of the module
    docstring: relative to the off-Bragg level, in [0, 1] unless
    ``borrmann=True`` (then >= 0, the anomalous gain kept); and ``df``: hkl ->
    float32 N D_g, what a centred dark-field aperture on g would pass relative
    to the same level (clipped at 1 likewise), or ``{}`` when ``return_df`` is
    False (saves one map per reflection). ``bf_model="symmetric"`` is the
    earlier ±s-averaged model (N = 1). ``reflections`` defaults to
    :func:`default_reflections` for the tilt range present and this
    acceptance; an explicit set is used as given. Only ``mode="TEM"`` is
    defined: a convergent probe needs :func:`stem_bend_factors`.

    ``mean_absorption_per_nm`` (mu_0, 1/nm; None: not tied): the mean absorption the
    phase tables apply at this acceptance (``-ln T / t`` of the crystal's phase). The
    anomalous part of a reflection cannot exceed the mean (U'_g <= U'_0: neither Bloch
    wave of a pair absorbs less than nothing), so each reflection's ratio is capped,
    A_g = min(A, xi_g mu_0 / 2 pi): with no objective aperture mu_0 is small (SrTiO3
    1/350 nm at 30 mrad and 300 kV) and A = 0.1 on SrTiO3 002 (xi 61 nm) would be 3.6
    times it. ``anomalous_loss_bound`` (c; needs mu_0): N is held
    at or above exp(-c mu_0 t) per pixel, so the anomalous losses of reflections
    excited together compound to at most c times the mean loss (independent channels
    would multiply them without limit near a zone axis; a Bloch state of many beams
    absorbs at most a few times the mean). ``df_only`` (with ``return_df``): the indices
    (rows of the reflection set) whose ``df`` maps are wanted; the others are not kept.
    """
    if mode != "TEM":
        raise ValueError("bend_contrast is the parallel-beam (TEM) model; use stem_bend_factors")
    if bf_model not in ("dynamical", "symmetric"):
        raise ValueError(f"bf_model must be 'dynamical' or 'symmetric', not {bf_model!r}")
    acc = float(acceptance_rad)
    if not acc >= 0.0:
        raise ValueError("acceptance_rad must be >= 0 (and not NaN)")
    a = _check_absorption(absorption_ratio)
    mu0_a = None  # mean absorption, 1/A
    if mean_absorption_per_nm is not None:
        mu0 = float(mean_absorption_per_nm)
        if not (mu0 >= 0.0 and math.isfinite(mu0)):
            raise ValueError("mean_absorption_per_nm must be finite and >= 0")
        mu0_a = mu0 / 10.0
    if anomalous_loss_bound is not None:
        if mu0_a is None:
            raise ValueError("anomalous_loss_bound needs mean_absorption_per_nm")
        if not float(anomalous_loss_bound) > 0.0:
            raise ValueError("anomalous_loss_bound must be > 0")
    refl, shape, t_a, rows = _prepare(
        cr, orientation, ht_v, thickness_nm, tilt_x_rad, tilt_y_rad, reflections, 0.0, acc
    )
    npix = t_a.size
    n = len(refl)
    keys = refl.keys
    want = list(range(n)) if df_only is None else sorted({int(j) for j in df_only})
    if want and not 0 <= want[0] <= want[-1] < n:
        raise ValueError("df_only holds an index outside the reflection set")
    row = np.full(n, -1, dtype=np.intp)
    row[want] = np.arange(len(want))
    shares = np.zeros((len(want), npix), dtype=np.float32) if return_df else None
    bf = np.ones(npix, dtype=np.float32)
    active = [j for j in range(n) if math.isfinite(refl.xi_a[j])]
    # per reflection: A, capped so that its anomalous absorption stays below the mean
    a_j = np.full(n, a)
    if mu0_a is not None:
        with np.errstate(invalid="ignore"):
            a_j = np.minimum(a_j, refl.xi_a * mu0_a / (2.0 * math.pi))
    floor_exp = (
        None if anomalous_loss_bound is None else -float(anomalous_loss_bound) * mu0_a
    )  # N >= exp(floor_exp t), t in A

    def result() -> tuple[np.ndarray, dict[tuple[int, int, int], np.ndarray]]:
        if shares is None:
            return bf.reshape(shape), {}
        return bf.reshape(shape), {keys[j]: shares[row[j]].reshape(shape) for j in want}

    if npix == 0 or not active:
        return result()
    dynamical = bf_model == "dynamical" and a > 0.0  # without absorption the models coincide
    v = _lab_vectors(refl, orientation)
    half_lg2 = 0.5 * wavelength_a(ht_v) * np.einsum("ij,ij->i", refl.g, refl.g)
    outside = refl.two_theta_rad >= acc
    chunk = min(_CHUNK, npix)
    ker = _Kernel(chunk, a)
    total = np.empty(chunk, np.float32)
    total_out = np.empty(chunk, np.float32)
    keep = np.empty(chunk, np.float32)
    tmp = np.empty(chunk, np.float32)
    norm = np.empty(chunk, np.float32)
    norm_j = np.empty(chunk, np.float32)
    gain = np.empty(chunk, np.float32)
    share_buf = np.empty(chunk, np.float32)
    for start in range(0, npix, chunk):
        stop = min(start + chunk, npix)
        m = stop - start
        sl = slice(start, stop)
        crow = (rows[0][sl], rows[1][sl], rows[2][sl])
        two_pi_t = t_a[sl] * np.float32(2.0 * math.pi)
        tot, tout, kp, tm, nrm, nj, gn = (
            b[:m] for b in (total, total_out, keep, tmp, norm, norm_j, gain)
        )
        tot.fill(0.0)
        tout.fill(0.0)
        kp.fill(1.0)
        nrm.fill(1.0)  # prod N_j
        gn.fill(1.0)  # max(1, max N_j): the bound on the product
        for j in active:
            f = share_buf[:m] if shares is None or row[j] < 0 else shares[row[j], sl]
            s = ker.excitation(crow, v[j], float(half_lg2[j]), m)
            ker.a = float(a_j[j])
            if dynamical:
                ker.pair(s, float(refl.xi_a[j]), two_pi_t, f, nj)
                np.maximum(gn, nj, out=gn)
                nrm *= nj
                np.minimum(nrm, np.float32(_NORM_CAP), out=nrm)
            else:
                ker.share(s, float(refl.xi_a[j]), two_pi_t, f)
            tot += f
            if outside[j]:
                tout += f
            np.subtract(np.float32(1.0), f, out=tm)
            kp *= tm
        # ratio = L / sum e, L = 1 - prod(1 - e); -> 1 as sum e -> 0 (and L <= sum e).
        np.subtract(np.float32(1.0), kp, out=kp)
        small = tot < np.float32(1e-4)
        np.divide(kp, np.where(small, np.float32(1.0), tot), out=kp)
        kp[small] = 1.0
        np.minimum(kp, np.float32(1.0), out=kp)
        np.multiply(tout, kp, out=tm)
        np.subtract(np.float32(1.0), tm, out=bf[sl])  # B
        if dynamical:
            np.minimum(nrm, gn, out=nrm)  # N
            if floor_exp is not None:
                np.multiply(t_a[sl], np.float32(floor_exp), out=tm)
                np.exp(tm, out=tm)
                np.maximum(nrm, tm, out=nrm)  # the compounded loss bounded
            bf[sl] *= nrm  # N B
            kp *= nrm
        if shares is not None:
            shares[:, sl] *= kp  # N D_g
    upper = math.inf if (borrmann and dynamical) else 1.0
    np.clip(bf, 0.0, upper, out=bf)
    if shares is not None and upper < math.inf:
        np.minimum(shares, np.float32(upper), out=shares)
    return result()


# --------------------------------------------------------------------------- STEM


def _chord_inside(p0: np.ndarray, e: np.ndarray, half: np.ndarray, radius: float) -> np.ndarray:
    """Length of the chords {p0_k + u e : |u| <= half_k} inside the circle |p| < radius."""
    if math.isinf(radius):
        return 2.0 * half
    if radius <= 0.0:
        return np.zeros_like(half)
    pe = p0 @ e
    q = pe * pe - np.einsum("ij,ij->i", p0, p0) + radius * radius
    root = np.sqrt(np.maximum(q, 0.0))
    lo = np.maximum(-pe - root, -half)
    hi = np.minimum(-pe + root, half)
    return np.where(q > 0.0, np.maximum(hi - lo, 0.0), 0.0)


def _ring_chord(
    p0: np.ndarray, e: np.ndarray, half: np.ndarray, ring: tuple[float, float]
) -> np.ndarray:
    """Length of each chord inside the ring [inner, outer) (an empty ring if outer <= inner)."""
    if ring[1] <= ring[0]:
        return np.zeros_like(half)
    return _chord_inside(p0, e, half, ring[1]) - _chord_inside(p0, e, half, ring[0])


def _annulus_hits(p: np.ndarray, rings: list[tuple[float, float]]) -> np.ndarray:
    """(n_det,) 1.0 where the direction p (2,) lands in each ring [inner, outer)."""
    r = float(np.hypot(p[0], p[1]))
    return np.array([1.0 if b1 <= r < b2 else 0.0 for b1, b2 in rings])


def _stem_chords(
    g_perp: np.ndarray,
    lam: float,
    alpha: float,
    rings: list[tuple[float, float]],
    offset: np.ndarray,
    n_nodes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """(kappa_par of each chord, weights (n_ch, n_chords)) of the probe disc for one reflection.

    Chords run perpendicular to g's transverse direction at kappa_par along it
    (``n_nodes`` of them, kappa_par = alpha sin(phi) with phi on a midpoint
    grid). Weight row 0 is each chord's share of the disc (the Bragg loss per
    unit diffracted share; the row sums to exactly 1); row 1 + d is detector
    d's net gain: the chord's length inside the ring after the Bragg deflection
    lambda g_perp minus before it, over the disc area. A point probe
    (alpha = 0) is a single chord of indicator weights.
    """
    n_ch = 1 + len(rings)
    gn = float(np.hypot(g_perp[0], g_perp[1]))
    delta = lam * g_perp  # the Bragg beam leaves at kappa + lambda g_perp
    if alpha <= 0.0:
        wts = np.zeros((n_ch, 1))
        wts[0, 0] = 1.0
        wts[1:, 0] = _annulus_hits(offset + delta, rings) - _annulus_hits(offset, rings)
        return np.zeros(1), wts
    ghat = g_perp / gn if gn > 0.0 else np.array([1.0, 0.0])
    ehat = np.array([-ghat[1], ghat[0]])
    # kappa = alpha sin(phi), phi on a midpoint grid: the chord length alpha cos(phi) times
    # d kappa = alpha cos(phi) d phi is smooth, where a midpoint rule in kappa would meet
    # the square-root edge of the disc. Accuracy then rests on the chord count (_stem_table).
    phi = -0.5 * math.pi + (np.arange(n_nodes) + 0.5) * (math.pi / n_nodes)
    kappa = alpha * np.sin(phi)
    half = alpha * np.cos(phi)
    dk = half  # d kappa / d phi, up to the constant step
    base = kappa[:, None] * ghat[None, :] + offset[None, :]
    wts = np.empty((n_ch, n_nodes))
    wts[0] = 2.0 * half * dk
    for d, ring in enumerate(rings):
        wts[1 + d] = dk * (
            _ring_chord(base + delta[None, :], ehat, half, ring)
            - _ring_chord(base, ehat, half, ring)
        )
    wts /= float(np.sum(wts[0]))  # the disc integrates to exactly 1
    return kappa, wts


def _stem_kernel(
    kappa: np.ndarray, wts: np.ndarray, gn: float, ds: float
) -> tuple[np.ndarray, int]:
    """The chords deposited on s offsets m ds, m = -M..M: (h (n_ch, 2M + 1), M).

    The chord at kappa_par sees s = s0 - |g_perp| kappa_par; each is shared
    between its two neighbouring offsets with linear (cloud-in-cell) weights.
    """
    x = gn * kappa / ds
    big_m = math.ceil(float(np.max(np.abs(x)))) + 1
    i0 = np.floor(x).astype(np.int64)
    frac = x - i0
    h = np.zeros((wts.shape[0], 2 * big_m + 1))
    for ch in range(wts.shape[0]):
        np.add.at(h[ch], i0 + big_m, wts[ch] * (1.0 - frac))
        np.add.at(h[ch], i0 + 1 + big_m, wts[ch] * frac)
    return h, big_m


def stem_bend_factors(
    cr: Crystal,
    orientation: np.ndarray,
    ht_v: float,
    thickness_nm: Any,
    tilt_x_rad: Any,
    tilt_y_rad: Any,
    alpha_rad: float,
    detectors: Sequence[StemDetector],
    cl_scale: float = 1.0,
    *,
    reflections: Reflections | None = None,
    absorption_ratio: float = 0.1,
    n_directions: int = 64,
    descan_offset_rad: float = 0.0,
) -> dict[str, np.ndarray]:
    """Per STEM channel, the change delta_d of the coherent beam's fraction on that detector.

    The probe's incident directions fill a disc of semi-angle ``alpha_rad``;
    each direction sees its own excitation error, and each Bragg-diffracted
    electron lands at its scattering angle (module docstring). ``detectors``
    are at the reference camera length; their angles scale by 1 / ``cl_scale``
    (a ring with outer <= inner is empty); the transmitted disc sits
    ``descan_offset_rad`` from their centre along +x. ``n_directions`` is the
    minimum number of chords across the disc per reflection. Returns channel
    name -> float32 delta_d (``thickness_nm``'s broadcast shape): negative
    where a detector loses electrons to Bragg beams, positive where it gains
    them; K_d + delta_d stays in [0, 1] (K_d the undiffracted disc fraction).
    See integration note 2 for how it enters the STEM signal. ``reflections``
    defaults to :func:`default_reflections` for the tilt range plus alpha.
    """
    a = _check_absorption(absorption_ratio)
    alpha = float(alpha_rad)
    if not (alpha >= 0.0 and math.isfinite(alpha)):
        raise ValueError("alpha_rad must be finite and >= 0")
    if not cl_scale > 0.0:
        raise ValueError("cl_scale must be positive")
    if int(n_directions) < 1:
        raise ValueError("n_directions must be at least 1")
    names = [d.name for d in detectors]
    if len(set(names)) != len(names):
        raise ValueError(f"detector names must be unique: {names}")
    for d in detectors:
        if math.isnan(d.inner_rad) or math.isnan(d.outer_rad):
            raise ValueError(f"detector {d.name!r} has a NaN collection angle")
    refl, shape, t_a, rows = _prepare(
        cr, orientation, ht_v, thickness_nm, tilt_x_rad, tilt_y_rad, reflections, alpha, None
    )
    rings = [(max(d.inner_rad, 0.0) / cl_scale, d.outer_rad / cl_scale) for d in detectors]
    npix = t_a.size
    n_ch = 1 + len(rings)
    acc = np.zeros((n_ch, npix), dtype=np.float32)
    t_max = float(t_a.max()) if npix else 0.0
    if npix == 0 or t_max <= 0.0 or len(refl) == 0:
        return {name: acc[1 + d].reshape(shape) for d, name in enumerate(names)}
    lam = wavelength_a(ht_v)
    v = _lab_vectors(refl, orientation)
    half_lg2 = 0.5 * lam * np.einsum("ij,ij->i", refl.g, refl.g)
    offset = np.array([float(descan_offset_rad), 0.0])
    chunk = min(_CHUNK, npix)
    for j in range(len(refl)):
        xi = float(refl.xi_a[j])
        if not math.isfinite(xi):
            continue
        g_perp = v[j, :2]
        gn = float(np.hypot(*g_perp))
        if gn * alpha * xi < _STEM_NARROW:
            _narrow_reflection(
                acc,
                rows,
                v[j],
                float(half_lg2[j]),
                xi,
                t_a,
                a,
                chunk,
                _stem_chords(g_perp, lam, alpha, rings, offset, int(n_directions))[1].sum(axis=1),
            )
            continue
        table, s_lo, ds, n0, dtau, n_tau = _stem_table(
            g_perp, gn, xi, lam, alpha, rings, offset, a, t_max, int(n_directions)
        )
        live = np.flatnonzero(np.any(table != 0.0, axis=(0, 1)))  # e.g. not an unreached HAADF
        if live.size == 0:
            continue
        flat = np.ascontiguousarray(table[:, :, live]).reshape(n_tau * n0, live.size)
        inv_ds = np.float32(1.0 / ds)
        inv_tau = np.float32(1.0 / (xi * dtau))
        last = np.float32(n_tau - 1)
        for start in range(0, npix, chunk):
            sl = slice(start, min(start + chunk, npix))
            u = rows[0][sl] * np.float32(v[j, 0])
            u += rows[1][sl] * np.float32(v[j, 1])
            u += rows[2][sl] * np.float32(v[j, 2])
            u += np.float32(half_lg2[j] + s_lo)  # u = (s0 - s_lo) / ds, s0 = -(g_z + h)
            u *= -inv_ds
            ok = (u >= 0.0) & (u <= np.float32(n0 - 1))
            idx = None if bool(ok.all()) else np.flatnonzero(ok)
            if idx is not None:
                if idx.size == 0:
                    continue
                u = u[idx]
            vt = (t_a[sl] if idx is None else t_a[sl][idx]) * inv_tau
            np.minimum(vt, last, out=vt)  # thicker pixels read the last row
            i0 = np.minimum(u.astype(np.intp), n0 - 2)
            j0 = np.minimum(vt.astype(np.intp), n_tau - 2)
            fu = (u - i0.astype(np.float32))[:, None]
            fv = (vt - j0.astype(np.float32))[:, None]
            k = j0 * n0 + i0
            c00, c01, c10, c11 = flat[k], flat[k + 1], flat[k + n0], flat[k + n0 + 1]
            c01 -= c00
            c01 *= fu
            c00 += c01  # s-interpolated, lower tau row
            c11 -= c10
            c11 *= fu
            c10 += c11  # upper tau row
            c10 -= c00
            c10 *= fv
            c00 += c10
            for q, ch in enumerate(live):
                if idx is None:
                    acc[ch, sl] += c00[:, q]
                else:
                    acc[ch, start + idx] += c00[:, q]
    # Different incident directions excite different reflections: add, cap the loss at 1.
    scale = 1.0 / np.maximum(acc[0], np.float32(1.0))
    return {name: (acc[1 + d] * scale).reshape(shape) for d, name in enumerate(names)}


def _narrow_reflection(
    acc: np.ndarray,
    rows: tuple[np.ndarray, np.ndarray, np.ndarray],
    v: np.ndarray,
    half_lg2: float,
    xi: float,
    t_a: np.ndarray,
    a: float,
    chunk: int,
    weights: np.ndarray,
) -> None:
    """Add one reflection whose rocking curve is wider than the disc: acc += weights x I_g(s0)."""
    live = np.flatnonzero(weights != 0.0)
    if live.size == 0:
        return
    ker = _Kernel(chunk, a)
    share = np.empty(chunk, np.float32)
    npix = t_a.size
    for start in range(0, npix, chunk):
        stop = min(start + chunk, npix)
        m = stop - start
        crow = (rows[0][start:stop], rows[1][start:stop], rows[2][start:stop])
        s = ker.excitation(crow, v, half_lg2, m)
        ker.share(s, xi, t_a[start:stop] * np.float32(2.0 * math.pi), share[:m])
        for ch in live:
            acc[ch, start:stop] += np.float32(weights[ch]) * share[:m]


def _stem_table(
    g_perp: np.ndarray,
    gn: float,
    xi: float,
    lam: float,
    alpha: float,
    rings: list[tuple[float, float]],
    offset: np.ndarray,
    a: float,
    t_max_a: float,
    n_directions: int,
) -> tuple[np.ndarray, float, float, int, float, int]:
    """The disc-averaged response of one reflection on an (tau, s0) grid.

    Returns (table float32 (n_tau, n0, n_ch), s0 of the first column, s step,
    n0, tau step, n_tau). Rows are tau = t / xi from 0 at a fixed step, up to
    the thickest pixel, to where the anomalous absorption has damped the
    fringes, or to ~15.9 xi; in the last case one more row holds the mean
    response over the last ``_STEM_THICK_WINDOW`` xi (fringes still alive).
    Thicker pixels read the last row (blending into it over the last step).
    The grid never coarsens with a thicker pixel (it may only refine the s
    step, up to 15.9 xi), so one thick pixel cannot spoil the others.
    """
    tau_need = t_max_a / xi
    tau_damped = math.log(2.0 / _STEM_FRINGE_FLOOR) / (2.0 * math.pi * a) if a > 0.0 else math.inf
    dtau = _STEM_DTAU
    tau_max = min(tau_need, tau_damped, (_STEM_MAX_TAU - 3) * dtau)
    thick = tau_need > tau_max and tau_damped > tau_max
    n_reg = max(math.ceil(tau_max / dtau) + 2, 2)
    ds = 1.0 / (_STEM_STEPS_PER_PERIOD * xi * max(1.0, tau_max))
    half_width = gn * alpha + _STEM_W_CUT / xi
    if 2.0 * half_width / ds + 1 > _STEM_MAX_S:
        ds = 2.0 * half_width / (_STEM_MAX_S - 1)
    half_n = math.ceil(half_width / ds)
    n0 = 2 * half_n + 1
    s_lo = -half_n * ds
    # Chords four times finer than the s grid where they are sparsest (the disc centre).
    n_nodes = max(n_directions, math.ceil(4.0 * math.pi * gn * alpha / ds))
    kappa, wts = _stem_chords(g_perp, lam, alpha, rings, offset, n_nodes)
    h, big_m = _stem_kernel(kappa, wts, gn, ds)
    n_d = n0 + 2 * big_m
    s_grid = s_lo - big_m * ds + np.arange(n_d) * ds
    tau = np.arange(n_reg) * dtau
    resp = _two_beam_w(
        (s_grid * xi)[None, :], (2.0 * math.pi * tau)[:, None], a
    )  # (n_reg, n_d), float64
    if thick:
        k0 = max(0, n_reg - 1 - round(_STEM_THICK_WINDOW / dtau))
        resp = np.concatenate([resp, resp[k0:].mean(axis=0, keepdims=True)])
    n_tau = resp.shape[0]
    # Linear convolution along s by FFT; outputs 2M.. are free of wrap-around for any
    # length >= n_d, so the length is only rounded up to a fast (5-smooth) size.
    n_fft = _fast_fft_len(n_d)
    spec = np.fft.rfft(resp, n=n_fft, axis=1)
    out = np.zeros((n_tau, n0, h.shape[0]), dtype=np.float32)
    for ch in range(h.shape[0]):
        if not np.any(h[ch]):
            continue  # a detector no Bragg beam reaches or leaves (HAADF at survey settings)
        conv = np.fft.irfft(spec * np.fft.rfft(h[ch], n=n_fft), n=n_fft, axis=1)
        out[:, :, ch] = conv[:, 2 * big_m : 2 * big_m + n0]
    return out, s_lo, ds, n0, dtau, n_tau


def _fast_fft_len(n: int) -> int:
    """The smallest 2^a 3^b 5^c >= n (pocketfft is several times slower on large primes)."""
    best = 1 << max(n - 1, 0).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            p = p35
            while p < n:
                p *= 2
            best = min(best, p)
            p35 *= 3
        p5 *= 5
    return best


__all__ = [
    "DEFAULT_G_BAND_INV_A",
    "DEFAULT_G_MAX_INV_A",
    "DEFAULT_MAX_INSIDE",
    "DEFAULT_MAX_REFLECTIONS",
    "REACH_MARGIN_W",
    "BfModel",
    "bend_contrast",
    "default_g_max_inv_a",
    "default_reflections",
    "excitation_errors",
    "orientation_from_zone",
    "orientation_in_view",
    "reachable_reflections",
    "stem_bend_factors",
    "tilt_from_height",
    "tilt_matrix",
    "tilt_rows",
    "two_beam",
    "two_beam_intensities",
]
