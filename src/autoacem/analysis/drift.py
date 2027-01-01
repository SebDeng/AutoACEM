"""Drift measurement: two frames in, a displacement out; a series in, a velocity out.

Pure numpy, no instrument knowledge, no side effects — these run inside
``Compute`` plan steps like everything else in this package, and what they
know about the picture arrives as ``pixel_size_m`` rather than as a
``Frame``. SI at the boundary: metres in, metres and metres-per-second out.

The estimator is a Hann-windowed, whitened cross-power spectrum whose peak is
refined by an upsampled DFT. Three choices in it were forced by measurement
(DESIGN §3.17), and each is a place where the obvious implementation is
wrong:

* **The band weight belongs on the normalised cross-power spectrum, not on
  the frames.** Whitening divides the amplitude out, so a real positive
  radial weight applied to both frames cancels algebraically; in float64 it
  cancels only to round-off, and the two routes differ by 0.00-0.02 px on the
  same pair. That is the small half of the finding. The large half is that
  the frame route is wrong in both directions at once, measured on the
  contaminated fixture at 100 us. It buys no window, because whitening
  restores exactly the comb it attenuated: the filtered frames answer the
  same in a narrow window and in one three lattice constants wide, to the
  last bit over fifteen pairs, and that answer is (-9.10, +3.27) px — a whole
  lattice constant — where the same gaussian declared through
  ``keep_periods_m`` buys (-0.25, +0.02) px. And it works on the evidence
  rather than on the answer: the smoothed frame repeats under half a lattice
  vector nearly as well as under a whole one, so its confirmation contrast
  falls from +1.11 to +0.19 and :func:`lattice_periods` stops reporting a
  lattice that is still there. When the window answered to confirmation
  alone, that admitted the wide window and the identical alias with it. It
  is why the window answers to :func:`lattice_ambiguity` instead — the grey
  band below the confirmation bar — and why the estimate carries
  ``lattice_confirmed`` to say which reading it got.
* **A crystal answers modulo its own lattice, confidently.** On clean MoS2 at
  a 100 us dwell the sample moves 6.5 px between frames, more than half the
  3.16 A lattice constant, and the estimate comes back one lattice constant
  out with 0.42 px of scatter. So :func:`estimate_shift` REFUSES a search
  radius that is not smaller than half the shortest translation the frame's
  own FFT says it repeats under — refused, never clamped, because a silent
  clamp is exactly that measurement.
* **The ambiguity is a property of the frame, and it is reported.** A float
  cannot say "this is right, or wrong by a lattice vector"; a result
  dataclass can, and :class:`ShiftEstimate` does.
* **A spectral peak proposes a lattice; only the frame can confirm one.**
  Every version of this that decided from the spectrum alone -- peak against
  ring median, against an absolute floor, against the ring's own extreme
  value -- worked on the seeds it was tuned on and failed on the next forty.
  So the reported translations are the ones the frame is MEASURED to repeat
  under: shift the frame by the candidate and correlate. And the test is
  against half the candidate rather than against zero, because a defocused
  frame correlates with every small shift while a crystal anti-correlates
  with half its own lattice vector.

And one choice that is a deliberate trade rather than a win: **whitening
costs accuracy on aperiodic content, and is on by default anyway.** Measured
against a plain unwhitened cross-correlation over the same 30 pairs,
``whiten=True`` is worse in RMS at every dose -- 0.083 px against 0.060 px at
8 counts/px, 0.019 against 0.012 at 50, 0.0029 against 0.0014 noiseless, a
factor of 1.4 to 2.1. It defaults on because the crystal is what it is for:
whitening is what keeps a lattice's own comb from dominating the
correlation, and the crystal case is where a wrong answer is a whole lattice
constant rather than a few hundredths of a pixel. A caller registering on
aperiodic landmarks (amorphous film, a carrier edge, a contamination speck)
should pass ``whiten=False`` and take the factor of two.

A second estimator lives here beside the first and reads ONE frame rather
than two. :func:`row_phases` takes the phase of a single lattice reflection
row by row down the slow axis, where a constant velocity writes a straight
ramp of ``-2 pi T_line (g . v)`` per row, and :class:`ScanCalibration` is the
affine map that carries a declared specimen lattice onto the scan that
samples it. It measures what the pair route can only alias — a field that
walks more than half a lattice translation between frames — for one frame
rather than a series.

The one thing it cannot do is invent its own reference. A constant velocity
maps the raster affinely, an affinely mapped lattice is still a lattice, and
so the reflection the drifted frame CARRIES already has the drift built into
it: demodulating at the frame's own peak measures 4.5e-19 rad/row, machine
zero, and on a settling frame it returns (+62.1, -0.2) pm/s against a truth
of (+100, -50) — confidently wrong rather than confidently nothing. So the
reflection has to be declared, and so does the calibration that maps it,
because inside one frame a constant drift and a constant scan shear are the
same picture.

Unless there are TWO frames at two dwells, which is
:func:`drift_from_dwell_pair` and the reason the reference is not a dead end.
What separates the drift's shear from the scan's is time and not geometry —
the drift's scales with the line period and the calibration's does not — so
the reflections two dwells carry extrapolate to the drift-free lattice at
zero line period, and that is the reference nothing had to declare. The
calibration is the half it still cannot name alone: the earned ``h`` is
``C^T g``, and one product does not name both its factors without a declared
specimen lattice.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from ..config import DRIFT_DEFAULTS

#: Below this the whitening denominator is a floor rather than a divisor: a
#: cross-power coefficient this small carries no phase worth normalising.
_EPS = 1e-30

#: How much better a frame must repeat under a candidate translation than
#: under half of it, as a difference of normalised correlations. This is the
#: decisive rule -- the spectral tests below only propose candidates, and a
#: proposal is not evidence. Measured populations: a real lattice confirms at
#: 0.81 to 1.21 (the twin's (8, 5) MoS2 scores 1.02 to 1.13 at C1 = 0, and
#: 0.810 is the worst real vector seen, at C1 = +10 nm), while the spurious
#: short vectors a defocused frame proposes top out at 0.313 and 120 draws of
#: aperiodic content peak at -0.013. 0.5 is the geometric mean of the two
#: populations -- 1.6x above the spurious ceiling and 1.6x below the real
#: floor -- rather than a number tuned against either. On one frame it has no
#: headroom at all, and that is worth stating plainly rather than quoting the
#: survivors: a frame both defocused and sheared by drift (C1 = +10 nm at
#: 100 us, the twin's own MoS2) scores its REAL translations 0.454, 0.466,
#: 0.489, 0.501, 0.575, 0.582, 0.641 and 0.643 -- straddling this bar, the
#: best of them clearing it by 1.002x. Confirmation is not what keeps a frame
#: like that safe; ``_LATTICE_PRESENT_CONTRAST`` is, because every one of
#: those eight is above ITS floor.
#:
#: The half-shift is what makes it a lattice test rather than a smoothness
#: test: a blurred frame correlates with ANY small shift, so r alone
#: confirmed a spurious 2.53 px vector at r = +0.900 -- but that frame
#: correlates with 1.26 px just as well (+0.707), while a real lattice
#: anti-correlates with half its own vector.
_LATTICE_CONFIRM_CONTRAST = 0.5

#: The grey band's floor. Below the confirmation bar but above this, with the
#: r floor cleared, a candidate is UNCONFIRMED BUT PRESENT: not reported as a
#: lattice by :func:`lattice_periods`, and counted against the search window
#: by :func:`estimate_shift` all the same. The separation is measured and it
#: is wide. 1500 draws of aperiodic content (speckle, blurred, Poisson) top
#: out at a contrast of -0.074 once the r floor has had them, so this band
#: grey-lists none of them; a contaminated MoS2 frame low-passed at 6.3 A --
#: a crystal whose comb the caller has smoothed rather than removed -- lands
#: its four candidates at 0.149, 0.194, 0.218 and 0.319 and is caught.
_LATTICE_PRESENT_CONTRAST = 0.10

#: And the floor under the contrast, because a contrast is a DIFFERENCE and a
#: difference can be bought entirely from the half-shift. A grating whose
#: second harmonic outweighs its fundamental proposes half its own period:
#: measured on that fixture, 5.00 px scores a contrast of +0.735 -- admitted
#: on the rule above -- while the frame's own correlation under it is only
#: +0.158, because the frame does not repeat under it at all. So a confirmed
#: translation must ALSO be one the frame plainly correlates with. Every
#: confirmed vector measured clears this with room: 0.79 to 0.89 on the
#: twin's MoS2 (in focus, and the a/2 harmonic at C1 = +20 nm), 0.86 to 0.97
#: on the synthetic gratings, and 0.36 at the tightest -- the superlattice
#: fixture's (-10, +10) diagonal, where two of three fringe families repeat.
_LATTICE_CONFIRM_REPEAT = 0.3

#: A declared low-pass lifts the lattice refusal only when it actually
#: SUPPRESSES the comb, so the test is the band's own weight at the first
#: lattice order rather than the period the caller wrote down.
_LATTICE_SUPPRESSED_WEIGHT = 0.2
#: The same bound read as a period: exp(-(coarse/shortest)^2 / 2) <= 0.2, so
#: a low-pass must keep periods at least this many times the shortest lattice
#: translation before it counts as suppressing the comb. PUBLIC because a
#: caller has to be able to ask the same question before it commits dose:
#: :func:`autoacem.plans.steps.drift_series` decides on it whether a declared
#: band lifts the alias refusal, and a second copy of the number there would
#: be a second answer to "is this band a landmark route or a decoration".
MIN_SUPPRESSING_COARSE_FACTOR = 1.7941225779941015

#: A perfect scan, and an unmeasured one. ``ScanCalibration``'s defaults, and
#: the identity the dwell pair reports when nothing was declared to measure a
#: calibration against.
_IDENTITY: tuple[tuple[float, float], tuple[float, float]] = ((1.0, 0.0), (0.0, 1.0))
_ZERO: tuple[tuple[float, float], tuple[float, float]] = ((0.0, 0.0), (0.0, 0.0))


@dataclass(frozen=True)
class ShiftEstimate:
    """Where the second frame's content sits relative to the first.

    ``dx_m``/``dy_m`` are the displacement of the CONTENT: a sample that
    drifts by +d makes the picture walk by +d while the scan window stays
    put, so this is the sample's displacement, and a deflector or stage told
    to follow it takes the SAME sign
    (:func:`autoacem.plans.steps.correct_drift`): the scan origin is
    ``stage + beam_shift``, so a +d correction moves the window WITH the
    content rather than against it — measured, correcting a 1009 pm walk that
    way leaves 31 pm of residual.

    ``ambiguity_m`` is what makes the number honest. It holds the shortest
    real-space translations the reference frame may be periodic under, so a
    reader can say "this, or this plus a lattice vector"; it is empty when
    the frame carries no periodicity the FFT can find. It is the WIDE
    reading (:func:`lattice_ambiguity`), because a translation that merely
    might be there aliases an answer just as thoroughly as one that is;
    ``lattice_confirmed`` says which reading it turned out to be.
    """

    dx_m: float
    dy_m: float
    #: Correlation peak divided by the tallest peak more than 2 px away.
    #: ``inf`` when there is no second peak above zero.
    #:
    #: NOT an alias or quality gate at the drift series' doses, and it must not be used as
    #: one: it measures how isolated the peak is, which is not the same
    #: question as whether the peak is the right one. Measured on a lattice
    #: with weak landmarks, the aliased answer -- 10.44 px out, a whole
    #: lattice constant -- carried a confidence of 6.96 while the correct
    #: answer through a suppressing band carried 1.10. A crystal's comb is
    #: what makes a peak sharp, and it is also what makes it wrong. What the
    #: answer could be wrong by is ``ambiguity_m``, not this.
    confidence: float
    ambiguity_m: tuple[tuple[float, float], ...]
    search_radius_m: float | None
    #: Whether ``ambiguity_m`` is what the reference was MEASURED to repeat
    #: under (:func:`lattice_periods`) or only what it MIGHT
    #: (:func:`lattice_ambiguity`, the grey band). False when a grey entry
    #: contributed, and false again when there is no ambiguity at all —
    #: nothing was confirmed either way. A caller acting on the shift does
    #: not care; a caller reporting a lattice does.
    lattice_confirmed: bool = False

    @property
    def shift_m(self) -> tuple[float, float]:
        """The displacement as one ``(dx, dy)`` pair, metres."""
        return (self.dx_m, self.dy_m)


@dataclass(frozen=True)
class ScanCalibration:
    """The affine map from the ideal raster to the scan's real sampling.

    ``matrix`` is ``((1 + ex, sxy), (syx, 1 + ey))`` and dimensionless;
    identity is a perfect scan. ``sigma`` is how well each entry is known and
    is the number that matters most here: **inside one frame a constant drift
    and a constant scan shear are the same picture**, so an undeclared
    calibration is not a small correction but an unbounded bias, and
    :func:`drift_from_frame` refuses a sigma of zero — which means "nobody has
    measured this scan", not "this scan is perfect".

    The bias it buys is a formula rather than a worry, and it was measured:
    a calibration wrong by ``sigma`` puts the velocity out by
    ``sigma * pixel_size / line_period``, which is 954 pm/s per unit sigma at
    512 px over a 4 nm field at 16 us and 24 400 pm/s at 128 px / 10 us.
    On a raster given a pure skew of 0.001, 0.005 or 0.01, with the matrix
    left at the IDENTITY and only the sigma declared -- which is what a column
    that knows how well it knows its scan actually declares -- the velocity
    misses the image-axes truth by **1.131, 5.071 and 10.164 pm/s** against
    those 0.954, 4.768 and 9.537, so 1.19x, 1.06x and 1.07x of the floor
    (DESIGN §3.17.1: one sweep, one construction, and the construction is
    named because two of them were once quoted in the same words).

    There is no offset beside the matrix, and there does not need to be. The
    twin maps the raster about the frame's centre, ``size_px / 2``, and where
    that origin sits translates the whole field: a translation multiplies
    every reflection by one constant phase and changes no reflection's phase
    SLOPE, which is the only thing :func:`row_phases` reads. So the centre
    convention costs a constant this route never looks at.

    ``source`` is prose for the record: ``"declared"``, ``"measured (dwell
    pair)"``, or ``"not measured (no declared lattice)"`` — the last one
    because a dwell pair measures the drift-free apparent lattice ``C^T g``
    and cannot split it into a scan and a specimen without one of the two
    being declared.
    """

    matrix: tuple[tuple[float, float], tuple[float, float]] = _IDENTITY
    sigma: tuple[tuple[float, float], tuple[float, float]] = _ZERO
    source: str = "declared"

    @property
    def worst_sigma(self) -> float:
        """The largest ``|entry|`` of ``sigma``: what the bias floor is priced on."""
        return max(abs(float(value)) for row in self.sigma for value in row)

    def to_scan(
        self, orders_inv_m: Sequence[tuple[float, float]]
    ) -> tuple[tuple[float, float], ...]:
        """``C^T g`` for each order: the reference as the SCAN samples it.

        A specimen mapped by ``C`` carries its reciprocal lattice at ``C^T g``,
        which is what a reflection in this frame sits at and therefore what
        :func:`row_phases` has to be told. Measured against the twin's own
        raster distortion, a drift-free distorted frame carries the lattice
        exactly there: 5.3e-6 cycles/px on the wave fixture of DESIGN
        §3.17.1, and on the analytic MoS2 lattice at 512 px every reflection
        of the first two families lands within 2.8e-5 cycles/px of ``C^T g``
        — 1.4 % of one DFT sample, which is the peak refinement's floor
        rather than the geometry's.
        """
        (m00, m01), (m10, m11) = self.matrix
        return tuple(
            (
                m00 * float(g[0]) + m10 * float(g[1]),
                m01 * float(g[0]) + m11 * float(g[1]),
            )
            for g in orders_inv_m
        )


@dataclass(frozen=True)
class FramePhase:
    """One reflection's phase down the slow axis, and how much each row is worth."""

    #: The reflection this is the phase OF, in 1/m and in the frame's own axes.
    g_inv_m: tuple[float, float]
    #: Unwrapped, with the reflection's own slow-axis ramp already removed, so
    #: a frame with no drift and a correct reference is flat.
    phase_rad: np.ndarray
    #: ``|amplitude|`` per row: how much of the reflection is there. A band of
    #: rows whose reflection died — a contamination patch, a bend contour, a
    #: hole — weighs what it is worth rather than dropping out silently, which
    #: is why the fits here are weighted by its square. Below
    #: ``_TRUSTED_WEIGHT_FRACTION`` of the frame's median it also stops
    #: STEERING the unwrap, because a weight can price a noisy phase and
    #: cannot undo a 2 pi step that a band of noise has already put into every
    #: row after it.
    weight: np.ndarray
    #: Row index, or the block's centre when ``block_rows > 1``.
    rows: np.ndarray


#: How much of the frame's MEDIAN row amplitude a row must carry before its
#: phase is allowed to STEER the unwrap down the slow axis. Half, and the
#: fraction is why the rule is safe rather than tuned: at least half of any
#: frame's rows are at or above its own median, so this floor can never leave
#: the unwrap with fewer than half the rows to walk on, whatever the sample
#: does. Measured on a 512-row frame at 12.7 counts/px with the reflection
#: killed across 100 rows, the dead band's rows weigh 0.116 to 0.144 of the
#: median and the live ones 1.03, so this bar clears the dead band by 3.5x
#: and sits 2.1x under the live rows.
#:
#: What it buys is the difference between a measurement and a number: a plain
#: ``np.unwrap`` walks the dead band's 100 rows of pure noise and carries an
#: integer multiple of 2 pi into every row after it, which the per-row weight
#: cannot undo because the damage is in the phase and not in its variance.
#: Eight seeds of that frame came back with slope errors of 1.8e-5 to 7.1e-2
#: rad/row against a signal of 1.6e-2 -- seven of eight wrong by 1.1x to 4.4x
#: the whole answer, four with the wrong sign. Steering on the live rows and
#: predicting the dead ones returns 5.1e-6 to 5.8e-5 on those same eight, and
#: over 32 seeds the notched frames' worst is 6.3e-5 against 6.5e-5 for the
#: same frames with no notch at all: the dead band stops being the largest
#: error in the picture.
_TRUSTED_WEIGHT_FRACTION = 0.5


def _weighted_slope(rows: np.ndarray, values: np.ndarray, weight: np.ndarray) -> float:
    """Least-squares rad-per-row through ``values``, weighted by ``weight**2``."""
    w = np.asarray(weight, dtype=np.float64) ** 2
    total = float(w.sum())
    if not total > 0.0:
        return 0.0
    mean_row = float((w * rows).sum() / total)
    spread = float((w * (rows - mean_row) ** 2).sum())
    if not spread > 0.0:
        return 0.0
    mean_value = float((w * values).sum() / total)
    return float((w * (rows - mean_row) * (values - mean_value)).sum() / spread)


def _unwrap_live(wrapped: np.ndarray, weight: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Unwrap down the slow axis, steered ONLY by the rows that carry the reflection.

    ``np.unwrap`` gives every row an equal vote in where the next 2 pi
    boundary is, which is exactly wrong for this measurement: a band of rows
    whose reflection died — a contamination patch, a bend contour, a hole —
    carries pure noise, and a hundred rows of noise walk the branch cut an
    integer number of times and hand every row after them a constant 2 pi k
    that no weight can take back out (the constant at the head of this
    section has the eight seeds).

    So the rows below the weight floor do not advance the reference. The
    slope is estimated from the live rows alone — first robustly, from the
    median step between adjacent live rows, then by weighted least squares
    once that first pass has unwrapped them — the live rows are unwrapped
    about that slope, and the dead ones are given the value nearest the trend
    carried across the gap. The gap therefore costs a PREDICTION error rather
    than a random walk: measured over 16 seeds the weighted pass knows the
    slope to 1.9e-5 rad/row, so 101 dead rows put the far side 0.002 rad out,
    where the plain unwrap put it 2 pi k out.

    It is still an unwrap and it still has one limit, now a weak one: the
    live rows' own residual about the fitted line must stay under pi. That is
    the same bound the module already relies on (0.0154 rad/row of slope
    against 0.09 to 0.11 rad of per-row residual at the headline cadence) and
    it does not tighten with the length of a dead band.
    """
    values = np.asarray(wrapped, dtype=np.float64)
    amplitude = np.asarray(weight, dtype=np.float64)
    live = np.flatnonzero(amplitude >= _TRUSTED_WEIGHT_FRACTION * float(np.median(amplitude)))
    if live.size < 2:  # nothing to steer with: the plain reading is the honest one
        return np.unwrap(values)
    live_rows = rows[live]
    live_phase = values[live]
    spacing = np.diff(live_rows)
    step = np.diff(live_phase)
    step -= 2.0 * np.pi * np.round(step / (2.0 * np.pi))
    adjacent = spacing <= spacing.min()
    # Pass one: the median step between NEIGHBOURING live rows. A median
    # rather than a fit because it needs no unwrap to exist yet, and only
    # neighbours because a step across a dead band is the thing being solved.
    slope = float(np.median(step[adjacent] / spacing[adjacent]))
    walked = np.unwrap(live_phase - slope * live_rows) + slope * live_rows
    # Pass two: now that they are unwrapped, the weighted fit is 192x the
    # median's precision (1.9e-5 rad/row against 3.6e-3 over 16 seeds), and
    # re-unwrapping about it makes the 101-row crossing cost 0.002 rad
    # rather than 0.36.
    slope = _weighted_slope(live_rows, walked, amplitude[live])
    walked = np.unwrap(live_phase - slope * live_rows) + slope * live_rows
    trend = np.interp(rows, live_rows, walked - slope * live_rows) + slope * rows
    out = values + 2.0 * np.pi * np.round((trend - values) / (2.0 * np.pi))
    out[live] = walked
    return out


def row_phases(
    frame: np.ndarray,
    pixel_size_m: float,
    g_inv_m: tuple[float, float],
    *,
    block_rows: int = 1,
) -> FramePhase:
    """The phase of one reflection in each row, with its own ramp taken out.

    Row ``r`` of the frame is demodulated along the FAST axis at ``g``'s fast
    component with a Hann window over the columns, and the slow component's
    ramp ``2 pi g_y y_r`` is subtracted, so what is left is the phase the
    sample's displacement put there: ``-2 pi (g . v) T_line`` per row for a
    constant velocity, plus curvature for a settle.

    That sign is measured rather than assumed. On the twin at 512 px / 16 us
    with a declared ``(+100, -50)`` pm/s, three reflections return slopes of
    -0.0210, -0.0100 and -0.0110 rad/row and ``-2 pi T_line (g . v)``
    predicts the same three to 1.0e-5 .. 2.3e-5 rad/row — 0.06 % to 0.23 % of
    the signal — where ``+2 pi`` is out by twice the whole answer; the same
    references on a still frame read 6e-5. A positive ``vx`` moves the
    specimen, the picture walks +x, the frame samples the specimen at
    ``p - v t``, and so the phase runs DOWN the slow axis.

    **The reference matters more than the estimator.** ``g_inv_m`` has to be
    the reflection the frame WOULD carry with no drift; demodulating at the
    reflection the frame does carry measures a slope of zero to machine
    precision, because a constant drift maps the raster affinely and an
    affinely mapped lattice is still a lattice. That is not a numerical
    hazard, it is the geometry, and it is why :func:`drift_from_frame`
    requires ``orders`` rather than reading them off the frame.

    **One reflection per fast-axis frequency.** The demodulation selects on
    ``g``'s FAST component alone, so two reflections that share one — to
    within the ``1/nx`` a row DFT resolves — are summed rather than
    separated, and a real cosine carries every reflection with both signs.
    On a hexagonal lattice that is not a corner case but the orientation an
    operator aligns to: at 0 deg to the fast axis ``g2``'s fast component is
    exactly the negative of ``g3``'s, and the slope error jumps from 1.2e-7
    to 3.4e-1 rad/row on a three-cosine lattice (on the twin's MoS2, 1.5e-7
    to 5.2e-3 with the per-row residual at 1.58 rad). 30 deg is the mirror
    case, where ``g2``'s fast component is exactly zero. Between 5 and 25 deg
    every reflection reads to 2.6e-5 or better. So the caller chooses
    ``orders`` whose fast components are distinct, and
    :func:`drift_from_frame` refuses a degenerate pair by name rather than
    fitting it.

    Five variants were measured against each other on the twin at
    512 px / 16 us and 128 px / 10 us (DESIGN §3.17.1) and every one of them
    returns the same bias and the same scatter to three decimals, so this one
    is chosen for what else the row phases are for: a phase PER ROW is what
    fits a settle, what carries a per-row weight, and what costs 0.9 ms for
    two orders and their fits — 0.36 ms per order at 512 px here, the
    weight-aware unwrap included.
    Demodulating the whole frame and low-passing it is 13x slower and buys
    nothing.

    ``block_rows`` sums whole blocks for a frame too faint to unwrap row by
    row, and it applies the slow-axis ramp INSIDE the block: summing the
    demodulated rows and removing the ramp afterwards cancels exactly what the
    block was for, and measured 1.9x worse in y at 128 px / 10 us. The default
    of 1 needs no help — after the ramp is removed the step between rows is
    the slope itself, 0.0154 rad/row at the headline cadence against per-row
    residuals of 0.09 to 0.11 rad, both far under pi.

    A block that does not divide the frame leaves a SHORTER last block rather
    than dropping the rows it cannot fill: at 250 rows and ``block_rows=32``
    the tail is 26 rows and weighs 0.830 of a full block, against the 10 % of
    the frame — and of the lever arm the slope is fitted over — that a
    reshape drops in silence. A ``block_rows`` below one, or one that is not
    a whole number of rows, is refused by name rather than coerced.

    **Only the rows that carry the reflection steer the unwrap**
    (:func:`_unwrap_live`, and ``_TRUSTED_WEIGHT_FRACTION`` for the floor and
    its eight seeds). That rule holds while fewer than half the rows are
    dead, which is exactly the guarantee a median buys: with 240 of 512 rows
    killed the worst of 16 seeds is 1.2e-4 rad/row, and at 256 — where the
    frame's own median IS the noise floor — **eleven of 16** go wrong by
    0.97x to 1.96x the whole signal. The limit is placement-dependent as well
    as size-dependent, and that is measured rather than implied: the same 256
    dead rows as a HEAD band (0:256) or a TAIL band (256:512) leave 0 of 16
    wrong, because the unwrap never has to cross them. What catches the
    centred case is the residual rather than the estimator, and it catches it
    cleanly: every one of those eleven carries a weighted residual of 0.671
    to 1.326 rad against 0.16 for a live frame — 2.2x over the 0.3 rad gate
    :func:`drift_from_frame` applies — while the five that are RIGHT read
    0.297 to 0.578, so the one seed that slips under the gate is a right one
    and the refusal costs nothing.
    """
    values = np.asarray(frame, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"a frame is a 2-D array; got {values.ndim} dimensions")
    pixel_size_m = float(pixel_size_m)
    if pixel_size_m <= 0.0:
        raise ValueError(f"pixel size must be positive, got {pixel_size_m}")
    if int(block_rows) != block_rows:
        raise ValueError(
            f"block_rows is a whole number of rows and {block_rows!r} is not one: a "
            "fraction of a row is not a thing this frame has"
        )
    block = int(block_rows)
    if block < 1:
        raise ValueError(f"block_rows must be at least one row, got {block}")
    ny, nx = values.shape
    if block > ny:
        raise ValueError(f"block_rows {block} is more rows than the frame has ({ny})")
    fast = float(g_inv_m[0]) * pixel_size_m
    slow = float(g_inv_m[1]) * pixel_size_m
    if not (fast * fast + slow * slow) > 0.0:
        raise ValueError(
            "a reflection at zero spatial frequency carries no phase: g_inv_m is the "
            "reciprocal vector of a lattice, in 1/m, and (0, 0) is the mean of the frame"
        )
    columns = np.arange(nx, dtype=np.float64)
    kernel = np.hanning(nx) * np.exp(-2j * np.pi * fast * columns)
    amplitude = (values - values.mean()) @ kernel
    rows = np.arange(ny, dtype=np.float64)
    if block > 1:
        amplitude = amplitude * np.exp(-2j * np.pi * slow * rows)
        starts = np.arange(0, ny, block)
        sizes = np.diff(np.append(starts, ny)).astype(np.float64)
        amplitude = np.add.reduceat(amplitude, starts)
        rows = starts.astype(np.float64) + (sizes - 1.0) / 2.0
        wrapped = np.angle(amplitude)
    else:
        wrapped = np.angle(amplitude) - 2.0 * np.pi * slow * rows
    weight = np.abs(amplitude)
    return FramePhase(
        g_inv_m=(float(g_inv_m[0]), float(g_inv_m[1])),
        phase_rad=_unwrap_live(wrapped, weight, rows),
        weight=weight,
        rows=rows,
    )


def _hann2d(shape: tuple[int, int]) -> np.ndarray:
    ny, nx = shape
    return np.outer(np.hanning(ny), np.hanning(nx))


def _prepared(frame: np.ndarray) -> np.ndarray:
    """Mean-subtracted and Hann-windowed: what every FFT here is taken of.

    The window is not decoration. A drifting field brings new content in at
    one edge and loses it at the other, and an unwindowed FFT reads that
    discontinuity as a cross of high-frequency power straight through the
    origin — which whitening then amplifies to equal weight with the signal.
    """
    values = np.asarray(frame, dtype=np.float64)
    return (values - values.mean()) * _hann2d(values.shape)


def _freq_grid(shape: tuple[int, int], pixel_size_m: float) -> tuple[np.ndarray, np.ndarray]:
    """``(ky, kx)`` in 1/m, broadcastable over ``shape``. Rows are y."""
    ny, nx = shape
    ky = np.fft.fftfreq(ny, d=pixel_size_m)[:, None]
    kx = np.fft.fftfreq(nx, d=pixel_size_m)[None, :]
    return ky, kx


def _parabolic_peak(
    power: np.ndarray, iy: int, ix: int, ky: np.ndarray, kx: np.ndarray
) -> tuple[float, float]:
    """Sub-sample an FFT peak: one parabola per axis on the log power.

    The DFT grid quantises a lattice frequency by up to half a sample, which
    at 128 px over a 4 nm field is 3 % of the MoS2 {100} frequency and so 3 %
    of every translation derived from it — enough for "0.49 of the shortest
    translation" to land on the wrong side of the refusal. Three points on
    the log power put the peak back to a few parts in a thousand: measured
    3.1598 A and 3.1633 A against a = 3.1600 A on a clean twin frame.
    """
    ny, nx = power.shape
    logp = np.log(np.maximum(power, _EPS))

    def offset(minus: float, centre: float, plus: float) -> float:
        denom = minus - 2.0 * centre + plus
        if denom >= 0.0:  # not a maximum: keep the sample we have
            return 0.0
        return float(np.clip(0.5 * (minus - plus) / denom, -0.5, 0.5))

    dy = offset(logp[(iy - 1) % ny, ix], logp[iy, ix], logp[(iy + 1) % ny, ix])
    dx = offset(logp[iy, (ix - 1) % nx], logp[iy, ix], logp[iy, (ix + 1) % nx])
    return float(kx[0, ix]) + dx * float(kx[0, 1]), float(ky[iy, 0]) + dy * float(ky[1, 0])


def _plane(g: tuple[float, float]) -> tuple[float, float]:
    """The translation one reciprocal vector alone constrains: ``g / |g|^2``."""
    g2 = g[0] * g[0] + g[1] * g[1]
    return (g[0] / g2, g[1] / g2)


def _strongest(
    power: np.ndarray,
    work: np.ndarray,
    live: np.ndarray,
    k2: np.ndarray,
    ky: np.ndarray,
    kx: np.ndarray,
    peak_ratio: float,
    partner: tuple[float, float] | None,
    minimum: float = 0.0,
) -> tuple[tuple[float, float], float] | None:
    """The strongest peak that stands above its own |k| ring, blotted out on the way.

    Two rules, both measured. The peak is judged against the MEDIAN power of
    the annulus it sits in rather than against the whole spectrum, because a
    smooth aperiodic field's brightest low-frequency sample is ten times the
    global median by luck alone — that test called random noise a crystal.
    And ``partner`` confines the second peak to the first one's own order
    (same |g| to within a third, at least 17 degrees off collinear): a
    hexagonal lattice's six {100} spots differ only by noise, so "the next
    strongest peak anywhere" picked a different pair on every frame and
    reported translations of 3.07, 1.53 and 2.76 A for the same crystal.

    ``minimum`` is the third rule and it only bites on synthetic data: where a
    picture has no noise at all, the ring median is numerical dust and
    everything stands 20x above it, so the second peak is asked to be within
    a millionth of the first one's power as well.

    None of this DECIDES anything: it proposes. Tuning these ratios was tried
    and does not converge -- a bar tight enough to reject 120 draws of
    aperiodic content also rejects real lattices, and every threshold that
    passed one set of seeds failed the next. The decision is
    :func:`_repeat_contrast`, which asks the frame itself.
    """
    nx = power.shape[1]
    allowed = live
    if partner is not None:
        p2 = partner[0] ** 2 + partner[1] ** 2
        ring = (k2 > 0.70 * p2) & (k2 < 1.40 * p2)
        cross = np.abs(kx * partner[1] - ky * partner[0])
        allowed = live & ring & (cross > 0.30 * np.sqrt(np.maximum(k2, _EPS) * p2))
    search = np.where(allowed, work, 0.0)
    while True:
        iy, ix = divmod(int(np.argmax(search)), nx)
        value = float(search[iy, ix])
        if value <= 0.0 or value <= minimum:
            return None
        gy, gx = float(ky[iy, 0]), float(kx[0, ix])
        g2 = gy * gy + gx * gx
        near = ((ky - gy) ** 2 + (kx - gx) ** 2) <= (0.25 * g2)
        near |= ((ky + gy) ** 2 + (kx + gx) ** 2) <= (0.25 * g2)
        work[near] = 0.0
        search[near] = 0.0
        ring = live & (k2 > 0.80 * g2) & (k2 < 1.25 * g2) & ~near
        floor = float(np.median(power[ring])) if ring.any() else 0.0
        if floor > 0.0 and value > peak_ratio * floor:
            return _parabolic_peak(power, iy, ix, ky, kx), value


def _repeats_under(values: np.ndarray, dx_px: float, dy_px: float) -> float:
    """Normalised correlation of the frame with its own periodically shifted copy.

    The frame itself, not the Hann-windowed one: a window would tell us how
    well the middle of the picture repeats, and periodicity is a property of
    the whole.
    """
    ny, nx = values.shape
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.fftfreq(nx)[None, :]
    ramp = np.exp(-2j * np.pi * (kx * dx_px + ky * dy_px))
    shifted = np.real(np.fft.ifft2(np.fft.fft2(values) * ramp))
    a = values - values.mean()
    b = shifted - shifted.mean()
    denominator = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    if denominator <= 0.0:  # a constant frame repeats under everything and nothing
        return 0.0
    return float(np.sum(a * b) / denominator)


def _repeat_scores(values: np.ndarray, dx_px: float, dy_px: float) -> tuple[float, float]:
    """The frame's own correlation under a translation, and its lead over half of it.

    Both numbers gate a confirmation, and for different reasons: the two
    constants at the head of this module say which and why.
    """
    full = _repeats_under(values, dx_px, dy_px)
    half = _repeats_under(values, 0.5 * dx_px, 0.5 * dy_px)
    return full, full - half


def _repeat_contrast(values: np.ndarray, dx_px: float, dy_px: float) -> float:
    """How much better the frame repeats under a translation than under half of it.

    The half-shift is the whole trick. A translation's own correlation is not
    evidence of a lattice, because a smooth or heavily defocused frame
    correlates with every small shift: measured on the twin at C1 = +20 nm, a
    spurious 2.53 px vector scored r = +0.900, which would have passed any
    plain threshold that admits the real lattice. But that frame scores
    +0.707 at 1.26 px too, while a crystal ANTI-correlates with half its own
    lattice vector -- the atoms land between the atoms. The difference
    separates the two by a factor of five where r alone does not separate
    them at all.

    It is a difference, though, and that is its one weakness:
    ``_LATTICE_CONFIRM_REPEAT`` is the floor that covers it.
    """
    return _repeat_scores(values, dx_px, dy_px)[1]


def lattice_periods(
    frame: np.ndarray,
    pixel_size_m: float,
    *,
    orders: int = 2,
    peak_ratio: float = 20.0,
) -> tuple[tuple[float, float], ...]:
    """The shortest translations the frame's own FFT says it repeats under.

    Returns ``(dx, dy)`` pairs in metres, shortest first, and an empty tuple
    for a frame with no periodicity worth the name — an amorphous film, a
    blank, a featureless survey view. ``orders`` is how many independent
    reciprocal peaks are used: two builds the dual basis (the answer for a
    crystal), one falls back to the single plane spacing ``g / |g|^2``.

    Every returned translation has been CONFIRMED against the frame, not just
    proposed by its FFT: the frame is shifted by the candidate and correlated
    with itself, and the candidate is kept only if it beats half of itself by
    ``_LATTICE_CONFIRM_CONTRAST``. The spectral search proposes, and it
    proposes wrongly often enough to matter -- on the twin's MoS2 at C1 = 0
    the brightest pair yields 5.83 A vectors the frame does not repeat under
    (contrast 0.26), and the confirmed answer is the 10.11 A vector further
    down the same candidate list. A frame whose proposals all fail returns
    ``()``, which is the same answer as "no periodicity" and has the same
    consequence: :func:`estimate_shift` admits any window.

    Note what this is NOT: a lookup of what is on the stage. The analysis
    package must not know that, which is why the answer comes from the
    picture. On the twin's monolayer MoS2 it reads 3.15 +/- 0.01 A against a
    lattice constant of 3.160 A at a 10 us dwell, and 3.07 A at 100 us —
    where the drift shears the frame by 5 px and genuinely strains the image.

    And it reads the PICTURE even where the picture is not the lattice. Past
    the depth of focus — C1 = +20 nm on the twin — the strongest fringes a
    HAADF frame carries are the second order, and the shortest translation the
    frame is measured to repeat under is then a/2 = 1.58 A (5.11 px at 4 nm
    over 128 px), not a. That answer is right about the picture, and its
    consequence points the safe way: :func:`estimate_shift`'s refusal radius
    halves with it, so a window a caller could have had is refused rather than
    an alias admitted. (It refuses on the wider reading still —
    :func:`lattice_ambiguity` — which on that frame is tighter again, 2.16 px
    against 2.55.)
    """
    return _lattice_translations(frame, pixel_size_m, orders, peak_ratio)[0]


def lattice_ambiguity(
    frame: np.ndarray,
    pixel_size_m: float,
    *,
    orders: int = 2,
    peak_ratio: float = 20.0,
) -> tuple[tuple[float, float], ...]:
    """Every translation the frame might repeat under: the confirmed ones and the grey.

    :func:`lattice_periods` answers "what does this frame repeat under?" and
    is deliberately strict, because its answer is a MEASUREMENT that gets
    reported. This answers the different question a safety rule has to ask —
    "what might it repeat under?" — and is deliberately generous, because its
    answer only ever narrows a search window.

    The grey band is a candidate the frame plainly correlates with
    (``r > 0.3``, the same floor) whose lead over its own half-shift lands
    between ``0.10`` and the ``0.5`` confirmation bar. Measured, that band is
    empty on aperiodic content — 120 draws of speckle, blurred and Poisson,
    report nothing here — and it is exactly what a pre-filtered crystal
    lands in: a contaminated MoS2 frame low-passed at 6.3 A still carries its
    comb at r = 0.65 to 0.72, but smooth enough that the contrast falls to
    0.15 to 0.32. :func:`lattice_periods` calls that no lattice, correctly,
    and :func:`estimate_shift` refuses a wide window on it anyway, on this.
    """
    return _lattice_translations(frame, pixel_size_m, orders, peak_ratio)[1]


def _lattice_translations(
    frame: np.ndarray,
    pixel_size_m: float,
    orders: int = 2,
    peak_ratio: float = 20.0,
) -> tuple[tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]]:
    """``(confirmed, present)`` — the two public readings, from one spectral pass.

    Three bands on the ``(r, contrast)`` pair :func:`_repeat_scores` returns:
    CONFIRMED (``r > 0.3`` and ``contrast >= 0.5``) is what the frame is
    measured to repeat under; PRESENT adds the grey band down to
    ``contrast >= 0.10``, which is what it might repeat under; anything below
    is ABSENT and never seen again. ``present`` is the union of the two
    bands, shortest first, and it holds a superset of ``confirmed`` — each
    band contributes at most its own two shortest, so a grey translation
    shorter than a confirmed one narrows the window without being reported
    as a lattice, which is the whole point of the band.
    """
    power = np.abs(np.fft.fft2(_prepared(frame))) ** 2
    ny, nx = power.shape
    ky, kx = _freq_grid(power.shape, float(pixel_size_m))
    k2 = ky**2 + kx**2
    # Three frequency samples out: inside that is DC and the window's skirt.
    k_min = 3.0 / (max(ny, nx) * float(pixel_size_m))
    live = k2 > k_min**2
    if not live.any():
        return (), ()
    work = np.where(live, power, 0.0)
    strongest = _strongest(power, work, live, k2, ky, kx, peak_ratio, None)
    if strongest is None:
        return (), ()
    g1, brightest = strongest
    candidates: list[tuple[float, float]]
    if int(orders) < 2:
        candidates = [_plane(g1)]
    else:
        partner = _strongest(power, work, live, k2, ky, kx, peak_ratio, g1, 1e-6 * brightest)
        if partner is None:
            candidates = [_plane(g1)]
        else:
            g2 = partner[0]
            det = g1[0] * g2[1] - g1[1] * g2[0]
            if abs(det) <= 0.0:  # collinear: one plane spacing is the honest answer
                candidates = [_plane(g1)]
            else:
                # The real-space basis dual to (g1, g2): a_i . g_j = delta_ij.
                a1 = (g2[1] / det, -g2[0] / det)
                a2 = (-g1[1] / det, g1[0] / det)
                candidates = [
                    a1,
                    a2,
                    (a1[0] - a2[0], a1[1] - a2[1]),
                    (a1[0] + a2[0], a1[1] + a2[1]),
                ]
    candidates.sort(key=lambda t: t[0] * t[0] + t[1] * t[1])
    values = np.asarray(frame, dtype=np.float64)
    confirmed: list[tuple[float, float]] = []
    grey: list[tuple[float, float]] = []
    seen: list[tuple[float, float]] = []
    for candidate in candidates:
        # Deduplicate by VECTOR, not by length: a square lattice's a1 and a2
        # are the same length and are two different translations, and a
        # caller asking "is my error a lattice vector" needs both.
        if any(_same_vector(candidate, other) for other in seen):
            continue
        seen.append(candidate)
        # And then the only test that matters: does the frame actually repeat
        # under it? A spectral peak is a proposal, and proposals are wrong.
        repeat, contrast = _repeat_scores(
            values, candidate[0] / float(pixel_size_m), candidate[1] / float(pixel_size_m)
        )
        if repeat <= _LATTICE_CONFIRM_REPEAT or contrast < _LATTICE_PRESENT_CONTRAST:
            continue
        if contrast >= _LATTICE_CONFIRM_CONTRAST:
            confirmed.append(candidate)
        else:
            grey.append(candidate)
    present = sorted(confirmed[:2] + grey[:2], key=lambda t: t[0] * t[0] + t[1] * t[1])
    return tuple(confirmed[:2]), tuple(present)


def _same_vector(a: tuple[float, float], b: tuple[float, float]) -> bool:
    """Whether two translations are the same one, up to sign and rounding."""
    scale = 1e-3 * float(np.hypot(*a))
    return (
        min(
            float(np.hypot(a[0] - b[0], a[1] - b[1])),
            float(np.hypot(a[0] + b[0], a[1] + b[1])),
        )
        < scale
    )


def _band_weight(
    shape: tuple[int, int],
    pixel_size_m: float,
    keep_periods_m: tuple[float | None, float | None],
) -> np.ndarray:
    """A gaussian weight keeping real-space periods between the two bounds.

    Stated as periods, not frequencies, because that is what an operator
    knows: "keep everything coarser than 6.3 A" is ``(6.3e-10, None)``.
    """
    coarse, fine = keep_periods_m
    ky, kx = _freq_grid(shape, pixel_size_m)
    k2 = ky**2 + kx**2
    weight = np.ones(shape, dtype=np.float64)
    if coarse is not None:  # low-pass: suppress everything finer than `coarse`
        kc = 1.0 / float(coarse)
        weight = weight * np.exp(-k2 / (2.0 * kc * kc))
    if fine is not None:  # high-pass: suppress everything coarser than `fine`
        kf = 1.0 / float(fine)
        weight = weight * (1.0 - np.exp(-k2 / (2.0 * kf * kf)))
    return weight


def _refine(
    spectrum: np.ndarray,
    dy0: float,
    dx0: float,
    upsample: int,
    radius_px: float | None = None,
) -> tuple[float, float]:
    """The correlation peak to 1/``upsample`` px, by DFT rather than by zero padding.

    A matrix-multiply DFT of the cross-power spectrum onto a +/-1 px grid at
    the requested step. At 128 px and upsample 100 this is two (201, 128)
    kernels and costs about 3 ms, against the 16 Mpx transform an equivalent
    zero-padded FFT would need.

    ``radius_px`` carries the search window in here as well, because the grid
    straddles the masked argmax and so reaches one pixel outside it: refining
    without it put 18 of 40 answers beyond a declared 5.00 px radius, the
    worst at 5.97 px, which makes ``ShiftEstimate.search_radius_m`` a
    suggestion rather than a bound. The coarse peak is always inside, so the
    masked grid is never empty.
    """
    ny, nx = spectrum.shape
    step = np.arange(-int(upsample), int(upsample) + 1, dtype=np.float64) / float(upsample)
    sy = dy0 + step
    sx = dx0 + step
    kern_y = np.exp(2j * np.pi * np.outer(sy, np.fft.fftfreq(ny)))
    kern_x = np.exp(2j * np.pi * np.outer(np.fft.fftfreq(nx), sx))
    block = np.real(kern_y @ spectrum @ kern_x)
    if radius_px is not None:
        inside = (sy[:, None] ** 2 + sx[None, :] ** 2) <= radius_px * radius_px
        block = np.where(inside, block, -np.inf)
    iy, ix = np.unravel_index(int(np.argmax(block)), block.shape)
    return float(sy[iy]), float(sx[ix])


def estimate_shift(
    reference: np.ndarray,
    moved: np.ndarray,
    pixel_size_m: float,
    *,
    search_radius_m: float | None = None,
    keep_periods_m: tuple[float | None, float | None] | None = None,
    whiten: bool = True,
    upsample: int = 100,
) -> ShiftEstimate:
    """Where ``moved``'s content sits relative to ``reference``, to a fraction of a pixel.

    Refuses — never clamps — a ``search_radius_m`` that is not smaller than
    half the shortest entry of the reference's own :func:`lattice_ambiguity`
    — the wide reading, grey band included, because a window is a safety rule
    and a lattice that merely might be there aliases just as thoroughly —
    unless ``keep_periods_m`` genuinely suppresses the comb: the band's
    weight at the first lattice order must fall to ``0.2`` or below, which
    takes a low-pass of at least 1.79 times that translation. Declaring a
    band merely coarser than the lattice is not enough and is not accepted --
    a low-pass equal to the lattice constant still passes 0.61 of the first
    order, which lifted the refusal while suppressing nothing. A clamp of the
    window is what returns "-10.07 px with 0.37 px of scatter" for a sample
    that moved +6.5 px (DESIGN §3.17), and the alias a clamp leaves you with
    does not announce itself: on a lattice with weak landmarks moved by one
    lattice constant plus 0.6 px, the narrow window answers 10.44 px out at a
    confidence of 6.96, against 1.10 for the correct answer.

    Declare a band through ``keep_periods_m``; do NOT low-pass the frames and
    hand the filtered pair in. It gains nothing — whitening divides the
    attenuation back out, so the comb is at full weight in the cross-power
    spectrum either way — and it hides the lattice from the confirmation that
    guards the window: measured on the contaminated fixture, filtering the
    frames drops the confirmation contrast from +1.11 to +0.19 and would have
    admitted a window three lattice constants wide for an answer (-9.10,
    +3.27) px out, where the same band declared here refuses that window and
    biases by (-0.25, +0.02) px in the one it allows. The grey band of
    :func:`lattice_ambiguity` is what still catches the pre-filtered pair,
    and it is a backstop, not a licence.

    ``whiten`` defaults on for the crystal case and costs a factor 1.4 to 2.1
    in RMS on aperiodic content (0.083 px against 0.060 px at 8 counts/px);
    pass ``whiten=False`` when registering on aperiodic landmarks. The
    returned displacement is guaranteed to lie inside ``search_radius_m``.
    """
    ref = np.asarray(reference, dtype=np.float64)
    mov = np.asarray(moved, dtype=np.float64)
    if ref.shape != mov.shape:
        raise ValueError(f"frames differ in shape: {ref.shape} vs {mov.shape}")
    if ref.ndim != 2:
        raise ValueError(f"a frame is a 2-D array; got {ref.ndim} dimensions")
    pixel_size_m = float(pixel_size_m)
    if pixel_size_m <= 0.0:
        raise ValueError(f"pixel size must be positive, got {pixel_size_m}")
    confirmed, ambiguity = _lattice_translations(ref, pixel_size_m)
    lattice_confirmed = bool(ambiguity) and ambiguity == confirmed
    if ambiguity:
        shortest = min(float(np.hypot(*period)) for period in ambiguity)
        # The lift is earned by SUPPRESSION, not by declaration: what matters
        # is the weight the band actually leaves at the first lattice order.
        # A low-pass equal to the lattice constant still passes 0.61 of it and
        # returned the one-lattice-constant alias, confidently.
        declared = None if keep_periods_m is None else keep_periods_m[0]
        passed = None
        if declared is not None:
            ratio = float(declared) / shortest
            passed = float(np.exp(-0.5 * ratio * ratio))
        suppressed = passed is not None and passed <= _LATTICE_SUPPRESSED_WEIGHT
        radius = float("inf") if search_radius_m is None else float(search_radius_m)
        if not suppressed and radius >= 0.5 * shortest:
            if passed is None:
                remedy = (
                    "Narrow the window, or pass keep_periods_m to suppress the lattice and "
                    "register on an aperiodic landmark instead."
                )
            else:
                remedy = (
                    f"The declared low-pass of {float(declared) * 1e12:.1f} pm still passes "
                    f"{passed:.3f} of the first lattice order, so it does not suppress the "
                    f"comb; it would have to keep periods coarser than "
                    f"{shortest * MIN_SUPPRESSING_COARSE_FACTOR * 1e12:.1f} pm to do that. "
                    "Narrow the window instead."
                )
            repeats = (
                "repeats under"
                if lattice_confirmed
                else "may repeat under (unconfirmed, but a lattice that might be there aliases "
                "just as well as one that is)"
            )
            raise ValueError(
                f"a search radius of {radius * 1e12:.1f} pm is not smaller than half the "
                f"shortest translation this frame {repeats} ({shortest * 1e12:.1f} pm): "
                f"every answer in that window is defined only modulo the lattice. {remedy}"
            )
    spectrum = np.fft.fft2(_prepared(mov)) * np.conj(np.fft.fft2(_prepared(ref)))
    if whiten:
        spectrum = spectrum / np.maximum(np.abs(spectrum), _EPS)
    if keep_periods_m is not None:
        spectrum = spectrum * _band_weight(ref.shape, pixel_size_m, keep_periods_m)
    correlation = np.fft.fftshift(np.real(np.fft.ifft2(spectrum)))
    ny, nx = ref.shape
    cy, cx = ny // 2, nx // 2
    yy = (np.arange(ny) - cy)[:, None]
    xx = (np.arange(nx) - cx)[None, :]
    radius_px = float("inf") if search_radius_m is None else float(search_radius_m) / pixel_size_m
    if search_radius_m is None:
        mask = np.ones(correlation.shape, dtype=bool)
    else:
        mask = (yy**2 + xx**2) <= radius_px**2
    iy, ix = np.unravel_index(int(np.argmax(np.where(mask, correlation, -np.inf))), (ny, nx))
    peak = float(correlation[iy, ix])
    if peak <= 0.0:
        raise ValueError(
            "the whitened correlation has no peak: these two frames carry no common "
            "structure to register. A blanked detector, a frame of constant counts and "
            "an empty vacuum view all land here, and the honest answer is that there is "
            "no shift to measure — not a shift of half the frame, which is what the "
            "argmax of an all-zero correlation reports."
        )
    dy0, dx0 = float(iy - cy), float(ix - cx)
    away = ((yy - dy0) ** 2 + (xx - dx0) ** 2) > 4.0
    second = float(np.max(np.where(mask & away, correlation, -np.inf)))
    dy, dx = _refine(spectrum, dy0, dx0, upsample, None if search_radius_m is None else radius_px)
    return ShiftEstimate(
        dx_m=dx * pixel_size_m,
        dy_m=dy * pixel_size_m,
        confidence=float(peak / second) if second > 0.0 else float("inf"),
        ambiguity_m=ambiguity,
        search_radius_m=None if search_radius_m is None else float(search_radius_m),
        lattice_confirmed=lattice_confirmed,
    )


@dataclass(frozen=True)
class DriftFit:
    """A velocity, its error bar, and what the series cost to get it."""

    vx_m_per_s: float
    vy_m_per_s: float
    #: The standard error of the slope, from the fit's own residuals, and
    #: calibrated only against the error model the fit was told. Measured 1
    #: sigma coverage over 400 draws, nominal 0.683: 0.705 on independent
    #: displacements, and on a chain from :func:`accumulate` 0.145 read
    #: plainly against 0.670 with ``errors="accumulated"`` — the flag is what
    #: makes this number mean anything on a chain. It is a precision either
    #: way; the accuracy is the twin's bias table (DESIGN §3.17), and row 5
    #: there sits 3.5 sigma out on a bias no error model can absorb.
    vx_sigma_m_per_s: float
    vy_sigma_m_per_s: float
    #: Only a "velocity+settle" fit reports these; a straight-line fit says None.
    settle_amplitude_m: float | None
    settle_time_s: float | None
    #: RMS of the two-dimensional residual over the fitted points, metres —
    #: over the INCREMENTS when the fit was told ``errors="accumulated"``,
    #: since those are the points it put to least squares.
    #:
    #: This is the tell for a pair that slipped, and the sigma beside it is
    #: not. Drop one lattice constant into the middle of a fifteen-pair
    #: series and the fitted velocity moves from +93 to +131 pm/s on a truth
    #: of +100 — while the sigma grows with it, 5.0 to 36 pm/s, so the fit
    #: stays exactly as self-consistent as it was: 1.3 sigma from the truth
    #: before the slip and 0.9 after. Neither number says a frame slipped.
    #: The residual does — 13 pm to 77 pm on that series — because a step is
    #: not a line and least squares cannot hide that.
    residual_m: float
    #: Points PUT TO the fit, not frames acquired: a series hands over one
    #: displacement per frame — its reference frame at zero displacement plus
    #: one per pair after it — so a sixteen-frame series fits sixteen points
    #: over fifteen intervals.
    frames: int
    span_s: float
    #: What the series deposited, or 0.0 where the caller did not price it —
    #: the beam current is not on the Microscope surface.
    dose_e_per_nm2: float


def accumulate(estimates: Sequence[ShiftEstimate]) -> tuple[ShiftEstimate, ...]:
    """Consecutive-pair shifts in, displacements from the first frame out.

    A series is registered pair by pair rather than every frame against the
    first, because the accumulated drift outgrows any window a periodic field
    allows long before the series ends: at 100 pm/s and a 0.56 s frame period
    sixteen frames walk 27 px, where MoS2's lattice caps the window at 5.
    The cost of accumulating is a random walk in the total, and a plain
    least-squares fit through one reports a sigma four times too small
    because it assumes the errors are independent — which accumulation is
    exactly what destroys. So a chain from here is fitted with
    ``fit_drift(..., errors="accumulated")``, which differences the design
    back into the increments these pairs were: measured over 400 draws of a
    fifteen-pair series, 1 sigma coverage 0.670 declared against 0.145
    undeclared, on a nominal 0.683. The accuracy is a separate question and
    the twin's bias table (DESIGN §3.17) is where it is answered.

    ``confidence`` carried forward is the WORST of the pairs summed so far: a
    chain is as trustworthy as its weakest link, and reporting the last pair's
    confidence would hide the one that slipped. ``search_radius_m`` goes the
    other way and is dropped to None: a window bounds one pair's answer and
    bounds nothing about a sum of them, and carrying the last pair's number
    would read as a bound the displacement does not have. ``ambiguity_m`` and
    ``lattice_confirmed`` do travel, because the lattice the pair aliases by
    is the lattice the whole chain aliases by.
    """
    out: list[ShiftEstimate] = []
    x = y = 0.0
    worst = float("inf")
    for estimate in estimates:
        x += estimate.dx_m
        y += estimate.dy_m
        worst = min(worst, estimate.confidence)
        out.append(
            ShiftEstimate(
                dx_m=x,
                dy_m=y,
                confidence=worst,
                ambiguity_m=estimate.ambiguity_m,
                search_radius_m=None,
                lattice_confirmed=estimate.lattice_confirmed,
            )
        )
    return tuple(out)


def _design_matrix(times: np.ndarray, tau: float | None, origin: float) -> np.ndarray:
    """``[1, t]``, or ``[1, t, exp(-(t - origin) / tau)]`` when a settle is fitted."""
    columns = [np.ones(times.size), times]
    if tau is not None:
        columns.append(np.exp(-(times - origin) / tau))
    return np.stack(columns, axis=1)


def _solved(
    times: np.ndarray, values: np.ndarray, tau: float | None, accumulated: bool
) -> tuple[np.ndarray, np.ndarray, int]:
    """The design and data actually put to least squares, and the velocity's column.

    For independent errors that is the displacements themselves. For an
    accumulated chain it is their INCREMENTS: every row differenced against
    the one before it, so the constant column goes to zero and is dropped,
    the velocity column becomes ``dt``, and a settle column becomes its own
    increment. What is left is one independent measurement per interval,
    which is what the pairs were, and least squares on that is the weighted
    mean of the per-interval velocities rather than a line through a random
    walk.

    Nothing here is placed at an absolute time, and that is deliberate: only
    differences of ``times_s`` enter, so the whole arm is invariant under the
    origin the caller measured them from. An earlier version put a virtual
    ``(t = 0, s = 0)`` point in front, which used one more interval and was
    right only when ``t = 0`` really was the reference frame — a series of
    instrument timestamps starting at +100 s fitted +0.61 pm/s for a truth of
    +100, confidently, with only the residual to say so. N displacements
    therefore give N-1 intervals here. A caller who wants the reference
    frame's own interval back can have it, and exactly rather than by
    assumption: put that frame in the series as ``(its time, zero
    displacement)``.
    """
    origin = float(times.min())
    design = _design_matrix(times, tau, origin)
    if not accumulated:
        return design, values, 1
    return np.diff(design, axis=0)[:, 1:], np.diff(values, axis=0), 0


def _settle_tau(times: np.ndarray, values: np.ndarray, accumulated: bool) -> float:
    """The best tau for ``[1, t, exp(-t/tau)]`` over a geometric grid of forty.

    A grid rather than a nonlinear solve: the model has one nonlinear
    parameter, the grid is 40 points of a linear least-squares fit each, and
    a deterministic answer is worth more here than a converged one. DESIGN
    §3.14 models the settle as a single exponential, so a single exponential
    is what this fits — no state-space tracker. The residual it minimises is
    the one the caller's error model will be scored on, so the grid searches
    the differenced system when that is what gets solved.
    """
    span = float(times.max() - times.min())
    best: tuple[float, float] | None = None
    for tau in np.geomspace(max(span / 50.0, 1e-6), max(span * 2.0, 1e-5), 40):
        design, data, _ = _solved(times, values, float(tau), accumulated)
        coefficients, *_ = np.linalg.lstsq(design, data, rcond=None)
        residual = float(((data - design @ coefficients) ** 2).sum())
        if best is None or residual < best[0]:
            best = (residual, float(tau))
    if best is None:  # pragma: no cover - the grid is never empty
        raise ValueError("no settle time constant could be fitted")
    return best[1]


def fit_drift(
    shifts: Sequence[ShiftEstimate],
    times_s: Sequence[float],
    *,
    model: Literal["velocity", "velocity+settle"] = "velocity",
    dose_e_per_nm2: float = 0.0,
    errors: Literal["independent", "accumulated"] = "independent",
) -> DriftFit:
    """Least squares through a series of displacements. Metres and seconds in, m/s out.

    ``shifts`` are displacements from one reference — :func:`accumulate` is
    what turns a pairwise series into them — and ``times_s`` their instrument
    times on any common origin. The sigma is the standard error of the slope
    from the fit's own residuals; it is a precision, not an accuracy, and
    DESIGN §3.17 records the bias beside it.

    ``errors`` is the one thing the numbers cannot say for themselves, so the
    caller has to. ``"independent"`` is a displacement per point, each
    measured against the same reference; ``"accumulated"`` is a chain from
    :func:`accumulate`, where an error made once is carried to the end of the
    series and the displacements are a random walk. The fit is the same line
    either way and the velocity barely moves; what changes is the sigma, and
    it changes by a lot in BOTH directions. Measured over 400 draws of a
    fifteen-pair series, nominal coverage 0.683: undeclared on a chain the 1
    sigma interval covers the truth 0.145 of the time, a sigma four times too
    small; declared, 0.670. And declared wrongly the other way —
    ``"accumulated"`` on errors that really are independent — it covers
    1.000, a sigma four times too large. There is no safe default that fits
    both, so the default is the plain reading and the caller says when it is
    wrong.

    Those numbers are the straight-line model. ``"velocity+settle"`` fits one
    more parameter by a grid search and the sigma does not price it: the same
    measurement on a settling fixture covers 0.438, so read a settle fit's
    sigma as the line's sigma and not as the whole uncertainty.

    ``errors="accumulated"`` uses only differences of ``times_s``, so it does
    not care what origin they were measured from; what it costs for that is
    the interval between the reference frame and the first point, which is
    not on the axis. Put the reference frame in the series as ``(its time,
    zero displacement)`` to get that interval back. The times must be INSTRUMENT
    seconds (the twin's ``twin_time_s``, a real column's timestamps): a
    cadence read off the wall clock of a twin running at ``time_scale = 0``
    fits perfectly and is wrong by the ratio of the two clocks, and no
    goodness of fit can see that.

    ``model="velocity+settle"`` always reports a ``settle_time_s``, because
    the grid always has a best point; it is ``settle_amplitude_m`` that says
    whether there was a settle to find. An amplitude far below the residual
    is a tau fitted to noise, and should be read as no settle rather than as
    a fast one.
    """
    times = np.asarray(times_s, dtype=np.float64)
    values = np.asarray([[s.dx_m, s.dy_m] for s in shifts], dtype=np.float64)
    count = int(times.size)
    if values.shape[0] != count:
        raise ValueError(f"{values.shape[0]} shifts for {count} times")
    if count < 3:
        raise ValueError(f"a velocity and its sigma need at least three points, got {count}")
    span = float(times.max() - times.min())
    if not span > 0.0:
        # Four frames stamped with one time fit vx = 60 pm/s at sigma 31.6 and
        # span 0.0 s, which is arithmetic rather than measurement: nothing in
        # the series says anything moved per second.
        raise ValueError(
            f"a velocity needs a time base and these {count} points span {span} s: "
            "either the clock did not advance or the times came from somewhere "
            "that does not measure one"
        )
    if errors not in ("independent", "accumulated"):
        raise ValueError(f"unknown error model {errors!r}")
    accumulated = errors == "accumulated"
    tau: float | None = None
    if model == "velocity+settle":
        if count < 4:
            raise ValueError(f"a velocity+settle fit needs at least four points, got {count}")
        tau = _settle_tau(times, values, accumulated)
    elif model != "velocity":
        raise ValueError(f"unknown drift model {model!r}")
    design, data, velocity = _solved(times, values, tau, accumulated)
    if int(np.linalg.matrix_rank(design)) < design.shape[1]:
        # Times that repeat can leave the settle column an exact combination
        # of the other two. lstsq answers such a design by pseudo-inverse,
        # which is a choice among infinitely many, and the sigma it reports
        # for that choice is meaningless rather than large.
        raise ValueError(
            f"the {model} design over these {count} {errors} times is rank deficient, so its "
            "velocity is one of infinitely many that fit equally well; give the "
            "series distinct times, or fit the straight line only"
        )
    coefficients, *_ = np.linalg.lstsq(design, data, rcond=None)
    residuals = data - design @ coefficients
    dof = max(data.shape[0] - design.shape[1], 1)
    variance = (residuals**2).sum(axis=0) / dof
    gram = np.linalg.pinv(design.T @ design)
    sigma = np.sqrt(np.maximum(variance * float(gram[velocity, velocity]), 0.0))
    settle: float | None = None
    if tau is not None:
        settle = float(np.hypot(coefficients[-1, 0], coefficients[-1, 1]))
    return DriftFit(
        vx_m_per_s=float(coefficients[velocity, 0]),
        vy_m_per_s=float(coefficients[velocity, 1]),
        vx_sigma_m_per_s=float(sigma[0]),
        vy_sigma_m_per_s=float(sigma[1]),
        settle_amplitude_m=settle,
        settle_time_s=tau,
        residual_m=float(np.sqrt((residuals**2).sum(axis=1).mean())),
        frames=count,
        span_s=span,
        dose_e_per_nm2=float(dose_e_per_nm2),
    )


#: Points on the geometric grid the settle's time constant is searched over.
#: A grid rather than a nonlinear solve, for the reason :func:`fit_drift`'s
#: ``_settle_tau`` gives: one nonlinear parameter, forty linear fits, and a
#: deterministic answer is worth more here than a converged one.
_SETTLE_GRID = 40

#: How far apart two orders' fast-axis components must be before the row DFT
#: is allowed to call them two measurements, in samples of ``1/nx``. Two, the
#: Hann window's main lobe, and the number is measured rather than taken from
#: the window: on a two-reflection frame sheared by a known (+100, -50) pm/s,
#: swept over five amplitude ratios (1:1 to 16:1) and four relative phases,
#: the worst error and the residual it came with are
#:
#: ==================  ====================  ==========
#: separation (1/nx)   worst error (pm/s)    residual
#: ==================  ====================  ==========
#: 0.5                 1289.5                0.33 rad
#: 1.0                 1279.7                0.35
#: 1.5                 1269.1                0.09
#: 1.75                1265.2                0.05
#: **1.85**            **1.20**              0.03
#: 2.0                 0.05                  0.0009
#: 2.5                 0.75                  0.018
#: 3.43 (the twin)     0.27                  0.006
#: ==================  ====================  ==========
#:
#: A cliff of three orders of magnitude between 1.75 and 1.85, and everything
#: at or above two samples is right to 0.75 pm/s — under the 0.95 pm/s bias
#: floor a declared calibration carries at the headline cadence.
#:
#: An equal-amplitude pair is much more forgiving (0.09 pm/s at 1.5 samples)
#: and it is the case that makes a one-sample bar look safe. It is not the
#: case a lattice presents. With a 4:1 or 8:1 ratio the weaker reflection's
#: row phase is captured by leakage from the stronger, both slopes come back
#: equal, and the 2 x 2 solve blows the equal pair up — and the leaked phase
#: is still a clean straight line, so the residual sits at 0.05 to 0.18 rad
#: and the 0.3 rad gate never fires. **The residual is not a second net over
#: this band**, which is why the bar has to be where the physics puts it
#: rather than where the gate can be relied on to help.
#:
#: The unit is samples of ``1/nx`` and not cycles per pixel: the same
#: separations at 128, 256 and 512 columns give worst errors of 1259, 1279
#: and 1289 pm/s at one sample and 0.07, 0.05 and 0.00 at two.
#:
#: The price is named rather than hidden. The twin's MoS2 over a 4 nm field
#: separates its two orders by 3.43 samples whatever the pixel count — that
#: number is the field in lattice constants, not the sampling — so the shipped
#: fixture keeps 1.7x of margin and the same crystal over a 2 nm field is
#: refused. On the table above that refusal is the right answer.
_FAST_AXIS_RESOLUTION_SAMPLES = 2.0


def _weighted_line(
    rows: np.ndarray, phase: np.ndarray, weight: np.ndarray, tau_rows: float | None = None
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """``[1, r]`` — or ``[1, r, exp(-r/tau)]`` — weighted by the reflection's own power.

    The weight is ``|amplitude|^2`` rather than ``|amplitude|``: a row whose
    reflection has died carries no phase, and squaring is what makes a
    contamination band drop out with its weight instead of dragging the slope.
    Returns the coefficients, the slope's standard error, the residual and the
    weights, because every caller here needs all four.

    The standard error is the textbook weighted one,
    ``sqrt(sum(w e^2) / (n - p) / Sxx_w)``, and it is written out here because
    an earlier version of this function returned ``sqrt(n)`` times it — 22.63x
    at 512 rows. That is not a rounding: a sigma too large by 22x reports a
    real measurement as noise, and the 128 px / 10 us frame that this route was
    said to refuse itself on is in fact a 17-sigma answer. Its coverage is
    tested rather than argued (300 draws at each of two noise levels put the
    truth inside the 1-sigma interval 0.65 to 0.71 of the time, against the
    0.683 a Gaussian promises).
    """
    w = np.asarray(weight, dtype=np.float64) ** 2
    columns = [np.ones(rows.size), rows]
    if tau_rows is not None:
        columns.append(np.exp(-rows / float(tau_rows)))
    design = np.stack(columns, axis=1)
    root = np.sqrt(w)
    coefficients, *_ = np.linalg.lstsq(design * root[:, None], phase * root, rcond=None)
    residual = phase - design @ coefficients
    total = float(w.sum())
    if not total > 0.0:
        # Not one row carries the reflection, so there is no line here to put
        # a standard error on. Returned as infinite rather than computed:
        # every quantity below divides by this total, and a nan would travel
        # into the velocity solve as a weight rather than stopping there.
        return coefficients, float("inf"), residual, w
    mean = float((w * rows).sum() / total)
    sxx = float((w * (rows - mean) ** 2).sum())
    dof = max(rows.size - design.shape[1], 1)
    variance = float((w * residual**2).sum() / total) / dof
    sigma = float(np.sqrt(variance * total / sxx)) if sxx > 0.0 else float("inf")
    return coefficients, sigma, residual, w


def _plain_slope(phase: FramePhase) -> float:
    """The rad-per-row of one reflection's phase, with nothing else fitted.

    :func:`_weighted_slope` is the closed form of exactly the fit
    :func:`_weighted_line` would ask ``lstsq`` for with no settle column, so
    this is that and not a third weighted-slope routine.
    """
    return _weighted_slope(phase.rows, phase.phase_rad, phase.weight)


def _settle_tau_rows(phases: Sequence[FramePhase], span: float) -> float:
    """The best tau, in ROWS, over a geometric grid, jointly over every reflection."""
    best: tuple[float, float] | None = None
    for tau in np.geomspace(max(span / 50.0, 1.0), max(span * 2.0, 2.0), _SETTLE_GRID):
        total = 0.0
        for phase in phases:
            _, _, residual, w = _weighted_line(
                phase.rows, phase.phase_rad, phase.weight, float(tau)
            )
            total += float((w * residual**2).sum() / w.sum())
        if best is None or total < best[0]:
            best = (total, float(tau))
    if best is None:  # pragma: no cover - the grid is never empty
        raise ValueError("no settle time constant could be fitted")
    return best[1]


def _reciprocal_peaks(
    frame: np.ndarray, pixel_size_m: float, *, peak_ratio: float = 20.0
) -> tuple[tuple[float, float], ...]:
    """Up to two non-collinear reciprocal peaks, in 1/m, as candidates to refine.

    The same spectral pass :func:`_lattice_translations` makes, stopping one
    step earlier: it wants translations and this wants the reflections
    themselves. The ring test and the partner rule are :func:`_strongest`'s and
    are not repeated.
    """
    power = np.abs(np.fft.fft2(_prepared(frame))) ** 2
    ny, nx = power.shape
    ky, kx = _freq_grid(power.shape, float(pixel_size_m))
    k2 = ky**2 + kx**2
    k_min = 3.0 / (max(ny, nx) * float(pixel_size_m))
    live = k2 > k_min**2
    if not live.any():
        return ()
    work = np.where(live, power, 0.0)
    first = _strongest(power, work, live, k2, ky, kx, peak_ratio, None)
    if first is None:
        return ()
    g1, brightest = first
    second = _strongest(power, work, live, k2, ky, kx, peak_ratio, g1, 1e-6 * brightest)
    return (g1,) if second is None else (g1, second[0])


def _apparent_order(
    frame: np.ndarray, pixel_size_m: float, g_inv_m: tuple[float, float], *, iterations: int = 4
) -> tuple[float, float]:
    """The reflection this frame actually carries, to a fraction of a DFT sample.

    A fixed point on the phase gradient: a residual slope down the rows is
    exactly the mismatch in the slow component, and down the columns the
    mismatch in the fast one, so four passes of :func:`row_phases` refine a
    parabolic peak far past what the DFT grid resolves. This is the frame's
    APPARENT lattice, which is what a dwell pair extrapolates and what a
    single frame must never use as its own reference.
    """
    values = np.asarray(frame, dtype=np.float64)
    transposed = np.ascontiguousarray(values.T)
    px = float(pixel_size_m)
    gx, gy = float(g_inv_m[0]), float(g_inv_m[1])
    for _ in range(int(iterations)):
        gy += _plain_slope(row_phases(values, px, (gx, gy))) / (2.0 * np.pi * px)
        gx += _plain_slope(row_phases(transposed, px, (gy, gx))) / (2.0 * np.pi * px)
    return (gx, gy)


def _refuse_unresolved_orders(
    scan_orders: Sequence[tuple[float, float]], pixel_size_m: float, columns: int
) -> None:
    """Refuse orders the row DFT would sum rather than separate.

    :func:`row_phases` selects on a reflection's FAST component alone, so two
    orders whose fast components sit within the row DFT's own resolution are
    one measurement and not two — and the 2 x 2 solve then inverts a matrix
    built from a number it was handed twice. A real cosine carries every
    reflection with BOTH signs, so ``+f`` and ``-f`` collide exactly as ``+f``
    and ``+f`` do (the comparison below is therefore on ``|f|``), and an order
    whose own fast component is zero collides with its own conjugate.

    Those are not corner cases, they are the two orientations an operator
    aligns to: a hexagonal lattice at 0 deg to the fast axis has ``g2``'s fast
    component the exact negative of ``g3``'s, and at 30 deg one of the family
    has none at all. Measured on a three-cosine lattice, the slope error there
    is 3.4e-1 rad/row against a signal of 1.6e-2 — twenty-one times the whole
    answer; on the two-reflection fixture of ``_FAST_AXIS_RESOLUTION_SAMPLES``
    the band below the bar costs up to 1290 pm/s against a truth of
    (+100, -50), at residuals of 0.05 to 0.35 rad that the model gate mostly
    does not see. This refusal is the only thing standing there.

    What this checks is the orders it is GIVEN, mapped onto the scan, and not
    the lattice they generate: a third reflection the frame carries and the
    caller did not declare is beyond what this function can see. Choosing
    orders 5 to 25 deg off the fast axis is what keeps that case away, and
    :func:`row_phases` documents the measurement behind those angles.
    """
    resolution = _FAST_AXIS_RESOLUTION_SAMPLES / float(columns)
    fast = [abs(float(g[0]) * pixel_size_m) for g in scan_orders]
    for index, value in enumerate(fast):
        if value < resolution:
            raise ValueError(
                f"order {index} of the reference has a fast-axis component of {value:.2e} "
                f"cycles per pixel, which this frame's {columns} columns cannot separate from "
                f"its own conjugate ({resolution:.2e} is what they resolve). A real picture "
                "carries every reflection with both signs, so demodulating at a fast-axis "
                "frequency of zero sums +g with -g and leaves a phase that is real: no slope, "
                "no velocity. This is a hexagonal lattice at 30 degrees to the fast axis, and "
                "the fix is a reference order that is not -- between 5 and 25 degrees every "
                "reflection reads to 2.6e-5 rad/row."
            )
    for i in range(len(fast)):
        for j in range(i + 1, len(fast)):
            if abs(fast[i] - fast[j]) < resolution:
                raise ValueError(
                    f"the row DFT cannot tell reference orders {i} and {j} apart: their "
                    f"fast-axis components are {fast[i]:.4e} and {fast[j]:.4e} cycles per "
                    f"pixel, {abs(fast[i] - fast[j]):.2e} apart, against the {resolution:.2e} "
                    f"this frame's {columns} columns resolve. row_phases demodulates on the "
                    "fast component alone and a real picture carries every reflection with "
                    "both signs, so these two are SUMMED into one phase and the 2 x 2 solve "
                    "is handed the same number twice. This is a hexagonal lattice at 0 "
                    "degrees to the fast axis (g2's fast component is the exact negative of "
                    "g3's), where the slope error measures 3.4e-1 rad/row against a signal "
                    "of 1.6e-2. Declare orders whose fast components differ."
                )


def _refuse_a_reference_that_is_not_a_basis(design: np.ndarray) -> None:
    """Refuse a reference that cannot give a vector, rather than solving it anyway.

    One reflection constrains ``v`` along ``g`` and says nothing across it, so
    a 1 x 2 solve is underdetermined and ``pinv`` answers it with the
    minimum-norm vector — a number, not a measurement. Measured on the
    synthetic frame whose truth is (+100, -50) pm/s, one order returns
    (+79.6, +22.4) with a sigma of 0.003 pm/s, a confirmed lattice and a clean
    residual: wrong by 72 pm/s in y and confident about it. Two COLLINEAR
    orders are the same rank-one system with an extra row.

    Near-collinear is not refused here and does not need to be: the sigma the
    fit reports is the honest one, and it grows without bound as the pair
    closes, so a caller reading the significance sees it. What this refuses is
    the case where there is no answer at all to be uncertain about.
    """
    if design.shape[0] < 2:
        raise ValueError(
            f"drift_from_frame needs two non-collinear reference orders and was given "
            f"{design.shape[0]}: one reflection fixes the component of v along its own g "
            "and leaves the component across it entirely free, so the 1 x 2 solve is "
            "underdetermined and its minimum-norm answer is not a measurement -- on the "
            "synthetic fixture one order reports (+79.6, +22.4) pm/s for a truth of "
            "(+100, -50), with a sigma of 0.003 pm/s. Declare a second order, or take the "
            "two-frame route (plans.steps.drift_series)."
        )
    singular = np.linalg.svd(design, compute_uv=False)
    if singular[-1] <= 1e-9 * singular[0]:
        raise ValueError(
            "the reference orders are collinear, so they span one direction and not two: "
            f"their design matrix has singular values {singular[0]:.3e} and "
            f"{singular[-1]:.3e}, a ratio of {singular[-1] / singular[0]:.1e}. Every order "
            "then measures the same projection of v and the component across it stays "
            "free, which is the one-order case with more rows. Declare orders from two "
            "different lattice directions."
        )


@dataclass(frozen=True)
class FrameDriftEstimate:
    """What one frame — or a dwell pair — says the sample is doing.

    ``velocity_m_per_s`` is in IMAGE (scan) axes, as :class:`ShiftEstimate`'s
    displacement is, so a beam-shift correction takes it unchanged and the
    stage branch keeps ``correct_drift``'s image-aligned-axes caveat (DESIGN
    §3.17).

    ``sigma_m_per_s`` is the fit's own weighted standard error and is a
    PRECISION. Read it as a bound rather than as a scatter: the per-row
    residual is dominated by the sample's own structure, which repeats
    identically from frame to frame, so it over-states the frame-to-frame
    scatter — measured (0.085, 0.241) pm/s against a scatter of (0.032, 0.076)
    at the headline cadence, 2.7x and 3.2x. It over-states in the safe
    direction, and at a cadence where the structure is no longer what
    dominates it tracks the scatter closely: at 128 px / 10 us the mean sigma
    over eight frames is (6.34, 13.20) pm/s against a scatter of
    (6.06, 8.54).

    Its coverage is tested rather than argued (``_weighted_line``, and
    ``test_the_reported_sigma_covers_the_truth_as_often_as_it_says_it_does``).
    An earlier version of this returned ``sqrt(n_rows)`` times the standard
    error — 22.63x at 512 rows — and the property that was built on it, that
    this route refuses itself at the series' own cadence, was an artefact of the bug:
    the honest reading of those frames is 13 to 19 sigma.

    ``bias_floor_m_per_s`` is what the declared calibration PRICES,
    ``sigma_C * pixel / line_period``, and it is a separate number because a
    bias is not a sigma and no error model absorbs one. Price rather than
    bound is the measured word for the single frame: on pure skews of 0.001,
    0.005 and 0.01 with the matrix left at the identity and only the sigma
    declared, the velocity misses the image-axes truth by 1.131, 5.071 and
    10.164 pm/s against floors of 0.954, 4.768 and 9.537 — the size of the
    thing, 1.06x to 1.19x of it, and 0.86x on the twin's 1 % anisotropy plus
    0.5 % skew. That is why the test that holds this claim asserts a factor of
    two either side rather than an inequality.
    :func:`drift_from_dwell_pair` multiplies it by
    :func:`_extrapolation_leverage`: a wrong calibration is an error in the
    reference that route extrapolates, so it rides the same ``T -> 0`` lever
    the noise does. Measured on the one construction where the error is purely
    the calibration's — frame b at a field 0.2 % smaller — the velocity misses
    by 0.78 of the levered floor at a period ratio of 4 and 0.87 at 1.25,
    against 1.47 and 6.15 of the unlevered one.

    ``line_period_s`` is the ``T_line`` the estimate USED, flyback included,
    and it is reported beside the answer because a wrong flyback scales the
    velocity by exactly the same factor: ignoring a 1 ms flyback measured
    1.244x high at 256 columns and 1.122x at 512.
    """

    velocity_m_per_s: tuple[float, float]
    sigma_m_per_s: tuple[float, float]
    bias_floor_m_per_s: float
    line_period_s: float
    calibration: ScanCalibration
    #: What it demodulated at, in 1/m and in the scan's own axes — earned from
    #: a dwell pair or ``C^T g`` of a declared lattice. Reported so a later
    #: single frame on the same field can be given the same reference —
    #: **together with** ``line_period_s``, and never without it. A pair-earned
    #: reference is an extrapolation to zero line period, so it carries the
    #: earning frame's own ``T_line`` inside it: handed to a single frame
    #: scanning at ``T_u``, it reports the velocity scaled by ``T_e / T_u``,
    #: exactly, with a clean residual and both axes significant. Measured on a
    #: 1 ms-flyback column, a reference earned with the flyback ignored and
    #: used with it declared reads +88.60 pm/s against a truth of +100, at a
    #: sigma of 0.86 — 13 sigma of wrong answer out of four numbers that look
    #: like any other four. ``recipes.measure_drift`` refuses the mismatch by
    #: name; a caller using this dataclass directly is on its own.
    reference_orders_inv_m: tuple[tuple[float, float], ...]
    #: ``(amplitude_m, tau_s)`` when ``fit_settle``, and the amplitude is the
    #: settle's size at ROW 0 of this frame: this function knows nothing about
    #: when the stage arrived, so a caller that does extrapolates it itself.
    settle: tuple[float, float] | None
    residual_rms_rad: float
    orders_used: int
    frames: int
    lattice_confirmed: bool

    @property
    def speed_m_per_s(self) -> float:
        return float(np.hypot(*self.velocity_m_per_s))


def _estimate_at(
    values: np.ndarray,
    pixel_size_m: float,
    line_period_s: float,
    scan_orders: Sequence[tuple[float, float]],
    calibration: ScanCalibration,
    fit_settle: bool,
    residual_max_rad: float,
    frames: int,
) -> FrameDriftEstimate:
    """The fit itself, shared by the declared route and the dwell pair."""
    design = np.asarray(scan_orders, dtype=np.float64).reshape(-1, 2)
    _refuse_a_reference_that_is_not_a_basis(design)
    phases = [row_phases(values, pixel_size_m, g) for g in scan_orders]
    span = float(phases[0].rows[-1] - phases[0].rows[0])
    tau_rows = _settle_tau_rows(phases, span) if fit_settle else None
    slopes: list[float] = []
    sigmas: list[float] = []
    settle_coefficients: list[float] = []
    weighted = total_weight = 0.0
    for phase in phases:
        coefficients, sigma, residual, w = _weighted_line(
            phase.rows, phase.phase_rad, phase.weight, tau_rows
        )
        slopes.append(float(coefficients[1]))
        sigmas.append(sigma)
        if tau_rows is not None:
            settle_coefficients.append(float(coefficients[2]))
        weighted += float((w * residual**2).sum())
        total_weight += float(w.sum())
    # Weighted least squares over the ORDERS, by each one's own standard
    # error. With two non-collinear orders this is algebraically the exact
    # 2 x 2 solve and every positive weight gives the same answer, so it costs
    # the shipped route nothing; with three or more it is the difference
    # between a measurement and an average. A third order the frame does not
    # actually carry contributes almost nothing to the weighted residual --
    # its rows weigh nothing, so neither the gate nor the reported residual
    # notices it -- but its phase is noise, so its own standard error comes
    # back 1243x the real orders' and its weight 6.4e-7 of theirs. Measured on
    # a two-reflection frame given a third reference the picture has no fringe
    # at: the unweighted solve reports (+116.8, -194.1) pm/s for a truth of
    # (+100, -50) at a residual of 4.6e-4, and this one reports (+100.00006,
    # -49.99997), 0.11 and 0.03 of its own sigma from the truth.
    observed = -np.asarray(slopes) / (2.0 * np.pi * line_period_s)
    spread = np.asarray(sigmas) / (2.0 * np.pi * line_period_s)
    usable = spread[np.isfinite(spread) & (spread > 0.0)]
    if not usable.size:
        raise ValueError(
            "no reference order in this frame carries a phase to fit: all "
            f"{len(scan_orders)} came back with a non-finite standard error, which is what "
            "a reflection with no rows behind it measures -- a frame with no fringe at the "
            "declared frequency at all, or one whose weight is concentrated in a single "
            "row. Left to the solve this is not an error but an answer: every weight is "
            "zero, the normal matrix is zero, and the pseudo-inverse of a zero matrix "
            "reports a velocity of exactly (0, 0) with a sigma of exactly (0, 0). Nothing "
            "is reported instead."
        )
    # A sigma of exactly zero is a fit with no residual at all, which happens
    # on synthetic data and never on a picture; floored rather than special-
    # cased, six orders of magnitude under the smallest real one.
    floor = float(usable.min()) * 1e-6
    weights = 1.0 / np.maximum(spread, floor) ** 2
    covariance = np.linalg.pinv(design.T @ (weights[:, None] * design))
    velocity = covariance @ (design.T @ (weights * observed))
    sigma_v = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    settle = None
    if tau_rows is not None:
        amplitudes = -np.asarray(settle_coefficients) / (2.0 * np.pi)
        vector = covariance @ (design.T @ (weights * amplitudes))
        settle = (float(np.hypot(*vector)), float(tau_rows * line_period_s))
    residual_rms = float(np.sqrt(weighted / total_weight)) if total_weight > 0.0 else 0.0
    if residual_rms > float(residual_max_rad):
        raise ValueError(
            f"the row phases do not follow the model this fit assumed: their weighted "
            f"residual is {residual_rms:.3f} rad against a bar of "
            f"{float(residual_max_rad):.3f}. A straight line plus one exponential is what "
            "DESIGN 3.14 models, so a residual above the bar is drift this frame cannot "
            "report -- a settle that was not fitted (model='velocity+settle'), a stage "
            "that moved mid-frame, or a reflection whose amplitude died in a band of rows. "
            "Nothing is reported: on a settling frame the straight line comes back at "
            "+41 pm/s for a truth of +100."
        )
    return FrameDriftEstimate(
        velocity_m_per_s=(float(velocity[0]), float(velocity[1])),
        sigma_m_per_s=(float(sigma_v[0]), float(sigma_v[1])),
        bias_floor_m_per_s=float(calibration.worst_sigma * pixel_size_m / line_period_s),
        line_period_s=float(line_period_s),
        calibration=calibration,
        reference_orders_inv_m=tuple((float(g[0]), float(g[1])) for g in scan_orders),
        settle=settle,
        residual_rms_rad=residual_rms,
        orders_used=len(scan_orders),
        frames=int(frames),
        lattice_confirmed=True,
    )


def drift_from_frame(
    frame: np.ndarray,
    pixel_size_m: float,
    line_period_s: float,
    *,
    calibration: ScanCalibration,
    orders: Sequence[tuple[float, float]] | None = None,
    fit_settle: bool = False,
    residual_max_rad: float = DRIFT_DEFAULTS.frame_residual_max_rad,
) -> FrameDriftEstimate:
    """The sample's velocity from ONE frame, by the lattice phase down the slow axis.

    A scanned frame is a clock: row ``r`` is taken at ``t0 + r * line_period_s``,
    so a sample moving at ``v`` shears it, and each reflection's phase advances
    by ``-2 pi (g . v) T_line`` per row. Two non-collinear reflections give
    ``v`` as a vector. There is no lattice ambiguity — the per-row increment is
    a four-hundredth of a cycle, not a jump between samples — and no prior on
    ``|v|`` is needed, which is the whole reason this exists beside
    :func:`estimate_shift`.

    ``orders`` are the reference reciprocal vectors in the SPECIMEN's axes,
    1/m, and ``calibration`` maps them onto the scan (``C^T g``). They are
    REQUIRED, and the reason is geometry rather than convenience: a constant
    drift maps the raster affinely, an affinely mapped lattice is still a
    lattice, so the reflections this frame carries are the drifted ones and
    demodulating at them measures a slope of zero to machine precision
    (4.5e-19 rad/row measured). Earn them from
    :func:`drift_from_dwell_pair`, which extrapolates them to zero line
    period and needs nothing declared, and pass them back with an identity
    calibration whose sigma the pair also measured.

    Seven refusals, in the order they are reached, beside one plain argument
    check on the line period: no confirmed lattice (nothing to demodulate); no
    ``orders`` (the zero above); a calibration sigma of zero, which means
    nobody has measured this scan rather than that it is perfect; ``orders``
    the row DFT cannot tell apart, which is a hexagonal lattice aligned to the
    fast axis (:func:`_refuse_unresolved_orders`); fewer than two
    non-collinear orders, which is a system with no unique answer
    (:func:`_refuse_a_reference_that_is_not_a_basis`); no order that carries a
    phase at all, which is the weighted solve's own confident zero; and a
    residual the model does not explain.

    That last one is the backstop of the whole route, and it is worth saying
    what it catches rather than only what it means. ``residual_max_rad``
    defaults to 0.3 because a clean frame here measures 0.09 to 0.11 rad and a
    settling one 0.38 to 0.44, so the bar sits between the two populations —
    but the case it really guards is the one no estimator survives: a frame
    with MORE than half its rows dead, where the weight-aware unwrap of
    :func:`row_phases` loses the median it steers by. Measured on 16 seeds of
    a 512-row frame with a CENTRED 256-row dead band, eleven come back wrong
    by 0.97x to 1.96x the whole signal — and every one of those eleven carries
    a weighted residual of 0.671 to 1.326 rad, so this bar refuses all of
    them. (The five RIGHT ones read 0.297 to 0.578, so one of them slips under
    and the rest are refused too, which is the direction that costs nothing.
    The same 256 rows as a head or a tail band leave none of the 16 wrong.) It
    is a config field — ``DriftMeasureConfig.frame_residual_max_rad``, which
    carries the whole measured envelope — because the margin over a frame that
    is merely difficult is the tightest number in this design: over every
    fixture in DESIGN §3.17.1's table the residual runs 0.074 to 0.120 rad
    (a contaminated frame 0.104 to 0.105, one at 5 % vacancies 0.108 to 0.110,
    a clean one 0.099, and the noisiest cadence 0.105 to 0.120), against 0.382
    for the settling frame this bar exists to catch. So it has **2.5x** over
    the worst frame it must NOT refuse and **1.27x** under the one it must, and
    those are the two numbers to quote — the dead-band case above is refused by
    a wide margin and is not what sets the bar.

    Measured on the twin at 512 px over a 4 nm field at 16 us, against an
    injected (+100, -50) pm/s: bias (-0.105, -0.263) pm/s, scatter over four
    frames (0.032, 0.076), the fit's sigma (0.085, 0.241) — one frame, 4.2 s,
    against the two-frame series' 6 pm/s over sixteen. The whole call costs
    77.6 ms and 76 of them are :func:`lattice_periods` confirming there is a
    lattice at all; the phases and their fits are under a millisecond.
    """
    values = np.asarray(frame, dtype=np.float64)
    pixel_size_m = float(pixel_size_m)
    line_period_s = float(line_period_s)
    if line_period_s <= 0.0:
        raise ValueError(f"a line period must be positive, got {line_period_s} s")
    if not lattice_periods(values, pixel_size_m):
        raise ValueError(
            "this frame carries no lattice to read a phase from: lattice_periods finds no "
            "translation it is measured to repeat under, so there is no reflection whose "
            "phase could be tracked down the slow axis. Register two frames instead "
            "(plans.steps.drift_series), which is what an aperiodic field is for."
        )
    if orders is None:
        raise ValueError(
            "drift_from_frame needs its reference reciprocal vectors declared, and reading "
            "them off this frame is not a way to get them: a constant drift maps the raster "
            "affinely, an affinely mapped lattice is still a lattice, and demodulating at "
            "the frame's OWN reflections therefore measures a phase slope of zero to "
            "machine precision (4.5e-19 rad/row measured, DESIGN 3.17.1). Earn them with "
            "drift_from_dwell_pair, which extrapolates them from two dwells and needs "
            "nothing declared, or declare them."
        )
    if calibration.worst_sigma <= 0.0:
        raise ValueError(
            "the declared scan calibration has a sigma of zero, which means nobody has "
            "measured this scan rather than that it is perfect: inside one frame a constant "
            "drift and a constant scan shear are the same picture, so an unmeasured "
            "calibration is an unbounded bias on the answer -- sigma * pixel / line period, "
            "954 pm/s per unit sigma at 512 px over 4 nm at 16 us. Measure it with a dwell "
            "pair, or declare DriftMeasureConfig.scan_calibration_sigma."
        )
    scan_orders = calibration.to_scan(orders)
    _refuse_unresolved_orders(scan_orders, pixel_size_m, int(values.shape[1]))
    return _estimate_at(
        values,
        pixel_size_m,
        line_period_s,
        scan_orders,
        calibration,
        fit_settle,
        residual_max_rad,
        1,
    )


#: How far an earned reflection may sit from the declared order it is matched
#: to, as a fraction of its own length, before the match is refused. A quarter,
#: and the number is geometry rather than a preference: the earned ``h`` is
#: ``C^T g``, so it sits ``|C - I| |g|`` from the ``g`` it belongs to, while
#: the nearest OTHER reflection of a hexagonal family sits a full ``|g|`` away
#: (60 degrees) — the point where the match could flip is therefore half of
#: ``|g|`` and this bar is half of that again. It still admits a scan a quarter
#: out, which is twenty-five times the worst distortion any column here has.
_DECLARED_MATCH_FRACTION = 0.25


def _matched_to_declared(
    reference: Sequence[tuple[float, float]], orders: Sequence[tuple[float, float]]
) -> np.ndarray:
    """Line each earned reflection up with the declared order it IS, sign included.

    The calibration solve is ``h_j = C^T g_j`` read as ``H = G C``, and that is
    a statement about MATCHED rows: it is wrong unless row ``j`` of ``G`` is
    the specimen reflection that row ``j`` of ``H`` came from. Nothing supplies
    that correspondence. The earned rows come from the frame's own peak search
    in its own order, and a real picture carries every reflection with both
    signs, so on the synthetic fixture here the frame's second peak comes back
    as ``-g2`` and the unmatched solve returns ``((0.556, 0.438), (1.576,
    -0.556))`` for a scan that is exactly the identity — not a large error but
    a different matrix entirely.

    So each earned reflection is matched to the nearest of ``+-g``, which is
    well posed for the same reason the whole route is: a scan calibration is a
    few percent from the identity and a lattice's reflections are 60 degrees
    apart (``_DECLARED_MATCH_FRACTION``). A reflection that matches nothing,
    and a pair that matches one declared direction twice, are refused by name
    rather than solved.
    """
    declared = np.asarray(orders, dtype=np.float64).reshape(-1, 2)
    if declared.shape[0] < 2:
        raise ValueError(
            "the calibration solve needs at least two declared specimen orders and was "
            f"given {declared.shape[0]}: C is four numbers and one reflection is two "
            "equations. Pass no orders at all to take the velocity alone, which needs "
            "nothing declared."
        )
    candidates = np.concatenate([declared, -declared])
    matched = np.empty((len(reference), 2), dtype=np.float64)
    for index, earned in enumerate(reference):
        offsets = candidates - np.asarray(earned, dtype=np.float64)
        distance = np.hypot(offsets[:, 0], offsets[:, 1])
        best = int(np.argmin(distance))
        scale = float(np.hypot(*earned))
        if distance[best] > _DECLARED_MATCH_FRACTION * scale:
            raise ValueError(
                f"the reflection this pair earned at ({earned[0]:.4e}, {earned[1]:.4e}) 1/m "
                f"is {distance[best] / scale:.3f} of its own length from the nearest "
                f"declared order, against the {_DECLARED_MATCH_FRACTION:g} this match "
                "allows. The declared orders are the SPECIMEN's reciprocal vectors and "
                "this frame carries C^T g, so a gap this large is not a scan calibration: "
                "it is a different lattice, a different zone axis, or orders in the wrong "
                "units. Pass no orders and take the velocity, which needs none."
            )
        matched[index] = candidates[best]
    singular = np.linalg.svd(matched, compute_uv=False)
    if singular[-1] <= 1e-9 * singular[0]:
        raise ValueError(
            "the declared orders this frame's reflections matched span one direction and "
            f"not two (singular values {singular[0]:.3e} and {singular[-1]:.3e}): either "
            "both earned reflections matched the same declared order -- one of them as its "
            "own negative -- or the declared orders are collinear. C cannot be recovered "
            "from one direction, so nothing is reported for it. Pass no orders and take "
            "the velocity, which needs none."
        )
    return matched


def _extrapolation_leverage(line_period_a_s: float, line_period_b_s: float) -> float:
    """How much noisier the pair's velocity is than the fit on ``frame_a`` says.

    The fit inside :func:`_estimate_at` sees one frame's row phases against a
    reference it is handed, so its standard error prices ``frame_a``'s own
    noise and nothing else. The pair's velocity is not that number. Writing
    ``u_i`` for the apparent reflection each frame carries, the reference is
    ``h = (T_b u_a - T_a u_b) / (T_b - T_a)`` and what the fit on ``frame_a``
    actually reads is

        u_a - h = T_a (u_b - u_a) / (T_b - T_a),

    so the velocity is ``(u_b - u_a) / (T_b - T_a)``: BOTH frames' noise, and
    amplified by the extrapolation's own lever arm. With independent errors of
    the same size in ``u_a`` and ``u_b`` that is

        sqrt(2) * T_a / |T_b - T_a|

    times the fit's own sigma — ``sqrt(2)`` for the two frames and
    ``rho / |1 - rho|`` for the lever, ``rho = T_a / T_b``. With the long frame
    passed first (as it should be) that is ``sqrt(2) r / (r - 1)`` in the
    period ratio ``r``.

    It is a closed form and it was measured as one: Gaussian noise on both
    frames of the synthetic fixture, 300 draws at each ratio, comparing the
    scatter of the answer to the sigma the fit alone reports.

    =======  =================  =================  ===================
    ratio    scatter/fit sigma  scatter/fit sigma  sqrt(2) r / (r - 1)
             (x)                (y)
    =======  =================  =================  ===================
    8.00     1.71               1.53               1.62
    4.00     1.97               1.82               1.89
    2.00     2.99               2.85               2.83
    1.50     4.43               4.19               4.24
    1.25     7.39               6.89               7.07
    =======  =================  =================  ===================

    Agreement of 3 to 8 % over a 16x range, which is why this is a factor and
    not a fit. Without it the pair's 1-sigma coverage measured 0.375 at the
    ratio of 4 this route ships and 0.115 at the bar it admits, against the
    0.683 a standard error promises. With it the same Monte Carlo measures
    0.67 to 0.72, and
    ``test_the_pair_s_sigma_covers_the_truth_as_often_as_it_says_it_does``
    asserts that rather than arguing it.
    """
    ta, tb = float(line_period_a_s), float(line_period_b_s)
    return float(np.sqrt(2.0) * ta / abs(tb - ta))


#: How many of its own standard errors the quadratic term in a frame's phase
#: may be before the pair refuses the column as settling. PROVISIONAL, and it
#: is a statistic rather than a column property -- which is why it lives here
#: beside ``_FAST_AXIS_RESOLUTION_SAMPLES`` and not in ``DriftMeasureConfig``:
#: a dirtier frame raises the fitted curvature and its own standard error
#: together, so the ratio does not move with the sample the way
#: ``frame_residual_max_rad`` does.
#:
#: **This is the SECOND of the two settle tells, and it has a blind spot.**
#: What it measures is the settle's curvature WITHIN one frame, so it is sharp
#: when the settle's time constant is short against the 4.194 s frame and goes
#: quiet when it is long -- a property of tau, not of how badly the settle
#: corrupts the two-point extrapolation. Measured over tau as well as A, one
#: pair each at 512 px / 16 us after one stage move:
#:
#: ======  =======  =======  ==========  =============  ==================
#: A (pm)  tau (s)  vac      curvature   velocity gap   the pair's error
#: ======  =======  =======  ==========  =============  ==================
#: 40      1        0.5 %    42.9        37.4           33 sigma
#: 80      1        0.5 %    57.1        42.3           28 sigma
#: 300     1        0.5 %    60.9        54.9           38 sigma
#: 40      2        0.5 %    30.7        25.7           46 sigma
#: 80      2        0.5 %    55.4        38.5           49 sigma
#: 300     2        0.5 %    75.7        49.8           65 sigma
#: 600     2        0.5 %    124.0       65.5           54 sigma
#: 40      5        5 %      **3.2**     3.8            32 sigma
#: 50      5        5 %      **4.1**     5.7            39 sigma
#: 80      5        5 %      **8.4**     10.0           60 sigma
#: 300     5        0.5 %    26.4        16.7           83 sigma
#: 300     20       0.5 %    **5.6**     4.2            77 sigma
#: ======  =======  =======  ==========  =============  ==================
#:
#: The four bold rows are what this bar does NOT catch and
#: :data:`_SETTLE_VELOCITY_SIGMA` does. So the honest statement of this bar's
#: coverage is: every settle whose time constant is at or under half the
#: frame, and the loud ones past that. It is kept because where it fires it is
#: the sharper of the two (124.0 against 65.5 at A = 600 pm) and because the
#: two are read off different statistics, not because it is a net on its own.
#:
#: The constant-velocity side is honest at any tau: **0.30 to 2.29** over the
#: 512 px fixtures (clean, 5 % vacancies, contaminated, a 1 % anisotropic
#: scan, a 1 ms flyback), **0.07 to 2.15** over sixteen 128 px frames at 100
#: and 10 us drifting and still, and **0.13 to 3.12** over 180 synthetic draws
#: at two noise levels. 10.0 is 3.2x over the worst of those.
_SETTLE_CURVATURE_SIGMA = 10.0


def _phase_curvature(frame: np.ndarray, pixel_size_m: float, order: tuple[float, float]) -> float:
    """How many of its own standard errors the quadratic term in phase vs row is.

    The same weighted least squares :func:`_weighted_line` fits, with ``r^2``
    as the third column instead of an exponential, and the same textbook
    standard error ``s^2 (X^T W X)^-1`` on it — the statistics are that
    function's and only the design matrix differs, which is why this is a
    ratio and needs no units.

    It is asked at the frame's OWN apparent reflection
    (:func:`_apparent_order`), so the linear term is already taken out and
    what is left is the shape of what the sample did during the frame: flat
    for a constant velocity, curved for a settle. Being a ratio it is
    invariant to the weight's scale and does not move with the sample's
    contrast.
    """
    phase = row_phases(frame, pixel_size_m, order)
    rows = phase.rows
    w = np.asarray(phase.weight, dtype=np.float64) ** 2
    design = np.stack([np.ones(rows.size), rows, rows**2], axis=1)
    root = np.sqrt(w)
    coefficients, *_ = np.linalg.lstsq(design * root[:, None], phase.phase_rad * root, rcond=None)
    total = float(w.sum())
    dof = rows.size - design.shape[1]
    if not total > 0.0 or dof < 1:
        # No row carries this reflection, or there are fewer rows than the fit
        # has parameters: there is no curvature measured here and reporting
        # zero says so. The routes that care refuse such a frame elsewhere by
        # name -- an order with no phase in it is `_estimate_at`'s refusal.
        return 0.0
    residual = phase.phase_rad - design @ coefficients
    variance = float((w * residual**2).sum()) / dof
    covariance = np.linalg.pinv(design.T @ (w[:, None] * design)) * variance
    sigma = float(np.sqrt(max(float(covariance[2, 2]), 0.0)))
    if not sigma > 0.0:
        return 0.0
    return abs(float(coefficients[2])) / sigma


#: How many of its own standard errors the velocity gap between a frame's
#: first and second half may be before the pair refuses the column as
#: settling. PROVISIONAL, and it is the tell that does not weaken with the
#: settle's time constant the way :data:`_SETTLE_CURVATURE_SIGMA` does: what
#: it measures is a velocity CHANGE across the frame, in m/s, which is the
#: quantity that corrupts a two-point extrapolation, rather than how
#: confidently a quadratic term can be seen.
#:
#: Both halves are fitted against the same reference, so the reference
#: cancels in the difference exactly: a mismatched demodulation frequency
#: adds the same constant slope to both halves. That is why this can be asked
#: at the frame's OWN apparent order, where the phase is nearly flat and the
#: unwrap is at its safest, and why it says nothing about the pair's earned
#: ``h`` being right -- only about the column being at one velocity.
#:
#: Measured on the twin (:data:`_SETTLE_CURVATURE_SIGMA` carries the settle
#: sweep beside the other tell's readings): **0.24 to 1.14** over every
#: constant-velocity fixture the pair legitimately runs on -- 512 px clean, at
#: 5 % vacancies, contaminated, under a 1 % anisotropic scan, with a 1 ms
#: flyback, not drifting at all, eight pairs of the distorted one, and 128 px
#: at 100 and 10 us drifting and still -- against **3.8 to 65.5** over a
#: settle sweep of A = 5 to 600 pm crossed with tau = 1, 2, 5 and 20 s, every
#: one of which costs the pair 8 to 83 sigma of wrong velocity. So 3.0 sits
#: **2.6x** over the worst constant-velocity reading and **1.3x** under the
#: weakest settle measured.
#:
#: **What that 2.6x is worth depends on what dominates the residual, and this
#: says so.** On these frames the per-row residual is the sample's own
#: structure, which repeats between the two halves, so the reported standard
#: error over-states the scatter by about 3x (:class:`FrameDriftEstimate`) and
#: this ratio is compressed with it. On a frame where the residual is NOISE
#: the statistic is an honest t and a 3-sigma bar refuses about 1 % of
#: constant-velocity pairs by construction: measured, 3 of 300 draws at each
#: of two period ratios on the synthetic fixture, none above 3.93, and those
#: three no more wrong than the rest (0.5 to 2.0 sigma against the others'
#: 0.03 to 3.7). That is the price of the bar and it is paid in re-runs at the
#: noisiest cadence, where ``frame_route_min_duration_s`` does not send a run
#: to this route in the first place.
_SETTLE_VELOCITY_SIGMA = 3.0


def _halves_velocity_gap(
    frame: np.ndarray,
    pixel_size_m: float,
    line_period_s: float,
    orders: Sequence[tuple[float, float]],
) -> tuple[float, tuple[float, float]]:
    """How far the frame's two halves disagree about the velocity, in sigmas and in m/s.

    The same fit :func:`_estimate_at` makes — :func:`_weighted_line` per
    order, then the weighted solve over the orders — run twice, on the first
    half of the rows and on the second. A column at one velocity gives the
    same answer twice; a settling one does not, and how far apart the two land
    IS the velocity change the settle wrote across the frame.

    Reference-independent by construction: demodulating at the wrong frequency
    adds one constant to the phase slope of both halves, so it cancels in the
    difference. Returned as a ratio to the two halves' own standard errors,
    and beside it the gap itself, because the message wants both.
    """
    design = np.asarray(orders, dtype=np.float64).reshape(-1, 2)
    phases = [row_phases(frame, pixel_size_m, g) for g in orders]
    solved: list[tuple[np.ndarray, np.ndarray]] = []
    for low, high in ((0.0, 0.5), (0.5, 1.0)):
        observed: list[float] = []
        spread: list[float] = []
        for phase in phases:
            count = phase.rows.size
            half = slice(int(low * count), int(high * count))
            coefficients, sigma, _, _ = _weighted_line(
                phase.rows[half], phase.phase_rad[half], phase.weight[half]
            )
            observed.append(-float(coefficients[1]) / (2.0 * np.pi * float(line_period_s)))
            spread.append(sigma / (2.0 * np.pi * float(line_period_s)))
        errors = np.asarray(spread, dtype=np.float64)
        usable = errors[np.isfinite(errors) & (errors > 0.0)]
        if not usable.size:
            # No order carries a phase in this half. `_estimate_at` refuses
            # that frame by name a few lines later; nothing is claimed here.
            return 0.0, (0.0, 0.0)
        weights = 1.0 / np.maximum(errors, float(usable.min()) * 1e-6) ** 2
        covariance = np.linalg.pinv(design.T @ (weights[:, None] * design))
        velocity = covariance @ (design.T @ (weights * np.asarray(observed)))
        solved.append((velocity, np.sqrt(np.maximum(np.diag(covariance), 0.0))))
    (first, first_sigma), (second, second_sigma) = solved
    gap = np.abs(first - second)
    sigma = np.hypot(first_sigma, second_sigma)
    ratio = gap / np.where(sigma > 0.0, sigma, np.inf)
    return float(ratio.max()), (float(gap[0]), float(gap[1]))


def _refuse_a_settling_column(
    frames: Sequence[tuple[str, np.ndarray, Sequence[tuple[float, float]]]],
    pixel_size_m: float,
    line_period_a_s: float,
    velocity_sigma: float = _SETTLE_VELOCITY_SIGMA,
    curvature_sigma: float = _SETTLE_CURVATURE_SIGMA,
) -> None:
    """Refuse a pair whose frames are curved, because the extrapolation is a line.

    ``h = (T_b u_a - T_a u_b) / (T_b - T_a)`` is a two-point line through
    ``T = 0``, so it assumes each frame's shear is LINEAR in the line period.
    A settle is exactly the curvature that assumption drops, the two frames
    carry different amounts of it — frame b is shorter and starts a frame plus
    an overhead later — and the earned reference is therefore wrong. Every
    other check on this route looks past it: ``max_field_mismatch`` compares
    the two frames' FAST components, which are wrong together;
    ``_refuse_a_reference_that_is_not_a_basis`` passes because two wrong
    vectors are still non-collinear; and the residual gate sees nothing at all
    once ``fit_settle`` is on, which is why that is refused above.

    So the column is tested before anything is extrapolated, at the
    reflections each frame itself carries, and by TWO tells rather than one
    because they fail in different directions.

    :func:`_halves_velocity_gap` is the first and the one that does not weaken
    with the settle's time constant: it asks whether the long frame's two
    halves agree about the velocity, which is a velocity CHANGE in m/s and so
    is the quantity that corrupts the extrapolation. :func:`_phase_curvature`
    is the second: how confidently a quadratic term can be SEEN, which is
    sharp when the settle is fast against the frame and blind when it is slow.
    Measured, at A = 50 pm on the 5 %-vacancy fixture: the curvature tell
    reads 40.2 at tau = 2 s and 4.06 at tau = 5 s — under its own 10.0 bar,
    on a pair that is 39 sigma wrong — while the velocity gap reads 5.66 there
    against a bar of 3.0. The curvature tell is kept because it is the sharper
    of the two wherever it fires at all (75.7 against 49.3 at A = 300 pm,
    tau = 2 s) and because the two are read off different statistics.

    Only the LONG frame is asked for the velocity gap. Frame b covers a
    quarter of the time on the same rows, so its halves have a quarter of the
    lever arm and their difference is its own noise: measured 6.2 sigma on a
    128 px / 10 us pair that is one field and one velocity.
    """
    long_name, long_frame, long_orders = frames[0]
    gap_sigma, gap = _halves_velocity_gap(long_frame, pixel_size_m, line_period_a_s, long_orders)
    if gap_sigma > velocity_sigma:
        raise ValueError(
            "this column is not moving at one velocity and a dwell pair cannot extrapolate "
            f"through that: the two halves of {long_name} disagree about the velocity by "
            f"({gap[0] * 1e12:.2f}, {gap[1] * 1e12:.2f}) pm/s, which is {gap_sigma:.1f} times "
            f"their own standard error against the {velocity_sigma:g} this route "
            "allows -- measured 0.23 to 1.14 over every constant-velocity fixture in DESIGN "
            "3.17.1's envelope and 3.7 to 54.9 after a stage move. The reference this pair "
            "earns is a two-point line through T = 0, which assumes each frame's shear is "
            "LINEAR in the line period, and a column that changes velocity mid-frame breaks "
            "that where nothing downstream can see it: measured on an 80 pm settle over a "
            "5 s time constant, +87.48 pm/s for a truth of +100 at a sigma of 0.23 -- 60 "
            "sigma -- with a 0.114 rad residual the 0.300 gate passes and a 528.6 pm "
            "correction that the witness confirms. Nothing is reported: let the column "
            "settle, or read the settle off ONE frame's own curvature (drift_from_frame "
            "with fit_settle=True, measured +101.27 pm/s on the frames this refuses), or "
            "take the two-frame series."
        )
    for name, values, orders in frames:
        for order in orders:
            tell = _phase_curvature(values, pixel_size_m, order)
            if tell > curvature_sigma:
                raise ValueError(
                    "this column is still settling and a dwell pair cannot extrapolate "
                    f"through a settle: one reflection in {name} carries a quadratic term "
                    f"{tell:.1f} times its own standard error, against the "
                    f"{curvature_sigma:g} this route allows -- measured 0.07 to 3.1 "
                    "over every constant-velocity frame in DESIGN 3.17.1's envelope, and 3.2 "
                    "to 124 after a stage move depending on how the settle's time constant "
                    "compares with the frame (this is the second of the two settle tells, "
                    "and the sharper one where it fires at all). The reference this pair earns "
                    "is a two-point line through T = 0, so it assumes each frame's shear is "
                    "LINEAR in the line period; a settle is curvature, the two frames carry "
                    "different amounts of it, and what comes back is wrong without looking "
                    "wrong -- measured on a 100 pm settle over a 2 s time constant, "
                    "+75.0 pm/s for a truth of +100 at a sigma of 0.50 and a residual of "
                    "0.140 rad, which is 50 sigma of error the 0.300 rad gate passes. "
                    "Nothing is reported: let the column settle, or read the settle off ONE "
                    "frame's own curvature (drift_from_frame with fit_settle=True, measured "
                    "305.2 pm and 2.030 s against 300 pm and 2.0 s), or take the two-frame "
                    "series, which fits it from sixteen points."
                )


def drift_from_dwell_pair(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    pixel_size_m: float,
    line_period_a_s: float,
    line_period_b_s: float,
    *,
    orders: Sequence[tuple[float, float]] | None = None,
    fit_settle: bool = False,
    residual_max_rad: float = DRIFT_DEFAULTS.frame_residual_max_rad,
    min_period_ratio: float = DRIFT_DEFAULTS.min_dwell_pair_ratio,
    max_field_mismatch: float = DRIFT_DEFAULTS.max_field_mismatch,
    settle_velocity_sigma: float = _SETTLE_VELOCITY_SIGMA,
    settle_curvature_sigma: float = _SETTLE_CURVATURE_SIGMA,
) -> FrameDriftEstimate:
    """The velocity AND the reference, from two dwells on the same field.

    Inside one frame a constant drift and a constant scan distortion are the
    same picture — four numbers against six unknowns — and what separates them
    is time: the drift's shear scales with the line period and the
    calibration's does not. So the reflection each frame carries,
    ``u_i = D_i^T h``, extrapolates to the drift-free lattice at zero line
    period,

        h = (T_b * u_a - T_a * u_b) / (T_b - T_a)

    per reflection and per component, and the velocity follows from
    :func:`drift_from_frame` against ``h``. Nothing is declared and no frame
    has to be taken at a moment of small drift.

    **What it assumes, and refuses when it does not hold: a CONSTANT
    velocity.** That extrapolation is a two-point line, so it assumes each
    frame's shear is linear in the line period, and a settling column is not.
    ``fit_settle=True`` is therefore refused by name — the line has no room
    for a third term — and the column itself is tested before anything is
    extrapolated (:func:`_refuse_a_settling_column`), by TWO tells, so a run
    that never said the word settle is protected too. The first is the
    velocity GAP between the long frame's two halves
    (:data:`_SETTLE_VELOCITY_SIGMA`): a velocity change in m/s, which does not
    weaken as the settle's time constant grows. The second is the CURVATURE of
    the phase within a frame (:data:`_SETTLE_CURVATURE_SIGMA`), sharper where
    it fires and blind past about half a frame of time constant. What it costs
    when nothing catches it is the largest error on this route: with
    ``fit_settle=True``, (+68.60, -50.18) pm/s for a truth of (+100, -50) at a
    sigma of (0.171, 0.430) behind a 0.096 rad residual CLEANER than a clean
    frame's 0.099; and on a GENTLE settle with nothing declared at all,
    (+87.48, -49.79) at a sigma of 0.207 — 60 sigma — behind 0.114 rad, with a
    528.6 pm correction the witness confirms. One frame reads the same settle
    correctly (:func:`drift_from_frame` with ``fit_settle=True``: +101.27 pm/s
    where the pair reads +93.78) and so does the sixteen-frame series; the
    pair is the one route that cannot.

    Pass the LONG-dwell frame first. The extrapolation is symmetric in the two
    but the velocity is fitted on ``frame_a``, whose phase ramp is
    ``T_a / T_b`` times the other's, and the fit's precision goes with it: the
    estimate reports the ``line_period_s`` it used so a caller can see which
    frame answered.

    What it CANNOT do is name the calibration on its own: ``h`` is ``C^T g``,
    and a rotated, strained lattice is the same picture as a rotated, strained
    scan. With ``orders`` — the specimen's own reciprocal vectors — it solves
    for ``C`` and says ``source="measured (dwell pair)"``; without them it
    reports the identity and says ``"not measured (no declared lattice)"``.
    Measured against the twin's 1 % anisotropy and 0.5 % skew, the declared
    route returns ``((1.00997, 0.00514), (0.00531, 1.00036))`` for a truth of
    ``((1.01, 0.005), (0.005, 1.00))`` — 3.6e-4 out. Which declared order each
    earned reflection IS is matched rather than assumed
    (:func:`_matched_to_declared`), because the frame's peak search chooses
    both the order and the sign and the solve is a statement about matched
    rows.

    **The sigma prices the statistics, the floor prices the calibration, and
    both take the same lever.** ``sigma_m_per_s`` is the fit on ``frame_a``
    scaled by :func:`_extrapolation_leverage`; its coverage is measured (0.67
    to 0.72 against the 0.683 it promises). ``bias_floor_m_per_s`` is the
    pair's own fast-axis consistency — drift cannot touch a reflection's fast
    component, so the two frames must agree on it, and how far they miss is
    ``sigma_C``, 2.2e-4 of ``|h|`` at a period ratio of 4 — put through
    ``sigma_C * pixel / T_line`` and then through the same leverage, because a
    wrong calibration is an error in ``h`` and every error in ``h`` reaches
    the velocity by the same road.

    Levering the floor is not a symmetry argument, it is the measurement: on
    frame b taken at a field 0.2 % smaller, which is the largest mismatch
    ``max_field_mismatch`` admits and therefore an error that is ENTIRELY the
    calibration's, the velocity misses by 0.78, 0.83, 0.89 and 0.87 of the
    levered floor at ratios 4, 2, 1.5 and 1.25 — and by 1.47, 2.35, 3.79 and
    6.15 of the unlevered one, which would have under-stated a pure
    calibration error by up to six times at the bar this route admits.

    What the floor is NOT is a bound on the total error, at any ratio.
    Measured on the twin's distorted 512 px frames, twelve pairs per ratio,
    against the image-axes truth:

    ======  ==========  ==========  ========  =======  ==========  ==========
    ratio   mean |err|  worst|err|  sigma_y   floor    worst/sig   |err|/flr
    ======  ==========  ==========  ========  =======  ==========  ==========
    4.00    0.225       0.503       0.487     0.163    1.03        0.15-3.79
    2.00    0.254       0.427       0.730     0.378    0.59        0.11-3.40
    1.50    0.411       0.891       1.095     0.296    0.81        0.51-3.65
    1.25    0.482       0.842       1.825     0.702    0.46        0.05-1.47
    1.10    0.799       1.262       4.014     1.351    0.31        0.27-4.89
    ======  ==========  ==========  ========  =======  ==========  ==========

    (pm/s throughout.) Nor does the sigma BOUND anything: a 1-sigma standard
    error is meant to be exceeded about a third of the time, and it is — the
    per-axis coverage over those twelve pairs runs 0.67 to 1.00 and the worst
    single-axis ``|err| / sigma`` is 1.58, at the shipped ratio. The statement
    about the sigma is its coverage
    (``test_the_pair_s_sigma_covers_the_truth_as_often_as_it_says_it_does``),
    not any one pair; ``worst/sig`` above is four significant digits of a
    twelve-draw maximum and moves with the draw.

    Two other fixes for the floor were weighed and neither is what the numbers
    support: raising ``min_period_ratio`` until the floor bounds the TOTAL
    error would need a ratio above 4 (the floor is under the worst of twelve
    pairs there by 3.8x), far past the 1.25 bar; and no rescaling
    makes a calibration price bound a statistical error.

    ``min_period_ratio`` therefore refuses a bias that the sigma DOES now
    report, and the reason to keep refusing is cost rather than blindness: the
    leverage is 1.89x at a ratio of 4, 7.07x at the bar and 15.6x at 1.10, so
    a pair that close spends a second frame to be less precise than the one it
    started from. The twin shows no cliff at 1.25 — 1.25 is a conditioning
    bound and this says so rather than implying it is an edge somebody
    measured.

    ``max_field_mismatch`` is the only thing here that looks at whether the
    two frames are the same field at all. Everything else runs on ``frame_a``:
    ``lattice_periods``, the peak search, the fit. A magnification change
    between the two is otherwise a confident answer with a clean residual — on
    the twin, taking ``frame_b`` at a field 1 % smaller returns
    (+101.30, -63.46) pm/s for a truth of (+100, -50), 13.5 pm/s out in y, at
    a residual of 0.105 rad and a sigma of 0.48 — 28 sigma wrong. What sees it
    is the same fast-axis consistency the floor is priced on, because a
    magnification scales ``u_x`` and drift cannot: measured 9.8e-3 at 1 %, 4.8e-3 at 0.5 %
    and 1.9e-3 at 0.2 %, against 0.9e-4 to 1.3e-3 over every legitimate
    fixture measured (512 px clean, distorted, contaminated, 5 % vacancies,
    128 px at 10 and 100 us — the worst is 1.3e-3 at 128 px / 10 us, the
    noisiest cadence this route runs at). The default 4e-3 sits 3.1x over that
    worst legitimate reading and 2.4x under the 1 % magnification, and it
    catches 0.5 %. It does not catch 0.2 %, which costs 2.6 pm/s — and that
    2.6 pm/s is inside the floor the pair reports for it, which is the whole
    reason the floor takes the leverage. The default is set by the noisiest
    cadence in the envelope rather than by the one this route ships at: a
    column running only 512 px should declare 1e-3, which is 3.8x over the
    worst reading measured there and catches the 0.2 % this default lets
    through. It is a keyword for exactly that reason, and a column's own
    value has to be measured on that column.

    The fast-axis degeneracy :func:`_refuse_unresolved_orders` guards for the
    declared route is NOT re-checked here, and what covers it instead was
    measured rather than assumed: 1512 synthetic fixtures over nine
    separations from 0.25 to 2.5 samples of ``1/nx``, seven amplitude ratios
    from 0.25 to 16, eight relative phases and three second-order slow
    components. 784 refuse because the spectrum proposes fewer than two
    non-collinear reflections, 312 because the two it proposes are collinear,
    56 on the residual gate, and the 360 that answer are within 2.36 pm/s of
    the truth — against the up to 1290 pm/s the same band costs the declared
    single-frame route, because the leakage is common-mode across the two
    dwells and the ``T -> 0`` extrapolation takes most of it back out.

    2.36 pm/s is a real cost, and what makes it survivable is that the
    estimate prices it: **every one of those 360 answers sits inside 0.96 of
    its own sigma**, so the route reports itself as imprecise rather than
    confidently wrong. Adding :func:`_refuse_unresolved_orders` here would
    refuse answers that are right to within their own error bar, which is why
    it is not called. Put noise on the same fixtures and
    ``max_field_mismatch`` joins the three refusals above — 5 of 252 at a
    noise level of 0.5 counts and 2 of 252 at 2.0, every one of them the same
    field, two reflections the row DFT could not separate rather than two
    fields.

    ``settle_velocity_sigma`` and ``settle_curvature_sigma`` are the two
    settle gates' bars, keywords for the same reason ``residual_max_rad`` is:
    a caller measuring a STANDARD ERROR is not measuring a gate, and a 3-sigma
    bar on a pure-noise pair refuses 1 % of draws by construction — measured,
    3 of 300 at each of two ratios on the synthetic fixture, and those three
    are no more wrong than the rest (0.5 to 2.0 sigma against the others' 0.03
    to 3.7). On the twin, where the per-row residual is the sample's own
    structure rather than noise, the same statistic reads 0.23 to 1.14 over
    every fixture in DESIGN 3.17.1's envelope and nothing is refused.

    Refusals, in the order they are reached: ``fit_settle=True``, which this
    route cannot do at all and which is therefore refused before a pixel is
    touched; a pair of different shapes; a line period that is not positive; a
    ``min_period_ratio`` at or below one, which would admit the equal pair the
    extrapolation divides by; a ratio under ``min_period_ratio``; a
    long-dwell frame with no lattice; a spectrum proposing fewer than two
    non-collinear reflections; a long frame whose two halves disagree about
    the velocity, and then one whose phase is curved — both of them a column
    still settling under a line this route would draw straight through it;
    two frames of different fields (``max_field_mismatch``); then, if
    ``orders`` are declared, a reflection that matches no declared order and a
    matched set that spans one direction; and last :func:`_estimate_at`'s own
    two, an order that carries no phase and a residual the model does not
    explain.
    """
    if fit_settle:
        raise ValueError(
            "a dwell pair cannot fit a settle, and fit_settle=True asks it to: the "
            "reference this route earns is a two-point line through T = 0, "
            "h = (T_b u_a - T_a u_b) / (T_b - T_a), which assumes each frame's shear is "
            "LINEAR in the line period -- and a settle is exactly the curvature that "
            "assumption drops. Two frames give the line no room for a third term, so the "
            "settle goes into the reference instead, and the settle column of the fit then "
            "absorbs what is left of it and the residual gate never fires: measured on a "
            "600 pm settle over a 2 s time constant, (+68.60, -50.18) pm/s against a truth "
            "of (+100, -50) at a sigma of (0.171, 0.430) -- 183 sigma of wrong answer behind "
            "a 0.096 rad residual, cleaner than a clean frame's 0.099. Fit the settle from "
            "ONE frame (drift_from_frame with fit_settle=True reads it off that frame's own "
            "curvature: 305.2 pm and 2.030 s measured against 300 pm and 2.0 s) or from the "
            "two-frame series, and take the pair for a velocity on a column that has "
            "stopped settling."
        )
    a = np.asarray(frame_a, dtype=np.float64)
    b = np.asarray(frame_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"the pair differs in shape: {a.shape} vs {b.shape}")
    pixel_size_m = float(pixel_size_m)
    ta, tb = float(line_period_a_s), float(line_period_b_s)
    if ta <= 0.0 or tb <= 0.0:
        raise ValueError(f"both line periods must be positive, got {ta} s and {tb} s")
    if float(min_period_ratio) <= 1.0:
        raise ValueError(
            f"min_period_ratio is {float(min_period_ratio)}, which admits a pair of equal "
            "line periods, and that pair measures nothing at all: the reference is an "
            "extrapolation whose denominator is T_b - T_a, so a bar at or below one is a "
            "division by zero rather than a loose bound. The bar is 1.25, where the "
            "extrapolation's leverage is already 7.1x."
        )
    ratio = max(ta, tb) / min(ta, tb)
    if ratio < float(min_period_ratio):
        raise ValueError(
            f"the two line periods are {ta * 1e3:.3f} ms and {tb * 1e3:.3f} ms, a ratio of "
            f"{ratio:.3f}: what separates a drift shear from a scan distortion is that the "
            "drift's scales with the line period and the calibration's does not, so a pair "
            "this close separates almost nothing. Take the second frame at or under "
            f"1/{float(min_period_ratio):g} of the first's dwell."
        )
    if not lattice_periods(a, pixel_size_m):
        raise ValueError(
            "the long-dwell frame of this pair carries no lattice to read a phase from: "
            "lattice_periods finds no translation it is measured to repeat under. Register "
            "two frames instead (plans.steps.drift_series)."
        )
    seeds = _reciprocal_peaks(a, pixel_size_m)
    if len(seeds) < 2:
        raise ValueError(
            f"a velocity is two numbers and this frame's spectrum proposes {len(seeds)} "
            "non-collinear reflection(s): one reflection constrains the drift only along "
            "its own plane normal. Nothing is reported."
        )
    ua = tuple(_apparent_order(a, pixel_size_m, g) for g in seeds)
    ub = tuple(_apparent_order(b, pixel_size_m, g) for g in seeds)
    # Before anything is extrapolated: the line below is a line, so a frame
    # that is curved is a frame this route cannot use. Asked on each frame at
    # the reflections that frame itself carries, which is what `ua` and `ub`
    # already are.
    _refuse_a_settling_column(
        (("the long-dwell frame", a, ua), ("the short-dwell frame", b, ub)),
        pixel_size_m,
        ta,
        float(settle_velocity_sigma),
        float(settle_curvature_sigma),
    )
    reference = tuple(
        (
            (tb * ua[j][0] - ta * ub[j][0]) / (tb - ta),
            (tb * ua[j][1] - ta * ub[j][1]) / (tb - ta),
        )
        for j in range(len(seeds))
    )
    # The pair's own consistency, which drift cannot touch and so bounds the
    # calibration: a reflection's fast-axis component is the same in both.
    consistency = max(
        abs(ua[j][0] - ub[j][0]) / float(np.hypot(*reference[j])) for j in range(len(seeds))
    )
    if consistency > float(max_field_mismatch):
        raise ValueError(
            f"these two frames do not carry the same field: their reflections disagree by "
            f"{consistency:.3e} of |h| along the FAST axis, against the "
            f"{float(max_field_mismatch):.1e} this pair allows. Drift cannot move a "
            "reflection's fast component -- that is the whole reason this number is the "
            "calibration sigma -- so a disagreement this large is either the field "
            "changing between the two frames (a magnification change, a stage jump, a "
            "different region, one frame so noisy its own peak is not where the other's "
            "is) or two reflections the row DFT cannot separate, which is what fires "
            "hardest once there is noise: 5 of 252 fixtures in the fast-axis degeneracy "
            "band at 0.5 counts of noise, every one of them the same field. "
            "Nothing is reported: taking frame b at a field 1 percent smaller measures "
            "13.5 pm/s of error in y with a clean 0.105 rad residual."
        )
    sigma = ((consistency, consistency), (consistency, consistency))
    source = "not measured (no declared lattice)"
    matrix = _IDENTITY
    if orders is not None:
        solved, *_ = np.linalg.lstsq(
            _matched_to_declared(reference, orders),
            np.asarray(reference, dtype=np.float64),
            rcond=None,
        )
        matrix = (
            (float(solved[0][0]), float(solved[0][1])),
            (float(solved[1][0]), float(solved[1][1])),
        )
        source = "measured (dwell pair)"
    estimate = _estimate_at(
        a,
        pixel_size_m,
        ta,
        reference,
        ScanCalibration(matrix=_IDENTITY, sigma=sigma, source=source),
        fit_settle,
        residual_max_rad,
        2,
    )
    # The fit above knows frame a's own noise and nothing about the
    # extrapolation it was handed a reference from. `_extrapolation_leverage`
    # is the factor between the two, and it is applied here rather than inside
    # `_estimate_at` because it is a property of the PAIR.
    leverage = _extrapolation_leverage(ta, tb)
    return replace(
        estimate,
        sigma_m_per_s=(
            estimate.sigma_m_per_s[0] * leverage,
            estimate.sigma_m_per_s[1] * leverage,
        ),
        # The floor takes the same lever, and for the same reason: a wrong
        # calibration is an error in `h`, `h` is what the extrapolation
        # builds, and an error in `h` reaches the velocity through
        # `T_a / (T_b - T_a)` exactly as noise does. Measured on the one
        # construction where the error is PURELY the calibration's -- frame b
        # at a field 0.2 % smaller, the largest mismatch `max_field_mismatch`
        # admits -- |error| / (floor * leverage) is 0.87 at every ratio from 4
        # to 1.25, where |error| / floor alone runs 1.65 to 6.07.
        bias_floor_m_per_s=estimate.bias_floor_m_per_s * leverage,
        calibration=ScanCalibration(matrix=matrix, sigma=sigma, source=source),
    )


__all__: list[str] = [
    "MIN_SUPPRESSING_COARSE_FACTOR",
    "DriftFit",
    "FrameDriftEstimate",
    "FramePhase",
    "ScanCalibration",
    "ShiftEstimate",
    "accumulate",
    "drift_from_dwell_pair",
    "drift_from_frame",
    "estimate_shift",
    "fit_drift",
    "lattice_ambiguity",
    "lattice_periods",
    "row_phases",
]
