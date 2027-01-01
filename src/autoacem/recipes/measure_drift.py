"""Measure the sample's drift from a series of frames, and take it out.

Drift is measured *under an imperfect probe*, so the correction does not have
to wait for a tuned one. Four things this recipe does that
a notebook cell version of it would not, and every one of them comes from the
plan protocol rather than from code here (DESIGN §3.5):

* the series streams to disk frame by frame, so a stopped run keeps what it
  acquired, flagged ``complete=False`` rather than lost;
* the correction goes through a ``Reach`` the driver checks **before** the
  deflectors move;
* the correction is ``Earn``ed, and ``keep_on_success`` is what then survives
  the engine's end-of-run restore (DESIGN §3.17);
* every step is provenance, so the frames, the shifts and the fit are all
  auditable afterwards without a print statement.

Three ways to measure and one to correct. ``method`` chooses between the
two-frame series (the shipped method: register frame against frame, fit a line), one frame
read by its lattice phase down the slow axis, and a pair of frames at two
dwells that earns the reference the single frame cannot invent. The
correction, the witness, the ``Reach``, the per-component significance gate
and the refusal invariant are the series', reused **unchanged**, because a
velocity is a velocity however it was measured — which is why
:class:`~autoacem.plans.steps.FrameDriftResult` carries the same field names
:class:`~autoacem.plans.steps.DriftSeriesResult` does.

``method="auto"`` decides in four gates, and the first two cost nothing.

1. **The cadence**, from the table: under ``frame_route_min_duration_s`` — a
   frame of half a second — a frame route cannot beat the series it would
   replace, measured 8.4x worse in y at the shipped 128 px / 10 us cadence,
   whose frame is 0.164 s. The shipped defaults resolve here with no
   reconnaissance frame acquired, and the run that comes out is the plain series' to the
   last bit of all sixteen frames
   (``test_the_default_run_is_the_two_frame_series_bit_for_bit``).
   That claim is about the UNCORRECTED run at the shipped cadence, and the
   two ways it stops holding are both deliberate and both here: a corrected
   run's ``dose_e_per_nm2`` is 17/16 of the series', because the ledger now counts
   the witness frame the column actually received; and a run at a long dwell
   on a lattice re-routes to the pair, which is what ``auto`` is for.
2. **The lattice**, on one reconnaissance frame: without a confirmed lattice
   there is no reflection whose phase could be tracked down the slow axis, and
   the series is the route for an aperiodic field. That frame is the frame
   route's own first frame when the route goes ahead, so it costs a frame only
   on the fallback.
3. **The single frame's three site facts.** It is the only route that reads a
   line period (a wrong flyback scales its velocity by exactly that factor)
   and the only one that cannot tell a scan shear from the sample's, so
   ``auto`` takes it only when a reference, a ``scan_calibration_sigma`` and a
   MEASURED ``flyback_s`` are all declared. The dwell pair needs none of the
   three — it earns the reference, measures the calibration, and a flyback
   common to both frames cancels in its extrapolation (measured 0.63 % at
   512 px / 16 us against the single frame's 12.4 pm/s) — so everything else
   with a lattice goes there, **except a run that has declared a settle**.
   ``model="velocity+settle"`` on an unarmed run goes to the SERIES: the pair
   is the one route that cannot read a settle at all, because its reference is
   a two-point line through ``T = 0`` and a settle is the curvature that line
   drops — measured (+68.60, -50.18) pm/s for a truth of (+100, -50) at a
   sigma of (0.171, 0.430), behind a residual cleaner than a clean frame's.
4. **The field**, when a reference IS declared: two orders whose fast-axis
   components sit within two DFT samples are one measurement and not two,
   which is a bar on the field of view rather than on the pixel count. Over
   that bar, the series again, by name.

A visible lattice therefore takes the frame family. At ``dwell_time_s = 1e-4``
the series aliases and the pair is right to 0.4 pm/s, so a run there that wants
the series has to say ``method="two_frame"``.

What it will NOT do is jog the stage's piezo. This recipe issues ``Shift`` and
``Move`` intents, and adding the jog later is one adapter method and no change
here.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pydantic import Field, model_validator

from ..analysis.drift import ScanCalibration, lattice_periods
from ..config import DRIFT_DEFAULTS, check_drift_windows, check_dwell_pair_ratio
from ..instrument.types import OpticalMode
from ..plans import (
    Acquire,
    Axis,
    Compute,
    DriftSeriesResult,
    DwellSeconds,
    FrameDriftResult,
    Guard,
    Plan,
    Reach,
    Read,
    ScanParams,
    SizePx,
    Stash,
    StashFrame,
    Wait,
    correct_drift,
    drift_series,
    frame_drift,
)
from .engine import Recipe

if TYPE_CHECKING:
    from ..instrument.types import Frame, ScanSettings

#: An electron, in coulombs — for pricing a series' dose when the operator
#: told us the beam current. Not a site fact, and deliberately a third copy:
#: the other two live in ``adapters/twin.py`` and ``adapters/twin_raster.py``,
#: and a recipe importing an adapter to borrow a constant would invert the
#: layering (DESIGN §4). A 2019-SI exact value is not worth a shared module.
_ELECTRON_CHARGE_C = 1.602176634e-19

#: What each of ``Params.what_the_single_frame_is_missing``'s answers reads as
#: inside a sentence. Only the one message that NAMES the missing declaration
#: rather than explaining it uses this; the four that explain it write their
#: own prose in :func:`_route_from`, because what each one costs is different.
_MISSING_READS_AS = {
    "reference": "no declared reference",
    "scan": "no measured scan (scan_calibration_sigma = 0)",
    "flyback": "no measured flyback (flyback_s is None)",
    "cadence": "a reference earned at another line period",
}

#: How close to the edge of the verification window a residual may land before
#: it stops being a measurement. ``estimate_shift`` guarantees its answer lies
#: inside ``search_radius_m``, so ``residual_shift_m`` is bounded above by the
#: window whatever the field did — and an estimate in the last tenth of it is
#: indistinguishable from one the window clamped, which is a lower bound on
#: how far the field is and not a number. A fraction rather than an absolute,
#: because the window is the reference frame's own.
_RESIDUAL_WINDOW_EDGE = 0.9


class MeasureDrift(Recipe):
    """Measure drift over a series of frames, and optionally correct it."""

    name: ClassVar[str] = "measure_drift"
    title: ClassVar[str] = "Measure drift"
    category: ClassVar[str] = "tuning"
    summary: ClassVar[str] = (
        "Take a series of frames where the column is, fit the sample's drift "
        "velocity, and optionally shift the beam or move the stage to take it out."
    )
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM
    #: A correction this recipe applied is the result, so it survives the
    #: restore; with correct="none" nothing was written and keeping the live
    #: values back is exactly restoring them.
    keep_on_success: ClassVar[frozenset[str]] = frozenset({"beam_shift", "stage"})

    class Params(ScanParams):
        # ScanParams' 1e-6 default is under one HAADF count per pixel at this
        # column's 30 pA, and 256 px over an atomic field is finer than the
        # probe: both are redeclared from the one table in config.py.
        size_px: SizePx = DRIFT_DEFAULTS.size_px
        dwell_time_s: DwellSeconds = DRIFT_DEFAULTS.dwell_time_s
        frames: int = Field(default=DRIFT_DEFAULTS.frames, ge=4, le=256)
        settle_s: float = Field(
            default=DRIFT_DEFAULTS.settle_s,
            ge=0.0,
            json_schema_extra={"unit": "s"},
        )
        #: Fraction of the field's OWN shortest translation used as the search
        #: window. The estimator refuses 0.5 and above, so this cannot be it.
        search_radius_fraction: float = Field(
            default=DRIFT_DEFAULTS.search_radius_fraction, gt=0.0, le=0.49
        )
        #: And the window a band that genuinely suppresses the lattice earns
        #: instead, in the same units. Only reached when `keep_coarser_than_m`
        #: clears the estimator's own suppression bar; see `drift_series`.
        landmark_radius_fraction: float = Field(
            default=DRIFT_DEFAULTS.landmark_radius_fraction, gt=0.0
        )
        #: Band, as real-space periods rather than frequencies, because that is
        #: what an operator knows. 0.0 is "no bound on that side"; the pair is
        #: assembled into ``keep_periods_m`` by :meth:`keep_periods_m`.
        keep_coarser_than_m: float = Field(
            default=DRIFT_DEFAULTS.keep_coarser_than_m,
            ge=0.0,
            json_schema_extra={"unit": "m", "scale": "nm"},
        )
        keep_finer_than_m: float = Field(
            default=DRIFT_DEFAULTS.keep_finer_than_m,
            ge=0.0,
            json_schema_extra={"unit": "m", "scale": "nm"},
        )
        model: Literal["velocity", "velocity+settle"] = "velocity"
        #: The operator's UPPER BOUND on the drift speed, not a best guess.
        #: Zero means "no prior", and then the cadence is not checked before
        #: the dose is spent — a wrapped estimate cannot police its own cadence
        #: (DESIGN §3.17). Measuring with no prior is allowed; CORRECTING with
        #: none on a field that repeats is refused, because a wrapped shift
        #: acted on walks the field a whole lattice constant the wrong way.
        #: A bound the drift OUTRUNS is refused after the fit, since a fitted
        #: speed above it proves the check was armed with the wrong number; a
        #: bound the alias keeps the fit under is caught by nothing, which is
        #: why this one is rounded UP. Declare this, or declare
        #: `keep_coarser_than_m` and register on a landmark.
        expected_drift_m_per_s: float = Field(default=DRIFT_DEFAULTS.expected_drift_m_per_s, ge=0.0)
        alias_fraction: float = Field(default=DRIFT_DEFAULTS.alias_fraction, gt=0.0, le=1.0)
        #: Sigma a component must clear before a correction is written on it.
        #: Loosening it is loosening a safety gate, which is exactly why it is
        #: a config field beside `alias_fraction` rather than a constant an
        #: operator cannot see: measuring is unaffected either way.
        min_significance: float = Field(default=DRIFT_DEFAULTS.min_significance, ge=1.0)
        correct: Literal["none", "beam_shift", "stage", "auto"] = "none"
        max_correction_m: float = Field(
            default=DRIFT_DEFAULTS.max_correction_m,
            gt=0.0,
            json_schema_extra={"unit": "m", "scale": "nm"},
        )
        stage_threshold_frac: float = Field(
            default=DRIFT_DEFAULTS.stage_threshold_frac, gt=0.0, le=1.0
        )
        probe_current_a: float = Field(
            default=DRIFT_DEFAULTS.probe_current_a,
            ge=0.0,
            json_schema_extra={"unit": "A", "scale": "pA"},
        )
        #: One frame after the correction, registered against the reference
        #: through the SAME window the pairs used — so `residual_shift_m` is
        #: how far the field is from the reference *within that window*,
        #: bounded above by it, and on a periodic field defined only modulo
        #: the lattice. Evidence, never proof: a residual at the window's edge
        #: is not reported as a number at all — the run fails by name
        #: (`_RESIDUAL_WINDOW_EDGE`), and the engine's restore takes the
        #: correction back off the column.
        witness: bool = True
        #: Which route measures the velocity. ``auto`` reads the table and the
        #: reconnaissance frame and picks one; the other three are the
        #: operator asking by name, and an explicit choice is never talked out
        #: of the route it named — it is refused with the estimator's own
        #: words instead, which is the difference between a fallback and a
        #: silent substitution.
        method: Literal["auto", "two_frame", "single_frame", "dwell_pair"] = "auto"
        #: The dwell pair's second frame is the first's dwell over this.
        dwell_pair_ratio: float = Field(default=DRIFT_DEFAULTS.dwell_pair_ratio, gt=1.0, le=64.0)
        #: And the closest pair the estimator will extrapolate through, which
        #: is the bar the field above is validated against at load. One number
        #: rather than two: with the estimator's own default left to itself, a
        #: `dwell_pair_ratio` under it loaded clean and cost two frames of dose
        #: before the refusal fired.
        min_dwell_pair_ratio: float = Field(
            default=DRIFT_DEFAULTS.min_dwell_pair_ratio, gt=1.0, le=64.0
        )
        #: How well this column's scan calibration is known. Zero means nobody
        #: has measured it, which refuses the single-frame route by name; the
        #: dwell pair needs it for nothing and measures its own instead.
        scan_calibration_sigma: float = Field(
            default=DRIFT_DEFAULTS.scan_calibration_sigma, ge=0.0
        )
        #: Dead time between lines: ``T_line = size_px * dwell + flyback_s``.
        #: **None means NOT MEASURED and a measured 0.0 is a value**: a wrong
        #: flyback scales a single frame's velocity by exactly the same
        #: factor, so that route refuses None by name, while the dwell pair
        #: (where it cancels) and the two-frame series (which reads no line
        #: period) do not care.
        flyback_s: float | None = Field(
            default=DRIFT_DEFAULTS.flyback_s,
            ge=0.0,
            json_schema_extra={"unit": "s", "scale": "us"},
        )
        frame_residual_max_rad: float = Field(
            default=DRIFT_DEFAULTS.frame_residual_max_rad, gt=0.0
        )
        #: How far the pair's two frames may disagree along the fast axis --
        #: which drift cannot move -- before they are refused as two fields.
        #: It is also the bar on how far a declared reference's line period
        #: may sit from this run's, because the two statements are the same
        #: size: a period mismatch of x reports a velocity wrong by exactly x,
        #: so 4e-3 admits 0.4 pm/s at 100 pm/s -- under half the 0.86 pm/s
        #: sigma the headline single frame reports.
        max_field_mismatch: float = Field(default=DRIFT_DEFAULTS.max_field_mismatch, gt=0.0)
        #: The longest gap this column may leave between one frame's scan
        #: ending and the next starting -- and so the bar that lets a dwell
        #: pair check the declared flyback against the instrument's own clock,
        #: at no extra dose.
        max_acquire_overhead_s: float = Field(
            default=DRIFT_DEFAULTS.max_acquire_overhead_s,
            gt=0.0,
            json_schema_extra={"unit": "s"},
        )
        #: The shortest frame ``method="auto"`` will take a frame route on;
        #: 0.0 switches the bar off. Loosening it is not loosening a safety
        #: gate -- every refusal downstream still stands -- it is a statement
        #: about which route is worth its dose, and the measured table behind
        #: the number is in :class:`~autoacem.config.DriftMeasureConfig`.
        frame_route_min_duration_s: float = Field(
            default=DRIFT_DEFAULTS.frame_route_min_duration_s,
            ge=0.0,
            json_schema_extra={"unit": "s"},
        )
        #: The reference reciprocal vectors, flat: ``[g1x, g1y, g2x, g2y]`` in
        #: 1/m. Empty means "not declared", which is what a Qt form submits for
        #: an array field and what sends ``auto`` to the dwell pair.
        #:
        #: These are in the SPECIMEN's axes and :meth:`calibration` maps them
        #: onto the scan (``C^T g``). What a dwell pair REPORTS in
        #: ``reference_orders_inv_m`` is already ``C^T g`` — the scan's own
        #: axes — so feeding it back is right exactly while the table's
        #: ``scan_calibration`` is the identity it ships as, and a column that
        #: has measured its own scan declares the specimen's orders instead.
        #: ``calibration_source`` on the run that earned them says which.
        #:
        #: **These four numbers are not a reference on their own**, which is
        #: why the field below is required beside them: see
        #: :attr:`reference_line_period_s`.
        reference_orders_inv_m: list[float] = Field(default_factory=list)
        #: The line period the reference above was earned under, seconds; 0.0
        #: is "not declared" and the two fields are refused apart.
        #:
        #: A pair-earned reference is an extrapolation to zero line period, so
        #: it carries the earning run's own ``T_line`` inside it: a reference
        #: earned under ``T_e`` and used under ``T_u`` reports the velocity
        #: scaled by ``T_e / T_u``, exactly and with nothing objecting.
        #: Measured on a 1 ms-flyback column: earned with the flyback declared
        #: and used with it declared, (+100.08, -49.76) pm/s; earned with it
        #: IGNORED and used with it declared, **(+88.60, -43.88)** at the same
        #: 0.86 pm/s sigma, a clean residual and both axes significant — 13
        #: sigma of wrong answer out of four numbers that look like any other
        #: four. So the period travels with the orders, and the single-frame
        #: route refuses a mismatch by name rather than scaling its answer.
        #:
        #: 0.0 rather than None for the same reason ``keep_coarser_than_m`` is
        #: 0.0: a None float reaches the Qt form as a zeroed spin box and
        #: comes back as 0.0 anyway. Two flat fields rather than one nested
        #: model for the same reason — the form renders a nested model as a
        #: group whose empty state cannot be spelled — and a validator is what
        #: makes them inseparable at the only door that builds ``Params``.
        reference_line_period_s: float = Field(
            default=0.0, ge=0.0, json_schema_extra={"unit": "s", "scale": "ms"}
        )

        @model_validator(mode="after")
        def _a_reference_is_four_numbers_or_none(self) -> MeasureDrift.Params:
            if self.reference_orders_inv_m and len(self.reference_orders_inv_m) != 4:
                raise ValueError(
                    "reference_orders_inv_m is two reciprocal vectors as four numbers "
                    "[g1x, g1y, g2x, g2y] in 1/m, or empty for 'not declared'; got "
                    f"{len(self.reference_orders_inv_m)}. A velocity is two numbers and one "
                    "reflection constrains it only along its own plane normal."
                )
            if bool(self.reference_orders_inv_m) != (self.reference_line_period_s > 0.0):
                raise ValueError(
                    "a reference is its orders AND the line period they were earned under, "
                    "and this run declares one without the other "
                    f"(reference_orders_inv_m has {len(self.reference_orders_inv_m)} numbers, "
                    f"reference_line_period_s is {self.reference_line_period_s} s). They are "
                    "refused apart because they fail together silently: a reference earned "
                    "under T_e and used under T_u reports the velocity scaled by T_e / T_u, "
                    "measured +88.60 pm/s against a truth of +100 with a clean residual and "
                    "both axes significant. Both fields come out of the earning run's "
                    "summary under these names."
                )
            return self

        def calibration(self) -> ScanCalibration:
            """What the frame route is told about this column's scan.

            The matrix comes from the TABLE and the sigma from the run: a scan
            calibration is a site fact measured once, and there is no per-run
            choice of what this column's scan is — but zeroing the sigma for
            one run is how an operator turns the single-frame route off
            without editing the table.
            """
            sigma = float(self.scan_calibration_sigma)
            return ScanCalibration(
                matrix=DRIFT_DEFAULTS.scan_calibration or ((1.0, 0.0), (0.0, 1.0)),
                sigma=((sigma, sigma), (sigma, sigma)),
                source="declared",
            )

        def orders(self) -> tuple[tuple[float, float], ...] | None:
            values = self.reference_orders_inv_m
            if not values:
                return None
            return ((values[0], values[1]), (values[2], values[3]))

        def line_period_s(self) -> float:
            """``columns * dwell + flyback``, with an unmeasured flyback as zero.

            Zero is the right ARITHMETIC for a flyback nobody has timed and
            the wrong CLAIM about the column, so the two are separated: this
            returns the best available number for the two routes that can
            absorb it — the pair, where it cancels, and the series, which
            never reads a line period — and :meth:`the_flyback_is_measured`
            is what the single frame is gated on.
            """
            return self.size_px * self.dwell_time_s + (self.flyback_s or 0.0)

        def frame_duration_s(self) -> float:
            """``rows * T_line``: how long the drift has to write itself into one frame."""
            return self.size_px * self.line_period_s()

        def the_flyback_is_measured(self) -> bool:
            """Whether this column's line dead time is a number somebody timed.

            ``None`` is "not measured" and ``0.0`` is a measured zero, and the
            difference is the whole reason this is not a float: a single
            frame's velocity is a pure multiple of the line period it assumes,
            so an undeclared 1 ms flyback at 512 px / 16 us reads (+112.3,
            -55.3) pm/s against a truth of (+100, -50) behind a sigma of
            0.96 — 12.8 sigma of confidently wrong answer, and nothing in that
            route can see it.
            """
            return self.flyback_s is not None

        def reference_matches_this_cadence(self) -> bool:
            """Whether the declared reference was earned at the period this run uses.

            A pair-earned reference carries the line period it was
            extrapolated under, and using it under another scales the answer
            by exactly the ratio (measured +88.60 pm/s for a truth of +100 at
            a ratio of 8.192/9.192). The bar is ``max_field_mismatch``,
            reused rather than reinvented because it is the same size of
            statement: a relative mismatch of 4e-3 is a velocity wrong by
            4e-3, 0.4 pm/s at 100 pm/s, under half the sigma one frame
            reports at the headline cadence.

            A reference earned at ANOTHER cadence on the same column is
            refused by this, and that is deliberate rather than free: it is
            valid only if the earning run's own line period was right, which
            nothing here can check. Re-earning one costs two frames.
            """
            if not self.reference_orders_inv_m:
                return False
            earned = float(self.reference_line_period_s)
            return abs(self.line_period_s() - earned) <= float(self.max_field_mismatch) * earned

        def what_the_single_frame_is_missing(self) -> str:
            """Which of the four declarations that route needs this run has not got.

            ``""`` when it has all four. The four are asked in the order
            ``auto`` asks them and each answers a question the single frame
            cannot ask of its own picture: the reference orders (its own
            reflections are the drifted ones, so demodulating at them measures
            zero); ``scan_calibration_sigma`` (inside one frame a drift shear
            and a scan shear are the same picture); a MEASURED flyback (the
            velocity scales with the line period it assumes); and the
            reference's own line period matching this run's (a pair-earned
            reference carries the period it was extrapolated under). The
            flyback is asked before the period it also moves: declaring it is
            what makes a mismatch it caused disappear, so naming the period
            there would be naming the symptom.

            This is the ONE place those four conditions live.
            :meth:`arms_the_single_frame` is this read as a yes or no and
            :func:`_route_from` reads the same answer to say which one was
            missing, so a change to the gate moves both rather than one.
            """
            if not self.reference_orders_inv_m:
                return "reference"
            if self.scan_calibration_sigma <= 0.0:
                return "scan"
            if not self.the_flyback_is_measured():
                return "flyback"
            if not self.reference_matches_this_cadence():
                return "cadence"
            return ""

        def arms_the_single_frame(self) -> bool:
            """Whether ``auto`` may spend the one route that reads the site facts.

            :meth:`what_the_single_frame_is_missing` is the gate; this is that
            answer as a predicate.

            The dwell pair is deliberately not gated on any of the four, and
            that is measured rather than assumed: at 512 px / 16 us it returns
            the same velocity, sigma and floor at ``scan_calibration_sigma``
            0 and 1e-3 — ``drift_from_dwell_pair`` is never handed a
            calibration — it earns its own reference, and ignoring a real 1 ms
            flyback moves it by 0.63 % (0.63 pm/s, under one sigma) because a
            flyback common to both frames cancels in the extrapolation's
            ``T_b - T_a``, where the single frame on the same twin moves by
            12.4 pm/s. What the pair IS gated on is a column that has stopped
            settling, which is ``model``'s business and not this predicate's.
            """
            return not self.what_the_single_frame_is_missing()

        @model_validator(mode="after")
        def _windows_hold_the_cadence(self) -> MeasureDrift.Params:
            """The same rule ``DriftMeasureConfig`` validates, on the run's own numbers.

            The recipe reads these fields and not the table's, so an operator
            setting one per run reaches the step through here — validating
            only the defaults would leave the door the recipe actually uses
            unlocked.
            """
            check_drift_windows(
                alias_fraction=self.alias_fraction,
                search_radius_fraction=self.search_radius_fraction,
                landmark_radius_fraction=self.landmark_radius_fraction,
                banded=self.keep_coarser_than_m > 0.0,
            )
            # And the pair's own two-number bound, refused here for the same
            # reason and at no dose: the estimator's refusal needs two frames
            # to reach and this one needs none.
            check_dwell_pair_ratio(
                dwell_pair_ratio=self.dwell_pair_ratio,
                min_dwell_pair_ratio=self.min_dwell_pair_ratio,
            )
            return self

        def keep_periods_m(self) -> tuple[float | None, float | None] | None:
            coarse = self.keep_coarser_than_m or None
            fine = self.keep_finer_than_m or None
            if coarse is None and fine is None:
                return None
            return (coarse, fine)

    def acquisition_budget(self, params: Any) -> int | None:
        """What each route may spend — plus the one frame ``auto`` may spend deciding."""
        witness = 1 if (params.correct != "none" and params.witness) else 0
        if params.method == "single_frame":
            return 1 + witness
        if params.method == "dwell_pair":
            return 2 + witness
        # `auto` may fall back to the series after one reconnaissance frame.
        return int(params.frames) + (1 if params.method == "auto" else 0) + witness

    def plan(self, params: MeasureDrift.Params) -> Plan[dict[str, Any]]:
        settings = params.scan_settings()
        if params.settle_s > 0.0:
            yield Wait(seconds=params.settle_s, reason="settle before the drift series")
        field_of_view_m = yield Read(axis=Axis.fov())

        method, reason = params.method, ""
        # The one refusal a route can owe before it has seen anything: a
        # single frame's velocity is a pure multiple of the line period it
        # assumes, and `flyback_s = None` says nobody has timed this column's.
        # It is checked here rather than in `analysis` because the estimator
        # is handed a line period and cannot know whether anyone measured it.
        #
        # Its siblings are NOT hoisted here, and the asymmetry is deliberate:
        # a missing `orders`, a zero `scan_calibration_sigma` and a settle
        # declared on the pair are all statements the ESTIMATOR can make, so
        # an operator who asked for that route by name is refused in the
        # estimator's own words -- which costs the frame those words are read
        # off. Nobody-timed-it is the one statement no estimator can make,
        # because a line period arrives as a number and not as a provenance,
        # so it is the one that is owed before the dose. The price of the rest
        # is one frame on the single-frame route and two on the pair, and it
        # buys the difference between a fallback and a silent substitution.
        yield Guard(
            failed=method == "single_frame" and not params.the_flyback_is_measured(),
            message=(
                "the single-frame route needs a measured flyback and this column has "
                "none: flyback_s is None, which is 'nobody has timed it' and not the "
                "same statement as zero. What one frame reads is a phase slope per ROW, "
                "so its velocity scales with the line period it was told exactly -- "
                "measured on the twin with a real 1 ms flyback left undeclared, one "
                "frame at 512 px / 16 us reads (+112.3, -55.3) pm/s against a truth of "
                "(+100, -50) behind a sigma of 0.96, which is 12.8 sigma of confidently "
                "wrong answer with nothing in the route able to see it. Time it (one "
                "frame at two column counts, differenced) and declare flyback_s -- a "
                "measured zero is a value -- or take method='dwell_pair', where a "
                "flyback common to both frames cancels in the extrapolation and the "
                "same twin measures 0.63 % of error. Nothing was applied."
            ),
        )
        # And the other statement a single frame cannot check for itself: the
        # reference it was handed is only valid at the line period it was
        # earned under, and `Params` refuses the two apart, so this compares
        # the numbers rather than asking whether they are there.
        yield Guard(
            failed=(
                method == "single_frame"
                and bool(params.reference_orders_inv_m)
                and not params.reference_matches_this_cadence()
            ),
            message=(
                "the declared reference was earned at a line period of "
                f"{float(params.reference_line_period_s) * 1e3:.3f} ms and this run scans at "
                f"{params.line_period_s() * 1e3:.3f} ms. A pair-earned reference is an "
                "extrapolation to zero line period, so it carries the earning run's own "
                "T_line: used under another it reports the velocity scaled by T_e / T_u, "
                "exactly, with a clean residual and both axes significant -- measured "
                "+88.60 pm/s against a truth of +100 at a ratio of 8.192 / 9.192, which is "
                "13 sigma of wrong answer and nothing to see it. Nothing was applied. Earn "
                "a reference at this cadence (method='dwell_pair' costs two frames and "
                "reports both numbers), or scan at the cadence this one was earned at."
            ),
        )
        if method == "auto":
            # The cadence, from the table and before a frame is spent. What a
            # frame route reads is the shear the drift wrote across the frame,
            # so its precision goes with how long the frame lasted: under the
            # bar it is a worse answer than the series it would replace,
            # measured 8.4x worse in y at the shipped cadence on the quantity
            # the significance gate consumes. This is the gate the shipped
            # defaults resolve on, and therefore the one that keeps every run
            # that existed before this plan bit-identical.
            bar = float(params.frame_route_min_duration_s)
            duration_s = params.frame_duration_s()
            if bar > 0.0 and duration_s < bar:
                method, reason = "two_frame", (
                    f"the frame is {duration_s:.3f} s long, under the {bar:.3f} s this "
                    "table asks of a frame route (frame_route_min_duration_s): what a "
                    "frame route reads is the shear the drift wrote across the frame, and "
                    "at 128 px / 10 us the dwell pair's sigma and bias floor come to "
                    "(32, 40) pm/s against the sixteen-frame series' (6.0, 4.8) on the "
                    "same column"
                )

        first: Frame | None = None
        first_key = ""
        if method != "two_frame":
            # The reconnaissance frame IS the frame route's own first frame:
            # `frame_drift` is handed it rather than acquiring its own, so
            # asking `lattice_periods` costs a frame only on the fallback —
            # and `purpose` says so, because that fallback is the one frame in
            # a run that may have been spent on a route the plan did not take.
            acquired = yield Acquire(
                settings=settings, detectors=(params.detector,), purpose="reconnaissance"
            )
            first = acquired[0]
            first_key = yield StashFrame(prefix="drift-frame", frame=first)
            if method == "auto":
                method, reason = yield from _route_from(params, first)

        if method == "two_frame":
            # `first` is spent and not reused: the series takes its own
            # reference. Seventeen acquisitions instead of sixteen, and
            # `method_reason` is what says so in the record.
            series = yield from _two_frame(
                params, settings, field_of_view_m, spent=0 if first is None else 1
            )
            return (
                yield from _correct_and_witness(
                    params,
                    settings,
                    field_of_view_m,
                    _summary(series, "two_frame", reason),
                    series,
                )
            )

        dwells = [params.dwell_time_s]
        if method == "dwell_pair":
            dwells.append(params.dwell_time_s / params.dwell_pair_ratio)
        measurement = yield from frame_drift(
            first=first,
            first_key=first_key,
            settings=settings,
            detector=params.detector,
            prefix="drift-frame",
            calibration=params.calibration(),
            orders=params.orders(),
            line_period_s=params.line_period_s(),
            pair_dwell_time_s=dwells[1] if method == "dwell_pair" else None,
            fit_settle=params.model == "velocity+settle",
            # The same rule the series runs under: measuring a velocity the
            # fit cannot tell from zero is allowed and reported with its
            # sigma; ACTING on one is not.
            refuse_when_blind=params.correct != "none",
            # The pair's free check on the declared flyback: two clock
            # readings it already holds, and the only thing in this recipe
            # that can catch a flyback that is declared and wrong.
            flyback_declared=params.the_flyback_is_measured(),
            max_acquire_overhead_s=params.max_acquire_overhead_s,
            min_significance=params.min_significance,
            residual_max_rad=params.frame_residual_max_rad,
            max_field_mismatch=params.max_field_mismatch,
            # The same number `Params` validated `dwell_pair_ratio` against,
            # so the bar the operator set is the bar the estimator refuses at.
            min_period_ratio=params.min_dwell_pair_ratio,
            radius_fraction=params.search_radius_fraction,
            dose_e_per_nm2=_dose_e_per_nm2(params, field_of_view_m, dwells),
        )
        return (
            yield from _correct_and_witness(
                params,
                settings,
                field_of_view_m,
                _summary(measurement, method, reason),
                measurement,
            )
        )


def _route_from(params: MeasureDrift.Params, first: Frame) -> Plan[tuple[str, str]]:
    """Which route this frame earns, asked on the frame that is already paid for.

    Four questions, and only the first costs anything — the frame the routes
    were going to use anyway.

    Is there a lattice at all: without one there is no reflection whose phase
    could be tracked down the slow axis, and the series is the route for an
    aperiodic field.

    Then, is this the SINGLE frame's case?
    :meth:`MeasureDrift.Params.what_the_single_frame_is_missing` owns that
    question — the four conditions live there and nowhere else, so a change to
    the gate moves the routing with it — and this function asks it WHICH one
    failed, because a fallback that cannot say what was missing is a silent
    substitution. A missing one sends the run to the dwell pair, which needs
    none of the four.

    Unless a settle is declared. ``model="velocity+settle"`` on a run the
    single frame is not armed for goes to the SERIES instead, because the pair
    is the one route that cannot read a settle at all: its reference is a
    two-point line through ``T = 0`` and a settle is exactly the curvature
    that line drops. Measured, before this branch existed: (+68.60, -50.18)
    pm/s for a truth of (+100, -50) at a sigma of (0.171, 0.430), the
    correction applied and the witness confirming it.

    And last, is the declared reference one this frame's row DFT can separate:
    two orders whose fast components sit within two DFT samples are one
    measurement and not two, which is a bar on the FIELD OF VIEW rather than
    on the pixel count, since the columns cancel (``|g1x - g2x| * FOV < 2``,
    so under 2.333 nm for the shipped MoS2). That one goes back to the series,
    because a reference the operator declared and this field cannot resolve is
    not a case for silently earning another.
    """
    periods = yield Compute(
        label="lattice periods",
        fn=lattice_periods,
        args=(first.data, first.metadata.pixel_size_m),
    )
    if not periods:
        return "two_frame", (
            "no confirmed lattice on the reconnaissance frame, so there is no reflection "
            "whose phase could be tracked down the slow axis"
        )
    missing = params.what_the_single_frame_is_missing()
    # A settle changes which route the missing declarations send the run to,
    # and it is the whole of the difference: the single frame reads a settle
    # off ONE frame's own curvature and the series fits it from sixteen
    # points, while the dwell pair cannot do it at all -- its reference is a
    # two-point line through T = 0 and a settle is the curvature that line
    # drops. So an unarmed run that has declared one goes to the series
    # rather than to the pair, and the pair's own refusal
    # (`_refuse_a_settling_column`) stands behind runs that never said the
    # word.
    if missing and params.model == "velocity+settle":
        return "two_frame", (
            f"a lattice and model='velocity+settle', but {_MISSING_READS_AS[missing]}: the "
            "single frame is the only route that reads a settle off one frame's own "
            "curvature and it is not armed here, and a dwell pair cannot extrapolate "
            "through a settle at all -- its reference is a two-point line through T = 0, "
            "which has no room for one, and what comes back is 183 sigma wrong behind a "
            "residual cleaner than a clean frame's. The series fits the settle from "
            "sixteen points, which is what the series has always done"
        )
    if missing == "reference":
        return "dwell_pair", (
            "a lattice, but no declared reference: the pair earns one, needs nothing "
            "declared, and reports it for the next run"
        )
    if missing == "scan":
        return "dwell_pair", (
            "a lattice and a declared reference, but no measured scan "
            "(scan_calibration_sigma = 0): the pair measures the calibration a single "
            "frame would have to be told, since inside one frame a drift shear and a "
            "scan shear are the same picture"
        )
    if missing == "flyback":
        return "dwell_pair", (
            "a lattice, a declared reference and a measured scan, but no measured "
            "flyback (flyback_s is None): one frame's velocity is a pure multiple of "
            "the line period it assumes, and in the pair a flyback common to both "
            "frames cancels in the extrapolation -- measured 0.63 % of error against "
            "one frame's 12.4 pm/s on a twin with a real 1 ms flyback"
        )
    if missing == "cadence":
        return "dwell_pair", (
            "a lattice and a declared reference, but one earned at a line period of "
            f"{float(params.reference_line_period_s) * 1e3:.3f} ms against this run's "
            f"{params.line_period_s() * 1e3:.3f} ms: a pair-earned reference carries the "
            "period it was extrapolated under, and a single frame using it under another "
            "reports the velocity scaled by the ratio. The pair earns one here instead"
        )
    unresolved = _unresolved_orders(params, first)
    if unresolved:
        return "two_frame", (
            "the declared reference is orders this frame's row DFT cannot separate, so "
            f"the series measured instead: {unresolved}"
        )
    return "single_frame", (
        "a lattice, a declared reference, a measured scan and a measured flyback: one "
        "frame answers, at one frame of dose"
    )


def _unresolved_orders(params: MeasureDrift.Params, first: Frame) -> str:
    """The estimator's own fast-axis rule, asked BEFORE the route is entered.

    Asked rather than restated: ``_refuse_unresolved_orders`` is the one place
    that number lives, and a second copy here would be a second copy to keep
    right. It is arithmetic on the frame's geometry and touches no pixel, so
    it is a plain call and not a ``Compute``. Returns the estimator's message,
    or ``""`` when the orders are separable — which is what lets ``auto`` fall
    back by name instead of failing the run.
    """
    from ..analysis.drift import _refuse_unresolved_orders

    orders = params.orders()
    if orders is None:
        return ""
    try:
        _refuse_unresolved_orders(
            params.calibration().to_scan(orders),
            float(first.metadata.pixel_size_m),
            int(first.data.shape[1]),
        )
    except ValueError as exc:
        return str(exc)
    return ""


def _two_frame(
    params: MeasureDrift.Params,
    settings: ScanSettings,
    field_of_view_m: float,
    *,
    spent: int = 0,
) -> Plan[DriftSeriesResult]:
    """The plain series, unchanged.

    ``spent`` is the reconnaissance frame ``auto`` may have acquired before
    falling back here. The series does not reuse it — it takes its own
    reference, and a frame the route did not decide on is not the frame the
    fit should hang off — but the dose ledger counts it, because the column
    received it.
    """
    return (
        yield from drift_series(
            settings=settings,
            detector=params.detector,
            frames=params.frames,
            keep_periods_m=params.keep_periods_m(),
            search_radius_m=None,
            prefix="drift-series",
            model=params.model,
            radius_fraction=params.search_radius_fraction,
            landmark_radius_fraction=params.landmark_radius_fraction,
            expected_drift_m_per_s=params.expected_drift_m_per_s,
            alias_fraction=params.alias_fraction,
            min_significance=params.min_significance,
            # Correcting is acting on the answer, and a periodic field with no
            # declared prior gives an answer nothing can police. Measuring one
            # is still allowed: the summary reports the ambiguity beside it.
            prior_required=params.correct != "none",
            dose_e_per_nm2=_dose_e_per_nm2(
                params, field_of_view_m, [params.dwell_time_s] * (params.frames + spent)
            ),
        )
    )


def _summary(
    measurement: DriftSeriesResult | FrameDriftResult, method: str, reason: str
) -> dict[str, Any]:
    """One shape for three routes, so a reader learns it once.

    The first block is the series' summary, unchanged and in place. The six keys
    after it are what a frame route knows and a series does not: which route
    ran and why, the line period the estimate USED (a wrong flyback scales the
    answer by exactly that factor), the bias floor a calibration bounds, where
    that calibration came from, and the reference the pair earned — which is
    the whole point of the pair, since it is what a later single frame on the
    same field has to be given. A series carries none of them and says so with
    ``None``/``""``/``[]`` rather than by leaving the key out.

    The reference is emitted three ways and they are one object: ``reference``
    is the paste-ready pair — the orders and the line period they were earned
    under, keyed by the ``Params`` names that take them — and the two flat
    keys are read out of it, so a record that carries one carries the other.
    Handing out the orders alone is what made a 13 sigma error possible.
    """
    fit = measurement.fit
    estimate = getattr(measurement, "estimate", None)
    reference: dict[str, Any] = (
        {}
        if estimate is None
        else {
            "reference_orders_inv_m": [
                float(value) for order in estimate.reference_orders_inv_m for value in order
            ],
            "reference_line_period_s": float(estimate.line_period_s),
        }
    )
    return {
        "vx_m_per_s": fit.vx_m_per_s,
        "vy_m_per_s": fit.vy_m_per_s,
        "vx_sigma_m_per_s": fit.vx_sigma_m_per_s,
        "vy_sigma_m_per_s": fit.vy_sigma_m_per_s,
        "settle_amplitude_m": fit.settle_amplitude_m,
        "settle_time_s": fit.settle_time_s,
        "residual_m": fit.residual_m,
        "frames": fit.frames,
        "span_s": fit.span_s,
        "dose_e_per_nm2": fit.dose_e_per_nm2,
        "period_s": measurement.period_s,
        "search_radius_m": measurement.search_radius_m,
        # What the answer could be wrong by, reported whether or not it is:
        # a reader who does not know the field repeats every 3.16 A cannot
        # judge a 3.16 A error. `lattice_confirmed` says whether the frame
        # was measured to repeat under it or only might.
        "shortest_period_m": measurement.shortest_period_m,
        "lattice_confirmed": measurement.lattice_confirmed,
        # Which axes this measurement could actually resolve, reported on the
        # measuring path too: a velocity is not a measurement on an axis
        # whose sigma is bigger than it.
        "significant_axes": list(measurement.significant_axes),
        "series_key": measurement.key,
        "keys": [measurement.key],
        "method": method,
        "method_reason": reason,
        "line_period_s": None if estimate is None else estimate.line_period_s,
        "bias_floor_m_per_s": None if estimate is None else estimate.bias_floor_m_per_s,
        "calibration_source": "" if estimate is None else estimate.calibration.source,
        # The two numbers a reference IS, under the names the next run
        # declares them by, so an operator pastes `summary["reference"]`
        # rather than four floats and a period they have to remember to carry.
        # The flat keys are read out of that one dict so they cannot disagree.
        "reference_orders_inv_m": reference.get("reference_orders_inv_m", []),
        "reference_line_period_s": reference.get("reference_line_period_s"),
        "reference": reference,
    }


def _correct_and_witness(
    params: MeasureDrift.Params,
    settings: ScanSettings,
    field_of_view_m: float,
    summary: dict[str, Any],
    measurement: DriftSeriesResult | FrameDriftResult,
) -> Plan[dict[str, Any]]:
    """The correction and witness, shared by three routes.

    A velocity is a velocity however it was measured: the ``Reach``, the
    extrapolation, the per-component gate, the witness and the window-edge
    refusal are the same for one frame, two frames and sixteen. What differs
    between the routes is the horizon they hand over, and that is
    ``elapsed_s + period_s`` on all three — the time from the reference
    frame's first row to the moment the next frame will start.
    """
    if params.correct == "none":
        return summary

    applied = yield from correct_drift(
        measurement.fit,
        # Land the correction where the NEXT frame will be, not where the
        # last one was: the drift did not stop while we were fitting. This
        # is an EXTRAPOLATION of one frame period past the measurement,
        # priced at the fitted velocity — the smallest one that puts the
        # field back for the frame the operator is about to take, and the
        # largest this recipe is willing to guess without re-measuring.
        elapsed_s=measurement.elapsed_s + measurement.period_s,
        reach=Reach(
            max_radius_m=params.max_correction_m,
            reason=(
                "A drift correction bigger than this is a field that has already "
                "left, or a fit that is wrong. Re-measure before correcting."
            ),
        ),
        stage_threshold_m=_stage_threshold_m(params),
        # Only the components the fit can tell from zero. A blind axis is
        # written as an exact zero, not as the noise draw it fitted.
        apply_axes=measurement.significant_axes,
    )
    summary["correction"] = applied
    if not params.witness:
        return summary

    witness = yield Acquire(settings=settings, detectors=(params.detector,), purpose="witness")
    # The witness is a frame on the same spot at the same dwell, so it is dose
    # like any other and the ledger says so from here rather than up front:
    # counted when it is spent, not when it is planned. An earlier version left it out, which
    # was one frame in seventeen; on a frame route it is one in three, and the
    # ledger reported 55.6 % of what the column received.
    summary["dose_e_per_nm2"] += _dose_e_per_nm2(
        params, field_of_view_m, [params.dwell_time_s]
    )
    summary["keys"].append((yield Stash(prefix="drift-witness", frames=witness)))
    if witness[0].metadata.extra.get("dry_run"):
        # A preview's frames are zeros, and registering zeros against zeros
        # is exactly the correlation `estimate_shift` refuses. The outline
        # wants the SHAPE of the run, which it now has.
        return summary
    residual = yield Compute(
        label="residual shift",
        fn=_residual,
        args=(measurement.reference.data, witness[0].data, measurement.pixel_size_m),
        kwargs={
            "search_radius_m": measurement.search_radius_m,
            "keep_periods_m": params.keep_periods_m(),
        },
    )
    bounded = _residual_is_bounded(residual, measurement.search_radius_m)
    # A number when the witness could see where the field landed, and None
    # — not measured — when the answer is the window rather than the field.
    # The None is unreachable through the guard below, which always fails
    # on the same condition, and it is written anyway so that the summary
    # never carries the window as if it were a residual: a caller that
    # catches the failure and reads the partial summary, or a later change
    # that softens the guard, both get "not measured" rather than 155 pm.
    summary["residual_shift_m"] = None if bounded else residual
    yield Guard(
        failed=bounded,
        message=(
            "the residual lies beyond the verification window — the correction did not "
            f"take: the witness frame registers {residual * 1e12:.0f} pm from the "
            f"reference through a window {(measurement.search_radius_m or 0.0) * 1e12:.0f} "
            "pm wide, which is its own edge, so all this run can say is that the field is "
            "at least that far away and possibly a whole lattice vector further. The "
            "correction is not kept: the beam shift goes back where this run found it. "
            "Re-measure with correct='none' before correcting again, and either shorten "
            "the cadence (fewer pixels, a shorter dwell) or register on an aperiodic "
            "landmark by declaring keep_coarser_than_m."
        ),
    )
    return summary


def _stage_threshold_m(params: MeasureDrift.Params) -> float:
    """The one number that decides which actuator takes the correction.

    ``correct`` is a word for the operator and a threshold for the plan:
    "stage" is a threshold of zero, "beam_shift" one of infinity, and "auto"
    is a fraction of the declared reach. One mechanism, three names,
    so ``correct_drift`` needs no mode flag of its own.
    """
    if params.correct == "stage":
        return 0.0
    if params.correct == "beam_shift":
        return float("inf")
    return params.stage_threshold_frac * params.max_correction_m


def _dose_e_per_nm2(
    params: MeasureDrift.Params, field_of_view_m: float, dwell_times_s: Sequence[float]
) -> float:
    """What this run deposits, at the dwells it actually spends, or 0.0 unpriced.

    ``I / e`` electrons per second times each dwell, over one pixel's area.
    The two-frame route passes its dwell ``frames`` times — at 30 pA, 10 us,
    128 px over a 4 nm field that is 1.92e6 e/nm2 per frame and 3.07e7 for a
    sixteen-frame series on one spot — and the frame routes pass one or two,
    the pair's second shorter by ``dwell_pair_ratio``.

    Every frame the column receives is counted, the witness included: it is a
    frame on the same spot at the same dwell, and leaving it out reported
    55.6 % of the delivered dose on a corrected frame-route run (one frame in
    three) where that omission was one in seventeen. The witness is added by
    :func:`_correct_and_witness` when it is spent rather than when it is
    planned, so a run refused before it never carries it.

    The uncomfortable half, said out loud: the frame routes are cheaper in
    frames and in TIME and dearer in DOSE. One 512 px frame at 16 us over the
    same 4 nm field is 4.91e7 e/nm2 against the whole series' 3.07e7, because
    sixteen times the electrons go through a sixteenth of the area. Once a
    column's contamination rate is measured, that is the number that decides
    which route a fragile sample gets.
    """
    if params.probe_current_a <= 0.0 or field_of_view_m <= 0.0:
        return 0.0
    pixel_area_nm2 = ((field_of_view_m / params.size_px) * 1e9) ** 2
    per_second = params.probe_current_a / _ELECTRON_CHARGE_C
    return float(sum(per_second * float(dwell) / pixel_area_nm2 for dwell in dwell_times_s))


def _residual_is_bounded(residual_m: float, search_radius_m: float | None) -> bool:
    """Whether the witness answered with the window instead of with the field.

    ``estimate_shift`` guarantees the answer lies inside ``search_radius_m``,
    so a residual in the last ``_RESIDUAL_WINDOW_EDGE`` of that radius is
    indistinguishable from one the window clamped — a lower bound on how far
    the field is, and not a measurement of it. No window (an aperiodic
    reference caps nothing) means no edge to land on.
    """
    if search_radius_m is None or search_radius_m <= 0.0:
        return False
    return float(residual_m) >= _RESIDUAL_WINDOW_EDGE * float(search_radius_m)


def _residual(
    reference: Any,
    witness: Any,
    pixel_size_m: float,
    *,
    search_radius_m: float | None,
    keep_periods_m: tuple[float | None, float | None] | None,
) -> float:
    """How far the field still is from where the series started, metres.

    Bounded above by ``search_radius_m``: :func:`estimate_shift` guarantees
    its answer lies inside the window, so this is a displacement *within the
    window* rather than a validity check — and on a periodic field it is
    defined modulo the lattice, exactly as every pair of the series is.
    :func:`_residual_is_bounded` is what refuses to report it when the number
    is visibly the window rather than the field.

    A module-level function rather than a lambda so the ``Compute`` step's
    audit line names something a reader can find.
    """
    from ..analysis.drift import estimate_shift

    estimate = estimate_shift(
        reference,
        witness,
        pixel_size_m,
        search_radius_m=search_radius_m,
        keep_periods_m=keep_periods_m,
    )
    return float((estimate.dx_m**2 + estimate.dy_m**2) ** 0.5)


__all__ = ["MeasureDrift"]
