"""Fine focus by a three-point parabola, with a second metric watching.

``AutofocusHillClimb`` is the coarse recovery: it walks a defocus that is
microns out back to somewhere the lattice is visible, halving its step, and
earns its answer by improving the metric. What it is NOT is precise near the
optimum, because a hill climb stops when its step gets small and a step that
small is dominated by the metric's own noise.

This recipe is the other half. Three frames at ``-step``, ``0`` and ``+step``,
a parabola through them, the vertex; then one refinement centred on that
vertex. Measured on the twin (DESIGN §3.19), that lands 95 to 169 pm from the
twin's own ``C1 = 0`` with 4 to 15 pm of scatter.

**Its capture range is about one step**, and that is the number to know before
running it. Three points that all sit on one convex flank of the metric curve
have no maximum between them, so a bracket too far out is refused rather than
answered. Measured on the twin at a ±2 nm step: centred at +1 nm it answers,
at +2 nm its vertex extrapolates outside its own bracket, and at +3 nm the
triple is convex and refused outright. Further out than that is the hill
climb's job, which is what ``coarse_first`` is for.

**A defocus is KEPT only with the second opinion**, and that is the hard rule
of this recipe. Three points measure the curvature of a metric; nothing in
them measures the distance to true focus. Sit the bracket on one of the
metric's far local maxima and it is concave, its vertex is inside itself, and
every guard here has nothing to object to: measured on the twin at +25 nm the
probes read 0.354 / 0.299 / 0.108 and the run answers **+23.19 nm** — 23
nanometres out — **with a 10 pm error bar**. The ``{110}`` ring, which fails
by aliasing instead of by decaying, refuses that same bracket at 1060 pm. It
is the only discriminator there is, so:

* ``coarse_first`` with no ring declared is **refused at plan time**, before
  any beam time — a hill climb chooses the centre, and an unverifiable centre
  plus an unverifiable vertex is the failure above with nothing watching.
* a run whose ring **did not answer** is **measure-only**: the vertex is
  reported with its step and its sigma, the column is put back where the fine
  search found it, and nothing is kept. It is a measurement, not a tuning.
  Two ways to get there — no ring declared at all, or a declared ring whose
  own three readings have no maximum between them, which is not a second
  opinion but the absence of one. Measured at a 1 nm step from +9 nm, where
  the ring is flat: the vertex is +8.594 nm with a 167 pm sigma (against
  3–10 pm when the ring answers) and ``ring_defocus_m`` is null beside it.
* only a run whose ring answered **and agreed** keeps.

The summary says what the run was (``regime``: ``fine_only``,
``coarse_then_fine``, or either with ``_measure`` when it ended as a
measurement), whether the answer was written (``kept``) and why
(``kept_reason``).

**And the climb's own capture range is finite too** — on the twin's 4 nm
atomic-resolution field it is the same ±8 nm over which normalized variance
falls monotonically. Beyond that the metric is not a tail but a field of local
maxima: re-measured here, 0.030 at 8 nm and 0.026 at 30 nm, but 0.300 at
25 nm, 0.248 at 45–50 nm and 0.228 at 110 nm, all of them a hill climb's
stopping point. A climb dropped 60 nm out settled on +50.0 nm and the parabola
refused the bracket there — the refusal working exactly as it should, and the
composition failing anyway. So ``coarse_first`` buys the 6 nm the parabola
cannot bracket, not an arbitrary rescue: a column that is tens of nanometres
out at this magnification is a stage-height or eucentric problem, and the
recovery is a wider field (where the metric is broad again) before this recipe
is asked for a number.

**Three things it refuses rather than answers.**

* Three probes whose parabola opens *upward* are not a peak. Centred a few
  nanometres out on the tail of the metric curve that is exactly what they
  are, and the closed-form "vertex" is then a minimum: a number, confidently
  wrong. This one is raised inside :func:`~autoacem.plans.steps.focus_parabola`
  — ``analysis.focus.focus_estimate`` refuses the fit by raising, and the step
  re-raises it through a ``Guard`` so it reaches the driver latched and
  carrying this recipe's own remediation sentence. The run fails and the
  engine restores the defocus.
* A vertex outside the bracket its own probes made is an extrapolation. The
  answer is to move the centre — or to run the coarse climb first, which is
  what ``coarse_first`` is for — not to report the extrapolation.
* A vertex the **ring metric disagrees with**. Normalized variance and the
  ``{110}`` ring power peak in the same place and fail differently: the ring
  aliases past its own transfer zero at 5.978 nm and comes back up, where the
  variance falls monotonically (DESIGN §3.19 table 1). Measured on that
  table's means they agree to 94 pm at a ±2 nm step (92 pm re-measured here).
  A disagreement past ``max_ring_disagreement_m`` means one of the two is
  reading something that is not focus, and the run does not get to choose
  which.

And the answer carries **the step it was measured at**, because the metric
curve is not a parabola and the vertex moves 75 pm at 100 µs (82 pm at 10 µs)
between a ±2 nm and a ±4 nm step (DESIGN §3.19 table 2). A focus reported without its step cannot be compared with the next one.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar

from pydantic import Field

from ..config import AUTOFOCUS_DEFAULTS
from ..instrument.types import OpticalMode
from ..plans import (
    Axis,
    Bound,
    DwellSeconds,
    Guard,
    Mark,
    ParabolaResult,
    Plan,
    Read,
    ScanParams,
    Set,
    SizePx,
    commit,
    focus_parabola,
)
from .autofocus import AutofocusHillClimb
from .engine import Recipe

_METRIC = "normalized_variance"

#: What to do about a bracket that is not a peak, in the operator's terms.
#: Handed to the step the way a :class:`~autoacem.plans.messages.Bound` hands
#: down its ``reason``: the refusal is raised where it becomes knowable, and
#: the sentence about what to do next belongs to the recipe.
_REMEDY = (
    "Move the centre, widen the step, or run the coarse hill climb first "
    "(coarse_first=True). Nothing was kept."
)


class AutofocusParabola(Recipe):
    """Fine focus: three points, a parabola, one refinement, a cross-check."""

    name: ClassVar[str] = "autofocus_parabola"
    title: ClassVar[str] = "Autofocus (parabola)"
    category: ClassVar[str] = "tuning"
    summary: ClassVar[str] = (
        "Bracket the focus with three frames, fit a parabola, refine once, and keep "
        "the vertex the ring cross-check agrees with — with its step beside it."
    )
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM
    #: The focus this run found, when it found one it can defend. A recipe's
    #: keep set is a CLASS fact and the engine reads the kept field live at the
    #: end of a successful run, so the measure-only regime cannot subtract from
    #: it here — `plan()` puts the column back instead, which makes the live
    #: read the start value and keeps nothing in the only sense that matters.
    keep_on_success: ClassVar[frozenset[str]] = frozenset({"defocus_m"})

    class Params(ScanParams):
        size_px: SizePx = AUTOFOCUS_DEFAULTS.size_px
        #: 100 us is 79 HAADF counts per pixel at this column's 30 pA, where
        #: ScanParams' 1 us default is under one.
        dwell_time_s: DwellSeconds = AUTOFOCUS_DEFAULTS.dwell_time_s
        step_m: float = Field(
            default=AUTOFOCUS_DEFAULTS.step_m,
            gt=0.0,
            json_schema_extra={"unit": "m", "scale": "nm"},
        )
        repeats: int = Field(default=AUTOFOCUS_DEFAULTS.repeats, ge=1, le=32)
        #: One refinement, centred on the first vertex. False takes the first
        #: bracket's answer.
        refine: bool = True
        #: Run the hill climb first. Off by default because it is a RECOVERY:
        #: a column already near focus does not need it and it costs a fresh
        #: supercell render per step.
        coarse_first: bool = False
        coarse: AutofocusHillClimb.Params = Field(default_factory=AutofocusHillClimb.Params)
        ring_g_inv_m: float = Field(
            default=AUTOFOCUS_DEFAULTS.ring_g_inv_m,
            ge=0.0,
            json_schema_extra={"unit": "1/m"},
        )
        ring_width_inv_m: float = Field(
            default=AUTOFOCUS_DEFAULTS.ring_width_inv_m,
            gt=0.0,
            json_schema_extra={"unit": "1/m"},
        )
        max_ring_disagreement_m: float = Field(
            default=AUTOFOCUS_DEFAULTS.max_ring_disagreement_m,
            gt=0.0,
            json_schema_extra={"unit": "m", "scale": "nm"},
        )
        max_excursion_m: float = Field(
            default=AUTOFOCUS_DEFAULTS.max_excursion_m,
            gt=0.0,
            json_schema_extra={"unit": "m", "scale": "nm"},
        )

    def acquisition_budget(self, params: Any) -> int | None:
        # A composed run has NO ledger, and that is not laziness: a hill climb
        # branches on measurements, so its frame count is not knowable before
        # it runs, and the driver's budget is a hard refusal. `SurveyTuneAtlas`
        # leaves it None for exactly this reason. Uncomposed, the count is
        # exact: three points x repeats per round, plus commit's witness frame.
        if params.coarse_first:
            return None
        rounds = 2 if params.refine else 1
        return 3 * int(params.repeats) * rounds + 1

    def plan(self, params: AutofocusParabola.Params) -> Plan[dict[str, Any]]:
        settings = params.scan_settings()

        # The geometry is read, and two configurations that cannot answer are
        # refused, BEFORE any beam time — the coarse climb's included. A
        # `Read` costs nothing; nine probe frames and a hill climb do.
        yield from _refuse_a_coarse_recovery_with_no_second_opinion(params)
        field_of_view_m = yield Read(axis=Axis.fov())
        pixel_size_m = float(field_of_view_m) / params.size_px if field_of_view_m > 0.0 else 0.0
        yield from _refuse_a_ring_this_frame_cannot_see(params, field_of_view_m, pixel_size_m)

        coarse: dict[str, Any] | None = None
        if params.coarse_first:
            coarse = yield from AutofocusHillClimb().plan(params.coarse)

        start_m = yield Read(axis=Axis.defocus())
        # An ABSOLUTE window around where the fine search starts, not a
        # `max_excursion`: the driver measures an excursion from the RUN's
        # baseline, and with `coarse_first` that baseline is where the column
        # sat before the coarse climb walked it back — a micron out, on the
        # twin's own boot state. A 20 nm excursion bound anchored there would
        # refuse this search's first probe. The limit meant is "a fine focus
        # has no business travelling this far from where the fine search
        # began", and lo/hi is that limit, said in a way composition cannot
        # move underneath it.
        #
        # There is a second trap under the first, found by mutating this back
        # to `max_excursion` and watching where it fires: the driver keys its
        # baselines on the whole `Axis` dataclass, `restore` included, so
        # `Axis.defocus()` (the probes') and `Axis.defocus(restore="keep")`
        # (the commit's) are two baselines for one physical knob. Under
        # `max_excursion` the probes were measured from one and the commit
        # from the other, six nanometres apart. An absolute window has no
        # anchor to disagree about.
        bound = Bound(
            lo=float(start_m) - params.max_excursion_m,
            hi=float(start_m) + params.max_excursion_m,
            reason=(
                "A fine focus has no business travelling this far. Run the "
                "coarse hill climb first (coarse_first=True) or move to a "
                "feature-rich area. Nothing was kept."
            ),
        )

        rounds: list[ParabolaResult] = []
        centre_m = float(start_m)
        for index in range(2 if params.refine else 1):
            result = yield from focus_parabola(
                centre_m=centre_m,
                step_m=params.step_m,
                settings=settings,
                detector=params.detector,
                prefix=f"autofocus-parabola-{index + 1}",
                repeats=params.repeats,
                metric_name=_METRIC,
                ring_g_inv_m=params.ring_g_inv_m,
                ring_width_inv_m=params.ring_width_inv_m,
                pixel_size_m=pixel_size_m,
                bound=bound,
                reason=_REMEDY,
            )
            yield from _refuse_a_vertex_that_is_not_one(result, params)
            rounds.append(result)
            centre_m = result.estimate.c1_m

        best = rounds[-1]
        # THE KEEP IS DECIDED HERE, not at plan start, because until the last
        # bracket is scored nobody knows whether the cross-check answered.
        # Declaring a ring is not the same as getting a second opinion out of
        # it: three ring readings with no maximum between them have no vertex
        # (`steps.focus_parabola` swallows that by design and returns
        # `ring=None`), the disagreement guard then has nothing to compare,
        # and a run keyed on "a ring was declared" would keep a focus nothing
        # checked. Measured at a 1 nm step from +9 nm, where the ring triple
        # is flat: the vertex is +8.594 nm, 8.6 nm from the twin's own zero,
        # with `ring_defocus_m` null beside it.
        #
        # WHICH AXIS the answer is written on is how that decision is spent:
        # `restore="keep"` earns the field and the engine reads it live at the
        # end, plain `Axis.defocus()` earns nothing, and the explicit restore
        # below is what actually puts the column back — on the SUCCESS path
        # the engine keeps whatever `defocus_m` reads live, Earn or no Earn
        # (`engine._restore_target`). Earning nothing is what makes a STOPPED
        # measure-only run keep nothing either.
        kept = params.ring_g_inv_m > 0.0 and best.ring is not None
        axis = Axis.defocus(restore="keep") if kept else Axis.defocus()
        key = yield from commit(
            {axis: best.estimate.c1_m},
            settings=settings,
            detector=params.detector,
            prefix="autofocus-parabola-final",
            # The write that actually LANDS travels under the same window as
            # the six probe writes. It cannot run away — the vertex is inside
            # a bracket whose endpoints were themselves written under this
            # bound, and the interval is convex — but "the one write that is
            # kept is the one nobody bounded" is not a sentence this recipe
            # should be able to have said about it.
            bound=bound,
        )
        if not kept:
            # MEASURE-ONLY. The witness frame above was taken at the vertex,
            # which is the useful thing to have archived; the column then goes
            # back to where this FINE search found it, because an answer no
            # second metric checked is a number to read, not a setpoint to
            # leave on a microscope somebody else is about to use. In a
            # composed run that start is the coarse climb's own committed
            # answer, which the climb earned under its own guard — this recipe
            # declines to refine it, it does not undo it.
            yield Mark(label="restore the start defocus (measure-only)", index=1, total=1)
            yield Set(axis=Axis.defocus(), value=float(start_m), bound=bound)
        disagreement = _disagreement_m(best)
        return {
            "defocus_m": float(best.estimate.c1_m),
            "sigma_m": float(best.estimate.sigma_m),
            # The step is part of the answer, not of the settings: see the
            # module docstring and DESIGN §3.19.
            "step_m": float(best.estimate.step_m),
            "metric": best.estimate.metric,
            "metric_sigma": float(best.metric_sigma),
            "curvature": float(best.estimate.curvature),
            "probes": [[float(x), float(y)] for x, y in best.estimate.probes],
            "ring_defocus_m": None if best.ring is None else float(best.ring.c1_m),
            "ring_disagreement_m": disagreement,
            "rounds": len(rounds),
            "start_defocus_m": float(start_m),
            # WHICH REGIME ran and WHETHER THE ANSWER WAS WRITTEN, because the
            # three have different guarantees and a summary read months later
            # cannot infer them from `coarse`: a measure-only run reports a
            # vertex it did not keep, and a reader who assumes the column now
            # sits at `defocus_m` would be wrong by however far the start was.
            "regime": _regime(params, kept),
            "kept": kept,
            "kept_reason": _kept_reason(params, best.ring is not None, disagreement),
            "coarse": coarse,
            "key": key,
            "keys": [*(k for r in rounds for k in r.keys), key],
        }


def _default_ring_zero(params: AutofocusParabola.Params) -> str:
    """The transfer zero as a number, but only for the ring this table ships.

    ``1/(lambda g^2)`` needs the wavelength, and the accelerating voltage is
    not reachable from a plan — it is on no ``Microscope`` method, in no
    ``InstrumentInfo`` or ``FrameMetadata`` field, and there is no message
    that would carry it. So a number can honestly be quoted for exactly one
    case: the default ring at the voltage that default was measured at. At
    any other ``g`` the same figure would be wrong and confident — at
    g = 3.00 1/nm the zero is 26.61 nm, not 5.98.
    """
    if not math.isclose(params.ring_g_inv_m, AUTOFOCUS_DEFAULTS.ring_g_inv_m, rel_tol=1e-9):
        return ""
    return " (5.98 nm for this table's default {110} ring at 80 kV)"


def _regime(params: AutofocusParabola.Params, kept: bool) -> str:
    """The run's shape, and whether it ended as a tuning or as a measurement.

    Four strings, and only three of them are covered by a test.
    ``coarse_then_fine_measure`` is **reachable but untested**: it needs
    ``coarse_first`` (which is refused at plan time without a declared ring)
    and then a declared ring whose own triple has no maximum, which on the
    shipped +-2 nm step a 43-point sweep never produced — the case that
    demotes a run to measure-only was only found at a 1 nm step, and there
    only from a fine-only start. It is named here so the gap is a known one
    rather than a surprise on the column.
    """
    shape = "coarse_then_fine" if params.coarse_first else "fine_only"
    return shape if kept else f"{shape}_measure"


def _kept_reason(
    params: AutofocusParabola.Params, ring_answered: bool, disagreement: float | None
) -> str:
    """Why the answer was written to the column, or why it was not.

    Three cases, and they are genuinely different: no ring was asked for, a
    ring was asked for and could not answer, or a ring answered and agreed.
    Only the third keeps.
    """
    if params.ring_g_inv_m <= 0.0:
        return (
            "measure-only: no cross-check was declared (ring_g_inv_m = 0), and three "
            "points cannot measure their own distance from true focus — on the twin a "
            "bracket at +25 nm answers +23.19 nm with a 10 pm error bar and no guard "
            "here objects. The vertex is reported and the column was put back where "
            "this run found it. Declare the sample's ring to keep a focus."
        )
    if not ring_answered or disagreement is None:
        return (
            "measure-only: the ring was declared but has no vertex of its own on these "
            "probes — three ring readings with no maximum between them are not a second "
            "opinion, they are the absence of one, and the disagreement guard had "
            "nothing to compare. The vertex is reported and the column was put back. "
            "Measured at a 1 nm step from +9 nm, where this happens: the answer was "
            "+8.594 nm with a 167 pm sigma against 3-10 pm when the ring does answer, "
            "so a sigma that wide beside a null ring_defocus_m is the tell. Widen "
            "step_m until the ring's own curvature is resolved, or move to a view whose "
            "lattice reaches this frequency."
        )
    return (
        f"kept: the {_METRIC} vertex and the ring's agree to "
        f"{abs(disagreement) * 1e12:.0f} pm, inside the "
        f"{params.max_ring_disagreement_m * 1e12:.0f} pm bound"
    )


def _refuse_a_coarse_recovery_with_no_second_opinion(
    params: AutofocusParabola.Params,
) -> Plan[None]:
    """A coarse recovery without the cross-check is refused, before anything runs.

    Measured, and the reason this refusal exists rather than a docstring
    warning: composed from +20 nm at a 20 nm stride the climb settles on the
    metric's local maximum at +25 nm, and with the ring ON the run refuses
    there: the two vertices sit 1037 pm apart against a 500 pm bound. Nothing
    else in the recipe can catch it — past the capture range normalized
    variance has local maxima ten times its own floor, a parabola through
    three points near one of them is a perfectly good peak, and precision
    without accuracy is exactly what a 10 pm error bar on a 23 nm error is.

    The ring fails DIFFERENTLY — it aliases where the variance decays — which
    is the whole reason it is the cross-check, and it
    is the only discriminator this recipe has. A fine-only run without it is
    not refused but demoted: it MEASURES and restores (see ``plan``), because
    a bracket cannot check its own centre. A coarse recovery cannot even be
    demoted — the climb writes its own answer to the column before the
    parabola ever runs — so this one is refused outright.
    """
    yield Guard(
        failed=params.coarse_first and not params.ring_g_inv_m > 0.0,
        message=(
            "a coarse recovery needs the cross-check: coarse_first=True lets a hill "
            "climb choose the bracket's centre, and past this recipe's capture range "
            "normalized variance has local maxima an order of magnitude above its own "
            "floor — a parabola cannot tell one from focus, and would report it with a "
            "picometre error bar. Measured on the twin: from +20 nm a 20 nm-stride "
            "climb settles at +25 nm, where the bracket answers +23.193 nm with a "
            "10.0 pm error bar and the ring refuses it at 1060 pm. Declare the "
            "ring for this sample (ring_g_inv_m > 0), or drop coarse_first and start "
            "inside the capture range — a fine-only run without a ring still measures, "
            "it just does not keep. Nothing was kept."
        ),
    )


def _refuse_a_ring_this_frame_cannot_see(
    params: AutofocusParabola.Params, field_of_view_m: float, pixel_size_m: float
) -> Plan[None]:
    """Refuse a cross-check band the frame's own FFT grid cannot represent.

    The ring is a spatial frequency and a frame samples up to its Nyquist,
    ``1/(2 * pixel)``. Ask for MoS2's ``{110}`` at 6.33 1/nm on a 20 nm field
    over 128 px — Nyquist 3.2 1/nm — and there is nothing to measure. Left to
    ``analysis.focus.ring_power`` this is caught, correctly, but only on the
    first frame's FFT and with a message about grids; the recipe knows the
    field of view before it opens the beam, so it costs nothing to say it
    here, in the operator's terms, with the two remedies in it.

    The bound is the AXIS-ALIGNED Nyquist, which is stricter than
    ``ring_power``'s own "does any pixel fall in the band": a band between
    Nyquist and its diagonal is present only in the grid's corners, so the
    "ring" would be four pixels of the frame's highest, noisiest frequencies
    and not a measurement of anything.
    """
    if params.ring_g_inv_m <= 0.0:
        return  # no ring declared, nothing to refuse
    nyquist_inv_m = 0.5 / pixel_size_m if pixel_size_m > 0.0 else 0.0
    outer_inv_m = params.ring_g_inv_m + params.ring_width_inv_m
    widest_field_m = params.size_px / (2.0 * outer_inv_m)
    yield Guard(
        failed=not (0.0 < outer_inv_m <= nyquist_inv_m),
        message=(
            f"the cross-check ring at {params.ring_g_inv_m / 1e9:.2f} +- "
            f"{params.ring_width_inv_m / 1e9:.2f} 1/nm cannot be seen in this frame: a "
            f"{field_of_view_m * 1e9:.1f} nm field over {params.size_px} px samples only "
            f"to a Nyquist of {nyquist_inv_m / 1e9:.2f} 1/nm. A band the grid cannot "
            f"represent reads the same number at every defocus, which looks like a "
            f"physics failure and is a misconfiguration. Narrow the field to "
            f"{widest_field_m * 1e9:.1f} nm or less at this pixel count, or set "
            f"ring_g_inv_m = 0.0 to run on normalized variance alone. Nothing was kept."
        ),
    )


def _disagreement_m(result: ParabolaResult) -> float | None:
    """How far the two metrics' vertices sit apart, or None if there was one metric."""
    if result.ring is None:
        return None
    return float(result.estimate.c1_m - result.ring.c1_m)


def _refuse_a_vertex_that_is_not_one(
    result: ParabolaResult, params: AutofocusParabola.Params
) -> Plan[None]:
    """The refusals that are the recipe's to make, in the order they become knowable.

    The first refusal of the three the module docstring lists is NOT here: a
    bracket that is not a peak has no vertex at all, so it is refused inside
    ``focus_parabola`` at the moment ``focus_estimate`` declines to fit it,
    with ``_REMEDY`` as its closing sentence. A guard here on
    ``estimate.curvature >= 0`` would be unreachable code that reads like a
    safety net.
    """
    estimate = result.estimate
    outside = abs(estimate.c1_m - result.centre_m) > params.step_m
    yield Guard(
        failed=outside,
        message=(
            f"the vertex at {estimate.c1_m * 1e9:+.3f} nm lies outside the bracket its "
            f"own probes made ({result.centre_m * 1e9:+.2f} +- {params.step_m * 1e9:.1f} "
            f"nm), so it is an extrapolation and not a measurement. Re-centre on it and "
            f"run again, or run the coarse hill climb first. Nothing was kept."
        ),
    )
    disagreement = _disagreement_m(result)
    yield Guard(
        failed=(
            disagreement is not None
            and not math.isnan(disagreement)
            and abs(disagreement) > params.max_ring_disagreement_m
        ),
        message=(
            f"the two metrics disagree about where focus is: normalized variance "
            f"puts it at {estimate.c1_m * 1e9:+.3f} nm and the ring power at "
            f"{(estimate.c1_m - (disagreement or 0.0)) * 1e9:+.3f} nm, "
            f"{abs(disagreement or 0.0) * 1e12:.0f} pm apart against a "
            f"{params.max_ring_disagreement_m * 1e12:.0f} pm bound. They peak in the "
            f"same place when both are reading focus, so one of them is reading "
            f"something else — the ring aliases past its own transfer zero at "
            f"1/(lambda g^2), which for the configured g = "
            f"{params.ring_g_inv_m / 1e9:.2f} 1/nm falls at a defocus set by this "
            f"column's accelerating voltage, and no adapter surfaces that voltage to "
            f"a plan, so this run cannot name it{_default_ring_zero(params)}. The "
            f"variance, for its part, loses its curvature on a featureless view. "
            f"Nothing was kept."
        ),
    )


__all__ = ["AutofocusParabola"]
