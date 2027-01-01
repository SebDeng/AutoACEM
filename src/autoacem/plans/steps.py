"""The shared skeleton, written once.

Before this module, ``autofocus.run()`` and ``stigmate.run()`` were 45 and 53
lines of code with **20 of them character-identical** — the same
measure/compare/flip-direction/halve-step walk, re-typed with two different
names for the same four verbs. What genuinely differed between them was about
ten lines: which knob, which metric, which guard predicate.

Each step here is a plan: it yields intent and is sent back results, so
composing one into another is ``yield from`` and nothing else.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ..analysis.aberration import (
    AberrationFit,
    DiscGeometry,
    ZemlinFit,
    fit_aberrations,
    hexagonal_orders,
    scan_azimuth,
    zemlin_b2,
    zemlin_design,
)
from ..analysis.drift import (
    MIN_SUPPRESSING_COARSE_FACTOR,
    DriftFit,
    FrameDriftEstimate,
    ScanCalibration,
    ShiftEstimate,
    accumulate,
    drift_from_dwell_pair,
    drift_from_frame,
    estimate_shift,
    fit_drift,
    lattice_ambiguity,
    lattice_periods,
)
from ..analysis.focus import FocusEstimate, focus_estimate, ring_power
from ..config import DRIFT_DEFAULTS
from ..instrument.microscope import DETECTOR_INSERTED
from ..instrument.types import BeamShift, DiffractionSettings, ScanSettings, StagePosition
from .compose import montage
from .messages import (
    Acquire,
    AcquireDiffraction,
    Axis,
    Blank,
    Bound,
    Compute,
    Earn,
    Guard,
    InsertDetector,
    Mark,
    Move,
    Park,
    Plan,
    Reach,
    Read,
    ReadBeam,
    ReadBlanker,
    ReadDetector,
    ReadStage,
    Scope,
    Set,
    Shift,
    Stash,
    StashFrame,
    Stopped,
    Unpark,
)
from .metrics import metric as metric_by_name
from .metrics import relative_improvement

if TYPE_CHECKING:
    from ..instrument.types import Frame
    from .patterns import Stream

Metric = Callable[[np.ndarray], float]
Purpose = Literal["probe", "series", "witness", "survey", "reconnaissance"]


@dataclass(frozen=True)
class ClimbResult:
    """What a hill climb found, and the evidence that it was signal."""

    axes: tuple[Axis, ...]
    start: Mapping[Axis, float]
    best: Mapping[Axis, float]
    start_metric: float
    best_metric: float
    improvement: float
    excursion: float
    iterations: int
    history: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class SweepResult:
    """What a scalar sweep visited, where its best sample sat, and its key.

    Deliberately carries no frames: the series is streamed to disk as it is
    acquired, so holding it in RAM as well would defeat the point.
    """

    axis: Axis
    values: tuple[float, ...]
    metrics: tuple[float, ...]
    best_index: int
    key: str


@dataclass(frozen=True)
class ExposeResult:
    """What a pattern exposure did: stops visited and beam time spent."""

    kind: str
    stops: int
    passes: int
    exposed_s: float
    reach_m: float


@dataclass(frozen=True)
class ParabolaResult:
    """One three-point focus bracket: the vertex, its second opinion, its keys."""

    estimate: FocusEstimate
    ring: FocusEstimate | None
    centre_m: float
    metric_sigma: float
    keys: tuple[str, ...]


@dataclass(frozen=True)
class TileResult:
    """A stage-tiled acquisition: the grid it walked and the key it archived."""

    rows: int
    cols: int
    step_m: float
    field_of_view_m: float
    grid: list[dict[str, Any]]
    tiles: list[tuple[int, int, Frame]]
    key: str


# -- acquisition ------------------------------------------------------------


def measure(
    *,
    settings: ScanSettings,
    detector: str,
    metric: Metric,
    prefix: str,
    purpose: Purpose = "probe",
    archival: bool = False,
) -> Plan[float]:
    """ACQUIRE -> STASH -> SCORE at wherever the column already is.

    Ephemeral by default and still banked on the observation plane: a probe's
    command-response pair is prime twin-training data.
    """
    frames = yield Acquire(
        settings=settings, detectors=(detector,), purpose=purpose
    )
    yield Stash(prefix=prefix, frames=frames, archival=archival)
    return (yield Compute(label="metric", fn=metric, args=(frames[0].data,)))


def probe(
    axis: Axis,
    value: float,
    *,
    settings: ScanSettings,
    detector: str,
    metric: Metric,
    prefix: str,
    bound: Bound | None = None,
) -> Plan[float]:
    """SET -> ACQUIRE -> STASH -> SCORE. One tuning sample.

    Written twice before this, with two names and two shapes: ``probe()`` in
    autofocus (which set inside) and ``measure()`` in stigmate (whose set was
    hoisted to the call site).
    """
    yield Set(axis=axis, value=value, bound=bound)
    return (
        yield from measure(
            settings=settings, detector=detector, metric=metric, prefix=prefix
        )
    )


def commit(
    best: Mapping[Axis, float],
    *,
    settings: ScanSettings,
    detector: str,
    prefix: str,
    bound: Bound | None = None,
) -> Plan[str]:
    """Apply the best setpoint and archive one witness frame at it.

    The only step that :class:`~autoacem.plans.messages.Earn`s. Writing a
    candidate does not earn an axis — a walk writes dozens it has not
    validated — so a run stopped mid-search keeps none of them, while a run
    stopped after this step keeps the result the plan deliberately applied.

    ``bound`` is the same pre-write limit the search's own probes travelled
    under. It is optional, but this is the write that LANDS and is kept: a
    search that bounded every probe and left its commit unbounded has bounded
    everything except the number it keeps. Pass the bound the probes used.
    """
    yield Mark(label="commit best + witness frame", index=1, total=1)
    for axis, value in best.items():
        yield Set(axis=axis, value=value, bound=bound)
    keepers = tuple(axis for axis in best if axis.restore == "keep")
    if keepers:
        yield Earn(axes=keepers)
    frames = yield Acquire(
        settings=settings, detectors=(detector,), purpose="witness"
    )
    return (yield Stash(prefix=prefix, frames=frames, archival=True))


# -- search -----------------------------------------------------------------


def hill_climb(
    axes: Sequence[Axis],
    *,
    settings: ScanSettings,
    detector: str,
    metric: Metric,
    initial_step: float,
    min_step: float,
    max_iterations: int,
    prefix: str,
    revert_rejected: bool,
    bound: Bound | None = None,
) -> Plan[ClimbResult]:
    """Step-halving coordinate ascent over one or more axes.

    ``revert_rejected`` names an asymmetry that was invisible before: stigmate
    put a rejected candidate back before trying the next one, autofocus did
    not, and nothing anywhere recorded that they differed. It is now a
    readable, testable argument instead of a difference between two files.
    """
    start: dict[Axis, float] = {}
    for axis in axes:  # a `yield` cannot appear in a comprehension
        start[axis] = yield Read(axis=axis)
    best = dict(start)

    start_metric = yield from measure(
        settings=settings, detector=detector, metric=metric, prefix=prefix
    )
    best_metric = start_metric
    iterations = 1
    history: list[dict[str, Any]] = [{"i": 1, "metric": start_metric}]

    steps = dict.fromkeys(axes, float(initial_step))
    directions = dict.fromkeys(axes, 1.0)

    while max(steps.values()) >= min_step and iterations < max_iterations:
        for axis in axes:
            if steps[axis] < min_step or iterations >= max_iterations:
                continue
            candidate = best[axis] + directions[axis] * steps[axis]
            yield Mark(
                label=f"climb {axis.label}",
                index=iterations,
                total=max_iterations,
                fields={"candidate": candidate, "best_metric": best_metric},
            )
            sample = yield from probe(
                axis,
                candidate,
                settings=settings,
                detector=detector,
                metric=metric,
                prefix=prefix,
                bound=bound,
            )
            iterations += 1
            history.append(
                {"i": iterations, "axis": axis.label, "value": candidate, "metric": sample}
            )
            # Branching on the number just measured is why a plan is a
            # generator and not a declarative graph.
            if sample > best_metric:
                best_metric = sample
                best[axis] = candidate
            else:
                if revert_rejected:
                    yield Set(axis=axis, value=best[axis], bound=bound)
                directions[axis] = -directions[axis]
                steps[axis] /= 2.0

    excursion = float(
        np.linalg.norm([best[axis] - start[axis] for axis in axes])
    )
    return ClimbResult(
        axes=tuple(axes),
        start=start,
        best=best,
        start_metric=start_metric,
        best_metric=best_metric,
        improvement=relative_improvement(start_metric, best_metric),
        excursion=excursion,
        iterations=iterations,
        history=history,
    )


def guard(
    result: ClimbResult,
    *,
    fail_when: Callable[[ClimbResult], bool],
    message: Callable[[ClimbResult], str],
) -> Plan[None]:
    """Refuse a walk that was not tracking signal.

    The predicate is evaluated here; the failure is *raised by the driver*, so
    it is latched. A composing plan may catch it to add context and re-raise,
    but a plan that swallows it and carries on is refused by the loop — which
    is what makes a walk on no signal unreachable through composition
    rather than merely unlikely.
    """
    yield Mark(label="signal check", index=1, total=1)
    failed = bool(fail_when(result))
    yield Guard(failed=failed, message=message(result) if failed else "")


def focus_parabola(
    *,
    centre_m: float,
    step_m: float,
    settings: ScanSettings,
    detector: str,
    prefix: str,
    repeats: int = 3,
    metric_name: str = "normalized_variance",
    ring_g_inv_m: float = 0.0,
    ring_width_inv_m: float = 0.0,
    pixel_size_m: float = 0.0,
    bound: Bound | None = None,
    reason: str = "",
) -> Plan[ParabolaResult]:
    """Three defocus probes around ``centre_m``, and the vertex they make.

    Both metrics are scored on **every** frame, not one each: the ring power
    is an FFT of a frame that is already in hand, so the cross-check costs
    nothing extra and — this is the point — gets a real scatter of its own
    rather than a fabricated zero for an error bar.

    ``repeats`` frames per point at a defocus the twin has already rendered
    cost ~1 ms each and differ only by shot noise, which is exactly the
    quantity ``metric_sigma`` has to be. With ``repeats = 1`` there is no
    scatter to measure and the sigma is NaN all the way out to the summary.

    The ring is skipped entirely when ``ring_g_inv_m`` is 0 — no ring, no
    second opinion, and ``ring`` is ``None`` rather than a zero standing in
    for one.

    **Three probes that are not a peak are refused here, as a guard.**
    ``analysis.focus.focus_estimate`` refuses a non-negative curvature by
    raising: a triple on one convex flank has a perfectly good vertex and it
    is the metric's WORST point. A ``ValueError`` out of a ``Compute`` is
    handed straight back to the plan by the driver and never becomes a
    ``GuardFailure``, so the refusal is re-raised through :class:`Guard` —
    latched, auditable, and carrying the caller's own sentence. ``reason`` is
    that sentence, exactly as :class:`~autoacem.plans.messages.Bound`'s is:
    the person reading a refusal needs the recipe's words about what to do,
    not this step's arithmetic.
    """
    if step_m <= 0.0:
        raise ValueError(f"a focus bracket needs a positive step, got {step_m}")
    offsets = (-float(step_m), 0.0, float(step_m))
    score = metric_by_name(metric_name)
    scores: list[list[float]] = []
    rings: list[list[float]] = []
    keys: list[str] = []
    ring_on = ring_g_inv_m > 0.0 and ring_width_inv_m > 0.0 and pixel_size_m > 0.0
    for index, offset in enumerate(offsets):
        yield Mark(
            label="focus probe",
            index=index + 1,
            total=len(offsets),
            fields={"defocus_m": centre_m + offset, "offset_m": offset},
        )
        yield Set(axis=Axis.defocus(), value=centre_m + offset, bound=bound)
        point: list[float] = []
        ring_point: list[float] = []
        for _ in range(max(int(repeats), 1)):
            frames = yield Acquire(settings=settings, detectors=(detector,), purpose="probe")
            keys.append((yield Stash(prefix=prefix, frames=frames)))
            point.append((yield Compute(label="metric", fn=score, args=(frames[0].data,))))
            if ring_on:
                ring_point.append(
                    (
                        yield Compute(
                            label="ring power",
                            fn=ring_power,
                            args=(
                                frames[0].data,
                                pixel_size_m,
                                ring_g_inv_m,
                                ring_width_inv_m,
                            ),
                        )
                    )
                )
        scores.append(point)
        rings.append(ring_point)

    def _mean_and_sigma(points: list[list[float]]) -> tuple[list[float], float]:
        means = [float(np.mean(p)) for p in points]
        counts = min(len(p) for p in points)
        if counts < 2:
            return means, float("nan")
        # Pooled within-point variance, turned into the standard error of a
        # mean: that is the sigma the vertex's error bar propagates from.
        pooled = float(np.mean([float(np.var(p, ddof=1)) for p in points]))
        return means, float(np.sqrt(pooled / counts))

    means, sigma = _mean_and_sigma(scores)
    probes = [(centre_m + offset, value) for offset, value in zip(offsets, means)]
    try:
        estimate = focus_estimate(
            probes, metric=metric_name, metric_sigma=sigma, step_m=float(step_m)
        )
    except ValueError as exc:
        yield Guard(
            failed=True,
            message=(
                f"these three probes are not a peak: {exc}. The bracket is centred at "
                f"{centre_m * 1e9:+.2f} nm with a {float(step_m) * 1e9:.1f} nm step, and "
                f"the three {metric_name} readings are "
                f"{', '.join(f'{value:.4g}' for value in means)}."
                f"{f' {reason}' if reason else ''}"
            ),
        )
        raise  # unreachable: the driver raises a failing Guard back into this plan
    ring_estimate: FocusEstimate | None = None
    if ring_on:
        ring_means, ring_sigma = _mean_and_sigma(rings)
        ring_probes = [(centre_m + offset, value) for offset, value in zip(offsets, ring_means)]
        try:
            ring_estimate = focus_estimate(
                ring_probes,
                metric="ring_power",
                metric_sigma=ring_sigma,
                step_m=float(step_m),
            )
        except ValueError:
            # Three ring readings with no maximum in them — collinear, or a
            # triple on one flank of the ring's own aliasing, which is the
            # likelier one. That is a fact about the CROSS-CHECK and not a
            # failure of the run, so it is swallowed HERE and nowhere else:
            # the caller sees `ring is None` and reports that there was no
            # second opinion. The same exception on the primary metric above
            # is a refusal, because that one IS the answer.
            ring_estimate = None
    return ParabolaResult(
        estimate=estimate,
        ring=ring_estimate,
        centre_m=float(centre_m),
        metric_sigma=sigma,
        keys=tuple(keys),
    )


# -- beam -------------------------------------------------------------------

#: The beam-shift pair as scope axes: ``scoped("dodge the ROI",
#: BEAM_SHIFT_AXES, body)`` reads the shift at open and writes it back at
#: close, so a shift inside the body cannot outlive it — the plans-layer
#: rendering of save->operate->restore for the resting probe.
BEAM_SHIFT_AXES: tuple[Axis, Axis] = (
    Axis.control("beam_shift.x", restore="step"),
    Axis.control("beam_shift.y", restore="step"),
)


def shift_beam(
    x_m: float,
    y_m: float,
    *,
    relative: bool = False,
    bound: Bound | None = None,
    label: str = "shift beam",
) -> Plan[tuple[float, float]]:
    """Re-centre the resting probe on a chosen point between scans.

    The axis-protocol spelling of :meth:`Microscope.set_beam_shift`: two
    beam-shift writes in specimen-plane metres along the frame axes, so the
    driver's stop/bounds/audit see them like any other axis and a
    ``scoped(..., BEAM_SHIFT_AXES, ...)`` puts the probe back. Reads both
    components first — establishing the *pre-shift* value as the run
    baseline, which is what a ``Bound.max_excursion`` should measure from —
    and returns the absolute shift it landed on.

    This is the dodge-the-ROI / pre-position move, not an exposure: the
    probe simply rests here, and the next Acquire rides on the shift (its
    field is displaced by it). A *timed* park at a point is :class:`Park`
    (``expose`` plays a whole pattern of them) — relative to the run's
    baseline, under a ``Reach``, released by the driver on every exit path.
    Blanking stays the caller's move either way.
    """
    yield Mark(label=label, index=1, total=1)
    x0 = yield Read(axis=Axis.control("beam_shift.x"))
    y0 = yield Read(axis=Axis.control("beam_shift.y"))
    x = x0 + x_m if relative else float(x_m)
    y = y0 + y_m if relative else float(y_m)
    yield Set(axis=Axis.control("beam_shift.x"), value=x, bound=bound)
    yield Set(axis=Axis.control("beam_shift.y"), value=y, bound=bound)
    return (x, y)


# -- composition ------------------------------------------------------------


def scoped(
    label: str,
    touches: Sequence[Axis],
    body: Callable[[], Plan[Any]],
) -> Plan[Any]:
    """Run ``body`` and put the declared axes back afterwards.

    Reads only the named axes, so a 25-tile atlas pays two reads rather than
    fifty.

    Note what this deliberately does NOT do: close the scope from a ``finally``.
    Yielding while the generator is being closed raises ``RuntimeError``, so
    the abnormal path is left to the driver, which unwinds its own scope stack
    in its ``finally`` — for stops, failures and abandoned plans alike. Only
    the normal path closes here, so a long plan restores as it goes.
    """
    yield Scope(action="open", label=label, touches=tuple(touches))
    result = yield from body()
    yield Scope(action="close", label=label)
    return result


# -- detectors ---------------------------------------------------------------


def insert_detectors(detectors: Sequence[str]) -> Plan[dict[str, str]]:
    """Put every one of ``detectors`` in the beam; return how each was found.

    One read each, and a move only for a detector that is not already in, so
    a run that finds them inserted costs three reads and no motion. Nothing
    is taken back out here: the engine's snapshot holds every detector's
    insertion and restores it at the end of the run, which is what makes
    "insert, acquire, walk away" safe to write (``InsertDetector``). The
    answer is the plan's to record — a run that had to insert says so.
    """
    found: dict[str, str] = {}
    for detector in detectors:
        found[detector] = yield ReadDetector(detector=detector)
    moving = [name for name, word in found.items() if word != DETECTOR_INSERTED]
    if moving:
        yield Mark(label=f"insert {', '.join(moving)}", index=1, total=1)
        for detector in moving:
            yield InsertDetector(detector=detector, inserted=True)
    return found


# -- series and maps --------------------------------------------------------


def acquire_and_stash(
    *,
    settings: ScanSettings,
    detector: str,
    prefix: str,
    purpose: Purpose = "survey",
    archival: bool = True,
) -> Plan[tuple[list[Frame], str]]:
    """One scan, archived. The whole of ``single_haadf``."""
    yield Mark(label="acquire and archive", index=1, total=1)
    frames = yield Acquire(settings=settings, detectors=(detector,), purpose=purpose)
    key = yield Stash(prefix=prefix, frames=frames, archival=archival)
    return frames, key


def sweep(
    axis: Axis,
    values: Sequence[float],
    *,
    settings: ScanSettings,
    detector: str,
    key_prefix: str,
    label: str,
    metric: Metric | None = None,
    bound: Bound | None = None,
) -> Plan[SweepResult]:
    """Step a scalar through ``values``, archiving the whole series under one key.

    One shape for what used to be three: a centered list comprehension in
    ``focal_series``, an ``np.linspace`` in ``tilt_series``, and the same loop
    written twice around them.

    Each frame is streamed straight into the archive, so peak RAM is one frame
    however long the sweep is, and a stopped or failed sweep leaves the frames
    it did acquire on disk flagged ``complete=False`` — the driver closes the
    series, so this loop needs no cleanup branch of its own.
    """
    metrics: list[float] = []
    values = tuple(float(v) for v in values)
    key = ""
    for index, value in enumerate(values):
        yield Mark(
            label=label,
            index=index + 1,
            total=len(values),
            fields={"value": value},
        )
        yield Set(axis=axis, value=value, bound=bound)
        got = yield Acquire(
            settings=settings, detectors=(detector,), purpose="series"
        )
        key = yield StashFrame(prefix=key_prefix, frame=got[0])
        if metric is not None:
            metrics.append(
                (yield Compute(label="metric", fn=metric, args=(got[0].data,)))
            )
    best_index = max(range(len(metrics)), key=metrics.__getitem__) if metrics else 0
    return SweepResult(
        axis=axis,
        values=values,
        metrics=tuple(metrics),
        best_index=best_index,
        key=key,
    )


def tile(
    *,
    rows: int,
    cols: int,
    overlap: float,
    settings: ScanSettings,
    detector: str,
    key_prefix: str,
    label: str = "tile",
    between: Callable[[int, int], Plan[Any]] | None = None,
    every: int = 0,
) -> Plan[TileResult]:
    """Walk a rows x cols stage grid from the current position and archive it.

    ``between`` turns "refocus every N tiles" from a seventh recipe into two
    arguments: it is a plan run before tile number ``every``, ``2*every``, and
    so on — which is the composition the notebooks reach for and the current
    recipes cannot express at all.

    Tiles stream into the archive as they are acquired, so a stopped walk keeps
    them flagged ``complete=False``. They are also kept in RAM, because the
    stitched map at the end needs all of them — that cost is the montage's, not
    the archive's.
    """
    fov = yield Read(axis=Axis.fov())
    origin: StagePosition = yield ReadStage()
    step = fov * (1.0 - overlap)
    origin_x = origin.x if origin.x is not None else 0.0
    origin_y = origin.y if origin.y is not None else 0.0

    grid: list[dict[str, Any]] = []
    tiles: list[tuple[int, int, Frame]] = []
    key = ""
    try:
        for row in range(rows):
            for col in range(cols):
                index = row * cols + col
                if between is not None and every > 0 and index > 0 and index % every == 0:
                    # Measure on the nearest ALREADY-ACQUIRED tile rather than
                    # wherever the walk happens to be standing. Within a row
                    # those are the same; at a row wrap the walk is at the far
                    # end of the previous row, and with every == cols — the
                    # reading of "refocus once per row" any microscopist will
                    # make — every single refocus would land there. Keeping the
                    # measurement on a dosed tile keeps the hill climb's probe
                    # frames off the tile about to be acquired.
                    nearest_row, nearest_col = divmod(index - 1, cols)
                    if nearest_row != row:
                        nearest_row, nearest_col = row - 1, col
                    yield Move(
                        position=StagePosition(
                            x=origin_x + nearest_col * step,
                            y=origin_y + nearest_row * step,
                        )
                    )
                    yield from between(row, col)
                x = origin_x + col * step
                y = origin_y + row * step
                yield Mark(
                    label=label,
                    index=index + 1,
                    total=rows * cols,
                    fields={"row": row, "col": col},
                )
                yield Move(position=StagePosition(x=x, y=y))
                got = yield Acquire(
                    settings=settings, detectors=(detector,), purpose="series"
                )
                key = yield StashFrame(prefix=key_prefix, frame=got[0])
                tiles.append((row, col, got[0]))
                grid.append(
                    {
                        "row": row,
                        "col": col,
                        "index": index,
                        "stage_x_m": x,
                        "stage_y_m": y,
                    }
                )
    except Stopped:
        # The archive is the driver's problem; the stage is this walk's.
        yield Move(position=origin)
        raise

    # The engine restore also returns the stage; do it explicitly regardless.
    yield Move(position=origin)
    return TileResult(
        rows=rows,
        cols=cols,
        step_m=step,
        field_of_view_m=fov,
        grid=grid,
        tiles=tiles,
        key=key,
    )


def montage_step(
    tiles: Sequence[tuple[int, int, Frame]],
    *,
    rows: int,
    cols: int,
    overlap: float,
    key_prefix: str,
) -> Plan[str]:
    """Stitch tiles into one map and archive it.

    ``observe=False`` is not the caller's decision to forget: a synthesized
    composite duplicates pixels already banked and carries a synthesized state
    label, so it is not a genuine (state, image) observation.
    """
    yield Mark(label="stitch and archive the map", index=1, total=1)
    frame = yield Compute(
        label="montage",
        fn=montage,
        args=(list(tiles),),
        kwargs={"rows": rows, "cols": cols, "overlap": overlap},
    )
    return (yield Stash(prefix=key_prefix, frames=[frame], archival=True, observe=False))


# -- beam patterning (DESIGN §3.12) ------------------------------------------


def expose(
    stream: Stream,
    *,
    label: str = "expose",
    blank_between: bool = True,
    reach: Reach | None = None,
) -> Plan[ExposeResult]:
    """Play a compiled pattern: park the probe at every stop, in order.

    The FIB's "run patterns", written once. Every stop is one :class:`Park`,
    relative to the run's baseline shift (so the stream's metres are the
    reference frame's metres), under the given :class:`Reach` — which the
    driver checks before each deflector write. ``blank_between`` is the
    FIB's "blank between patterns": the beam is blanked for the move to the
    first stop and unblanked only once the probe rests there, and blanked
    again before the release, so neither the flight path nor the resting
    point after the release is exposed. The blanker is put back the way the
    step found it, so a plan that images next images. Without it the probe
    is simply left as it was for the whole stream — cheaper by four blanker
    round trips per exposure, for a pattern whose stops are adjacent
    anyway.

    Two things this step does NOT decide: the reach (the caller derives it
    from the frame the pattern was authored on) and the total beam time (the
    recipe's exposure budget, enforced by the driver). Stopped mid-stream,
    the driver unparks the probe and the engine restores the blanker; the
    stops already visited stay visited, which is what dose means.
    """
    shifts = stream.as_shifts()
    total = len(shifts)
    if total == 0:
        return ExposeResult(kind=stream.kind, stops=0, passes=stream.passes, exposed_s=0.0, reach_m=0.0)
    was_blanked = False
    if blank_between:
        was_blanked = yield ReadBlanker()
        yield Blank(blanked=True)
        # A zero-dwell park moves the probe under the blanker: no dose in
        # flight, and the first real exposure starts from where it should.
        first, _ = shifts[0]
        yield Park(shift=first, dwell_s=0.0, reach=reach)
        yield Blank(blanked=False)
    exposed = 0.0
    for index, (shift, dwell) in enumerate(shifts):
        yield Mark(
            label=label,
            index=index + 1,
            total=total,
            fields={"x_m": shift.x, "y_m": shift.y, "dwell_s": dwell, "kind": stream.kind},
        )
        yield Park(shift=shift, dwell_s=dwell, reach=reach)
        exposed += dwell
    if blank_between:
        yield Blank(blanked=True)
    yield Unpark()
    if blank_between:
        yield Blank(blanked=was_blanked)
    return ExposeResult(
        kind=stream.kind,
        stops=total,
        passes=stream.passes,
        exposed_s=exposed,
        reach_m=stream.reach_m,
    )


# -- drift ------------------------------------------------------------------

#: The beam-shift pair as axes a plan EARNS rather than borrows. The engine
#: keeps ``keep_on_success & earned`` on the stop path, so a run stopped after
#: a drift correction was applied keeps the correction, and one stopped before
#: it keeps nothing (messages.Axis.keep_field routes the pair to "beam_shift").
BEAM_SHIFT_KEEP_AXES: tuple[Axis, Axis] = (
    Axis.control("beam_shift.x", restore="keep"),
    Axis.control("beam_shift.y", restore="keep"),
)
#: The lateral stage pair, likewise. z, a and b are not touched by a drift
#: correction and are therefore not claimed by one.
STAGE_KEEP_AXES: tuple[Axis, Axis] = (
    Axis.stage("x", restore="keep"),
    Axis.stage("y", restore="keep"),
)


def frame_time_s(frame: Frame) -> float:
    """When this frame was taken, on the instrument's own clock, in seconds.

    The twin's virtual clock where there is one (``extra["twin_time_s"]``,
    DESIGN §3.14) and the frame's ``acquired_at`` otherwise, which is what a
    column has. The distinction is not cosmetic: at ``time_scale = 0`` the
    wall clock says a 0.564 s frame took 2 ms, so a velocity fitted against
    ``acquired_at`` on the twin comes out 280 times too fast.

    The origin is arbitrary and differs between the two, which is why every
    caller here fits against differences.
    """
    virtual = frame.metadata.extra.get("twin_time_s")
    if virtual is not None:
        return float(virtual)
    return frame.metadata.acquired_at.timestamp()


@dataclass(frozen=True)
class DriftSeriesResult:
    """What a drift series measured, and what a correction needs to act on it."""

    fit: DriftFit
    #: Archival key of the streamed series.
    key: str
    #: The frame every shift was measured against.
    reference: Frame
    pixel_size_m: float
    #: The window actually used — derived from the reference frame's own
    #: ambiguity when the caller did not name one.
    search_radius_m: float | None
    period_s: float
    #: Last frame's time minus the reference's.
    elapsed_s: float
    #: Displacements from the reference, one per frame after it.
    shifts: tuple[ShiftEstimate, ...]
    #: The shortest translation the reference MAY repeat under
    #: (:func:`~autoacem.analysis.drift.lattice_ambiguity`, the wide reading),
    #: or None where it is not periodic at all.
    shortest_period_m: float | None
    #: Whether that translation is one the frame was MEASURED to repeat under
    #: rather than only one it might. Read off the first pair's estimate,
    #: which registers against this same reference frame and settles the
    #: question there; False on a series with no pairs and on a frame with no
    #: periodicity, where nothing was confirmed either way.
    lattice_confirmed: bool
    #: Which of ``"x"`` and ``"y"`` the fit can tell from zero at
    #: ``min_significance`` sigma — the axes a correction may be written on.
    #: Empty means the series measured nothing, which is what the blindness
    #: refusal answers; one entry means the other axis is noise and must be
    #: held at zero rather than written (:func:`correct_drift`).
    significant_axes: tuple[str, ...]


def _alias_guard(
    *,
    step_m: float,
    shortest_period_m: float | None,
    banded: bool,
    declared_m: float | None,
    alias_fraction: float,
    landmark_fraction: float,
    period_s: float,
) -> Plan[None]:
    """Refuse a cadence that outruns the window the series will be measured through.

    Two windows, one rule. On the lattice route that window is capped at half
    a lattice constant, so this is the `|v|·T < a/2` rule; on the
    landmark route a suppressing band has removed the comb and the window is
    ``landmark_radius_fraction`` of the same translation, which is wider by
    six times at the shipped numbers. A band therefore MOVES this rule rather
    than standing it down: the lattice stops being what caps the answer, and
    the window is still a hard clamp — a pair that outruns it is pinned at its
    edge with nothing objecting, which is the failure this whole rule exists
    to make impossible.

    The rule needs a ``v`` that the series has not measured yet, so what arms
    it before the dose is spent is the OPERATOR's prior — and
    ``expected_drift_m_per_s = 0.0`` therefore means "no prior declared" and
    no check at all, which is the honest reading of a number nobody has
    measured on this column. **A prior is an UPPER bound on the speed**: a
    prior above the truth refuses a cadence that would have been fine, and a
    prior below it admits one that aliases.

    The fitted velocity is checked again afterwards, and that second arm
    **cannot catch an alias**: a wrapped estimate is precise and wrong, so its
    own `|v|·T` passes. Measured, a clean lattice at a 100 us dwell returns
    54 pm/s and clears the bar that the truth (112 pm/s) fails. Nor can it
    catch an understated prior on its own — the wrapped fit comes back LOW,
    which is the same direction the prior was wrong in. What catches a prior
    the drift outran is the prior contradicting itself: ``drift_series``
    refuses after the fit when the fitted speed is ``min_significance`` sigma
    ABOVE the declared bound, because whatever the fit is worth, it is proof
    that the number which armed this check was too small. A prior the alias
    keeps the fit *under* is caught by nothing here, and the verification
    residual in ``recipes.measure_drift`` is a bound rather than a proof — so
    the honest statement is that an understated prior on a periodic field with
    no landmark is unbackstopped, and DESIGN §3.17 says so in those words.

    Neither arm clamps anything — the message names the fixes instead, because
    a silent clamp is exactly the measurement that put this rule here, and the
    three cases say different things: no band declared, a band that suppresses
    (the landmark window's own bar), and a band that was declared and
    suppresses nothing, which is on the lattice route with its own ratio
    named. ``banded`` means the caller's low-pass has been MEASURED to
    suppress the comb (``MIN_SUPPRESSING_COARSE_FACTOR``), not merely declared
    coarser than it: a band that leaves the first lattice order at 0.49 leaves
    an alias to wrap around, and taking it as suppression turned this refusal
    into a bypass its own message recommended.
    """
    shortest = shortest_period_m or 0.0
    fraction = landmark_fraction if banded else alias_fraction
    failed = shortest_period_m is not None and step_m > 0.0 and step_m >= fraction * shortest
    if banded:
        message = (
            f"cadence: the sample moves {step_m * 1e12:.0f} pm between frames "
            f"({period_s:.3f} s apart), wider than the window this band earns — "
            f"{float(landmark_fraction):g} x the {shortest * 1e12:.0f} pm translation the "
            f"field repeats under, {fraction * shortest * 1e12:.0f} pm. The band suppressed "
            "the comb, so nothing here wraps by a lattice vector; the window is still a "
            "hard clamp, and a pair that outruns it is pinned at its edge without saying "
            "so. "
            "Shorten the cadence (fewer pixels, a shorter dwell), or raise "
            "landmark_radius_fraction if the landmark really carries that far."
        )
    else:
        declared_clause = ""
        if declared_m is not None and shortest > 0.0:
            declared_clause = (
                f" The band declared here ({float(declared_m) * 1e12:.0f} pm) is "
                f"{float(declared_m) / shortest:.2f}x that translation and suppresses "
                f"nothing: the bar is {MIN_SUPPRESSING_COARSE_FACTOR:.3f}x, so this series "
                "is on the lattice route and not the landmark one."
            )
        message = (
            f"cadence: the sample moves {step_m * 1e12:.0f} pm between frames "
            f"({period_s:.3f} s apart) on a field that repeats every "
            f"{shortest * 1e12:.0f} pm, so every shift this series "
            "measures is defined only modulo the lattice — and a wrapped estimate "
            f"looks confident.{declared_clause} Shorten the cadence (fewer pixels, a "
            "shorter dwell) until the step is under half that, or register on an "
            "aperiodic landmark by declaring keep_coarser_than_m."
        )
    yield Guard(failed=failed, message=message)


def drift_series(
    *,
    settings: ScanSettings,
    detector: str,
    frames: int,
    keep_periods_m: tuple[float | None, float | None] | None,
    search_radius_m: float | None,
    prefix: str,
    model: str = "velocity",
    radius_fraction: float = 0.49,
    landmark_radius_fraction: float = 3.0,
    expected_drift_m_per_s: float = 0.0,
    alias_fraction: float = 0.5,
    prior_required: bool = False,
    min_significance: float = 3.0,
    dose_e_per_nm2: float = 0.0,
) -> Plan[DriftSeriesResult]:
    """Acquire ``frames`` frames where the column already is, and fit the drift.

    Registered PAIRWISE and accumulated, because the total outgrows any window
    a periodic field allows: at 100 pm/s and a 0.56 s period, sixteen frames
    walk 27 px where MoS2's lattice caps the window at 5. That is also why the
    fit is told ``errors="accumulated"``: an error made in one pair is carried
    to the end of the chain, so the points are a random walk rather than
    independent draws, and the plain reading of the sigma is four times too
    small on them (0.145 coverage against a nominal 0.683, 0.670 declared).
    The velocity is the same line either way; only the error bar means
    anything more once it is declared.

    ``search_radius_m = None`` means "let the reference frame decide": the
    window becomes ``radius_fraction`` of the shortest translation the frame's
    own FFT reports it MIGHT repeat under (:func:`lattice_ambiguity`, not
    :func:`lattice_periods` — a lattice that is merely present aliases just as
    thoroughly as a confirmed one, and it is the wide reading the estimator
    refuses against). That is the only honest source for the window: at a
    100 us dwell the measured translation is 2.7 % shorter than the nominal
    lattice constant, and a window computed from the nominal one is refused by
    arithmetic luck.

    ``keep_periods_m`` opens the OTHER route, and it is one route rather than
    two half-measures. A declared low-pass counts as a landmark route only
    when it genuinely suppresses the comb — the estimator's own bar,
    ``MIN_SUPPRESSING_COARSE_FACTOR`` (1.794x the shortest translation),
    imported rather than restated — and when it does, the window widens to
    ``landmark_radius_fraction`` of that translation, because a window still
    capped at half a lattice constant is not registering on a landmark, it is
    registering on the lattice with the landmark's name on it. Both halves are
    needed and neither alone works, and both halves are measured against a
    truth of (+100, -50) pm/s: on clean MoS2 at a 100 us dwell a band 1.20x
    the lattice lifted the refusal while suppressing nothing and returned
    (-53, -17); on the contaminated fixture row 5's genuinely suppressing 2.0x
    band (2.05x, measured), through a window left at 0.49 a, returned
    +65 pm/s where the same band through three lattice constants returns
    (+96.1 +- 1.1, -49.7 +- 0.6) — row 5 of DESIGN §3.17, and the window it
    was measured through.

    That decision is made ONCE, on the reconnaissance reference, and carried
    through the series: the band is the caller's and the lattice is the
    sample's, and neither changes between frame two and frame sixteen. What
    does change is the MEASURED translation — 2.7 % with the dwell — so a
    band declared just above the bar has no margin for that, and
    :func:`estimate_shift` will refuse a pair whose own reference reads a few
    per cent longer. That per-pair refusal stays exactly as designed: it is
    the estimator answering for the pair in front of it, it lands before any
    correction, and it leaves the column where the run found it. It is not a
    second opinion on the route, and the route is not re-decided here. The
    guidance that follows from it is to declare the band with margin — row 5's
    2.05x has 14 %, 1.80x has 0.3 %.

    ``prior_required`` says the caller intends to ACT on the answer, and it
    buys three refusals rather than one.

    The first is at the reconnaissance: a periodic reference with no
    ``expected_drift_m_per_s`` and no suppressing band is refused there,
    because nothing in the series can police its own cadence and a wrapped
    shift acted on moves the field a whole lattice constant the wrong way.

    The second is after the fit, and it is the declared prior caught
    contradicting itself: a fitted speed ``min_significance`` sigma above the
    UPPER BOUND the operator declared says that bound was too small, and it is
    the bound that armed the cadence check this series ran under. Measured, a
    20 pm/s prior against a 112 pm/s truth on clean MoS2 at 100 us clears both
    cadence arms (41 pm and 114 pm against a 154 pm bar) and fits 56 +- 2 pm/s
    — fifteen sigma over its own bound — where before this refusal the run
    applied 1820 pm of correction in the wrong direction. It costs the whole
    series, because a fitted speed does not exist until the dose is spent, and
    it is not a backstop for every understated prior: one the alias keeps the
    fit *under* passes here too, which :func:`_alias_guard` says in full.

    The third is after the fit as well, and it exists because the first one's escape
    hatch is not the same size as the hole it covers: a band proves the comb
    is SUPPRESSED, never that a landmark survived the suppression. Measured on
    clean MoS2 at a 100 us dwell — a field whose only structure IS the comb —
    a band at 1.85x the frame's own measured translation, with no prior,
    fitted (+16.5 +- 33.3, +1.2 +- 37.3) pm/s against a truth of (+100, -50)
    and applied 117 pm of correction on a sigma forty times its own velocity,
    with nothing anywhere refusing. So a correction also requires a fit that
    can tell its drift from zero: ``min_significance`` sigma, three by
    default, and the rule is per COMPONENT. ``significant_axes`` names the
    components that clear it and is what a correction may be written on; a
    component that does not is **held at exactly zero** rather than written,
    and :func:`correct_drift` reports it in ``held_axes`` with the
    significance it fell short at, because "the sample did not move that way"
    and "we could not tell" are different statements about a column. The
    refusal is the case where NO component clears the bar, and it is
    expensive for the same reason as the second: a sigma does not exist until
    the fit does, so it costs the whole series' dose where the reconnaissance
    refusals cost two frames.

    Measuring under either condition stays permitted — reporting a number a
    reader can weigh against the sigma and the ambiguity printed beside it is
    not the same act as applying it.
    """
    yield Mark(label="drift series", index=0, total=frames)
    images: list[Frame] = []
    times: list[float] = []
    radius = search_radius_m
    shortest_period_m: float | None = None
    period_s = 0.0
    # Set at index 1 with the rest of the reconnaissance; initialised here so
    # the post-fit guard below reads a value even on a path that never got
    # there. `frames` is bounded below by 4 on every caller, so it always does.
    banded = False
    #: The low-pass the caller declared, carried out of the reconnaissance so
    #: the post-fit arm can name it too. None means no band was declared.
    declared_band_m: float | None = None
    key = ""
    for index in range(frames):
        acquired = yield Acquire(settings=settings, detectors=(detector,), purpose="series")
        frame = acquired[0]
        key = yield StashFrame(prefix=prefix, frame=frame)
        images.append(frame)
        times.append(frame_time_s(frame))
        yield Mark(
            label="drift frame",
            index=index + 1,
            total=frames,
            fields={"elapsed_s": times[-1] - times[0]},
        )
        if index == 1:
            # The reconnaissance: two frames is enough to know the cadence and
            # what the field repeats under, and it is the last moment at which
            # refusing costs two frames of dose instead of all of them.
            periods = yield Compute(
                label="lattice ambiguity",
                fn=lattice_ambiguity,
                args=(images[0].data, images[0].metadata.pixel_size_m),
            )
            declared = None if keep_periods_m is None else keep_periods_m[0]
            declared_band_m = None if declared is None else float(declared)
            if periods:
                shortest_period_m = min(float(np.hypot(*period)) for period in periods)
                # The ratio, computed exactly as `estimate_shift` computes it,
                # so the two cannot disagree about whether this band is a
                # landmark route: a band merely COARSER than the lattice
                # suppresses nothing (1.20x still passes 0.49 of the first
                # order) and used to lift the alias refusal for free.
                banded = (
                    declared is not None
                    and float(declared) / shortest_period_m >= MIN_SUPPRESSING_COARSE_FACTOR
                )
                if radius is None:
                    # A suppressed comb is no longer what caps the window, and
                    # the landmark the band leaves needs room for the walk.
                    fraction = landmark_radius_fraction if banded else radius_fraction
                    radius = fraction * shortest_period_m
            period_s = times[1] - times[0]
            yield from _alias_guard(
                step_m=max(float(expected_drift_m_per_s), 0.0) * period_s,
                shortest_period_m=shortest_period_m,
                banded=banded,
                declared_m=declared,
                alias_fraction=alias_fraction,
                landmark_fraction=landmark_radius_fraction,
                period_s=period_s,
            )
            # And the refusal the alias guard cannot make for a caller who
            # declared no prior at all: with no v there is no `|v|.T` to check,
            # so a plan that will ACT on this answer is stopped here instead.
            yield Guard(
                failed=(
                    prior_required
                    and shortest_period_m is not None
                    and not banded
                    and float(expected_drift_m_per_s) <= 0.0
                ),
                message=(
                    "a correction on a periodic field needs an expected drift or a "
                    "landmark: this reference repeats every "
                    f"{(shortest_period_m or 0.0) * 1e12:.0f} pm, and with no "
                    "expected_drift_m_per_s nothing checks the cadence before the dose is "
                    "spent — a shift wrapped by one lattice vector is precise, confident "
                    "and wrong, and correcting on it walks the field a whole lattice "
                    "constant the wrong way. Measure first (correct='none' needs no "
                    "prior), or declare expected_drift_m_per_s, or register on an "
                    "aperiodic landmark by declaring keep_coarser_than_m coarser than "
                    f"{(shortest_period_m or 0.0) * MIN_SUPPRESSING_COARSE_FACTOR * 1e12:.0f}"
                    " pm."
                ),
            )
    pixel_size_m = float(images[0].metadata.pixel_size_m)
    if images[0].metadata.extra.get("dry_run"):
        # An outline previews the SHAPE of a run, and a dry run's frames are
        # zeros (driver._synthetic_frames) spaced by the wall clock. There is
        # nothing in them to register — the estimator refuses a correlation
        # with no peak, and rightly — and a velocity fitted to microsecond
        # spacing would be micrometres per second, which would let the machine's
        # speed decide correct_drift's Shift-versus-Move branch. A zeroed fit
        # previews the deflector branch, identically on every run.
        return DriftSeriesResult(
            fit=DriftFit(
                vx_m_per_s=0.0,
                vy_m_per_s=0.0,
                vx_sigma_m_per_s=0.0,
                vy_sigma_m_per_s=0.0,
                settle_amplitude_m=None,
                settle_time_s=None,
                residual_m=0.0,
                # The points a real fit would put to least squares: the
                # reference frame plus one per pair after it, which is one per
                # frame acquired.
                frames=frames,
                span_s=0.0,
                dose_e_per_nm2=dose_e_per_nm2,
            ),
            key=key,
            reference=images[0],
            pixel_size_m=pixel_size_m,
            search_radius_m=radius,
            period_s=0.0,
            elapsed_s=0.0,
            shifts=(),
            shortest_period_m=shortest_period_m,
            lattice_confirmed=False,
            # Both axes, deliberately and not by arithmetic: a zeroed fit is
            # not a measurement, and the preview's shape must not turn on
            # whether `0 >= 3 * 0`. The outline previews the whole correction.
            significant_axes=("x", "y"),
        )
    pairs: list[ShiftEstimate] = []
    for index in range(1, frames):
        estimate = yield Compute(
            label="pair shift",
            fn=estimate_shift,
            args=(images[index - 1].data, images[index].data, pixel_size_m),
            kwargs={"search_radius_m": radius, "keep_periods_m": keep_periods_m},
        )
        pairs.append(estimate)
    walked = yield Compute(label="accumulate", fn=accumulate, args=(tuple(pairs),))
    # The reference frame goes into the fit as the point it is: zero
    # displacement at its own time, exactly rather than by assumption
    # (`_solved`'s docstring names this as the way to get the interval back).
    # `errors="accumulated"` differences the design, so leaving it out spends
    # the first of the fifteen intervals this series paid for. Measured on
    # row 3's fixture, putting it back moved the fit from
    # (+105.5 +- 6.10, -47.0 +- 4.97) to (+103.6 +- 5.99, -48.0 +- 4.75) pm/s
    # against a truth of (+100, -50) — 1.9 and 1.0 pm/s closer on the two
    # axes, with a tighter sigma, for no dose — and it is why `fit.span_s`
    # used to come back one frame period shorter than the series' own.
    # Only the displacement and the time are read here; the rest of the value
    # is the first pair's, because the ambiguity a chain carries is the
    # reference frame's own.
    reference_point = ShiftEstimate(
        dx_m=0.0,
        dy_m=0.0,
        confidence=float("inf"),
        ambiguity_m=pairs[0].ambiguity_m,
        search_radius_m=None,
        lattice_confirmed=pairs[0].lattice_confirmed,
    )
    fit = yield Compute(
        label="fit drift",
        fn=fit_drift,
        args=((reference_point, *walked), [t - times[0] for t in times]),
        # "accumulated" is not a refinement of the sigma, it is the only
        # reading of it that is calibrated on a chain: see the docstring.
        kwargs={"model": model, "dose_e_per_nm2": dose_e_per_nm2, "errors": "accumulated"},
    )
    speed = float(np.hypot(fit.vx_m_per_s, fit.vy_m_per_s))
    yield from _alias_guard(
        step_m=speed * period_s,
        shortest_period_m=shortest_period_m,
        banded=banded,
        declared_m=declared_band_m,
        alias_fraction=alias_fraction,
        landmark_fraction=landmark_radius_fraction,
        period_s=period_s,
    )
    # The prior, caught contradicting itself. `expected_drift_m_per_s` is an
    # UPPER bound on the speed and it is what armed the check above before the
    # dose was spent; a fit that comes back `min_significance` sigma ABOVE it
    # says that bound was wrong, whatever the fit itself is worth — and on a
    # periodic field a bound that was too low is exactly what admits a cadence
    # whose pairs wrap. Measured: a 20 pm/s prior against a 112 pm/s truth on
    # clean MoS2 at 100 us passes both arms above (41 pm and 114 pm against a
    # 154 pm bar) and applied 1820 pm of correction the wrong way. The arm
    # cannot catch a prior the alias keeps the fit UNDER, and nothing else
    # can either; that limit is stated in `_alias_guard` and DESIGN §3.17
    # rather than papered over. Costs the whole series, like the blindness
    # refusal below and for the same reason: the fit does not exist until the
    # dose is spent.
    prior_m_per_s = max(float(expected_drift_m_per_s), 0.0)
    speed_sigma = float(np.hypot(fit.vx_sigma_m_per_s, fit.vy_sigma_m_per_s))
    yield Guard(
        failed=(
            prior_required
            and prior_m_per_s > 0.0
            and shortest_period_m is not None
            and not banded
            and speed > prior_m_per_s + float(min_significance) * speed_sigma
        ),
        message=(
            "the drift outran the prior that armed this series: expected_drift_m_per_s "
            f"declares an upper bound of {prior_m_per_s * 1e12:.0f} pm/s on this column and "
            f"the fit came back {speed * 1e12:.0f} +- {speed_sigma * 1e12:.0f} pm/s. The "
            "cadence check before the dose was spent used the bound, so on a field that "
            f"repeats every {(shortest_period_m or 0.0) * 1e12:.0f} pm this series may have "
            "been registered modulo the lattice — a wrapped estimate is precise, confident "
            "and wrong, and it fits SLOWER than the truth, so the fitted number is not a "
            "measurement of how far the bound was out. Nothing was applied. Measure first "
            "(correct='none' needs no prior), declare expected_drift_m_per_s at or above "
            "what the column actually does, or register on an aperiodic landmark by "
            "declaring keep_coarser_than_m."
        ),
    )
    # The blindness refusal. A declared band stands the cadence rules down —
    # a suppressed comb has no lattice vector to wrap around — but it says
    # nothing about whether anything was LEFT to register on, and the two
    # failures are indistinguishable from inside the series. Both are visible
    # in the sigma, and that is the one number that answers here.
    # Per COMPONENT, because a correction is two independent numbers and the
    # gate is about each of them. `significant_axes` is what a correction may
    # be written on; empty is the whole-fit refusal below.
    significant_axes = tuple(
        name
        for name, value, sigma in (
            ("x", fit.vx_m_per_s, fit.vx_sigma_m_per_s),
            ("y", fit.vy_m_per_s, fit.vy_sigma_m_per_s),
        )
        if abs(value) >= min_significance * sigma
    )
    yield Guard(
        failed=prior_required and not significant_axes,
        message=(
            "a correction needs a drift the fit can tell from zero: this series fitted "
            f"({fit.vx_m_per_s * 1e12:+.1f} +- {fit.vx_sigma_m_per_s * 1e12:.1f}, "
            f"{fit.vy_m_per_s * 1e12:+.1f} +- {fit.vy_sigma_m_per_s * 1e12:.1f}) pm/s and "
            f"neither axis reaches {float(min_significance):g} sigma. Two readings, and "
            "the series cannot tell them apart: the sample is drifting slower than this "
            "cadence resolves, in which case there is nothing to take out — or the frames "
            "carry no landmark to register on, which is what a declared band leaves behind "
            "when it suppresses the only structure in the field. Nothing was applied. "
            "Measure first (correct='none' reports the velocity and its sigma side by "
            "side), and correct once the number means something."
        ),
    )
    return DriftSeriesResult(
        fit=fit,
        key=key,
        reference=images[0],
        pixel_size_m=pixel_size_m,
        search_radius_m=radius,
        period_s=period_s,
        elapsed_s=times[-1] - times[0],
        shifts=tuple(walked),
        shortest_period_m=shortest_period_m,
        lattice_confirmed=bool(pairs) and pairs[0].lattice_confirmed,
        significant_axes=significant_axes,
    )


def _flyback_the_clock_implies(
    *,
    overhead_s: float,
    rows: int,
    line_period_s: float,
    declared: bool,
    max_acquire_overhead_s: float,
) -> Plan[None]:
    """Refuse a declared flyback the instrument's own clock contradicts.

    A declared-but-WRONG flyback is the one error in this family that nothing
    downstream can see. The velocity comes out scaled by
    ``T_true / T_declared`` and the correction is right anyway — the horizon
    is wrong by the same factor, so ``v * t`` is invariant — which means the
    residual gate cannot see it and neither can the witness: measured on a
    1 ms column, declaring the flyback right gives a 4.77 pm fit residual and
    65.3 pm of witness residual, and declaring it zero gives 4.75 pm and
    59.9 pm, with the reported velocity 12.8 sigma wrong. The number that
    leaves the run is the only thing that is wrong, and it is the number a
    reader trusts.

    The pair can check it for nothing. ``elapsed - rows * T_declared`` is the
    per-acquisition overhead PLUS ``rows`` times whatever the declared flyback
    is short by, and those two cannot be separated from same-sized frames (the
    flyback cancels between any two such intervals, which is the same reason
    the pair's velocity barely notices it). So what the clock can say is that
    one of them is too large, and ``max_acquire_overhead_s`` is where the
    caller draws that line. Measured on the twin at 512 rows with a real 1 ms
    flyback: 0.4000 s of implied overhead with the flyback declared right —
    the twin's own ``acquire_overhead_s`` — and 0.9120 s with it declared
    zero, which is ``0.4 + 512 x 1 ms`` to the microsecond.

    It runs ONLY on a declared flyback. An undeclared one makes no claim for
    the clock to contradict, and refusing there would close the dwell pair on
    exactly the columns it exists for.

    Its sensitivity is the MARGIN over the column's own overhead, spread
    across the rows -- ``(max_acquire_overhead_s - the column's own overhead)
    / rows`` -- and it says so rather than implying more, because
    ``max_acquire_overhead_s / rows`` would claim three times the resolution
    this actually has. On the twin, whose overhead is 0.4 s, the shipped 0.6 s
    bar catches a flyback under-declared by 0.39 ms on a 512-row frame and by
    1.56 ms on a 128-row one; a column whose real overhead sits near the bar
    catches almost nothing, and a short frame checks its own clock loosely.
    That is the same direction as everything else here — the frame routes want
    long frames — and it is why this is a bound on the overhead rather than a
    measurement of the flyback: the two cannot be separated from same-sized
    frames at all. Two frames of DIFFERENT sizes do separate them, which is
    how the flyback is measured (DESIGN §3.17.1);
    this check is what polices one that has already been declared.
    """
    over = declared and overhead_s > max_acquire_overhead_s
    # What the clock says the declaration is short by, if the overhead is
    # inside its bar: the rest of the gap has nowhere else to be.
    short_s = max(0.0, overhead_s - max_acquire_overhead_s) / float(rows)
    yield Guard(
        failed=over,
        message=(
            "the instrument's clock does not agree with the declared flyback: this pair's "
            f"second frame started {overhead_s:.3f} s after the first frame's declared scan "
            f"time was up, against the {max_acquire_overhead_s:.3f} s of per-acquisition "
            "overhead this column allows (max_acquire_overhead_s). Both cannot be true. If "
            f"the overhead is within its bar, the {rows} lines of this frame are each at "
            f"least {short_s * 1e6:.0f} us longer than the declared line period of "
            f"{line_period_s * 1e3:.3f} ms accounts for -- a flyback short by that much, "
            "which is the one error in this route nothing downstream can see: the velocity "
            "comes out scaled by T_true / T_declared and the correction is right anyway, so "
            "the residual and the witness both look normal while the reported number is 12.8 "
            "sigma wrong. Nothing was applied. Re-time the flyback (two dwell_pair runs at "
            "two column counts, differencing the acquisition gap each reports -- NOT their "
            "fitted speeds, which a consistently ignored flyback cancels out of exactly), "
            "or raise max_acquire_overhead_s if this column "
            "really is that slow between frames."
        ),
    )


@dataclass(frozen=True)
class FrameDriftResult:
    """What one frame — or a dwell pair — measured, shaped like a series' result.

    Deliberately the same field names as :class:`DriftSeriesResult` for
    everything the correction and the witness read, so
    ``recipes.measure_drift`` has one tail for three routes rather than three
    tails for one recipe.
    """

    fit: DriftFit
    #: ``None`` only on the driver's dry-run path, where there is no picture
    #: to estimate from; every other route carries the estimate that made the
    #: fit, so a summary can report the bias floor and the reference beside it.
    estimate: FrameDriftEstimate | None
    key: str
    reference: Frame
    pixel_size_m: float
    search_radius_m: float | None
    period_s: float
    elapsed_s: float
    shortest_period_m: float | None
    lattice_confirmed: bool
    significant_axes: tuple[str, ...]
    method: str


def frame_drift(
    *,
    first: Frame,
    first_key: str,
    settings: ScanSettings,
    detector: str,
    prefix: str,
    calibration: ScanCalibration,
    orders: Sequence[tuple[float, float]] | None,
    line_period_s: float,
    pair_dwell_time_s: float | None,
    fit_settle: bool = False,
    refuse_when_blind: bool = False,
    flyback_declared: bool = False,
    # The frame routes' own bars come from the one table rather than being
    # mirrored here; `min_significance` and `radius_fraction` do not, because
    # they mirror `drift_series`' own defaults and the two steps must not
    # answer a caller differently.
    max_acquire_overhead_s: float = DRIFT_DEFAULTS.max_acquire_overhead_s,
    min_significance: float = 3.0,
    residual_max_rad: float = DRIFT_DEFAULTS.frame_residual_max_rad,
    max_field_mismatch: float = DRIFT_DEFAULTS.max_field_mismatch,
    min_period_ratio: float = DRIFT_DEFAULTS.min_dwell_pair_ratio,
    radius_fraction: float = 0.49,
    dose_e_per_nm2: float = 0.0,
) -> Plan[FrameDriftResult]:
    """Measure the drift from the frame already in hand, or from it and a faster one.

    ``first`` is acquired and stashed by the caller, because the same frame is
    the reconnaissance ``lattice_periods`` was asked about and the long-dwell
    frame the estimate is made on: acquiring it twice would be a frame of dose
    for nothing.

    ``pair_dwell_time_s`` is the dwell of the second frame, and ``None`` is the
    single-frame route. The pair needs nothing declared and is what earns a
    reference; the single frame needs ``orders`` and a calibration sigma, and
    :func:`~autoacem.analysis.drift.drift_from_frame` refuses without either.

    The significance gate is :func:`drift_series`' own, per component and for
    the same reason: ``significant_axes`` names what a correction may be
    written on and an axis outside it is held at exactly zero. The sigma it
    gates on is the fit's statistical error and the calibration's bias floor
    **in quadrature**, because a component smaller than the bias its own scan
    could be putting there is not a measurement of the sample — and the floor
    is read off the estimate rather than recomputed, since
    :func:`~autoacem.analysis.drift.drift_from_dwell_pair` has already put the
    extrapolation's leverage on it.

    ``flyback_declared`` says the caller's line period contains a flyback
    somebody measured, and it is what turns the pair's own clock into a CHECK
    on that measurement — at no extra dose, because the two frames' start
    times are already in hand. See :func:`_flyback_the_clock_implies`. Nothing
    checks a single frame's line period, because one frame is one clock
    reading: the pair is where a declared flyback is verified, and a reference
    earned by a pair on this column has therefore been through it.

    ``refuse_when_blind`` is ``drift_series``' ``prior_required`` under the
    name that fits here: there is no prior to require on this route — nothing
    it reads can wrap by a lattice vector — but a caller that will ACT on the
    answer still gets the blindness refusal, and one that only measures gets
    the number with its sigma beside it. Measured on a column that is not
    drifting at 128 px / 10 us, four pairs read 0.00 to 1.44 sigma.
    """
    total = 1 if pair_dwell_time_s is None else 2
    yield Mark(label="drift from one frame", index=1, total=total)
    frames = [first]
    keys = [first_key]
    if pair_dwell_time_s is not None:
        faster = ScanSettings(
            size_px=settings.size_px,
            dwell_time_s=float(pair_dwell_time_s),
            region=settings.region,
        )
        acquired = yield Acquire(settings=faster, detectors=(detector,), purpose="series")
        frames.append(acquired[0])
        keys.append((yield StashFrame(prefix=prefix, frame=acquired[0])))
        yield Mark(label="drift from one frame", index=2, total=2)
    pixel_size_m = float(first.metadata.pixel_size_m)
    rows = int(first.data.shape[0])
    span_s = float(rows - 1) * float(line_period_s)
    if first.metadata.extra.get("dry_run"):
        # An outline previews the SHAPE of a run and a dry run's frames are
        # zeros: there is no lattice in them to confirm and no phase to fit.
        # The same zeroed fit `drift_series` returns, for the same reason.
        return FrameDriftResult(
            fit=DriftFit(0.0, 0.0, 0.0, 0.0, None, None, 0.0, total, 0.0, dose_e_per_nm2),
            estimate=None,
            key=keys[-1],
            reference=first,
            pixel_size_m=pixel_size_m,
            search_radius_m=None,
            period_s=0.0,
            elapsed_s=0.0,
            shortest_period_m=None,
            lattice_confirmed=False,
            # Both axes, deliberately and not by arithmetic: the preview's
            # shape must not turn on whether `0 >= 3 * 0`.
            significant_axes=("x", "y"),
            method="dwell_pair" if pair_dwell_time_s is not None else "single_frame",
        )
    # The correction's horizon, and it is not the frame's span. The estimate's
    # origin is row 0 of the FIRST frame and the witness registers whole frames
    # against it, so what the caller has to extrapolate over is the time from
    # this frame's start to the witness's — the acquisitions in between,
    # overhead included. Measured end to end on the twin at 512 px / 16 us:
    # horizon 6.043 s, a 674 pm correction, and 8.6 pm of residual through
    # that frame's own 144.3 pm window (154.4 pm is the 128 px cadence's).
    duration_s = float(rows) * float(line_period_s)
    if pair_dwell_time_s is None:
        estimate = yield Compute(
            label="drift from frame",
            fn=drift_from_frame,
            args=(first.data, pixel_size_m, float(line_period_s)),
            kwargs={
                "calibration": calibration,
                "orders": orders,
                "fit_settle": fit_settle,
                "residual_max_rad": residual_max_rad,
            },
        )
        # No second frame to measure the acquire overhead from, so the horizon
        # is this frame's own duration and the correction lands one overhead
        # short — measured 44.6 pm at the headline cadence (0.4 s of overhead
        # at 111.6 pm/s), against that frame's 144.3 pm window.
        elapsed_s = 0.0
        period_s = duration_s
    else:
        # The flyback is a property of the line and not of the dwell, so it
        # carries across to the faster frame unchanged.
        second_period_s = float(pair_dwell_time_s) * settings.size_px + (
            float(line_period_s) - settings.dwell_time_s * settings.size_px
        )
        estimate = yield Compute(
            label="drift from dwell pair",
            fn=drift_from_dwell_pair,
            args=(
                frames[0].data,
                frames[1].data,
                pixel_size_m,
                float(line_period_s),
                second_period_s,
            ),
            kwargs={
                "orders": orders,
                "fit_settle": fit_settle,
                "residual_max_rad": residual_max_rad,
                "max_field_mismatch": max_field_mismatch,
                "min_period_ratio": min_period_ratio,
            },
        )
        elapsed_s = frame_time_s(frames[1]) - frame_time_s(frames[0])
        # The overhead the twin (and a column) charges per acquisition, MEASURED
        # from the pair rather than assumed: the gap between the two starts,
        # less the first frame's own scan time. It is also the only free check
        # anything here has on the declared flyback, so it is spent on one
        # before it is used as a horizon.
        overhead_s = max(0.0, elapsed_s - duration_s)
        yield from _flyback_the_clock_implies(
            overhead_s=overhead_s,
            rows=rows,
            line_period_s=float(line_period_s),
            declared=flyback_declared,
            max_acquire_overhead_s=float(max_acquire_overhead_s),
        )
        period_s = float(rows) * second_period_s + overhead_s
    periods = yield Compute(
        label="lattice ambiguity",
        fn=lattice_ambiguity,
        args=(first.data, pixel_size_m),
    )
    shortest_period_m = min(float(np.hypot(*period)) for period in periods) if periods else None
    search_radius_m = None if shortest_period_m is None else radius_fraction * shortest_period_m
    # The bias floor rides WITH the sigma into the gate: a component smaller
    # than what the declared scan could be putting there is not a measurement.
    floor = float(estimate.bias_floor_m_per_s)
    sigma = tuple(float(np.hypot(s, floor)) for s in estimate.sigma_m_per_s)
    shortest_g = min(float(np.hypot(*g)) for g in estimate.reference_orders_inv_m)
    fit = DriftFit(
        vx_m_per_s=estimate.velocity_m_per_s[0],
        vy_m_per_s=estimate.velocity_m_per_s[1],
        vx_sigma_m_per_s=sigma[0],
        vy_sigma_m_per_s=sigma[1],
        settle_amplitude_m=None if estimate.settle is None else estimate.settle[0],
        settle_time_s=None if estimate.settle is None else estimate.settle[1],
        # The phase residual as a displacement: a radian of phase on the
        # shortest reflection is 1 / (2 pi |g|) of a metre.
        residual_m=float(estimate.residual_rms_rad / (2.0 * np.pi * shortest_g)),
        frames=estimate.frames,
        span_s=span_s,
        dose_e_per_nm2=dose_e_per_nm2,
    )
    significant_axes = tuple(
        name
        for name, value, one_sigma in (
            ("x", fit.vx_m_per_s, fit.vx_sigma_m_per_s),
            ("y", fit.vy_m_per_s, fit.vy_sigma_m_per_s),
        )
        if abs(value) >= min_significance * one_sigma
    )
    yield Guard(
        failed=refuse_when_blind and not significant_axes,
        message=(
            "a correction needs a drift the fit can tell from zero, and this frame "
            "cannot tell its drift from zero: it fitted "
            f"({fit.vx_m_per_s * 1e12:+.1f} +- {fit.vx_sigma_m_per_s * 1e12:.1f}, "
            f"{fit.vy_m_per_s * 1e12:+.1f} +- {fit.vy_sigma_m_per_s * 1e12:.1f}) pm/s and "
            f"neither axis reaches {float(min_significance):g} sigma over a line period of "
            f"{float(line_period_s) * 1e3:.3f} ms — sigma here being the fit's own error "
            f"and the calibration's {floor * 1e12:.1f} pm/s bias floor in quadrature. The "
            "phase slope this route reads scales with the line period, so a frame that is "
            "small or fast carries almost none of it: at 128 px and 10 us the dwell pair "
            "measures (13, 27) pm/s of sigma where the sixteen-frame series measures "
            "(6.0, 4.8) on the same column. Scan more pixels or dwell longer, or measure "
            "with method='two_frame', which is what a short cadence is for. Nothing was "
            "applied."
        ),
    )
    return FrameDriftResult(
        fit=fit,
        estimate=estimate,
        key=keys[-1],
        reference=first,
        pixel_size_m=pixel_size_m,
        search_radius_m=search_radius_m,
        period_s=period_s,
        elapsed_s=elapsed_s,
        shortest_period_m=shortest_period_m,
        lattice_confirmed=bool(periods) and estimate.lattice_confirmed,
        significant_axes=significant_axes,
        method="dwell_pair" if pair_dwell_time_s is not None else "single_frame",
    )


def correct_drift(
    fit: DriftFit,
    *,
    elapsed_s: float,
    reach: Reach,
    stage_threshold_m: float,
    apply_axes: tuple[str, ...] = ("x", "y"),
) -> Plan[dict[str, Any]]:
    """Take the measured drift out: the deflectors first, the stage past a threshold.

    The correction carries the SAME sign as the measured displacement, which
    is measured and not assumed: the twin adds the beam shift and the stage
    through one render origin, and a sample drifting by +d walks the picture
    by +d.

    ``apply_axes`` names the components worth writing, and one that is left
    out is written as ZERO rather than dropped from the vector — the
    correction still goes out, just without that axis in it. Which axes those
    are is :func:`drift_series`' ``significant_axes``; the rest come back in
    ``held_axes`` with the significance each fell short at, so an operator
    reading the result can tell a still axis from a blind one.

    **Why three sigma, when the arithmetic says one.** Applying
    ``v * elapsed_s`` instead of nothing changes an axis's expected squared
    residual from ``(v_true * T)^2`` to ``(sigma * T)^2``, so the break-even is
    ``|v_true| = sigma`` and on a drift that is real a looser gate wins.
    Measured against a truth of (+100, +8) pm/s over a 9.02 s horizon, y fits
    +8.05 +- 3.22 pm/s — 2.50 sigma — so three sigma HOLDS it and leaves
    93.66 pm of residual, where one sigma writes +72.7 pm against a +72.2 pm
    walk and leaves 64.96 pm. Three sigma is the shipped choice anyway, and it
    is conservative on purpose: the same threshold arms
    :func:`drift_series`' blindness refusal, and at one sigma a fit with no
    drift in it at all passes about a third of the time (0.317 for a gaussian,
    against 0.0027 at three), which puts a noise draw of size ``sigma * T`` on
    the column and calls it a correction. Measured on the (+100, 0) pm/s
    fixture that draw is -52.0 pm on an axis whose truth is zero — larger than
    the run's whole residual either way, 43.6 pm with it and 23.1 pm without.
    Nothing bounds the size of that mistake but the ``Reach``, which is a
    vector bound 20 nm wide. ``min_significance`` is a ``DriftMeasureConfig``
    field rather than a constant, so a site that has measured its own trade can
    move it — down to 1.0, and no further.

    ``elapsed_s`` is the caller's EXTRAPOLATION window, not a measurement:
    what is applied is ``v * elapsed_s`` for the velocity the series fitted,
    so a caller that wants the field where the NEXT frame will find it passes
    the series' span plus one frame period. Nothing here re-measures, and a
    velocity fitted over a span is only a velocity over that span — a window
    much longer than it is a guess wearing the fit's error bar.

    ``stage_threshold_m`` is the whole of the auto/beam/stage choice, so the
    caller needs no mode flag here: ``0.0`` sends everything to the stage,
    ``inf`` keeps everything on the deflectors, and anything between means
    "shift while it stays small, hand it over when it does not". The
    ``Reach`` bounds BOTH branches — the driver checks it before the
    deflectors move, and the guard below before the stage does, which the
    driver cannot do for a relative move — and a ``Reach`` with no
    ``max_radius_m`` is REFUSED rather than treated as no limit: this is a
    public step, and an unbounded relative ``Move`` is the one thing nothing
    downstream can check.

    The stage branch commands stage x and y from a displacement measured in
    the IMAGE frame. Until the column's scan-to-stage rotation is measured,
    that branch assumes image-aligned stage axes and is wrong by that angle:
    at 16° that is 28 % of the correction, put in at right angles to where it
    was wanted. The deflector branch is not affected: the scan origin
    and the beam shift are the same frame by construction.

    **Exactly one** ``Shift`` per correction, and one ``Earn`` for it, and
    that is a contract rather than an implementation detail. The engine's stop
    path reads the beam shift LIVE for the ``beam_shift`` keep field — a pair
    cannot round-trip through ``earned_values``, which is ``dict[str, float]``
    — so keeping it is only safe while the plan that earns it has written one
    decided correction and never a search candidate. A plan that wrote
    candidates here would have a stopped run keep the last one. ``relative=True``
    offsets from the run's baseline rather than from the live shift for the
    same reason: a second call would REPLACE the first correction rather than
    add to it, so a recipe chasing drift over a long run re-measures and
    issues one correction, which is also what keeps the ``Reach`` meaning the
    same thing every time.
    """
    applied_axes = tuple(name for name in ("x", "y") if name in apply_axes)
    # Why each held axis was held, in the one number that decided it. A held
    # axis always has a sigma above zero — an axis with none clears every
    # threshold — but a public step must not divide by a fit it did not make.
    held_axes = {
        name: (abs(value) / sigma if sigma > 0.0 else float("inf"))
        for name, value, sigma in (
            ("x", fit.vx_m_per_s, fit.vx_sigma_m_per_s),
            ("y", fit.vy_m_per_s, fit.vy_sigma_m_per_s),
        )
        if name not in applied_axes
    }
    dx_m = fit.vx_m_per_s * float(elapsed_s) if "x" in applied_axes else 0.0
    dy_m = fit.vy_m_per_s * float(elapsed_s) if "y" in applied_axes else 0.0
    magnitude_m = float(np.hypot(dx_m, dy_m))
    limit = reach.max_radius_m
    yield Guard(
        failed=limit is None,
        message=(
            "drift correction: this Reach declares no max_radius_m, so nothing bounds how "
            "far the correction may move the field — and on the stage branch nothing could, "
            "since a relative Move has no baseline for the driver to check it against. "
            "Nothing was applied. Declare the reach the run is allowed."
        ),
    )
    yield Guard(
        failed=limit is not None and magnitude_m > limit,
        message=(
            f"drift correction: {magnitude_m * 1e9:.1f} nm over {float(elapsed_s):.1f} s is "
            f"beyond the {(limit or 0.0) * 1e9:.1f} nm this run may move the field. "
            "Nothing was applied. Either the drift is real and the field has already "
            "left, or the fit is wrong — re-measure before correcting."
        ),
    )
    # After the refusals, never before: a Mark is the operator's record that
    # the correction happened, and it must not appear for one that was refused.
    fields: dict[str, Any] = {
        "dx_m": dx_m,
        "dy_m": dy_m,
        "magnitude_m": magnitude_m,
        "applied_axes": ",".join(applied_axes),
    }
    if held_axes:
        # Only when there is something to say. The usual correction holds
        # nothing, and an empty provenance field is noise a reader has to
        # decide to ignore on every run that went normally.
        fields["held_axes"] = ",".join(
            f"{name}:{ratio:.1f}sigma" for name, ratio in held_axes.items()
        )
    yield Mark(label="correct drift", index=1, total=1, fields=fields)
    if magnitude_m <= float(stage_threshold_m):
        yield Shift(shift=BeamShift(x=dx_m, y=dy_m), relative=True, reach=reach)
        yield Earn(axes=BEAM_SHIFT_KEEP_AXES)
        actuator = "beam_shift"
    else:
        yield Move(position=StagePosition(x=dx_m, y=dy_m), relative=True)
        yield Earn(axes=STAGE_KEEP_AXES)
        actuator = "stage"
    return {
        "actuator": actuator,
        "dx_m": dx_m,
        "dy_m": dy_m,
        "magnitude_m": magnitude_m,
        "elapsed_s": float(elapsed_s),
        # Which components carried a measurement. An axis missing here was
        # written as an exact zero, and saying so is the difference between
        # "the sample did not move that way" and "we could not tell".
        "applied_axes": list(applied_axes),
        # And the other half of that sentence: every held axis with the
        # significance it fell short at, so the reason is on the record beside
        # the zero rather than only in the threshold that produced it.
        "held_axes": held_axes,
    }


def read_beam_baseline() -> Plan[BeamShift]:
    """Establish the run's baseline shift before any pattern is compiled.

    A backend without beam control refuses here — before the reference
    image, before anything the operator would have to wait for.
    """
    return (yield ReadBeam())


@dataclass(frozen=True)
class ImageLatticeResult:
    """What the IMAGE plane says the sample's shortest lattice translation is.

    The one number the diffraction plane cannot supply. A CBED pattern's fringe
    frequency is ``C1 |g|`` and its disc offsets are ``lambda |g|``; the first
    is blind to ``lambda`` and the second is a 0.8 % step on a profile already
    falling 30 % across the aperture, so neither separates a wrong lattice
    constant from a wrong accelerating voltage — measured, and the measurements
    are in ``recipes.measure_aberrations``' module docstring. A scanned frame
    has no such problem: the lattice is the picture, and
    :func:`~autoacem.analysis.drift.lattice_periods` reads it off the frame's
    own FFT and CONFIRMS it against the frame before returning it.

    ``a_m`` is the shortest confirmed translation's length, which for a
    hexagonal cell is the lattice constant itself and not a plane spacing.
    ``None`` means the frame confirmed no lattice at all — an amorphous film, a
    blank, a view that is not on a crystal — which is a refusal a caller has to
    make, not a number.

    What it stands on is the IMAGE PLANE's pixel-size calibration: ``a_m`` is a
    count of pixels times ``field_of_view_m / size_px``, so it is only as true
    as the scan's magnification. Take that calibration on the column
    before trusting it.
    """

    a_m: float | None
    translations_m: tuple[tuple[float, float], ...]
    pixel_size_m: float
    field_of_view_m: float
    key: str | None
    preview: bool


def image_lattice(
    *,
    settings: ScanSettings,
    detector: str,
    prefix: str,
    orders: int = 2,
) -> Plan[ImageLatticeResult]:
    """One scanned frame, and the shortest translation it is measured to repeat under.

    Reports and does not refuse: what counts as agreement with a declared
    lattice is a recipe's policy, exactly as :func:`~autoacem.analysis.aberration.scan_azimuth`'s
    contrast bar is. A preview returns ``preview=True`` with ``a_m`` ``None`` —
    a dry run's frame is zeros and has no lattice to find.
    """
    field_of_view_m = yield Read(axis=Axis.fov())
    yield Mark(label="lattice frame", index=1, total=1)
    frames = yield Acquire(settings=settings, detectors=(detector,), purpose="probe")
    key = yield Stash(prefix=prefix, frames=frames, archival=False)
    pixel_size_m = float(field_of_view_m) / int(settings.size_px)
    if frames[0].metadata.extra.get("dry_run"):
        return ImageLatticeResult(
            a_m=None,
            translations_m=(),
            pixel_size_m=pixel_size_m,
            field_of_view_m=float(field_of_view_m),
            key=key,
            preview=True,
        )
    translations = yield Compute(
        label="image lattice",
        fn=lattice_periods,
        args=(np.asarray(frames[0].data, dtype=np.float64), pixel_size_m),
        kwargs={"orders": orders},
    )
    shortest = (
        min(float(np.hypot(dx, dy)) for dx, dy in translations) if translations else None
    )
    return ImageLatticeResult(
        a_m=shortest,
        translations_m=tuple((float(dx), float(dy)) for dx, dy in translations),
        pixel_size_m=pixel_size_m,
        field_of_view_m=float(field_of_view_m),
        key=key,
        preview=False,
    )


@dataclass(frozen=True)
class AberrationSeriesResult:
    """One defocus series and what the chi fit made of it.

    ``geometry`` and ``azimuth_rad`` travel with the fit because the answer is
    only meaningful beside them: the aberrations are in the frame those orders
    were laid out in.

    ``preview`` is True on a dry run, where ``fit`` and ``geometry`` are
    ``None``. A preview's frames are a 1 x 1 zero pattern with no
    ``aperture_rad`` and no ``angular_pixel_rad`` on the record
    (``driver._synthetic_diffraction``), so there is no geometry to build and
    nothing to fit — the outline wants the SHAPE of the run, which it gets.
    Reading a ``fit`` of ``None`` as "zero aberrations" is exactly the mistake
    the flag exists to prevent, so the caller is made to look at it.
    """

    fit: AberrationFit | None
    geometry: DiscGeometry | None
    azimuth_rad: float
    azimuth_contrast: float
    offsets_m: tuple[float, ...]
    centre_defocus_m: float
    exposure_s: float
    preview: bool
    keys: tuple[str, ...]


def aberration_series(
    *,
    camera: str,
    exposure_s: float,
    offsets_m: Sequence[float],
    ht_v: float,
    lattice_a_m: float,
    shells: int,
    azimuth_rad: float,
    measure_azimuth: bool,
    azimuth_step_rad: float,
    edge_margin_px: int,
    stride: int,
    fit_groups: Sequence[str],
    radial_c3: bool,
    c1_search_m: float,
    c1_step_m: float,
    max_iterations: int,
    prefix: str,
    bound: Bound | None = None,
) -> Plan[AberrationSeriesResult]:
    """Take a defocus series of CBED patterns and fit chi to their disc overlaps.

    The geometry is built from **the frames' own record** — ``aperture_rad``
    and ``angular_pixel_rad`` out of ``extra``, the shape off the data — so a
    camera length or an aperture the recipe was not told about cannot silently
    disagree with the fit. ``ht_v`` is the one number that has to be declared,
    because nothing on the instrument surface reads it.

    The series streams frame by frame, so a stopped run keeps what it acquired
    flagged ``complete=False`` rather than losing it.
    """
    centre_m = yield Read(axis=Axis.defocus())
    frames: list[Frame] = []
    keys: list[str] = []
    for index, offset in enumerate(offsets_m):
        yield Mark(
            label="aberration exposure",
            index=index + 1,
            total=len(offsets_m),
            fields={"defocus_m": centre_m + offset, "offset_m": offset},
        )
        yield Set(axis=Axis.defocus(), value=centre_m + float(offset), bound=bound)
        frame = yield AcquireDiffraction(
            settings=DiffractionSettings(camera=camera, exposure_s=exposure_s),
            purpose="series",
        )
        keys.append((yield StashFrame(prefix=prefix, frame=frame)))
        frames.append(frame)

    offsets = tuple(float(value) for value in offsets_m)
    record = frames[0].metadata.extra
    if record.get("dry_run"):
        # A preview's frames are a 1 x 1 zero pattern whose record carries
        # neither the aperture nor the angular pixel, so there is no geometry
        # to build. The two Marks below are still emitted, because an outline
        # is a preview of the SHAPE of the run and the fit is part of that
        # shape even where the preview cannot run it. Nothing is Computed, so
        # the outline stays exact rather than "approximate".
        if measure_azimuth:
            yield Mark(label="azimuth scan", index=1, total=1)
        yield Mark(label="chi fit", index=1, total=1)
        return AberrationSeriesResult(
            fit=None,
            geometry=None,
            azimuth_rad=float(azimuth_rad),
            azimuth_contrast=float("nan"),
            offsets_m=offsets,
            centre_defocus_m=float(centre_m),
            exposure_s=float(exposure_s),
            preview=True,
            keys=tuple(key for key in keys if key is not None),
        )
    aperture_rad = float(record["aperture_rad"])
    pixel = record["angular_pixel_rad"]
    angular_pixel_rad = (float(pixel[0]), float(pixel[1]))
    shape = (int(frames[0].data.shape[0]), int(frames[0].data.shape[1]))
    edge_margin_rad = int(edge_margin_px) * min(angular_pixel_rad)
    patterns = [np.asarray(frame.data, dtype=np.float64) for frame in frames]

    contrast = float("nan")
    if measure_azimuth:
        yield Mark(label="azimuth scan", index=1, total=1)
        azimuth_rad, contrast = yield Compute(
            label="azimuth scan",
            fn=scan_azimuth,
            args=(patterns,),
            kwargs={
                "aperture_rad": aperture_rad,
                "ht_v": ht_v,
                "angular_pixel_rad": angular_pixel_rad,
                "shape": shape,
                "lattice_a_m": lattice_a_m,
                "defocus_offsets_m": offsets,
                "shells": shells,
                "edge_margin_rad": edge_margin_rad,
                "stride": stride,
                "step_rad": azimuth_step_rad,
                "c1_search_m": c1_search_m,
                # Both consumers of the config's C1 grid get the same grid.
                # Left off, the scan silently ran on `scan_azimuth`'s own 1 nm
                # default while the fit below used the configured 0.5 nm, so an
                # operator sharpening the search moved one of them and not the
                # other.
                "c1_step_m": c1_step_m,
            },
        )
    orders, labels = hexagonal_orders(
        lattice_a_m,
        azimuth_rad=float(azimuth_rad),
        ht_v=ht_v,
        aperture_rad=aperture_rad,
        shells=shells,
    )
    geometry = DiscGeometry(
        aperture_rad=aperture_rad,
        ht_v=ht_v,
        angular_pixel_rad=angular_pixel_rad,
        shape=shape,
        orders_inv_m=orders,
        order_labels=labels,
        edge_margin_rad=edge_margin_rad,
    )
    yield Mark(label="chi fit", index=1, total=1)
    fit = yield Compute(
        label="chi fit",
        fn=fit_aberrations,
        args=(patterns, geometry),
        kwargs={
            "defocus_offsets_m": offsets,
            "fit": tuple(fit_groups),
            "radial_c3": radial_c3,
            "stride": stride,
            "c1_search_m": c1_search_m,
            "c1_step_m": c1_step_m,
            "max_iterations": max_iterations,
        },
    )
    return AberrationSeriesResult(
        fit=fit,
        geometry=geometry,
        azimuth_rad=float(azimuth_rad),
        azimuth_contrast=float(contrast),
        offsets_m=offsets,
        centre_defocus_m=float(centre_m),
        exposure_s=float(exposure_s),
        preview=False,
        keys=tuple(keys),
    )


#: The beam-tilt pair as scope axes, the shape :data:`BEAM_SHIFT_AXES` set. A
#: tableau leaves a tilt on the illumination, which is a worse residue than a
#: defocus: the next person to press Acquire gets a tilted column and no
#: message about it.
TILT_AXES: tuple[Axis, Axis] = (
    Axis.control("beam_tilt.x", restore="step"),
    Axis.control("beam_tilt.y", restore="step"),
)

#: Every axis :func:`tilt_tableau` touches, which is what it scopes. The
#: defocus is in it because a tableau's last bracket leaves the column one step
#: off the centre it read, and "the tilt came back but the focus did not" is a
#: residue nobody would look for. The step opens this scope ITSELF rather than
#: leaving it to its caller: a tableau keeps nothing, so there is no caller who
#: could legitimately want any of the three left where the tableau put them.
TABLEAU_AXES: tuple[Axis, ...] = (*TILT_AXES, Axis.defocus(restore="step"))


def tilt_tableau(
    *,
    tilts_rad: Sequence[tuple[float, float]],
    settings: ScanSettings,
    detector: str,
    step_m: float,
    repeats: int,
    prefix: str,
    metric_name: str = "normalized_variance",
    bound: Bound | None = None,
    tilt_bound: Bound | None = None,
) -> Plan[ZemlinFit]:
    """A focus bracket at each of several beam tilts, and the ``B2`` they make.

    The tilts are written through the generic control seam (``beam_tilt.x`` /
    ``beam_tilt.y``) as ``Axis.control`` setpoints, and the step **scopes its
    own three axes** (:data:`TABLEAU_AXES`): a tableau keeps nothing, so the
    tilt pair and the defocus go back to what they were read at, whether the
    plan finished, was stopped or failed. It earns nothing and neither does its
    caller.

    **What the fit divides by is the WHOLE tilt** — ``aperture + residual``,
    read off each frame's own ``extra["beam_tilt_aperture_rad"]`` and
    ``extra["beam_tilt_residual_rad"]`` — and not the aperture's share alone.
    The quantised part moves the lit disc and the remainder stays inside
    ``chi(omega + tau)`` (DESIGN §3.18), and an image cannot tell them apart: measured against ``chi`` itself, a 3 mrad request that
    moves the aperture by exactly **zero** still costs 0.480 nm of defocus at
    ``B2 = 40 nm``, where an aperture-only divisor predicts none at all. The
    two shares are still recorded separately, and this step Marks all three,
    because the SPLIT is worth auditing — it is what tells an operator
    that the disc went somewhere other than where it was sent — but the divisor
    is their sum. Fallbacks, in order: the two keys summed, then
    ``extra["beam_tilt_rad"]`` (the request, identical to that sum by
    construction), then the requested tilt itself, for a backend that records
    none of the three because it quantises nothing.

    **Two windows, because there are two units.** ``bound`` is the defocus
    window the focus brackets are written under, in metres; ``tilt_bound`` is
    the illumination-tilt window, in radians. One cannot serve both, and a
    tilt write with no bound at all is the hole ``stigmate`` had. Neither may
    be left open: unspecified, the tilt window is the tableau's own largest
    requested magnitude and the defocus window is **twice** the bracket's own
    reach around its centre — runaway backstops at 2x the legitimate travel,
    not fences that a rounding error can trip.

    A tilt set that cannot separate the fit's four unknowns is refused
    **before the first frame**, by
    :func:`~autoacem.analysis.aberration.zemlin_design` reading the tilts
    alone: the alternative is discovering it after a focus series at every
    point of it.
    """
    if step_m <= 0.0:
        raise ValueError(f"a focus bracket needs a positive step, got {step_m}")
    # Reads only the tilts, so it costs no beam time — and a plan body runs on
    # its first advance, so no write has landed either.
    zemlin_design(tilts_rad)
    if tilt_bound is None:
        span = max(max(abs(float(tilt[0])), abs(float(tilt[1]))) for tilt in tilts_rad)
        tilt_bound = Bound(
            lo=-span,
            hi=span,
            reason=(
                "A tableau may not tilt further than the tableau it declared. Widen "
                "tilts_rad, or declare a tilt_bound that says what this column can "
                "take. Nothing was kept."
            ),
        )

    def body() -> Plan[ZemlinFit]:
        nonlocal bound
        centre_m = yield Read(axis=Axis.defocus())
        if bound is None:
            bound = Bound(
                lo=float(centre_m) - 2.0 * float(step_m),
                hi=float(centre_m) + 2.0 * float(step_m),
                reason=(
                    "A tableau's focus brackets stay within one step of the centre "
                    "they were given. Move the centre or widen step_m. Nothing was "
                    "kept."
                ),
            )
        applied: list[tuple[float, float]] = []
        vertices: list[float] = []
        for index, (tilt_x, tilt_y) in enumerate(tilts_rad):
            yield Mark(
                label="tableau tilt",
                index=index + 1,
                total=len(tilts_rad),
                fields={"tilt_x_rad": float(tilt_x), "tilt_y_rad": float(tilt_y)},
            )
            yield Set(axis=TILT_AXES[0], value=float(tilt_x), bound=tilt_bound)
            yield Set(axis=TILT_AXES[1], value=float(tilt_y), bound=tilt_bound)
            # One frame to learn what the illumination ACTUALLY did, taken
            # before the bracket rather than after it: if the tilt did not land
            # where it was asked to, that is knowable for the price of one frame
            # instead of a whole focus series. A scanned frame reports its own
            # plane's quantum (`smatrix_interpolation`), which is the one this
            # tableau tilted in.
            #
            # It is taken AT THE BRACKET'S FIRST POINT, and that is what makes
            # it nearly free: the twin renders one supercell per distinct
            # optical state and caches it, so the bracket's own first frame is a
            # cache hit rather than a second render of the same state.
            yield Set(axis=Axis.defocus(), value=float(centre_m) - float(step_m), bound=bound)
            probe = yield Acquire(settings=settings, detectors=(detector,), purpose="probe")
            record = probe[0].metadata.extra
            aperture = record.get("beam_tilt_aperture_rad")
            residual = record.get("beam_tilt_residual_rad")
            whole = record.get("beam_tilt_rad")
            if aperture is not None and residual is not None:
                full = (
                    float(aperture[0]) + float(residual[0]),
                    float(aperture[1]) + float(residual[1]),
                )
            elif whole is not None:
                full = (float(whole[0]), float(whole[1]))
            else:
                full = (float(tilt_x), float(tilt_y))
            yield Mark(
                label="tilt as it landed",
                index=index + 1,
                total=len(tilts_rad),
                fields={
                    "tilt_full_x_rad": full[0],
                    "tilt_full_y_rad": full[1],
                    "tilt_aperture_rad": None if aperture is None else list(aperture),
                    "tilt_residual_rad": None if residual is None else list(residual),
                },
            )
            applied.append(full)
            result = yield from focus_parabola(
                centre_m=centre_m,
                step_m=step_m,
                settings=settings,
                detector=detector,
                prefix=f"{prefix}-{index + 1}",
                repeats=repeats,
                metric_name=metric_name,
                bound=bound,
            )
            vertices.append(result.estimate.c1_m)
        return (
            yield Compute(
                label="zemlin tableau",
                fn=zemlin_b2,
                args=(tuple(applied), tuple(vertices)),
                kwargs={"step_m": float(step_m)},
            )
        )

    return (yield from scoped("tilt tableau", TABLEAU_AXES, body))


__all__ = [
    "BEAM_SHIFT_AXES",
    "BEAM_SHIFT_KEEP_AXES",
    "STAGE_KEEP_AXES",
    "TABLEAU_AXES",
    "TILT_AXES",
    "AberrationSeriesResult",
    "ClimbResult",
    "DriftSeriesResult",
    "ExposeResult",
    "FrameDriftResult",
    "ImageLatticeResult",
    "Metric",
    "ParabolaResult",
    "SweepResult",
    "TileResult",
    "aberration_series",
    "acquire_and_stash",
    "commit",
    "correct_drift",
    "drift_series",
    "expose",
    "focus_parabola",
    "frame_drift",
    "frame_time_s",
    "guard",
    "hill_climb",
    "image_lattice",
    "insert_detectors",
    "measure",
    "montage_step",
    "probe",
    "read_beam_baseline",
    "scoped",
    "shift_beam",
    "sweep",
    "tile",
    "tilt_tableau",
]
