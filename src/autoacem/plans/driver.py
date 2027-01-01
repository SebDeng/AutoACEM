"""The interpreter: it sees every intent before the column does.

This loop is the whole model. Because a plan hands over intents rather than
performing them, one place decides what happens to each one — so stop,
progress, pre-write bounds, scope restore, audit and the observation harvest
are a line each here instead of seven features re-implemented per recipe.

Three guarantees are structural rather than a matter of review discipline:

* **A latched guard cannot be swallowed.** A plan that catches
  :class:`~autoacem.plans.messages.GuardFailure` is refused by the loop itself
  whether it goes on to yield again OR returns a summary, and the condemned
  walk's earned claim is dropped — so no stop path can keep what the guard
  just rejected.
* **Scopes are unwound by the driver.** A stopped, failed or abandoned plan
  does not decide whether its axes go back: the driver closes its own scope
  stack in a ``finally``, so no plan-side ``finally: yield ...`` is
  load-bearing. A restore that the backend refuses is recorded in
  ``restore_failures`` and reported on the run — never swallowed into a log
  line, because "stopped and put back" and "stopped with the defocus 1.4 um
  out" must not look the same to the operator.
* **Bounds are checked before the wire.** A refusal that arrives after the
  command reached the column is not a refusal.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np

from ..data.empad_export import export_series
from ..errors import (
    AdapterError,
    AutoAcemError,
    RecipeError,
    SafetyError,
    SurveySafetyViolation,
)
from ..instrument.types import (
    BeamShift,
    CameraSettings,
    DiffractionSettings,
    FourDSeries,
    FourDStream,
    Frame,
    FrameMetadata,
    OpticalMode,
    StagePosition,
    utc_now,
)
from ..observation.records import FrameRef
from ..survey_contract import MotionPolicy, SurveyContract
from .messages import (
    Acquire,
    Acquire4D,
    AcquireCamera,
    AcquireDiffraction,
    Axis,
    Blank,
    Bound,
    Compute,
    Deflect,
    Earn,
    Export4D,
    Fetch,
    Guard,
    GuardFailure,
    InsertDetector,
    Intent,
    Jog,
    Mark,
    Move,
    Msg,
    Park,
    Reach,
    Read,
    ReadBeam,
    ReadBlanker,
    ReadDetector,
    ReadPiezo,
    ReadStage,
    ReadStageLimits,
    ReadSurveyContract,
    ReadTem,
    Scope,
    Set,
    SetTem,
    Shift,
    Stash,
    StashFrame,
    StopJog,
    Stopped,
    Unpark,
    Wait,
)

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable, Generator

    from ..instrument.microscope import Microscope
    from ..recipes.engine import RecipeContext

logger = logging.getLogger(__name__)

T = TypeVar("T")

_SOURCE = "plan"

#: A stop is never injected before these: it must never orphan a half-done
#: write, read, stage move, scope close or bank. This is also what lets a
#: plan's own ``except Stopped:`` cleanup run — moving the stage back and
#: archiving the tiles it already has — before the stop propagates.
#: ``Park`` is deliberately absent: a stop lands BEFORE the next exposure,
#: never after it. ``Unpark``/``Blank``/``Shift`` are the cleanup a patterning
#: plan needs after a stop — releasing the probe and blanking the beam.
_UNINTERRUPTIBLE = (
    Set,
    Read,
    ReadStage,
    Move,
    Scope,
    Stash,
    StashFrame,
    Unpark,
    Blank,
    Shift,
    ReadDetector,
    InsertDetector,
    ReadPiezo,
    StopJog,
    # An intent is bookkeeping and a TEM read is a read: both stay available
    # after a stop, so a stopped action still records why it was attempted.
    # SetTem and Deflect are writes, and a stop refuses them.
    Intent,
    ReadTem,
)

#: A plan that catches Stopped and keeps asking for beam time is not
#: cooperating. Bound the courtesy.
_MAX_STOP_DELIVERIES = 64

#: Cleanup budget after a stop, counted in uninterruptible messages.
_MAX_CLEANUP_MESSAGES = 64

#: Progress callbacks are rate-limited; Marks always get through.
_PROGRESS_MIN_INTERVAL_S = 0.2

#: Every message kind that spends one stop of the acquisition budget. The
#: outline counts these, so a plan built out of the diffraction plane previews
#: as the acquisitions it will actually perform rather than as none at all.
_ACQUISITION_KINDS = frozenset({"Acquire", "AcquireDiffraction", "Acquire4D", "AcquireCamera"})


def _json_safe(value: Any) -> Any:
    """A reply as provenance can keep it: plain values, models dumped, frames counted."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(v, Frame) for v in value):
            return f"{len(value)} frame(s)"
        return [_json_safe(v) for v in value]
    return str(value)[:200]


def _observer_compute_noop() -> None:
    """Non-executable placeholder for a metadata-only observer view."""


def _reason(bound: Bound) -> str:
    """A bound is a runaway backstop; when it fires the operator needs the
    recipe's words, not the driver's arithmetic."""
    return f" {bound.reason}" if bound.reason else ""


class _DryRunBudget(Exception):
    """Internal: a dry run hit its message budget (closed-loop search)."""


class ExposureBudgetExceeded(RecipeError):
    """A plan asked to hold the beam still longer, in total, than allowed.

    Parked beam and a stationary exposure are the same ledger — the probe is
    on one spot either way — so ``refusing`` names which of the two was turned
    away, and the operator is not told a park was refused when what they asked
    for was a Ronchigram.
    """

    def __init__(
        self,
        budget_s: float,
        spent_s: float,
        asked_s: float,
        refusing: str = "the park before the deflectors move",
    ) -> None:
        super().__init__(
            f"exposure budget of {budget_s:.3g} s of stationary beam is exhausted: "
            f"{spent_s:.3g} s spent, {asked_s:.3g} s more asked; refusing {refusing}"
        )


class AcquisitionBudgetExceeded(RecipeError):
    """A plan requested an acquisition after its recipe allocation was spent.

    ``kind`` is the message that was refused: a scan, a camera exposure and a
    4D set all spend the one ledger, and the sentence has to say which of them
    the operator's plan was asking for.
    """

    def __init__(self, budget: int, acquired: int, kind: str = "Acquire") -> None:
        super().__init__(
            f"acquisition budget of {budget} acquisition stops is exhausted after "
            f"{acquired}; refusing {kind} before imaging"
        )


#: Keep fields that ARE one number, and so can round-trip through
#: ``PlanDriver.earned_values`` (``dict[str, float]``). The others are a pair
#: or a mapping — ``beam_shift`` is x and y, ``stage`` up to six axes,
#: ``aberrations`` a whole corrector state — and earning two axes of one of
#: them wrote the LAST component's scalar under the shared key: a number that
#: reads like a beam shift and is half of one. The engine never read it back
#: (``_restore_target`` reads those fields live), which is what let it sit
#: there unnoticed until ``correct_drift`` gave ``beam_shift`` a plan that
#: earns it. It is skipped now rather than written and ignored, so nothing
#: downstream can mistake it for the value. Reading a paired field live is
#: safe only while the plan earning it writes one decided value and never a
#: search candidate — ``correct_drift``'s docstring carries that obligation.
#:
#: PUBLIC, and read by ``recipes.engine.Engine._restore_target`` as well as by
#: the ``Earn`` handler below: the writer and the reader of ``earned_values``
#: have to agree about which fields can be in it, and two copies of that list
#: is exactly how the stray scalar survived. The dependency runs this way
#: because the engine imports the driver.
SCALAR_KEEP_FIELDS = frozenset(
    {"camera_length_m", "defocus_m", "field_of_view_m", "is_beam_blanked"}
)


def _physical(axis: Axis) -> tuple[str, str | None]:
    """The column axis an ``Axis`` names, with the restore policy left out.

    Two ``Axis`` values that differ only in ``restore`` address one knob on
    one column, and earning it must mean the same thing whichever spelling
    reached the driver — see ``PlanDriver._earned_axes``.
    """
    return (axis.kind, axis.name)


def _read_axis(mic: Microscope, axis: Axis) -> float:
    if axis.kind == "defocus":
        return float(mic.get_defocus())
    if axis.kind == "fov":
        return float(mic.get_field_of_view())
    if axis.kind == "camera_length":
        return float(mic.get_camera_length())
    if axis.kind == "control":
        return float(mic.get_control_value(str(axis.name)))
    if axis.kind == "blanker":
        return 1.0 if mic.is_beam_blanked() else 0.0
    value = getattr(mic.get_stage(), str(axis.name))
    if value is None:
        raise AdapterError(
            f"stage axis {axis.name!r} is not available on this holder; "
            "a plan cannot drive an axis the column does not report"
        )
    return float(value)


def _write_axis(mic: Microscope, axis: Axis, value: float) -> None:
    if axis.kind == "defocus":
        mic.set_defocus(value)
    elif axis.kind == "fov":
        mic.set_field_of_view(value)
    elif axis.kind == "camera_length":
        mic.set_camera_length(value)
    elif axis.kind == "control":
        mic.set_control_value(str(axis.name), value)
    elif axis.kind == "blanker":
        if value >= 0.5:
            mic.blank_beam()
        else:
            mic.unblank_beam()
    else:
        mic.move_stage(StagePosition(**{str(axis.name): value}))


def _synthetic_frames(msg: Acquire, field_of_view_m: float) -> list[Frame]:
    """Zero frames for a dry run: shape and geometry are real, pixels are not.

    The field of view is the one the plan would have scanned at — its own
    ``Set`` seen through the dry run's shadow — so a plan that derives
    geometry from its frame (a pattern authored on it) previews at the right
    scale. Scan rotation is stamped zero, the only rotation AutoACEM drives.
    """
    size = msg.settings.size_px
    metadata = FrameMetadata(
        acquired_at=utc_now(),
        detector="",
        optical_mode=OpticalMode.STEM,
        field_of_view_m=field_of_view_m,
        pixel_size_m=field_of_view_m / size,
        defocus_m=0.0,
        dwell_time_s=msg.settings.dwell_time_s,
        stage=StagePosition(),
        is_beam_blanked=False,
        scan_rotation_rad=0.0,
        beam_shift=BeamShift(),
        extra={"dry_run": True},
    )
    return [
        Frame(
            data=np.zeros((size, size), dtype=np.uint16),
            metadata=metadata.model_copy(update={"detector": detector}),
        )
        for detector in msg.detectors
    ]


def _synthetic_diffraction(settings: DiffractionSettings) -> Frame:
    """A zero pattern for a dry run: the camera and the exposure are real.

    Deliberately 1 x 1 and not the camera's shape: the camera table is the
    backend's config, and a preview that invented a 4k frame would be lying
    about the size as well as about the pixels. ``extra["dry_run"]`` is what a
    caller checks, exactly as for a synthetic scan.
    """
    return Frame(
        data=np.zeros((1, 1), dtype=np.uint16),
        metadata=FrameMetadata(
            acquired_at=utc_now(),
            detector=settings.camera,
            optical_mode=OpticalMode.STEM,
            field_of_view_m=0.0,
            pixel_size_m=0.0,
            defocus_m=0.0,
            dwell_time_s=settings.exposure_s,
            stage=StagePosition(),
            is_beam_blanked=False,
            scan_rotation_rad=0.0,
            beam_shift=settings.position or BeamShift(),
            extra={"dry_run": True, "plane": "diffraction"},
        ),
    )


def _synthetic_camera(settings: CameraSettings) -> Frame:
    """A zero frame for a dry run of a TEM exposure; 1 x 1, as for diffraction."""
    return Frame(
        data=np.zeros((1, 1), dtype=np.float32),
        metadata=FrameMetadata(
            acquired_at=utc_now(),
            detector=settings.camera,
            optical_mode=OpticalMode.TEM,
            field_of_view_m=0.0,
            pixel_size_m=0.0,
            defocus_m=0.0,
            dwell_time_s=settings.exposure_s,
            stage=StagePosition(),
            is_beam_blanked=False,
            extra={"dry_run": True, "plane": "tem"},
        ),
    )


class PlanDriver:
    """Executes a plan's intents against the mode-locked microscope."""

    def __init__(
        self,
        ctx: RecipeContext,
        *,
        stop: threading.Event | None = None,
        progress: Callable[[dict[str, Any]], None] | None = None,
        observe_step: Callable[[Msg, Any], None] | None = None,
        dry_run: bool = False,
        dry_run_budget: int = 400,
        survey_contract: SurveyContract | None = None,
        acquisition_budget: int | None = None,
        exposure_budget_s: float | None = None,
    ) -> None:
        self._ctx = ctx
        self._mic = ctx.microscope
        self._stop = stop
        self._progress = progress
        self._observe_step = observe_step
        self._dry_run = dry_run
        self._dry_run_budget = dry_run_budget
        self._survey_contract = survey_contract
        self._acquisition_budget = acquisition_budget
        self._acquired_stops = 0
        #: Total seconds of parked, unblanked-or-not beam this run may ask for.
        #: A dose ledger in the only unit the driver can count without a
        #: current reading: time. None = no ledger (a recipe that never parks).
        self._exposure_budget_s = exposure_budget_s
        self.exposed_s = 0.0
        #: The beam shift the run started from: every relative Park/Shift is
        #: measured from here, and the Reach check is too.
        self._beam_baseline: BeamShift | None = None
        #: A jog this plan started and has not stopped (``_release_jog``).
        self._jogging = False
        self._motion_policy = None if survey_contract is None else MotionPolicy(survey_contract)

        #: keep_on_success field names the plan actually earned, via an
        #: explicit :class:`~autoacem.plans.messages.Earn`. The engine applies
        #: ``earned & declared`` when a run is stopped — so stopping a workflow
        #: AFTER an autofocus completed keeps that focus, while stopping the
        #: autofocus itself half way keeps nothing it had not validated.
        self.earned: set[str] = set()
        #: Axes earned, by the PHYSICAL axis — the kind and the name, never
        #: the whole ``Axis`` value. Scope restore skips exactly these, rather
        #: than every axis that happens to share a keep_field: earning A1.x
        #: must not suppress the restore of A1.y, and both carry the keep
        #: field "aberrations". Matching the whole value instead was a silent
        #: bug: ``restore`` is a field of it, so the ``restore="keep"`` axis a
        #: plan earns is a DIFFERENT value from the ``restore="step"`` axis
        #: the enclosing scope listed, and a drift correction earned inside
        #: such a scope was written back to zero at close with the run still
        #: reporting success. ``restore`` says who puts an axis back; it does
        #: not say which axis it is.
        self._earned_axes: set[tuple[str, str | None]] = set()
        #: The VALUE each keep field held when it was earned. A composed
        #: workflow re-tunes the same axis many times, so "keep the defocus"
        #: has to mean the last committed setpoint, not whatever the column
        #: happens to hold when a stop lands mid-search. Scalar keep fields
        #: only — see ``SCALAR_KEEP_FIELDS``.
        self.earned_values: dict[str, float] = {}
        #: Scope restores that failed. A run that could not put an axis back
        #: must not report itself clean.
        self.restore_failures: list[str] = []
        #: Archival series the plan is streaming into, keyed by prefix. The
        #: driver owns their lifetime so an interrupted series is closed
        #: complete=False rather than left open or passed off as finished.
        self._series: dict[str, Any] = {}
        #: Public identities for every completed streamed append. The driver
        #: owns the append boundary, so this ledger survives even when Stop
        #: interrupts the plan before it can build a terminal result.
        self.archived_frame_refs: list[FrameRef] = []
        self._finished_normally = False
        #: Auditable message trace; also the metric history.
        self.trace: list[dict[str, Any]] = []
        #: Every :class:`Intent` the plan stated, in order, each with the steps
        #: taken under it and how they ended: ``verdict`` is ``"unverified"``
        #: while every step succeeded (the column did what was asked; whether
        #: it did what was *expected* is for someone to look at), ``"failed"``
        #: once one raised — a refusal before the wire included. A failed step
        #: fails its intent even if the plan recovers; a retry states a new one.
        self.provenance: list[dict[str, Any]] = []
        self._intent: dict[str, Any] | None = None

        #: What each PHYSICAL axis held when this run first touched it, and
        #: what ``Bound.max_excursion`` is measured from. Keyed by ``_physical``
        #: for the reason ``_earned_axes`` is: two ``Axis`` values that differ
        #: only in ``restore`` are one knob on one column, and a baseline is a
        #: property of the knob. Keyed by the whole value instead, the second
        #: spelling opened a baseline of its own — read after the first
        #: spelling's write had landed — so the same write was accepted as
        #: ``Axis.defocus(restore="keep")`` and refused as ``Axis.defocus()``,
        #: and a plan alternating them walked as far as it liked one bounded
        #: step at a time.
        self._baseline: dict[tuple[str, str | None], float] = {}
        #: Dry run only: what the plan has written so far. A preview writes
        #: nothing to the column, so a Read after a Set would otherwise show
        #: the plan a value it had just changed — and a preview of "set the
        #: field of view, then draw on the frame" would draw at the wrong
        #: scale.
        self._dry_writes: dict[Axis, float] = {}
        self._scopes: list[tuple[str, dict[Axis, float]]] = []
        self._guard: GuardFailure | None = None
        self._seq = 0
        self._stop_deliveries = 0
        self._uninterruptible_after_stop = 0
        self._computed = False
        # The column's travel, read once on the first move of the run.
        self._stage_limits: dict[str, tuple[float, float]] | None = None
        self._last_progress = 0.0
        # Provenance for the next Stash: an Acquire says why it happened,
        # and the frames it produced are banked with that reason.
        self._last_purpose: str | None = None

    # -- the loop ------------------------------------------------------------

    def drive(self, gen: Generator[Msg, Any, T]) -> T:
        reply: Any = None
        pending: BaseException | None = None
        try:
            while True:
                try:
                    msg = gen.throw(pending) if pending is not None else gen.send(reply)
                except StopIteration as done:
                    # Check the latch BEFORE accepting a return value: a plan
                    # that catches a GuardFailure and returns a summary must not
                    # reach the engine's success path with the walk the guard
                    # just condemned still standing on the column.
                    if self._guard is not None:
                        raise self._guard
                    self._finished_normally = True
                    return done.value  # type: ignore[no-any-return]
                pending = None
                reply = None

                # A plan that swallowed a guard failure and kept going is
                # refused here, structurally.
                if self._guard is not None:
                    raise self._guard

                self._seq += 1
                self.trace.append({"seq": self._seq, **msg.audit()})
                if self._intent is not None and not isinstance(msg, Intent):
                    self.trace[-1]["intent"] = self._intent["index"]
                self._report(msg)

                if self._dry_run and self._seq > self._dry_run_budget:
                    raise _DryRunBudget

                if (
                    self._stop is not None
                    and self._stop.is_set()
                    and not isinstance(msg, _UNINTERRUPTIBLE)
                ):
                    self._stop_deliveries += 1
                    stopped = Stopped(f"stopped before {type(msg).__name__} #{self._seq}")
                    self._note_step(msg, None, stopped)
                    if self._stop_deliveries > _MAX_STOP_DELIVERIES:
                        raise stopped
                    pending = stopped
                    continue

                if self._stop is not None and self._stop.is_set():
                    # Uninterruptible messages are the cleanup budget: they run
                    # so a plan can move the stage back and archive what it has.
                    # The budget is finite, or a plan whose remaining work is
                    # all writes and stashes could never be stopped at all.
                    self._uninterruptible_after_stop += 1
                    if self._uninterruptible_after_stop > _MAX_CLEANUP_MESSAGES:
                        raise Stopped(
                            "stopped: the plan kept issuing state commands after "
                            f"the stop ({_MAX_CLEANUP_MESSAGES} allowed for cleanup)"
                        )

                try:
                    reply = self._execute(msg)
                    self._deliver_step_observation(msg, reply)
                    self._note_step(msg, reply)
                except GuardFailure as exc:
                    self._note_step(msg, None, exc)
                    # A condemned walk earned nothing: drop the claim before any
                    # stop path can consult it.
                    self._guard = exc  # latch, then offer the plan one chance
                    self.earned.clear()
                    self._earned_axes.clear()
                    self.earned_values.clear()
                    pending = exc
                except (AcquisitionBudgetExceeded, ExposureBudgetExceeded) as exc:
                    # The ledgers are a structural backstop for a bad plan, not
                    # a recoverable recipe branch. A plan cannot catch them and
                    # continue asking for beam time.
                    self._note_step(msg, None, exc)
                    raise
                except Stopped as exc:
                    self._note_step(msg, None, exc)
                    raise
                except Exception as exc:  # noqa: BLE001 - deliberate: any
                    # execution error (AdapterError, SafetyError, a metric
                    # blowing up) is handed back to the plan, which may retry,
                    # fall back, or let it propagate. Narrowing this would
                    # decide for the plan what it is allowed to recover from.
                    self._note_step(msg, None, exc)
                    pending = exc
        except BaseException as exc:
            # A refusal the PLAN raised (a mode check, a range check) never
            # passed through _execute; its intent failed all the same.
            self._fail_intent(exc)
            raise
        finally:
            # The driver owns unwinding. A plan that is stopped, raises, or is
            # abandoned cannot leave an axis parked somewhere it never was, and
            # cannot leave a half-written series looking finished.
            self._close_all_series()
            self._release_beam()
            self._release_jog()
            self._close_all_scopes()

    def outline(self, gen: Generator[Msg, Any, T]) -> dict[str, Any]:
        """Derive the step list by dry-running the plan.

        Derived, never hand-written, so a preview cannot drift from what
        actually executes. Closed-loop searches are approximate — they branch
        on measurements a dry run does not have — and say so.
        """
        approximate = False
        truncated = False
        try:
            self.drive(gen)
        except _DryRunBudget:
            truncated = True
        except Stopped:
            approximate = True
        except Exception:  # a preview must never be the thing that fails
            logger.exception("plan outline aborted; showing what was derived")
            approximate = True
        # Consecutive Marks with the same label are one PHASE, not one step
        # each: a hill climb emits one per probe, and forty-eight identical
        # rows is a log, not a preview.
        steps: list[dict[str, Any]] = []
        for entry in self.trace:
            if entry["kind"] != "Mark":
                continue
            label = entry.get("label")
            if steps and steps[-1]["label"] == label:
                steps[-1]["count"] += 1
                continue
            steps.append({"label": label, "count": 1, "total": entry.get("total")})
        acquisitions = sum(1 for entry in self.trace if entry["kind"] in _ACQUISITION_KINDS)
        parks = sum(1 for entry in self.trace if entry["kind"] == "Park")
        # A plan that scored anything branched on a number the dry run faked
        # (synthetic frames are zeros), so its shape is a guess, not a preview.
        approximate = approximate or truncated or self._computed
        return {
            "steps": steps,
            "acquisitions": acquisitions,
            # The stationary-beam side of the preview: how many times the
            # plan holds the probe still, and for how many seconds in total.
            # `exposure_s` is not a patterning-only number since DESIGN
            # §3.14 — a diffraction exposure spends the same ledger without
            # ever parking — so a plan can preview 0 parks and non-zero
            # seconds. Both are 0 for a plan that does neither.
            "parks": parks,
            "exposure_s": self.exposed_s,
            "approximate": approximate,
            # "The dry run gave up here" and "the plan branches on what it
            # measures" are different warnings and were the same flag: a
            # truncated preview reported its truncated count as the real one.
            "truncated": truncated,
            # The dry run always takes the SHORTEST search path: synthetic
            # frames are zeros, normalized_variance returns 0.0, so no
            # candidate is ever accepted and every hill climb terminates on
            # step-halving rather than running toward max_iterations. The count
            # is therefore a floor, never a ceiling.
            "exact": not (approximate or truncated),
        }

    # -- dispatch ------------------------------------------------------------

    def _execute(self, msg: Msg) -> Any:
        if isinstance(msg, Intent):
            self._open_intent(msg)
            return None

        if isinstance(msg, ReadTem):
            return self._read_tem(msg)

        if isinstance(msg, SetTem):
            if self._dry_run:
                return None
            self._write_tem(msg)
            return None

        if isinstance(msg, Deflect):
            return self._execute_deflect(msg)

        if isinstance(msg, Read):
            if self._dry_run and msg.axis in self._dry_writes:
                return self._dry_writes[msg.axis]
            value = _read_axis(self._mic, msg.axis)
            self._baseline.setdefault(_physical(msg.axis), value)
            return value

        if isinstance(msg, ReadBlanker):
            return bool(self._mic.is_beam_blanked())

        if isinstance(msg, ReadDetector):
            return self._mic.get_detector_insertion(msg.detector)

        if isinstance(msg, ReadPiezo):
            return self._mic.get_piezo_state()

        if isinstance(msg, Jog):
            speed = math.hypot(msg.vx_m_per_s, msg.vy_m_per_s)
            if not math.isfinite(speed) or speed > msg.max_speed_m_per_s:
                raise RecipeError(
                    f"jog at {speed * 1e9:.3g} nm/s refused before the stage moved: the plan's "
                    f"bound is {msg.max_speed_m_per_s * 1e9:.3g} nm/s"
                    + (f" ({msg.reason})" if msg.reason else "")
                )
            if self._dry_run:
                return None
            self._mic.start_piezo_jog(msg.vx_m_per_s, msg.vy_m_per_s)
            self._jogging = True
            return None

        if isinstance(msg, StopJog):
            if self._dry_run:
                return None
            self._mic.stop_piezo_jog()
            self._jogging = False
            return None

        if isinstance(msg, InsertDetector):
            if self._dry_run:
                return None
            self._mic.set_detector_inserted(msg.detector, msg.inserted)
            return None

        if isinstance(msg, Set):
            return self._execute_set(msg)

        if isinstance(msg, ReadStage):
            return self._mic.get_stage()

        if isinstance(msg, ReadStageLimits):
            return dict(self._read_stage_limits())

        if isinstance(msg, ReadSurveyContract):
            return self._survey_contract

        if isinstance(msg, Move):
            self._check_stage_bound(msg)
            if self._dry_run:
                return None
            self._guard_stage_move(msg)
            self._mic.move_stage(msg.position, relative=msg.relative)
            return None

        if isinstance(msg, ReadBeam):
            return self._beam_baseline_read()

        if isinstance(msg, Shift):
            target = self._beam_target(msg.shift, msg.relative, msg.reach, dwell_s=None)
            if self._dry_run:
                return None
            self._mic.set_beam_shift(target)
            return None

        if isinstance(msg, Park):
            return self._execute_park(msg)

        if isinstance(msg, Unpark):
            if self._dry_run:
                return None
            self._mic.unpark_beam()
            return None

        if isinstance(msg, Blank):
            if self._dry_run:
                return None
            if msg.blanked:
                self._mic.blank_beam()
            else:
                self._mic.unblank_beam()
            return None

        if isinstance(msg, Earn):
            for axis in msg.axes:
                self._earned_axes.add(_physical(axis))
                self.earned.add(axis.keep_field)
                # commit() Sets immediately before Earning, so this reads back
                # exactly the committed setpoint — the thing a stop should keep.
                if not self._dry_run and axis.keep_field in SCALAR_KEEP_FIELDS:
                    self.earned_values[axis.keep_field] = _read_axis(self._mic, axis)
            return None

        if isinstance(msg, Acquire):
            return self._execute_acquire(msg)

        if isinstance(msg, AcquireDiffraction):
            return self._execute_acquire_diffraction(msg)

        if isinstance(msg, AcquireCamera):
            return self._execute_acquire_camera(msg)

        if isinstance(msg, Acquire4D):
            return self._execute_acquire_4d(msg)

        if isinstance(msg, Export4D):
            return self._execute_export_4d(msg)

        if isinstance(msg, Fetch):
            try:
                return self._ctx.read_frames(msg.key, msg.index)
            except KeyError as exc:
                raise RecipeError(f"no stored frames under key {msg.key!r}") from exc

        if isinstance(msg, Stash):
            if self._dry_run:
                return f"dry-run-{msg.prefix}"
            return self._ctx.save_frames(
                msg.prefix,
                list(msg.frames),
                archival=msg.archival,
                observe=msg.observe,
                purpose=self._last_purpose,
            )

        if isinstance(msg, StashFrame):
            if self._dry_run:
                return None if msg.return_frame_ref else f"dry-run-{msg.prefix}"
            series = self._series.get(msg.prefix)
            if series is None:
                series = self._ctx.open_series(msg.prefix, observe=msg.observe)
                self._series[msg.prefix] = series
            receipt = series.append(
                msg.frame,
                purpose=self._last_purpose,
                return_receipt=True,
            )
            frame_ref = getattr(receipt, "frame_ref", None)
            if not isinstance(frame_ref, FrameRef):
                raise RecipeError("a completed streamed append did not return a FrameRef")
            self.archived_frame_refs.append(frame_ref)
            return receipt if msg.return_frame_ref else series.key

        if isinstance(msg, Compute):
            self._computed = True
            out = msg.fn(*msg.args, **dict(msg.kwargs))
            if isinstance(out, (int, float)) and not isinstance(out, bool):
                self.trace[-1]["value"] = float(out)
            return out

        if isinstance(msg, Guard):
            if msg.failed:
                raise GuardFailure(msg.message)
            return None

        if isinstance(msg, Mark):
            return None

        if isinstance(msg, Wait):
            if not self._dry_run and msg.seconds > 0:
                time.sleep(msg.seconds)
            return None

        if isinstance(msg, Scope):
            return self._execute_scope(msg)

        raise RecipeError(f"unknown plan message: {msg!r}")

    def _refuse_past_the_acquisition_budget(self, kind: str) -> None:
        """Every acquisition — scan, exposure, 4D set — is one stop of the budget.

        Checked in a dry run too, and spent there too: a preview whose budget
        never bit would report a plan as previewable that the real run refuses
        half way through.
        """
        if (
            self._acquisition_budget is not None
            and self._acquired_stops >= self._acquisition_budget
        ):
            raise AcquisitionBudgetExceeded(self._acquisition_budget, self._acquired_stops, kind)

    def _refuse_past_the_exposure_budget(self, seconds: float, *, refusing: str) -> None:
        """Beam held on one spot is beam held on one spot, park or exposure.

        A hair of tolerance: forty-five 10 ms parks must fit a 0.45 s budget
        even though 0.44 + 0.01 is not 0.45 in binary.
        """
        if (
            self._exposure_budget_s is not None
            and self.exposed_s + seconds > self._exposure_budget_s * (1.0 + 1e-9)
        ):
            raise ExposureBudgetExceeded(
                self._exposure_budget_s, self.exposed_s, seconds, refusing
            )

    def _execute_acquire(self, msg: Acquire) -> list[Frame]:
        """Execute one scan stop, regardless of how many channels it reads."""
        self._refuse_past_the_acquisition_budget("Acquire")
        self._last_purpose = msg.purpose
        if self._dry_run:
            fov_axis = Axis.fov()
            fov = self._dry_writes.get(fov_axis)
            if fov is None:
                fov = _read_axis(self._mic, fov_axis)
            frames = _synthetic_frames(msg, fov)
        else:
            frames = self._mic.acquire_stem_frames(msg.settings, list(msg.detectors))
        self._acquired_stops += 1
        return frames

    def _execute_acquire_diffraction(self, msg: AcquireDiffraction) -> Frame:
        """One camera exposure. It costs a stop of the budget, like a scan.

        And, unlike a scan, it costs the exposure budget as well: the probe
        stands still for the whole exposure, which is the dose a park deposits
        and the same ledger it spends. A preview holds nothing on the sample
        but still counts both, so an outline reports the beam time the plan
        would ask for.

        An exposure that names a ``position`` deflects the probe and rests it
        there, so it goes through the same :class:`Reach` envelope a park
        does — the displacement from the run's baseline and the exposure as
        the dwell — and is refused before the deflectors move. The position is
        absolute (``DiffractionSettings.position`` is a shift from the
        unshifted centre, never an offset from the baseline), which is why
        ``relative`` is False here and True on a :class:`Park`.
        """
        exposure_s = float(msg.settings.exposure_s)
        if msg.settings.position is not None:
            self._beam_target(msg.settings.position, False, msg.reach, dwell_s=exposure_s)
        self._refuse_past_the_acquisition_budget("AcquireDiffraction")
        self._refuse_past_the_exposure_budget(
            exposure_s, refusing="the exposure before the camera is armed"
        )
        self._last_purpose = msg.purpose
        if self._dry_run:
            frame = _synthetic_diffraction(msg.settings)
        else:
            frame = self._mic.acquire_diffraction(msg.settings)
        self._acquired_stops += 1
        self.exposed_s += exposure_s
        return frame

    def _execute_acquire_camera(self, msg: AcquireCamera) -> Frame:
        """One TEM camera exposure: a stop of the budget, and the exposure as dose.

        A parallel beam rests on the specimen for the whole exposure, so it is
        charged to the exposure budget as a diffraction exposure is.
        """
        exposure_s = float(msg.settings.exposure_s)
        self._refuse_past_the_acquisition_budget("AcquireCamera")
        self._refuse_past_the_exposure_budget(
            exposure_s, refusing="the exposure before the camera is armed"
        )
        self._last_purpose = msg.purpose
        if self._dry_run:
            frame = _synthetic_camera(msg.settings)
        else:
            frame = self._mic.acquire_camera(msg.settings)
        self._acquired_stops += 1
        self.exposed_s += exposure_s
        return frame

    def _execute_acquire_4d(self, msg: Acquire4D) -> FourDSeries:
        """Acquire a 4D set row by row and stream it to the session store as it lands.

        The adapter delivers one scan row at a time
        (``FourDStream``), so the set never sits in memory: each row's frames
        go straight into the series opened here — one key, the stream's
        per-set record in the series' attributes — and the plan gets back a
        ``FourDSeries`` emptied of frames that carries the key, the position
        count and whether the scan finished. Every row is reported as
        progress. A stop is honoured BETWEEN rows: the stream is closed, so
        the adapter charges only the rows it swept; the series is closed
        ``complete=False`` holding the rows it has; the plan receives the
        partial set — and then the stop itself lands before the plan's next
        message, as every stop does, so the plan's own cleanup runs. A set
        interrupted by an error is likewise closed incomplete: 40 of 100 rows
        is worth more than nothing, and a reader must be able to tell.
        """
        self._refuse_past_the_acquisition_budget("Acquire4D")
        self._last_purpose = msg.purpose
        settings = msg.settings
        if self._dry_run:
            if settings.region is None:
                rows = cols = settings.size_px
            else:
                row_slice, col_slice = settings.region.pixel_slice(settings.size_px)
                rows = row_slice.stop - row_slice.start
                cols = col_slice.stop - col_slice.start
            self._acquired_stops += 1
            return FourDSeries(frames=(), scan_shape=(rows, cols), key=f"dry-run-{msg.prefix}")
        stream = self._mic.acquire_4d(settings)
        self._acquired_stops += 1
        rows, cols = stream.scan_shape
        self._refuse_past_the_disk(stream)
        attrs: dict[str, str] = {
            "scan_shape": f"{rows}x{cols}",
            "plane": "diffraction",
            "camera": settings.camera,
        }
        for name, value in stream.record.items():
            if name in attrs:
                continue
            attrs[name] = value if isinstance(value, str) else json.dumps(value, default=str)
        writer = self._ctx.open_series(msg.prefix, observe=msg.observe, attrs=attrs)
        # Named in the step's provenance the moment the file exists, not once
        # it is finished: a set that dies half way through is on disk, flagged
        # incomplete, and the trace has to say where it went. A refusal never
        # reaches here, so "no key" still means "nothing was written".
        self.trace[-1]["key"] = writer.key
        positions = 0
        rows_done = 0
        completed = False
        try:
            with stream:
                for row_index, frames in stream.rows():
                    for frame in frames:
                        writer.append(frame, purpose=self._last_purpose)
                    positions += len(frames)
                    rows_done = row_index + 1
                    self._report_rows(msg, rows_done, rows)
                    if self._stop is not None and self._stop.is_set() and rows_done < rows:
                        # Leaving the `with` closes the stream: the adapter
                        # settles the rows it swept, and no more are taken.
                        self.trace[-1]["stopped_after_rows"] = rows_done
                        break
            completed = rows_done == rows
        finally:
            writer.close(complete=completed)
        self.trace[-1]["rows"] = rows_done
        return FourDSeries(
            frames=(),
            scan_shape=(rows, cols),
            key=writer.key,
            positions=positions,
            complete=completed,
        )

    def _report_rows(self, msg: Msg, row: int, rows: int) -> None:
        """One progress delivery per row of a 4D scan: the row is the unit a
        consumer can act on, and a row of 256 patterns is not a burst."""
        self._last_progress = time.monotonic()
        self._deliver_progress({"seq": self._seq, **msg.audit(), "row": row, "rows": rows})

    # -- beam positioning ------------------------------------------------------

    def _beam_baseline_read(self) -> BeamShift:
        """The run's baseline shift, read once. Backends without beam control
        raise here, which is the right place: before any pattern is planned."""
        if self._beam_baseline is None:
            self._beam_baseline = self._mic.get_beam_shift()
        return self._beam_baseline

    def _beam_target(
        self, shift: BeamShift, relative: bool, reach: Reach | None, *, dwell_s: float | None
    ) -> BeamShift:
        """Resolve a Park/Shift to an absolute shift and check its reach first.

        The refusal happens here, before the adapter is called: a park that
        lands off the reference frame, or dwells longer than the recipe
        allows, is never commanded.
        """
        baseline = self._beam_baseline_read()
        target = baseline.offset(shift.x, shift.y) if relative else shift
        if reach is not None:
            displacement = ((target.x - baseline.x) ** 2 + (target.y - baseline.y) ** 2) ** 0.5
            if reach.max_radius_m is not None and displacement > reach.max_radius_m:
                raise SafetyError(
                    f"beam: proposed park/shift is {displacement * 1e9:.1f} nm from the "
                    f"run's baseline, beyond the {reach.max_radius_m * 1e9:.1f} nm reach — "
                    f"refused before the deflectors moved.{_reason(reach)}"
                )
            if (
                dwell_s is not None
                and reach.max_dwell_s is not None
                and dwell_s > reach.max_dwell_s
            ):
                raise SafetyError(
                    f"beam: proposed dwell of {dwell_s:.3g} s exceeds the "
                    f"{reach.max_dwell_s:.3g} s per-park limit — refused before the "
                    f"exposure.{_reason(reach)}"
                )
        return target

    def _refuse_past_the_disk(self, stream: FourDStream) -> None:
        """Refuse a 4D set the session's disk cannot hold, before the first row.

        The stream is lazy — nothing has been swept or charged yet — so it is
        closed and the refusal carries the arithmetic.
        A float32 pattern per position is what the series writes; the file
        format's own overhead is not counted, so this is a floor, not a
        promise.
        """
        rows, cols = stream.scan_shape
        ny, nx = stream.pattern_shape
        needed = rows * cols * ny * nx * 4
        try:
            free = shutil.disk_usage(self._ctx.datastore.root).free
        except OSError:
            return
        if needed > free:
            stream.close()
            raise RecipeError(
                f"a {rows}x{cols} scan of {ny}x{nx} float32 patterns is "
                f"{needed / 1e9:.2f} GB and the session's disk has {free / 1e9:.2f} GB free "
                f"— refused before the first probe position"
            )

    def _execute_export_4d(self, msg: Export4D) -> dict[str, Any]:
        """Write a stored 4D series as an EMPAD-layout dataset folder."""
        if self._dry_run:
            return {"folder": str(msg.folder), "name": msg.name, "dry_run": True}
        report = export_series(
            self._ctx.datastore,
            msg.key,
            Path(msg.folder),
            name=msg.name,
            ht_v=msg.ht_v,
            mirror=msg.mirror,
            probe_modes=msg.probe_modes,
            niter=msg.niter,
            cluster_folder=msg.cluster_folder,
        )
        out = report.as_dict()
        self.trace[-1]["folder"] = out["folder"]
        return out

    def _execute_park(self, msg: Park) -> None:
        dwell_s = float(msg.dwell_s)
        if dwell_s < 0.0:
            raise SafetyError(f"beam: a park dwell cannot be negative ({dwell_s} s)")
        target = self._beam_target(msg.shift, msg.relative, msg.reach, dwell_s=dwell_s)
        self._refuse_past_the_exposure_budget(
            dwell_s, refusing="the park before the deflectors move"
        )
        if self._dry_run:
            # A preview parks nothing and spends nothing, but it does count:
            # the outline reports how much beam time the plan would ask for.
            self.exposed_s += dwell_s
            return
        self._mic.park_beam(target, dwell_s)
        self.exposed_s += dwell_s

    def _release_beam(self) -> None:
        """Unpark on every exit path. A probe left resting on the sample after
        a stop is the patterning analogue of an axis left where it never was."""
        if self._dry_run or self._beam_baseline is None:
            return
        try:
            if self._mic.is_beam_parked():
                self._mic.unpark_beam()
        except Exception as exc:
            logger.exception("beam unpark failed at the end of the plan")
            self.restore_failures.append(f"beam unpark: {exc}")

    def _release_jog(self) -> None:
        """Stop a jog on every exit path: a stage left moving after the plan ended
        walks the sample away at the rate it was cancelling (DESIGN §3.24)."""
        if self._dry_run or not self._jogging:
            return
        try:
            self._mic.stop_piezo_jog()
            self._jogging = False
        except Exception as exc:
            logger.exception("piezo jog stop failed at the end of the plan")
            self.restore_failures.append(f"piezo jog stop: {exc}")

    def _read_stage_limits(self) -> dict[str, tuple[float, float]]:
        """The column's travel, asked once per run.

        Cached because a survey plan checks before every one of a hundred
        moves, and travel is not going to change between them.
        """
        if self._stage_limits is None:
            try:
                self._stage_limits = dict(self._mic.get_stage_limits())
            except AutoAcemError:
                # A backend that cannot answer leaves the guard inert rather
                # than stopping the run: unknown is not the same as zero.
                self._stage_limits = {}
        return self._stage_limits

    def _guard_stage_move(self, msg: Move) -> None:
        """Refuse a move outside the column's travel, before it is commanded.

        The plans layer's rule is that a bound is checked before the write
        reaches the adapter, and stage moves were the one write it did not
        cover. That mattered once the survey started computing coordinates by
        arithmetic rather than taking them from an operator: a doubling ray
        search doubles its radius until it finds metal, and nothing in that
        arithmetic knows where the stage ends. On an 80-frame budget the
        pattern's own reach runs to tens of metres.

        Axes the column will not report travel for are skipped — unknown is
        not unlimited, but it is also not something this layer can invent.
        """
        limits = self._read_stage_limits()
        if self._motion_policy is not None:
            decision = self._motion_policy.decide(
                msg.position,
                relative=msg.relative,
                current=self._mic.get_stage(),
                axis_limits=limits,
            )
            if not decision.allowed:
                raise SurveySafetyViolation(decision)
            return
        if not limits:
            return
        requested = {
            axis: value for axis, value in msg.position.model_dump().items() if value is not None
        }
        if not requested:
            return
        current = self._mic.get_stage().model_dump() if msg.relative else {}
        for axis, value in requested.items():
            span = limits.get(axis)
            if span is None:
                continue
            target = value + (current.get(axis) or 0.0) if msg.relative else value
            low, high = span
            if low <= target <= high:
                continue
            raise SafetyError(
                f"stage {axis} would go to {target * 1e6:.0f} um, outside the "
                f"column's travel of {low * 1e6:.0f} to {high * 1e6:.0f} um — "
                "the move was refused before it was commanded. Park closer to "
                "the feature, or reduce the search's reach."
            )

    # -- provenance ------------------------------------------------------------

    def _open_intent(self, msg: Intent) -> None:
        self._intent = {
            "index": len(self.provenance),
            "seq": self._seq,
            **msg.audit(),
            "steps": [],
            "verdict": "unverified",
        }
        del self._intent["kind"]
        self.provenance.append(self._intent)
        if self._dry_run:
            return
        try:
            self._ctx.events.emit(_SOURCE, "step.intent", dict(self._intent))
        except Exception:
            logger.exception("intent emit failed; the run continues")

    def _note_step(self, msg: Msg, reply: Any, error: BaseException | None = None) -> None:
        """Record one step, and how it ended, under the intent it serves."""
        if self._intent is None or isinstance(msg, Intent):
            return
        step: dict[str, Any] = {"seq": self._seq, **msg.audit()}
        if error is None:
            if reply is not None:
                step["reply"] = _json_safe(reply)
        else:
            step["error"] = f"{type(error).__name__}: {error}"
            self._fail_intent(error)
        self._intent["steps"].append(step)

    def _fail_intent(self, error: BaseException) -> None:
        if self._intent is None or self._intent["verdict"] == "failed":
            return
        self._intent["verdict"] = "failed"
        self._intent["error"] = f"{type(error).__name__}: {error}"

    # -- the TEM surface ----------------------------------------------------------

    def _read_tem(self, msg: ReadTem) -> Any:
        mic = self._mic
        item = msg.item
        if item == "state":
            return mic.get_tem_state()
        if item == "optical_mode":
            return mic.get_optical_mode().value
        if item == "deflector":
            return mic.get_tem_deflector(str(msg.arg))
        if item == "aperture":
            return mic.get_aperture(str(msg.arg))
        if item == "detector_gain":
            return mic.get_detector_gain(str(msg.arg))
        getter = {
            "column_valves": mic.get_column_valves,
            "screen": mic.get_screen_position,
            "projector_mode": mic.get_projector_mode,
            "objective_lens_mode": mic.get_objective_lens_mode,
            "magnification": mic.get_magnification,
            "magnifications": mic.list_magnifications,
            "camera_lengths": mic.list_camera_lengths,
            "camera_length": mic.get_camera_length,
            "beam_diameter": mic.get_beam_diameter,
            "spot_size_index": mic.get_spot_size_index,
            "defocus": mic.get_defocus,
            "beam_stop": mic.get_beam_stop,
            "blanked": mic.is_beam_blanked,
            "screen_current": mic.measure_screen_current,
            "vacuum": mic.get_vacuum_state,
            "field_of_view": mic.get_field_of_view,
            "paused_probe": mic.get_paused_probe_position,
        }[item]
        return getter()

    def _write_tem(self, msg: SetTem) -> None:
        mic = self._mic
        control, value = msg.control, msg.value
        if control == "column_valves":
            mic.set_column_valves(bool(value))
        elif control == "screen":
            mic.set_screen_inserted(bool(value))
        elif control == "projector_mode":
            mic.set_projector_mode(str(value))
        elif control == "objective_lens_mode":
            mic.set_objective_lens_mode(str(value))
        elif control == "magnification":
            mic.set_magnification(str(value))
        elif control == "beam_diameter":
            mic.set_beam_diameter(float(value))
        elif control == "spot_size_index":
            mic.set_spot_size_index(int(value))
        elif control == "defocus":
            mic.set_defocus(float(value))
        elif control == "camera_length":
            mic.set_camera_length(float(value))
        elif control == "beam_stop":
            mic.set_beam_stop(str(value))
        elif control == "optical_mode":
            mic.set_optical_mode(OpticalMode(str(value)))
        elif control == "field_of_view":
            mic.set_field_of_view(float(value))
        elif control == "detector_gain":
            mic.set_detector_gain(str(msg.target), float(value))
        elif control == "paused_probe":
            x, y = value
            mic.set_paused_probe_position(float(x), float(y))
        else:  # "aperture" — SetTem validated the vocabulary
            mic.set_aperture(str(msg.target), None if value is None else str(value))

    def _read_pair(self, target: str) -> tuple[float, float]:
        if target.startswith("aperture."):
            mechanism = target.split(".", 1)[1]
            position = self._mic.get_aperture(mechanism).position_m
            if position is None:
                raise AdapterError(f"the {mechanism} aperture reports no position to step from")
            return position
        return self._mic.get_tem_deflector(target)

    def _execute_deflect(self, msg: Deflect) -> dict[str, tuple[float, float]]:
        """Bound the step, then write it; the column's own before and after come back."""
        dx, dy = float(msg.dx), float(msg.dy)
        if not (math.isfinite(dx) and math.isfinite(dy)) or max(abs(dx), abs(dy)) > msg.max_step:
            k, unit = msg.unit_scale, f" {msg.unit}" if msg.unit else ""
            raise SafetyError(
                f"{msg.target} step ({dx * k:g}, {dy * k:g}){unit} exceeds the per-step cap of "
                f"{msg.max_step * k:g}{unit} — refused before the write"
                + (f" ({msg.reason})" if msg.reason else "")
            )
        before = self._read_pair(msg.target)
        if self._dry_run:
            return {"before": before, "after": before}
        x, y = before[0] + dx, before[1] + dy
        if msg.target.startswith("aperture."):
            self._mic.set_aperture_position(msg.target.split(".", 1)[1], x, y)
        else:
            self._mic.set_tem_deflector(msg.target, x, y)
        return {"before": before, "after": self._read_pair(msg.target)}

    def _check_stage_bound(self, msg: Move) -> None:
        """A move's own caps (``Move.bound``), before anything is commanded."""
        bound = msg.bound
        if bound is None:
            return
        requested = {k: v for k, v in msg.position.model_dump().items() if v is not None}
        current = self._mic.get_stage().model_dump()
        why = f" ({bound.reason})" if bound.reason else ""
        for axis in ("x", "y", "z"):
            if axis not in requested or bound.max_step_m is None:
                continue
            here = current.get(axis)
            step = requested[axis] if msg.relative else requested[axis] - (here or 0.0)
            if not msg.relative and here is None:
                raise SafetyError(
                    f"stage {axis} is not reported, so an absolute move's step is unknown"
                )
            if not (abs(step) <= bound.max_step_m):
                raise SafetyError(
                    f"stage {axis} step of {step * 1e6:.2f} um exceeds the per-move cap of "
                    f"{bound.max_step_m * 1e6:.1f} um — refused before the move{why}"
                )
        for axis in ("alpha", "beta"):
            if axis not in requested or bound.max_tilt_rad is None:
                continue
            target = requested[axis]
            if msg.relative:
                target += current.get(axis) or 0.0
            if not (abs(target) <= bound.max_tilt_rad + 1e-12):
                raise SafetyError(
                    f"{axis} would go to {math.degrees(target):.2f} deg, outside the "
                    f"authorised +-{math.degrees(bound.max_tilt_rad):.1f} deg — refused before "
                    f"the move{why}"
                )

    def _execute_set(self, msg: Set) -> None:
        axis = msg.axis
        if msg.semantics == "delta":
            target = _read_axis(self._mic, axis) + msg.value
        else:
            target = msg.value
        self._check_bound(axis, target, msg.bound)
        if self._dry_run:
            self._dry_writes[axis] = target
            return
        _write_axis(self._mic, axis, target)

    def _execute_scope(self, msg: Scope) -> None:
        if msg.action == "open":
            base = {axis: _read_axis(self._mic, axis) for axis in msg.touches}
            for axis, value in base.items():
                self._baseline.setdefault(_physical(axis), value)
            self._scopes.append((msg.label, base))
            return
        if not self._scopes:
            raise RecipeError("plan closed a scope that was never opened")
        if msg.label and self._scopes[-1][0] != msg.label:
            # A positional close of a mismatched label pops somebody else's
            # scope and strands this one's axes.
            raise RecipeError(
                f"plan closed scope {msg.label!r} while {self._scopes[-1][0]!r} "
                "was innermost; scopes must nest"
            )
        self._close_one_scope()

    # -- mechanisms ----------------------------------------------------------

    def _check_bound(self, axis: Axis, target: float, bound: Bound | None) -> None:
        if bound is None:
            return
        if (bound.lo is not None and target < bound.lo) or (
            bound.hi is not None and target > bound.hi
        ):
            raise SafetyError(
                f"{axis.label}: proposed {target:.4g} is outside "
                f"[{bound.lo}, {bound.hi}] — refused before the write."
                f"{_reason(bound)}"
            )
        if bound.max_excursion is not None:
            origin = self._baseline.get(_physical(axis))
            if origin is None:
                origin = self._baseline.setdefault(
                    _physical(axis), _read_axis(self._mic, axis)
                )
            if abs(target - origin) > bound.max_excursion:
                raise SafetyError(
                    f"{axis.label}: proposed {target:.4g} is "
                    f"{abs(target - origin):.4g} from the baseline, beyond the "
                    f"{bound.max_excursion:.4g} excursion bound — refused "
                    f"before the write.{_reason(bound)}"
                )

    def _close_one_scope(self) -> None:
        if not self._scopes:
            return
        label, base = self._scopes.pop()
        if self._dry_run:
            # The gate goes AFTER the pop so the stack still unwinds. A preview
            # wrote nothing, so it has nothing to put back — and _write_axis on
            # a stage axis is a real move with settle time, from a button whose
            # tooltip promises the column is not touched.
            return
        stage_restore: dict[str, float] = {}
        for axis, value in base.items():
            # Earned by the physical axis: earning A1.x must not silently
            # suppress the restore of A1.y or any other control sharing its
            # keep_field, and a scope listing the same axis for a `step`
            # restore must not undo what the plan inside it earned.
            if axis.restore != "step" or _physical(axis) in self._earned_axes:
                continue
            if axis.kind == "stage":
                if axis.name is None:
                    self.restore_failures.append(f"{axis.label} ({label}): stage axis has no name")
                else:
                    stage_restore[axis.name] = value
                continue
            try:
                _write_axis(self._mic, axis, value)
            except Exception as exc:
                logger.exception("scope restore failed for %s", axis.label)
                self.restore_failures.append(f"{axis.label} ({label}): {exc}")
        if stage_restore:
            try:
                self._mic.move_stage(StagePosition(**stage_restore))
            except Exception as exc:
                restored_axes = ", ".join(f"stage.{name}" for name in stage_restore)
                logger.exception("scope restore failed for %s", restored_axes)
                self.restore_failures.append(f"{restored_axes} ({label}): {exc}")

    def _close_all_series(self) -> None:
        """Close every streamed series, flagging the ones that did not finish.

        40 of 100 tiles is worth more than nothing — but only if the reader can
        tell which it is holding.
        """
        complete = self._finished_normally
        for prefix, series in self._series.items():
            try:
                series.close(complete=complete)
            except Exception as exc:
                logger.exception("closing series %s failed", prefix)
                self.restore_failures.append(f"series {prefix}: {exc}")
        self._series.clear()

    def _close_all_scopes(self) -> None:
        while self._scopes:
            self._close_one_scope()

    def _report(self, msg: Msg) -> None:
        """Progress. Scalars only, rate-limited, and never able to perturb the
        run — the EventBus already isolates subscriber failures."""
        payload = {"seq": self._seq, **msg.audit()}
        if isinstance(msg, Mark):
            if self._dry_run:
                # A preview is not a run: it must not write to the audit log.
                self._deliver_progress(payload)
                return
            try:
                self._ctx.events.emit(_SOURCE, "step.progress", payload)
            except Exception:
                logger.exception("progress emit failed; the run continues")
            self._deliver_progress(payload)
            return
        now = time.monotonic()
        if now - self._last_progress >= _PROGRESS_MIN_INTERVAL_S:
            self._last_progress = now
            self._deliver_progress(payload)

    def _deliver_progress(self, payload: dict[str, Any]) -> None:
        if self._progress is None:
            return
        try:
            self._progress(payload)
        except Exception:
            logger.exception("progress callback failed; the run continues")

    def _deliver_step_observation(self, msg: Msg, reply: Any) -> None:
        """Publish a completed step without handing out archival authority.

        This is an observation-plane seam for in-process viewers.  It runs
        only after the effect completed and is best-effort. A
        :class:`Compute` view carries its label but none of the real callable
        inputs, which may include opaque archival receipts. A
        :class:`StashFrame` reply is replaced with ``None`` because the real
        append receipt belongs only to the plan that requested it, and a
        :class:`FourDSeries` is handed over emptied: the viewer needs the scan
        shape and the key, and deep-copying a whole 4D dataset per step would
        cost megabytes for pixels already on disk under that key.
        """
        if self._observe_step is None:
            return
        try:
            if isinstance(msg, Compute):
                visible_msg = Compute(label=msg.label, fn=_observer_compute_noop)
                visible_reply = deepcopy(reply)
            elif isinstance(reply, FourDSeries):
                visible_msg, visible_reply = deepcopy(msg), replace(reply, frames=())
            else:
                visible_msg, visible_reply = deepcopy(
                    (msg, None if isinstance(msg, StashFrame) else reply)
                )
            self._observe_step(visible_msg, visible_reply)
        except Exception:
            logger.exception("step observer failed; the run continues")


__all__ = ["PlanDriver"]
