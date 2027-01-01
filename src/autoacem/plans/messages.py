"""The plan protocol: what a plan may intend, expressed as values.

A *plan* is a generator that **yields what it intends to do** and is **sent
back what happened**. It holds no ``Microscope``, no ``DataStore`` and no
``EventBus``: every effect is a message the driver sees *before* it happens.

That single property is the whole point. Because the driver interprets each
intent, stop, progress, pre-write bounds, scope restore, audit and the
observation harvest are one line each in one loop — instead of seven features
bolted onto six hand-written recipe bodies. It holds for plans written next
year as well as the ones written today.

Composition is Python's own ``yield from``. There is no combinator algebra and
no DSL: a plan branches on the number it just measured, which is exactly what
a hill climb needs and exactly what a declarative plan cannot do.

``Checkpoint`` — the operator-confirmation message that makes a plan a
*semi-automatic* workflow (DESIGN.md §4.0, the suspend/takeover/resume
red line) — is deliberately absent here.
It needs an interpreter that can park a run and resume it.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, TypeVar

from ..errors import AutoAcemError, RecipeError
from ..instrument.microscope import BEAM_SHIFT_CONTROLS
from ..instrument.types import BeamShift, StagePosition

if TYPE_CHECKING:
    from ..instrument.types import (
        CameraSettings,
        DiffractionSettings,
        FourDSettings,
        Frame,
        ScanSettings,
    )

T = TypeVar("T")


class Stopped(AutoAcemError):
    """A cooperative stop, thrown *into* the plan so its cleanup can run.

    Not a failure: the operator asked. What a stopped run keeps is decided by
    the engine from the axes the plan actually earned — an electron-microscopy
    session keeps as much real data as it honestly can.
    """


class GuardFailure(RecipeError):
    """A tuning guard tripped: the walk was not tracking signal.

    Latched by the driver. A plan may catch it to add context and re-raise,
    but may not swallow it and keep going — which is what makes
    keeping a walk on a flat metric (a stigmator driven far off by noise)
    unreachable through composition rather than merely unlikely.
    """


@dataclass(frozen=True)
class Axis:
    """One controllable scalar, as a value.

    Replaces the four setter verbs hand-typed across the recipes
    (``set_defocus`` / ``set_control_value`` / ``move_stage`` /
    ``set_field_of_view``) with something a step can be parameterized by — the
    reason one ``hill_climb`` can drive defocus and A1 alike.

    ``restore`` answers "who puts this axis back", which today has four ad-hoc
    answers spread across six files:

    * ``engine`` — leave it to the engine's end-of-run restore.
    * ``step``   — the enclosing :class:`Scope` writes it back.
    * ``keep``   — the plan earned it; it is promoted into ``keep_on_success``.
    """

    kind: Literal["defocus", "control", "stage", "fov", "camera_length", "blanker"]
    name: str | None = None
    restore: Literal["engine", "step", "keep"] = "engine"

    @classmethod
    def defocus(cls, *, restore: str = "engine") -> Axis:
        return cls(kind="defocus", restore=restore)  # type: ignore[arg-type]

    @classmethod
    def fov(cls, *, restore: str = "engine") -> Axis:
        return cls(kind="fov", restore=restore)  # type: ignore[arg-type]

    @classmethod
    def camera_length(cls, *, restore: str = "engine") -> Axis:
        return cls(kind="camera_length", restore=restore)  # type: ignore[arg-type]

    @classmethod
    def control(cls, name: str, *, restore: str = "engine") -> Axis:
        return cls(kind="control", name=name, restore=restore)  # type: ignore[arg-type]

    @classmethod
    def stage(cls, name: str, *, restore: str = "engine") -> Axis:
        return cls(kind="stage", name=name, restore=restore)  # type: ignore[arg-type]

    @classmethod
    def blanker(cls, *, restore: str = "engine") -> Axis:
        """The blanker as a scalar: 1.0 blanked, 0.0 open.

        Exists so a plan can EARN the blanker. :class:`Blank` stays the way a
        plan switches it; this axis is how a workflow that ends with the beam
        deliberately blanked (``recipes.approach_roi``) keeps it blanked when
        the engine restores everything else — on a stop as well as on success.
        """
        return cls(kind="blanker", restore=restore)  # type: ignore[arg-type]

    @property
    def label(self) -> str:
        return f"{self.kind}.{self.name}" if self.name else self.kind

    @property
    def keep_field(self) -> str:
        """The ``_KEEPABLE_FIELDS`` name (engine.py) this axis earns."""
        if self.kind == "control" and self.name in BEAM_SHIFT_CONTROLS:
            # The beam shift rides in the typed snapshot().beam_shift field,
            # not in extra["aberrations"] with the corrector — so earning it
            # must claim its own keep field, or a stopped drift correction
            # would claim the corrector state instead.
            return "beam_shift"
        return {
            "defocus": "defocus_m",
            "control": "aberrations",
            "stage": "stage",
            "fov": "field_of_view_m",
            "camera_length": "camera_length_m",
            "blanker": "is_beam_blanked",
        }[self.kind]


@dataclass(frozen=True)
class Bound:
    """A hard limit checked **before** the write reaches the adapter.

    This is what ``stigmate`` lacked: its excursion bound was evaluated after
    the walk finished, so a runaway A1 was applied to the column and only then
    discovered. A refusal that arrives after the command is not a refusal.

    ``max_excursion`` is measured from the axis's baseline — the first value
    the driver read for it in this run.
    """

    lo: float | None = None
    hi: float | None = None
    max_excursion: float | None = None
    #: Operator-facing sentence appended to the refusal. A bound is a runaway
    #: backstop, so when it does fire the person reading the message needs the
    #: recipe's words, not the driver's arithmetic.
    reason: str = ""


@dataclass(frozen=True)
class Msg:
    """Base class. ``audit()`` is the only projection that reaches the bus."""

    def audit(self) -> dict[str, Any]:
        """JSON-safe projection for the EventBus / JSONL sink.

        Never ndarrays: arrays must not reach the audit log
        (DESIGN.md §1, item 5 — the live sink bypasses the EventBus for
        exactly this reason).
        """
        return {"kind": type(self).__name__}


#: A plan yields ``Msg``, is sent back that message's result, and returns ``T``.
#: ``yield from`` is the entire composition operator.
Plan: TypeAlias = Generator[Msg, Any, T]


@dataclass(frozen=True)
class Read(Msg):
    """Read one axis. Returns ``float``. Also establishes its baseline."""

    axis: Axis

    def audit(self) -> dict[str, Any]:
        return {"kind": "Read", "axis": self.axis.label}


@dataclass(frozen=True)
class Set(Msg):
    """Write one axis. Returns ``None``.

    ``semantics`` follows Swift's four-way control model: ``absolute`` writes the value, ``delta``
    offsets from the live value, ``confirm`` writes then reads back until it
    lands within ``tolerance``, and ``inform`` updates bookkeeping without
    driving the column (so the driver never replays it on a scope close).
    Only ``absolute`` and ``delta`` are implemented today; the others are
    accepted and executed as ``absolute`` so plans can already say what they
    mean.
    """

    axis: Axis
    value: float
    semantics: Literal["absolute", "delta", "confirm", "inform"] = "absolute"
    bound: Bound | None = None

    def audit(self) -> dict[str, Any]:
        return {
            "kind": "Set",
            "axis": self.axis.label,
            "value": float(self.value),
            "semantics": self.semantics,
        }


@dataclass(frozen=True)
class ReadStage(Msg):
    """Read the whole stage position. Returns :class:`StagePosition`.

    One command for all five axes, for the same reason :class:`Move` writes
    them together.
    """

    def audit(self) -> dict[str, Any]:
        return {"kind": "ReadStage"}


@dataclass(frozen=True)
class ReadStageLimits(Msg):
    """Ask the column how far the stage travels, per axis, in SI.

    The counterpart to the driver's refusal. A plan that computes stage
    coordinates by arithmetic - a search that doubles its radius, a sweep
    that spans a millimetre either side of an anchor - can either walk into
    the end of the travel and be refused, or ask first and clip its own
    ambition. Being refused mid-run is correct and safe; clipping is kinder,
    and lets the run report that it covered less ground than it was asked to
    rather than failing.

    Returns a mapping of axis name to ``(low, high)``. Axes the backend
    cannot answer for are absent, and a plan must read absent as "do not
    clip", never as "no limit".
    """

    def audit(self) -> dict[str, Any]:
        return {"kind": "ReadStageLimits"}


@dataclass(frozen=True)
class ReadSurveyContract(Msg):
    """Read the immutable site-owned survey contract, or ``None``."""

    def audit(self) -> dict[str, Any]:
        return {"kind": "ReadSurveyContract"}


@dataclass(frozen=True)
class Move(Msg):
    """Move the stage, possibly several axes at once. Returns ``None``.

    Deliberately not expressed as several :class:`Set` messages: a stage move
    is one vendor command and one wire round trip, and splitting a tile step
    into an x-move and a y-move would double the round trips of every atlas
    (the adapter round-trip budget, DESIGN.md §4.0).
    """

    position: StagePosition
    relative: bool = False
    #: Checked by the driver before the move is commanded (the TEM surface's
    #: step and tilt caps); ``None`` leaves only the column's travel guard.
    bound: StageBound | None = None

    def audit(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": "Move",
            "relative": self.relative,
            "axes": {
                name: value
                for name, value in self.position.model_dump().items()
                if value is not None
            },
        }
        if self.bound is not None:
            out["bound"] = {
                "max_step_m": self.bound.max_step_m,
                "max_tilt_rad": self.bound.max_tilt_rad,
            }
        return out


@dataclass(frozen=True)
class StageBound:
    """Per-move caps on a stage move, checked before it is commanded.

    ``max_step_m`` caps each translation axis of one move — relative offsets,
    or the distance from the current position for an absolute one — because
    AutoScript has no stop for a move in progress: what cannot be
    stopped is kept small. ``max_tilt_rad`` caps |alpha| and |beta| where the
    move lands, the tilt range the operator allows.
    """

    max_step_m: float | None = None
    max_tilt_rad: float | None = None
    #: Operator-facing sentence appended to the refusal.
    reason: str = ""


@dataclass(frozen=True)
class Reach(Bound):
    """How far the probe may be deflected from the run's baseline shift.

    The beam-positioning counterpart of :class:`Bound`, checked before the
    deflector write. Two limits, both from the run's own baseline shift (the
    first ``ReadBeam`` of the run, or the shift the driver reads when the
    first park arrives): ``max_radius_m`` bounds the *displacement* of a park
    or shift, and ``max_dwell_s`` bounds one park's exposure. A pattern is
    authored on a reference frame, so the honest reach is that frame's half
    width — a park that would land off the picture is a park nobody drew.
    """

    max_radius_m: float | None = None
    max_dwell_s: float | None = None


@dataclass(frozen=True)
class ReadBeam(Msg):
    """Read the beam shift. Returns :class:`BeamShift`. Establishes the baseline."""

    def audit(self) -> dict[str, Any]:
        return {"kind": "ReadBeam"}


@dataclass(frozen=True)
class Shift(Msg):
    """Re-centre the scan frame on ``shift``. Returns ``None``.

    One command for both deflector axes, for the reason :class:`Move` writes
    the stage axes together. ``relative`` offsets from the run's *baseline*
    shift (not the live one), so a plan can author every point on its
    reference frame and never accumulate rounding — which is also what makes
    the driver's :class:`Reach` check mean the same thing on every message.
    """

    shift: BeamShift
    relative: bool = True
    reach: Reach | None = None

    def audit(self) -> dict[str, Any]:
        return {
            "kind": "Shift",
            "x_m": float(self.shift.x),
            "y_m": float(self.shift.y),
            "relative": self.relative,
        }


@dataclass(frozen=True)
class Park(Msg):
    """Hold the probe at one point for ``dwell_s``. Returns ``None``.

    The FIB's spot mode with an exposure timer (DESIGN §3.12), and the atom
    of every pattern: a point is one park, a path is parks along it, an area
    is parks on a pitch. The driver checks the :class:`Reach` and the run's
    exposure budget *before* the deflectors move, times nothing itself (the
    adapter owns the dwell so the twin can pace it), and always unparks the
    beam when the plan ends — stopped, failed or finished.

    The blanker is not implied. A park under a blanked beam deposits nothing
    and is what a plan uses to *move* between pattern elements; a plan that
    wants dose says so with :class:`Blank`.
    """

    shift: BeamShift
    dwell_s: float
    relative: bool = True
    reach: Reach | None = None

    def audit(self) -> dict[str, Any]:
        return {
            "kind": "Park",
            "x_m": float(self.shift.x),
            "y_m": float(self.shift.y),
            "dwell_s": float(self.dwell_s),
            "relative": self.relative,
        }


@dataclass(frozen=True)
class Unpark(Msg):
    """Release the probe: the shift goes back to where the parks began. Returns ``None``.

    Explicit so a plan can scan between pattern passes (a witness frame
    after each cycle); the driver also does it unasked at the end of the
    run, so forgetting it cannot leave a probe drilling the sample.
    """

    def audit(self) -> dict[str, Any]:
        return {"kind": "Unpark"}


@dataclass(frozen=True)
class ReadBlanker(Msg):
    """Read the blanker. Returns ``True`` when the beam is blanked.

    So a step that blanks for its own purposes can put the blanker back the
    way it found it, instead of guessing that the plan wanted the beam on.
    """

    def audit(self) -> dict[str, Any]:
        return {"kind": "ReadBlanker"}


@dataclass(frozen=True)
class Blank(Msg):
    """Blank (``True``) or unblank (``False``) the beam. Returns ``None``.

    The dose switch, as a message the driver sees. The engine's snapshot
    already restores the blanker at the end of a run; this exists so a plan
    can move a parked probe between elements without exposing the path.
    """

    blanked: bool

    def audit(self) -> dict[str, Any]:
        return {"kind": "Blank", "blanked": self.blanked}


@dataclass(frozen=True)
class ReadPiezo(Msg):
    """Read the piezo stage. Returns a :class:`~autoacem.instrument.types.PiezoState`."""

    def audit(self) -> dict[str, Any]:
        return {"kind": "ReadPiezo"}


@dataclass(frozen=True)
class Jog(Msg):
    """Jog the piezo stage at a constant velocity, stage axes, m/s. Returns ``None``.

    A running jog is REPLACED without a stop between — how a tracker updates
    its velocity between frames (DESIGN §3.24). ``max_speed_m_per_s`` is the
    plan's own bound, checked before anything moves: drift runs at pm/s to
    nm/s, so a jog asked at many times the bound is a sign error or a fit
    gone wrong, and the stage is the wrong place to find out. The driver
    stops the jog on EVERY exit path — finished, failed, stopped — as it
    unparks a parked probe; a plan stops it itself only to keep running
    afterwards with the stage still. Skipped in a preview.
    """

    vx_m_per_s: float
    vy_m_per_s: float
    max_speed_m_per_s: float
    reason: str = ""

    def audit(self) -> dict[str, Any]:
        return {
            "kind": "Jog",
            "vx_m_per_s": self.vx_m_per_s,
            "vy_m_per_s": self.vy_m_per_s,
            "max_speed_m_per_s": self.max_speed_m_per_s,
        }


@dataclass(frozen=True)
class StopJog(Msg):
    """Stop jogging the piezo stage; it stays where the jog left it. Returns ``None``."""

    def audit(self) -> dict[str, Any]:
        return {"kind": "StopJog"}


@dataclass(frozen=True)
class ReadDetector(Msg):
    """Read one whole detector's insertion. Returns ``"inserted"``, ``"retracted"``
    or the column's own word for anything else (``Microscope.get_detector_insertion``).
    """

    detector: str

    def audit(self) -> dict[str, Any]:
        return {"kind": "ReadDetector", "detector": self.detector}


@dataclass(frozen=True)
class InsertDetector(Msg):
    """Insert (``True``) or retract (``False``) one whole detector. Returns ``None``.

    Nothing to undo in the plan: the engine's snapshot carries every
    detector's insertion and puts it back at the end of the run, exactly as it
    does the blanker, so a plan inserts what it needs and walks away.
    """

    detector: str
    inserted: bool = True

    def audit(self) -> dict[str, Any]:
        return {"kind": "InsertDetector", "detector": self.detector, "inserted": self.inserted}


@dataclass(frozen=True)
class Acquire(Msg):
    """One scan. Returns ``list[Frame]``, one per detector, order preserved.

    ``purpose`` is provenance, not behaviour: it labels why this frame exists
    so the observation plane can tell a 48-probe tuning walk from the witness
    frame that ends it. ``"reconnaissance"`` is the fifth member and the
    newest: a frame acquired to DECIDE something — which route
    ``recipes.measure_drift`` takes — and therefore the one frame in a run
    that may have been spent on a route the plan did not take. It is a member
    of its own for exactly that reason; a reader who cannot tell it from the
    series cannot tell what the decision cost.
    """

    settings: ScanSettings
    detectors: tuple[str, ...]
    purpose: Literal["probe", "series", "witness", "survey", "reconnaissance"] = "series"

    def audit(self) -> dict[str, Any]:
        return {
            "kind": "Acquire",
            "detectors": list(self.detectors),
            "size_px": self.settings.size_px,
            "dwell_time_s": self.settings.dwell_time_s,
            "purpose": self.purpose,
        }


@dataclass(frozen=True)
class AcquireDiffraction(Msg):
    """One stationary-probe exposure on a camera. Returns a ``Frame``.

    The diffraction-plane sibling of :class:`Acquire`, and interruptible for
    the same reason: a stop must be able to land before the next exposure.
    It spends a stop of the run's acquisition budget like a scan does, and —
    because the probe stands still for the whole exposure, which is what a
    :class:`Park` deposits — the run's exposure budget as well.
    ``purpose`` is provenance, not behaviour — it labels why this pattern
    exists so the observation plane can tell a tuning Ronchigram from the CBED
    that recorded a result.

    ``reach`` bounds ``settings.position`` the way it bounds a :class:`Park`,
    and for the same reason: an exposure at an absolute shift deflects the
    probe and rests it there, so the displacement from the run's baseline and
    the exposure itself are checked before the deflectors move. It applies
    only when ``settings.position`` is given — an exposure that leaves the
    probe where it is deflects nothing and asks nothing of the envelope.
    """

    settings: DiffractionSettings
    purpose: Literal["probe", "series", "witness", "survey"] = "series"
    reach: Reach | None = None

    def audit(self) -> dict[str, Any]:
        return {
            "kind": "AcquireDiffraction",
            "camera": self.settings.camera,
            "exposure_s": float(self.settings.exposure_s),
            "purpose": self.purpose,
            "reach": None
            if self.reach is None
            else {
                "max_radius_m": self.reach.max_radius_m,
                "max_dwell_s": self.reach.max_dwell_s,
            },
        }


@dataclass(frozen=True)
class AcquireCamera(Msg):
    """One TEM exposure on a camera, the image or the pattern. Returns a ``Frame``.

    The TEM sibling of :class:`AcquireDiffraction` (DESIGN §3.29). It spends
    a stop of the acquisition budget, and the exposure budget too, because a
    parallel beam rests on the specimen for the whole exposure. The backend
    refuses the Ceta in diffraction without a measured low current; the policy above
    the adapter refuses it earlier still (``tem.commands``).
    """

    settings: CameraSettings
    purpose: Literal["probe", "series", "witness", "survey", "reconnaissance"] = "series"

    def audit(self) -> dict[str, Any]:
        return {
            "kind": "AcquireCamera",
            "camera": self.settings.camera,
            "exposure_s": float(self.settings.exposure_s),
            "binning": int(self.settings.binning),
            "purpose": self.purpose,
        }


@dataclass(frozen=True)
class Acquire4D(Msg):
    """One small scan into the diffraction plane. Returns a ``FourDSeries``.

    The driver streams the set to the session store as it comes back and puts
    the key on the returned series: a 4D dataset belongs on disk under a key
    the run owns, not in a plan's local variable. ``prefix`` names the key.
    """

    settings: FourDSettings
    prefix: str = "fourd"
    purpose: Literal["probe", "series", "witness", "survey"] = "series"
    #: Bank one observation record per *pattern*. Off by default: the
    #: observation plane's unit is one (state, image) pair, and every pattern
    #: of a 4D set shares one state — 128x128 byte-identical state records is
    #: 19 MiB of log for one acquisition. The set itself is on disk under its
    #: own key either way, so nothing is lost; a recipe that genuinely wants a
    #: record per position asks for it.
    observe: bool = False

    def audit(self) -> dict[str, Any]:
        return {
            "kind": "Acquire4D",
            "camera": self.settings.camera,
            "size_px": self.settings.size_px,
            "dwell_time_s": float(self.settings.dwell_time_s),
            "prefix": self.prefix,
            "purpose": self.purpose,
        }


@dataclass(frozen=True)
class Export4D(Msg):
    """Export a stored 4D series in the EMPAD's layout. Returns the export report as a dict.

    The driver executes it against the run's own store (``data/empad_export``):
    a plan names the key and where the dataset folder goes, and never touches
    the store itself. ``ht_v`` is DECLARED by the plan, like the probe current:
    the instrument interface has no high-tension reader, and PtyRAD needs the value in its
    parameter file.
    """

    key: str
    folder: Path
    name: str
    ht_v: float
    mirror: bool = True
    probe_modes: int = 10
    niter: int = 600
    cluster_folder: str | None = None

    def audit(self) -> dict[str, Any]:
        return {
            "kind": "Export4D",
            "key": self.key,
            "folder": str(self.folder),
            "name": self.name,
            "mirror": self.mirror,
        }


@dataclass(frozen=True)
class Stash(Msg):
    """Store frames and record the key on the run. Returns the key ``str``.

    ``observe=False`` marks derived products (montages): their pixels
    duplicate frames already banked and their state label is synthesized, so
    they are not genuine (state, image) observations.
    """

    prefix: str
    frames: Sequence[Frame]
    archival: bool = True
    observe: bool = True

    def audit(self) -> dict[str, Any]:
        return {
            "kind": "Stash",
            "prefix": self.prefix,
            "frames": len(self.frames),
            "archival": self.archival,
        }


@dataclass(frozen=True)
class StashFrame(Msg):
    """Append one frame to an open archival series.

    The streaming counterpart of :class:`Stash`. Peak RAM is one frame rather
    than the whole series, and — the reason it exists — a series whose run is
    stopped or fails is closed ``complete=False`` by the driver instead of
    being lost, or worse, handed to a reader as though it had finished.

    The plan does not open or close anything: it says which series a frame
    belongs to, and the driver owns the writer's lifetime, exactly as it owns
    scope unwinding.

    By default the reply is the historical series key string. With
    ``return_frame_ref=True``, a normal driver returns an opaque receipt for
    the successful append. Its ``frame_ref`` exposes the archival
    :class:`~autoacem.observation.records.FrameRef`; an outline returns
    ``None`` rather than inventing a receipt.
    """

    prefix: str
    frame: Frame
    observe: bool = True
    #: Opt in to the actual archival append receipt; the default is the
    #: backward-compatible series key string.
    return_frame_ref: bool = False

    def audit(self) -> dict[str, Any]:
        return {"kind": "StashFrame", "prefix": self.prefix}


@dataclass(frozen=True)
class Fetch(Msg):
    """Read frames already stored in the session. Returns ``list[Frame]``.

    The reference a pattern was drawn on is a stored frame, not a fresh
    acquisition: a plan that compiles on it asks for it here, so the
    driver's audit shows which frame the geometry came from. ``index``
    ``None`` returns the whole series. Executed in dry runs too — a preview
    needs the frame's geometry, and reading the store touches no
    instrument. A missing key is a RecipeError.
    """

    key: str
    index: int | None = None

    def audit(self) -> dict[str, Any]:
        return {"kind": "Fetch", "key": self.key, "index": self.index}


@dataclass(frozen=True)
class Compute(Msg):
    """Evaluate a **pure** function and record its result. Returns its value.

    Recording is the point: it materializes the metric history that the
    notebooks hand-roll in every tuning cell, so a live sparkline and a
    post-hoc convergence trace cost the plan nothing.

    The callable is an escape hatch — a plan author *can* close over a
    ``Microscope`` inside it and bypass every guarantee this protocol makes.
    That is accepted deliberately while plans are written only by us; see the
    red line in docs/DESIGN.md §4.0. Locking it to a registry is the move when
    MCP exposure lands.
    """

    label: str
    fn: Callable[..., Any]
    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = field(default_factory=dict)

    def audit(self) -> dict[str, Any]:
        return {"kind": "Compute", "label": self.label}


@dataclass(frozen=True)
class Earn(Msg):
    """Declare that the plan has applied a result worth keeping. Returns ``None``.

    Earning is deliberately explicit and late. Writing to an axis does not
    earn it: a tuning walk writes dozens of candidates it has not validated,
    and a run stopped mid-walk must not keep one of them just because it was
    the last thing written. Only a plan that has passed its guards and applied
    its chosen result says so — which is why only two steps emit it:
    :func:`~autoacem.plans.steps.commit`, which applies a tuning walk's chosen
    setpoint, and :func:`~autoacem.plans.steps.correct_drift`, which applies a
    drift correction it has just measured.

    The engine keeps ``keep_on_success & earned`` when a run is stopped, so
    this message is what separates "the autofocus finished and you stopped the
    workflow afterwards" from "you stopped the autofocus half way".

    **What the engine keeps is not always what was earned**, and the
    difference is a constraint on the plans that emit this. A keep field that
    is one number round-trips through ``earned_values``
    (``driver.SCALAR_KEEP_FIELDS``) and the engine restores exactly the value
    the plan committed. A field that is not — ``beam_shift`` (a pair),
    ``stage`` (up to six axes), ``aberrations`` (a mapping) — cannot, so the
    engine reads it LIVE off the column instead, and a stopped run therefore
    keeps whatever was last WRITTEN to that field rather than what was earned.
    That is safe only while the plan earning it has written one decided value
    and never a search candidate: :func:`~autoacem.plans.steps.correct_drift`
    carries that obligation for ``beam_shift`` in its own docstring, and a
    future plan that walks the shift or the stage would have to earn it some
    other way (DESIGN §3.17).
    """

    axes: tuple[Axis, ...]

    def audit(self) -> dict[str, Any]:
        return {"kind": "Earn", "axes": [a.label for a in self.axes]}


@dataclass(frozen=True)
class Guard(Msg):
    """Assert that a walk tracked signal. Returns ``None`` or does not return.

    The decision is made in the plan (it is pure), but it is *raised* by the
    driver, which is the whole point: a ``GuardFailure`` that never passes
    through the driver cannot be latched, and an unlatched guard is one
    ``except RecipeError: pass`` away from a condemned walk being kept after all.
    """

    failed: bool
    message: str = ""

    def audit(self) -> dict[str, Any]:
        return {"kind": "Guard", "failed": self.failed}


@dataclass(frozen=True)
class Mark(Msg):
    """Semantic progress. Returns ``None``.

    The only message that always reaches the EventBus, because it is the only
    one a human reads: "climb defocus, 14 of 48, metric 0.0412". Everything
    else is rate-limited into the progress callback.
    """

    label: str
    index: int | None = None
    total: int | None = None
    fields: Mapping[str, Any] = field(default_factory=dict)

    def audit(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": "Mark", "label": self.label}
        if self.index is not None:
            out["index"] = self.index
        if self.total is not None:
            out["total"] = self.total
        out.update({k: v for k, v in self.fields.items()})
        return out


#: Where a stated reason came from (the step log's five kinds):
#: the field guide or an SOP, a screen read, the people running the
#: experiment, AutoACEM's own code or docs, or general knowledge.
SOURCE_KINDS: tuple[str, ...] = ("guide", "screen", "user", "repo", "knowledge")


@dataclass(frozen=True)
class Intent(Msg):
    """Why the steps that follow are taken, and on whose word. Returns ``None``.

    The provenance an operator — or an agent — states before touching the
    column: ``why`` in their own words at the time, ``src`` as ``(kind, ref)``
    pairs with the kind one of :data:`SOURCE_KINDS`, ``expect`` what should be
    seen afterwards. The driver keeps it in ``PlanDriver.provenance`` and
    attaches every following step to it, with that step's outcome, until the
    next ``Intent``: so the run's own record says why each write happened and
    whether it did, with no separate log kept beside the code.
    """

    what: str
    why: str
    src: tuple[tuple[str, str], ...]
    expect: str = ""

    def __post_init__(self) -> None:
        if not self.why.strip():
            raise RecipeError(f"an intent needs a reason (why) — {self.what!r} has none")
        if not self.src:
            raise RecipeError(f"an intent needs at least one source — {self.what!r} has none")
        for kind, _ref in self.src:
            if kind not in SOURCE_KINDS:
                raise RecipeError(f"source kind {kind!r} is not one of {SOURCE_KINDS}")

    def audit(self) -> dict[str, Any]:
        return {
            "kind": "Intent",
            "what": self.what,
            "why": self.why,
            "src": [{"type": kind, "ref": ref} for kind, ref in self.src],
            "expect": self.expect,
        }


#: What ``ReadTem`` can read, each one getter on the Microscope ABC.
TEM_READS: tuple[str, ...] = (
    "state",
    "optical_mode",
    "column_valves",
    "screen",
    "projector_mode",
    "objective_lens_mode",
    "magnification",
    "magnifications",
    "camera_lengths",
    "camera_length",
    "beam_diameter",
    "spot_size_index",
    "defocus",
    "deflector",
    "aperture",
    "beam_stop",
    "blanked",
    "screen_current",
    "vacuum",
    "field_of_view",
    "detector_gain",
    "paused_probe",
)


@dataclass(frozen=True)
class ReadTem(Msg):
    """Read the TEM surface. Returns the getter's value.

    ``item`` is one of :data:`TEM_READS`; ``"state"`` is the whole
    :class:`~autoacem.instrument.types.TemState`, and ``"deflector"`` /
    ``"aperture"`` / ``"detector_gain"`` take the deflector, mechanism or
    detector name in ``arg``. The optical mode reads back as its string
    (``"tem"``/``"stem"``); ``"paused_probe"`` as frame fractions ``(x, y)``.
    """

    item: str = "state"
    arg: str | None = None

    def __post_init__(self) -> None:
        if self.item not in TEM_READS:
            raise RecipeError(f"ReadTem item {self.item!r} is not one of {TEM_READS}")

    def audit(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": "ReadTem", "item": self.item}
        if self.arg is not None:
            out["arg"] = self.arg
        return out


#: What ``SetTem`` can write, each one setter on the Microscope ABC.
TEM_WRITES: tuple[str, ...] = (
    "column_valves",
    "screen",
    "projector_mode",
    "objective_lens_mode",
    "magnification",
    "beam_diameter",
    "spot_size_index",
    "defocus",
    "camera_length",
    "beam_stop",
    "aperture",
    "optical_mode",
    "field_of_view",
    "detector_gain",
    "paused_probe",
)

#: The writes that name what they write in ``target``.
_TARGETED_WRITES = ("aperture", "detector_gain")


@dataclass(frozen=True)
class SetTem(Msg):
    """Write one TEM-surface state. Returns ``None``.

    ``control`` is one of :data:`TEM_WRITES`. Values: a bool for the valves
    (open) and the screen (inserted); a word for the projector, the lens mode,
    the beam stop and the optical mode (``"tem"``/``"stem"``); the exact label
    for the magnification; metres for the beam diameter, the camera length (a
    preset's nominal value) and the STEM field of view; frame fractions
    ``(x, y)`` for the paused probe; for an aperture, ``target`` is the
    mechanism and ``value`` the aperture's name, or ``None`` to retract it;
    for a detector gain, ``target`` is the detector and ``value`` the gain.
    """

    control: str
    value: Any
    target: str | None = None

    def __post_init__(self) -> None:
        if self.control not in TEM_WRITES:
            raise RecipeError(f"SetTem control {self.control!r} is not one of {TEM_WRITES}")
        if self.control in _TARGETED_WRITES and not self.target:
            raise RecipeError(f"SetTem({self.control!r}, ...) needs what it writes as its target")

    def audit(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": "SetTem", "control": self.control, "value": self.value}
        if self.target is not None:
            out["target"] = self.target
        return out


@dataclass(frozen=True)
class Deflect(Msg):
    """Step one TEM deflector pair, or an aperture's position, by (dx, dy). Returns
    ``{"before": (x, y), "after": (x, y)}`` as read from the column.

    ``target`` is a TEM deflector (``TEM_DEFLECTORS``) or ``"aperture.<mech>"``.
    Relative by construction — the trackball and the 'Adjust' knob are how an
    operator moves these, and a step is what can be bounded: the driver
    refuses ``|dx|`` or ``|dy|`` above ``max_step`` before the write. Units
    are the target's own (metres for the shifts and aperture positions, the
    vendor's for beam tilt and the stigmator).
    """

    target: str
    dx: float
    dy: float
    max_step: float
    reason: str = ""
    #: How a refusal states the numbers: ``unit_scale`` converts the target's
    #: units into ``unit`` (1e6 and "um" for the shifts).
    unit: str = ""
    unit_scale: float = 1.0

    def audit(self) -> dict[str, Any]:
        return {
            "kind": "Deflect",
            "target": self.target,
            "dx": float(self.dx),
            "dy": float(self.dy),
            "max_step": float(self.max_step),
        }


@dataclass(frozen=True)
class Wait(Msg):
    """Settle time. Returns ``None``. Skipped entirely in a dry run."""

    seconds: float
    reason: str = ""

    def audit(self) -> dict[str, Any]:
        return {"kind": "Wait", "seconds": float(self.seconds), "reason": self.reason}


@dataclass(frozen=True)
class Scope(Msg):
    """Nested state discipline, without a per-step snapshot. Returns ``None``.

    ``open`` reads **only the declared axes** — a 25-tile atlas pays two reads,
    not fifty, which is the adapter round-trip budget of DESIGN.md §4.0 applied
    to composition. ``close`` writes back the axes declared ``restore="step"``.

    Plans do not need ``try/finally`` around a scope: the driver unwinds its
    own scope stack in its ``finally``, so a stopped or abandoned plan cannot
    strand an axis.
    """

    action: Literal["open", "close"]
    label: str = ""
    touches: tuple[Axis, ...] = ()

    def audit(self) -> dict[str, Any]:
        return {
            "kind": "Scope",
            "action": self.action,
            "label": self.label,
            "touches": [a.label for a in self.touches],
        }


__all__ = [
    "SOURCE_KINDS",
    "TEM_READS",
    "TEM_WRITES",
    "Acquire",
    "Acquire4D",
    "AcquireCamera",
    "AcquireDiffraction",
    "Axis",
    "Blank",
    "Bound",
    "Compute",
    "Deflect",
    "Export4D",
    "Fetch",
    "Guard",
    "GuardFailure",
    "Intent",
    "Mark",
    "Move",
    "Msg",
    "Park",
    "Plan",
    "Reach",
    "Read",
    "ReadBeam",
    "ReadBlanker",
    "ReadStage",
    "ReadTem",
    "Scope",
    "Set",
    "SetTem",
    "Shift",
    "StageBound",
    "Stash",
    "StashFrame",
    "Stopped",
    "Unpark",
    "Wait",
]
