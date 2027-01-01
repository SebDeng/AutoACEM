"""The Microscope abstract base class — AutoACEM's uniform command surface.

Every backend (digital twin, AutoScript/Thermo, future Gatan/CEOS/xT) adapts
its vendor API to exactly this surface; recipes and services never see vendor
types. The twin and the real instrument are interchangeable behind it.

Contract rules for implementers:
- All units are SI (see instrument.types).
- Setters are idempotent: setting the current value again succeeds silently.
- Commands are synchronous: they return only when the effect has settled.
- Every failure raises AdapterError (or a subclass), never a vendor exception.
"""

from __future__ import annotations

import contextlib
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

from ..errors import NotSupportedError, SafetyError
from .types import (
    ApertureState,
    BeamShift,
    CameraLength,
    CameraSettings,
    DiffractionSettings,
    FourDSettings,
    FourDStream,
    Frame,
    InstrumentInfo,
    Magnification,
    OpticalMode,
    PiezoState,
    ScanSettings,
    StagePosition,
    StateSnapshot,
    TemState,
    TimingOverheads,
)


def offer_completed_frames(
    sink: Callable[[np.ndarray, dict], None] | None, frames: Sequence[Frame]
) -> None:
    """Offer each completed frame to the live sink, with its world placement.

    The partial-reveal feed shows a frame *while* it scans; this call is the
    uniform "and here it is finished" that every acquisition path makes, so a
    consumer can build stage-anchored composites (the console's survey map)
    without caring whether the frame arrived banded, paced, or one-shot. The
    info dict carries ``completed=True`` plus ``stage_x_m``/``stage_y_m``/
    ``fov_m`` straight from the frame's own metadata — the record of what the
    instrument actually was, not what the script believed. A frame that is a
    region carries its region too: without it a consumer placing tiles by
    ``stage``/``fov_m`` would stretch a crop over the whole field, and the
    sink never sees the metadata any other way.

    Observation must not perturb control: sink failures are swallowed.
    """
    if sink is None:
        return
    import numpy as np  # runtime import: module-level numpy is TYPE_CHECKING only

    for frame in frames:
        metadata = frame.metadata
        data = np.asarray(frame.data)
        info = {
            "detector": metadata.detector,
            "rows_done": int(data.shape[0]),
            "rows_total": int(data.shape[0]),
            "fraction": 1.0,
            "completed": True,
            "stage_x_m": metadata.stage.x,
            "stage_y_m": metadata.stage.y,
            "fov_m": metadata.field_of_view_m,
        }
        region = metadata.extra.get("region")
        if region is not None:
            info["region"] = region
        with contextlib.suppress(Exception):
            sink(data, info)


#: The string spelling of the typed beam-shift seam (see
#: ``Microscope.get_control_value``): metres at the specimen plane, frame axes.
BEAM_SHIFT_CONTROLS: tuple[str, str] = ("beam_shift.x", "beam_shift.y")

#: The two insertion words every backend speaks (``get_detector_insertion``);
#: anything else a column says is passed through as it said it.
DETECTOR_INSERTED = "inserted"
DETECTOR_RETRACTED = "retracted"

#: The TEM deflector pairs the TEM surface reads and writes
#: (``Microscope.get_tem_deflector``). Beam and image shift are metres;
#: beam tilt and the condenser stigmator are the vendor's own numbers,
#: because nothing has measured what one unit of either does on this column.
#: ``image_tilt`` is AutoScript's diffraction shift ("the tilt of the image ... equivalent to
#: diffraction shift", radians): it moves the pattern, e.g. the 000 under the beam stop.
TEM_DEFLECTORS: tuple[str, ...] = (
    "beam_shift", "image_shift", "beam_tilt", "condenser_stigmator", "image_tilt"
)
#: The deflectors whose pair is metres; the others are vendor units.
TEM_DEFLECTORS_IN_METRES: frozenset[str] = frozenset({"beam_shift", "image_shift"})
#: Aperture mechanisms, in the vendor's attribute names (AutoScript
#: ``optics.aperture_mechanisms.<name>``). A backend lacking one refuses it.
APERTURE_MECHANISMS: tuple[str, ...] = ("C1", "C2", "C3", "objective", "SA")
#: Projector modes and objective lens modes, as the TEM surface spells them.
PROJECTOR_MODES: tuple[str, ...] = ("imaging", "diffraction")
OBJECTIVE_LENS_MODES: tuple[str, ...] = ("HM", "LM")
#: Beam-stop positions (AutoScript ``optics.beam_stopper``: insert,
#: half_insert, retract).
BEAM_STOP_POSITIONS: tuple[str, ...] = ("inserted", "half", "retracted")
#: Column-valve states as the TEM surface spells them.
VALVES_OPEN = "open"
VALVES_CLOSED = "closed"


def is_ceta(camera: str) -> bool:
    """Whether ``camera`` names the Ceta, however a backend spells it (``"BM-Ceta"``...)."""
    return "ceta" in str(camera).casefold()


#: The adapter events that leave a screen-current reading standing: the steps a
#: pattern on the Ceta takes between its reading and its exposures, the exposures
#: included. Every other event voids the reading, whatever it is, because it may
#: change the current.
CETA_READING_SURVIVES: frozenset[str] = frozenset(
    {
        "blank_beam",
        "unblank_beam",
        "insert_screen",
        "retract_screen",
        "set_screen",
        "acquire_camera",
    }
)


class CetaPermit:
    """An adapter's own record of the screen current, for a pattern on the Ceta.

    A focused 000 beam can damage the camera, so a pattern goes to the Ceta only
    at a measured low current (``tem.ceta_diffraction``). The command that takes
    the pattern measures the current first; this is the adapter's second,
    independent check that it did. A reading counts when
    the beam was on the screen as it was taken, and stops counting on any write
    outside :data:`CETA_READING_SURVIVES` and once it is older than the policy
    allows: the age is what covers a change made from the operator's panel, which
    no adapter sees.

    ``policy`` is duck-typed (``mode``, ``max_screen_current_a``,
    ``max_reading_age_s``: ``config.CetaDiffractionConfig``); ``None`` refuses.
    ``clock`` gives seconds: the column's monotonic clock, the twin's own.
    """

    def __init__(self, policy: Any | None, clock: Callable[[], float]) -> None:
        self._policy = policy
        self._clock = clock
        self._reading: tuple[float, float] | None = None
        self._voided_by: str | None = None

    @property
    def enabled(self) -> bool:
        return self._policy is not None and self._policy.mode == "low_current"

    def note_reading(self, current_a: float, *, beam_on_screen: bool) -> None:
        """Keep a reading taken with the beam on the screen; any other one voids."""
        if not beam_on_screen:
            self.void("a reading with no beam on the screen")
            return
        self._reading = (float(current_a), self._clock())
        self._voided_by = None

    def void(self, reason: str) -> None:
        if self._reading is not None:
            self._voided_by = reason
        self._reading = None

    def saw(self, event: str) -> None:
        """An adapter event: a write that may change the current voids the reading."""
        if event not in CETA_READING_SURVIVES:
            self.void(event)

    def check(self, camera: str) -> None:
        """Refuse unless a standing reading is young enough and at or below the cap."""
        policy = self._policy
        if policy is None or not self.enabled:
            raise SafetyError(f"no low-current policy allows a pattern on {camera}")
        if self._reading is None:
            why = f"; the last one was voided by {self._voided_by}" if self._voided_by else ""
            raise SafetyError(
                f"a pattern on {camera} needs the screen current measured first, with the "
                f"beam on the screen{why} (tem.ceta_diffraction)"
            )
        current, at = self._reading
        age = self._clock() - at
        if not age <= policy.max_reading_age_s:
            raise SafetyError(
                f"the screen-current reading is {age:.0f} s old, past the "
                f"{policy.max_reading_age_s:g} s a pattern on {camera} may rest on: measure again"
            )
        if not (math.isfinite(current) and current <= policy.max_screen_current_a):
            raise SafetyError(
                f"the screen current read {current * 1e12:.2f} pA, above the "
                f"{policy.max_screen_current_a * 1e12:g} pA cap for a pattern on {camera} "
                "(tem.ceta_diffraction)"
            )


def refuse_ceta_in_diffraction(
    camera: str, projector_mode: str | None, permit: CetaPermit | None = None
) -> None:
    """SAED goes to the Ceta only at a measured low current, a few pA on the screen.

    By default it goes to the FluCam alone. The beam stop does not stand in for
    the measured current. Every layer calls this before anything else: the policy
    above the adapter, the twin, and the AutoScript adapter before the wire.
    A projector mode it cannot read counts as diffraction, so a failed read
    refuses rather than risks the camera. Without a ``permit``, or with one
    whose policy is ``refuse``, no pattern goes to the Ceta.
    """
    if not is_ceta(camera) or projector_mode == "imaging":
        return
    if permit is None or not permit.enabled:
        raise SafetyError(
            f"{camera} with the projector in {projector_mode or 'an unknown mode'}: SAED is "
            "never recorded on the Ceta here, only on the FluCam. The site config may allow it "
            "at a measured low current: tem.ceta_diffraction.mode: low_current"
        )
    permit.check(camera)


def label_key(label: str) -> str:
    """A column label compared the way an operator reads it: no spaces, any case.

    ``"SA 46000 x"``, ``"SA46000x"`` and ``"sa 46000 X"`` are one label;
    ``"SA 46000 x"`` and ``"Mh 46000 x"`` are not.
    """
    return "".join(str(label).split()).casefold()


class Microscope(ABC):
    """Uniform command surface over one electron microscope column."""

    # -- identity / capabilities ------------------------------------------

    @abstractmethod
    def describe(self) -> InstrumentInfo:
        """Identify the instrument behind this adapter."""

    @abstractmethod
    def list_stem_detectors(self) -> list[str]:
        """Names of the STEM detectors available right now (e.g. 'HAADF')."""

    def list_stem_segments(self) -> list[str]:
        """Addressable detector SEGMENTS, as ``'<detector>/<segment>'``.

        Empty by default, and an empty list is the answer a backend with no
        segmented detector — or one whose segments this adapter cannot reach
        — keeps giving. A segment name IS a detector name everywhere else:
        ``acquire_stem_frames`` takes it beside a whole detector's and there
        is no second acquisition method (DESIGN §3.15). The twin acquires on
        one today under ``physics: wave``, which integrates every segment of
        the same diffraction pattern in a single scan; the AutoScript and
        hybrid backends follow. ``list_stem_detectors`` keeps returning only
        whole detectors, so a caller that wants both concatenates them.
        """
        return []

    def timing_overheads(self) -> TimingOverheads:
        """What one park and one scan cost this backend beyond their beam time.

        The seam that lets a run be priced honestly before it starts: a
        thousand parks at 2 ms of command overhead each is two seconds the
        beam-time sum knows nothing about, and on the twin it is nothing at
        all. Backends read their site's measured numbers from their config;
        this default is zeros, which is the truthful answer for a backend
        that has not measured its own overheads — an estimate that is short
        by the overhead is better than one inflated by a guess.
        """
        return TimingOverheads()

    def get_vacuum_state(self) -> str:
        """Vendor vacuum state, as the raw string the column reports.

        Deliberately a string and not an enum. Exactly one word of this
        column's vacuum vocabulary has been observed ("Ready"),
        so an unfamiliar answer has to survive as data the operator can read
        and record — the opposite of the optical-mode read, which refuses
        anything it does not recognise because there the vocabulary is closed.

        Backends without a vacuum read refuse by default, so "this backend
        cannot answer" stays distinguishable from "the read failed".
        """
        raise NotSupportedError("backend has no vacuum read")

    # -- optical mode (engine-gated by the mode lock) ----------------------

    @abstractmethod
    def get_optical_mode(self) -> OpticalMode: ...

    @abstractmethod
    def set_optical_mode(self, mode: OpticalMode) -> None:
        """Switch optical mode.

        Direct calls are for the engine only: recipes receive a mode-locked
        proxy that refuses this method (ModeLockViolation).
        """

    # -- optics -------------------------------------------------------------

    @abstractmethod
    def get_field_of_view(self) -> float:
        """Scan field of view in meters (STEM)."""

    @abstractmethod
    def set_field_of_view(self, meters: float) -> None: ...

    @abstractmethod
    def get_defocus(self) -> float:
        """Defocus in meters (positive = overfocus)."""

    @abstractmethod
    def set_defocus(self, meters: float) -> None: ...

    # -- camera length --------------------------------------------------------

    def get_camera_length(self) -> float:
        """STEM camera length in metres — the knob that sets every detector's angles.

        Default: refuse. A backend that cannot read it says so rather than
        answering a number it never read (the beam-shift rule). The twin
        models it; the AutoScript adapter waits for the vendor attribute to be
        confirmed on a column.
        """
        raise NotSupportedError("backend has no camera-length read")

    def set_camera_length(self, meters: float) -> None:
        raise NotSupportedError("backend has no camera-length write")

    # -- generic controls ---------------------------------------------------

    def get_control_value(self, name: str) -> float:
        """Read one named low-level control (SI units, flat string names).

        The minimal Nion-style string-control seam: tuning recipes address
        corrector/deflector state by name instead of vendor properties. Aberration names
        use CEOS nomenclature ("C1", "A1.x", "A1.y", ..., meters; the Cartesian ".x"/".y"
        split of the complex coefficients), deflectors "beam_tilt.x"/"beam_tilt.y"
        (radians) and "beam_shift.x"/"beam_shift.y" (meters of probe displacement at the
        specimen plane, along stage +x/+y — the acquisition orientation contract's axes).
        The beam-shift pair is the string spelling of the typed
        :meth:`get_beam_shift`/:meth:`set_beam_shift` seam and is routed to it here, so
        any backend with beam positioning speaks it for free (as an ``Axis.control`` in a
        plan, as a row in the console's corrector dock) and one without refuses with the
        same NotSupportedError. Every other name is refused by this base implementation;
        backends with a control table override and fall back to it for the pair.
        """
        if name in BEAM_SHIFT_CONTROLS:
            shift = self.get_beam_shift()
            return float(shift.x if name == "beam_shift.x" else shift.y)
        raise NotSupportedError(f"backend has no control named {name!r}")

    def set_control_value(self, name: str, value: float) -> None:
        """Set one named low-level control (SI units); see get_control_value.

        The beam-shift pair is a read-modify-write of the typed shift — the
        other component rides along unchanged — so the backend's own reach
        check, parked-probe refusal and audit event apply. Default for every
        other name: NotSupportedError — implementing backends must validate
        the name, clamp/refuse unsafe values, and emit a command event.
        """
        if name in BEAM_SHIFT_CONTROLS:
            current = self.get_beam_shift()
            value = float(value)
            target = (
                BeamShift(x=value, y=current.y)
                if name == "beam_shift.x"
                else BeamShift(x=current.x, y=value)
            )
            self.set_beam_shift(target)
            return
        raise NotSupportedError(f"backend has no control named {name!r}")

    # -- detector insertion ---------------------------------------------------
    #
    # A STEM detector is a piece of metal that moves in and out of the beam.
    # On this column every one of them may be inserted at once without risk —
    # they only shadow each other, to different degrees, so insertion is
    # ordinary state: read, set, and put back by the snapshot like the blanker. Names are
    # WHOLE detectors (``list_stem_detectors``); a segment moves with its detector.

    def get_detector_insertion(self, detector: str) -> str:
        """``"inserted"``, ``"retracted"``, or the vendor's own word, lowercase.

        Anything but the first two — a detector on its way, an error state —
        is passed through as the column said it rather than squeezed into a
        boolean, because "moving" read as "retracted" is a restore that
        inserts a detector someone is already pulling out.

        Default: refuse. A backend that cannot read insertion says so.
        """
        raise NotSupportedError("backend cannot read a detector's insertion")

    def set_detector_inserted(self, detector: str, inserted: bool) -> None:
        """Insert (``True``) or retract (``False``) one whole detector.

        Synchronous like every command: returns when the column reads the
        asked-for state back, and raises when it does not. Idempotent: a
        detector already there is not moved.
        """
        raise NotSupportedError("backend cannot insert or retract a detector")

    def get_detector_gain(self, detector: str) -> float:
        """One whole detector's gain, in the vendor's own units.

        Default: refuse. A backend that cannot read a gain says so.
        """
        raise NotSupportedError("backend cannot read a detector's gain")

    def set_detector_gain(self, detector: str, gain: float) -> None:
        """Set one whole detector's gain; the offset is left alone.

        Synchronous: returns when the column reads the gain back, and raises
        when it does not. The range is the column's own (0-81 on one
        column, refused by the API), not one the backend adds.
        """
        raise NotSupportedError("backend cannot set a detector's gain")

    # -- the paused STEM probe ---------------------------------------------------
    #
    # Where the probe rests while no scan runs, as fractions of the scan field:
    # ``(x, y)`` = (column / width, row / height) of a frame as this interface
    # delivers it, (0, 0) its top-left pixel. Nothing here blanks: a probe
    # parked on an open beam drills a hole, so a caller blanks first.

    def get_paused_probe_position(self) -> tuple[float, float]:
        """The paused probe's place in the field, frame fractions. STEM only."""
        raise NotSupportedError("backend has no paused-probe read")

    def set_paused_probe_position(self, x: float, y: float) -> None:
        """Rest the paused probe at ``(x, y)`` of the field, frame fractions. STEM only.

        Synchronous: returns when the column reads the place back.
        """
        raise NotSupportedError("backend cannot move the paused probe")

    # -- the piezo stage (continuous drift tracking, DESIGN §3.24) -----------
    #
    # A piezo stage rides on the mechanical one and moves the specimen by
    # picometres; JOGGING moves it at a constant velocity until told to stop.
    # Jogging at the sample's own drift velocity cancels the drift smoothly,
    # through the whole of a scan — which a beam shift, written in steps at
    # the 10-110 ms a deflector write costs on this column, cannot. Optional
    # and refused by default: a backend that has not shown where its piezo
    # moves the picture must not move it.

    def get_piezo_state(self) -> PiezoState:
        """The piezo's displacement and jog velocity, stage axes, SI."""
        raise NotSupportedError("backend has no piezo stage read")

    def get_piezo_limits(self) -> dict[str, tuple[float, float]]:
        """The piezo's travel per axis, metres, as ``{axis: (low, high)}``."""
        raise NotSupportedError("backend has no piezo stage read")

    def start_piezo_jog(self, vx_m_per_s: float, vy_m_per_s: float) -> None:
        """Move the piezo at this velocity until :meth:`stop_piezo_jog`, or its limit.

        Stage axes, metres per second. A jog already running is REPLACED — the
        velocity changes from here on without a stop in between, which is what
        a tracker updating its estimate between frames needs. The sign is the
        stage's: jogging at ``+v`` moves the field of view by ``+v``, so a
        sample drifting at ``+v`` (a picture walking by ``+v``) is held still by
        a jog at ``+v`` — the same sign ``plans.steps.correct_drift`` writes.
        """
        raise NotSupportedError("backend cannot jog a piezo stage")

    def stop_piezo_jog(self) -> None:
        """Stop jogging. The piezo stays where the jog left it. Idempotent."""
        raise NotSupportedError("backend cannot jog a piezo stage")

    # -- beam ---------------------------------------------------------------

    @abstractmethod
    def blank_beam(self) -> None: ...

    @abstractmethod
    def unblank_beam(self) -> None: ...

    @abstractmethod
    def is_beam_blanked(self) -> bool: ...

    # -- beam position (the patterning seam) ---------------------------------
    #
    # This is the FIB's patterning model brought to STEM (DESIGN §3.12): a
    # probe that can be *placed* rather than only rastered. Optional, and
    # refused by default: a backend that has not shown where its probe rests
    # must say so rather than dose a sample somewhere it did not intend.

    def get_beam_shift(self) -> BeamShift:
        """Where the scan frame is centred, relative to the unshifted centre.

        Metres on the specimen, frame-contract axes (see :class:`BeamShift`).
        Backends without beam positioning refuse with NotSupportedError.
        """
        raise NotSupportedError("backend has no beam shift")

    def set_beam_shift(self, shift: BeamShift) -> None:
        """Re-centre the resting probe, and with it the scan frame, on ``shift``.

        Where the beam sits while *nothing is scanning*, and where later
        scans are centred (``stage + shift``). This is the plain beam-park
        verb — dodge a dose-sensitive region while idle, pre-position on a
        feature before unblanking — and the manual re-centre the console's
        corrector dock offers; for a *timed* exposure at a point use
        :meth:`park_beam`. Coordinates are metres of probe displacement at
        the specimen plane from the beam-shift origin (the scan-field centre
        on an aligned column), along the frame axes of the acquisition
        orientation contract: +x with stage +x (columns), +y with stage +y
        (rows) — so "park where pixel (row, col) of my last frame was" is
        plain fov arithmetic.

        A deflector write, so it is fast and settles optically, not
        mechanically. Adapters must refuse a shift beyond what the column
        can deflect — never clamp: a silent clamp would hold the beam
        somewhere the caller did not choose, possibly on the very region it
        was dodging — must refuse while the probe is parked, and must not
        touch the blanker or the scan generator.
        """
        raise NotSupportedError("backend has no beam shift")

    def park_beam(self, shift: BeamShift, dwell_s: float) -> None:
        """Hold the probe stationary at ``shift`` for ``dwell_s`` seconds.

        The FIB's *spot mode* with a timed exposure: the probe rests at one
        point on the specimen and doses it for the dwell, and stays there
        until :meth:`unpark_beam` (or the next park) — so a plan that walks
        a path parks each vertex in turn. The scan generator must be idle;
        an adapter that cannot make the probe rest (a live view is running,
        or the mechanism is unverified on this column) refuses before the
        deflectors move. The blanker is *not* touched: whether the parked
        probe actually deposits dose is the plan's explicit decision through
        ``blank_beam``/``unblank_beam``, never a side effect of parking.

        Commands are synchronous, so this returns only after the dwell has
        elapsed. Dwell is software-timed: milliseconds and up are honest,
        microseconds are not, which is what the scan generator is for.
        """
        raise NotSupportedError("backend cannot park the beam")

    def unpark_beam(self) -> None:
        """Release a parked probe: put the beam shift back to where the first
        park in this episode found it. Idempotent — a beam that is not parked
        is left alone."""
        raise NotSupportedError("backend cannot park the beam")

    def is_beam_parked(self) -> bool:
        """True between a :meth:`park_beam` and the :meth:`unpark_beam` that ends it."""
        return False

    # -- stage --------------------------------------------------------------

    @abstractmethod
    def get_stage(self) -> StagePosition:
        """Current stage position.

        An axis the instrument does not report reads ``None`` — beta with a
        single-tilt holder in, which is common. Callers must handle it
        rather than assume five numbers.
        """

    @abstractmethod
    def move_stage(self, position: StagePosition, *, relative: bool = False) -> None:
        """Move the stage. ``None`` axes are left unchanged.

        With ``relative=True`` the non-None axes are offsets.
        """

    def get_stage_limits(self) -> dict[str, tuple[float, float]]:
        """Travel per stage axis, in metres and radians, as the column reports it.

        Keys are the :class:`StagePosition` axis names; an axis the backend
        cannot answer for is simply absent, and absent means *unknown*, never
        *unlimited*. The default is an empty mapping, so a backend that has
        not implemented this says "I do not know" rather than inventing a
        range.

        This exists because a survey plan computes stage coordinates by
        arithmetic — a doubling ray search proposes radii, and nothing in the
        arithmetic knows where the stage ends. Guessing the travel in code
        would be a site constant of exactly the kind this project refuses;
        the column knows, so the column is asked (AutoScript:
        ``specimen.stage.get_axis_limits``).
        """
        return {}

    # -- acquisition ----------------------------------------------------------

    @abstractmethod
    def acquire_stem_frames(
        self, settings: ScanSettings, detectors: Sequence[str]
    ) -> list[Frame]:
        """One scan, one Frame per requested detector, order preserved.

        Orientation contract: row index follows stage +y, column index
        follows stage +x. The twin renders this natively; adapters over
        vendors with a different scan convention must normalize (the
        AutoScript column delivers north-up frames and flips rows,
        ``scan_flip_y``). Everything downstream — the
        survey map, the atlas montage, the carrier classifier's direction
        vectors — assumes it.

        A frame from a SEGMENT (:meth:`list_stem_segments`) carries
        ``metadata.extra["segment"]``, and every backend's dict has the same
        two keys — ``detector`` and ``segment``, the two halves of
        ``'<detector>/<segment>'`` — so analysis can group frames by their
        detector without knowing which backend drew them. A backend that
        knows more may add to it (the twin adds the ring, the 1-based index
        and the sector's azimuth range from its configured geometry, and
        ``readout_floor_counts``, the floor it added to the counts); a
        backend that has not measured its array adds nothing, because the
        name is all it honestly has. Whole-detector frames carry no
        ``"segment"`` entry at all.
        """

    # -- the diffraction plane -------------------------------------------------

    def acquire_diffraction(self, settings: DiffractionSettings) -> Frame:
        """One stationary-probe exposure on a camera: a CBED or Ronchigram frame.

        The probe stops where ``settings.position`` says (or stays where it
        is) and the camera integrates the diffraction plane for the exposure.
        The frame's pixels are ANGLES, not metres: ``FrameMetadata.detector``
        is the camera's name, ``collection_angles_rad`` is (0, the camera's
        maximum angle at this camera length), and ``extra`` carries
        ``plane="diffraction"``, the camera's ``angular_pixel_rad`` and the
        pattern's own ``pattern_pixel_rad``.

        Default: refuse. The twin models it; the AutoScript adapter keeps this
        refusal until the Flucam/CETA path has been verified on the column:
        a backend that has not shown it can read its own diffraction plane must say so
        rather than hand back a picture.
        """
        raise NotSupportedError("backend has no diffraction-plane acquisition")

    def acquire_4d(self, settings: FourDSettings) -> FourDStream:
        """A scan that keeps the whole diffraction pattern at every position.

        Returns a :class:`FourDStream`: one scan row of :class:`Frame` at a
        time, in scan order, each frame carrying the diffraction metadata of
        :meth:`acquire_diffraction` plus ``extra["scan_index"]`` and
        ``extra["scan_position_m"]``. The consumer —
        the plan driver — writes rows to disk as they land and may stop
        between them; ``collect()`` materialises a small set, and that is
        where a backend's memory budget applies, refused with the numbers
        before the first position. Every other refusal fires at the call.

        Default: refuse. The twin models it; the AutoScript adapter keeps the
        refusal until the EMPAD scan-control handover has been choreographed
        on the column — EMPAD's own software takes the scan during
        acquisition and its data never comes back through AutoScript.
        """
        raise NotSupportedError("backend has no 4D acquisition")

    def start_live_view(self, settings: ScanSettings, detector: str) -> None:
        """Begin a free-running scan, delivering whole frames to the live sink.

        This is the operator's live view — the thing Velox shows — and it is a
        different animal from ``set_live_sink``'s partial-frame feed, which
        reveals *one* frame as it is scanned. Here every callback carries a
        complete frame (``fraction`` 1.0) and they simply keep coming until
        ``stop_live_view``. Both arrive through the same sink because the
        consumer's job is identical: display the newest picture.

        The scan generator is exclusive, so a live view holds it for its whole duration
        and no recipe can acquire while one is running. Backends without a live path
        ignore this (the default is a no-op); ``stop_live_view`` on a backend that never
        started one is harmless.

        Live view is observation, never control: it must not alter instrument
        state that outlives it, and sink failures must not perturb the scan.
        """

    def stop_live_view(self) -> None:
        """End a live view started by ``start_live_view``. Idempotent."""

    def is_live_view_running(self) -> bool:
        """True while a live view started by this adapter is in flight."""
        return False

    def release_scan_generator(self) -> int:
        """Stop whatever holds the scan generator; return how many holders stopped.

        The recovery hatch for orphaned scans: a scan task can outlive the
        client that started it — a killed process, or a stop whose failure
        went unseen — and while it runs nothing else on the column can
        acquire, the vendor UI included. The default stops this adapter's own live
        view, the only holder a twin-style backend can have; backends with a
        server-side task registry override this to also reclaim orphans left
        by sessions that no longer exist.
        """
        if self.is_live_view_running():
            self.stop_live_view()
            return 1
        return 0

    def set_live_sink(
        self, sink: Callable[[np.ndarray, dict], None] | None
    ) -> None:
        """Install a best-effort live partial-frame feed during acquisitions.

        While a scan is in flight the backend may repeatedly call
        ``sink(frame, info)``: the ndarray is the partially revealed frame
        (unscanned rows dark), and the dict carries ``{"detector",
        "rows_done", "rows_total", "fraction"}``. The feed is observation
        only — sink failures must never perturb the acquisition — and
        backends without a live path simply ignore it (this default is a
        no-op). Pass ``None`` to clear the sink.

        This is the first step towards partial-frame updates: a minimal
        callback seam now, a channel/PARTIAL/COMPLETE stream protocol later.
        """

    # -- the TEM-mode surface --------------------------------------------------
    #
    # What an operator does at the TEM console, one verb each: column valves,
    # viewing screen, projector, lens mode, magnification, intensity, the TEM
    # deflectors, apertures, beam stop. Optional and refused by default, like every
    # capability a backend has not shown it has. Getters answer in the vocabulary above
    # (lowercase words, SI units); setters are synchronous and idempotent and
    # refuse rather than clamp, like the rest of the contract — except the
    # intensity, which the column itself clips, so a caller reads it back.
    #
    # The TEM beam shift is NOT the typed ``set_beam_shift``: that one is the
    # STEM park seam (frame axes, a reach, a parked-probe refusal, the
    # ``beam_control`` gate), and it refuses outside STEM. In TEM the same
    # deflector is the operator's trackball — vendor axes, per-mode stored
    # values a hundred micrometres off zero in LM — so it is a TEM deflector
    # here, and a backend refuses it outside TEM. One deflector, two seams,
    # partitioned by the optical mode so neither can move the other's beam.

    def get_column_valves(self) -> str:
        """``"open"``, ``"closed"``, or the vendor's own word, lowercase."""
        raise NotSupportedError("backend has no column-valve read")

    def set_column_valves(self, opened: bool) -> None:
        """Open (``True``) or close the column valves; read back, refuse a mismatch."""
        raise NotSupportedError("backend cannot open or close the column valves")

    def get_screen_position(self) -> str:
        """The fluorescent screen: ``"inserted"``, ``"retracted"`` or the vendor's word.

        Not a detector-insertion call: the screen is no scanning detector, and
        inserting it shadows every camera below it.
        """
        raise NotSupportedError("backend has no viewing-screen read")

    def set_screen_inserted(self, inserted: bool) -> None:
        raise NotSupportedError("backend cannot move the viewing screen")

    def measure_screen_current(self) -> float:
        """The current on the viewing screen, amperes."""
        raise NotSupportedError("backend cannot measure the screen current")

    def get_projector_mode(self) -> str:
        """``"imaging"`` or ``"diffraction"``."""
        raise NotSupportedError("backend has no projector-mode read")

    def set_projector_mode(self, mode: str) -> None:
        raise NotSupportedError("backend cannot switch the projector mode")

    def get_objective_lens_mode(self) -> str:
        """``"HM"`` (the SA/Mh ranges) or ``"LM"`` (Low Mag)."""
        raise NotSupportedError("backend has no objective-lens-mode read")

    def set_objective_lens_mode(self, mode: str) -> None:
        """Leave or enter Low Mag. The column picks the magnification it lands on."""
        raise NotSupportedError("backend cannot switch the objective lens mode")

    def list_magnifications(self) -> list[Magnification]:
        """Every magnification the column offers right now, in its own order."""
        raise NotSupportedError("backend has no magnification table")

    def get_magnification(self) -> Magnification:
        raise NotSupportedError("backend has no magnification read")

    def set_magnification(self, label: str) -> None:
        """Set the magnification whose label is exactly ``label``.

        By label only, never by number: choosing a number within the current
        sub-mode is policy and lives above the adapter (``autoacem.tem``), so
        the twin and the column share it. An unknown label is refused with the
        table.
        """
        raise NotSupportedError("backend cannot set the magnification")

    def get_beam_diameter(self) -> float:
        """The illuminated-area diameter, metres — the Intensity knob of a 3-condenser column.

        As the column reports it. The reported value can be several times
        the visible disk in LM, so it is a knob position, not a measurement.
        """
        raise NotSupportedError("backend has no beam-diameter read")

    def set_beam_diameter(self, meters: float) -> None:
        """Write the intensity. The column clips it to its own range, so a
        caller reads it back rather than assuming the value it asked for."""
        raise NotSupportedError("backend cannot set the beam diameter")

    def get_spot_size_index(self) -> int:
        raise NotSupportedError("backend has no spot-size read")

    def set_spot_size_index(self, index: int) -> None:
        """Write the spot number (the C1 excitation, so the beam current).
        A caller reads it back: the column decides which numbers it offers."""
        raise NotSupportedError("backend cannot set the spot size")

    def get_illumination_mode(self) -> str:
        raise NotSupportedError("backend has no illumination-mode read")

    def get_tem_deflector(self, name: str) -> tuple[float, float]:
        """One TEM deflector pair (``TEM_DEFLECTORS``): metres for the shifts,
        vendor units for beam tilt and the condenser stigmator."""
        raise NotSupportedError(f"backend has no TEM deflector {name!r}")

    def set_tem_deflector(self, name: str, x: float, y: float) -> None:
        """Write one TEM deflector pair in one command. ``beam_shift`` refuses
        outside TEM mode (see the section comment)."""
        raise NotSupportedError(f"backend cannot write the TEM deflector {name!r}")

    def get_aperture(self, mechanism: str) -> ApertureState:
        """One aperture mechanism (``APERTURE_MECHANISMS``)."""
        raise NotSupportedError(f"backend has no aperture read for {mechanism!r}")

    def set_aperture(self, mechanism: str, name: str | None) -> None:
        """Select the aperture called ``name`` and insert it; ``None`` retracts.

        An unknown name is refused with the names the mechanism has.
        """
        raise NotSupportedError(f"backend cannot move the {mechanism!r} aperture")

    def set_aperture_position(self, mechanism: str, x: float, y: float) -> None:
        """Move the selected aperture to (x, y) metres — the console's 'Adjust'."""
        raise NotSupportedError(f"backend cannot position the {mechanism!r} aperture")

    def get_beam_stop(self) -> str:
        """``"inserted"``, ``"half"``, ``"retracted"``, or the vendor's word."""
        raise NotSupportedError("backend has no beam-stop read")

    def set_beam_stop(self, position: str) -> None:
        raise NotSupportedError("backend cannot move the beam stop")

    def list_camera_lengths(self) -> list[CameraLength]:
        """The camera-length presets the column offers right now.

        Empty in TEM imaging: camera lengths exist only in diffraction.
        ``set_camera_length`` takes one of these nominal values; picking the nearest is
        policy, above the adapter.
        """
        raise NotSupportedError("backend has no camera-length table")

    def get_holder_type(self) -> str:
        """The specimen holder as the column names it (``"DoubleTilt"``...)."""
        raise NotSupportedError("backend has no holder read")

    def is_stage_moving(self) -> bool:
        raise NotSupportedError("backend has no stage-motion read")

    def acquire_camera(self, settings: CameraSettings) -> Frame:
        """One exposure on a TEM camera: the image or the pattern, as the projector says.

        TEM mode only. In imaging the frame's pixels are metres at the
        specimen; in diffraction they are radians (``pixel_size_m`` 0.0, the
        angles in ``extra``, as for ``acquire_diffraction``). The Ceta is
        refused while the projector is in diffraction
        (``refuse_ceta_in_diffraction``), before anything else.

        Default: refuse. The twin models it (DESIGN §3.29). The AutoScript
        adapter keeps refusing until a test on the column shows which call
        reads the FluCam, and whether it can while the FluCam Viewer holds
        the camera.
        """
        raise NotSupportedError("backend has no TEM camera acquisition")

    def get_tem_state(self) -> TemState:
        """Everything above in one read, each field on its own.

        A field whose read fails lands in ``unread`` with the reason instead of
        failing the dump: a state read is how the agent finds out what is
        wrong, so it must survive the thing that is wrong. Built here from the
        getters so every backend answers the same shape; the projector and
        camera length are read once each, and the camera length only when the
        column is in diffraction, where it exists.
        """
        unread: dict[str, str] = {}

        def read(field: str, getter: Callable[[], Any]) -> Any:
            try:
                return getter()
            except Exception as exc:  # noqa: BLE001 - a state read reports what it cannot read
                unread[field] = f"{type(exc).__name__}: {exc}"
                return None

        mode = read("optical_mode", self.get_optical_mode)
        projector = read("projector_mode", self.get_projector_mode)
        values: dict[str, Any] = {
            "optical_mode": mode.value if isinstance(mode, OpticalMode) else None,
            "projector_mode": projector,
            "column_valves": read("column_valves", self.get_column_valves),
            "screen": read("screen", self.get_screen_position),
            "screen_current_a": read("screen_current_a", self.measure_screen_current),
            "blanked": read("blanked", self.is_beam_blanked),
            "objective_lens_mode": read("objective_lens_mode", self.get_objective_lens_mode),
            "magnification": read("magnification", self.get_magnification),
            "spot_size_index": read("spot_size_index", self.get_spot_size_index),
            "beam_diameter_m": read("beam_diameter_m", self.get_beam_diameter),
            "illumination_mode": read("illumination_mode", self.get_illumination_mode),
            "beam_stop": read("beam_stop", self.get_beam_stop),
            "stage": read("stage", self.get_stage),
            "holder": read("holder", self.get_holder_type),
            "stage_moving": read("stage_moving", self.is_stage_moving),
        }
        if projector == "diffraction":
            length = read("camera_length", self.get_camera_length)
            if length is not None:
                presets = read("camera_length", self.list_camera_lengths) or []
                named = [c for c in presets if math.isclose(c.nominal_m, length, rel_tol=1e-3)]
                values["camera_length"] = (
                    named[0]
                    if named
                    else CameraLength(label=f"{length * 1e3:g} mm", nominal_m=float(length))
                )
        deflectors = {
            name: pair
            for name in TEM_DEFLECTORS
            if (pair := read(f"deflector.{name}", lambda n=name: self.get_tem_deflector(n)))
            is not None
        }
        apertures = {
            mechanism: state
            for mechanism in APERTURE_MECHANISMS
            if (state := read(f"aperture.{mechanism}", lambda m=mechanism: self.get_aperture(m)))
            is not None
        }
        values["vacuum"] = read("vacuum", self.get_vacuum_state)
        detectors: dict[str, str] = {}
        gains: dict[str, float] = {}
        if mode is OpticalMode.STEM:
            # The scan's state exists only in STEM; read there, each on its own.
            values["field_of_view_m"] = read("field_of_view_m", self.get_field_of_view)
            values["paused_probe"] = read("paused_probe", self.get_paused_probe_position)
            for name in read("detectors", self.list_stem_detectors) or []:
                word = read(f"detectors.{name}", lambda n=name: self.get_detector_insertion(n))
                if word is not None:
                    detectors[name] = word
                gain = read(f"detector_gains.{name}", lambda n=name: self.get_detector_gain(n))
                if gain is not None:
                    gains[name] = float(gain)
        return TemState(
            **values,
            deflectors=deflectors,
            apertures=apertures,
            detectors=detectors,
            detector_gains=gains,
            unread=unread,
        )

    # -- state discipline -----------------------------------------------------

    @abstractmethod
    def snapshot(self) -> StateSnapshot:
        """Capture restorable state (mode, FOV, defocus, stage, blanker)."""

    @abstractmethod
    def restore(self, snap: StateSnapshot, *, allow_mode_switch: bool = False) -> None:
        """Restore a snapshot.

        Refuses with SafetyError when the live optical mode differs from the
        snapshot's, unless ``allow_mode_switch=True`` (the caller thereby
        acknowledges the tuned correction state is already lost).
        """

    # -- lifecycle --------------------------------------------------------------

    @abstractmethod
    def close(self) -> None:
        """Release the backend connection. Idempotent."""


__all__ = [
    "APERTURE_MECHANISMS",
    "BEAM_SHIFT_CONTROLS",
    "BEAM_STOP_POSITIONS",
    "CETA_READING_SURVIVES",
    "DETECTOR_INSERTED",
    "DETECTOR_RETRACTED",
    "OBJECTIVE_LENS_MODES",
    "PROJECTOR_MODES",
    "TEM_DEFLECTORS",
    "TEM_DEFLECTORS_IN_METRES",
    "VALVES_CLOSED",
    "VALVES_OPEN",
    "CetaPermit",
    "Microscope",
    "is_ceta",
    "label_key",
    "refuse_ceta_in_diffraction",
]
