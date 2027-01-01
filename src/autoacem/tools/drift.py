"""The drift tracker: the piezo jogged at the drift's velocity, corrected every live frame.

DESIGN §3.25, on the jog of §3.24. Two phases.

**Measure.** The first ``measure_frames`` live frames are registered, each
against the one before, with nothing jogging; their positions against time
fit a straight line by least squares, and its slope is the drift.

**Track.** The jog starts at that drift, and from then on each frame's
position error ``e`` (where the field is against where it was when tracking
began) closes a proportional-integral loop on the stage:

    v  <-  v + e dt / (recenter_s integral_s)   the drift estimate, following change
    jog =  v + e / recenter_s                   held under max_speed

Around the integrating plant (the field walks at drift - jog) that is
``e'' + e'/recenter_s + e/(recenter_s integral_s) = 0``: a second-order loop
with ``wn = 1/sqrt(recenter_s * integral_s)`` and ``zeta = sqrt(integral_s /
recenter_s) / 2`` — 1.0 at the defaults (1 s, 4 s), critically damped. It
holds a steady drift at zero error and follows a changing one with an error
of about ``acceleration * recenter_s * integral_s``. (Writing the update as
``e dt / integral_s`` would add metres to a velocity: that loop has zeta 0.8,
falling as the floor below raises ``recenter_s``, and at 1.4 s frames it rings
to the speed bound.)

A correction lands a frame or more after the frame that asked for it — the
frame being scanned when it is sent, and in the console the ones the worker
has not reached — so neither constant is allowed under ``_MIN_FRAMES`` frame
periods (both scale together, keeping ``zeta``). Measured on the twin at
1.4 s frames, 45 pm/s, the correction 0-3 frames late: a floor of 1.5 frames
diverges at one frame late, 2.5 at two; 4 holds to 0.6 pm rms up to two
frames late and rings (19 pm rms) at three.

Measured on the twin's MoS2 (128 px over 4 nm, 0.26 s frames):
a steady 360 pm/s is estimated to 0.01 pm/s and the field held to 0.2 pm
rms, where untracked it walks 14 nm in 40 s; a drift relaxing from 120 to
20 pm/s (15 s) is followed down and held to 1.3 pm rms; at 1.4 s frames one
relaxing from 90 to 40 pm/s (20 s) is held to 13 pm rms, the floor's price.
On an aperiodic field (the particle twin at 500 nm) 2.2 nm/s is held to
0.01 nm.

**The window is the speed limit, and it is physics.** On a lattice every
registration must stay inside half its shortest repeat (``estimate_shift``
refuses a wider window): a field that walks more than half a repeat between
frames is the SAME picture as one that walked the remainder the other way —
the live view shows it standing still — and no registration of the two
frames can say which. Only a landmark can (a defect, an edge,
contamination). So the drift is measurable only up to ``window / frame
period``, which the status line states (``speed_limit_m_per_s``); faster,
the operator shortens the frame. Once the loop holds the field, what each
frame must stay under is the drift's CHANGE per frame, not the drift. That
is the other reason the loop pulls the field back rather than only matching
the velocity: a held field never needs a new reference, and each new
reference carries its registration error into the position.

**Between live frames** — a workflow holding the scan generator — nothing
updates and the jog goes on at its last velocity: the drift stays cancelled,
open loop, and the next live frame is a new reference AND a new origin,
since the field moved by whatever the jog did not cancel and nothing
measured it.

**Axes and sign.** The loop works in image axes, and the jog goes out in
stage axes, turned by the frame's ``scan_to_stage_rotation_rad`` (the same
map ``approach_roi`` uses for a stage step; about -16 degrees on one
column, 0.0 until calibrated). A sample drifting at
``+v`` walks the picture by ``+v``, and a jog at ``+v`` holds it
(``Microscope.start_piezo_jog``). Measure the sign on the column before
setting ``piezo_jog: on``. The tracker checks it anyway, on
the first seconds of every track: with a right sign the field holds; with a
wrong one it walks at TWICE the drift, and a jog whose axes are turned past
~75 degrees walks it off sideways. Either way the field leaves faster than
the uncancelled drift would carry it, which no correct jog can do, so the
tracker stops the jog and says why (``ToolState.ERROR``) — measured on the
twin with a reversed jog, the loop otherwise runs away into the lattice
alias, where it reports TOO FAST forever and never names the cause.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, ClassVar

import numpy as np
from pydantic import BaseModel, Field

from ..analysis.drift import estimate_shift, lattice_ambiguity
from .base import Tool, ToolState

#: How many frames of history the view plots.
_HISTORY = 600
#: Past this fraction of the registration window a new reference is taken.
#: Registration holds well inside the window and silently answers a lattice
#: vector wrong just past it (the twin's MoS2, window 142 pm). A
#: new reference costs its registration error, 0.4 pm unwhitened, so it is
#: renewed early and leaves three quarters of the window for the next frame's
#: motion, a late correction's transient included.
_REFERENCE_LIMIT = 0.25
#: A frame-to-frame motion past this fraction of the window is one the next
#: registration may alias: reported, because nothing in a single answer shows it.
_MOTION_LIMIT = 0.45
#: Registration is UNWHITENED. Measured on the twin's MoS2 at a live-view dose
#: (8 counts/px, 128 px over 4 nm, 40 random shifts inside the lattice
#: window): whitened, 31 pm rms with outliers to 162 pm; plain, 0.4 pm rms,
#: 1 pm worst. Whitening flattens the lattice's strong reflections to the
#: weight of every shot-noise bin; its case is a window wider than the lattice,
#: which the window rule here already excludes.
_WHITEN = False
#: Neither loop constant goes under this many frame periods (the correction's
#: delay of one to three frames; see the module docstring).
_MIN_FRAMES = 4.0
#: Registration works on frames binned to about this many pixels a side: a
#: frame costs ~0.5 s to register at 1024 px and ~0.1 s at 512 on a laptop, and
#: a tool slower than the live view sees only some of its frames.
_REGISTRATION_PX = 512
#: ... but only while a lattice keeps at least this many binned pixels per
#: repeat, so binning never undersamples the crystal it registers on.
_PX_PER_REPEAT = 8
#: The direction check: an error under this (or a quarter of the window) is
#: registration noise, not a verdict.
_CHECK_FLOOR_M = 20e-12
#: ... and it gives up after this long without the drift having carried the
#: field far enough to tell (a drift of a few pm/s cannot test a jog).
_CHECK_MAX_S = 30.0


class DriftTrackerParams(BaseModel):
    """The measurement, the loop's two time constants and the speed bound, in SI."""

    #: Frames measured with the stage still before the jog starts.
    measure_frames: int = Field(default=6, ge=3, le=64)
    #: The proportional time constant: how fast a position error is pulled back.
    recenter_s: float = Field(default=1.0, gt=0.0, json_schema_extra={"unit": "s"})
    #: The integral time constant: how fast the drift estimate follows change.
    integral_s: float = Field(default=4.0, gt=0.0, json_schema_extra={"unit": "s"})
    #: The fastest jog the tracker will ask for. Drift is pm/s to nm/s.
    max_speed_m_per_s: float = Field(
        default=5e-9, gt=0.0, json_schema_extra={"unit": "m/s", "scale": "nm/s"}
    )
    #: The registration's widest search radius, as a fraction of the field.
    search_fraction: float = Field(default=0.25, gt=0.0, lt=0.5)


def _rotated(vector: np.ndarray, angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([c * vector[0] - s * vector[1], s * vector[0] + c * vector[1]])


class DriftTracker(Tool):
    name: ClassVar[str] = "drift_tracker"
    title: ClassVar[str] = "Drift correction"
    summary: ClassVar[str] = (
        "Cancel drift continuously: the piezo stage moves the sample at the drift's own "
        "velocity, re-measured from every live frame."
    )
    Params: ClassVar[type[BaseModel]] = DriftTrackerParams

    def __init__(self, microscope: Any) -> None:
        super().__init__(microscope)
        self._reset()

    def _reset(self) -> None:
        self._reference: np.ndarray | None = None
        self._last_t: float | None = None
        #: The live frame's own shape and pixel (a change means a new field),
        #: and the binning registration uses on it.
        self._shape: tuple[int, ...] | None = None
        self._pixel: float | None = None
        self._bin = 1
        self._radius: float | None = None
        #: The interval between the frames this tool actually registered.
        self.frame_interval_s: float | None = None
        #: Where the current reference frame sits in the tracking frame.
        self._reference_at = np.zeros(2)
        #: Where the field was when tracking (not measuring) began.
        self._origin = np.zeros(2)
        self._samples: list[tuple[float, float, float]] = []
        #: The direction check: when it started, and the drift it tests against.
        self._check_from: float | None = None
        self._check_drift = np.zeros(2)
        #: How long the drift may run uncancelled after the jog was sent: the
        #: frames already in flight (see ``_check_direction``).
        self._check_latency = 0.0
        self.measuring = True
        #: The field's position error and the drift estimate, image axes; the
        #: jog last sent, STAGE axes (what the piezo was told).
        self.error = np.zeros(2)
        self.drift = np.zeros(2)
        self.jog = np.zeros(2)
        #: Live frames this tool took in, and those it registered.
        self.seen = 0
        self.frames = 0
        self.skipped = 0
        self.references = 0
        self.at_bound = False
        #: The last frame moved far enough that a lattice could alias the next.
        self.too_fast = False
        #: The jog's direction was seen to hold the field; None until known.
        self.axes_verified: bool | None = None
        #: The fastest drift this field and frame rate can measure (window over
        #: frame period); None until two frames have been registered.
        self.speed_limit_m_per_s: float | None = None
        #: (time, error x, error y, drift x, drift y) per frame, for the view.
        self.history: deque[tuple[float, float, float, float, float]] = deque(maxlen=_HISTORY)

    def start(self) -> None:
        self._reset()
        super().start()

    def stop(self) -> None:
        try:
            self._mic.stop_piezo_jog()
        finally:
            self.jog = np.zeros(2)
            super().stop()

    def _take_reference(
        self, frame: np.ndarray, time_s: float, pixel: float, at: np.ndarray
    ) -> None:
        self._last_t, self._shape, self._pixel = time_s, frame.shape, pixel
        self._radius, self._bin = self._window(frame, pixel)
        self._reference = _binned(frame, self._bin)
        self._reference_at = at.copy()
        self.references += 1

    def on_frame(self, data: np.ndarray, info: dict[str, Any]) -> None:
        if not self.running:
            return  # stopped, or stopped itself: only start() brings it back
        time_s, pixel = info.get("time_s"), info.get("pixel_size_m")
        if time_s is None or not pixel:
            self.state = ToolState.WAITING
            self.status = "live frames carry no time or pixel size; cannot track"
            return
        scan_rotation = info.get("scan_rotation_rad")
        if scan_rotation is not None and abs(float(scan_rotation)) > 1e-6:
            # The image-to-stage map is calibrated at scan rotation 0 only.
            self._reference = None
            self.state = ToolState.WAITING
            self.status = (
                f"scan rotation is {math.degrees(float(scan_rotation)):+.1f} deg: the jog's "
                "axes are known at 0 only; feedback resumes at 0"
            )
            return
        rotation = float(info.get("scan_to_stage_rotation_rad", 0.0) or 0.0)
        self.seen += 1
        frame = np.asarray(data, dtype=np.float64)
        t, pixel = float(time_s), float(pixel)
        if (
            self._reference is None
            or self._shape != frame.shape
            or self._pixel is None
            or not math.isclose(self._pixel, pixel, rel_tol=1e-9)
        ):
            # A new field, or the first frame after a gap: register from here,
            # and hold the field HERE — nothing measured where the gap left it.
            self._take_reference(frame, t, pixel, np.zeros(2))
            self._origin = np.zeros(2)
            self.error = np.zeros(2)
            if self.measuring:
                self._samples = [(t, 0.0, 0.0)]
            if self._check_from is not None:
                self._check_from, self._check_latency = t, 0.0
            self.state = ToolState.RUNNING
            self.status = (
                "reference taken; measuring the drift"
                if self.measuring
                else "new reference; correction resumes"
            )
            return
        if self._last_t is None or t <= self._last_t:
            return
        dt = t - self._last_t
        try:
            shift = estimate_shift(
                self._reference,
                _binned(frame, self._bin),
                pixel * self._bin,
                search_radius_m=self._radius,
                whiten=_WHITEN,
            )
        except Exception:  # noqa: BLE001 — a frame the estimator refuses is skipped
            self.skipped += 1
            return
        relative = np.array([shift.dx_m, shift.dy_m])
        position = self._reference_at + relative
        self._last_t = t
        self.frames += 1
        params = self.params
        assert isinstance(params, DriftTrackerParams)
        self.frame_interval_s = dt
        if self._radius is not None:
            self.speed_limit_m_per_s = self._radius / dt
        step = float(np.hypot(*relative))
        self.too_fast = self._radius is not None and step > _MOTION_LIMIT * self._radius * (
            1.0 if self.measuring else 2.0
        )
        first_track = False
        if self.measuring:
            self._samples.append((t, position[0], position[1]))
            if len(self._samples) >= params.measure_frames:
                samples = np.array(self._samples)
                self.drift = np.array(
                    [
                        np.polyfit(samples[:, 0], samples[:, 1], 1)[0],
                        np.polyfit(samples[:, 0], samples[:, 2], 1)[0],
                    ]
                )
                self.measuring = False
                self._origin = position.copy()
                self._check_from, self._check_drift = t, self.drift.copy()
                self._check_latency = 0.0
                first_track = True
        # The constants, floored at a frame-rate-safe gain with zeta kept.
        recenter = max(params.recenter_s, _MIN_FRAMES * dt)
        integral = params.integral_s * recenter / params.recenter_s
        if not self.measuring and not first_track:
            self.error = position - self._origin
            if self._check_direction(t, dt):
                return
            # v' = e / (recenter * integral): the loop the docstring solves.
            # Written e * dt / integral, as it first was, it added metres to a
            # velocity, and the loop that ran had zeta 0.8, falling as the
            # frame-rate floor raised recenter — it rang at 1.4 s frames with
            # the correction two frames late.
            self.drift = self.drift + self.error * dt / (recenter * integral)
        if not self.measuring:
            command = self.drift + self.error / recenter
            speed = float(np.hypot(*command))
            self.at_bound = speed > params.max_speed_m_per_s
            if self.at_bound:
                command = command * (params.max_speed_m_per_s / speed)
            jog = _rotated(command, rotation)
            self._mic.start_piezo_jog(float(jog[0]), float(jog[1]))
            self.jog = jog
        self.history.append((t, self.error[0], self.error[1], self.drift[0], self.drift[1]))
        # Measuring, the field walks free, so every frame is the next one's
        # reference (a chain of short steps); tracking, the field is held and a
        # reference lasts until the field has used half the window.
        edge = _REFERENCE_LIMIT * (self._radius or 0.0)
        if self.measuring or (self._radius is not None and step > edge):
            self._take_reference(frame, t, pixel, position)
        self.state = ToolState.RUNNING
        self.status = self._status_line()

    def _check_direction(self, t: float, dt: float) -> bool:
        """Stop the jog if it moved the field away rather than holding it; True if it did.

        Uncancelled, the drift carries the field ``|v| t`` along ``v``. A jog
        of the right sign and axes leaves it near zero; a reversed one doubles
        it; one turned past ~75 degrees walks it sideways. So a field that has
        gone further along ``v`` than 3/4 of the uncancelled walk, or further
        in any direction than 1.5 times it, was moved by the jog, the wrong
        way. Tested only once the walk outgrows registration noise.

        Every frame already in flight when the jog was sent shows the drift
        uncancelled: the frame being scanned, and in the console the one the
        worker had not reached (frames are processed off the GUI thread). The
        first version of this check ignored that and, on the console's own
        live path, stopped a correct jog 0.6 s in (83 pm walked against 95 pm
        uncancelled). So the walk may include ``2 dt`` of uncancelled drift,
        dt the longest frame interval seen — a reversed jog still clears it
        within about four frames.
        """
        if self._check_from is None:
            return False
        self._check_latency = max(self._check_latency, 2.0 * dt)
        elapsed = t - self._check_from
        speed = float(np.hypot(*self._check_drift))
        walked = float(np.hypot(*self.error))
        along = float(self.error @ self._check_drift) / speed if speed > 0.0 else 0.0
        floor = max(0.25 * (self._radius or 0.0), _CHECK_FLOOR_M)
        allowed = speed * min(self._check_latency, elapsed)
        if walked > floor + allowed and (
            along > 0.75 * speed * elapsed + allowed
            or walked > 1.5 * speed * elapsed + floor + allowed
        ):
            self._mic.stop_piezo_jog()
            self.jog = np.zeros(2)
            self._check_from = None
            self.axes_verified = False
            self.state = ToolState.ERROR
            self.status = (
                f"the jog moved the field AWAY ({walked * 1e12:.0f} pm in {elapsed:.1f} s, "
                f"where the uncancelled drift walks {speed * elapsed * 1e12:.0f} pm): the "
                "piezo's sign or axes do not match the image's (check piezo_jog and "
                "scan_to_stage_rotation_rad). Jog stopped."
            )
            return True
        if speed * (elapsed - self._check_latency) >= 3.0 * floor:
            self._check_from, self.axes_verified = None, True
        elif elapsed >= _CHECK_MAX_S:
            self._check_from = None  # too slow a drift to tell; axes_verified stays None
        return False

    def _window(self, frame: np.ndarray, pixel: float) -> tuple[float, int]:
        """The search radius for this field and the binning registration may use.

        On a lattice the radius MUST be under half the shortest repeat, or a
        shift is only known modulo the lattice (``estimate_shift`` refuses
        otherwise). A drift that outruns that window between two frames is one
        this tracker cannot follow on a crystal without a landmark. Read off
        the full-resolution reference, so binning cannot hide a fine lattice.
        """
        params = self.params
        assert isinstance(params, DriftTrackerParams)
        radius = params.search_fraction * pixel * frame.shape[1]
        try:
            repeats = lattice_ambiguity(frame, pixel)
        except Exception:  # noqa: BLE001 — no lattice read means no lattice bound
            repeats = ()
        factor = max(1, min(frame.shape) // _REGISTRATION_PX)
        if repeats:
            shortest = min(math.hypot(*t) for t in repeats)
            radius = min(radius, 0.45 * shortest)
            while factor > 1 and pixel * factor > shortest / _PX_PER_REPEAT:
                factor -= 1
        return radius, factor

    def _status_line(self) -> str:
        limit = (
            ""
            if self.speed_limit_m_per_s is None
            else f"; this field and frame rate follow up to "
            f"{self.speed_limit_m_per_s * 1e12:.0f} pm/s"
        )
        if self.measuring:
            return f"measuring the drift, stage still ({len(self._samples)} frames){limit}"
        off = np.hypot(*self.error) * 1e12
        if self.too_fast:
            every = self.frame_interval_s or 0.0
            return (
                f"TOO FAST: frames {every:.1f} s apart, and on this lattice that follows up "
                f"to {(self.speed_limit_m_per_s or 0.0) * 1e12:.0f} pm/s. Shorten the "
                "live-view frame (Settings > Live view), or zoom out to a landmark."
            )
        j = self.jog * 1e12
        head = "AT SPEED BOUND, correcting" if self.at_bound else "correcting"
        return (
            f"{head}: piezo moving at ({j[0]:+.0f}, {j[1]:+.0f}) pm/s against the drift; "
            f"field {off:.0f} pm off"
        )

    def on_live_paused(self) -> None:
        super().on_live_paused()
        if self.running:
            self._reference = None
            v = self.jog * 1e12
            self.status = (
                f"no live frames: still correcting at the last velocity ({v[0]:+.0f}, "
                f"{v[1]:+.0f}) pm/s, unmeasured; feedback resumes with live view"
            )


def _binned(frame: np.ndarray, factor: int) -> np.ndarray:
    """``frame`` averaged over ``factor`` x ``factor`` blocks (trimmed to fit); itself at 1."""
    if factor <= 1:
        return frame
    h, w = (frame.shape[0] // factor) * factor, (frame.shape[1] // factor) * factor
    return frame[:h, :w].reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3))


__all__ = ["DriftTracker", "DriftTrackerParams"]
