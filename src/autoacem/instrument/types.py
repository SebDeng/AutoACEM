"""Core value types shared by every adapter, recipe, and service.

Unit conventions (SI, matching AutoScript's own convention):
- lengths in meters (field of view, defocus, stage x/y/z, pixel size)
- angles in radians (stage alpha/beta)
- times in seconds (dwell, exposure)
"""

from __future__ import annotations

import enum
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

#: Slack allowed on a region's far edge. The fractions are arithmetic —
#: ``left + width`` is routinely computed from metres and a field of view —
#: so a box that lands one float ulp outside the field is a rounding artifact,
#: not an operator asking to scan off the raster.
_REGION_EDGE_TOL = 1e-9


class OpticalMode(str, enum.Enum):
    STEM = "stem"
    TEM = "tem"


class StagePosition(BaseModel):
    """Stage coordinates. ``None`` means "leave this axis unchanged"."""

    model_config = ConfigDict(frozen=True)

    x: float | None = None
    y: float | None = None
    z: float | None = None
    alpha: float | None = None
    beta: float | None = None

    def merged_over(self, base: StagePosition) -> StagePosition:
        """Return ``base`` updated with every non-None axis of ``self``."""
        return StagePosition(
            x=self.x if self.x is not None else base.x,
            y=self.y if self.y is not None else base.y,
            z=self.z if self.z is not None else base.z,
            alpha=self.alpha if self.alpha is not None else base.alpha,
            beta=self.beta if self.beta is not None else base.beta,
        )


class PiezoState(BaseModel):
    """The piezo stage: where it has moved the sample, and how fast it is moving it.

    Stage axes, metres and metres per second. The piezo rides on the
    mechanical stage and moves the specimen by picometres to micrometres, so
    ``x``/``y`` is its OWN displacement, not the stage's position
    (``Microscope.get_stage``). While it jogs, ``vx``/``vy`` is the velocity it
    was asked for and ``moving`` is true; a jog that has reached the end of the
    travel stops moving with the velocity still recorded, which is what tells
    "stopped by us" from "stopped by the limit".
    """

    model_config = ConfigDict(frozen=True)

    x: float = 0.0
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    moving: bool = False

    @property
    def jogging(self) -> bool:
        return (self.vx, self.vy) != (0.0, 0.0)


class BeamShift(BaseModel):
    """Where the probe's scan frame is centred, as an offset from the unshifted centre.

    The one beam-positioning coordinate AutoACEM speaks, in metres on the
    specimen, in the frame contract's axes (x along columns, y along rows,
    ``Microscope.acquire_stem_frames``). A scan acquired under a shift is
    centred on ``stage + shift``; a parked probe rests exactly at it. It is
    a *deflector* state, not a stage one: it moves in microseconds, never
    settles mechanically, and reaches only a few field-widths before the
    optics stop being the ones that were tuned — which is why the plan
    driver refuses a park or shift beyond a declared reach before the
    write, the way it refuses a stage move outside the travel.
    """

    model_config = ConfigDict(frozen=True)

    x: float = 0.0
    y: float = 0.0

    def offset(self, dx: float, dy: float) -> BeamShift:
        return BeamShift(x=self.x + dx, y=self.y + dy)

    @property
    def radius(self) -> float:
        return float((self.x**2 + self.y**2) ** 0.5)


class ScanRegion(BaseModel):
    """A sub-rectangle of the field, in fractions of it, origin top-left.

    The mechanism for scanning *part* of a frame: the field of view, the
    magnification and the pixel pitch all stay exactly what they are, and
    only the raster is shortened — AutoScript's ``Region(RELATIVE,
    Rectangle(...))``, which is what the banded live view already drives on
    the column. The opposite of the wrong first attempt at this, which shrank
    the field of view until the column refused it.

    Origin top-left means ``top`` counts from row 0 of the frame, and the
    frame contract puts row 0 at the low-``y`` edge (rows follow stage +y) —
    so a region is stated in the same coordinates a frame's pixels are read
    in, on every backend. An adapter over a column that scans the other way
    up flips it, exactly as it flips the pixels.
    """

    model_config = ConfigDict(frozen=True)

    left: float = Field(default=0.0, ge=0.0, le=1.0, description="fraction of the field")
    top: float = Field(default=0.0, ge=0.0, le=1.0, description="fraction of the field")
    width: float = Field(default=1.0, gt=0.0, le=1.0, description="fraction of the field")
    height: float = Field(default=1.0, gt=0.0, le=1.0, description="fraction of the field")

    @model_validator(mode="after")
    def _stays_inside_the_field(self) -> ScanRegion:
        if self.left + self.width > 1.0 + _REGION_EDGE_TOL:
            raise ValueError(
                f"region runs off the field in x: left {self.left} + width {self.width} > 1"
            )
        if self.top + self.height > 1.0 + _REGION_EDGE_TOL:
            raise ValueError(
                f"region runs off the field in y: top {self.top} + height {self.height} > 1"
            )
        return self

    def pixel_slice(self, size_px: int) -> tuple[slice, slice]:
        """(rows, cols) of the ``size_px`` raster this region covers.

        Rounded to whole pixels and never empty: a region thinner than one
        pixel still scans the one pixel it falls on, because a scan that
        returns nothing is not a smaller scan, it is a failure.
        """
        return (
            _fraction_slice(self.top, self.height, size_px),
            _fraction_slice(self.left, self.width, size_px),
        )


def _fraction_slice(start_frac: float, extent: float, size_px: int) -> slice:
    size = int(size_px)
    start = max(0, min(round(start_frac * size), size - 1))
    stop = max(start + 1, min(round((start_frac + extent) * size), size))
    return slice(start, stop)


class ScanSettings(BaseModel):
    """Parameters of one STEM scan. The single source of truth at call time."""

    model_config = ConfigDict(frozen=True)

    size_px: int = Field(ge=16, le=8192, description="square frame edge, pixels")
    dwell_time_s: float = Field(gt=0, le=1.0, description="per-pixel dwell, seconds")
    #: Scan only this sub-rectangle of the ``size_px`` raster; ``None`` (the
    #: default) is the whole field. The returned frame is the crop, at the
    #: same field of view and the same pixel pitch as the full scan would
    #: have had, and carries the region in ``FrameMetadata.extra["region"]``.
    region: ScanRegion | None = None


class DiffractionSettings(BaseModel):
    """Parameters of one stationary-probe exposure onto a camera.

    The diffraction-plane counterpart of :class:`ScanSettings`: no raster, so
    no size and no dwell — one probe, one exposure. ``position`` is where the
    probe is put, as a beam shift from the unshifted centre; ``None`` leaves
    it where it is, which for a parked probe is where the park put it.
    """

    model_config = ConfigDict(frozen=True)

    camera: str
    exposure_s: float = Field(gt=0.0, le=60.0, description="camera exposure, seconds")
    position: BeamShift | None = None


class CameraSettings(BaseModel):
    """One TEM-mode camera exposure: the image or the diffraction pattern on a camera.

    Which of the two it is depends on the projector, not on this model:
    imaging gives pixels in metres at the specimen, diffraction gives pixels
    in radians. ``binning`` sums ``binning`` x ``binning`` pixels.

    SAED is recorded on the Ceta only at a measured low current. Every layer
    refuses it otherwise: ``microscope.refuse_ceta_in_diffraction``.
    """

    model_config = ConfigDict(frozen=True)

    camera: str
    exposure_s: float = Field(gt=0.0, le=60.0, description="camera exposure, seconds")
    binning: int = Field(default=1, ge=1, le=16)


class FourDSettings(BaseModel):
    """Parameters of one small scan into the diffraction plane (4D-STEM).

    A raster like :class:`ScanSettings`, but every position keeps its whole
    diffraction pattern instead of a detector's integral of it. Deliberately
    small: the cost is one multislice per position, and the point is to have
    a real dataset to develop 4D processing on, not to match an EMPAD's
    throughput.
    """

    model_config = ConfigDict(frozen=True)

    camera: str
    size_px: int = Field(ge=2, le=1024, description="square scan edge, probe positions")
    dwell_time_s: float = Field(gt=0.0, le=1.0, description="per-position dwell, seconds")
    #: Scan only this sub-rectangle of the ``size_px`` raster, at the same
    #: field of view and the same probe pitch.
    region: ScanRegion | None = None


@dataclass(frozen=True)
class FourDSeries:
    """One 4D-STEM dataset: a Frame per probe position, in scan order.

    Two shapes of the same thing. Materialised — ``frames`` holding every
    pattern — it is what :meth:`FourDStream.collect` returns for a set small
    enough to hold, under the adapter's memory bound (``max_4d_bytes``).
    Emptied — ``frames == ()`` with ``key``, ``positions`` and ``complete``
    set — it is what the plan driver hands a plan after streaming the set to
    the session store: the pixels are on disk under ``key``, ``positions``
    says how many landed there, and ``complete`` whether the scan finished
    or was stopped part way. ``len()`` answers for both shapes.
    """

    frames: tuple[Frame, ...]
    scan_shape: tuple[int, int]
    key: str | None = None
    #: Probe positions in the set when the frames are not held here.
    positions: int | None = None
    #: False for a set whose scan was stopped or failed before its last row.
    complete: bool = True

    def __len__(self) -> int:
        if self.frames:
            return len(self.frames)
        return 0 if self.positions is None else int(self.positions)

    @property
    def pattern_shape(self) -> tuple[int, ...]:
        """The camera's (ny, nx), or () for an empty set."""
        return () if not self.frames else tuple(np.asarray(self.frames[0].data).shape)


class FourDStream:
    """A 4D scan delivered one scan row at a time.

    ``rows()`` yields ``(row_index, frames)`` in scan order, ``frames`` being
    that row's :class:`Frame` per probe position. The adapter behind it holds
    one row at a time, so a 256 x 256 EMPAD scan costs one row of memory
    rather than two gibibytes, and a consumer — the plan driver — writes each
    row to disk as it lands, reports it, and may stop between rows.
    ``collect()`` is the materialised convenience for a set small enough to
    hold, and it is what the adapter's memory bound applies to
    (``collect_guard``, refusing with the numbers before the first row).

    ``record`` carries the per-set facts the frames cannot carry between
    them — the camera pixel, the scan pitch, the dwell, the current, the
    electrons per pattern — which a series writer puts in its attributes.

    One pass only: the rows come from a live instrument, and a second
    ``rows()`` would be a second acquisition, so it is refused rather than
    replayed. ``close()``, or leaving the context manager, ends the scan
    early; the adapter then charges the dose of the rows it delivered and no
    more, and says how many that was.
    """

    def __init__(
        self,
        *,
        scan_shape: tuple[int, int],
        pattern_shape: tuple[int, int],
        camera: str,
        record: Mapping[str, Any],
        rows: Iterator[tuple[int, tuple[Frame, ...]]],
        collect_guard: Callable[[], None] | None = None,
    ) -> None:
        self.scan_shape = (int(scan_shape[0]), int(scan_shape[1]))
        self.pattern_shape = (int(pattern_shape[0]), int(pattern_shape[1]))
        self.camera = camera
        self._record: Mapping[str, Any] = MappingProxyType(dict(record))
        self._rows = rows
        self._guard = collect_guard
        self._taken = False
        self._closed = False

    @property
    def record(self) -> Mapping[str, Any]:
        """The per-set facts, read-only: what the series' attributes are made of."""
        return self._record

    @property
    def positions(self) -> int:
        """Probe positions the whole scan would deliver."""
        return self.scan_shape[0] * self.scan_shape[1]

    def rows(self) -> Iterator[tuple[int, tuple[Frame, ...]]]:
        """The rows, once: ``(row_index, frames)`` in scan order."""
        if self._taken:
            raise RuntimeError(
                "a FourDStream is one pass: its rows were already taken, and a second pass "
                "would be a second acquisition"
            )
        self._taken = True
        return self._iterate()

    def _iterate(self) -> Iterator[tuple[int, tuple[Frame, ...]]]:
        try:
            yield from self._rows
        finally:
            self.close()

    def __iter__(self) -> Iterator[tuple[int, tuple[Frame, ...]]]:
        return self.rows()

    def collect(self) -> FourDSeries:
        """Every remaining row, materialised — refused past the memory bound first."""
        if self._guard is not None:
            self._guard()
        frames: list[Frame] = []
        for _index, row in self.rows():
            frames.extend(row)
        return FourDSeries(
            frames=tuple(frames),
            scan_shape=self.scan_shape,
            positions=len(frames),
            complete=len(frames) == self.positions,
        )

    def close(self) -> None:
        """End the scan here. Idempotent; the adapter settles what was swept."""
        if self._closed:
            return
        self._closed = True
        close = getattr(self._rows, "close", None)
        if close is not None:
            close()

    def restamped(self, fn: Callable[[Frame], Frame]) -> FourDStream:
        """The same scan with ``fn`` applied to every frame as it passes — the hybrid's restamp."""
        source = self

        def wrapped() -> Iterator[tuple[int, tuple[Frame, ...]]]:
            for index, frames in source.rows():
                yield index, tuple(fn(frame) for frame in frames)

        return FourDStream(
            scan_shape=self.scan_shape,
            pattern_shape=self.pattern_shape,
            camera=self.camera,
            record=self._record,
            rows=wrapped(),
            collect_guard=self._guard,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class InstrumentInfo(BaseModel):
    """Identity of the instrument behind an adapter."""

    model_config = ConfigDict(frozen=True)

    vendor: str
    model: str
    backend: str
    serial_number: str | None = None


class FrameMetadata(BaseModel):
    """State snapshot travelling with every acquired frame.

    Trust the metadata over script variables: it records what the instrument
    actually was at acquisition time.
    """

    model_config = ConfigDict(frozen=True)

    acquired_at: datetime
    detector: str
    optical_mode: OpticalMode
    field_of_view_m: float
    #: Real-space pitch of one pixel, metres. ``0.0`` is the sentinel a
    #: DIFFRACTION frame carries: its pixels are angles, not metres, and the
    #: geometry that does mean something is in ``extra`` —
    #: ``angular_pixel_rad``, ``pattern_pixel_rad`` and ``max_angle_rad``,
    #: alongside ``plane="diffraction"``. The field is required, so it says
    #: "not a real-space pixel" rather than inventing one.
    pixel_size_m: float
    defocus_m: float
    dwell_time_s: float
    stage: StagePosition
    is_beam_blanked: bool
    #: Explicit per-acquisition scan/image-to-stage rotation. ``None`` means
    #: the adapter has not verified the basis; it is not an implicit zero.
    scan_rotation_rad: float | None = None
    #: Where the scan frame was centred relative to the unshifted centre.
    #: ``None`` means the backend has no beam-shift read, not zero: a frame
    #: from a column whose deflectors nobody asked must not claim to be
    #: unshifted.
    beam_shift: BeamShift | None = None
    #: STEM camera length at acquisition, metres. ``None`` means the backend
    #: cannot read it — never a default it did not read.
    camera_length_m: float | None = None
    #: This detector's (inner, outer) collection semi-angles at that camera
    #: length, radians, from the site's detector geometry; ``None`` when the
    #: geometry is unknown.
    collection_angles_rad: tuple[float, float] | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class Frame:
    """One acquired image: raw data plus its metadata."""

    data: np.ndarray  # 2-D uint16/float array, shape (size_px, size_px)
    metadata: FrameMetadata


class StateSnapshot(BaseModel):
    """Restorable instrument state captured by ``Microscope.snapshot()``.

    ``optical_mode`` is recorded but deliberately NOT silently restored:
    a mode round-trip walks the aberrations, so
    ``restore`` refuses when the live mode differs, unless the caller
    explicitly acknowledges the correction state is already lost.
    """

    model_config = ConfigDict(frozen=True)

    taken_at: datetime
    optical_mode: OpticalMode
    field_of_view_m: float
    defocus_m: float
    stage: StagePosition
    is_beam_blanked: bool
    #: Beam shift at snapshot time; ``None`` on a backend without beam
    #: control, and then not restored. A parked probe is never snapshotted
    #: as parked: parking is a run-scoped act the driver always undoes, so
    #: restore only ever has a shift to put back.
    beam_shift: BeamShift | None = None
    #: Camera length at snapshot time; ``None`` on a backend without the read.
    camera_length_m: float | None = None
    #: Each STEM detector's insertion as the backend read it — ``"inserted"``,
    #: ``"retracted"``, or the vendor's own word for anything else — keyed by
    #: whole-detector name. ``None`` on a backend that cannot read insertion,
    #: and then not restored; a detector missing from the map (its read
    #: failed) is left wherever it is at restore.
    detectors: dict[str, str] | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class Magnification(BaseModel):
    """One entry of a TEM column's magnification table, as the column spells it.

    ``label`` is the key: it is what the column shows and the only thing a
    set is addressed by, because a nominal number is ambiguous across
    sub-modes: the number nearest to 50000x may be an SA step or an Mh step,
    and the two are different lens configurations.
    ``lens_mode`` is the objective lens mode (``"HM"``/``"LM"``) and
    ``sub_mode`` the magnification sub-mode (``"SA"``, ``"Mh"``, ``"LM"``...),
    both in the vendor's own words; either may be ``None`` when the backend
    does not say.
    """

    model_config = ConfigDict(frozen=True)

    label: str
    nominal: float
    lens_mode: str | None = None
    sub_mode: str | None = None


class CameraLength(BaseModel):
    """One TEM camera-length preset: the column's label and its nominal length."""

    model_config = ConfigDict(frozen=True)

    label: str
    nominal_m: float


class ApertureState(BaseModel):
    """One aperture mechanism (C1, C2, C3, objective, SA) as read.

    ``state`` is ``"inserted"``/``"retracted"`` or the vendor's own word,
    lowercase (the detector-insertion vocabulary). ``selected`` is the
    selected aperture's name (``"150"``, ``"40"``) — the name is the size in
    micrometres on this column, but it is a name, not a number. The position
    is the mechanism's (x, y) in metres; it differs per aperture slot.
    """

    model_config = ConfigDict(frozen=True)

    mechanism: str
    state: str
    selected: str | None = None
    available: tuple[str, ...] = ()
    position_m: tuple[float, float] | None = None


class TemState(BaseModel):
    """A TEM column's state in one read — what the agent looks at before acting.

    Every field is optional because every field is its own vendor read, and a
    state dump reports what it could not read instead of failing whole: the
    reason is in ``unread`` (field -> message). Units: metres, radians,
    amperes. ``deflectors`` holds the four TEM deflector pairs
    (``Microscope.TEM_DEFLECTORS``): beam and image shift in metres, beam
    tilt and condenser stigmator in the vendor's own units. In STEM it also
    holds the scan's field, where the paused probe rests (frame fractions,
    ``Microscope.get_paused_probe_position``) and each whole detector's
    insertion and gain.
    """

    model_config = ConfigDict(frozen=True)

    optical_mode: str | None = None
    vacuum: str | None = None
    projector_mode: str | None = None
    column_valves: str | None = None
    screen: str | None = None
    screen_current_a: float | None = None
    blanked: bool | None = None
    objective_lens_mode: str | None = None
    magnification: Magnification | None = None
    spot_size_index: int | None = None
    beam_diameter_m: float | None = None
    illumination_mode: str | None = None
    camera_length: CameraLength | None = None
    beam_stop: str | None = None
    stage: StagePosition | None = None
    holder: str | None = None
    stage_moving: bool | None = None
    deflectors: dict[str, tuple[float, float]] = Field(default_factory=dict)
    apertures: dict[str, ApertureState] = Field(default_factory=dict)
    field_of_view_m: float | None = None
    paused_probe: tuple[float, float] | None = None
    detectors: dict[str, str] = Field(default_factory=dict)
    detector_gains: dict[str, float] = Field(default_factory=dict)
    unread: dict[str, str] = Field(default_factory=dict)


@dataclass(frozen=True)
class TimingOverheads:
    """What a stop costs the column beyond the beam time it asks for.

    Zero on the twin, where nothing has to move; on a column, one park costs
    a beam-shift write and one scan costs the generator's set-up. The
    backend config carries the site's measured numbers and
    ``Microscope.timing_overheads()`` hands them out, so anything that
    prices a run before it starts (``engineering.Estimate``) spends the
    column's own figures rather than a constant in code.

    Lives here, next to the contract it is read through, and is re-exported
    from ``engineering`` — which imports this module, so the dependency runs
    one way only.
    """

    park_s: float = 0.0
    scan_s: float = 0.0


def utc_now() -> datetime:
    return datetime.now(UTC)


__all__ = [
    "ApertureState",
    "BeamShift",
    "CameraLength",
    "CameraSettings",
    "DiffractionSettings",
    "FourDSeries",
    "FourDSettings",
    "FourDStream",
    "Frame",
    "FrameMetadata",
    "InstrumentInfo",
    "Magnification",
    "OpticalMode",
    "PiezoState",
    "ScanRegion",
    "ScanSettings",
    "StagePosition",
    "StateSnapshot",
    "TemState",
    "TimingOverheads",
    "utc_now",
]
