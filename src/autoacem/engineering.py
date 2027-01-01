"""Atomic engineering records: one chain of evidence per patterning act (DESIGN §3.12).

A record is *where it was drawn* (a stored frame), *what was drawn* (shapes,
each with its own exposure), *how it was run* (cycles, budget) and *what
came of it* (the run's outcome and its witness frames). The console edits
records; the ``beam_pattern`` recipe executes their shapes; the store keeps
one JSON file per record under the session's hidden tree — a record is
small and rewritten whole, the set of records grows one file at a time
(DESIGN §3.11 growth rule).

A record's shapes compile to a :class:`Programme` — the ordered passes the
run executes, each either a hardware sub-rectangle *scan* (an axis-aligned
region, scanned in place) or a list of *parks* (points, paths, and regions
turned off the frame axes, which no scan generator can draw) — together with
the :class:`Estimate` that prices it before the beam is unblanked.
"""

from __future__ import annotations

import json
import logging
import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .errors import RecipeError

# The record model prices a run in the same overheads the microscope hands
# out, so the type lives with the instrument contract and is re-exported
# here — ``engineering`` imports ``instrument.types``, never the reverse.
from .instrument.types import ScanRegion, ScanSettings, TimingOverheads, utc_now
from .observation.records import FrameRef
from .plans.patterns import (
    FrameGeometry,
    ScanType,
    Stop,
    Stream,
    path_stream,
    points_stream,
    region_stream,
)

logger = logging.getLogger(__name__)

ShapeKind = Literal["points", "path", "region"]
RecordSchedule = Literal["sequential", "interleaved"]
RecordState = Literal["draft", "running", "done", "failed", "stopped"]
PassMode = Literal["scan", "parks"]
Vertex = tuple[float, float]

#: A box turned by less than this off the frame axes counts as axis-aligned.
_ANGLE_TOL_RAD = 1e-6
#: A grid point this far outside a box still counts as inside it.
_INSIDE_TOL_M = 1e-12
#: What the scan generator accepts, as ``plans.params.SizePx`` states it.
_SIZE_PX_MIN, _SIZE_PX_MAX = 16, 8192
#: Grid cells a rotated region may search before it is refused. A micron of
#: field at an atomic pitch is fifty million candidates and gigabytes of
#: tuples; the operator wants to hear "coarsen the pitch", not watch the
#: console swap. The count itself stays exact and cheap (``_row_span``).
_MAX_GRID_CELLS = 1_000_000
#: Beyond this many candidate cells even the row-by-row count is a stall
#: (a hundred microns of field at an atomic pitch is half a million rows),
#: so the count falls back to the bounding grid — an over-estimate, which
#: is what a number nobody can run is allowed to be.
_MAX_COUNT_CELLS = 50_000_000
#: A box edge this far outside the field is a rounding, not a box off the
#: frame: ``left`` and ``top`` are arithmetic on metres and a field of view.
_EDGE_TOL = 1e-9


def _scan_dwell_limit_s() -> float:
    """The longest pixel dwell the scan generator accepts, read off the contract.

    ``ScanSettings`` is where the limit lives; taking it from the field's own
    constraint rather than repeating the number keeps the console's warning
    and the run's refusal on one source (DESIGN red line: no second copy of a
    site constant).
    """
    for constraint in ScanSettings.model_fields["dwell_time_s"].metadata:
        limit = getattr(constraint, "le", None)
        if limit is not None:
            return float(limit)
    return math.inf  # pragma: no cover — the contract has always had a cap


_MAX_SCAN_DWELL_S = _scan_dwell_limit_s()


def _new_id() -> str:
    return uuid.uuid4().hex


def axis_aligned_angle(angle_rad: float) -> bool:
    """Whether a box turned by this angle still lies on the frame's own axes.

    A multiple of a right angle (within tolerance) is the same box with its
    sides swapped, so it is scanned in place; anything else is parked over.
    One rule, asked by the geometry that runs it and by the dock that greys
    out what a hardware scan cannot offer.
    """
    quarters = round(angle_rad / (math.pi / 2.0))
    return abs(angle_rad - quarters * (math.pi / 2.0)) <= _ANGLE_TOL_RAD


#: The twin's overheads, and the default everywhere: beam time is all it costs.
_NO_OVERHEADS = TimingOverheads()


@dataclass(frozen=True)
class RegionGeometry:
    """A region in metres on its reference frame: the box, turned, on a grid.

    ``corners_m`` and ``is_axis_aligned`` are derived, not passed. A box
    turned by a multiple of a right angle *is* an axis-aligned box, so the
    angle is normalised away (and the sides swapped for an odd multiple) —
    which is what decides, once, whether the region is scanned in place or
    parked over pixel by pixel.

    A region with no area cannot be built: mid-drag every box passes through
    a line, and the console asks for its numbers on every mouse move, so the
    refusal belongs here at the door where every caller already forgives it
    (``stop_count`` counts nothing, ``compile_programme`` skips the shape
    with a warning) rather than surfacing from some arithmetic later on.
    """

    centre_m: tuple[float, float]
    width_m: float
    height_m: float
    #: The frame this box was measured on, and the pitch it was drawn with:
    #: what ``pixel_count`` needs to answer without being asked again.
    fov_m: float
    pitch_m: float
    angle_rad: float = 0.0
    scan_type: ScanType = "serpentine"
    corners_m: tuple[tuple[float, float], ...] = field(init=False, default=())
    is_axis_aligned: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        if self.width_m <= 0.0 or self.height_m <= 0.0:
            raise ValueError(
                f"region has no area: {self.width_m} m wide by {self.height_m} m high"
            )
        angle = float(self.angle_rad)
        quarters = round(angle / (math.pi / 2.0))
        aligned = axis_aligned_angle(angle)
        if aligned:
            if quarters % 2:
                width, height = self.height_m, self.width_m
                object.__setattr__(self, "width_m", width)
                object.__setattr__(self, "height_m", height)
            angle = 0.0
            object.__setattr__(self, "angle_rad", angle)
        object.__setattr__(self, "is_axis_aligned", aligned)
        cx, cy = self.centre_m
        half_w, half_h = self.width_m / 2.0, self.height_m / 2.0
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        object.__setattr__(
            self,
            "corners_m",
            tuple(
                (cx + x * cos_a - y * sin_a, cy + x * sin_a + y * cos_a)
                for x, y in (
                    (-half_w, -half_h),
                    (half_w, -half_h),
                    (half_w, half_h),
                    (-half_w, half_h),
                )
            ),
        )

    def size_px(self, fov_m: float, pitch_m: float) -> int:
        """The raster the pitch asks for, clamped to what the generator accepts."""
        if pitch_m <= 0.0:
            raise ValueError(f"pitch must be > 0 m, got {pitch_m}")
        return max(_SIZE_PX_MIN, min(_SIZE_PX_MAX, round(fov_m / pitch_m)))

    def rectangle(self, fov_m: float) -> tuple[float, float, float, float]:
        """``(left, top, width, height)`` in fractions of the field, origin top-left.

        Row index follows +y (``adapters.twin._ideal_image``), so ``top`` is
        the box's low-y edge measured from the frame's low-y edge.

        A box that does not fit the field is **refused**, never slid back
        onto it. A quarter turn swaps the sides, and an off-centre box turned
        by one leaves the frame: clamping the edges would hand the generator
        a rectangle somewhere else entirely, and the run would expose a place
        nobody drew while the overlay went on showing the true box. The
        forgiving callers (``stop_count``, ``compile_programme``) report it as
        a shape that cannot run, and the recipe refuses the run by number.
        """
        if not self.is_axis_aligned:
            raise ValueError(
                "a region turned off the frame axes has no axis-aligned rectangle; "
                "it is parked over pixel by pixel"
            )
        cx, cy = self.centre_m
        width = self.width_m / fov_m
        height = self.height_m / fov_m
        left = 0.5 + cx / fov_m - width / 2.0
        top = 0.5 + cy / fov_m - height / 2.0
        if (
            left < -_EDGE_TOL
            or top < -_EDGE_TOL
            or left + width > 1.0 + _EDGE_TOL
            or top + height > 1.0 + _EDGE_TOL
        ):
            raise ValueError("region turned off the reference frame")
        # Only the tolerance is taken back, so the fractions satisfy
        # ``ScanRegion``'s own bounds without any edge having moved.
        return (max(left, 0.0), max(top, 0.0), min(width, 1.0), min(height, 1.0))

    def scan_shape(self) -> tuple[int, int]:
        """``(columns, rows)`` of the frame an in-place scan of this region returns.

        The adapter's own arithmetic, so the console can label the grid it
        draws with the size the run will actually come back with. Refused
        for a turned region, which has no in-place scan.
        """
        size_px = self.size_px(self.fov_m, self.pitch_m)
        _, _, columns, rows = _crop_shape(self.rectangle(self.fov_m), size_px)
        return columns, rows

    def scan_pixel_centres(self) -> tuple[tuple[float, float], ...]:
        """Where the beam lands for every pixel of the in-place scan, in raster order.

        The same walk ``Programme.stops_in_order`` reports for a scanned
        pass — one grid, whether it is drawn, animated or executed.
        """
        size_px = self.size_px(self.fov_m, self.pitch_m)
        return tuple(_crop_pixel_centres(self.rectangle(self.fov_m), size_px, self.fov_m))

    def pixel_centres(self, *, limit: int) -> tuple[tuple[float, float], ...]:
        """At most ``limit`` pixel centres, evenly strided, in execution order.

        What an overlay draws: every ``step``-th centre of the walk
        :meth:`pixels` returns, reached by arithmetic instead of by building
        the grid and throwing most of it away — a full frame at an atomic
        pitch is a quarter of a million tuples for the four thousand dots
        the console keeps, on every mouse move. The whole walk comes back
        when it is shorter than ``limit``.
        """
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        cx, cy = self.centre_m
        if self.is_axis_aligned:
            columns, rows = self.scan_shape()
            size_px = self.size_px(self.fov_m, self.pitch_m)
            first_column, first_row, _, _ = _crop_shape(self.rectangle(self.fov_m), size_px)
            pitch_m = self.fov_m / size_px
            origin = -self.fov_m / 2.0 + pitch_m / 2.0
            step = max(1, math.ceil(columns * rows / limit))
            walk = []
            for index in range(0, columns * rows, step):
                row, offset = divmod(index, columns)
                if self.scan_type == "serpentine" and row % 2:
                    offset = columns - 1 - offset
                walk.append(
                    (
                        origin + (first_column + offset) * pitch_m,
                        origin + (first_row + row) * pitch_m,
                    )
                )
            return tuple(walk)

        columns, half_rows = self._grid_bounds(self.pitch_m)
        self._refuse_a_dense_grid(columns, half_rows)
        spans = [
            (first, last, row)
            for row, first, last in (
                (row, *self._row_span(row, self.pitch_m, columns))
                for row in range(-half_rows, half_rows + 1)
            )
            if first <= last
        ]
        step = max(1, math.ceil(sum(last - first + 1 for first, last, _ in spans) / limit))
        walk = []
        seen = 0
        for index, (first, last, row) in enumerate(spans):
            width = last - first + 1
            wanted = -(-seen // step) * step  # the next strided index at or after this row
            there_and_back = self.scan_type == "serpentine" and index % 2
            while wanted < seen + width:
                offset = wanted - seen
                at = last - offset if there_and_back else first + offset
                walk.append((cx + at * self.pitch_m, cy + row * self.pitch_m))
                wanted += step
            seen += width
        return tuple(walk)

    def _refuse_a_dense_grid(self, columns: int, half_rows: int) -> None:
        """Refuse to build a turned region's grid when it is absurdly fine."""
        candidates = (2 * columns + 1) * (2 * half_rows + 1)
        if candidates > _MAX_GRID_CELLS:
            raise ValueError(
                f"region too dense: {candidates} candidate cells; "
                "coarsen the pitch or shrink the box"
            )

    def _grid_bounds(self, pitch_m: float) -> tuple[int, int]:
        """Half-extents, in grid cells, of the search box around a turned region."""
        if pitch_m <= 0.0:
            raise ValueError(f"pitch must be > 0 m, got {pitch_m}")
        cos_a, sin_a = math.cos(self.angle_rad), math.sin(self.angle_rad)
        half_w, half_h = self.width_m / 2.0, self.height_m / 2.0
        reach_x = abs(half_w * cos_a) + abs(half_h * sin_a)
        reach_y = abs(half_w * sin_a) + abs(half_h * cos_a)
        return (
            math.floor(reach_x / pitch_m + 1e-9),
            math.floor(reach_y / pitch_m + 1e-9),
        )

    def _row_span(self, row: int, pitch_m: float, columns: int) -> tuple[int, int]:
        """``(first, last)`` grid column of one row that lies inside the turned box.

        A row's inside set is an interval, the box being convex, so the ends
        follow from the two edge constraints without visiting the cells
        between them — which is what lets a region be counted without being
        built. The ends are then checked against the membership test itself,
        so the closed form and :meth:`pixels` cannot disagree by a rounding.
        """
        cos_a, sin_a = math.cos(self.angle_rad), math.sin(self.angle_rad)
        half_w = self.width_m / 2.0 + _INSIDE_TOL_M
        half_h = self.height_m / 2.0 + _INSIDE_TOL_M
        dy = row * pitch_m
        low, high = -columns * pitch_m, columns * pitch_m
        for axis, offset, limit in (
            (cos_a, dy * sin_a, half_w),  # |dx cos + dy sin| <= half width
            (-sin_a, dy * cos_a, half_h),  # |dy cos - dx sin| <= half height
        ):
            if abs(axis) < 1e-15:  # this edge does not bound dx at all
                if abs(offset) > limit:
                    return (0, -1)
                continue
            edges = ((-limit - offset) / axis, (limit - offset) / axis)
            low, high = max(low, min(edges)), min(high, max(edges))
        first, last = math.ceil(low / pitch_m), math.floor(high / pitch_m)

        def inside(index: int) -> bool:
            dx = index * pitch_m
            return (
                abs(dx * cos_a + dy * sin_a) <= half_w
                and abs(-dx * sin_a + dy * cos_a) <= half_h
            )

        while first <= last and not inside(first):
            first += 1
        while last >= first and not inside(last):
            last -= 1
        while first - 1 >= -columns and inside(first - 1):
            first -= 1
        while last + 1 <= columns and inside(last + 1):
            last += 1
        return first, last

    def pixels(self, pitch_m: float, scan_type: ScanType) -> tuple[tuple[float, float], ...]:
        """Every pixel of this region, in metres from the frame centre, in walk order.

        An axis-aligned region has the generator's own grid — the crop it
        will return — so that is what comes back, in raster or serpentine
        order. A turned one has a grid aligned to the *frame* axes and
        anchored on the box centre: the beam parks where the frame's own
        coordinates say, the centre pixel always exists, rows stay
        horizontal, and only the membership test is rotated. Either way
        ``len(pixels(...)) == pixel_count``.
        """
        cx, cy = self.centre_m
        if self.is_axis_aligned:
            size_px = self.size_px(self.fov_m, pitch_m)
            rectangle = self.rectangle(self.fov_m)
            _, _, columns, _ = _crop_shape(rectangle, size_px)
            centres = _crop_pixel_centres(rectangle, size_px, self.fov_m)
            rows = [centres[at : at + columns] for at in range(0, len(centres), columns)]
        else:
            columns, half_rows = self._grid_bounds(pitch_m)
            self._refuse_a_dense_grid(columns, half_rows)
            rows = []
            for row in range(-half_rows, half_rows + 1):
                first, last = self._row_span(row, pitch_m, columns)
                if first > last:
                    continue
                dy = row * pitch_m
                rows.append([(cx + at * pitch_m, cy + dy) for at in range(first, last + 1)])
        walk: list[tuple[float, float]] = []
        for index, row in enumerate(rows):
            walk.extend(reversed(row) if scan_type == "serpentine" and index % 2 else row)
        return tuple(walk)

    @property
    def pixel_count(self) -> int:
        """Pixels this region exposes in one pass, in whichever mode it runs.

        Counted, never built: a region far too dense to park over still
        prices itself, so the console can say why it will not run. Past
        ``_MAX_COUNT_CELLS`` candidates even the row walk is a stall, and
        the bounding grid stands in as an over-estimate.
        """
        if self.is_axis_aligned:
            columns, rows = self.scan_shape()
            return columns * rows
        columns, half_rows = self._grid_bounds(self.pitch_m)
        candidates = (2 * columns + 1) * (2 * half_rows + 1)
        if candidates > _MAX_COUNT_CELLS:
            return candidates
        return sum(
            max(0, last - first + 1)
            for first, last in (
                self._row_span(row, self.pitch_m, columns)
                for row in range(-half_rows, half_rows + 1)
            )
        )

    @property
    def count_is_bound(self) -> bool:
        """Whether :attr:`pixel_count` is the bounding grid, not the true count.

        Past ``_MAX_COUNT_CELLS`` candidates the row walk is itself a stall
        and the count falls back to the search grid — an over-estimate. The
        overlay says so with a "≥", because a number nobody can run is
        allowed to be approximate but not allowed to look exact.
        """
        if self.is_axis_aligned:
            return False
        columns, half_rows = self._grid_bounds(self.pitch_m)
        return (2 * columns + 1) * (2 * half_rows + 1) > _MAX_COUNT_CELLS


def _crop_shape(
    region: tuple[float, float, float, float], size_px: int
) -> tuple[int, int, int, int]:
    """``(first column, first row, columns, rows)`` of a region's cropped frame.

    Read off ``ScanRegion.pixel_slice``, which is where the crop is defined
    and what the adapter slices the frame with — so the pixels the estimate
    counts, the grid the console draws and the frame the run returns are the
    same pixels, rather than three roundings that agree most of the time.
    """
    left, top, width, height = region
    rows, columns = ScanRegion(left=left, top=top, width=width, height=height).pixel_slice(size_px)
    return (columns.start, rows.start, columns.stop - columns.start, rows.stop - rows.start)


def _crop_pixel_centres(
    region: tuple[float, float, float, float], size_px: int, fov_m: float
) -> list[tuple[float, float]]:
    """Where the beam lands, in metres, for every pixel of a cropped scan."""
    first_column, first_row, columns, rows = _crop_shape(region, size_px)
    step = fov_m / size_px
    origin = -fov_m / 2.0 + step / 2.0
    return [
        (origin + (first_column + column) * step, origin + (first_row + row) * step)
        for row in range(rows)
        for column in range(columns)
    ]


class ShapeParams(BaseModel):
    """One shape and its exposure, in the FIB's vocabulary — the recipe's unit.

    Vertices are frame fractions ``(u, v)`` in ``[-0.5, 0.5]`` of the frame
    the shape was drawn on (``u`` along columns / stage +x, ``v`` along rows
    / stage +y). A region is the two opposite corners of its *unrotated*
    box, a path its vertices in order, points its sites.

    One dwell, whatever the kind: the time the beam spends on one stop, and
    for a region the time it spends on one pixel — the operator sets the
    exposure of a place, not of a mechanism.
    """

    model_config = ConfigDict(frozen=True)

    kind: ShapeKind = "points"
    vertices: tuple[Vertex, ...] = ((0.0, 0.0),)
    #: region only: rotation of the box about its centre, counter-clockwise
    #: on the frame axes.
    angle_rad: float = Field(
        default=0.0, ge=-math.pi, le=math.pi, json_schema_extra={"unit": "rad"}
    )
    #: Exposure of one stop (points / path) or one pixel (region).
    dwell_s: float = Field(default=0.05, gt=0.0, le=10.0, json_schema_extra={"unit": "s"})
    #: Park spacing along a path, pixel pitch across a region.
    pitch_m: float = Field(default=2e-10, gt=0.0, json_schema_extra={"unit": "m", "scale": "nm"})
    #: Repeat the whole shape this many times (the FIB's loops).
    passes: int = Field(default=1, ge=1, le=1000)
    scan_type: ScanType = "serpentine"
    closed: bool = False

    @field_validator("vertices")
    @classmethod
    def _on_the_frame(cls, vertices: tuple[Vertex, ...]) -> tuple[Vertex, ...]:
        if not vertices:
            raise ValueError("a shape needs at least one vertex")
        for u, v in vertices:
            if not (-0.5 <= u <= 0.5 and -0.5 <= v <= 0.5):
                raise ValueError(f"vertex ({u}, {v}) is outside the frame (fractions run -0.5..0.5)")
        return tuple((float(u), float(v)) for u, v in vertices)

    @property
    def box(self) -> tuple[Vertex, float, float] | None:
        """``(centre, width, height)`` in fractions for a two-corner region."""
        if self.kind != "region" or len(self.vertices) < 2:
            return None
        (u0, v0), (u1, v1) = self.vertices[0], self.vertices[1]
        return ((u0 + u1) / 2.0, (v0 + v1) / 2.0), abs(u1 - u0), abs(v1 - v0)

    def region_geometry(self, frame: FrameGeometry) -> RegionGeometry:
        """This region as metres on the frame — the box, its angle, its grid."""
        if self.kind != "region":
            raise ValueError(f"a {self.kind} shape has no region geometry")
        box = self.box
        if box is None:
            raise ValueError("a region needs two opposite corners")
        (cu, cv), width, height = box
        return RegionGeometry(
            centre_m=frame.to_metres(cu, cv),
            width_m=width * frame.field_of_view_m,
            height_m=height * frame.field_of_view_m,
            fov_m=frame.field_of_view_m,
            pitch_m=self.pitch_m,
            angle_rad=self.angle_rad,
            scan_type=self.scan_type,
        )

    def scan_settings(self, frame: FrameGeometry) -> ScanSettings:
        """The settings one pass of an axis-aligned region is acquired with.

        The single place a region becomes a scan: the compiler builds its
        passes from this, the recipe refuses a run by it before the reference
        image, and the console warns in exactly the words the run would
        refuse in. The generator's limits are ``ScanSettings``'s own, and a
        refusal comes back as a ``ValueError`` — which is what every caller
        that forgives an unrunnable shape already catches — in the operator's
        units rather than pydantic's report.
        """
        geometry = self.region_geometry(frame)
        if not geometry.is_axis_aligned:
            raise ValueError(
                "a region turned off the frame axes is parked over, not scanned in place"
            )
        left, top, width, height = geometry.rectangle(frame.field_of_view_m)
        if self.dwell_s > _MAX_SCAN_DWELL_S:
            raise ValueError(
                f"pixel dwell {self.dwell_s:.3g} s exceeds the scan limit "
                f"{_MAX_SCAN_DWELL_S:.3g} s"
            )
        try:
            return ScanSettings(
                size_px=geometry.size_px(frame.field_of_view_m, self.pitch_m),
                dwell_time_s=self.dwell_s,
                region=ScanRegion(left=left, top=top, width=width, height=height),
            )
        except ValidationError as exc:
            raise ValueError(str(exc)) from exc

    def compile(self, frame: FrameGeometry) -> Stream:
        """The stream this shape plays, in the frame's metres (park kinds only).

        An axis-aligned region has no stream: the scan generator draws it in
        place, which is faster and gentler than parking pixel by pixel, so
        asking for its parks is a mistake rather than a slow path.
        """
        if self.kind == "points":
            return points_stream(self.vertices, frame=frame, dwell_s=self.dwell_s, passes=self.passes)
        if self.kind == "path":
            return path_stream(
                self.vertices,
                frame=frame,
                pitch_m=self.pitch_m,
                dwell_s=self.dwell_s,
                passes=self.passes,
                closed=self.closed,
            )
        geometry = self.region_geometry(frame)
        if geometry.is_axis_aligned:
            raise ValueError(
                "an axis-aligned region is scanned in place by the scan generator, "
                "not compiled to parks"
            )
        return region_stream(
            geometry.pixels(self.pitch_m, self.scan_type),
            dwell_s=self.dwell_s,
            passes=self.passes,
        )

    def worst_case_exposure_s(self, fov_m: float) -> float:
        """An upper bound on *parked* beam time from the parameters alone."""
        count = len(self.vertices)
        if self.kind == "points":
            stops = count
        elif self.kind == "path":
            legs = count if self.closed else count - 1
            longest_leg = fov_m * 2**0.5
            stops = 1 + max(legs, 0) * (int(longest_leg / self.pitch_m) + 1)
        else:
            if self.box is None:
                return 0.0
            try:
                geometry = self.region_geometry(FrameGeometry(field_of_view_m=fov_m))
                if geometry.is_axis_aligned:
                    return 0.0  # the scan generator drives it: the beam never parks
                stops = geometry.pixel_count
            except ValueError:
                return 0.0  # a region that cannot be built exposes nothing
        return stops * self.dwell_s * self.passes

    def stop_count(self, fov_m: float) -> int:
        """Stops this shape makes on a frame of the given field of view.

        For a region that is its pixels in one pass, in either mode — the
        scanned ones are stops the generator makes rather than the driver.
        """
        try:
            if self.kind == "region":
                return self.region_geometry(FrameGeometry(field_of_view_m=fov_m)).pixel_count
            return len(self.compile(FrameGeometry(field_of_view_m=fov_m)).stops)
        except Exception:  # noqa: BLE001 — an incomplete shape counts as nothing
            return 0


class Shape(ShapeParams):
    """A shape in a record: ``ShapeParams`` plus an identity the console edits by."""

    shape_id: str = Field(default_factory=_new_id)

    def params(self) -> ShapeParams:
        return ShapeParams(**self.model_dump(exclude={"shape_id"}))


class RunOutcome(BaseModel):
    """What one execution of the record did, inline so the record is the evidence."""

    model_config = ConfigDict(frozen=True)

    started_at: datetime
    finished_at: datetime
    recipe: str
    params: dict[str, Any]
    data_keys: list[str]
    witness: list[FrameRef]
    exposed_s: float
    stops: int
    summary: dict[str, Any]
    error: str | None = None


class EngineeringRecord(BaseModel):
    """One atomic-engineering act: reference frame → shapes → run → witness."""

    record_id: str = Field(default_factory=_new_id)
    label: str = ""
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    reference: FrameRef
    field_of_view_m: float = Field(gt=0.0)
    shapes: list[Shape] = Field(default_factory=list)
    cycles: int = Field(default=1, ge=1, le=100)
    #: Whether the run finishes a shape before starting the next one, or
    #: gives every shape one pass in turn.
    schedule: RecordSchedule = "sequential"
    max_exposure_s: float = Field(default=60.0, gt=0.0)
    blank_between: bool = True
    state: RecordState = "draft"
    run: RunOutcome | None = None
    follow_ups: list[FrameRef] = Field(default_factory=list)

    def worst_case_exposure_s(self) -> float:
        return sum(s.worst_case_exposure_s(self.field_of_view_m) for s in self.shapes) * self.cycles

    def shape(self, shape_id: str) -> Shape | None:
        return next((s for s in self.shapes if s.shape_id == shape_id), None)

    def replace_shape(self, shape: Shape) -> None:
        self.shapes = [shape if s.shape_id == shape.shape_id else s for s in self.shapes]

    def to_params(self, scan: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """The ``beam_pattern`` parameters this record runs under (SI, JSON-ready)."""
        params: dict[str, Any] = {
            "reference": {"key": self.reference.key, "index": self.reference.index},
            "shapes": [s.params().model_dump(mode="json") for s in self.shapes],
            "cycles": self.cycles,
            "schedule": self.schedule,
            "max_exposure_s": self.max_exposure_s,
            "blank_between": self.blank_between,
            "field_of_view_m": self.field_of_view_m,
        }
        if scan:
            params.update(dict(scan))
        return params


@dataclass(frozen=True)
class Pass:
    """One pass of one shape: what the driver executes and the preview draws.

    Two modes, decided by the geometry: ``scan`` hands the generator a
    sub-rectangle of the raster (the region and its ``size_px``), ``parks``
    hands the driver a list of stops. ``index`` is 1-based — pass ``index``
    of ``total`` for its shape.
    """

    shape_id: str
    kind: ShapeKind
    mode: PassMode
    index: int
    total: int
    #: parks mode: ``(x_m, y_m, dwell_s)`` from the frame centre, in order.
    stops: tuple[Stop, ...] = ()
    #: scan mode: ``(left, top, width, height)`` in fractions of the field.
    region: tuple[float, float, float, float] | None = None
    size_px: int = 0
    dwell_s: float = 0.0
    # -- what the pass costs, worked out once and carried ---------------------
    #
    # Every pass of one shape shares one tuple of stops, and a region can be
    # a hundred thousand of them: re-walking it per pass, per cycle, in the
    # estimate, in the warnings and again in the dock's readout is what made
    # an edit stall for seconds. ``_passes_of`` computes these once per shape
    # and hands them to every pass; a hand-built ``Pass`` (a test, an edited
    # record) leaves them negative and :meth:`__post_init__` works them out.
    pixels: int = -1
    seconds: float = -1.0
    #: The furthest any stop of this pass lands from the frame centre, so the
    #: reach check can pass over a whole pass without walking it.
    reach_m: float = -1.0

    def __post_init__(self) -> None:
        if self.pixels < 0:
            object.__setattr__(self, "pixels", self._pixels())
        if self.seconds < 0.0:
            beam = (
                self.pixels * self.dwell_s
                if self.mode == "scan"
                else float(sum(stop[2] for stop in self.stops))
            )
            object.__setattr__(self, "seconds", beam)
        if self.reach_m < 0.0:
            object.__setattr__(self, "reach_m", reach_of(self.stops))

    def _pixels(self) -> int:
        """Pixels the generator paints in this pass — a park pass paints none."""
        if self.mode != "scan" or self.region is None:
            return 0
        try:
            _, _, columns, rows = _crop_shape(self.region, self.size_px)
        except ValueError:  # a rectangle with no area paints nothing, and says so here
            return 0
        return columns * rows

    @property
    def count(self) -> int:
        """Places the beam visits in this pass: parks made, or pixels painted."""
        return self.pixels if self.mode == "scan" else len(self.stops)


def reach_of(stops: Sequence[Stop]) -> float:
    """The furthest of these stops from the frame centre, in metres."""
    return max((math.hypot(x, y) for x, y, _ in stops), default=0.0)


@dataclass(frozen=True)
class Estimate:
    """What a programme costs, priced before the beam is unblanked."""

    stops: int
    pixels_scanned: int
    beam_s: float
    wall_s_twin: float
    wall_s_column: float
    #: Parked beam time as the *column* spends it: a park shorter than the
    #: column's own per-park overhead does not make a shorter exposure, it
    #: makes an exposure of the overhead — the deflector write lands, the
    #: probe rests, and the next write is what ends it. ``beam_s`` is the
    #: dwells the operator asked for; this is what a rotated region at a
    #: microsecond pitch would actually deposit. Zero-overhead backends (the
    #: twin) make the two the same number.
    parked_beam_s_column: float = 0.0


@dataclass(frozen=True)
class Programme:
    """The ordered passes of a run, and what they cost.

    Carries the field of view it was compiled for: without it a scanned
    pass is a rectangle in fractions and cannot say where the beam lands.
    """

    passes: tuple[Pass, ...]
    estimate: Estimate
    field_of_view_m: float

    def stops_in_order(self) -> list[tuple[float, float]]:
        """Every place the beam visits, in execution order, in metres.

        A scanned pass contributes its pixel centres in raster order — the
        generator's own walk — so the preview animates one toolpath whether
        the driver or the column is doing the walking.
        """
        walk: list[tuple[float, float]] = []
        for one in self.passes:
            if one.mode == "scan" and one.region is not None:
                walk.extend(_crop_pixel_centres(one.region, one.size_px, self.field_of_view_m))
            else:
                walk.extend((x, y) for x, y, _ in one.stops)
        return walk


def _passes_of(shape: ShapeParams, shape_id: str, frame: FrameGeometry) -> list[Pass]:
    """The passes one shape contributes, in its own order."""
    total = shape.passes
    if shape.kind == "region":
        geometry = shape.region_geometry(frame)
        if geometry.is_axis_aligned:
            # The settings the run will acquire this pass with, built once:
            # constructing them is also the check that it *can* be acquired,
            # so a pitch or a dwell the generator refuses drops the shape here
            # rather than between two exposures.
            settings = shape.scan_settings(frame)
            region = settings.region
            assert region is not None
            rectangle = (region.left, region.top, region.width, region.height)
            _, _, columns, rows = _crop_shape(rectangle, settings.size_px)
            pixels = columns * rows
            return [
                Pass(
                    shape_id=shape_id,
                    kind="region",
                    mode="scan",
                    index=index + 1,
                    total=total,
                    region=rectangle,
                    size_px=settings.size_px,
                    dwell_s=shape.dwell_s,
                    pixels=pixels,
                    seconds=pixels * shape.dwell_s,
                    reach_m=0.0,
                )
                for index in range(total)
            ]
    # One pass of the stream: the shape's own repeats become separate passes,
    # so the schedule can put another shape between them. The stops are one
    # tuple shared by every pass, so what they cost is priced once with them.
    single = shape.model_copy(update={"passes": 1}).compile(frame)
    seconds = float(sum(stop[2] for stop in single.stops))
    reach_m = reach_of(single.stops)
    return [
        Pass(
            shape_id=shape_id,
            kind=shape.kind,
            mode="parks",
            index=index + 1,
            total=total,
            stops=single.stops,
            dwell_s=shape.dwell_s,
            pixels=0,
            seconds=seconds,
            reach_m=reach_m,
        )
        for index in range(total)
    ]


def _estimate(passes: Sequence[Pass], overheads: TimingOverheads) -> Estimate:
    stops = sum(len(one.stops) for one in passes if one.mode == "parks")
    scans = sum(1 for one in passes if one.mode == "scan")
    beam_s = float(sum(one.seconds for one in passes))
    # A pass's stops all carry the pass's own dwell (``plans.patterns`` builds
    # every stream that way), so what the column really deposits per park is
    # one comparison per pass rather than one per stop.
    parked_column_s = float(
        sum(max(one.dwell_s, overheads.park_s) * one.count for one in passes if one.mode == "parks")
    )
    return Estimate(
        stops=stops,
        pixels_scanned=sum(one.pixels for one in passes if one.mode == "scan"),
        beam_s=beam_s,
        wall_s_twin=beam_s,
        wall_s_column=beam_s + stops * overheads.park_s + scans * overheads.scan_s,
        parked_beam_s_column=parked_column_s,
    )


def compile_programme(
    shapes: Sequence[ShapeParams | Shape],
    frame: FrameGeometry,
    *,
    schedule: RecordSchedule,
    cycles: int = 1,
    overheads: TimingOverheads = _NO_OVERHEADS,
) -> Programme:
    """Compile shapes into the ordered passes a run executes, with its estimate.

    ``sequential`` finishes each shape before starting the next; ``interleaved``
    gives every shape one pass in turn, so a shape with fewer passes simply
    drops out of the later rounds. A shape that does not compile (a region
    still being dragged out, say) contributes nothing and says so in the log,
    the way an incomplete shape has always counted as no stops.
    """
    per_shape: list[list[Pass]] = []
    for position, shape in enumerate(shapes):
        shape_id = getattr(shape, "shape_id", str(position))
        try:
            per_shape.append(_passes_of(shape, shape_id, frame))
        except (ValueError, RecipeError) as exc:
            logger.warning("engineering: shape %s does not compile, skipping it: %s", shape_id, exc)
            per_shape.append([])
    ordered: list[Pass] = []
    for _ in range(cycles):
        if schedule == "interleaved":
            for step in range(max((len(passes) for passes in per_shape), default=0)):
                ordered.extend(passes[step] for passes in per_shape if step < len(passes))
        else:
            for passes in per_shape:
                ordered.extend(passes)
    return Programme(
        passes=tuple(ordered),
        estimate=_estimate(ordered, overheads),
        field_of_view_m=frame.field_of_view_m,
    )


@dataclass(frozen=True)
class ShapeReadout:
    shape_id: str
    stops: int
    seconds: float
    mode: PassMode = "parks"
    #: Pixels one pass of this shape scans in place — 0 when it parks.
    pixels: int = 0


@dataclass(frozen=True)
class Readout:
    """Plain numbers for the dock: per-shape stops/seconds, totals, the budget."""

    shapes: tuple[ShapeReadout, ...]
    stops: int
    seconds: float
    budget_s: float
    estimate: Estimate


def readout(
    record: EngineeringRecord,
    overheads: TimingOverheads = _NO_OVERHEADS,
    *,
    programme: Programme | None = None,
) -> Readout:
    """The record's numbers for the dock: per shape, in total, and as a run.

    The per-shape numbers are one cycle of the shape; the estimate is the
    whole run, cycles and schedule included.

    ``programme`` is the compile the caller already has (the console holds
    one per edit): a compile is not free, and doing it twice for one keypress
    is what the dock used to do on every mouse move.
    """
    frame = FrameGeometry(field_of_view_m=record.field_of_view_m)
    per_shape = []
    for shape in record.shapes:
        stops = shape.stop_count(record.field_of_view_m)
        mode: PassMode = "parks"
        pixels = 0
        if shape.kind == "region":
            seconds = stops * shape.dwell_s * shape.passes
            try:
                if shape.region_geometry(frame).is_axis_aligned:
                    mode, pixels = "scan", stops
            except ValueError:  # an incomplete region: nothing to scan yet
                pass
        else:
            seconds = stops * shape.dwell_s
        per_shape.append(ShapeReadout(shape.shape_id, stops, seconds, mode, pixels))
    worst = record.worst_case_exposure_s()
    budget = min(worst, record.max_exposure_s) if worst > 0.0 else record.max_exposure_s
    if programme is None:
        programme = compile_programme(
            record.shapes,
            frame,
            schedule=record.schedule,
            cycles=record.cycles,
            overheads=overheads,
        )
    return Readout(
        shapes=tuple(per_shape),
        stops=sum(s.stops for s in per_shape),
        seconds=sum(s.seconds for s in per_shape),
        budget_s=budget,
        estimate=programme.estimate,
    )


class EngineeringStore:
    """One JSON file per record under ``<folder>/``; rewritten atomically per save."""

    def __init__(self, folder: Path | str) -> None:
        self._folder = Path(folder)
        self._records: dict[str, EngineeringRecord] = {}
        if self._folder.is_dir():
            for stale in self._folder.glob("*.json.tmp"):
                # A save writes the scratch file and replaces the record with
                # it; a crash between the two leaves the scratch behind forever.
                try:
                    stale.unlink()
                except OSError as exc:  # pragma: no cover — a read-only folder
                    logger.warning("engineering: could not remove %s: %s", stale.name, exc)
            for path in sorted(self._folder.glob("*.json")):
                try:
                    record = EngineeringRecord.model_validate_json(path.read_text(encoding="utf-8"))
                except (ValidationError, ValueError, OSError) as exc:
                    logger.warning("engineering: skipping %s: %s", path.name, exc)
                    continue
                self._records[record.record_id] = record

    @property
    def folder(self) -> Path:
        return self._folder

    def list(self) -> list[EngineeringRecord]:
        return sorted(self._records.values(), key=lambda r: r.created_at)

    def get(self, record_id: str) -> EngineeringRecord | None:
        return self._records.get(record_id)

    def save(self, record: EngineeringRecord) -> None:
        record.updated_at = utc_now()
        self._folder.mkdir(parents=True, exist_ok=True)
        path = self._folder / f"{record.record_id}.json"
        scratch = path.with_suffix(".json.tmp")
        scratch.write_text(
            json.dumps(record.model_dump(mode="json"), indent=2, sort_keys=True), encoding="utf-8"
        )
        scratch.replace(path)
        self._records[record.record_id] = record

    def delete(self, record_id: str) -> None:
        self._records.pop(record_id, None)
        path = self._folder / f"{record_id}.json"
        if path.exists():
            path.unlink()

    def for_frame(self, key: str, index: int) -> list[EngineeringRecord]:
        """Records drawn on this frame."""
        return [r for r in self.list() if r.reference.key == key and r.reference.index == index]

    def witnessing(self, key: str, index: int) -> list[EngineeringRecord]:
        """Records for which this frame is a witness or a follow-up comparison."""
        found = []
        for record in self.list():
            refs = list(record.follow_ups) + (record.run.witness if record.run else [])
            if any(ref.key == key and ref.index == index for ref in refs):
                found.append(record)
        return found


__all__ = [
    "EngineeringRecord",
    "EngineeringStore",
    "Estimate",
    "Pass",
    "PassMode",
    "Programme",
    "Readout",
    "RecordSchedule",
    "RecordState",
    "RegionGeometry",
    "RunOutcome",
    "Shape",
    "ShapeKind",
    "ShapeParams",
    "ShapeReadout",
    "TimingOverheads",
    "axis_aligned_angle",
    "compile_programme",
    "reach_of",
    "readout",
]
