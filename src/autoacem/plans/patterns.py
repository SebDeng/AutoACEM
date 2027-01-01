"""Pattern geometry: what a FIB calls patterns, as pure values (DESIGN §3.12).

On a FIB-SEM the operator takes an image, draws patterns on it — points,
lines, rectangles — with a dwell, a pitch and a number of passes, and the
pattern generator walks the ion beam through them. The lowest form is the
*stream file*: a list of ``(dwell, x, y)`` the beam plays back verbatim, and
every drawn shape is compiled down to it. That is exactly the shape STEM
atomic engineering needs — a probe placed at atom sites, walked along a
line, or rastered over a patch — so this module keeps the vocabulary and
compiles every pattern to one :class:`Stream`.

Everything here is pure geometry. Patterns are authored in **frame
fractions** of the reference image — ``u`` along columns (stage +x),
``v`` along rows (stage +y), both in ``[-0.5, 0.5]`` with ``(0, 0)`` at the
frame centre — and compiled to metres with that frame's field of view. A
fraction, not a pixel, so the same pattern means the same thing at any
``size_px``, and not metres, so an operator never types a number in a unit
the frame did not have. The reference frame must have been acquired at scan
rotation zero, the only rotation AutoACEM drives; a pattern is refused on a
frame that was not.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

from ..errors import RecipeError
from ..instrument.types import BeamShift, FrameMetadata

#: One beam position and its exposure, in metres from the frame centre.
Stop = tuple[float, float, float]  # (x_m, y_m, dwell_s)

ScanType = Literal["raster", "serpentine"]


@dataclass(frozen=True)
class FrameGeometry:
    """The part of a reference frame a pattern needs: how wide it is."""

    field_of_view_m: float

    @classmethod
    def of(cls, metadata: FrameMetadata) -> FrameGeometry:
        """From a frame's own metadata — never from what the script believed.

        Refuses a frame whose scan rotation is not verified zero: with the
        raster rotated, ``u``/``v`` would not be stage x/y and the pattern
        would land somewhere the operator did not draw it.
        """
        rotation = metadata.scan_rotation_rad
        if rotation is None or abs(rotation) > 1e-9:
            raise RecipeError(
                "the reference frame was acquired at an unverified or non-zero scan "
                f"rotation ({rotation!r} rad); patterns are authored at rotation 0 only"
            )
        return cls(field_of_view_m=float(metadata.field_of_view_m))

    @property
    def half_width_m(self) -> float:
        return self.field_of_view_m / 2.0

    def to_metres(self, u: float, v: float) -> tuple[float, float]:
        return u * self.field_of_view_m, v * self.field_of_view_m


@dataclass(frozen=True)
class Stream:
    """A compiled pattern: the stops the beam will visit, in order, in metres."""

    stops: tuple[Stop, ...]
    #: Where the stream came from, for the audit and the run summary.
    kind: str
    passes: int = 1

    @property
    def total_dwell_s(self) -> float:
        return float(sum(stop[2] for stop in self.stops))

    @property
    def reach_m(self) -> float:
        """Furthest stop from the frame centre — the reach the driver must allow."""
        return max((math.hypot(x, y) for x, y, _ in self.stops), default=0.0)

    def as_shifts(self) -> list[tuple[BeamShift, float]]:
        return [(BeamShift(x=x, y=y), dwell) for x, y, dwell in self.stops]


def _check_fraction(name: str, value: float) -> float:
    value = float(value)
    if not (-0.5 <= value <= 0.5):
        raise RecipeError(
            f"{name} = {value} is outside the reference frame (fractions run -0.5..0.5)"
        )
    return value


def parse_points(text: str) -> list[tuple[float, float]]:
    """``"u,v; u,v; ..."`` -> fractions, validated against the frame.

    The console's schema-generated form has no list widget, so a point list
    travels as text; this is its one parser, and it refuses anything off the
    frame rather than clamp it — a clamped point is a point the operator did
    not draw.
    """
    points: list[tuple[float, float]] = []
    for index, chunk in enumerate(text.replace("\n", ";").split(";")):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [part.strip() for part in chunk.split(",")]
        if len(parts) != 2:
            raise RecipeError(f"point {index + 1} ({chunk!r}) is not 'u,v'")
        try:
            u, v = float(parts[0]), float(parts[1])
        except ValueError as exc:
            raise RecipeError(f"point {index + 1} ({chunk!r}) is not numeric") from exc
        points.append(
            (_check_fraction(f"point {index + 1} u", u), _check_fraction(f"point {index + 1} v", v))
        )
    if not points:
        raise RecipeError("the pattern has no points")
    return points


def _repeat(stops: Sequence[Stop], passes: int, kind: str) -> Stream:
    if passes < 1:
        raise RecipeError(f"passes must be >= 1, got {passes}")
    return Stream(stops=tuple(stops) * passes, kind=kind, passes=passes)


def points_stream(
    points: Iterable[tuple[float, float]],
    *,
    frame: FrameGeometry,
    dwell_s: float,
    passes: int = 1,
) -> Stream:
    """Park at each point in turn: the FIB's point pattern list."""
    if dwell_s <= 0.0:
        raise RecipeError(f"dwell must be > 0 s, got {dwell_s}")
    stops = [(*frame.to_metres(u, v), float(dwell_s)) for u, v in points]
    return _repeat(stops, passes, "points")


def path_stream(
    vertices: Sequence[tuple[float, float]],
    *,
    frame: FrameGeometry,
    pitch_m: float,
    dwell_s: float,
    passes: int = 1,
    closed: bool = False,
) -> Stream:
    """Walk a polyline, one park per ``pitch_m`` along it: the FIB's line pattern.

    The vertices are visited exactly; between them the segment is divided
    into the fewest steps of at most ``pitch_m``, so a pitch that does not
    divide a segment shortens the steps rather than skipping the far end.
    ``closed`` adds the return leg (a polygon outline).
    """
    if pitch_m <= 0.0:
        raise RecipeError(f"pitch must be > 0 m, got {pitch_m}")
    if dwell_s <= 0.0:
        raise RecipeError(f"dwell must be > 0 s, got {dwell_s}")
    if len(vertices) < 2:
        raise RecipeError("a path needs at least two vertices")
    metres = [frame.to_metres(u, v) for u, v in vertices]
    if closed:
        metres.append(metres[0])
    stops: list[Stop] = [(metres[0][0], metres[0][1], float(dwell_s))]
    for (x0, y0), (x1, y1) in pairwise(metres):
        length = math.hypot(x1 - x0, y1 - y0)
        steps = max(1, math.ceil(length / pitch_m - 1e-9))
        for i in range(1, steps + 1):
            t = i / steps
            stops.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, float(dwell_s)))
    return _repeat(stops, passes, "path")


def region_stream(
    pixels: Iterable[tuple[float, float]],
    *,
    dwell_s: float,
    passes: int = 1,
) -> Stream:
    """Park over a region's pixel grid: the fallback for a turned region.

    The grid is already in metres (``engineering.RegionGeometry.pixels``
    builds it, because only the region knows which grid points fall inside
    its rotated box); this is the one place that turns any list of places
    into the stream the driver plays.
    """
    if dwell_s <= 0.0:
        raise RecipeError(f"dwell must be > 0 s, got {dwell_s}")
    stops = [(float(x), float(y), float(dwell_s)) for x, y in pixels]
    if not stops:
        raise RecipeError("the region has no pixels at this pitch")
    return _repeat(stops, passes, "region")


def rectangle_stream(
    *,
    frame: FrameGeometry,
    center: tuple[float, float],
    width: float,
    height: float,
    pitch_m: float,
    dwell_s: float,
    passes: int = 1,
    scan_type: ScanType = "serpentine",
) -> Stream:
    """Fill a rectangle with parks on a square pitch: the FIB's rectangle pattern.

    ``width``/``height`` are frame fractions like the centre. Rows run along
    ``u`` and advance along ``v``; ``serpentine`` reverses alternate rows so
    the probe never flies back across the exposed area, ``raster`` always
    starts rows from the same side (the FIB's default, kept for parity).
    The pitch is honoured exactly and the rectangle is covered from its
    corner, so the last row/column may fall short of the far edge by less
    than one pitch — never past it.
    """
    if pitch_m <= 0.0:
        raise RecipeError(f"pitch must be > 0 m, got {pitch_m}")
    if dwell_s <= 0.0:
        raise RecipeError(f"dwell must be > 0 s, got {dwell_s}")
    if width <= 0.0 or height <= 0.0:
        raise RecipeError("rectangle width and height must be > 0")
    cu, cv = _check_fraction("center u", center[0]), _check_fraction("center v", center[1])
    for name, lo, hi in (
        ("u", cu - width / 2.0, cu + width / 2.0),
        ("v", cv - height / 2.0, cv + height / 2.0),
    ):
        _check_fraction(f"rectangle {name} edge", lo)
        _check_fraction(f"rectangle {name} edge", hi)
    cx, cy = frame.to_metres(cu, cv)
    w_m, h_m = width * frame.field_of_view_m, height * frame.field_of_view_m
    cols = max(1, math.floor(w_m / pitch_m + 1e-9) + 1)
    rows = max(1, math.floor(h_m / pitch_m + 1e-9) + 1)
    x_start, y_start = cx - w_m / 2.0, cy - h_m / 2.0
    stops: list[Stop] = []
    for r in range(rows):
        y = y_start + r * pitch_m
        columns = range(cols)
        if scan_type == "serpentine" and r % 2 == 1:
            columns = range(cols - 1, -1, -1)
        for c in columns:
            stops.append((x_start + c * pitch_m, y, float(dwell_s)))
    return _repeat(stops, passes, "rectangle")


__all__ = [
    "FrameGeometry",
    "ScanType",
    "Stop",
    "Stream",
    "parse_points",
    "path_stream",
    "points_stream",
    "rectangle_stream",
    "region_stream",
]
