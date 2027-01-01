"""Overlay geometry for atomic engineering: pixels ↔ frame fractions, hits, gestures.

Pure, so the viewport's event handlers are one line each and the
arithmetic is tested without a display. Pixel ``i`` of ``N`` covers
``[i, i+1)``; its centre is ``(i + 0.5)/N - 0.5`` — exactly where the twin
samples it and where the driver parks, so a click on a pixel's centre
parks on that pixel.

A region is drawn from the same :class:`~autoacem.engineering.RegionGeometry`
the run compiles, so the ink and the beam cannot disagree about where the
box is, how far it is turned, or how many pixels it holds.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

from ..engineering import RegionGeometry, Shape
from ..plans.patterns import FrameGeometry

#: Markers drawn for one region's pixel grid, at most; the grid is
#: subsampled evenly down to it, so a dense box reads as a lattice rather
#: than a solid block and the redraw stays cheap.
MARKER_CAP = 4000
#: A grid this large is never built. The model itself refuses above a
#: million cells (``engineering._MAX_GRID_CELLS``) and materialising an
#: axis-aligned one of that size would freeze the console for minutes; the
#: count is still exact, because it is counted rather than built.
_MAX_MARKER_CELLS = 1_000_000
#: The rotation grip floats this fraction of the box's shorter side beyond
#: its top edge, and never closer than ``_HANDLE_GAP_MIN_PX`` image pixels —
#: a box a few pixels across still has something to grab.
_HANDLE_GAP_FRACTION = 0.06
_HANDLE_GAP_MIN_PX = 6.0


def pixel_to_fraction(x_px: float, y_px: float, cols: int, rows: int) -> tuple[float, float]:
    u = x_px / max(cols, 1) - 0.5
    v = y_px / max(rows, 1) - 0.5
    return min(max(u, -0.5), 0.5), min(max(v, -0.5), 0.5)


def fraction_to_pixel(u: float, v: float, cols: int, rows: int) -> tuple[float, float]:
    return (u + 0.5) * cols, (v + 0.5) * rows


# -- gestures: what the viewport reports, in frame fractions -------------------


@dataclass(frozen=True)
class Click:
    u: float
    v: float


@dataclass(frozen=True)
class Drag:
    u0: float
    v0: float
    u1: float
    v1: float
    done: bool


@dataclass(frozen=True)
class VertexDrag:
    shape_id: str
    vertex_index: int
    u: float
    v: float
    done: bool


@dataclass(frozen=True)
class RotateDrag:
    """A region's rotation grip under the mouse: the angle its box now has."""

    shape_id: str
    angle_rad: float
    done: bool


@dataclass(frozen=True)
class Hit:
    shape_id: str
    vertex_index: int | None


@dataclass(frozen=True)
class Finish:
    """Enter or double-click: close the shape in progress."""


@dataclass(frozen=True)
class Cancel:
    """Escape: drop the shape in progress."""


@dataclass(frozen=True)
class DeleteSelected:
    """Delete: remove the selected shape."""


@dataclass(frozen=True)
class Undo:
    """Ctrl+Z."""


Gesture = Click | Drag | VertexDrag | RotateDrag | Hit | Finish | Cancel | DeleteSelected | Undo


# -- hit testing ----------------------------------------------------------------


def _segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    if dx == 0.0 and dy == 0.0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def hit_test(shapes: Sequence[Shape], u: float, v: float, *, tolerance: float) -> Hit | None:
    """What a click at ``(u, v)`` lands on: a vertex first, then a shape's body.

    Vertices win over bodies so a corner can be grabbed inside its own box;
    among vertices the nearest wins; among bodies the last drawn (topmost).
    """
    best: tuple[float, Hit] | None = None
    for shape in shapes:
        for index, (su, sv) in enumerate(shape.vertices):
            d = math.hypot(su - u, sv - v)
            if d <= tolerance and (best is None or d < best[0]):
                best = (d, Hit(shape.shape_id, index))
    if best is not None:
        return best[1]
    for shape in reversed(shapes):
        box = shape.box
        if box is not None:
            (cu, cv), width, height = box
            if abs(u - cu) <= width / 2.0 and abs(v - cv) <= height / 2.0:
                return Hit(shape.shape_id, None)
        elif shape.kind == "path" and len(shape.vertices) > 1:
            verts = list(shape.vertices) + ([shape.vertices[0]] if shape.closed else [])
            for (ax, ay), (bx, by) in pairwise(verts):
                if _segment_distance(u, v, ax, ay, bx, by) <= tolerance:
                    return Hit(shape.shape_id, None)
    return None


# -- what a shape draws ----------------------------------------------------------


def _region_geometry(shape: Shape, fov_m: float | None) -> RegionGeometry | None:
    """This region in metres, or ``None`` when there is nothing to draw yet.

    The field of view cancels out of every *fraction* the overlay draws
    (``u = x / fov``), so a missing one is no obstacle to the outline: the
    unit field yields the same fractions. It is not optional for the pixel
    grid, whose pitch is a length. A box with no area has no geometry at
    all — mid-drag every box passes through a line — and that is not an
    error here, it is the shape not being finished.
    """
    if shape.kind != "region":
        return None
    try:
        return shape.region_geometry(FrameGeometry(field_of_view_m=fov_m or 1.0))
    except ValueError:
        return None


def outline_pixels(
    shape: Shape, cols: int, rows: int, fov_m: float | None = None
) -> tuple[list[float], list[float]]:
    """The polyline to draw for a shape's body (empty for points).

    A region is its four turned corners, closed. A region still being
    dragged out has no corners yet: its unrotated box is drawn instead,
    which is exactly what the operator is dragging.
    """
    geometry = _region_geometry(shape, fov_m)
    box = shape.box
    if geometry is not None:
        fov = fov_m or 1.0
        corners = [(x / fov, y / fov) for x, y in geometry.corners_m]
        corners.append(corners[0])
    elif box is not None:
        (cu, cv), width, height = box
        corners = [
            (cu - width / 2, cv - height / 2),
            (cu + width / 2, cv - height / 2),
            (cu + width / 2, cv + height / 2),
            (cu - width / 2, cv + height / 2),
            (cu - width / 2, cv - height / 2),
        ]
    elif shape.kind == "path" and len(shape.vertices) > 1:
        corners = list(shape.vertices) + ([shape.vertices[0]] if shape.closed else [])
    else:
        return [], []
    pixels = [fraction_to_pixel(u, v, cols, rows) for u, v in corners]
    return [x for x, _ in pixels], [y for _, y in pixels]


def arrow_markers(shape: Shape, cols: int, rows: int) -> list[tuple[float, float, float]]:
    """``(x_px, y_px, angle_deg)``: one arrowhead at each segment's midpoint.

    The angle is ``pg.ArrowItem``'s, ready to hand over as it is — not a
    bearing. That item builds its head at the origin with the body running
    to ``+x`` (``pyqtgraph.functions.makeArrowPath``), so its zero *points*
    along ``-x``; it is drawn in device pixels (``pxMode`` ignores the view
    transform) and the viewport runs rows downwards (``invertY``), so image
    ``+y`` is device ``+y``. A walk left to right therefore reads 180°, one
    walking down the image 270°, and the arrowhead follows the toolpath.
    """
    if shape.kind != "path" or len(shape.vertices) < 2:
        return []
    verts = list(shape.vertices) + ([shape.vertices[0]] if shape.closed else [])
    markers = []
    for (u0, v0), (u1, v1) in pairwise(verts):
        x0, y0 = fraction_to_pixel(u0, v0, cols, rows)
        x1, y1 = fraction_to_pixel(u1, v1, cols, rows)
        angle = (math.degrees(math.atan2(y1 - y0, x1 - x0)) + 180.0) % 360.0
        markers.append(((x0 + x1) / 2.0, (y0 + y1) / 2.0, angle))
    return markers


def pixel_markers(
    shape: Shape, fov_m: float, cols: int, rows: int, *, cap: int = MARKER_CAP
) -> tuple[list[float], list[float], int]:
    """Where a region's pixels land, in image pixels, and how many there are.

    ``xs``/``ys`` are a subsample — every n-th pixel of the walk, never more
    than ``cap`` of them, taken by arithmetic rather than by building the
    grid and throwing it away (``RegionGeometry.pixel_centres``): the
    overlay redraws on every mouse move, and it is going to draw four
    thousand dots whatever the pitch is. The third value is the true count
    either way: it is counted, never materialised, so a region far too dense
    to draw (or to build at all) still says how many pixels the operator has
    asked for.
    """
    geometry = _region_geometry(shape, fov_m)
    if geometry is None:
        return [], [], 0
    try:
        total = geometry.pixel_count
    except ValueError:  # a box turned off the frame has no grid to count
        return [], [], 0
    if total > _MAX_MARKER_CELLS:
        return [], [], total
    try:
        centres = geometry.pixel_centres(limit=max(cap, 1))
    except ValueError:  # too dense to search: counted above, still not built
        return [], [], total
    xs, ys = [], []
    for x_m, y_m in centres:
        x_px, y_px = fraction_to_pixel(x_m / fov_m, y_m / fov_m, cols, rows)
        xs.append(x_px)
        ys.append(y_px)
    return xs, ys, total


def rotation_handle(
    shape: Shape, cols: int, rows: int, fov_m: float | None = None
) -> tuple[float, float]:
    """Where a region's rotation grip sits, in image pixels.

    Above the box's own top edge — the one at ``-v`` when the angle is zero
    — so the grip travels round the centre with the box and the operator
    drags the corner of the world, not a widget. The box's sides come from
    :class:`RegionGeometry` when there is one, so a right-angle turn (which
    it normalises, swapping the sides) puts the grip on the edge that is
    actually drawn at the top.
    """
    box = shape.box
    if box is None:
        raise ValueError("only a region with two opposite corners has a rotation handle")
    (cu, cv), width, height = box
    angle = shape.angle_rad
    geometry = _region_geometry(shape, fov_m)
    if geometry is not None:
        fov = fov_m or 1.0
        angle = geometry.angle_rad
        width, height = geometry.width_m / fov, geometry.height_m / fov
    width_px, height_px = abs(width) * cols, abs(height) * rows
    gap = max(_HANDLE_GAP_MIN_PX, _HANDLE_GAP_FRACTION * min(width_px, height_px))
    reach = height_px / 2.0 + gap
    x_px, y_px = fraction_to_pixel(cu, cv, cols, rows)
    return x_px + reach * math.sin(angle), y_px - reach * math.cos(angle)


def rotation_from_handle(cu: float, cv: float, u: float, v: float) -> float:
    """The angle a box has when its grip is dragged to ``(u, v)``, in fractions.

    The grip lies along ``(sin a, -cos a)`` from the box centre — the box's
    ``-v`` axis, turned the way :class:`RegionGeometry` turns its corners —
    so the angle reads straight back off it. Clamped to the half turn the
    model accepts.
    """
    angle = math.atan2(u - cu, -(v - cv))
    return min(max(angle, -math.pi), math.pi)


__all__ = [
    "MARKER_CAP",
    "Cancel",
    "Click",
    "DeleteSelected",
    "Drag",
    "Finish",
    "Gesture",
    "Hit",
    "RotateDrag",
    "Undo",
    "VertexDrag",
    "arrow_markers",
    "fraction_to_pixel",
    "hit_test",
    "outline_pixels",
    "pixel_markers",
    "pixel_to_fraction",
    "rotation_from_handle",
    "rotation_handle",
]
