"""Atomic engineering records: the persisted chain reference → shapes → run → witness."""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path

import pytest
from pydantic import ValidationError

from autoacem.engineering import (
    EngineeringRecord,
    EngineeringStore,
    Pass,
    RunOutcome,
    Shape,
    ShapeParams,
    TimingOverheads,
    compile_programme,
    readout,
)
from autoacem.instrument.types import ScanRegion, utc_now
from autoacem.observation.records import FrameRef
from autoacem.plans.patterns import FrameGeometry

REF = FrameRef(key="single-haadf-1", index=0, archival=True, shape=(64, 64), dtype="uint16")
FRAME = FrameGeometry(field_of_view_m=2e-8)
#: A 4 nm x 2 nm box on the 20 nm frame, centred: the region used throughout.
REGION_CORNERS = ((-0.1, -0.05), (0.1, 0.05))


def _record(**update) -> EngineeringRecord:
    base = {"reference": REF, "field_of_view_m": 2e-8}
    base.update(update)
    return EngineeringRecord(**base)


# -- shapes -------------------------------------------------------------------


def test_shape_vertices_must_lie_on_the_frame() -> None:
    with pytest.raises(ValidationError, match="frame"):
        ShapeParams(kind="points", vertices=((0.6, 0.0),))
    with pytest.raises(ValidationError, match="vertex"):
        ShapeParams(kind="points", vertices=())


def test_region_box_is_centre_width_height_from_two_corners() -> None:
    shape = ShapeParams(kind="region", vertices=((-0.1, -0.2), (0.3, 0.2)))
    (cu, cv), width, height = shape.box
    assert (cu, cv) == pytest.approx((0.1, 0.0))
    assert (width, height) == pytest.approx((0.4, 0.4))
    assert ShapeParams(kind="region", vertices=((0.0, 0.0),)).box is None
    assert ShapeParams(kind="points", vertices=((0.0, 0.0),)).box is None


def test_shapes_compile_through_the_pattern_geometry() -> None:
    points = ShapeParams(kind="points", vertices=((0.0, 0.0), (0.25, -0.5)), dwell_s=0.05)
    assert points.compile(FRAME).stops == ((0.0, 0.0, 0.05), (5e-9, -1e-8, 0.05))
    path = ShapeParams(kind="path", vertices=((-0.25, 0.0), (0.25, 0.0)), pitch_m=5e-10, dwell_s=0.01)
    assert path.stop_count(2e-8) == 21
    with pytest.raises(ValueError, match="scanned"):
        ShapeParams(kind="region", vertices=((-0.1, -0.1), (0.1, 0.1))).compile(FRAME)


def test_worst_case_exposure_bounds_the_compiled_stream() -> None:
    for shape in (
        ShapeParams(kind="points", vertices=((0, 0), (0.1, 0.1), (-0.2, 0.3)), dwell_s=0.02, passes=3),
        ShapeParams(kind="path", vertices=((-0.4, -0.4), (0.4, 0.4), (0.4, -0.4)), pitch_m=3e-10, dwell_s=0.01),
        ShapeParams(kind="region", vertices=((0.0, -0.075), (0.2, 0.075)), angle_rad=0.4, pitch_m=2.5e-10, dwell_s=0.005),
    ):
        assert shape.compile(FRAME).total_dwell_s <= shape.worst_case_exposure_s(2e-8) + 1e-12
    flat = ShapeParams(kind="region", vertices=((0.0, 0.0), (0.1, 0.1)), passes=3)
    assert flat.worst_case_exposure_s(2e-8) == 0.0  # scanned in place: no parked beam


def test_shape_has_an_identity_and_strips_it_for_the_recipe() -> None:
    shape = Shape(kind="points", vertices=((0.0, 0.0),))
    assert len(shape.shape_id) == 32
    assert shape.params() == ShapeParams(kind="points", vertices=((0.0, 0.0),))
    assert "shape_id" not in shape.params().model_dump()


# -- regions ------------------------------------------------------------------


def _rows(pixels: tuple[tuple[float, float], ...]) -> list[list[tuple[float, float]]]:
    """Split a pixel walk into its rows of constant y, keeping the walk's order."""
    rows: list[list[tuple[float, float]]] = []
    for x, y in pixels:
        if not rows or rows[-1][0][1] != y:
            rows.append([])
        rows[-1].append((x, y))
    return rows


def test_region_geometry_is_the_box_in_metres_with_its_corners() -> None:
    geometry = ShapeParams(kind="region", vertices=REGION_CORNERS, pitch_m=2e-10).region_geometry(
        FRAME
    )
    assert geometry.centre_m == pytest.approx((0.0, 0.0))
    assert (geometry.width_m, geometry.height_m) == pytest.approx((4e-9, 2e-9))
    assert geometry.is_axis_aligned
    corners = tuple(value for corner in geometry.corners_m for value in corner)
    assert corners == pytest.approx((-2e-9, -1e-9, 2e-9, -1e-9, 2e-9, 1e-9, -2e-9, 1e-9))
    with pytest.raises(ValueError, match="region"):
        ShapeParams(kind="points", vertices=((0.0, 0.0),)).region_geometry(FRAME)


def test_axis_aligned_region_is_a_sub_rectangle_of_the_raster() -> None:
    geometry = ShapeParams(kind="region", vertices=REGION_CORNERS, pitch_m=2e-10).region_geometry(
        FRAME
    )
    assert geometry.rectangle(2e-8) == pytest.approx((0.4, 0.45, 0.2, 0.1))
    # Row index follows +y (see adapters.twin._ideal_image), so a box above the
    # frame centre starts further down the raster, not higher up it.
    above = ShapeParams(kind="region", vertices=((0.0, 0.1), (0.2, 0.2)), pitch_m=2e-10)
    assert above.region_geometry(FRAME).rectangle(2e-8) == pytest.approx((0.5, 0.6, 0.2, 0.1))
    assert geometry.size_px(2e-8, 2e-10) == 100
    assert geometry.size_px(2e-8, 1e-8) == 16 and geometry.size_px(2e-8, 1e-13) == 8192
    assert geometry.scan_shape() == (20, 10)
    assert geometry.pixel_count == 200  # 20 columns x 10 rows of the cropped scan


def test_the_scan_grid_is_the_grid_the_generator_will_walk() -> None:
    geometry = ShapeParams(kind="region", vertices=REGION_CORNERS, pitch_m=2e-10).region_geometry(
        FRAME
    )
    centres = geometry.scan_pixel_centres()
    assert len(centres) == geometry.pixel_count == 200
    assert centres[0] == pytest.approx((-1.9e-9, -9e-10))
    assert centres[-1] == pytest.approx((1.9e-9, 9e-10))
    # An axis-aligned region parks nowhere, so its pixels are the scan's own.
    assert geometry.pixels(2e-10, "raster") == centres
    there_and_back = geometry.pixels(2e-10, "serpentine")
    assert len(there_and_back) == 200
    assert there_and_back[:20] == centres[:20]
    assert there_and_back[20:40] == centres[20:40][::-1]


@pytest.mark.parametrize(
    ("size_px", "start", "extent"),
    [(64, 0.05, 0.1), (64, 0.0, 1.0), (64, 0.3, 0.35), (100, 0.4, 0.2), (128, 0.123, 0.456)],
)
def test_the_scan_crop_is_the_frame_the_run_will_return(
    size_px: int, start: float, extent: float
) -> None:
    """The crop is defined once, by ``ScanRegion.pixel_slice``; this is that.

    Rounding the extent on its own disagrees with rounding both edges in
    about a third of cases — ``(64, 0.05, 0.1)`` is one: six columns by the
    extent, seven in the frame that comes back.
    """
    fov = 2e-8
    corners = ((start - 0.5, start - 0.5), (start + extent - 0.5, start + extent - 0.5))
    geometry = ShapeParams(kind="region", vertices=corners, pitch_m=fov / size_px).region_geometry(
        FrameGeometry(field_of_view_m=fov)
    )
    rows, columns = ScanRegion(
        left=start, top=start, width=extent, height=extent
    ).pixel_slice(size_px)
    shape = (columns.stop - columns.start, rows.stop - rows.start)
    assert geometry.scan_shape() == shape
    assert geometry.pixel_count == shape[0] * shape[1]
    assert len(geometry.scan_pixel_centres()) == geometry.pixel_count


def test_pixel_centres_sample_the_walk_without_building_it() -> None:
    """The overlay draws a few thousand of them on every mouse move."""
    raster = ShapeParams(
        kind="region", vertices=REGION_CORNERS, pitch_m=2e-10, scan_type="raster"
    ).region_geometry(FRAME)
    full = raster.scan_pixel_centres()
    assert raster.pixel_centres(limit=10**9) == full
    for limit in (7, 40, 199, 200, 201):
        sample = raster.pixel_centres(limit=limit)
        assert sample == full[:: max(1, math.ceil(200 / limit))]
        assert len(sample) <= limit
    # and the sample follows the walk the shape asked for, not the raster
    serpentine = ShapeParams(
        kind="region", vertices=REGION_CORNERS, pitch_m=2e-10
    ).region_geometry(FRAME)
    walk = serpentine.pixels(2e-10, "serpentine")
    assert serpentine.pixel_centres(limit=10**9) == walk
    assert serpentine.pixel_centres(limit=20) == walk[::10]
    with pytest.raises(ValueError, match="limit"):
        raster.pixel_centres(limit=0)


def test_rotated_pixel_centres_stride_the_same_grid_in_the_same_order() -> None:
    geometry = ShapeParams(
        kind="region", vertices=REGION_CORNERS, angle_rad=math.radians(13), pitch_m=1e-10
    ).region_geometry(FRAME)
    walk = geometry.pixels(1e-10, "serpentine")
    assert len(walk) > 500  # enough pixels for the stride to bite
    assert geometry.pixel_centres(limit=10**9) == walk
    sample = geometry.pixel_centres(limit=50)
    assert len(sample) <= 50
    assert sample == walk[:: math.ceil(len(walk) / 50)]


def test_a_wide_field_is_sampled_and_counted_without_being_built() -> None:
    wide = FrameGeometry(field_of_view_m=1e-6)
    flat = ShapeParams(
        kind="region", vertices=((-0.5, -0.5), (0.5, 0.5)), pitch_m=2e-10
    ).region_geometry(wide)
    assert flat.pixel_count == 5000 * 5000
    started = time.perf_counter()
    sample = flat.pixel_centres(limit=4000)
    assert len(sample) <= 4000 and time.perf_counter() - started < 0.5

    turned = ShapeParams(
        kind="region", vertices=((-0.5, -0.5), (0.5, 0.5)), angle_rad=0.3, pitch_m=2e-10
    ).region_geometry(wide)
    started = time.perf_counter()
    assert turned.pixel_count > 20_000_000
    assert time.perf_counter() - started < 0.5
    assert not turned.count_is_bound  # counted row by row: an exact number
    with pytest.raises(ValueError, match="too dense"):
        turned.pixel_centres(limit=4000)


def test_a_field_too_wide_to_walk_is_counted_by_its_bounding_grid() -> None:
    """A hundred microns at an atomic pitch: over-estimate rather than stall."""
    geometry = ShapeParams(
        kind="region", vertices=((-0.5, -0.5), (0.5, 0.5)), angle_rad=0.3, pitch_m=2e-10
    ).region_geometry(FrameGeometry(field_of_view_m=1e-4))
    assert geometry.count_is_bound  # and it says so, so nobody reads it as exact
    started = time.perf_counter()
    counted = geometry.pixel_count
    assert time.perf_counter() - started < 0.5
    # The search grid bounds what can lie inside it: (1e-4 m / 2e-10 m)^2 is
    # 2.5e11 pixels in the box, and the bound is larger than that.
    assert counted > 2.5e11


def test_a_quarter_turn_is_still_an_axis_aligned_box() -> None:
    turned = ShapeParams(
        kind="region", vertices=REGION_CORNERS, angle_rad=math.pi / 2, pitch_m=2e-10
    ).region_geometry(FRAME)
    assert turned.is_axis_aligned
    assert (turned.width_m, turned.height_m) == pytest.approx((2e-9, 4e-9))
    assert turned.rectangle(2e-8) == pytest.approx((0.45, 0.4, 0.1, 0.2))
    assert turned.pixel_count == 200


def test_a_quarter_turn_that_leaves_the_frame_is_refused_not_slid_back(caplog) -> None:
    """A turned box that no longer fits the field has no rectangle at all.

    A quarter turn swaps the sides, so an off-centre box turned by one runs
    past the frame's edge. Sliding it back would hand the scan generator a
    rectangle somewhere else entirely: the outline would go on showing the
    box the operator drew while the beam exposed a different patch of the
    specimen. It is refused instead, and the forgiving callers report a shape
    that cannot run.
    """
    off = ShapeParams(
        kind="region", vertices=((0.2, -0.3), (0.5, 0.3)), angle_rad=math.pi / 2, pitch_m=2e-10
    )
    geometry = off.region_geometry(FRAME)
    assert geometry.is_axis_aligned  # a right-angle turn still lies on the axes
    # True corners span u 0.05..0.65 of the field; the old clamp answered
    # (0.4, 0.35, 0.6, 0.3) — a box the operator never drew.
    with pytest.raises(ValueError, match="region turned off the reference frame"):
        geometry.rectangle(2e-8)
    with pytest.raises(ValueError, match="region turned off the reference frame"):
        off.scan_settings(FRAME)
    assert off.stop_count(2e-8) == 0
    assert off.worst_case_exposure_s(2e-8) == 0.0

    good = Shape(shape_id="good", kind="points", vertices=((0.0, 0.0),), dwell_s=0.1)
    with caplog.at_level(logging.WARNING):
        programme = compile_programme(
            [Shape(shape_id="off", **off.model_dump()), good], FRAME, schedule="sequential"
        )
    assert _order(programme) == [("good", 1)]
    assert "off" in caplog.text and "turned off the reference frame" in caplog.text

    # Centred, the same quarter turn is the same box with its sides swapped,
    # and it scans in place as it always did.
    centred = ShapeParams(
        kind="region", vertices=REGION_CORNERS, angle_rad=math.pi / 2, pitch_m=2e-10
    ).region_geometry(FRAME)
    assert centred.rectangle(2e-8) == pytest.approx((0.45, 0.4, 0.1, 0.2))


def test_a_region_the_generator_would_reject_is_refused_in_the_operators_units() -> None:
    """The scan settings are built where the shape is, so one sentence serves both.

    The dock's warning and the run's refusal used to be two different
    sentences about the same shape — pydantic's field report in the recipe,
    nothing at all in the console, because the compiler accepted a dwell the
    scan generator does not.
    """
    slow = ShapeParams(kind="region", vertices=REGION_CORNERS, pitch_m=2e-10, dwell_s=2.0)
    with pytest.raises(ValueError, match="pixel dwell 2 s exceeds the scan limit 1 s"):
        slow.scan_settings(FRAME)
    assert compile_programme([slow], FRAME, schedule="sequential").passes == ()

    fine = ShapeParams(kind="region", vertices=REGION_CORNERS, pitch_m=2e-10, dwell_s=1e-5)
    settings = fine.scan_settings(FRAME)
    assert (settings.size_px, settings.dwell_time_s) == (100, 1e-5)
    assert settings.region is not None
    assert settings.region.pixel_slice(100) == (slice(45, 55), slice(40, 60))
    # And a turned region has no scan settings at all: it is parked over.
    turned = fine.model_copy(update={"angle_rad": 0.3})
    with pytest.raises(ValueError, match="parked over, not scanned in place"):
        turned.scan_settings(FRAME)


def test_rotated_region_pixels_tile_the_box_in_rows() -> None:
    angle = math.radians(13)
    geometry = ShapeParams(
        kind="region", vertices=REGION_CORNERS, angle_rad=angle, pitch_m=5e-10
    ).region_geometry(FRAME)
    assert not geometry.is_axis_aligned
    with pytest.raises(ValueError, match="axis-aligned"):
        geometry.rectangle(2e-8)

    pixels = geometry.pixels(5e-10, "raster")
    assert (0.0, 0.0) in pixels  # the grid is anchored on the box centre
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    for x, y in pixels:  # every centre inside the box, seen through the inverse rotation
        assert abs(x * cos_a + y * sin_a) <= 2e-9 + 1e-12
        assert abs(-x * sin_a + y * cos_a) <= 1e-9 + 1e-12
    rows = _rows(pixels)
    assert [row[0][1] for row in rows] == sorted(row[0][1] for row in rows)
    assert all([x for x, _ in row] == sorted(x for x, _ in row) for row in rows)
    of_the_area = (4e-9 * 2e-9) / 5e-10**2
    assert 0.9 * of_the_area <= len(pixels) <= 1.1 * of_the_area
    assert geometry.pixel_count == len(pixels)  # counted in closed form, not built

    there_and_back = _rows(geometry.pixels(5e-10, "serpentine"))
    assert [x for x, _ in there_and_back[0]] == sorted(x for x, _ in there_and_back[0])
    assert [x for x, _ in there_and_back[1]] == sorted(
        (x for x, _ in there_and_back[1]), reverse=True
    )
    assert len(there_and_back) == len(rows)


def test_a_grid_too_dense_to_park_over_is_refused_but_still_counted() -> None:
    """A micron of field at an atomic pitch is 25 million stops: refuse it.

    The count itself stays cheap — the console prices the region and warns,
    rather than building tuples until the machine swaps.
    """
    wide = FrameGeometry(field_of_view_m=1e-6)
    shape = ShapeParams(
        kind="region", vertices=((-0.5, -0.5), (0.5, 0.5)), angle_rad=0.3, pitch_m=2e-10
    )
    geometry = shape.region_geometry(wide)
    with pytest.raises(ValueError, match="too dense"):
        geometry.pixels(2e-10, "raster")
    started = time.perf_counter()
    assert geometry.pixel_count > 20_000_000
    assert shape.stop_count(1e-6) == geometry.pixel_count
    assert time.perf_counter() - started < 0.5

    record = EngineeringRecord(
        reference=REF,
        field_of_view_m=1e-6,
        shapes=[Shape(**shape.model_dump()), Shape(kind="points", vertices=((0.0, 0.0),))],
    )
    started = time.perf_counter()
    out = readout(record)  # neither raises nor hangs: the region simply cannot run
    assert time.perf_counter() - started < 0.5
    assert out.estimate.stops == 1 and out.estimate.pixels_scanned == 0


def test_rotated_region_compiles_to_parks_over_its_pixels() -> None:
    shape = ShapeParams(
        kind="region", vertices=REGION_CORNERS, angle_rad=0.3, pitch_m=5e-10, dwell_s=1e-4, passes=2
    )
    pixels = shape.region_geometry(FRAME).pixels(5e-10, "serpentine")
    stream = shape.compile(FRAME)
    assert stream.kind == "region" and stream.passes == 2
    assert stream.stops[: len(pixels)] == tuple((x, y, 1e-4) for x, y in pixels)
    assert len(stream.stops) == 2 * len(pixels)
    assert shape.stop_count(2e-8) == len(pixels)
    assert shape.worst_case_exposure_s(2e-8) == pytest.approx(len(pixels) * 1e-4 * 2)


# -- records ------------------------------------------------------------------


def test_record_defaults_and_params_for_the_recipe() -> None:
    record = _record(shapes=[Shape(kind="points", vertices=((0.25, -0.25),), dwell_s=0.2)])
    assert record.state == "draft" and record.run is None and record.follow_ups == []
    params = record.to_params(scan={"size_px": 64, "dwell_time_s": 1e-6, "detector": "HAADF"})
    assert params["reference"] == {"key": "single-haadf-1", "index": 0}
    assert params["shapes"][0]["kind"] == "points"
    assert params["shapes"][0]["vertices"] == [[0.25, -0.25]]
    assert params["shapes"][0]["dwell_s"] == pytest.approx(0.2)
    assert "shape_id" not in params["shapes"][0]
    assert params["field_of_view_m"] == pytest.approx(2e-8)
    assert params["size_px"] == 64 and params["detector"] == "HAADF"
    assert params["cycles"] == 1 and params["blank_between"] is True
    assert params["schedule"] == "sequential"
    assert _record(schedule="interleaved").to_params()["schedule"] == "interleaved"


def test_record_budget_sums_shapes_and_cycles() -> None:
    record = _record(
        shapes=[
            Shape(kind="points", vertices=((0.0, 0.0), (0.1, 0.0)), dwell_s=0.5),
            Shape(kind="points", vertices=((0.2, 0.0),), dwell_s=0.1),
        ],
        cycles=2,
    )
    assert record.worst_case_exposure_s() == pytest.approx((1.0 + 0.1) * 2)


def test_record_replaces_and_finds_shapes_by_id() -> None:
    a = Shape(kind="points", vertices=((0.0, 0.0),))
    record = _record(shapes=[a])
    moved = a.model_copy(update={"vertices": ((0.1, 0.1),)})
    record.replace_shape(moved)
    assert record.shape(a.shape_id).vertices == ((0.1, 0.1),)
    assert record.shape("nope") is None


def test_readout_counts_stops_and_seconds_per_shape_and_in_total() -> None:
    record = _record(
        shapes=[
            Shape(kind="points", vertices=((0.0, 0.0), (0.1, 0.0)), dwell_s=0.5),
            Shape(kind="region", vertices=REGION_CORNERS, pitch_m=2e-10, dwell_s=1e-5, passes=3),
        ],
        max_exposure_s=3.0,
    )
    out = readout(record, overheads=TimingOverheads(park_s=2e-3, scan_s=0.3))
    assert [(s.mode, s.stops, s.pixels) for s in out.shapes] == [("parks", 2, 0), ("scan", 200, 200)]
    assert [pytest.approx(s.seconds) for s in out.shapes] == [1.0, 600 * 1e-5]
    assert out.stops == 202 and out.seconds == pytest.approx(1.0 + 600 * 1e-5)
    assert out.budget_s == pytest.approx(min(record.worst_case_exposure_s(), 3.0))
    assert out.estimate.stops == 2 and out.estimate.pixels_scanned == 600
    assert out.estimate.beam_s == pytest.approx(1.0 + 600 * 1e-5)
    assert out.estimate.wall_s_twin == pytest.approx(out.estimate.beam_s)
    assert out.estimate.wall_s_column == pytest.approx(out.estimate.beam_s + 2 * 2e-3 + 3 * 0.3)


# -- programme ----------------------------------------------------------------


def _order(programme) -> list[tuple[str, int]]:
    return [(p.shape_id, p.index) for p in programme.passes]


def test_programme_orders_the_passes_by_schedule() -> None:
    a = Shape(shape_id="a", kind="points", vertices=((0.0, 0.0),), dwell_s=0.1, passes=3)
    b = Shape(
        shape_id="b",
        kind="path",
        vertices=((-0.1, 0.0), (0.1, 0.0)),
        pitch_m=1e-9,
        dwell_s=0.01,
        passes=2,
    )
    one_shape_at_a_time = compile_programme([a, b], FRAME, schedule="sequential")
    assert _order(one_shape_at_a_time) == [("a", 1), ("a", 2), ("a", 3), ("b", 1), ("b", 2)]
    assert _order(compile_programme([a, b], FRAME, schedule="interleaved")) == [
        ("a", 1),
        ("b", 1),
        ("a", 2),
        ("b", 2),
        ("a", 3),
    ]
    twice = compile_programme([a, b], FRAME, schedule="sequential", cycles=2)
    assert _order(twice) == _order(one_shape_at_a_time) * 2
    first = one_shape_at_a_time.passes[0]
    assert (first.kind, first.mode, first.total) == ("points", "parks", 3)
    assert first.stops == ((0.0, 0.0, 0.1),) and first.seconds == pytest.approx(0.1)
    assert compile_programme([a.params()], FRAME, schedule="sequential").passes[0].shape_id == "0"


def test_programme_skips_a_shape_it_cannot_compile_and_says_so(caplog) -> None:
    half_drawn = Shape(shape_id="half", kind="region", vertices=((0.1, 0.1),))
    good = Shape(shape_id="good", kind="points", vertices=((0.0, 0.0),), dwell_s=0.1, passes=2)
    with caplog.at_level(logging.WARNING):
        programme = compile_programme([half_drawn, good], FRAME, schedule="sequential")
    assert _order(programme) == [("good", 1), ("good", 2)]
    assert programme.estimate.stops == 2
    assert "half" in caplog.text and "corners" in caplog.text


def test_a_region_with_no_area_is_refused_at_the_door_and_forgiven_after_it(caplog) -> None:
    """Mid-drag a box is a line: nothing to scan, and nothing that raises.

    Two corners sharing a u (or a v) is the state every region passes
    through while it is being dragged out, and the console asks for its
    numbers on every mouse move.
    """
    flat = Shape(shape_id="flat", kind="region", vertices=((0.1, 0.1), (0.1, 0.3)))
    good = Shape(shape_id="good", kind="points", vertices=((0.0, 0.0),), dwell_s=0.1, passes=2)
    with pytest.raises(ValueError, match="no area"):
        flat.region_geometry(FRAME)
    with pytest.raises(ValueError, match="no area"):
        flat.compile(FRAME)
    assert flat.stop_count(2e-8) == 0
    assert flat.worst_case_exposure_s(2e-8) == 0.0

    with caplog.at_level(logging.WARNING):
        programme = compile_programme([flat, good], FRAME, schedule="sequential")
    assert _order(programme) == [("good", 1), ("good", 2)]
    assert "flat" in caplog.text and "no area" in caplog.text
    assert programme.estimate.stops == 2 and programme.estimate.pixels_scanned == 0

    out = readout(_record(shapes=[flat, good]))
    assert (out.shapes[0].stops, out.shapes[0].pixels, out.shapes[0].seconds) == (0, 0, 0.0)
    assert out.stops == 2 and out.estimate.pixels_scanned == 0  # only the points
    # and a pass built with such a region prices itself at nothing, not an error
    empty = Pass(
        shape_id="flat", kind="region", mode="scan", index=1, total=1,
        region=(0.1, 0.1, 0.0, 0.2), size_px=64, dwell_s=1e-5,
    )
    assert empty.pixels == 0 and empty.seconds == 0.0


def test_programme_estimate_prices_parks_and_scans() -> None:
    points = Shape(
        shape_id="p", kind="points", vertices=((0.0, 0.0), (0.1, 0.0)), dwell_s=0.5, passes=2
    )
    region = Shape(
        shape_id="r", kind="region", vertices=REGION_CORNERS, pitch_m=2e-10, dwell_s=1e-5, passes=3
    )
    programme = compile_programme(
        [points, region],
        FRAME,
        schedule="sequential",
        overheads=TimingOverheads(park_s=2e-3, scan_s=0.3),
    )
    scan = programme.passes[-1]
    assert (scan.mode, scan.kind, scan.size_px, scan.pixels) == ("scan", "region", 100, 200)
    assert scan.region == pytest.approx((0.4, 0.45, 0.2, 0.1))
    assert scan.stops == () and scan.seconds == pytest.approx(200 * 1e-5)
    estimate = programme.estimate
    assert estimate.stops == 4 and estimate.pixels_scanned == 600
    assert estimate.beam_s == pytest.approx(4 * 0.5 + 600 * 1e-5)
    assert estimate.wall_s_twin == pytest.approx(estimate.beam_s)
    assert estimate.wall_s_column == pytest.approx(estimate.beam_s + 4 * 2e-3 + 3 * 0.3)
    # The parks are 0.5 s each, well past the column's 2 ms per park, so what
    # it deposits is what was asked for.
    assert estimate.parked_beam_s_column == pytest.approx(4 * 0.5)


def test_parks_shorter_than_the_column_overhead_are_priced_at_the_overhead() -> None:
    """A 4 µs park on a column whose write costs 2 ms is a 2 ms exposure.

    The deflector write lands, the probe rests, and the *next* write is what
    ends it — so ``beam_s`` (the dwells the operator asked for) understates a
    rotated region at a fine pitch by nearly three orders of magnitude. The
    column row says what it would really deposit.
    """
    turned = Shape(
        shape_id="r",
        kind="region",
        vertices=REGION_CORNERS,
        angle_rad=0.3,
        pitch_m=5e-10,
        dwell_s=4e-6,
        passes=2,
    )
    column = compile_programme(
        [turned], FRAME, schedule="sequential", overheads=TimingOverheads(park_s=2e-3, scan_s=0.3)
    )
    stops = column.estimate.stops
    assert stops > 60  # the box's own pixel grid, twice
    assert column.estimate.beam_s == pytest.approx(stops * 4e-6)
    assert column.estimate.parked_beam_s_column == pytest.approx(stops * 2e-3)
    # On a backend that charges nothing per park the two are the same number.
    twin = compile_programme([turned], FRAME, schedule="sequential")
    assert twin.estimate.parked_beam_s_column == pytest.approx(twin.estimate.beam_s)


def test_programme_walks_parks_and_scanned_pixels_in_order() -> None:
    points = Shape(shape_id="p", kind="points", vertices=((0.0, 0.0), (0.1, 0.0)), dwell_s=0.5)
    region = Shape(shape_id="r", kind="region", vertices=REGION_CORNERS, pitch_m=2e-10, dwell_s=1e-5)
    walk = compile_programme([points, region], FRAME, schedule="sequential").stops_in_order()
    assert len(walk) == 2 + 200
    assert walk[0] == pytest.approx((0.0, 0.0)) and walk[1] == pytest.approx((2e-9, 0.0))
    assert walk[2] == pytest.approx((-1.9e-9, -9e-10))  # first pixel centre of the crop
    assert walk[-1] == pytest.approx((1.9e-9, 9e-10))  # and its last


# -- store --------------------------------------------------------------------


def test_store_keeps_one_file_per_record_and_rewrites_it_in_place(tmp_path: Path) -> None:
    store = EngineeringStore(tmp_path / "engineering")
    assert store.list() == []
    record = _record(label="first", shapes=[Shape(kind="points", vertices=((0.0, 0.0),))])
    store.save(record)
    files = sorted((tmp_path / "engineering").glob("*.json"))
    assert [f.stem for f in files] == [record.record_id]
    before = record.updated_at
    record.shapes.append(Shape(kind="points", vertices=((0.1, 0.1),)))
    store.save(record)
    assert sorted((tmp_path / "engineering").glob("*.json")) == files  # same file, rewritten
    assert record.updated_at >= before
    reloaded = EngineeringStore(tmp_path / "engineering")
    assert [r.record_id for r in reloaded.list()] == [record.record_id]
    assert len(reloaded.get(record.record_id).shapes) == 2
    assert not list((tmp_path / "engineering").glob("*.tmp"))


def test_store_lookups_by_reference_and_by_witness(tmp_path: Path) -> None:
    store = EngineeringStore(tmp_path / "engineering")
    record = _record(shapes=[Shape(kind="points", vertices=((0.0, 0.0),))])
    record.run = RunOutcome(
        started_at=utc_now(),
        finished_at=utc_now(),
        recipe="beam_pattern",
        params={},
        data_keys=["pattern-witness-1"],
        witness=[FrameRef(key="pattern-witness-1", index=0, archival=True, shape=(64, 64), dtype="uint16")],
        exposed_s=0.2,
        stops=1,
        summary={},
        error=None,
    )
    record.follow_ups.append(
        FrameRef(key="single-haadf-2", index=0, archival=True, shape=(64, 64), dtype="uint16")
    )
    store.save(record)
    assert [r.record_id for r in store.for_frame("single-haadf-1", 0)] == [record.record_id]
    assert store.for_frame("single-haadf-1", 1) == []
    assert [r.record_id for r in store.witnessing("pattern-witness-1", 0)] == [record.record_id]
    assert [r.record_id for r in store.witnessing("single-haadf-2", 0)] == [record.record_id]
    assert store.witnessing("single-haadf-1", 0) == []


def test_store_deletes_and_skips_malformed_files(tmp_path: Path) -> None:
    folder = tmp_path / "engineering"
    store = EngineeringStore(folder)
    record = _record(shapes=[Shape(kind="points", vertices=((0.0, 0.0),))])
    store.save(record)
    (folder / "broken.json").write_text("{not json", encoding="utf-8")
    (folder / "wrong.json").write_text(json.dumps({"label": "no reference"}), encoding="utf-8")
    reloaded = EngineeringStore(folder)
    assert [r.record_id for r in reloaded.list()] == [record.record_id]
    reloaded.delete(record.record_id)
    assert reloaded.list() == [] and not (folder / f"{record.record_id}.json").exists()
    reloaded.delete("missing")  # idempotent


def test_store_sweeps_scratch_files_a_crash_left_behind(tmp_path: Path) -> None:
    """A save writes ``<id>.json.tmp`` and replaces; a crash between the two
    leaves the scratch file forever. Loading the store sweeps it."""
    folder = tmp_path / "engineering"
    store = EngineeringStore(folder)
    record = _record(shapes=[Shape(kind="points", vertices=((0.0, 0.0),))])
    store.save(record)
    stale = folder / "half-written.json.tmp"
    stale.write_text('{"record_id": "half', encoding="utf-8")

    reloaded = EngineeringStore(folder)
    assert not stale.exists() and not list(folder.glob("*.tmp"))
    assert [r.record_id for r in reloaded.list()] == [record.record_id]


def test_store_skips_a_record_written_with_a_retired_shape_kind(tmp_path: Path, caplog) -> None:
    """A record from the two-dwell round names kinds that no longer exist."""
    folder = tmp_path / "engineering"
    store = EngineeringStore(folder)
    keep = _record(shapes=[Shape(kind="points", vertices=((0.0, 0.0),))])
    store.save(keep)
    (folder / "old.json").write_text(
        json.dumps(
            {
                "record_id": "old",
                "label": "drawn in the round before",
                "created_at": "2026-09-02T12:00:00Z",
                "updated_at": "2026-09-02T12:00:00Z",
                "reference": {
                    "key": "single-haadf-1",
                    "index": 0,
                    "archival": True,
                    "shape": [64, 64],
                    "dtype": "uint16",
                },
                "field_of_view_m": 2e-8,
                "shapes": [
                    {
                        "shape_id": "s1",
                        "kind": "rectangle",
                        "vertices": [[-0.1, -0.1], [0.1, 0.1]],
                        "dwell_s": 0.05,
                        "pitch_m": 2e-10,
                        "passes": 1,
                        "scan_type": "serpentine",
                        "closed": False,
                        "region_dwell_s": 1e-5,
                        "region_size_px": 64,
                    }
                ],
                "cycles": 1,
                "max_exposure_s": 60.0,
                "blank_between": True,
                "state": "draft",
            }
        ),
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING):
        reloaded = EngineeringStore(folder)
    assert [r.record_id for r in reloaded.list()] == [keep.record_id]
    assert "old.json" in caplog.text
