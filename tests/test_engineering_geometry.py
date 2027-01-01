"""Overlay geometry for the atomic-engineering dock: pure, no display."""

from __future__ import annotations

import math
import time

import pytest

from autoacem.engineering import Shape
from autoacem.qtui.engineering_geometry import (
    MARKER_CAP,
    Hit,
    arrow_markers,
    fraction_to_pixel,
    hit_test,
    outline_pixels,
    pixel_markers,
    pixel_to_fraction,
    rotation_from_handle,
    rotation_handle,
)


def test_pixel_centre_maps_to_the_fraction_the_twin_samples_at() -> None:
    # Pixel i of N covers [i, i+1); its centre is (i + 0.5)/N - 0.5.
    assert pixel_to_fraction(48.5, 16.5, 64, 64) == pytest.approx((0.25781, -0.24219), abs=1e-5)
    assert pixel_to_fraction(32.0, 32.0, 64, 64) == (0.0, 0.0)
    assert fraction_to_pixel(0.0, 0.0, 64, 64) == (32.0, 32.0)
    u, v = pixel_to_fraction(10.0, 20.0, 100, 50)
    assert fraction_to_pixel(u, v, 100, 50) == pytest.approx((10.0, 20.0))


def test_a_click_off_the_image_is_clamped_to_its_edge() -> None:
    assert pixel_to_fraction(-5.0, 70.0, 64, 64) == (-0.5, 0.5)


def test_hit_test_prefers_a_vertex_then_a_box_interior_then_nothing() -> None:
    points = Shape(kind="points", vertices=((0.1, 0.1), (-0.2, 0.3)))
    box = Shape(kind="region", vertices=((-0.4, -0.4), (-0.1, -0.1)))
    shapes = [points, box]
    assert hit_test(shapes, 0.105, 0.098, tolerance=0.02) == Hit(points.shape_id, 0)
    assert hit_test(shapes, -0.2, 0.3, tolerance=0.02) == Hit(points.shape_id, 1)
    assert hit_test(shapes, -0.25, -0.25, tolerance=0.02) == Hit(box.shape_id, None)
    assert hit_test(shapes, -0.11, -0.11, tolerance=0.02) == Hit(box.shape_id, 1)  # corner > body
    assert hit_test(shapes, 0.4, 0.4, tolerance=0.02) is None


def test_hit_test_finds_a_path_segment_within_tolerance() -> None:
    path = Shape(kind="path", vertices=((-0.3, 0.0), (0.3, 0.0)))
    assert hit_test([path], 0.0, 0.01, tolerance=0.02) == Hit(path.shape_id, None)
    assert hit_test([path], 0.0, 0.05, tolerance=0.02) is None


def test_outline_pixels_closes_a_box_and_follows_a_path() -> None:
    box = Shape(kind="region", vertices=((-0.25, -0.25), (0.25, 0.25)))
    xs, ys = outline_pixels(box, 100, 100)
    assert (xs, ys) == ([25.0, 75.0, 75.0, 25.0, 25.0], [25.0, 25.0, 75.0, 75.0, 25.0])
    path = Shape(kind="path", vertices=((-0.5, 0.0), (0.0, 0.0), (0.5, 0.0)), closed=True)
    xs, ys = outline_pixels(path, 10, 10)
    assert xs == [0.0, 5.0, 10.0, 0.0] and ys == [5.0, 5.0, 5.0, 5.0]
    assert outline_pixels(Shape(kind="points", vertices=((0.0, 0.0),)), 10, 10) == ([], [])


def test_outline_pixels_turn_a_region_by_its_angle() -> None:
    """The outline is the compiled region's own corners, not a redrawn box."""
    box = Shape(kind="region", vertices=((-0.25, -0.25), (0.25, 0.25)), angle_rad=math.pi / 4)
    xs, ys = outline_pixels(box, 100, 100, fov_m=2e-8)
    # A square turned an eighth of a turn stands on its corner: half the
    # diagonal is 0.25 * sqrt(2) = 0.354 of the field.
    assert xs == pytest.approx([50.0, 85.36, 50.0, 14.64, 50.0], abs=0.01)
    assert ys == pytest.approx([14.64, 50.0, 85.36, 50.0, 14.64], abs=0.01)
    # The field of view cancels out of a fraction, so it may be left out.
    assert outline_pixels(box, 100, 100) == (xs, ys)

    # A box still being dragged out has no area, so no corners: the
    # unrotated box is what the operator is dragging, and what is drawn.
    flat = Shape(kind="region", vertices=((-0.25, 0.0), (0.25, 0.0)), angle_rad=math.pi / 4)
    xs, ys = outline_pixels(flat, 100, 100, fov_m=2e-8)
    assert (xs, ys) == ([25.0, 75.0, 75.0, 25.0, 25.0], [50.0, 50.0, 50.0, 50.0, 50.0])


def test_arrow_markers_sit_at_each_midpoint_and_point_along_the_walk() -> None:
    # pg.ArrowItem's zero points along -x, and the viewport draws rows
    # downwards: a walk to the right reads 180 degrees, one downwards 270.
    right = Shape(kind="path", vertices=((-0.3, 0.0), (0.3, 0.0)))
    assert arrow_markers(right, 100, 100) == [(50.0, 50.0, 180.0)]
    left = Shape(kind="path", vertices=((0.3, 0.0), (-0.3, 0.0)))
    assert arrow_markers(left, 100, 100) == [(50.0, 50.0, 0.0)]
    down = Shape(kind="path", vertices=((0.0, -0.2), (0.0, 0.2)))
    assert arrow_markers(down, 100, 100) == [(50.0, 50.0, 270.0)]

    # One arrow per segment, and closing the path adds the returning leg.
    corner = Shape(kind="path", vertices=((-0.3, 0.0), (0.0, 0.1), (0.3, 0.0)))
    assert len(arrow_markers(corner, 100, 100)) == 2
    assert len(arrow_markers(corner.model_copy(update={"closed": True}), 100, 100)) == 3
    assert arrow_markers(Shape(kind="points", vertices=((0.0, 0.0),)), 100, 100) == []
    assert arrow_markers(Shape(kind="path", vertices=((0.0, 0.0),)), 100, 100) == []


def test_pixel_markers_subsample_a_dense_grid_and_still_count_it_whole() -> None:
    # A 0.5 x 0.5 box of a 20 nm frame on a 0.2 nm pitch: a 100 px raster,
    # cropped to 50 x 50 = 2500 pixels the scan generator paints in place.
    box = Shape(kind="region", vertices=((-0.25, -0.25), (0.25, 0.25)), pitch_m=2e-10)
    xs, ys, total = pixel_markers(box, 2e-8, 100, 100)
    assert total == 2500 and len(xs) == len(ys) == 2500
    assert min(xs) == pytest.approx(25.5) and max(xs) == pytest.approx(74.5)

    thinned_x, thinned_y, thinned_total = pixel_markers(box, 2e-8, 100, 100, cap=100)
    assert thinned_total == 2500  # the count is the truth, not the sample
    assert len(thinned_x) == len(thinned_y) == 100
    assert set(thinned_x) <= set(xs)

    # Nothing to draw yet: a box with no area has no pixels and no count.
    flat = Shape(kind="region", vertices=((-0.25, 0.0), (0.25, 0.0)))
    assert pixel_markers(flat, 2e-8, 100, 100) == ([], [], 0)


def test_pixel_markers_sample_a_full_frame_grid_without_building_it() -> None:
    # 128 nm of field on a 0.2 nm pitch: a 640 px raster, 409,600 pixels the
    # operator asks for with one drag. The overlay wants a few thousand dots
    # and must not pay for the other four hundred thousand — this redraws on
    # every mouse move.
    box = Shape(kind="region", vertices=((-0.5, -0.5), (0.5, 0.5)), pitch_m=2e-10)
    started = time.perf_counter()
    xs, ys, total = pixel_markers(box, 1.28e-7, 640, 640)
    elapsed = time.perf_counter() - started
    assert total == 640 * 640  # the count is exact, whatever the sample is
    assert 0 < len(xs) == len(ys) <= MARKER_CAP
    # Striding the walk by arithmetic: 1.3 ms here, against 53 ms for the
    # grid built and thrown away. The bound is fifteen times the former and
    # under half the latter, so a return to materialising fails it.
    assert elapsed < 0.02
    # Strided over the whole walk, not the first corner of it.
    assert min(xs) < 1.0 and max(xs) > 639.0 and min(ys) < 1.0 and max(ys) > 639.0


def test_pixel_markers_count_a_grid_too_dense_to_build_without_building_it() -> None:
    # Turned off the axes and far too fine to park over: the model refuses to
    # search the grid, so the overlay draws nothing — and still says how many
    # pixels the operator has just asked the beam for.
    thin = Shape(
        kind="region",
        vertices=((-0.25, -0.0005), (0.25, 0.0005)),
        angle_rad=math.pi / 4,
        pitch_m=1e-12,
    )
    xs, ys, total = pixel_markers(thin, 2e-8, 100, 100)
    assert (xs, ys) == ([], [])
    assert total > 100_000  # counted, never materialised

    huge = Shape(kind="region", vertices=((-0.5, -0.5), (0.5, 0.5)), pitch_m=1e-13)
    xs, ys, total = pixel_markers(huge, 2e-8, 100, 100)
    assert (xs, ys) == ([], []) and total > 1_000_000


def test_the_rotation_handle_floats_above_the_box_and_turns_with_it() -> None:
    # 40 x 20 image pixels: the gap is the 6 px floor, not 6 % of 20.
    box = Shape(kind="region", vertices=((-0.2, -0.1), (0.2, 0.1)))
    assert rotation_handle(box, 100, 100, 2e-8) == pytest.approx((50.0, 34.0))

    square = Shape(kind="region", vertices=((-0.25, -0.25), (0.25, 0.25)))
    turned = square.model_copy(update={"angle_rad": math.pi / 4})
    x, y = rotation_handle(turned, 100, 100, 2e-8)
    assert (x, y) == pytest.approx((71.92, 28.08), abs=0.01)  # 31 px out, at 45°
    # A quarter turn is the same rectangle with its sides swapped, and the
    # grip goes to the edge that is now drawn at the top.
    quarter = rotation_handle(box.model_copy(update={"angle_rad": math.pi / 2}), 100, 100, 2e-8)
    assert quarter == pytest.approx((50.0, 24.0))

    with pytest.raises(ValueError, match="rotation handle"):
        rotation_handle(Shape(kind="points", vertices=((0.0, 0.0),)), 100, 100, 2e-8)


def test_dragging_the_handle_reads_the_angle_straight_back_off_it() -> None:
    assert rotation_from_handle(0.0, 0.0, 0.0, -0.3) == pytest.approx(0.0)
    assert rotation_from_handle(0.0, 0.0, 0.3, 0.0) == pytest.approx(math.pi / 2)
    assert rotation_from_handle(0.0, 0.0, -0.3, 0.0) == pytest.approx(-math.pi / 2)
    assert abs(rotation_from_handle(0.0, 0.0, 0.0, 0.3)) == pytest.approx(math.pi)

    # Round trip: put the grip where an angle says, read the angle back.
    box = Shape(kind="region", vertices=((-0.2, -0.1), (0.2, 0.1)))
    for angle in (-2.0, -0.4, 0.0, 0.7, 2.9):
        turned = box.model_copy(update={"angle_rad": angle})
        x, y = rotation_handle(turned, 100, 100, 2e-8)
        # the inverse of fraction_to_pixel, spelled out: the grip may leave the frame
        u, v = x / 100 - 0.5, y / 100 - 0.5
        assert rotation_from_handle(0.0, 0.0, u, v) == pytest.approx(angle)
