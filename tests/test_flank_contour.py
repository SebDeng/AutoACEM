"""Reading a flank's silhouette: the primitive the lamella hunt rests on.

A lamella is 2-5 µm along a post's flank and reaches ~10 µm out from it.
In a 22.4 µm survey frame that is a tenth of the rows displaced
by half the frame — which is invisible to anything that averages along the
boundary, and unmissable to anything that reads the boundary row by row.

Twin-only, like the rest of the suite.
"""

from __future__ import annotations

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.adapters.twin_samples import HalfGridSample
from autoacem.analysis import (
    CarrierLevels,
    boundary_offset,
    estimate_levels,
    find_flank_bumps,
    flank_contour,
    thin_ledge,
)
from autoacem.config import TwinBackendConfig
from autoacem.instrument.types import ScanSettings, StagePosition

_UM = 1e-6
_FOV_M = 22.4e-6
# The carrier's flank: the post's 30 µm half-width plus its 12 µm ridge.
_FLANK_FROM_CENTER_M = 42 * _UM
_LEVELS = CarrierLevels(vacuum=0.0, bulk=100.0)


def _flank_frame(rows: int = 64, cols: int = 64, flank_col: int = 32) -> np.ndarray:
    """Metal to the left of ``flank_col``, vacuum to the right."""
    frame = np.zeros((rows, cols))
    frame[:, :flank_col] = 100.0
    return frame


# -- the silhouette ---------------------------------------------------------------


def test_a_straight_flank_reads_as_a_straight_contour() -> None:
    contour = flank_contour(_flank_frame(), _LEVELS)
    assert np.isfinite(contour).all()
    assert contour.std() == pytest.approx(0.0, abs=1e-9)


def test_the_contour_sees_a_bump_that_an_average_would_dilute() -> None:
    """The whole reason this primitive exists, in one comparison.

    A feature over a tenth of the frame, displaced by nearly half of it,
    barely moves the frame's average boundary — and is a step change in its
    contour.
    """
    frame = _flank_frame()
    frame[28:34, 32:52] = 100.0  # a 6-row bump reaching well out

    averaged = boundary_offset(frame, _LEVELS)
    straight = boundary_offset(_flank_frame(), _LEVELS)
    assert abs(averaged - straight) < 0.1  # the average hardly notices

    bumps = find_flank_bumps(flank_contour(frame, _LEVELS), outward=1.0)
    assert len(bumps) == 1
    assert (bumps[0].first_row, bumps[0].last_row) == (28, 33)
    assert bumps[0].reach_fraction == pytest.approx(20 / 63, abs=0.02)


def test_a_single_stray_row_is_noise_and_is_not_a_bump() -> None:
    """Contiguity is the noise rejection: a lamella is unbroken for microns."""
    frame = _flank_frame()
    frame[30, 32:52] = 100.0
    assert find_flank_bumps(flank_contour(frame, _LEVELS), outward=1.0) == []


def test_bumps_are_only_accepted_where_a_cantilever_could_stick_out() -> None:
    """A notch cut *into* the metal is not a lamella, whatever its size."""
    frame = _flank_frame()
    frame[28:34, 12:32] = 0.0  # a bite out of the metal, same size as the bump
    assert find_flank_bumps(flank_contour(frame, _LEVELS), outward=1.0) == []
    assert len(find_flank_bumps(flank_contour(frame, _LEVELS), outward=-1.0)) == 1


def _tilted_flank_frame(
    rows: int = 64, cols: int = 64, *, slope_cols_per_row: float, center_col: int = 32
) -> np.ndarray:
    """A straight flank seated at an angle: the boundary column drifts per row."""
    frame = np.zeros((rows, cols))
    for row in range(rows):
        edge = round(center_col + slope_cols_per_row * (row - rows / 2))
        frame[row, : max(0, min(cols, edge))] = 100.0
    return frame


# tan(13°): the seating angle the search lab's rotated fixtures use.
_SEATING_SLOPE = 0.231


def test_a_tilted_bare_flank_is_not_a_forest_of_bumps() -> None:
    """A seated carrier tilts every flank in the frame; the tilt is not a lamella.

    At 13° the contour drifts 0.23 of the frame top to bottom — nearly four
    times the bump threshold — so a constant baseline would read half the
    rows as one giant excursion. The flank's own straight line is the
    baseline, whatever its slope.
    """
    frame = _tilted_flank_frame(slope_cols_per_row=_SEATING_SLOPE)
    assert find_flank_bumps(flank_contour(frame, _LEVELS), outward=1.0) == []
    assert find_flank_bumps(flank_contour(frame, _LEVELS), outward=-1.0) == []


def test_a_bump_on_a_tilted_flank_reads_its_true_reach() -> None:
    """The lamella on a rotated mount: same bump, same numbers as unrotated."""
    frame = _tilted_flank_frame(slope_cols_per_row=_SEATING_SLOPE)
    for row in range(28, 34):
        edge = round(32 + _SEATING_SLOPE * (row - 32))
        frame[row, edge : edge + 20] = 100.0  # the same 20-column reach as the flat case

    bumps = find_flank_bumps(flank_contour(frame, _LEVELS), outward=1.0)
    assert len(bumps) == 1
    assert (bumps[0].first_row, bumps[0].last_row) == (28, 33)
    assert bumps[0].reach_fraction == pytest.approx(20 / 63, abs=0.02)


# -- which contour: the level is the question, not a knob -------------------------


def test_the_halfway_contour_traces_straight_past_a_thin_window() -> None:
    """The halfway level finds nothing here, and that is the point.

    A window sits about a quarter of the way from vacuum to bulk, so a
    contour traced at the halfway level treats it as vacuum and reports a
    perfectly straight flank.
    """
    frame = _flank_frame()
    frame[28:34, 32:52] = 26.0  # thin material, at the twin's measured 0.26

    assert find_flank_bumps(flank_contour(frame, _LEVELS, level=0.5), outward=1.0) == []
    bumps = find_flank_bumps(flank_contour(frame, _LEVELS, level=0.15), outward=1.0)
    assert len(bumps) == 1
    assert (bumps[0].first_row, bumps[0].last_row) == (28, 33)


def test_the_thin_ledge_tells_a_window_from_a_burr_in_one_frame() -> None:
    """Two contours, one frame: present-but-not-bulk is the window.

    A burr of bulk metal on the same flank moves both outlines together and
    leaves no gap; a thin window moves only the outer one. That is the
    discriminator, and it needs no second detector.
    """
    window = _flank_frame()
    window[28:34, 32:52] = 26.0
    burr = _flank_frame()
    burr[28:34, 32:52] = 100.0

    window_ledge = thin_ledge(window, _LEVELS, outward=1.0)
    burr_ledge = thin_ledge(burr, _LEVELS, outward=1.0)
    assert np.nanmax(window_ledge) > 0.25  # a quarter of the frame of thin stuff
    assert np.nanmax(burr_ledge) < 0.05  # bulk: both outlines moved together


# -- against the twin, at survey dose ---------------------------------------------


def test_the_twin_shows_the_bump_at_survey_dose_and_the_bare_flank_does_not() -> None:
    """End to end on real frames: right size, right reach, no false positive."""
    sample = HalfGridSample(seed=5, lamella_count=2)
    box = sample.lamella_boxes[0]
    post_x, _ = sample.post_sites[sample.lamella_posts[0]]
    side = 1.0 if (box[0] + box[2]) / 2 > post_x else -1.0
    flank_x = post_x + side * _FLANK_FROM_CENTER_M
    window_y = (box[1] + box[3]) / 2.0

    twin = TwinMicroscope(TwinBackendConfig(seed=5, sample="half_grid", lamella_count=2))
    try:
        twin.set_field_of_view(_FOV_M)
        settings = ScanSettings(size_px=128, dwell_time_s=1e-6)

        def frame_at(x: float, y: float) -> np.ndarray:
            twin.move_stage(StagePosition(x=x, y=y))
            data = np.asarray(twin.acquire_stem_frames(settings, ["DF-S"])[0].data, float)
            return -data  # DF-S reads metal dark; the classifier wants it bright

        levels = estimate_levels(
            [frame_at(post_x, 400 * _UM), frame_at(post_x, -300 * _UM)]
        )
        assert levels is not None

        on_window = frame_at(flank_x, window_y)
        bare = frame_at(flank_x, window_y - 60 * _UM)

        bumps = find_flank_bumps(
            flank_contour(on_window, levels, level=0.15), outward=side
        )
        assert len(bumps) == 1
        # The measured bump is the window: 3.15 µm along the flank, ~10 µm out.
        assert bumps[0].along_fraction * _FOV_M == pytest.approx(
            box[3] - box[1], abs=0.6 * _UM
        )
        assert bumps[0].reach_fraction * _FOV_M == pytest.approx(10 * _UM, abs=1.5 * _UM)

        assert find_flank_bumps(
            flank_contour(bare, levels, level=0.15), outward=side
        ) == []
        # And the ledge separates them by more than an order of magnitude.
        assert np.nanmax(thin_ledge(on_window, levels, outward=side)) > 10 * np.nanmax(
            thin_ledge(bare, levels, outward=side)
        )
    finally:
        twin.close()


# -- the corner criterion: a cut edge turns a right angle --------------------------


def test_a_cut_slab_turns_a_right_angle_and_a_burr_does_not() -> None:
    """The shape criterion, separate from size and reach.

    A lift-out is a cut slab, so its silhouette leaves the flank within a row
    or two. Contamination, a weld splash or a torn edge eases out instead —
    same reach, same extent, different corner. Measuring the corner is what
    tells them apart, and it costs nothing once the contour exists.
    """
    square = _flank_frame()
    square[28:40, 32:52] = 100.0

    ramp = _flank_frame()
    for step, row in enumerate(range(28, 40)):
        ramp[row, 32 : 32 + int(20 * min(step, 11 - step) / 5.5)] = 100.0

    square_bump = find_flank_bumps(flank_contour(square, _LEVELS), outward=1.0)
    assert len(square_bump) == 1
    assert square_bump[0].rise_rows == 0  # 0 rows of ramp: a right angle
    assert square_bump[0].fall_rows == 0
    assert square_bump[0].squareness > 5

    ramp_bump = find_flank_bumps(flank_contour(ramp, _LEVELS), outward=1.0)
    assert ramp_bump, "the ramp is still a bump — it is just not a square one"
    assert ramp_bump[0].rise_rows + ramp_bump[0].fall_rows >= 4
    assert ramp_bump[0].squareness < square_bump[0].squareness


def test_the_twin_window_reads_as_a_square_corner() -> None:
    """The twin's window is a cut rectangle, and the metric agrees."""
    sample = HalfGridSample(seed=5, lamella_count=2)
    box = sample.lamella_boxes[0]
    post_x, _ = sample.post_sites[sample.lamella_posts[0]]
    side = 1.0 if (box[0] + box[2]) / 2 > post_x else -1.0

    twin = TwinMicroscope(TwinBackendConfig(seed=5, sample="half_grid", lamella_count=2))
    try:
        twin.set_field_of_view(_FOV_M)
        settings = ScanSettings(size_px=128, dwell_time_s=1e-6)

        def frame_at(x: float, y: float) -> np.ndarray:
            twin.move_stage(StagePosition(x=x, y=y))
            return -np.asarray(twin.acquire_stem_frames(settings, ["DF-S"])[0].data, float)

        levels = estimate_levels(
            [frame_at(post_x, 400 * _UM), frame_at(post_x, -300 * _UM)]
        )
        frame = frame_at(
            post_x + side * _FLANK_FROM_CENTER_M, (box[1] + box[3]) / 2.0
        )
        bumps = find_flank_bumps(flank_contour(frame, levels, level=0.15), outward=side)
        assert len(bumps) == 1
        assert bumps[0].rise_rows <= 2
        assert bumps[0].fall_rows <= 2
    finally:
        twin.close()
