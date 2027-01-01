"""The low-dose ROI approach (DESIGN §3.21), twin-only.

Three bands. The image half — finding blobs on a survey, finding a view on it
again — is pure and tested against synthetic frames whose answer is known.
The workflow runs on the twin's holey carbon, where a hole is a region whose
true centre the sample knows, and on a twin whose stage lands off target the
way a real one's may (an uncalibrated scan-to-stage rotation), which is what
makes the closed loop and the beam-shift fine move observable. And the
AutoScript adapter's opt-in re-centring is driven by the fake client.
"""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from autoacem.adapters.autoscript import AutoScriptMicroscope
from autoacem.adapters.twin import TwinMicroscope
from autoacem.analysis.roi import (
    find_rois,
    label_components,
    locate_view,
)
from autoacem.config import AutoScriptBackendConfig, TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.errors import NotSupportedError, RecipeError
from autoacem.events import EventBus
from autoacem.instrument.types import BeamShift, StagePosition
from autoacem.recipes import RECIPES, ApproachRoi
from autoacem.recipes.engine import Engine
from test_autoscript_adapter import FakeClient

# -- the image half ----------------------------------------------------------


def _disc(shape: tuple[int, int], row: float, col: float, radius: float) -> np.ndarray:
    rr, cc = np.indices(shape)
    return ((rr - row) ** 2 + (cc - col) ** 2 < radius**2).astype(float)


def test_blobs_are_found_largest_first_at_their_centres() -> None:
    rng = np.random.default_rng(0)
    img = rng.normal(0.0, 0.1, (256, 256))
    img += _disc(img.shape, 150, 75, 15) + _disc(img.shape, 50, 200, 8)
    fov = 10e-6
    found = find_rois(img, fov)
    assert len(found) == 2
    big, small = found
    assert big.area_m2 > small.area_m2
    pitch = fov / 256
    # Pixel i spans [i, i+1), so the disc's centre pixel 75 sits at 75.5.
    assert big.x_m == pytest.approx((75.5 - 128) * pitch, abs=pitch)
    assert big.y_m == pytest.approx((150.5 - 128) * pitch, abs=pitch)
    assert big.radius_m == pytest.approx(15 * pitch, rel=0.1)


def test_a_blob_cut_by_the_frame_edge_is_not_a_candidate() -> None:
    img = np.zeros((128, 128))
    img += _disc(img.shape, 5, 64, 12)  # through the top edge
    img += _disc(img.shape, 64, 64, 10)
    found = find_rois(img, 1e-6)
    assert len(found) == 1
    assert found[0].y_m == pytest.approx(0.0, abs=1e-6 / 128)


def test_polarity_dark_finds_holes_and_the_area_window_filters() -> None:
    img = np.ones((128, 128)) - _disc((128, 128), 40, 40, 10) - _disc((128, 128), 90, 90, 3)
    fov = 1e-6
    pitch_area = (fov / 128) ** 2
    assert find_rois(img, fov, polarity="bright") == []
    holes = find_rois(img, fov, polarity="dark", smooth_px=0)
    assert len(holes) == 2
    only_big = find_rois(img, fov, polarity="dark", smooth_px=0, min_area_m2=100 * pitch_area)
    assert len(only_big) == 1


def test_components_are_joined_through_a_u_turn() -> None:
    mask = np.zeros((5, 5), dtype=bool)
    mask[0:4, 0] = mask[0:4, 4] = mask[3, :] = True  # a U: two arms joined at the bottom
    mask[0, 2] = True  # and a separate dot
    labels, count = label_components(mask)
    assert count == 2
    assert labels[0, 0] == labels[0, 4] != labels[0, 2]


def _textured_world(size: int, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    world = rng.normal(size=(size, size))
    # A few passes of a box blur: aperiodic texture a correlation can hold on to.
    for _ in range(3):
        world = (np.roll(world, 1, 0) + world + np.roll(world, -1, 0)) / 3
        world = (np.roll(world, 1, 1) + world + np.roll(world, -1, 1)) / 3
    return world


def test_a_view_is_found_on_the_survey_to_a_fraction_of_a_survey_pixel() -> None:
    world = _textured_world(2048)
    survey = world.reshape(512, 4, 512, 4).mean(axis=(1, 3))
    survey_fov = 8e-6
    world_pitch = survey_fov / 2048
    row, col = 1300, 700
    view = world[row - 128 : row + 128, col - 128 : col + 128]
    match = locate_view(survey, survey_fov, view, 256 * world_pitch)
    assert match.score > 0.9
    survey_pitch = survey_fov / 512
    assert match.x_m == pytest.approx((col - 1024) * world_pitch, abs=0.25 * survey_pitch)
    assert match.y_m == pytest.approx((row - 1024) * world_pitch, abs=0.25 * survey_pitch)


# -- the workflow on the twin ------------------------------------------------


class _SloppyStage(TwinMicroscope):
    """A twin whose relative stage moves land rotated and short, like an
    uncalibrated scan-to-stage rotation."""

    ROTATION = math.radians(-16.3)
    SCALE = 0.93

    def move_stage(self, position: StagePosition, *, relative: bool = False) -> None:
        if relative and position.x is not None and position.y is not None:
            c, s = math.cos(self.ROTATION), math.sin(self.ROTATION)
            x, y = position.x * self.SCALE, position.y * self.SCALE
            position = position.model_copy(update={"x": c * x - s * y, "y": s * x + c * y})
        super().move_stage(position, relative=relative)


def _engine(tmp_path: Path, twin: TwinMicroscope) -> Engine:
    twin.set_defocus(0.0)
    bus = EventBus()
    return Engine(twin, DataStore(tmp_path, events=bus), bus)


def _holey(cls: type[TwinMicroscope] = TwinMicroscope) -> TwinMicroscope:
    return cls(TwinBackendConfig(seed=7, sample="au_holey"))


PARAMS: dict[str, Any] = {
    "roi": {"polarity": "dark", "mode": "auto"},
    "survey": {"size_px": 256},
    "working": {"field_of_view_m": 2e-6, "size_px": 128},
    "pin": {"hold_s": 0.2, "chunk_s": 0.1},
}


def _frame_centre(twin: TwinMicroscope) -> np.ndarray:
    stage, shift = twin.get_stage(), twin.get_beam_shift()
    return np.array([stage.x + shift.x, stage.y + shift.y])


def test_the_region_lands_under_the_annotation_and_the_column_stays_there(
    tmp_path: Path,
) -> None:
    twin = _holey()
    params = {**PARAMS, "target_u": 0.1, "target_v": -0.05}
    result = _engine(tmp_path, twin).run(ApproachRoi(), params)
    summary = result.summary

    assert result.succeeded and summary["converged"]
    roi = np.array([summary["roi"]["x_m"], summary["roi"]["y_m"]])
    target = np.array([0.1, -0.05]) * 2e-6
    # The column holds the frame so the region sits at the annotation.
    np.testing.assert_allclose(_frame_centre(twin) + target, roi, atol=10e-9)
    # The found region is a real hole of the sample (possibly two merged).
    holes = twin._sample._hole_centers  # type: ignore[attr-defined]
    radii = twin._sample._hole_radii  # type: ignore[attr-defined]
    assert (np.hypot(*(holes - roi).T) < radii).any()
    # Kept: working field, the position, and a blanked beam.
    assert twin.get_field_of_view() == pytest.approx(2e-6)
    assert twin.is_beam_blanked()
    assert summary["pin"]["held_s"] == pytest.approx(0.2)
    assert not twin.is_beam_parked()


def test_a_stage_that_lands_off_target_is_corrected_and_the_last_step_is_the_beam_shift(
    tmp_path: Path,
) -> None:
    twin = _holey(_SloppyStage)
    result = _engine(tmp_path, twin).run(ApproachRoi(), {**PARAMS, "max_corrections": 6})
    summary = result.summary

    assert summary["converged"], summary["history"]
    assert summary["views"] > 1
    actuators = [h.get("actuator") for h in summary["history"][:-1]]
    assert "stage" in actuators and actuators[-1] == "beam_shift"
    shift = twin.get_beam_shift()
    assert math.hypot(shift.x, shift.y) <= 100e-9 + 1e-12
    roi = np.array([summary["roi"]["x_m"], summary["roi"]["y_m"]])
    np.testing.assert_allclose(_frame_centre(twin), roi, atol=15e-9)


def test_a_run_that_starts_blanked_surveys_with_the_beam_open(tmp_path: Path) -> None:
    twin = _holey()
    twin.blank_beam()
    result = _engine(tmp_path, twin).run(ApproachRoi(), PARAMS)
    assert result.summary["converged"]
    assert twin.is_beam_blanked()


def test_a_named_point_is_approached_without_a_finder(tmp_path: Path) -> None:
    twin = _holey()
    params = {**PARAMS, "roi": {"mode": "point", "point_u": 0.2, "point_v": -0.1}}
    summary = _engine(tmp_path, twin).run(ApproachRoi(), params).summary
    assert summary["roi"]["mode"] == "point"
    np.testing.assert_allclose(_frame_centre(twin), [2e-6, -1e-6], atol=10e-9)


def test_no_candidate_fails_before_anything_moves_and_restores(tmp_path: Path) -> None:
    twin = _holey()
    params = {**PARAMS, "roi": {"polarity": "dark", "min_area_m2": 1e-10, "max_area_m2": 2e-10}}
    with pytest.raises(RecipeError, match="candidate"):
        _engine(tmp_path, twin).run(ApproachRoi(), params)
    assert twin.get_stage().x == 0.0 and twin.get_stage().y == 0.0
    assert not twin.is_beam_blanked()


def test_a_pin_off_the_working_field_is_skipped_not_clamped(tmp_path: Path) -> None:
    twin = _holey()
    params = {**PARAMS, "pin": {"distance_m": 1.5e-6, "hold_s": 1.0}}
    summary = _engine(tmp_path, twin).run(ApproachRoi(), params).summary
    assert "skipped" in summary["pin"] and summary["pin"]["held_s"] == 0.0
    assert twin.is_beam_blanked()


def test_a_stop_during_the_hold_keeps_the_position_and_the_blanked_beam(tmp_path: Path) -> None:
    twin = _holey()
    stop = threading.Event()

    def progress(event: dict[str, Any]) -> None:
        if "pin" in str(event.get("label", "")):
            stop.set()

    params = {**PARAMS, "pin": {"hold_s": 5.0, "chunk_s": 0.1}}
    result = _engine(tmp_path, twin).run(ApproachRoi(), params, stop=stop, progress=progress)

    assert result.stopped
    assert {"stage", "beam_shift", "field_of_view_m", "is_beam_blanked"} <= set(
        result.summary["kept"]
    )
    assert twin.is_beam_blanked()
    assert twin.get_field_of_view() == pytest.approx(2e-6)
    assert (twin.get_stage().x, twin.get_stage().y) != (0.0, 0.0)


def test_the_recipe_is_registered_and_its_budgets_follow_its_params() -> None:
    assert RECIPES["approach_roi"] is ApproachRoi
    params = ApproachRoi.Params(max_corrections=3, pin={"hold_s": 12.0})
    assert ApproachRoi().acquisition_budget(params) == 5
    assert ApproachRoi().exposure_budget_s(params) == 12.0
    with pytest.raises(ValueError, match="smaller than the survey"):
        ApproachRoi.Params(survey={"field_of_view_m": 1e-6}, working={"field_of_view_m": 2e-6})


# -- AutoScript: region_scan re-centring (opt-in) ---------------------------


def _adapter(**cfg: object) -> tuple[AutoScriptMicroscope, FakeClient]:
    fake = FakeClient()
    scope = AutoScriptMicroscope(
        AutoScriptBackendConfig(host="fake-host", beam_control="region_scan", **cfg),
        client_factory=lambda: fake,
    )
    return scope, fake


def test_region_scan_refuses_to_recentre_unless_switched_on() -> None:
    scope, _fake = _adapter()
    with pytest.raises(NotSupportedError, match="region_scan_recentre"):
        scope.set_beam_shift(BeamShift(x=1e-8, y=0.0))


def test_region_scan_recentre_writes_the_deflector_and_parks_in_the_shifted_frame() -> None:
    scope, fake = _adapter(region_scan_recentre=True, beam_shift_max_m=1e-7, park_raster_px=512)
    fake.optics.scan_field_of_view = 2e-6
    # The fake deflector starts at (200, -100) nm; that is the frame's centre.
    assert scope.get_beam_shift() == BeamShift(x=2e-7, y=-1e-7)

    scope.set_beam_shift(BeamShift(x=5e-8, y=0.0))
    assert (fake.optics.deflectors.beam_shift.x, fake.optics.deflectors.beam_shift.y) == (
        pytest.approx(5e-8),
        pytest.approx(0.0),
    )
    # A park 0.5 um right of the frame's centre is a box at u = 0.75 of the
    # SHIFTED frame, whatever the absolute shift is.
    scope.park_beam(BeamShift(x=5e-8 + 5e-7, y=0.0), dwell_s=0.02)
    rect = fake.acquisition.advanced[0].region.rectangle
    assert rect.left == pytest.approx(0.75 - 1 / 512)
    # The deflector is the configured reach's business: 150 nm is refused.
    with pytest.raises(Exception, match="beam_shift_max_m"):
        scope.set_beam_shift(BeamShift(x=1.5e-7, y=0.0))


def test_region_scan_recentre_snapshots_and_restores_the_real_shift() -> None:
    scope, fake = _adapter(region_scan_recentre=True)
    snap = scope.snapshot()
    assert snap.beam_shift == BeamShift(x=2e-7, y=-1e-7)
    scope.set_beam_shift(BeamShift(x=0.0, y=0.0))
    scope.restore(snap)
    assert (fake.optics.deflectors.beam_shift.x, fake.optics.deflectors.beam_shift.y) == (
        pytest.approx(2e-7),
        pytest.approx(-1e-7),
    )


def test_the_deflector_axes_are_turned_into_the_image_frame() -> None:
    """A deflector turned against the image: +y on it slides the features right
    (the window goes -x), +x slides them down (the window goes +y, north-up).
    With beam_shift_rotation_deg = 90 a plan's image-frame shift lands on the
    right deflector axis, and reads come back in the image frame."""
    scope, fake = _adapter(region_scan_recentre=True, beam_shift_rotation_deg=90.0)
    fake.optics.deflectors.beam_shift.x = 0.0
    fake.optics.deflectors.beam_shift.y = 0.0

    scope.set_beam_shift(BeamShift(x=5e-8, y=0.0))  # window +x in the image
    written = fake.optics.deflectors.beam_shift
    assert (written.x, written.y) == (pytest.approx(0.0, abs=1e-20), pytest.approx(-5e-8))

    scope.set_beam_shift(BeamShift(x=0.0, y=5e-8))  # window +y in the image
    written = fake.optics.deflectors.beam_shift
    assert (written.x, written.y) == (pytest.approx(5e-8), pytest.approx(0.0, abs=1e-20))

    # A fresh adapter reads the deflector (+x, 0) back as the image's +y.
    fresh, fresh_fake = _adapter(region_scan_recentre=True, beam_shift_rotation_deg=90.0)
    fresh_fake.optics.deflectors.beam_shift.x = 5e-8
    fresh_fake.optics.deflectors.beam_shift.y = 0.0
    read = fresh.get_beam_shift()
    assert (read.x, read.y) == (pytest.approx(0.0, abs=1e-20), pytest.approx(5e-8))
