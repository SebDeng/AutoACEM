"""Beam patterning (DESIGN §3.12) as a specification, twin-only.

Four bands. Pattern geometry is pure and tested as values. The driver's
guarantees — a park refused before the deflectors move, a probe released on
every exit path, an exposure ledger the plan cannot argue with — are tested
against the twin, because they are only worth anything against a column.
The twin's own physics (a park thins the sample where it rested, and nowhere
else) is what makes an end-to-end patterning run assertable. And the
AutoScript adapter is driven by the fake client: switched off it refuses,
switched on it writes exactly one deflector.
"""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from autoacem.adapters.autoscript import AutoScriptMicroscope
from autoacem.adapters.hybrid import HybridTwinMicroscope
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import AutoScriptBackendConfig, HybridBackendConfig, TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.engineering import ShapeParams
from autoacem.errors import AdapterError, NotSupportedError, RecipeError, SafetyError
from autoacem.events import EventBus
from autoacem.instrument.types import (
    BeamShift,
    FrameMetadata,
    OpticalMode,
    ScanSettings,
    StagePosition,
)
from autoacem.plans import (
    Acquire,
    Blank,
    FrameGeometry,
    Mark,
    Park,
    PlanDriver,
    Reach,
    ReadBeam,
    ReadBlanker,
    Set,
    Stash,
    Stopped,
    Unpark,
    expose,
    parse_points,
    path_stream,
    points_stream,
    rectangle_stream,
)
from autoacem.plans.driver import ExposureBudgetExceeded
from autoacem.recipes import RECIPES, BeamPattern
from autoacem.recipes.engine import Engine, ModeLockedMicroscope, RecipeContext

FRAME = FrameGeometry(field_of_view_m=2e-8)
SETTINGS = ScanSettings(size_px=64, dwell_time_s=1e-6)


def _twin(**cfg: Any) -> TwinMicroscope:
    twin = TwinMicroscope(TwinBackendConfig(seed=7, sample="au_holey", **cfg))
    twin.set_defocus(0.0)  # the twin starts off-focus; a crater needs a sharp view
    twin.set_field_of_view(2e-8)
    return twin


def _stack(tmp_path: Path, **cfg: Any) -> tuple[TwinMicroscope, DataStore, EventBus, Engine]:
    twin = _twin(**cfg)
    bus = EventBus()
    store = DataStore(tmp_path, events=bus)
    return twin, store, bus, Engine(twin, store, bus)


def _ctx(twin: TwinMicroscope, store: DataStore, bus: EventBus) -> RecipeContext:
    return RecipeContext(
        microscope=twin, datastore=store, events=bus, data_keys=[], recipe_name="test"
    )


def _metadata(**update: Any) -> FrameMetadata:
    base = {
        "acquired_at": "2026-09-03T00:00:00Z",
        "detector": "HAADF",
        "optical_mode": OpticalMode.STEM,
        "field_of_view_m": 2e-8,
        "pixel_size_m": 2e-8 / 64,
        "defocus_m": 0.0,
        "dwell_time_s": 1e-6,
        "stage": StagePosition(),
        "is_beam_blanked": False,
        "scan_rotation_rad": 0.0,
    }
    base.update(update)
    return FrameMetadata(**base)


# -- band 1: pattern geometry, pure --------------------------------------------


def test_points_are_frame_fractions_compiled_with_the_frames_field_of_view() -> None:
    stream = points_stream([(0.0, 0.0), (0.25, -0.5)], frame=FRAME, dwell_s=0.05)
    assert stream.stops == ((0.0, 0.0, 0.05), (5e-9, -1e-8, 0.05))
    assert stream.total_dwell_s == pytest.approx(0.1)
    assert stream.reach_m == pytest.approx(np.hypot(5e-9, 1e-8))


def test_parse_points_refuses_anything_off_the_frame_rather_than_clamping() -> None:
    assert parse_points("0,0; 0.5,-0.5\n0.1, 0.2") == [(0.0, 0.0), (0.5, -0.5), (0.1, 0.2)]
    with pytest.raises(RecipeError, match="outside the reference frame"):
        parse_points("0.6,0")
    with pytest.raises(RecipeError, match="not 'u,v'"):
        parse_points("0.1")
    with pytest.raises(RecipeError, match="no points"):
        parse_points(" ; ")


def test_path_visits_every_vertex_and_never_steps_further_than_the_pitch() -> None:
    stream = path_stream(
        [(-0.25, 0.0), (0.25, 0.0), (0.25, 0.25)], frame=FRAME, pitch_m=3e-10, dwell_s=0.01
    )
    xs = [x for x, _, _ in stream.stops]
    ys = [y for _, y, _ in stream.stops]
    assert (xs[0], ys[0]) == (-5e-9, 0.0)
    assert (xs[-1], ys[-1]) == pytest.approx((5e-9, 5e-9))
    assert (5e-9, 0.0) in [(round(x, 15), round(y, 15)) for x, y in zip(xs, ys, strict=True)]
    steps = np.hypot(np.diff(xs), np.diff(ys))
    assert steps.max() <= 3e-10 + 1e-18
    # 10 nm at a 0.3 nm pitch needs 34 steps, 5 nm needs 17: fewest that fit.
    assert len(stream.stops) == 1 + 34 + 17


def test_closed_path_returns_to_its_start_and_passes_repeat_the_whole_stream() -> None:
    once = path_stream(
        [(0.0, 0.0), (0.1, 0.0), (0.1, 0.1)], frame=FRAME, pitch_m=1e-9, dwell_s=0.01, closed=True
    )
    assert once.stops[-1][:2] == pytest.approx((0.0, 0.0))
    twice = path_stream(
        [(0.0, 0.0), (0.1, 0.0), (0.1, 0.1)],
        frame=FRAME,
        pitch_m=1e-9,
        dwell_s=0.01,
        closed=True,
        passes=2,
    )
    assert twice.stops == once.stops * 2
    assert twice.passes == 2


def test_rectangle_serpentine_reverses_alternate_rows_and_raster_does_not() -> None:
    kwargs: dict[str, Any] = {
        "frame": FRAME,
        "center": (0.0, 0.0),
        "width": 0.1,
        "height": 0.1,
        "pitch_m": 1e-9,
        "dwell_s": 0.01,
    }
    serpentine = rectangle_stream(**kwargs)
    raster = rectangle_stream(scan_type="raster", **kwargs)
    # 2 nm box on a 1 nm pitch: 3 x 3 stops, covering the box from its corner.
    assert len(serpentine.stops) == len(raster.stops) == 9
    assert serpentine.stops[0][:2] == pytest.approx((-1e-9, -1e-9))
    assert serpentine.stops[2][:2] == pytest.approx((1e-9, -1e-9))
    assert serpentine.stops[3][:2] == pytest.approx((1e-9, 0.0))  # second row starts on the right
    assert raster.stops[3][:2] == pytest.approx((-1e-9, 0.0))  # raster flies back
    assert len({(round(x, 15), round(y, 15)) for x, y, _ in serpentine.stops}) == 9


def test_rectangle_must_fit_the_frame() -> None:
    with pytest.raises(RecipeError, match="outside the reference frame"):
        rectangle_stream(
            frame=FRAME, center=(0.45, 0.0), width=0.2, height=0.1, pitch_m=1e-9, dwell_s=0.01
        )


def test_frame_geometry_refuses_an_unverified_or_rotated_frame() -> None:
    assert FrameGeometry.of(_metadata()).field_of_view_m == pytest.approx(2e-8)
    with pytest.raises(RecipeError, match="rotation"):
        FrameGeometry.of(_metadata(scan_rotation_rad=None))
    with pytest.raises(RecipeError, match="rotation"):
        FrameGeometry.of(_metadata(scan_rotation_rad=0.1))


def test_shape_params_worst_case_exposure_bounds_the_compiled_stream() -> None:
    for shape in (
        ShapeParams(
            kind="points", vertices=((0.0, 0.0), (0.1, 0.1), (-0.2, 0.3)), dwell_s=0.02, passes=3
        ),
        ShapeParams(
            kind="path",
            vertices=((-0.4, -0.4), (0.4, 0.4), (0.4, -0.4)),
            pitch_m=3e-10,
            dwell_s=0.01,
        ),
        ShapeParams(
            kind="region",
            vertices=((0.0, -0.075), (0.2, 0.075)),
            angle_rad=0.3,  # turned off the axes, so it compiles to parks at all
            pitch_m=2.5e-10,
            dwell_s=0.005,
        ),
    ):
        stream = shape.compile(FRAME)
        assert stream.total_dwell_s <= shape.worst_case_exposure_s(FRAME.field_of_view_m) + 1e-12


# -- band 2: the twin's physics -------------------------------------------------


def _mean_around(image: np.ndarray, row: int, col: int, half: int = 2) -> float:
    return float(image[row - half : row + half + 1, col - half : col + half + 1].mean())


def test_a_park_thins_the_sample_where_the_probe_rested_and_nowhere_else() -> None:
    twin = _twin()
    before = twin.render_ideal(SETTINGS)
    # (u, v) = (0.25, -0.25): column 48, row 16 of a 64 px frame.
    twin.park_beam(BeamShift(x=5e-9, y=-5e-9), dwell_s=0.2)
    twin.unpark_beam()
    after = twin.render_ideal(SETTINGS)
    assert _mean_around(after, 16, 48) < 0.5 * _mean_around(before, 16, 48)
    assert _mean_around(after, 48, 16) == pytest.approx(_mean_around(before, 48, 16), rel=1e-3)
    assert twin.dose_ledger() == {"points": 1, "scans": 0}


def test_a_blanked_park_moves_the_probe_but_deposits_nothing() -> None:
    twin = _twin()
    before = twin.render_ideal(SETTINGS)
    twin.blank_beam()
    twin.park_beam(BeamShift(x=0.0, y=0.0), dwell_s=1.0)
    twin.unpark_beam()
    twin.unblank_beam()
    assert twin.dose_ledger() == {"points": 0, "scans": 0}
    np.testing.assert_array_equal(twin.render_ideal(SETTINGS), before)


def test_the_crater_is_invisible_at_survey_magnification() -> None:
    twin = _twin()
    twin.set_field_of_view(2e-6)  # 31 nm pixels against a 0.5 nm crater
    before = twin.render_ideal(SETTINGS)
    twin.park_beam(BeamShift(), dwell_s=0.2)
    twin.unpark_beam()
    after = twin.render_ideal(SETTINGS)
    assert np.abs(after - before).max() < 1e-3 * before.max()


def test_unpark_restores_the_shift_the_episode_began_with() -> None:
    twin = _twin()
    twin.set_beam_shift(BeamShift(x=1e-9, y=2e-9))
    twin.park_beam(BeamShift(x=3e-9, y=0.0), dwell_s=0.0)
    twin.park_beam(BeamShift(x=4e-9, y=0.0), dwell_s=0.0)
    assert twin.is_beam_parked()
    assert twin.get_beam_shift() == BeamShift(x=4e-9, y=0.0)
    with pytest.raises(AdapterError, match="parked"):
        twin.set_beam_shift(BeamShift())
    with pytest.raises(AdapterError, match="parked"):
        twin.acquire_stem_frames(SETTINGS, ["HAADF"])
    twin.unpark_beam()
    twin.unpark_beam()  # idempotent
    assert not twin.is_beam_parked()
    assert twin.get_beam_shift() == BeamShift(x=1e-9, y=2e-9)


def test_twin_refuses_a_shift_beyond_its_deflector_reach() -> None:
    twin = _twin()
    with pytest.raises(SafetyError, match="reach"):
        twin.set_beam_shift(BeamShift(x=1e-5, y=0.0))
    with pytest.raises(SafetyError, match="reach"):
        twin.park_beam(BeamShift(x=0.0, y=1e-5), dwell_s=0.0)
    assert not twin.is_beam_parked()


def test_a_shifted_scan_is_centred_on_the_shift_and_says_so() -> None:
    twin = _twin()
    twin.set_field_of_view(2e-7)
    centred = twin.render_ideal(SETTINGS)
    twin.set_beam_shift(BeamShift(x=2e-7 / 4, y=0.0))  # a quarter frame right
    shifted = twin.render_ideal(SETTINGS)
    np.testing.assert_allclose(
        shifted[:, :48], centred[:, 16:], rtol=0.05, atol=0.05 * centred.max()
    )
    frame = twin.acquire_stem_frames(SETTINGS, ["HAADF"])[0]
    assert frame.metadata.beam_shift == BeamShift(x=5e-8, y=0.0)


def test_snapshot_restore_round_trips_the_beam_shift_and_forgets_the_park() -> None:
    twin = _twin()
    twin.set_beam_shift(BeamShift(x=1e-9, y=-1e-9))
    snap = twin.snapshot()
    assert snap.beam_shift == BeamShift(x=1e-9, y=-1e-9)
    twin.park_beam(BeamShift(x=3e-9, y=3e-9), dwell_s=0.0)
    assert twin.snapshot().beam_shift == BeamShift(x=1e-9, y=-1e-9)  # the episode's origin
    twin.restore(snap)
    assert not twin.is_beam_parked()
    assert twin.get_beam_shift() == BeamShift(x=1e-9, y=-1e-9)


def test_imaging_dose_is_off_by_default_and_on_by_config() -> None:
    silent = _twin()
    silent.acquire_stem_frames(SETTINGS, ["HAADF"])
    assert silent.dose_ledger() == {"points": 0, "scans": 0}
    dosing = _twin(dose_from_imaging=True)
    dosing.acquire_stem_frames(SETTINGS, ["HAADF", "BF-S"])
    assert dosing.dose_ledger() == {"points": 0, "scans": 1}  # one scan, two readouts


def test_a_region_scanned_many_times_darkens_in_the_twin() -> None:
    twin = _twin(dose_from_imaging=True)
    twin.set_field_of_view(4e-8)
    before = twin.render_ideal(SETTINGS)
    twin.set_beam_shift(BeamShift(x=1e-8, y=1e-8))  # the top-right quadrant
    twin.set_field_of_view(1e-8)
    # 40 passes of 100 us on 0.31 nm pixels: a dose density that, over the
    # 0.5 nm crater, is ~1.3 sputter time constants — a 72 % thinning.
    for _ in range(40):
        twin.acquire_stem_frames(ScanSettings(size_px=32, dwell_time_s=1e-4), ["HAADF"])
    twin.set_beam_shift(BeamShift())
    twin.set_field_of_view(4e-8)
    after = twin.render_ideal(SETTINGS)
    # 64 px over 40 nm: the 10 nm region centred at (+10, +10) nm is rows/cols 40..56.
    assert after[42:54, 42:54].mean() < 0.5 * before[42:54, 42:54].mean()
    assert after[10:22, 10:22].mean() == pytest.approx(before[10:22, 10:22].mean(), rel=1e-3)


# -- band 3: the driver's guarantees --------------------------------------------


def _reach() -> Reach:
    return Reach(max_radius_m=1e-8, max_dwell_s=0.5, reason="the pattern lives on the frame.")


def test_a_park_off_the_frame_is_refused_before_the_deflectors_move(tmp_path: Path) -> None:
    twin, store, bus, _ = _stack(tmp_path)

    def plan():
        yield ReadBeam()
        yield Park(shift=BeamShift(x=2e-8, y=0.0), dwell_s=0.1, reach=_reach())

    with pytest.raises(SafetyError, match="refused before the deflectors moved"):
        PlanDriver(_ctx(twin, store, bus)).drive(plan())
    assert twin.dose_ledger() == {"points": 0, "scans": 0}
    assert not twin.is_beam_parked()


def test_a_dwell_beyond_the_reach_is_refused_before_the_exposure(tmp_path: Path) -> None:
    twin, store, bus, _ = _stack(tmp_path)

    def plan():
        yield ReadBeam()
        yield Park(shift=BeamShift(), dwell_s=1.0, reach=_reach())

    with pytest.raises(SafetyError, match="per-park limit"):
        PlanDriver(_ctx(twin, store, bus)).drive(plan())
    assert twin.dose_ledger() == {"points": 0, "scans": 0}


def test_the_exposure_ledger_refuses_the_park_that_would_overrun_it(tmp_path: Path) -> None:
    twin, store, bus, _ = _stack(tmp_path)

    def plan():
        yield ReadBeam()
        for _ in range(5):
            yield Park(shift=BeamShift(), dwell_s=0.01)
        return "finished"

    driver = PlanDriver(_ctx(twin, store, bus), exposure_budget_s=0.03)
    with pytest.raises(ExposureBudgetExceeded):
        driver.drive(plan())
    assert driver.exposed_s == pytest.approx(0.03)
    assert twin.dose_ledger()["points"] == 3
    assert not twin.is_beam_parked()  # released on the failure path


def test_the_ledger_tolerates_binary_rounding(tmp_path: Path) -> None:
    twin, store, bus, _ = _stack(tmp_path)

    def plan():
        yield ReadBeam()
        for _ in range(45):
            yield Park(shift=BeamShift(), dwell_s=0.01)

    PlanDriver(_ctx(twin, store, bus), exposure_budget_s=0.45).drive(plan())
    assert twin.dose_ledger()["points"] == 45


def test_a_stop_lands_before_the_next_park_and_the_probe_is_released(tmp_path: Path) -> None:
    twin, store, bus, _ = _stack(tmp_path)
    stop = threading.Event()

    def plan():
        yield ReadBeam()
        yield Park(shift=BeamShift(x=1e-9, y=0.0), dwell_s=0.01)
        stop.set()
        yield Park(shift=BeamShift(x=2e-9, y=0.0), dwell_s=0.01)

    with pytest.raises(Stopped):
        PlanDriver(_ctx(twin, store, bus), stop=stop).drive(plan())
    assert twin.dose_ledger()["points"] == 1
    assert not twin.is_beam_parked()
    assert twin.get_beam_shift() == BeamShift()


def test_a_plan_that_forgets_to_unpark_is_unparked_by_the_driver(tmp_path: Path) -> None:
    twin, store, bus, _ = _stack(tmp_path)

    def plan():
        yield ReadBeam()
        yield Park(shift=BeamShift(x=1e-9, y=1e-9), dwell_s=0.0)
        return "done"

    assert PlanDriver(_ctx(twin, store, bus)).drive(plan()) == "done"
    assert not twin.is_beam_parked()


def test_a_backend_without_beam_control_refuses_at_the_baseline_read(tmp_path: Path) -> None:
    twin, store, bus, _ = _stack(tmp_path)
    twin.get_beam_shift = lambda: (_ for _ in ()).throw(NotSupportedError("no beam shift"))  # type: ignore[method-assign]

    def plan():
        yield ReadBeam()

    with pytest.raises(NotSupportedError):
        PlanDriver(_ctx(twin, store, bus)).drive(plan())


def test_a_dry_run_parks_nothing_but_counts_the_beam_time(tmp_path: Path) -> None:
    twin, store, bus, _ = _stack(tmp_path)

    def plan():
        yield ReadBeam()
        yield Mark(label="expose", index=1, total=2)
        yield Park(shift=BeamShift(), dwell_s=0.2)
        yield Mark(label="expose", index=2, total=2)
        yield Park(shift=BeamShift(x=1e-9, y=0.0), dwell_s=0.3)
        yield Unpark()

    outline = PlanDriver(_ctx(twin, store, bus), dry_run=True).outline(plan())
    assert outline["parks"] == 2
    assert outline["exposure_s"] == pytest.approx(0.5)
    assert outline["steps"] == [{"label": "expose", "count": 2, "total": 2}]
    assert twin.dose_ledger() == {"points": 0, "scans": 0}


def test_expose_blanks_the_flight_and_puts_the_blanker_back(tmp_path: Path) -> None:
    twin, store, bus, _ = _stack(tmp_path)
    stream = points_stream([(0.0, 0.0), (0.1, 0.1)], frame=FRAME, dwell_s=0.01)
    seen: list[type] = []

    def observe(msg: Any, _reply: Any) -> None:
        seen.append(type(msg))

    def plan():
        yield ReadBeam()
        return (yield from expose(stream, reach=_reach()))

    result = PlanDriver(_ctx(twin, store, bus), observe_step=observe).drive(plan())
    assert result.stops == 2 and result.exposed_s == pytest.approx(0.02)
    assert seen == [
        ReadBeam,
        ReadBlanker,
        Blank,
        Park,
        Blank,
        Mark,
        Park,
        Mark,
        Park,
        Blank,
        Unpark,
        Blank,
    ]
    assert not twin.is_beam_blanked()  # found unblanked, left unblanked
    assert twin.dose_ledger()["points"] == 2  # the flight park deposited nothing


def test_the_mode_locked_proxy_forwards_the_beam_seam(tmp_path: Path) -> None:
    twin = _twin()
    proxy = ModeLockedMicroscope(twin)
    proxy.set_beam_shift(BeamShift(x=1e-9, y=0.0))
    assert proxy.get_beam_shift() == BeamShift(x=1e-9, y=0.0)
    proxy.park_beam(BeamShift(), dwell_s=0.0)
    assert proxy.is_beam_parked()
    proxy.unpark_beam()
    assert not twin.is_beam_parked()


# -- band 4: the recipe, end to end -----------------------------------------------


def test_registry_lists_beam_pattern() -> None:
    assert RECIPES["beam_pattern"] is BeamPattern
    assert BeamPattern.optical_mode is OpticalMode.STEM
    assert BeamPattern.category == "engineer"


def _shape(**kw: Any) -> dict:
    base: dict[str, Any] = {"kind": "points", "vertices": [[0.25, -0.25]], "dwell_s": 0.2}
    base.update(kw)
    return base


def test_beam_pattern_drills_where_it_was_drawn_and_reports_the_change(tmp_path: Path) -> None:
    twin, store, _bus, engine = _stack(tmp_path)
    params = {"size_px": 64, "field_of_view_m": 2e-8, "shapes": [_shape()]}
    outline = engine.outline(BeamPattern(), params)
    assert outline["parks"] == 2 and outline["exposure_s"] == pytest.approx(0.2)  # flight + one
    assert outline["exact"]

    result = engine.run(BeamPattern(), params)
    assert result.succeeded
    summary = result.summary
    assert summary["stops"] == 1 and summary["exposed_s"] == pytest.approx(0.2)
    assert summary["reference"] is None and summary["reference_key"]
    reference = store.get_frames(summary["reference_key"])[0].data.astype(float)
    witness = store.get_frames(summary["witness_keys"][0])[0].data.astype(float)
    assert _mean_around(witness, 16, 48) < 0.5 * _mean_around(reference, 16, 48)
    assert abs(_mean_around(witness, 48, 16) / _mean_around(reference, 48, 16) - 1.0) < 0.15
    assert summary["change"] > 0.0
    # The column is put back: unparked, unshifted, unblanked.
    assert not twin.is_beam_parked()
    assert twin.get_beam_shift() == BeamShift()
    assert not twin.is_beam_blanked()


def test_beam_pattern_on_a_stored_reference_acquires_no_reference(tmp_path: Path) -> None:
    twin, store, _bus, engine = _stack(tmp_path)
    twin.set_field_of_view(2e-8)
    key = store.put_frames("single-haadf", twin.acquire_stem_frames(SETTINGS, ["HAADF"]))
    twin.set_field_of_view(5e-8)  # the run must go back to the reference's own field of view
    params = {
        "reference": {"key": key, "index": 0},
        "field_of_view_m": 2e-8,
        "shapes": [_shape()],
    }
    result = engine.run(BeamPattern(), params)
    assert result.succeeded
    summary = result.summary
    assert summary["reference"] == {"key": key, "index": 0}
    assert summary["reference_key"] is None
    assert result.data_keys == summary["witness_keys"]  # nothing but the witness was archived
    witness = store.get_frames(summary["witness_keys"][0])[0]
    assert witness.metadata.field_of_view_m == pytest.approx(2e-8)
    assert witness.data.shape == (64, 64)  # size, dwell, detector default to the reference's
    reference = store.get_frames(key)[0].data.astype(float)
    drilled = witness.data.astype(float)
    assert _mean_around(drilled, 16, 48) < 0.5 * _mean_around(reference, 16, 48)
    # The run worked at the reference's 20 nm (the witness above says so) and
    # the engine then put the column back where it found it: 50 nm.
    assert twin.get_field_of_view() == pytest.approx(5e-8)
    assert recipe_budget(engine, params) == pytest.approx(0.2)


def recipe_budget(engine: Engine, params: dict) -> float:
    return BeamPattern().exposure_budget_s(BeamPattern.Params.model_validate(params))


def test_beam_pattern_reacquires_the_starting_state_when_asked(tmp_path: Path) -> None:
    twin, store, _bus, engine = _stack(tmp_path)
    key = store.put_frames("single-haadf", twin.acquire_stem_frames(SETTINGS, ["HAADF"]))
    result = engine.run(
        BeamPattern(),
        {
            "reference": {"key": key, "index": 0},
            "field_of_view_m": 2e-8,
            "reacquire_reference": True,
            "shapes": [_shape()],
        },
    )
    # Succeeding at all is the assertion that the extra frame is in the
    # acquisition budget: the driver refuses the Acquire that overruns it.
    assert result.succeeded
    summary = result.summary
    assert summary["reference"] == {"key": key, "index": 0}  # still the compile geometry
    assert summary["reference_key"] and summary["reference_key"] != key
    assert summary["keys"] == [summary["reference_key"], *summary["witness_keys"]]
    assert result.data_keys == summary["keys"]


def test_beam_pattern_witnesses_a_stored_reference_at_its_own_size(tmp_path: Path) -> None:
    twin, store, _bus, engine = _stack(tmp_path)
    key = store.put_frames("single-haadf", twin.acquire_stem_frames(SETTINGS, ["HAADF"]))
    # The Run dock submits every field, so size_px arrives at its 256 default
    # against a 64 px stored reference. The witness follows the reference
    # anyway: a before/after pair is only readable pixel for pixel, and the
    # change metric used to broadcast-crash here, after the exposure.
    result = engine.run(
        BeamPattern(),
        {
            "reference": {"key": key, "index": 0},
            "field_of_view_m": 2e-8,
            "size_px": 256,
            "shapes": [_shape()],
        },
    )
    assert result.succeeded
    witness = store.get_frames(result.summary["witness_keys"][0])[0]
    assert witness.data.shape == (64, 64)
    assert result.summary["change"] > 0.0  # the metric was computed, not skipped


def test_beam_pattern_names_the_shape_it_cannot_compile_and_refuses_an_empty_list(
    tmp_path: Path,
) -> None:
    _twin, _store, _bus, engine = _stack(tmp_path)
    params: dict[str, Any] = {"size_px": 64, "field_of_view_m": 2e-8}
    # patterns.py refuses with RecipeError, not ValueError: the shape number
    # has to survive that too, or the operator is told "a path needs at least
    # two vertices" about an unnamed one of five shapes.
    with pytest.raises(RecipeError, match="shape 2: a path needs at least two vertices"):
        engine.run(
            BeamPattern(),
            {**params, "shapes": [_shape(), {"kind": "path", "vertices": [[0.0, 0.0]]}]},
        )
    with pytest.raises(RecipeError, match="shapes"):
        engine.run(BeamPattern(), {**params, "shapes": []})
    # A region on the axes never reaches the compiler at all, so it is checked
    # against the scan settings it would be run with: a 2 s pixel dwell is a
    # refusal before the reference image, not a crash between two exposures —
    # and in the operator's own units, the same sentence the dock warns with
    # (``ShapeParams.scan_settings``).
    with pytest.raises(
        RecipeError, match=r"shape 1: pixel dwell 2 s exceeds the scan limit 1 s"
    ):
        engine.run(
            BeamPattern(),
            {
                **params,
                "shapes": [
                    {
                        "kind": "region",
                        "vertices": [[0.05, 0.05], [0.35, 0.35]],
                        "dwell_s": 2.0,
                        "pitch_m": 2e-8 / 64,
                    }
                ],
            },
        )


def test_beam_pattern_refuses_the_legacy_pattern_parameter(tmp_path: Path) -> None:
    """``pattern:`` was one shape before ``shapes:`` was a list.

    Ignoring the old name is the worst of the three options: the params
    validate, the run starts, and the beam parks at (0, 0) — the default
    shape nobody drew. It is refused, by name, before anything moves.
    """
    with pytest.raises(ValidationError, match="shapes"):
        BeamPattern.Params.model_validate(
            {
                "field_of_view_m": 2e-8,
                "pattern": {"kind": "points", "vertices": [[0.25, -0.25]], "dwell_s": 0.2},
            }
        )
    twin, _store, _bus, engine = _stack(tmp_path)
    with pytest.raises(RecipeError, match="shapes"):
        engine.run(
            BeamPattern(),
            {"size_px": 64, "field_of_view_m": 2e-8, "pattern": {"kind": "points"}},
        )
    assert twin.dose_ledger()["points"] == 0  # refused before any exposure


def test_beam_pattern_refuses_a_reference_whose_field_of_view_disagrees(tmp_path: Path) -> None:
    twin, store, _bus, engine = _stack(tmp_path)
    key = store.put_frames("single-haadf", twin.acquire_stem_frames(SETTINGS, ["HAADF"]))
    with pytest.raises(RecipeError, match="field of view"):
        engine.run(
            BeamPattern(),
            {"reference": {"key": key, "index": 0}, "field_of_view_m": 4e-8, "shapes": [_shape()]},
        )
    assert twin.dose_ledger()["points"] == 0  # refused before any exposure


def test_beam_pattern_runs_shapes_in_order_with_their_own_dwells(tmp_path: Path) -> None:
    twin, _store, _bus, engine = _stack(tmp_path)
    result = engine.run(
        BeamPattern(),
        {
            "size_px": 64,
            "field_of_view_m": 2e-8,
            "cycles": 2,
            "shapes": [
                {
                    "kind": "path",
                    "vertices": [[-0.3, 0.0], [0.3, 0.0]],
                    "pitch_m": 5e-10,
                    "dwell_s": 0.01,
                },
                _shape(dwell_s=0.05),
            ],
        },
    )
    assert result.succeeded
    assert result.summary["cycles"] == 2
    assert result.summary["shapes"] == 2 and result.summary["kind"] == "path, points"
    # 12 nm at 0.5 nm: 24 steps + the start, then the single point, twice over.
    assert result.summary["stops"] == 2 * (25 + 1)
    assert result.summary["exposed_s"] == pytest.approx(2 * (25 * 0.01 + 0.05))
    assert len(result.summary["witness_keys"]) == 2
    assert twin.dose_ledger()["points"] == 52
    # The pass list is one cycle and says so; the estimate is the whole run.
    assert result.summary["programme_cycles"] == 1
    assert len(result.summary["programme"]) == 2  # one pass of each shape
    assert result.summary["estimate"]["stops"] == 52
    assert result.summary["estimate"]["beam_s"] == pytest.approx(result.summary["exposed_s"])


def _fov_writes(seen: list[float]):
    """A step observer that records every field-of-view write the plan makes."""

    def observe(msg: Any, _reply: Any) -> None:
        if isinstance(msg, Set) and msg.axis.kind == "fov":
            seen.append(msg.value)

    return observe


def test_beam_pattern_scans_an_axis_aligned_region_in_place(tmp_path: Path) -> None:
    """A region on the frame axes is drawn by the scan generator, not by the driver.

    The whole point: the raster is shortened to the box (one
    ``ScanRegion``) while the field of view, the magnification and the pixel
    pitch stay exactly what they are — so the run never touches the optics
    it was authored on, and every pass comes back as a picture of the damage
    so far, appended to one series.
    """
    twin, store, _bus, engine = _stack(tmp_path, dose_from_imaging=True)
    fov_writes: list[float] = []
    result = engine.run(
        BeamPattern(),
        {
            "size_px": 64,
            "field_of_view_m": 2e-8,
            "shapes": [
                {
                    "kind": "region",
                    "vertices": [[0.05, 0.05], [0.35, 0.35]],
                    "passes": 5,
                    "dwell_s": 1e-4,
                    "pitch_m": 2e-8 / 64,  # a 64 px raster: the box is 19 px of it
                }
            ],
        },
        observe_step=_fov_writes(fov_writes),
    )
    assert result.succeeded
    summary = result.summary
    # Five passes, one series, and the frames are the crop the box asks for.
    assert len(summary["region_keys"]) == 1
    frames = store.get_frames(summary["region_keys"][0])
    assert len(frames) == 5
    assert all(frame.data.shape == (19, 19) for frame in frames)
    assert twin.dose_ledger() == {"points": 0, "scans": 1 + 5 + 1}  # reference, passes, witness
    assert summary["stops"] == 0  # the generator makes them, not the driver
    assert summary["exposed_s"] == pytest.approx(5 * 19 * 19 * 1e-4)
    # The only field-of-view write in the whole run is the reference's own.
    assert fov_writes == [2e-8]
    assert frames[0].metadata.field_of_view_m == pytest.approx(2e-8)
    # The programme is five scan passes of the one shape, over one cycle.
    assert summary["programme_cycles"] == 1
    assert [
        (e["shape"], e["kind"], e["mode"], e["index"], e["total"]) for e in summary["programme"]
    ] == [(1, "region", "scan", index, 5) for index in range(1, 6)]
    assert all(e["seconds"] == pytest.approx(19 * 19 * 1e-4) for e in summary["programme"])
    # The archived estimate is what the run asked of the beam, and nothing
    # else. A plan holds no microscope handle, so a wall clock in it would be
    # priced at zero overheads whatever the backend was — true on the twin and
    # a silent understatement in a column's audit record.
    assert set(summary["estimate"]) == {"stops", "pixels_scanned", "beam_s"}
    assert summary["estimate"]["pixels_scanned"] == 5 * 19 * 19
    assert summary["estimate"]["stops"] == 0
    assert summary["estimate"]["beam_s"] == pytest.approx(5 * 19 * 19 * 1e-4)
    # The witness thinned inside the box (rows/cols 35..53 of 64) and nowhere else.
    reference = store.get_frames(summary["reference_key"])[0].data.astype(float)
    witness = store.get_frames(summary["witness_keys"][0])[0].data.astype(float)
    assert _mean_around(witness, 44, 44) < 0.9 * _mean_around(reference, 44, 44)
    assert _mean_around(witness, 16, 16) == pytest.approx(_mean_around(reference, 16, 16), rel=0.06)


def test_beam_pattern_parks_over_a_region_turned_off_the_frame_axes(tmp_path: Path) -> None:
    """No scan generator draws a turned box, so the driver walks its grid.

    Same shape, same dwell, same pitch — only the angle differs from the
    test above, and the run changes mechanism without the operator saying so.
    """
    twin, _store, _bus, engine = _stack(tmp_path)
    shape = ShapeParams(
        kind="region",
        vertices=((-0.15, -0.15), (0.15, 0.15)),
        angle_rad=0.3,
        pitch_m=5e-10,
        dwell_s=1e-3,
        passes=2,
    )
    pixels = shape.region_geometry(FRAME).pixel_count
    assert pixels > 100  # a real grid, not a degenerate one
    result = engine.run(
        BeamPattern(),
        {"size_px": 64, "field_of_view_m": 2e-8, "shapes": [shape.model_dump()]},
    )
    assert result.succeeded
    summary = result.summary
    assert summary["region_keys"] == []  # nothing was scanned in place
    assert summary["stops"] == pixels * 2
    assert twin.dose_ledger()["points"] == pixels * 2
    assert twin.dose_ledger()["scans"] == 0  # imaging dose is off by default
    assert summary["exposed_s"] == pytest.approx(pixels * 2 * 1e-3)
    assert [entry["mode"] for entry in summary["programme"]] == ["parks", "parks"]
    assert summary["estimate"]["stops"] == pixels * 2
    assert summary["estimate"]["pixels_scanned"] == 0


def test_beam_pattern_interleaved_gives_every_shape_one_pass_in_turn(tmp_path: Path) -> None:
    """``schedule`` decides the order of the passes, and says so in the trace."""
    twin, _store, _bus, engine = _stack(tmp_path)
    shapes = [
        {"kind": "points", "vertices": [[0.2, 0.2]], "dwell_s": 0.01, "passes": 3},
        {"kind": "points", "vertices": [[-0.2, -0.2]], "dwell_s": 0.01, "passes": 3},
    ]
    labels: list[str] = []

    def observe(msg: Any, _reply: Any) -> None:
        if isinstance(msg, Mark) and msg.label.startswith("expose"):
            labels.append(msg.label)

    base = {"size_px": 64, "field_of_view_m": 2e-8, "shapes": shapes}
    result = engine.run(
        BeamPattern(), {**base, "schedule": "interleaved"}, observe_step=observe
    )
    assert result.succeeded
    assert labels == [
        "expose points 1/2 pass 1/3",
        "expose points 2/2 pass 1/3",
        "expose points 1/2 pass 2/3",
        "expose points 2/2 pass 2/3",
        "expose points 1/2 pass 3/3",
        "expose points 2/2 pass 3/3",
    ]
    assert [entry["shape"] for entry in result.summary["programme"]] == [1, 2, 1, 2, 1, 2]
    assert result.summary["schedule"] == "interleaved"
    assert result.summary["stops"] == 6
    # Beam time only, over the whole run; the pass list above is one cycle.
    estimate = result.summary["estimate"]
    assert estimate["beam_s"] == pytest.approx(6 * 0.01)
    assert "wall_s_column" not in estimate and "wall_s_twin" not in estimate
    assert result.summary["programme_cycles"] == 1

    labels.clear()
    sequential = engine.run(BeamPattern(), base, observe_step=observe)
    assert sequential.succeeded
    assert [entry["shape"] for entry in sequential.summary["programme"]] == [1, 1, 1, 2, 2, 2]
    assert [label.split()[1:3] for label in labels] == [["points", "1/2"]] * 3 + [
        ["points", "2/2"]
    ] * 3
    assert twin.dose_ledger()["points"] == 12


def test_beam_pattern_refuses_a_region_too_dense_to_park_over(tmp_path: Path) -> None:
    """A shape the programme would drop refuses the run, rather than shrink it.

    ``compile_programme`` skips what it cannot build and logs it — right for
    a console preview of a half-drawn record, wrong for a run, which would
    otherwise expose the *other* shapes and report success on a job the
    operator never asked for.
    """
    twin, _store, _bus, engine = _stack(tmp_path)
    # The bad shape is the SECOND one on purpose: refusing it where the loop
    # reaches it would already have parked the first shape's probe.
    with pytest.raises(RecipeError, match="shape 2: region too dense"):
        engine.run(
            BeamPattern(),
            {
                "size_px": 64,
                "field_of_view_m": 2e-8,
                "shapes": [
                    _shape(),
                    {
                        "kind": "region",
                        "vertices": [[-0.25, -0.25], [0.25, 0.25]],
                        "angle_rad": 0.3,
                        "pitch_m": 1e-11,
                        "dwell_s": 1e-4,
                    },
                ],
            },
        )
    assert twin.dose_ledger()["points"] == 0  # refused before any exposure


def test_beam_pattern_refuses_a_region_turned_off_the_reference_frame(tmp_path: Path) -> None:
    """A quarter turn can carry an off-centre box past the frame's edge.

    The box is then not a sub-rectangle of the raster at all. Sliding it back
    onto the field would scan a patch nobody drew — the overlay would go on
    showing the true box — so it is refused by number, before the reference
    image, and the run exposes nothing.
    """
    twin, _store, _bus, engine = _stack(tmp_path)
    with pytest.raises(RecipeError, match="shape 2: region turned off the reference frame"):
        engine.run(
            BeamPattern(),
            {
                "size_px": 64,
                "field_of_view_m": 2e-8,
                "shapes": [
                    _shape(),
                    {
                        "kind": "region",
                        "vertices": [[0.2, -0.3], [0.5, 0.3]],
                        "angle_rad": np.pi / 2,
                        "pitch_m": 2e-10,
                        "dwell_s": 1e-5,
                    },
                ],
            },
        )
    assert twin.dose_ledger()["points"] == 0

    # Centred, the same quarter turn runs: the sides swap and the scan
    # generator draws the box in place.
    result = engine.run(
        BeamPattern(),
        {
            "size_px": 64,
            "field_of_view_m": 2e-8,
            "shapes": [
                {
                    "kind": "region",
                    "vertices": [[-0.15, -0.3], [0.15, 0.3]],
                    "angle_rad": np.pi / 2,
                    "pitch_m": 2e-10,
                    "dwell_s": 1e-5,
                }
            ],
        },
    )
    assert result.succeeded
    (entry,) = result.summary["programme"]
    assert (entry["mode"], entry["shape"]) == ("scan", 1)


def test_beam_pattern_budget_is_the_tighter_of_shapes_and_cap() -> None:
    recipe = BeamPattern()
    params = BeamPattern.Params(
        field_of_view_m=2e-8,
        shapes=[ShapeParams(kind="points", vertices=((0.0, 0.0), (0.1, 0.0)), dwell_s=0.5)],
    )
    assert recipe.exposure_budget_s(params) == pytest.approx(1.0)
    capped = params.model_copy(update={"max_exposure_s": 0.3})
    assert recipe.exposure_budget_s(capped) == pytest.approx(0.3)
    assert recipe.acquisition_budget(params) == 2  # reference + witness
    stored = BeamPattern.Params.model_validate(
        {**params.model_dump(), "reference": {"key": "k", "index": 0}}
    )
    assert recipe.acquisition_budget(stored) == 1  # the witness alone
    # A region on the axes parks nothing, so it spends no exposure budget at
    # all — and costs one acquisition per pass per cycle instead.
    scanned = BeamPattern.Params(
        field_of_view_m=2e-8,
        cycles=2,
        shapes=[
            ShapeParams(
                kind="region",
                vertices=((0.05, 0.05), (0.35, 0.35)),
                pitch_m=2e-8 / 64,
                dwell_s=1e-4,
                passes=3,
            )
        ],
    )
    assert recipe.exposure_budget_s(scanned) == pytest.approx(scanned.max_exposure_s)
    assert recipe.acquisition_budget(scanned) == 1 + 2 + 2 * 3
    # Turned off the axes the same box parks over every pixel, and every one
    # of them is metered.
    turned = scanned.model_copy(update={"shapes": [scanned.shapes[0].model_copy(
        update={"angle_rad": 0.3, "pitch_m": 5e-10}
    )]})
    pixels = turned.shapes[0].region_geometry(FRAME).pixel_count
    assert recipe.exposure_budget_s(turned) == pytest.approx(pixels * 1e-4 * 3 * 2)
    assert recipe.acquisition_budget(turned) == 1 + 2  # reference + two witnesses


# -- band 5: the AutoScript adapter, gated -----------------------------------------


class _FakeBlanker:
    def __init__(self) -> None:
        self.is_beam_blanked = False

    def blank(self) -> None:
        self.is_beam_blanked = True

    def unblank(self) -> None:
        self.is_beam_blanked = False


class _FakeClient:
    def __init__(self) -> None:
        self.optics = SimpleNamespace(
            optical_mode="Stem",
            scan_field_of_view=2e-8,
            scan_rotation=0.0,
            focusing=SimpleNamespace(
                tem=SimpleNamespace(defocus=0.0),
                stem=SimpleNamespace(
                    intensity=SimpleNamespace(defocus=0.0), objective=SimpleNamespace(defocus=0.0)
                ),
            ),
            blanker=_FakeBlanker(),
            deflectors=SimpleNamespace(beam_shift=SimpleNamespace(x=1e-9, y=-1e-9)),
        )
        self.shift_writes: list[tuple[float, float]] = []
        self.specimen = SimpleNamespace(
            stage=SimpleNamespace(
                position=SimpleNamespace(x=0.0, y=0.0, z=0.0, a=0.0, b=None),
                absolute_move=lambda _pos: None,
            )
        )
        self.detectors = SimpleNamespace(scanning_detectors=["HAADF"])
        self.acquisition = SimpleNamespace(
            continuous_stem_acquisitions=[],
            acquire_stem_images=lambda dets, size, dwell: [
                SimpleNamespace(
                    data=np.zeros((size, size), dtype=np.uint16),
                    metadata=SimpleNamespace(binary_result=SimpleNamespace()),
                )
                for _ in dets
            ],
        )
        self.service = SimpleNamespace(system=SimpleNamespace(name="sim", serial_number="1"))

        deflectors = self.optics.deflectors
        writes = self.shift_writes

        class _Deflectors:
            @property
            def beam_shift(self) -> Any:
                return deflectors.beam_shift

            @beam_shift.setter
            def beam_shift(self, point: Any) -> None:
                writes.append((float(point.x), float(point.y)))
                deflectors.beam_shift = SimpleNamespace(x=float(point.x), y=float(point.y))

        self.optics.deflectors = _Deflectors()

    def disconnect(self) -> None:
        pass


def _autoscript(**cfg: Any) -> tuple[AutoScriptMicroscope, _FakeClient]:
    fake = _FakeClient()
    scope = AutoScriptMicroscope(
        AutoScriptBackendConfig(host="fake", **cfg), client_factory=lambda: fake
    )
    return scope, fake


def test_autoscript_refuses_beam_control_until_the_site_switches_it_on() -> None:
    scope, fake = _autoscript()
    with pytest.raises(NotSupportedError, match="set beam_control: beam_shift"):
        scope.park_beam(BeamShift(), dwell_s=0.0)
    with pytest.raises(NotSupportedError):
        scope.set_beam_shift(BeamShift())
    with pytest.raises(NotSupportedError):
        scope.get_beam_shift()
    assert fake.shift_writes == []
    assert scope.snapshot().beam_shift is None
    frame = scope.acquire_stem_frames(SETTINGS, ["HAADF"])[0]
    assert frame.metadata.beam_shift is None  # never read, so never claimed


def test_autoscript_park_writes_the_deflector_and_unpark_puts_it_back() -> None:
    scope, fake = _autoscript(beam_control="beam_shift")
    assert scope.get_beam_shift() == BeamShift(x=1e-9, y=-1e-9)
    scope.park_beam(BeamShift(x=3e-9, y=2e-9), dwell_s=0.0)
    scope.park_beam(BeamShift(x=4e-9, y=2e-9), dwell_s=0.0)
    assert scope.is_beam_parked()
    with pytest.raises(AdapterError, match="parked"):
        scope.acquire_stem_frames(SETTINGS, ["HAADF"])
    scope.unpark_beam()
    assert fake.shift_writes == [(3e-9, 2e-9), (4e-9, 2e-9), (1e-9, -1e-9)]
    assert not scope.is_beam_parked()
    frame = scope.acquire_stem_frames(SETTINGS, ["HAADF"])[0]
    assert frame.metadata.beam_shift == BeamShift(x=1e-9, y=-1e-9)


def test_autoscript_refuses_a_park_while_the_scan_generator_is_held() -> None:
    scope, fake = _autoscript(beam_control="beam_shift")
    fake.acquisition.continuous_stem_acquisitions = [SimpleNamespace(state="Running")]
    with pytest.raises(AdapterError, match="scan generator"):
        scope.park_beam(BeamShift(), dwell_s=0.0)
    assert fake.shift_writes == []


def test_autoscript_refuses_a_shift_beyond_the_configured_reach() -> None:
    scope, fake = _autoscript(beam_control="beam_shift", beam_shift_max_m=2e-9)
    with pytest.raises(SafetyError, match="beam_shift_max_m"):
        scope.set_beam_shift(BeamShift(x=3e-9, y=0.0))
    assert fake.shift_writes == []


def test_autoscript_snapshot_restore_covers_the_shift_when_enabled() -> None:
    scope, fake = _autoscript(beam_control="beam_shift")
    snap = scope.snapshot()
    assert snap.beam_shift == BeamShift(x=1e-9, y=-1e-9)
    scope.set_beam_shift(BeamShift(x=5e-9, y=5e-9))
    scope.restore(snap)
    assert fake.shift_writes[-1] == (1e-9, -1e-9)
    assert scope.get_beam_shift() == BeamShift(x=1e-9, y=-1e-9)


def test_hybrid_mirrors_the_park_into_the_twins_dose_ledger() -> None:
    inner = _twin()
    twin = TwinMicroscope(TwinBackendConfig(seed=3, sample="au_holey"))
    hybrid = HybridTwinMicroscope(HybridBackendConfig(host="fake"), inner=inner, twin=twin)
    hybrid.set_beam_shift(BeamShift(x=1e-9, y=0.0))
    hybrid.park_beam(BeamShift(x=2e-9, y=0.0), dwell_s=0.05)
    assert hybrid.is_beam_parked() and twin.is_beam_parked()
    hybrid.unpark_beam()
    assert twin.dose_ledger()["points"] == 1
    assert inner.get_beam_shift() == twin.get_beam_shift() == BeamShift(x=1e-9, y=0.0)


def test_hybrid_routes_the_beam_shift_controls_inner_first_and_mirrors() -> None:
    inner = _twin()
    twin = TwinMicroscope(TwinBackendConfig(seed=3, sample="au_holey"))
    hybrid = HybridTwinMicroscope(HybridBackendConfig(host="fake"), inner=inner, twin=twin)
    # The string pair is the typed seam, not a corrector control: it does not
    # take the corrector's twin-only route.
    hybrid.set_control_value("beam_shift.x", 1e-9)
    assert hybrid.get_control_value("beam_shift.x") == pytest.approx(1e-9)
    assert inner.get_beam_shift() == twin.get_beam_shift() == BeamShift(x=1e-9, y=0.0)
    with pytest.raises(SafetyError, match="reach"):
        hybrid.set_control_value("beam_shift.y", 1e-5)  # the inner column refuses first
    assert twin.get_beam_shift() == BeamShift(x=1e-9, y=0.0)


def test_stash_of_a_shifted_frame_survives_the_store_round_trip(tmp_path: Path) -> None:
    twin, store, _bus, _ = _stack(tmp_path)
    twin.set_beam_shift(BeamShift(x=2e-9, y=-1e-9))
    key = store.put_frames("shifted", twin.acquire_stem_frames(SETTINGS, ["HAADF"]))
    assert store.get_frames(key)[0].metadata.beam_shift == BeamShift(x=2e-9, y=-1e-9)


def test_acquire_and_stash_messages_still_carry_no_arrays_in_the_audit() -> None:
    park = Park(shift=BeamShift(x=1e-9, y=2e-9), dwell_s=0.1)
    assert park.audit() == {
        "kind": "Park",
        "x_m": 1e-9,
        "y_m": 2e-9,
        "dwell_s": 0.1,
        "relative": True,
    }
    assert Acquire(settings=SETTINGS, detectors=("HAADF",)).audit()["kind"] == "Acquire"
    assert Stash(prefix="p", frames=[]).audit()["frames"] == 0
