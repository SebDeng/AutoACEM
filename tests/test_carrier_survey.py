"""The lamella survey's first rung: half-grid world, frame classes, edge search.

The mission constraint these tests encode: the STEM FOV ceiling is ~22.4 µm
while the carrier is millimetres, so the survey navigates by
classifying single small frames instead of mapping. The twin's half-grid world
follows the PELCO FIB lift-out geometry (posts 60 x 190 µm, dot labels,
support ridge) so every rung is testable at true scale before the column.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.adapters.twin_samples import HalfGridSample
from autoacem.analysis import (
    CarrierLevels,
    FrameClass,
    FrameObservation,
    PendingSurveyFrame,
    classify_frame,
    estimate_levels,
    finalise_survey_evidence,
)
from autoacem.config import TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.errors import AdapterError, RecipeError
from autoacem.events import EventBus
from autoacem.instrument.types import Frame, ScanSettings, StagePosition
from autoacem.plans import PlanDriver, Stopped
from autoacem.recipes import FindCarrierEdge
from autoacem.recipes.engine import Engine, RecipeContext
from autoacem.sim.edge_search import Scenario, TrialTermination, run_rung, run_trial
from autoacem.survey_contract import SurveyContract

_UM = 1e-6
_CONTRACT = SurveyContract.for_testing(radius_m=990 * _UM)
_ENGINE_CONTRACT = SurveyContract.for_testing(radius_m=2e-3)


def _edge_recipe_stack(
    root: Path,
) -> tuple[TwinMicroscope, DataStore, RecipeContext, PlanDriver, StagePosition]:
    """Build the real archive-backed plan boundary used by focused R1 tests."""
    twin = TwinMicroscope(TwinBackendConfig(seed=5, sample="half_grid", lamella_count=2))
    store = DataStore(root)
    context = RecipeContext(
        microscope=twin,
        datastore=store,
        events=EventBus(),
        data_keys=[],
        recipe_name=FindCarrierEdge.name,
    )
    driver = PlanDriver(
        context,
        survey_contract=_ENGINE_CONTRACT,
        acquisition_budget=60,
    )
    origin = StagePosition(x=-450 * _UM, y=350 * _UM)
    twin.set_field_of_view(22.4 * _UM)
    twin.move_stage(origin)
    return twin, store, context, driver, origin


def _retention_params() -> FindCarrierEdge.Params:
    """Use the established flat-edge fixture with enough budget to converge."""
    return FindCarrierEdge.Params(
        pattern="spiral",
        step_m=150 * _UM,
        max_frames=60,
        max_bisect=12,
        size_px=64,
    )


def _vacuum_observations(count: int) -> tuple[FrameObservation, ...]:
    """Supply valid terminal records while testing archival identity, not classification."""
    observation = FrameObservation(
        klass=FrameClass.VACUUM,
        vacuum_fraction=1.0,
        bulk_fraction=0.0,
        thin_fraction=0.0,
        mean=0.0,
    )
    return (observation,) * count


def _json_leaves(value: object) -> tuple[object, ...]:
    """Return public-summary leaves without accepting opaque container objects."""
    if isinstance(value, dict):
        return tuple(leaf for item in value.values() for leaf in _json_leaves(item))
    if isinstance(value, list | tuple):
        return tuple(leaf for item in value for leaf in _json_leaves(item))
    return (value,)


def _value_at(sample: HalfGridSample, x_m: float, y_m: float) -> float:
    return float(sample.render(np.array([x_m]), np.array([y_m]))[0, 0])


# -- half-grid world -----------------------------------------------------------


def test_half_grid_geometry_matches_the_vendor_description() -> None:
    sample = HalfGridSample(seed=5, lamella_count=2)
    posts = sample.post_sites
    assert len(posts) == 4
    assert [dots for _, dots in posts] == [1, 2, 3, 4]

    # Deep metal below the flat edge; vacuum above it between posts.
    assert _value_at(sample, 0.0, -300 * _UM) >= 0.8
    assert _value_at(sample, 0.0, +50 * _UM) <= 0.05
    # A post is metal above the edge; past its ridge halo is vacuum again.
    post_x = posts[0][0]
    assert _value_at(sample, post_x, +100 * _UM) >= 0.8
    assert _value_at(sample, post_x + 60 * _UM, +100 * _UM) <= 0.05
    # Post 0 carries exactly one label dot beneath the edge: darker than bulk,
    # brighter than vacuum.
    dot = _value_at(sample, post_x, -40 * _UM)
    assert 0.3 <= dot <= 0.58
    # A lamella window is thin: between vacuum and bulk.
    lx, ly = sample.lamella_sites[0]
    assert 0.2 <= _value_at(sample, lx, ly) <= 0.55


def test_half_grid_world_is_deterministic_in_the_seed() -> None:
    xs = np.linspace(-1.2e-3, 1.2e-3, 257)
    ys = np.linspace(-0.4e-3, 0.4e-3, 129)
    a = HalfGridSample(seed=7, lamella_count=3).render(xs, ys)
    b = HalfGridSample(seed=7, lamella_count=3).render(xs, ys)
    assert np.array_equal(a, b)
    assert HalfGridSample(seed=7, lamella_count=3).lamella_sites == (
        HalfGridSample(seed=7, lamella_count=3).lamella_sites
    )


# -- frame classification --------------------------------------------------------


def test_estimate_levels_locks_on_signal_not_on_noise() -> None:
    rng = np.random.default_rng(1)
    vacuum = rng.normal(5.0, 1.0, (64, 64))
    vacuum_again = rng.normal(5.0, 1.0, (64, 64))
    metal = rng.normal(100.0, 1.0, (64, 64))
    assert estimate_levels([]) is None
    assert estimate_levels([vacuum]) is None  # one population
    assert estimate_levels([vacuum, vacuum_again]) is None  # noise is not contrast
    levels = estimate_levels([vacuum, metal])
    assert levels is not None
    assert levels.vacuum == pytest.approx(5.0, abs=3.0)
    assert levels.bulk == pytest.approx(100.0, abs=3.0)


def test_estimate_levels_handles_faint_and_negated_signals() -> None:
    """The real BF-S search had a genuine edge at ~5% contrast, and dark-metal
    searches negate their frames — faint and negative must both lock."""
    rng = np.random.default_rng(2)
    faint_vacuum = rng.normal(-6050.0, 20.0, (64, 64))  # negated, low contrast
    faint_metal = rng.normal(-5750.0, 20.0, (64, 64))
    levels = estimate_levels([faint_vacuum, faint_metal])
    assert levels is not None
    assert levels.vacuum < levels.bulk < 0

    # A single boundary frame carries both populations by itself... but its
    # own structure inflates the noise estimate, so it needs a second, quieter
    # frame to vouch for the noise floor.
    boundary = np.concatenate([faint_vacuum[:32], faint_metal[:32]])
    assert estimate_levels([boundary, faint_vacuum]) is not None


def _mean_at(twin: TwinMicroscope, detector: str, x_m: float, y_m: float) -> float:
    twin.move_stage(StagePosition(x=x_m, y=y_m))
    settings = ScanSettings(size_px=64, dwell_time_s=1e-6)
    return float(np.asarray(twin.acquire_stem_frames(settings, [detector])[0].data).mean())


def test_twin_reproduces_the_measured_per_detector_carrier_contrast() -> None:
    """The three detectors differ by how much contrast they carry, not by a sign.

    The twin has to reproduce the *difficulty*, not just the polarity: modelling BF-S as
    a full-contrast inversion would make the search look easy in exactly the
    regime where it is hard.
    """
    twin = TwinMicroscope(TwinBackendConfig(seed=5, sample="half_grid", lamella_count=0))
    try:
        twin.set_field_of_view(22.4e-6)
        metal = (0.0, -400 * _UM)
        vacuum = (0.0, +600 * _UM)

        # DF-S: the edge finder — vacuum bright, grid dark, about 4:1.
        df_metal = _mean_at(twin, "DF-S", *metal)
        df_vacuum = _mean_at(twin, "DF-S", *vacuum)
        assert 3.0 <= df_vacuum / df_metal <= 5.0

        # BF-S: real signal, but only a few percent of it.
        bf_metal = _mean_at(twin, "BF-S", *metal)
        bf_vacuum = _mean_at(twin, "BF-S", *vacuum)
        bf_contrast = (bf_vacuum - bf_metal) / bf_vacuum
        assert 0.02 <= bf_contrast <= 0.08

        # HAADF: 25 µm of Cu transmits nothing, so bulk is as dark as vacuum
        # and the grid cannot be told from the hole. Thin material still glows,
        # which is why HAADF stays right for lamella windows.
        haadf_metal = _mean_at(twin, "HAADF", *metal)
        haadf_vacuum = _mean_at(twin, "HAADF", *vacuum)
        assert abs(haadf_metal - haadf_vacuum) < 0.25 * df_vacuum
        sample = HalfGridSample(seed=5, lamella_count=2)
        twin_thin = TwinMicroscope(TwinBackendConfig(seed=5, sample="half_grid", lamella_count=2))
        try:
            twin_thin.set_field_of_view(6e-6)
            lx, ly = sample.lamella_sites[0]
            assert _mean_at(twin_thin, "HAADF", lx, ly) > 5.0 * haadf_metal
        finally:
            twin_thin.close()
    finally:
        twin.close()


def test_idealized_carrier_response_stays_available_for_replay() -> None:
    """The pre-measurement shared inversion is still reachable by config."""
    twin = TwinMicroscope(
        TwinBackendConfig(seed=5, sample="half_grid", lamella_count=0, carrier_response="idealized")
    )
    try:
        twin.set_field_of_view(22.4e-6)
        # Under the old model every inverted detector carried full contrast.
        assert _mean_at(twin, "BF-S", 0.0, -400 * _UM) < 0.2 * _mean_at(
            twin, "BF-S", 0.0, 600 * _UM
        )
    finally:
        twin.close()


def test_classify_frame_separates_the_four_classes() -> None:
    levels = CarrierLevels(vacuum=0.0, bulk=100.0)
    assert classify_frame(np.zeros((64, 64)), levels).klass is FrameClass.VACUUM
    assert classify_frame(np.full((64, 64), 100.0), levels).klass is FrameClass.BULK
    assert classify_frame(np.full((64, 64), 35.0), levels).klass is FrameClass.THIN

    half = np.zeros((64, 64))
    half[:, :32] = 100.0  # metal on the left
    observation = classify_frame(half, levels)
    assert observation.klass is FrameClass.EDGE
    assert observation.metal_direction is not None
    dx, dy = observation.metal_direction
    assert dx < -0.9
    assert abs(dy) < 0.2


def test_classify_frame_on_twin_rendered_half_grid() -> None:
    twin = TwinMicroscope(TwinBackendConfig(seed=5, sample="half_grid", lamella_count=2))
    try:
        twin.set_field_of_view(22.4e-6)
        settings = ScanSettings(size_px=128, dwell_time_s=1e-6)

        def frame_at(x_m: float, y_m: float) -> np.ndarray:
            """A DF-S frame, negated the way the recipe's ``ingest`` does.

            DF-S is the measured edge finder and reads metal *dark*, so the
            search negates its frames to hand the classifier the bright-metal
            case it is written against. The test takes the same path.
            """
            twin.move_stage(StagePosition(x=x_m, y=y_m))
            return -np.asarray(twin.acquire_stem_frames(settings, ["DF-S"])[0].data, float)

        bulk = frame_at(0.0, -400 * _UM)
        vacuum = frame_at(0.0, +600 * _UM)
        edge = frame_at(-450 * _UM, 0.0)
        levels = estimate_levels([float(f.mean()) for f in (bulk, vacuum, edge)])
        assert levels is not None

        assert classify_frame(bulk, levels).klass is FrameClass.BULK
        assert classify_frame(vacuum, levels).klass is FrameClass.VACUUM
        observation = classify_frame(edge, levels)
        assert observation.klass is FrameClass.EDGE
        assert observation.metal_direction is not None
        # Metal lies below the flat edge (-y); rows follow +y on the twin.
        assert observation.metal_direction[1] < -0.8

        # A lamella window mostly fills a small frame: THIN.
        sample = HalfGridSample(seed=5, lamella_count=2)
        lx, ly = sample.lamella_sites[0]
        twin.set_field_of_view(6e-6)
        thin = frame_at(lx, ly)
        assert classify_frame(thin, levels).klass is FrameClass.THIN
    finally:
        twin.close()


# -- the edge-search recipe -------------------------------------------------------


def test_private_edge_plan_retains_exact_archived_frames_without_restoring_xy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dropping or copying an acquired frame would break replayable parent evidence."""
    twin, store, context, driver, origin = _edge_recipe_stack(tmp_path)
    acquired: list[Frame] = []
    acquire = twin.acquire_stem_frames

    def capture(settings: ScanSettings, detectors: list[str]) -> list[Frame]:
        frames = acquire(settings, detectors)
        acquired.extend(frames)
        return frames

    monkeypatch.setattr(twin, "acquire_stem_frames", capture)
    try:
        result = driver.drive(
            FindCarrierEdge()._plan_with_retained_frames(
                _retention_params(),
                restore_origin=False,
                direction_sigma_rad=0.25,
            )
        )
        stage_after = twin.get_stage()
    finally:
        twin.close()

    assert result.summary["edge_found"] is True
    anchor_stage = StagePosition(
        x=result.summary["anchor_x_m"],
        y=result.summary["anchor_y_m"],
        z=0.0,
        alpha=0.0,
        beta=0.0,
    )
    assert result.anchor_retained_index is not None
    assert (
        result.retained[result.anchor_retained_index].pending.frame.metadata.stage == anchor_stage
    )
    assert result.anchor_observation is not None
    assert result.anchor_observation.klass is FrameClass.EDGE
    assert len(result.retained) == result.summary["frames_used"] == len(acquired)
    assert all(item.pending.frame is acquired[index] for index, item in enumerate(result.retained))
    assert all(item.metal_appearance == "dark" for item in result.retained)
    assert all(item.direction_sigma_rad == pytest.approx(0.25) for item in result.retained)
    assert result.levels is not None

    records = finalise_survey_evidence(
        tuple(item.pending for item in result.retained),
        _vacuum_observations(len(result.retained)),
        recipe=FindCarrierEdge.name,
        direction_sigma_rad=tuple(item.direction_sigma_rad for item in result.retained),
    )
    assert len(context._data_keys) == 1
    series_key = context._data_keys[0]
    assert [(record.frame_ref.key, record.frame_ref.index) for record in records] == [
        (series_key, index) for index in range(len(records))
    ]
    assert store.describe_series(series_key).count == len(records)
    assert stage_after == result.retained[-1].pending.frame.metadata.stage
    assert stage_after != origin


def test_private_edge_plan_binds_direct_walk_edge_anchor(tmp_path: Path) -> None:
    """An EDGE classified during the walk is bound to that exact retained frame."""
    twin, _store, _context, driver, _origin = _edge_recipe_stack(tmp_path)
    params = FindCarrierEdge.Params(
        pattern="ray",
        step_m=50 * _UM,
        max_frames=60,
        max_bisect=12,
        size_px=64,
    )
    try:
        result = driver.drive(
            FindCarrierEdge()._plan_with_retained_frames(
                params,
                restore_origin=False,
            )
        )
    finally:
        twin.close()

    assert result.summary["edge_found"] is True
    assert result.summary["bisection_frames"] == 0
    anchor_stage = StagePosition(
        x=result.summary["anchor_x_m"],
        y=result.summary["anchor_y_m"],
        z=0.0,
        alpha=0.0,
        beta=0.0,
    )
    assert result.anchor_retained_index is not None
    assert (
        result.retained[result.anchor_retained_index].pending.frame.metadata.stage == anchor_stage
    )
    assert result.anchor_observation is not None
    assert result.anchor_observation.klass is FrameClass.EDGE


def test_private_edge_plan_leaves_anchor_unbound_for_no_edge_result(tmp_path: Path) -> None:
    """A budget-exhausted result must not hand off an arbitrary retained frame."""
    twin, _store, _context, driver, _origin = _edge_recipe_stack(tmp_path)
    params = FindCarrierEdge.Params(
        pattern="spiral",
        step_m=20 * _UM,
        max_frames=4,
        max_bisect=12,
        size_px=64,
    )
    try:
        result = driver.drive(
            FindCarrierEdge()._plan_with_retained_frames(
                params,
                restore_origin=False,
            )
        )
    finally:
        twin.close()

    assert result.summary["edge_found"] is False
    assert result.anchor_retained_index is None
    assert result.anchor_observation is None


def test_public_edge_plan_projects_the_same_json_safe_summary_and_restores_origin(
    tmp_path: Path,
) -> None:
    """Private raw evidence must never cross the existing recipe-result boundary."""
    private_twin, _store, _context, private_driver, _origin = _edge_recipe_stack(
        tmp_path / "private"
    )
    public_twin, _store, _context, public_driver, public_origin = _edge_recipe_stack(
        tmp_path / "public"
    )
    try:
        private = private_driver.drive(
            FindCarrierEdge()._plan_with_retained_frames(
                _retention_params(),
                restore_origin=True,
            )
        )
        public = public_driver.drive(FindCarrierEdge().plan(_retention_params()))
        public_stage_after = public_twin.get_stage()
    finally:
        private_twin.close()
        public_twin.close()

    private_wire = json.dumps(
        dict(private.summary),
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    public_wire = json.dumps(
        public,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    assert public_wire == private_wire
    assert all(
        leaf is None or isinstance(leaf, bool | int | float | str) for leaf in _json_leaves(public)
    )
    assert not any(
        isinstance(leaf, Frame | PendingSurveyFrame | np.ndarray) for leaf in _json_leaves(public)
    )
    assert public_stage_after.x == pytest.approx(public_origin.x)
    assert public_stage_after.y == pytest.approx(public_origin.y)


def test_stop_after_edge_acquire_stashes_the_frame_and_propagates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stop between Acquire and analysis must not orphan the completed scan."""
    twin, store, context, _driver, _origin = _edge_recipe_stack(tmp_path)
    stopped = threading.Event()
    acquire = twin.acquire_stem_frames

    def acquire_then_stop(settings: ScanSettings, detectors: list[str]) -> list[Frame]:
        frames = acquire(settings, detectors)
        stopped.set()
        return frames

    monkeypatch.setattr(twin, "acquire_stem_frames", acquire_then_stop)
    driver = PlanDriver(
        context,
        stop=stopped,
        survey_contract=_ENGINE_CONTRACT,
        acquisition_budget=60,
    )
    try:
        with pytest.raises(Stopped):
            driver.drive(
                FindCarrierEdge()._plan_with_retained_frames(
                    _retention_params(),
                    restore_origin=True,
                )
            )
    finally:
        twin.close()

    assert len(context._data_keys) == 1
    info = store.describe_series(context._data_keys[0])
    assert info.count == 1
    assert info.complete is False


def test_find_carrier_edge_anchors_the_flat_edge_from_vacuum(tmp_path: Path) -> None:
    twin = TwinMicroscope(TwinBackendConfig(seed=5, sample="half_grid", lamella_count=2))
    engine = Engine(twin, DataStore(tmp_path), EventBus(), survey_contract=_ENGINE_CONTRACT)
    twin.set_field_of_view(22.4e-6)
    parked = StagePosition(x=-450 * _UM, y=+350 * _UM)  # vacuum, between posts
    twin.move_stage(parked)

    # Pinned to the spiral on purpose: a dense square walk reaches the flat
    # edge before it reaches post height, so "the anchor is on the flat edge"
    # is a property of *this* pattern. The star patterns legitimately anchor
    # on a post flank instead — see the ground-truth test below, which is the
    # pattern-independent contract.
    result = engine.run(
        FindCarrierEdge(),
        {"step_m": 150e-6, "max_frames": 60, "size_px": 128, "pattern": "spiral"},
    )

    assert result.succeeded, result.error
    summary = result.summary
    assert summary["edge_found"] is True
    # The anchor sits on the flat edge. Which column the spiral first crosses
    # it in depends on ring walk order, so bound by the search extent, not by
    # the parked x.
    assert abs(summary["anchor_y_m"]) <= 25 * _UM
    assert abs(summary["anchor_x_m"] - (-450 * _UM)) <= 500 * _UM
    # Metal lies below the edge.
    assert summary["metal_dy"] is not None and summary["metal_dy"] < -0.3
    assert summary["frames_used"] <= 60
    assert summary["total_frames"] == summary["walk_frames"] + summary["bisection_frames"]
    assert summary["total_frames"] + summary["unused_frames"] == 60
    assert summary["termination"] != "budget_exhausted"
    assert summary["vacuum_level"] is not None
    assert summary["bulk_level"] > summary["vacuum_level"]
    # The engine's restore puts the stage back where the operator parked it.
    stage = twin.get_stage()
    assert stage.x == pytest.approx(parked.x, abs=1e-9)
    assert stage.y == pytest.approx(parked.y, abs=1e-9)
    twin.close()


def test_search_bisection_never_exceeds_total_frame_budget(tmp_path: Path) -> None:
    twin = TwinMicroscope(TwinBackendConfig(seed=5, sample="half_grid", lamella_count=2))
    engine = Engine(twin, DataStore(tmp_path), EventBus(), survey_contract=_ENGINE_CONTRACT)
    twin.set_field_of_view(22.4e-6)

    try:
        result = engine.run(
            FindCarrierEdge(),
            {"max_frames": 4, "max_bisect": 12, "step_m": 20e-6, "size_px": 64},
        )
    finally:
        twin.close()

    assert result.summary["termination"] == "budget_exhausted"
    assert result.summary["total_frames"] <= 4
    assert result.summary["walk_frames"] + result.summary["bisection_frames"] <= 4
    assert result.summary["unused_frames"] == 4 - result.summary["total_frames"]


def test_bracketed_search_exhausts_the_total_budget_during_bisection(
    tmp_path: Path,
) -> None:
    """A real bracket spends its final two stops in bisection, then returns data."""
    twin = TwinMicroscope(TwinBackendConfig(seed=5, sample="half_grid", lamella_count=2))
    engine = Engine(twin, DataStore(tmp_path), EventBus(), survey_contract=_ENGINE_CONTRACT)
    twin.set_field_of_view(22.4e-6)
    twin.move_stage(StagePosition(x=-450 * _UM, y=+350 * _UM))

    try:
        result = engine.run(
            FindCarrierEdge(),
            {
                "step_m": 150e-6,
                "max_frames": 40,
                "max_bisect": 2,
                "size_px": 128,
                "pattern": "spiral",
            },
        )
    finally:
        twin.close()

    assert result.succeeded is True
    assert result.summary["termination"] == "budget_exhausted"
    assert result.summary["walk_frames"] == 38
    assert result.summary["bisection_frames"] == 2
    assert result.summary["total_frames"] == 40
    assert result.summary["frames_used"] == 40
    assert result.summary["unused_frames"] == 0


def test_find_carrier_edge_fails_actionably_far_from_any_carrier(tmp_path: Path) -> None:
    # A stage with room to be parked absurdly far out, so this test is about
    # the search exhausting its budget and nothing else. A 1 mm stage refuses
    # the move on travel first, which is a different (and also correct)
    # message — see tests/test_stage_travel.py.
    twin = TwinMicroscope(
        TwinBackendConfig(seed=5, sample="half_grid", lamella_count=2, stage_travel_m=0.1)
    )
    far_contract = SurveyContract.for_testing(radius_m=0.1)
    engine = Engine(twin, DataStore(tmp_path), EventBus(), survey_contract=far_contract)
    twin.set_field_of_view(22.4e-6)
    # Park kilometers of FOVs away from the grid: nothing but vacuum in reach.
    twin.move_stage(StagePosition(x=50e-3, y=50e-3))

    with pytest.raises(RecipeError, match="park closer"):
        engine.run(FindCarrierEdge(), {"step_m": 100e-6, "max_frames": 30, "size_px": 64})
    twin.close()


# -- where a lamella actually sits ------------------------------------------------


def test_a_lamella_hangs_off_a_post_flank_never_its_tip() -> None:
    """The geometry the whole detection rung turns on.

    A lift-out is welded to a tooth's SIDE face, so a window sits on an
    ``x = const`` edge of a post and reaches outward into vacuum. Nothing is
    mounted on the ``y = const`` tip — a rung that tiles post tips images
    nothing at all.
    """
    sample = HalfGridSample(seed=5, lamella_count=4)
    boxes = sample.lamella_boxes
    assert len(boxes) == 4
    for (x0, y0, x1, y1), post_index in zip(boxes, sample.lamella_posts, strict=True):
        px0, _, px1, py1 = sample.post_boxes[post_index]
        # Wholly beside the post in x, on one flank or the other...
        assert x1 <= px0 or x0 >= px1, "the window overlaps the post's own footprint"
        # ...and strictly below the tip in y: nothing sits on the top face.
        assert y1 < py1, "a window must not sit on the post tip"
        assert y0 > 0.0, "a window hangs on the post, not below the flat edge"
        # It reaches into vacuum past the support ridge, or it would be hidden
        # under brighter metal and unreadable at any dose.
        assert (x1 - x0) > 10 * _UM


def test_the_window_is_the_brightest_thing_on_haadf_and_ambiguous_on_df_s() -> None:
    """Why the read is multi-field: contour on DF-S, confirmation on HAADF.

    HAADF sees vacuum and 25 µm of Cu as equally dark and only thin material
    as bright, so a window is the brightest thing in the frame. DF-S carries
    the silhouette but puts the window between vacuum and metal, where an
    edge-straddling frame also lands.
    """
    twin = TwinMicroscope(TwinBackendConfig(seed=5, sample="half_grid", lamella_count=2))
    try:
        twin.set_field_of_view(22.4e-6)
        sample = HalfGridSample(seed=5, lamella_count=2)
        lx, ly = sample.lamella_sites[0]
        post_index = sample.lamella_posts[0]
        px, _ = sample.post_sites[post_index]

        haadf_window = _mean_at(twin, "HAADF", lx, ly)
        haadf_metal = _mean_at(twin, "HAADF", px, 150 * _UM)
        haadf_vacuum = _mean_at(twin, "HAADF", lx, ly + 300 * _UM)
        assert haadf_window > 5 * max(haadf_metal, haadf_vacuum, 1.0)

        df_window = _mean_at(twin, "DF-S", lx, ly)
        df_metal = _mean_at(twin, "DF-S", px, 150 * _UM)
        df_vacuum = _mean_at(twin, "DF-S", lx, ly + 300 * _UM)
        # Real signal, but it sits between the two - not a standout.
        assert df_metal < df_window < df_vacuum
    finally:
        twin.close()


def test_the_edge_search_finds_the_boundary_and_no_lamella(tmp_path: Path) -> None:
    """The honest baseline the next rung has to beat.

    ``find_carrier_edge`` promises a point on the carrier boundary, and that
    is all it delivers: over the benchmark population it images a window in
    0% of runs, because a window hangs off a flank and the search has no
    reason to go there.
    """
    scenario = Scenario(seed=5, park_x_m=-450 * _UM, park_y_m=350 * _UM)
    outcome = run_trial(scenario, "ray_geometric", survey_contract=_CONTRACT)
    assert outcome.hit
    assert not outcome.reached_a_lamella


def test_cancelled_trial_stops_at_the_message_boundary_after_a_mark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stop delivered after Mark must precede that stop's Move or Acquire."""
    cancelled = threading.Event()
    observed_kinds: list[str] = []
    moves: list[StagePosition] = []
    original_move = TwinMicroscope.move_stage

    def record_move(self, position: StagePosition, *, relative: bool = False) -> None:
        moves.append(position)
        return original_move(self, position, relative=relative)

    def observe(event: dict[str, object]) -> None:
        observed_kinds.append(str(event["kind"]))
        if event["kind"] == "mark":
            cancelled.set()

    monkeypatch.setattr(TwinMicroscope, "move_stage", record_move)
    scenario = Scenario(seed=5, park_x_m=-450 * _UM, park_y_m=350 * _UM)

    with pytest.raises(RuntimeError, match="search cancelled"):
        run_trial(
            scenario,
            "ray_geometric",
            on_event=observe,
            cancelled=cancelled.is_set,
            survey_contract=_CONTRACT,
        )

    assert observed_kinds == ["mark"]
    assert moves == [scenario.park()]


def test_trial_rejects_an_initially_illegal_diagonal_before_motion() -> None:
    """Initial legality is decided against the contract's actual circle."""
    offset_contract = _CONTRACT.model_copy(
        update={
            "stage_envelope": _CONTRACT.stage_envelope.model_copy(update={"center_x_m": -200 * _UM})
        }
    )
    trial = run_trial(
        Scenario(seed=1, park_x_m=800 * _UM, park_y_m=300 * _UM),
        "ray_geometric",
        survey_contract=offset_contract,
    )

    assert trial.termination is TrialTermination.START_OUTSIDE_SURVEY_REGION
    assert trial.frames == 0
    assert trial.travel_m == 0.0
    assert trial.stops == ()


def test_trial_rejects_an_illegal_park_before_twin_motion() -> None:
    trial = run_trial(
        Scenario(seed=1, park_x_m=900 * _UM, park_y_m=600 * _UM),
        "ray_geometric",
        survey_contract=_CONTRACT,
    )

    assert trial.termination is TrialTermination.START_OUTSIDE_SURVEY_REGION
    assert trial.frames == 0
    assert trial.travel_m == 0.0
    assert trial.stops == ()


def test_failed_trial_retains_frames_and_travel_before_refusal() -> None:
    trial = run_trial(
        Scenario(seed=1, park_x_m=600 * _UM, park_y_m=300 * _UM),
        "ray_geometric",
        survey_contract=_CONTRACT,
    )

    assert trial.termination is TrialTermination.SURVEY_ENVELOPE_REFUSED
    assert trial.frames == len(trial.stops) == 5
    assert trial.travel_m > 1_000 * _UM


def test_trial_classifies_an_adapter_failure_without_losing_attempted_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_acquisition(*_args, **_kwargs):
        raise AdapterError("synthetic acquisition failure")

    monkeypatch.setattr(TwinMicroscope, "acquire_stem_frames", fail_acquisition)
    trial = run_trial(
        Scenario(seed=1, park_x_m=100 * _UM, park_y_m=100 * _UM),
        "ray_geometric",
        survey_contract=_CONTRACT,
    )

    assert trial.termination is TrialTermination.EXECUTION_ERROR
    assert trial.frames == 1
    assert trial.travel_m == 0.0
    assert trial.stops == ()


def test_bisection_limit_has_typed_budget_termination() -> None:
    trial = run_trial(
        Scenario(seed=5, park_x_m=-450 * _UM, park_y_m=350 * _UM),
        "ray",
        step_m=150 * _UM,
        max_frames=60,
        max_bisect=2,
        survey_contract=_ENGINE_CONTRACT,
    )

    assert not trial.edge_found
    assert trial.termination is TrialTermination.BUDGET_EXHAUSTED


def test_trial_and_rung_agree_on_known_reach_exhaustion() -> None:
    scenario = Scenario(seed=5, park_x_m=0.0, park_y_m=600 * _UM)
    params = FindCarrierEdge.Params(
        pattern="spiral",
        step_m=5.1 * _UM,
        max_frames=4,
        max_bisect=2,
    )

    trial = run_trial(
        scenario,
        params.pattern,
        step_m=params.step_m,
        max_frames=params.max_frames,
        max_bisect=params.max_bisect,
        survey_contract=_ENGINE_CONTRACT,
    )
    rung = run_rung(
        scenario,
        FindCarrierEdge(),
        params,
        survey_contract=_ENGINE_CONTRACT,
    )

    assert trial.termination is TrialTermination.BUDGET_EXHAUSTED
    assert rung.termination is trial.termination
    assert trial.frames == rung.frames
    assert not trial.edge_found
    assert not rung.succeeded


@pytest.mark.parametrize("entrypoint", ["trial", "rung"])
@pytest.mark.parametrize("setup_operation", ["field_of_view", "initial_park"])
def test_setup_adapter_error_is_a_typed_execution_outcome(
    monkeypatch: pytest.MonkeyPatch,
    entrypoint: str,
    setup_operation: str,
) -> None:
    def fail_setup(*_args, **_kwargs):
        raise AdapterError(f"synthetic {setup_operation} setup failure")

    method = "set_field_of_view" if setup_operation == "field_of_view" else "move_stage"
    monkeypatch.setattr(TwinMicroscope, method, fail_setup)
    scenario = Scenario(seed=1, park_x_m=0.0, park_y_m=100 * _UM)
    if entrypoint == "trial":
        outcome = run_trial(scenario, "ray_geometric", survey_contract=_CONTRACT)
    else:
        outcome = run_rung(
            scenario,
            FindCarrierEdge(),
            FindCarrierEdge.Params(),
            survey_contract=_CONTRACT,
        )

    assert outcome.termination is TrialTermination.EXECUTION_ERROR
    assert outcome.frames == 0
    assert outcome.travel_m == 0.0
