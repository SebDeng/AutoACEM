"""Carrier-frame-native R2 edge mapping on the digital twin only."""

from __future__ import annotations

import math
from collections.abc import Generator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from autoacem.adapters.twin import TwinMicroscope
from autoacem.adapters.twin_samples import HalfGridSample, grid_profile
from autoacem.analysis import (
    CarrierFrame,
    CarrierLevels,
    EdgeAnchor,
    ToothObservation,
    boundary_offset,
)
from autoacem.config import TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.errors import RecipeError
from autoacem.events import EventBus
from autoacem.instrument.types import StagePosition
from autoacem.plans import PlanDriver
from autoacem.plans.driver import AcquisitionBudgetExceeded
from autoacem.recipes import FindCarrierEdge, FindCarrierFrame, InspectFlanks, MapCarrierEdge
from autoacem.recipes.engine import Engine, RecipeContext
from autoacem.survey_contract import SurveyContract

_UM = 1e-6
_FOV_M = 22.4 * _UM
_BAND_M = 95 * _UM
_CONTRACT = SurveyContract.for_testing(radius_m=2e-3)


def _frame_params() -> dict[str, object]:
    edge = {
        "detector": "DF-S",
        "metal_appearance": "dark",
        "pattern": "spiral",
        "step_m": 75 * _UM,
        "max_frames": 60,
        "max_bisect": 12,
        "size_px": 64,
    }
    return {
        "first_edge": edge,
        "second_edge": edge,
        "baseline_m": 400 * _UM,
        "minimum_baseline_m": 300 * _UM,
        "total_frames": 120,
    }


def _synthetic_frame(*, origin: StagePosition, rotation_rad: float = 0.0) -> CarrierFrame:
    """A valid child result for mapper-plan safety tests without child motion."""
    tangent_x = math.cos(rotation_rad)
    tangent_y = math.sin(rotation_rad)
    outward_x = -tangent_y
    outward_y = tangent_x
    first = EdgeAnchor(
        position=origin,
        inward_x=-outward_x,
        inward_y=-outward_y,
        position_sigma_m=_FOV_M / 2.0,
        direction_sigma_rad=math.radians(1.0),
        direction_source="edge_frame",
        evidence_id="synthetic-frame:first",
    )
    second = first.model_copy(
        update={
            "position": StagePosition(
                x=float(origin.x) + 400 * _UM * tangent_x,
                y=float(origin.y) + 400 * _UM * tangent_y,
            ),
            "evidence_id": "synthetic-frame:second",
        }
    )
    return CarrierFrame.from_anchors(
        first,
        second,
        max_normal_disagreement_rad=math.radians(2.0),
        max_tangent_normal_error_rad=math.radians(2.0),
    )


def _patch_frame_child(monkeypatch: pytest.MonkeyPatch, frame: CarrierFrame) -> None:
    """Make MapCarrierEdge receive a typed frame without child scan/motion noise."""

    def synthetic_frame_plan(
        _self: FindCarrierFrame, _params: FindCarrierFrame.Params
    ) -> Generator[Any, Any, dict[str, Any]]:
        yield from ()
        return {
            "carrier_frame": frame.model_dump(mode="json"),
            "first_edge": {"evidence_id": frame.first_anchor.evidence_id},
            "second_edge": {"evidence_id": frame.second_anchor.evidence_id},
            "total_frames": 0,
        }

    monkeypatch.setattr(FindCarrierFrame, "plan", synthetic_frame_plan)


def _public_edge_basis(
    sample: HalfGridSample,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    first, second = sample.flat_edge_segment_m()
    midpoint = ((first[0] + second[0]) / 2.0, (first[1] + second[1]) / 2.0)
    tangent_x = second[0] - first[0]
    tangent_y = second[1] - first[1]
    length = math.hypot(tangent_x, tangent_y)
    tangent_x /= length
    tangent_y /= length
    outward_x, outward_y = -tangent_y, tangent_x
    post = sample.post_shapes[0]
    if (post.cx - midpoint[0]) * outward_x + (post.cy - midpoint[1]) * outward_y < 0.0:
        outward_x, outward_y = -outward_x, -outward_y
    return midpoint, (tangent_x, tangent_y), (outward_x, outward_y)


def _park_on_flat_edge(sample: HalfGridSample) -> StagePosition:
    midpoint, (tangent_x, tangent_y), _outward = _public_edge_basis(sample)
    return StagePosition(
        x=midpoint[0] - 200 * _UM * tangent_x,
        y=midpoint[1] - 200 * _UM * tangent_y,
    )


def _distance(first: StagePosition, second: StagePosition) -> float:
    return math.hypot(float(first.x) - float(second.x), float(first.y) - float(second.y))


def _run_measured_map(
    tmp_path: Path,
    *,
    contract: SurveyContract = _CONTRACT,
    overrides: dict[str, object] | None = None,
) -> tuple[object, HalfGridSample, DataStore, StagePosition, StagePosition]:
    config = TwinBackendConfig(
        seed=5,
        sample="half_grid",
        carrier="measured-10gm04",
        carrier_response="measured",
        lamella_count=0,
        stage_travel_m=2e-3,
    )
    twin = TwinMicroscope(config)
    sample = HalfGridSample(seed=5, lamella_count=0, profile=grid_profile("measured-10gm04"))
    store = DataStore(tmp_path)
    engine = Engine(twin, store, EventBus(), survey_contract=contract)
    twin.set_field_of_view(_FOV_M)
    park = _park_on_flat_edge(sample)
    twin.move_stage(park)
    params: dict[str, object] = {
        "frame": _frame_params(),
        "band_m": _BAND_M,
        "step_m": 50 * _UM,
        "span_m": 850 * _UM,
        "max_flank_bisect": 4,
        "max_frames": 120,
        "total_frames": 400,
    }
    if overrides:
        params.update(overrides)
    try:
        result = engine.run(MapCarrierEdge(), params)
        restored = twin.get_stage()
    finally:
        twin.close()
    return result, sample, store, park, restored


def test_axis_aligned_boundary_offset_remains_a_zero_rotation_regression() -> None:
    levels = CarrierLevels(vacuum=0.0, bulk=100.0)
    frame = np.zeros((64, 64))
    frame[:, 48:] = 100.0
    assert boundary_offset(frame, levels) == pytest.approx(0.246, abs=0.02)


def test_zero_rotation_map_returns_independent_two_dimensional_measured_widths(
    tmp_path: Path,
) -> None:
    result, sample, store, park, restored = _run_measured_map(tmp_path)

    assert result.succeeded
    summary = result.summary
    frame = CarrierFrame.model_validate(summary["carrier_frame"])
    teeth = [ToothObservation.model_validate(item) for item in summary["tooth_observations"]]
    midpoint, tangent, outward = _public_edge_basis(sample)
    assert frame.tangent_x * tangent[0] + frame.tangent_y * tangent[1] > math.cos(math.radians(10))
    assert frame.outward_x * outward[0] + frame.outward_y * outward[1] > math.cos(math.radians(10))
    assert frame.provisional is True
    assert len(teeth) == len(sample.post_shapes)
    assert all(not tooth.truncated for tooth in teeth)
    assert len({round(2.0 * width / _UM, 1) for width in sample.post_flank_offsets_m}) > 1
    assert "post_centers_m" not in summary
    assert "posts" not in summary
    assert "band_y_m" not in summary
    assert "anchor_x_m" not in summary

    expected = []
    for shape, flank_offset_m in zip(sample.post_shapes, sample.post_flank_offsets_m, strict=True):
        along_m = (shape.cx - midpoint[0]) * tangent[0] + (shape.cy - midpoint[1]) * tangent[1]
        centre = StagePosition(
            x=midpoint[0] + along_m * tangent[0] + _BAND_M * outward[0],
            y=midpoint[1] + along_m * tangent[1] + _BAND_M * outward[1],
        )
        expected.append((along_m, centre, flank_offset_m))
    expected.sort(key=lambda item: item[0])
    observed = sorted(
        teeth,
        key=lambda tooth: (
            (float(tooth.center.x) - midpoint[0]) * tangent[0]
            + (float(tooth.center.y) - midpoint[1]) * tangent[1]
        ),
    )
    for tooth, (_along_m, centre, flank_offset_m) in zip(observed, expected, strict=True):
        assert _distance(tooth.center, centre) == pytest.approx(0.0, abs=12 * _UM)
        assert tooth.width_m == pytest.approx(2.0 * flank_offset_m, abs=5 * _UM)
        assert _distance(tooth.left_flank.point, tooth.right_flank.point) == pytest.approx(
            2.0 * flank_offset_m, abs=5 * _UM
        )
        assert abs(
            tooth.left_flank.direction_x * frame.outward_x
            + tooth.left_flank.direction_y * frame.outward_y
        ) == pytest.approx(1.0, abs=1e-6)

    raw_widths = [item["width_m"] for item in summary["tooth_observations"]]
    assert sorted(raw_widths) == pytest.approx(sorted(tooth.width_m for tooth in teeth))
    assert summary["map_evidence"]
    assert {item["evidence_id"] for item in summary["map_evidence"]} == {
        f"edge-map:{index}" for index in range(1, summary["map_frames"] + 1)
    }
    assert set(summary["frame_evidence"]) == {"first_edge", "second_edge"}
    assert summary["frames_used"] == summary["frame_frames"] + summary["map_frames"]
    assert summary["frames_used"] <= summary["total_frame_budget"]
    assert restored.x == pytest.approx(park.x)
    assert restored.y == pytest.approx(park.y)
    frames = [frame_item for key in result.data_keys for frame_item in store.get_frames(key)]
    assert frames


def test_map_contract_clips_the_diagonal_carrier_band_before_any_move(tmp_path: Path) -> None:
    contract = SurveyContract.for_testing(radius_m=600 * _UM)
    result, _sample, store, _park, _restored = _run_measured_map(tmp_path, contract=contract)

    assert result.succeeded
    assert result.summary["span_clipped_by_contract"] is True
    frames = [frame_item for key in result.data_keys for frame_item in store.get_frames(key)]
    assert frames
    assert all(
        math.hypot(float(frame_item.metadata.stage.x), float(frame_item.metadata.stage.y))
        <= contract.stage_envelope.radius_m + 1e-12
        for frame_item in frames
    )


def test_map_fails_closed_when_the_band_has_no_tooth_support(tmp_path: Path) -> None:
    with pytest.raises(RecipeError, match="no tooth evidence"):
        _run_measured_map(tmp_path, overrides={"band_m": 350 * _UM})


def test_mapper_rejects_unreachable_normal_references_before_any_mapper_move(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A normal band outside the contract is a recipe error before a move intent."""
    frame = _synthetic_frame(origin=StagePosition(x=0.0, y=0.0))
    _patch_frame_child(monkeypatch, frame)
    twin = TwinMicroscope(TwinBackendConfig(seed=5, sample="half_grid", stage_travel_m=2e-3))
    twin.set_field_of_view(_FOV_M)
    parked = StagePosition(x=0.0, y=0.0)
    twin.move_stage(parked)
    driver = PlanDriver(
        RecipeContext(
            microscope=twin,
            datastore=DataStore(tmp_path),
            events=EventBus(),
            data_keys=[],
            recipe_name="map_carrier_edge",
        ),
        survey_contract=SurveyContract.for_testing(radius_m=50 * _UM),
        acquisition_budget=400,
    )

    try:
        with pytest.raises(RecipeError, match="outward normal reference is outside"):
            driver.drive(MapCarrierEdge().plan(MapCarrierEdge.Params(frame=_frame_params())))
        stage_after_failure = twin.get_stage()
    finally:
        twin.close()

    assert not [item for item in driver.trace if item["kind"] == "Move"]
    assert not [item for item in driver.trace if item["kind"] == "Acquire"]
    assert stage_after_failure.x == pytest.approx(parked.x)
    assert stage_after_failure.y == pytest.approx(parked.y)


def test_mapper_rejects_unfunded_sweep_before_spending_mapper_dose(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A legal child allocation cannot consume its flank reserve as sweep dose."""
    frame = _synthetic_frame(origin=StagePosition(x=-200 * _UM, y=-110 * _UM))
    _patch_frame_child(monkeypatch, frame)
    acquire_calls = 0
    original_acquire = TwinMicroscope.acquire_stem_frames

    def count_acquire(self: TwinMicroscope, *args: Any, **kwargs: Any) -> Any:
        nonlocal acquire_calls
        acquire_calls += 1
        return original_acquire(self, *args, **kwargs)

    monkeypatch.setattr(TwinMicroscope, "acquire_stem_frames", count_acquire)
    twin = TwinMicroscope(
        TwinBackendConfig(
            seed=5,
            sample="half_grid",
            carrier="measured-10gm04",
            carrier_response="measured",
            lamella_count=0,
            stage_travel_m=2e-3,
        )
    )
    twin.set_field_of_view(_FOV_M)
    twin.move_stage(StagePosition(x=-300 * _UM, y=300 * _UM))
    driver = PlanDriver(
        RecipeContext(
            microscope=twin,
            datastore=DataStore(tmp_path),
            events=EventBus(),
            data_keys=[],
            recipe_name="map_carrier_edge",
        ),
        survey_contract=_CONTRACT,
        acquisition_budget=140,
    )

    try:
        with pytest.raises(RecipeError, match="cannot fund the legal band sweep"):
            driver.drive(
                MapCarrierEdge().plan(
                    MapCarrierEdge.Params(
                        frame=_frame_params(),
                        max_frames=20,
                        total_frames=140,
                    )
                )
            )
    finally:
        twin.close()

    assert acquire_calls == 0
    assert not [item for item in driver.trace if item["kind"] == "Acquire"]
    assert not [item for item in driver.trace if item["kind"] == "Move"]


def test_mapper_driver_budget_abort_restores_scoped_xy_after_a_diagonal_move(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The mapper scope, not Engine, restores both axes after a hard budget abort."""
    frame = _synthetic_frame(origin=StagePosition(x=0.0, y=0.0), rotation_rad=math.radians(30))
    _patch_frame_child(monkeypatch, frame)
    acquire_calls = 0
    moves: list[StagePosition] = []
    original_acquire = TwinMicroscope.acquire_stem_frames
    original_move = TwinMicroscope.move_stage

    def count_acquire(self: TwinMicroscope, *args: Any, **kwargs: Any) -> Any:
        nonlocal acquire_calls
        acquire_calls += 1
        return original_acquire(self, *args, **kwargs)

    def record_move(
        self: TwinMicroscope,
        position: StagePosition,
        *,
        relative: bool = False,
    ) -> None:
        moves.append(position)
        original_move(self, position, relative=relative)

    monkeypatch.setattr(TwinMicroscope, "acquire_stem_frames", count_acquire)
    twin = TwinMicroscope(TwinBackendConfig(seed=5, sample="half_grid", stage_travel_m=2e-3))
    parked = StagePosition(x=-300 * _UM, y=300 * _UM)
    twin.set_field_of_view(_FOV_M)
    twin.move_stage(parked)
    monkeypatch.setattr(TwinMicroscope, "move_stage", record_move)
    driver = PlanDriver(
        RecipeContext(
            microscope=twin,
            datastore=DataStore(tmp_path),
            events=EventBus(),
            data_keys=[],
            recipe_name="map_carrier_edge",
        ),
        survey_contract=_CONTRACT,
        acquisition_budget=0,
    )

    try:
        with pytest.raises(AcquisitionBudgetExceeded, match="refusing Acquire before imaging"):
            driver.drive(MapCarrierEdge().plan(MapCarrierEdge.Params(frame=_frame_params())))
        stage_after_abort = twin.get_stage()
    finally:
        twin.close()

    expected_move = frame.stage_at(along_m=0.0, outward_m=_BAND_M)
    assert acquire_calls == 0
    assert len([item for item in driver.trace if item["kind"] == "Acquire"]) == 1
    assert len(moves) == 2
    assert moves[0].x == pytest.approx(expected_move.x)
    assert moves[0].y == pytest.approx(expected_move.y)
    assert moves[1].x == pytest.approx(parked.x)
    assert moves[1].y == pytest.approx(parked.y)
    assert stage_after_abort.x == pytest.approx(parked.x)
    assert stage_after_abort.y == pytest.approx(parked.y)


def test_mapper_allocation_preflight_restores_the_park(tmp_path: Path) -> None:
    config = TwinBackendConfig(
        seed=5,
        sample="half_grid",
        carrier="measured-10gm04",
        carrier_response="measured",
        lamella_count=0,
        stage_travel_m=2e-3,
    )
    twin = TwinMicroscope(config)
    sample = HalfGridSample(seed=5, lamella_count=0, profile=grid_profile("measured-10gm04"))
    engine = Engine(twin, DataStore(tmp_path), EventBus(), survey_contract=_CONTRACT)
    twin.set_field_of_view(_FOV_M)
    park = _park_on_flat_edge(sample)
    twin.move_stage(park)
    try:
        with pytest.raises(RecipeError, match="cannot fund the legal band sweep"):
            engine.run(
                MapCarrierEdge(),
                {
                    "frame": _frame_params(),
                    "band_m": _BAND_M,
                    "step_m": 100 * _UM,
                    "span_m": 356 * _UM,
                    "max_frames": 5,
                    "total_frames": 125,
                },
            )
        restored = twin.get_stage()
    finally:
        twin.close()
    assert restored.x == pytest.approx(park.x)
    assert restored.y == pytest.approx(park.y)


def test_map_requires_two_anchor_params_and_flanks_refuse_native_map_payload() -> None:
    with pytest.raises(ValueError, match="two-anchor carrier frame"):
        MapCarrierEdge.Params(edge=FindCarrierEdge.Params())
    with pytest.raises(ValueError, match="must not exceed total_frames"):
        MapCarrierEdge.Params(frame=_frame_params(), max_frames=120, total_frames=200)
    with pytest.raises(ValueError, match="rotation-native InspectFlanks"):
        InspectFlanks.Params.model_validate(
            {
                "carrier_frame": FindCarrierFrame.Params().model_dump(mode="json"),
                "tooth_observations": [],
            }
        )
