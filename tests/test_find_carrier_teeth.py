"""Contract tests for the sparse, rotation-native two-sentinel tooth search."""

from __future__ import annotations

import math
import threading
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

import autoacem.recipes.find_carrier_teeth as teeth_module
from autoacem.adapters.twin import TwinMicroscope
from autoacem.config import TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.errors import RecipeError
from autoacem.events import EventBus
from autoacem.instrument.types import Frame, StagePosition
from autoacem.plans import Mark, PlanDriver, StashFrame, Stopped
from autoacem.recipes import RECIPES, FindCarrierEdge, FindCarrierTeeth
from autoacem.recipes.engine import Engine, RecipeContext
from autoacem.survey_contract import CircleXY, MotionPolicy, SurveyContract

_UM = 1e-6
_PARK = StagePosition(x=700 * _UM, y=350 * _UM)


def test_params_register_one_root_budget_without_geometry_or_park_inputs() -> None:
    """A hidden geometry input or child-only budget would violate the sparse baseline."""
    params = FindCarrierTeeth.Params(
        edge=FindCarrierEdge.Params(max_frames=24, max_bisect=8),
        sentinel_reach_m=190e-6,
        search_half_span_m=990e-6,
        maximum_unresolved_gap_m=45e-6,
        total_frames=100,
    )

    assert FindCarrierTeeth().acquisition_budget(params) == 100
    assert RECIPES[FindCarrierTeeth.name] is FindCarrierTeeth
    assert not {"park", "theta", "rotation", "profile", "truth"}.intersection(
        FindCarrierTeeth.Params.model_fields
    )
    with pytest.raises(ValidationError):
        FindCarrierTeeth.Params(truth={})


def test_root_budget_must_reserve_the_two_exact_sentinels() -> None:
    """R1 cannot consume the root budget before the required sentinel pair."""
    with pytest.raises(ValidationError, match="reserve two sentinel frames"):
        FindCarrierTeeth.Params(total_frames=8)

    params = FindCarrierTeeth.Params(
        edge=FindCarrierEdge.Params(max_frames=6, max_bisect=2),
        total_frames=8,
    )

    assert params.edge.max_frames == 6
    assert params.total_frames == 8


def test_bounded_search_legality_returns_explicit_dense_handoff_and_restores_park(
    tmp_path: Path,
) -> None:
    """A legal Park must not turn a refused sparse proposal into an uncaught safety error."""
    park = StagePosition(x=100 * _UM, y=-200 * _UM)
    twin = TwinMicroscope(
        TwinBackendConfig(
            sample="half_grid",
            carrier="measured-10gm04",
            carrier_response="measured",
            seed=42,
            stage_travel_m=2e-3,
            time_scale=0.0,
        )
    )
    twin.set_field_of_view(22.4 * _UM)
    twin.move_stage(park)
    store = DataStore(tmp_path)
    context = RecipeContext(
        microscope=twin,
        datastore=store,
        events=EventBus(),
        data_keys=[],
        recipe_name=FindCarrierTeeth.name,
        instrument_info=twin.describe(),
    )
    driver = PlanDriver(
        context,
        survey_contract=SurveyContract.for_testing(radius_m=300 * _UM),
        acquisition_budget=100,
    )
    params = FindCarrierTeeth.Params(
        edge=FindCarrierEdge.Params(
            pattern="ray_geometric",
            rays=4,
            step_m=120 * _UM,
            max_frames=24,
            max_bisect=8,
            size_px=64,
        ),
        posterior_cell_count=64,
        total_frames=100,
    )

    try:
        result = driver.drive(FindCarrierTeeth().plan(params))
        final_stage = twin.get_stage()
    finally:
        twin.close()

    assert result["termination"] == "dense_fallback_handoff"
    assert result["fallback_reason"].endswith("_outside_survey_envelope")
    assert result["fallback_frames"] == 0
    assert result["teeth"] == []
    assert result["frames_used"] == sum(entry["kind"] == "Acquire" for entry in driver.trace)
    assert result["frames_used"] == len(result["frame_refs"])
    assert (
        sum(store.describe_series(key).count for key in result["archive_series_keys"])
        == result["frames_used"]
    )
    assert final_stage.x == pytest.approx(park.x, abs=1e-12)
    assert final_stage.y == pytest.approx(park.y, abs=1e-12)


@pytest.mark.parametrize("scan_rotation_rad", [None, math.radians(0.5)])
def test_unverified_anchor_scan_basis_hands_off_before_sentinel_motion(
    scan_rotation_rad: float | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Using an image-axis normal as stage direction would drive both sentinels wrongly."""
    twin = TwinMicroscope(
        TwinBackendConfig(
            sample="half_grid",
            carrier="measured-10gm04",
            carrier_response="measured",
            seed=42,
            stage_travel_m=2e-3,
            time_scale=0.0,
        )
    )
    twin.set_field_of_view(22.4 * _UM)
    twin.move_stage(_PARK)
    acquire = twin.acquire_stem_frames

    def with_unverified_scan_basis(*args, **kwargs):
        return [
            Frame(
                frame.data,
                frame.metadata.model_copy(update={"scan_rotation_rad": scan_rotation_rad}),
            )
            for frame in acquire(*args, **kwargs)
        ]

    monkeypatch.setattr(twin, "acquire_stem_frames", with_unverified_scan_basis)
    store = DataStore(tmp_path)
    context = RecipeContext(
        microscope=twin,
        datastore=store,
        events=EventBus(),
        data_keys=[],
        recipe_name=FindCarrierTeeth.name,
        instrument_info=twin.describe(),
    )
    driver = PlanDriver(
        context,
        survey_contract=SurveyContract.for_testing(radius_m=2e-3),
        acquisition_budget=100,
    )
    params = FindCarrierTeeth.Params(
        edge=FindCarrierEdge.Params(
            pattern="ray_geometric",
            rays=4,
            step_m=120 * _UM,
            max_frames=24,
            max_bisect=8,
            size_px=64,
        ),
        posterior_cell_count=64,
    )

    try:
        result = driver.drive(FindCarrierTeeth().plan(params))
        final_stage = twin.get_stage()
    finally:
        twin.close()

    assert result["termination"] == "dense_fallback_handoff"
    assert result["fallback_reason"] == "r1_anchor_scan_rotation_unverified"
    assert not [
        entry
        for entry in driver.trace
        if entry.get("probe_role") in {"sentinel_minus", "sentinel_plus"}
    ]
    assert result["frames_used"] == len(result["frame_refs"]) == len(result["evidence"])
    assert all(item["inward_x"] is None and item["inward_y"] is None for item in result["evidence"])
    assert (
        sum(store.describe_series(key).count for key in result["archive_series_keys"])
        == result["frames_used"]
    )
    assert final_stage.x == pytest.approx(_PARK.x, abs=1e-12)
    assert final_stage.y == pytest.approx(_PARK.y, abs=1e-12)


@pytest.mark.parametrize("scan_rotation_rad", [None, math.radians(0.5)])
def test_unverified_post_anchor_scan_basis_archives_then_hands_off(
    scan_rotation_rad: float | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fresh image normal cannot steer another stage probe without a verified basis."""
    r1_complete = False
    invalidated = False
    original_r1 = FindCarrierEdge._plan_with_retained_frames

    def mark_r1_complete(self, *args, **kwargs):
        nonlocal r1_complete
        result = yield from original_r1(self, *args, **kwargs)
        r1_complete = True
        return result

    monkeypatch.setattr(FindCarrierEdge, "_plan_with_retained_frames", mark_r1_complete)
    twin = TwinMicroscope(
        TwinBackendConfig(
            sample="half_grid",
            carrier="measured-10gm04",
            carrier_response="measured",
            carrier_rotation_rad=0.0,
            seed=42,
            stage_travel_m=2e-3,
            time_scale=0.0,
        )
    )
    twin.set_field_of_view(22.4 * _UM)
    twin.move_stage(_PARK)
    original_acquire = twin.acquire_stem_frames

    def invalidate_first_post_anchor_frame(*args, **kwargs):
        nonlocal invalidated
        frames = original_acquire(*args, **kwargs)
        if not r1_complete:
            assert all(frame.metadata.scan_rotation_rad == 0.0 for frame in frames)
            return frames
        if invalidated:
            return frames
        invalidated = True
        return [
            Frame(
                frame.data,
                frame.metadata.model_copy(update={"scan_rotation_rad": scan_rotation_rad}),
            )
            for frame in frames
        ]

    monkeypatch.setattr(twin, "acquire_stem_frames", invalidate_first_post_anchor_frame)
    store = DataStore(tmp_path)
    context = RecipeContext(
        microscope=twin,
        datastore=store,
        events=EventBus(),
        data_keys=[],
        recipe_name=FindCarrierTeeth.name,
        instrument_info=twin.describe(),
    )
    driver = PlanDriver(
        context,
        survey_contract=SurveyContract.for_testing(radius_m=2e-3),
        acquisition_budget=100,
    )
    params = FindCarrierTeeth.Params(
        edge=FindCarrierEdge.Params(
            pattern="ray_geometric",
            rays=4,
            step_m=120 * _UM,
            max_frames=24,
            max_bisect=8,
            size_px=64,
        ),
        posterior_cell_count=64,
    )

    try:
        result = driver.drive(FindCarrierTeeth().plan(params))
        final_stage = twin.get_stage()
    finally:
        twin.close()

    probe_roles = [
        entry.get("probe_role")
        for entry in driver.trace
        if entry["kind"] == "Mark" and entry.get("probe_role") is not None
    ]
    assert invalidated is True
    assert probe_roles == ["sentinel_minus"]
    assert result["termination"] == "dense_fallback_handoff"
    assert result["fallback_reason"] == "sentinel_minus_scan_rotation_unverified"
    assert result["frames_used"] == len(result["frame_refs"]) == len(result["evidence"])
    assert result["frames_used"] == sum(entry["kind"] == "Acquire" for entry in driver.trace)
    assert result["evidence"][-1]["purpose"] == "sentinel_minus"
    assert result["evidence"][-1]["inward_x"] is None
    assert result["evidence"][-1]["inward_y"] is None
    assert (
        sum(store.describe_series(key).count for key in result["archive_series_keys"])
        == result["frames_used"]
    )
    assert final_stage.x == pytest.approx(_PARK.x, abs=1e-12)
    assert final_stage.y == pytest.approx(_PARK.y, abs=1e-12)


def test_paired_main_edge_fit_uses_the_spatial_chord_not_a_nonflat_tip_normal() -> None:
    """Different local slopes may propose crossings but cannot rotate the fitted carrier line."""
    localization_uncertainty_m = 0.35 * _UM
    candidates = [
        teeth_module._MainEdgeCandidate(
            position=StagePosition(x=0.0, y=0.0),
            normal=(math.sin(math.radians(15.0)), -math.cos(math.radians(15.0))),
            accepted=True,
            reason="accepted_main_edge_pair",
            evidence_indices=(0,),
            localization_uncertainty_m=localization_uncertainty_m,
            normal_alignment=math.cos(math.radians(25.0)),
            hypothesis="edge_like",
        ),
        teeth_module._MainEdgeCandidate(
            position=StagePosition(x=300 * _UM, y=0.0),
            normal=(-math.sin(math.radians(10.0)), -math.cos(math.radians(10.0))),
            accepted=True,
            reason="accepted_main_edge_pair",
            evidence_indices=(1,),
            localization_uncertainty_m=localization_uncertainty_m,
            normal_alignment=math.cos(math.radians(25.0)),
            hypothesis="edge_like",
        ),
    ]

    assert (
        teeth_module._main_edge_pair_rejection(
            candidates[0],
            candidates[1],
            minimum_baseline_m=225 * _UM,
        )
        is None
    )
    fit = teeth_module._fit_main_edge(
        candidates,
        [0, 1],
        reference_anchor=StagePosition(x=120 * _UM, y=80 * _UM),
        hypothesis="edge_like",
    )

    assert fit.tangent == pytest.approx((1.0, 0.0), abs=1e-12)
    assert fit.outward == pytest.approx((0.0, 1.0), abs=1e-12)
    assert fit.anchor.x == pytest.approx(120 * _UM)
    assert fit.anchor.y == pytest.approx(0.0)


def test_parallel_local_normals_cannot_promote_a_normal_like_baseline() -> None:
    """Two similarly sloped tooth faces are not a carrier line when their chord is normal-like."""
    candidates = [
        teeth_module._MainEdgeCandidate(
            position=StagePosition(x=0.0, y=0.0),
            normal=(0.0, -1.0),
            accepted=False,
            reason="provisional_crossing",
            evidence_indices=(0,),
            localization_uncertainty_m=0.35 * _UM,
            normal_alignment=None,
            hypothesis="flank_like",
        ),
        teeth_module._MainEdgeCandidate(
            position=StagePosition(x=0.0, y=-300 * _UM),
            normal=(0.0, -1.0),
            accepted=False,
            reason="provisional_crossing",
            evidence_indices=(1,),
            localization_uncertainty_m=0.35 * _UM,
            normal_alignment=None,
            hypothesis="flank_like",
        ),
    ]

    assert (
        teeth_module._main_edge_pair_rejection(
            candidates[0],
            candidates[1],
            minimum_baseline_m=225 * _UM,
        )
        == "pair_baseline_not_tangent"
    )


def test_main_edge_candidate_band_clips_once_and_drives_exact_contract_endpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skipping illegal proposals would hide the usable ends of a contract-edge band."""
    park = StagePosition(x=800 * _UM, y=66 * _UM)
    contract = SurveyContract.for_testing().model_copy(
        update={
            "stage_envelope": CircleXY(
                center_x_m=800 * _UM,
                center_y_m=-110 * _UM,
                radius_m=220 * _UM,
            )
        }
    )
    twin = TwinMicroscope(
        TwinBackendConfig(
            sample="half_grid",
            carrier="measured-10gm04",
            carrier_response="measured",
            seed=42,
            stage_travel_m=2e-3,
            time_scale=0.0,
        )
    )
    twin.set_field_of_view(22.4 * _UM)
    twin.move_stage(park)
    context = RecipeContext(
        microscope=twin,
        datastore=DataStore(tmp_path),
        events=EventBus(),
        data_keys=[],
        recipe_name=FindCarrierTeeth.name,
        instrument_info=twin.describe(),
    )
    driver_box: dict[str, PlanDriver] = {}
    clip_calls: list[dict[str, object]] = []
    original_clip = MotionPolicy.clip_to_legal_segment

    def recording_clip(self, target, *, toward, axis_limits, iterations=64):
        endpoint = original_clip(
            self,
            target,
            toward=toward,
            axis_limits=axis_limits,
            iterations=iterations,
        )
        clip_calls.append(
            {
                "trace_length": len(driver_box["driver"].trace),
                "target": target,
                "toward": toward,
                "endpoint": endpoint,
            }
        )
        return endpoint

    monkeypatch.setattr(MotionPolicy, "clip_to_legal_segment", recording_clip)
    driver = PlanDriver(
        context,
        survey_contract=contract,
        acquisition_budget=100,
    )
    driver_box["driver"] = driver
    params = FindCarrierTeeth.Params(
        edge=FindCarrierEdge.Params(
            pattern="ray_geometric",
            rays=4,
            step_m=120 * _UM,
            max_frames=24,
            max_bisect=8,
            size_px=64,
        ),
        posterior_cell_count=64,
    )

    try:
        result = driver.drive(FindCarrierTeeth().plan(params))
    finally:
        twin.close()

    scouts = [
        entry
        for entry in driver.trace
        if entry["kind"] == "Mark" and entry.get("probe_role") == "main_edge_scout"
    ]
    assert scouts, (
        result["fallback_reason"],
        [entry.get("probe_role") for entry in driver.trace if entry["kind"] == "Mark"],
    )
    preliminary_clips = [
        call for call in clip_calls if int(call["trace_length"]) < scouts[0]["seq"]
    ]
    assert len(preliminary_clips) == 2
    start_call, end_call = preliminary_clips
    start = start_call["endpoint"]
    end = end_call["endpoint"]
    origin = start_call["toward"]
    requested_start = start_call["target"]
    assert isinstance(start, StagePosition)
    assert isinstance(end, StagePosition)
    assert isinstance(origin, StagePosition)
    assert isinstance(requested_start, StagePosition)
    assert start != requested_start
    assert start.x is not None and start.y is not None
    assert end.x is not None and end.y is not None
    assert origin.x is not None and origin.y is not None
    assert requested_start.x is not None and requested_start.y is not None
    tangent = (
        (origin.x - requested_start.x) / params.search_half_span_m,
        (origin.y - requested_start.y) / params.search_half_span_m,
    )
    start_along = (start.x - origin.x) * tangent[0] + (start.y - origin.y) * tangent[1]
    end_along = (end.x - origin.x) * tangent[0] + (end.y - origin.y) * tangent[1]
    clipped_scouts = [
        entry
        for entry in scouts
        if entry["local_interval_from_m"] == start_along
        and entry["local_interval_to_m"] == end_along
    ]
    assert clipped_scouts
    driven_xy = {(entry["x_m"], entry["y_m"]) for entry in clipped_scouts}
    assert (start.x, start.y) in driven_xy
    assert (end.x, end.y) in driven_xy


def test_success_uses_one_r1_two_exact_sentinels_archives_every_frame_and_restores_park(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second R1, unarchived probe, or moved Park would break the production contract."""
    calls = 0
    anchor_retained_index: int | None = None
    original = FindCarrierEdge._plan_with_retained_frames

    def counted(self, *args, **kwargs):
        nonlocal anchor_retained_index, calls
        calls += 1
        result = yield from original(self, *args, **kwargs)
        anchor_retained_index = result.anchor_retained_index
        return result

    monkeypatch.setattr(FindCarrierEdge, "_plan_with_retained_frames", counted)
    twin = TwinMicroscope(
        TwinBackendConfig(
            sample="half_grid",
            carrier="measured-10gm04",
            carrier_response="measured",
            carrier_rotation_rad=0.0,
            seed=42,
            stage_travel_m=2e-3,
            time_scale=0.0,
        )
    )
    twin.set_field_of_view(22.4 * _UM)
    twin.move_stage(_PARK)
    store = DataStore(tmp_path)
    context = RecipeContext(
        microscope=twin,
        datastore=store,
        events=EventBus(),
        data_keys=[],
        recipe_name=FindCarrierTeeth.name,
        instrument_info=twin.describe(),
    )
    params = FindCarrierTeeth.Params(
        edge=FindCarrierEdge.Params(
            pattern="ray_geometric",
            rays=4,
            step_m=120 * _UM,
            max_frames=24,
            max_bisect=8,
            size_px=64,
        ),
        search_half_span_m=990 * _UM,
        maximum_unresolved_gap_m=45 * _UM,
        posterior_cell_count=64,
        total_frames=100,
    )
    seen: list[object] = []
    driver = PlanDriver(
        context,
        survey_contract=SurveyContract.for_testing(radius_m=2e-3),
        acquisition_budget=100,
        observe_step=lambda message, _reply: seen.append(message),
    )

    try:
        result = driver.drive(FindCarrierTeeth().plan(params))
        final_stage = twin.get_stage()
    finally:
        twin.close()

    assert calls == 1
    sentinel_marks = [
        entry
        for entry in driver.trace
        if entry["kind"] == "Mark"
        and entry.get("probe_role") in {"sentinel_minus", "sentinel_plus"}
    ]
    assert [entry["probe_role"] for entry in sentinel_marks[:2]] == [
        "sentinel_minus",
        "sentinel_plus",
    ]
    assert math.hypot(
        sentinel_marks[1]["x_m"] - sentinel_marks[0]["x_m"],
        sentinel_marks[1]["y_m"] - sentinel_marks[0]["y_m"],
    ) == pytest.approx(380 * _UM)
    for index, entry in enumerate(driver.trace):
        if entry["kind"] == "Acquire":
            assert driver.trace[index + 1]["kind"] == "StashFrame"
    assert all(message.return_frame_ref for message in seen if isinstance(message, StashFrame))
    assert final_stage.x == pytest.approx(_PARK.x, abs=1e-12)
    assert final_stage.y == pytest.approx(_PARK.y, abs=1e-12)
    assert result["frames_used"] == len(result["frame_refs"])
    assert result["frames_used"] == sum(entry["kind"] == "Acquire" for entry in driver.trace)
    assert result["frames_used"] <= 100
    assert result["fallback_frames"] == 0
    assert result["teeth"], {
        "fallback_reason": result["fallback_reason"],
        "sentinel_decision": result["sentinel_decision"],
        "completed": (result["completed_from_m"], result["completed_to_m"]),
    }
    assert result["fallback_reason"] is None
    assert result["first_tooth_frame"] is not None
    published = [
        (trace_index, entry)
        for trace_index, entry in enumerate(driver.trace)
        if entry["kind"] == "Mark" and entry.get("label") == "publish measured tooth"
    ]
    assert published
    first_publish_index, first_publish = published[0]
    assert first_publish["index"] == 1
    assert result["first_tooth_frame"] == first_publish["frames_used"]
    assert result["first_tooth_frame"] == sum(
        entry["kind"] == "Acquire" for entry in driver.trace[:first_publish_index]
    )
    assert result["completed_from_m"] == pytest.approx(-990 * _UM)
    assert result["completed_to_m"] == pytest.approx(990 * _UM)
    assert all(tooth["width_m"] > 0.0 and tooth["height_m"] > 0.0 for tooth in result["teeth"])
    assert all(
        tooth["departure_flank_support_path"]
        and tooth["return_flank_support_path"]
        and tooth["evidence_ids"]
        for tooth in result["teeth"]
    )
    assert anchor_retained_index is not None
    anchor_evidence_id = result["evidence"][anchor_retained_index]["evidence_id"]
    sentinel_evidence_ids = {
        item["evidence_id"]
        for item in result["evidence"]
        if item["purpose"] in {"sentinel_minus", "sentinel_plus"}
    }
    assert len(sentinel_evidence_ids) == 2
    assert result["main_edge_fit"] is not None
    selected_fit_evidence_ids = {
        evidence_id
        for candidate_index in result["main_edge_fit"]["candidate_indices"]
        for evidence_id in result["main_edge_candidates"][candidate_index]["evidence_ids"]
    }
    required_tooth_evidence_ids = {
        anchor_evidence_id,
        *sentinel_evidence_ids,
        *selected_fit_evidence_ids,
    }
    assert all(
        required_tooth_evidence_ids <= set(tooth["evidence_ids"]) for tooth in result["teeth"]
    )
    identities = {(item["key"], item["index"]) for item in result["frame_refs"]}
    assert len(identities) == result["frames_used"]
    assert (
        sum(store.describe_series(key).count for key in result["archive_series_keys"])
        == result["frames_used"]
    )


@pytest.mark.parametrize("terminal", ["stopped", "failure"])
def test_terminal_paths_restore_the_exact_admission_park(
    terminal: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Removing either exceptional scope close would leave the stage at a probe."""
    twin = TwinMicroscope(
        TwinBackendConfig(
            sample="half_grid",
            carrier="measured-10gm04",
            carrier_response="measured",
            seed=42,
            stage_travel_m=2e-3,
            time_scale=0.0,
        )
    )
    twin.set_field_of_view(22.4 * _UM)
    twin.move_stage(_PARK)
    store = DataStore(tmp_path)
    context = RecipeContext(
        microscope=twin,
        datastore=store,
        events=EventBus(),
        data_keys=[],
        recipe_name=FindCarrierTeeth.name,
        instrument_info=twin.describe(),
    )
    stop = threading.Event()
    if terminal == "stopped":
        acquire = twin.acquire_stem_frames

        def stop_after_acquire(*args, **kwargs):
            frames = acquire(*args, **kwargs)
            stop.set()
            return frames

        monkeypatch.setattr(twin, "acquire_stem_frames", stop_after_acquire)
        expected = Stopped
    else:

        def fail_posterior(*_args, **_kwargs):
            raise RuntimeError("injected posterior failure")

        monkeypatch.setattr(teeth_module, "build_spatial_metal_posterior", fail_posterior)
        expected = RuntimeError
    driver = PlanDriver(
        context,
        stop=stop,
        survey_contract=SurveyContract.for_testing(radius_m=2e-3),
        acquisition_budget=100,
    )
    params = FindCarrierTeeth.Params(
        edge=FindCarrierEdge.Params(
            pattern="ray_geometric",
            rays=4,
            step_m=120 * _UM,
            max_frames=24,
            max_bisect=8,
            size_px=64,
        ),
        search_half_span_m=400 * _UM,
        posterior_cell_count=64,
    )

    try:
        with pytest.raises(expected):
            driver.drive(FindCarrierTeeth().plan(params))
        final_stage = twin.get_stage()
    finally:
        twin.close()

    assert final_stage.x == pytest.approx(_PARK.x, abs=1e-12)
    assert final_stage.y == pytest.approx(_PARK.y, abs=1e-12)
    assert [
        entry["action"]
        for entry in driver.trace
        if entry["kind"] == "Scope" and entry.get("label") == "find-carrier-teeth park"
    ] == ["open", "close"]


def test_engine_stop_after_survey_append_reports_exact_unclassified_archive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dropping the completed-append ledger would hide a real, archived beam exposure."""
    twin = TwinMicroscope(
        TwinBackendConfig(
            sample="half_grid",
            carrier="measured-10gm04",
            carrier_response="measured",
            seed=42,
            stage_travel_m=2e-3,
            time_scale=0.0,
        )
    )
    twin.set_field_of_view(22.4 * _UM)
    twin.move_stage(_PARK)
    stop = threading.Event()
    acquired = 0
    acquire = twin.acquire_stem_frames

    def stop_after_acquire(*args, **kwargs):
        nonlocal acquired
        frames = acquire(*args, **kwargs)
        acquired += 1
        stop.set()
        return frames

    monkeypatch.setattr(twin, "acquire_stem_frames", stop_after_acquire)
    store = DataStore(tmp_path)
    engine = Engine(
        twin,
        store,
        EventBus(),
        survey_contract=SurveyContract.for_testing(radius_m=2e-3),
    )
    params = FindCarrierTeeth.Params(
        edge=FindCarrierEdge.Params(
            pattern="ray_geometric",
            rays=4,
            step_m=120 * _UM,
            max_frames=24,
            max_bisect=8,
            size_px=64,
        ),
        posterior_cell_count=64,
    )

    try:
        result = engine.run(FindCarrierTeeth(), params, stop=stop)
        final_stage = twin.get_stage()
    finally:
        twin.close()

    assert result.stopped is True
    assert result.succeeded is False
    assert acquired == result.summary["frames_used"] == 1
    assert len(result.summary["frame_refs"]) == 1
    assert result.summary["frame_refs"][0]["key"] == result.data_keys[0]
    assert result.summary["evidence"] == []
    assert result.summary["classified_evidence_count"] == 0
    assert result.summary["unclassified_archived_frame_count"] == 1
    assert result.summary["archive_series_keys"] == result.data_keys
    assert store.describe_series(result.data_keys[0]).count == 1
    assert store.describe_series(result.data_keys[0]).complete is False
    assert final_stage.x == pytest.approx(_PARK.x, abs=1e-12)
    assert final_stage.y == pytest.approx(_PARK.y, abs=1e-12)


def test_edge_vacuum_pair_uses_one_gap_confirmation_and_continues_sparse_search(
    tmp_path: Path,
) -> None:
    """Ignoring a metal confirmation would needlessly force the fixed Park to dense fallback."""
    park = StagePosition(x=207 * _UM, y=66 * _UM)
    twin = TwinMicroscope(
        TwinBackendConfig(
            sample="half_grid",
            carrier="measured-10gm04",
            carrier_response="measured",
            seed=42,
            stage_travel_m=2e-3,
            time_scale=0.0,
        )
    )
    twin.set_field_of_view(22.4 * _UM)
    twin.move_stage(park)
    context = RecipeContext(
        microscope=twin,
        datastore=DataStore(tmp_path),
        events=EventBus(),
        data_keys=[],
        recipe_name=FindCarrierTeeth.name,
        instrument_info=twin.describe(),
    )
    driver = PlanDriver(
        context,
        survey_contract=SurveyContract.for_testing(radius_m=2e-3),
        acquisition_budget=100,
    )
    params = FindCarrierTeeth.Params(
        edge=FindCarrierEdge.Params(
            pattern="ray_geometric",
            rays=4,
            step_m=120 * _UM,
            max_frames=24,
            max_bisect=8,
            size_px=64,
        ),
        posterior_cell_count=64,
    )

    try:
        result = driver.drive(FindCarrierTeeth().plan(params))
        final_stage = twin.get_stage()
    finally:
        twin.close()

    roles = [entry.get("probe_role") for entry in driver.trace if entry["kind"] == "Mark"]
    assert roles.count("ambiguous_gap_confirmation") == 1
    assert result["sentinel_decision"]["kind"] == "ambiguous"
    assert result["sentinel_decision"]["resolution"] == "overshoot_to_main_edge"
    assert result["fallback_reason"] is None
    assert result["fallback_frames"] == 0
    assert result["termination"] == "sparse_window_complete"
    assert result["teeth"]
    confirmation_evidence_ids = {
        item["evidence_id"]
        for item in result["evidence"]
        if item["purpose"] == "sentinel_confirmation"
    }
    assert len(confirmation_evidence_ids) == 1
    assert all(confirmation_evidence_ids <= set(tooth["evidence_ids"]) for tooth in result["teeth"])
    assert result["first_tooth_frame"] is not None
    assert result["frames_used"] <= 100
    assert not any("trace carrier boundary" in str(entry).lower() for entry in driver.trace)
    assert final_stage.x == pytest.approx(park.x, abs=1e-12)
    assert final_stage.y == pytest.approx(park.y, abs=1e-12)


def test_unresolved_second_outward_tip_frame_hands_off_without_assumed_vacuum(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Treating a second bulk tip frame as vacuum would publish a fabricated tooth height."""
    active_probe_role: str | None = None
    twin = TwinMicroscope(
        TwinBackendConfig(
            sample="half_grid",
            carrier="measured-10gm04",
            carrier_response="measured",
            carrier_rotation_rad=0.0,
            seed=42,
            stage_travel_m=2e-3,
            time_scale=0.0,
        )
    )
    twin.set_field_of_view(22.4 * _UM)
    twin.move_stage(_PARK)
    original_acquire = twin.acquire_stem_frames

    def observe(message: object, _reply: object) -> None:
        nonlocal active_probe_role
        if isinstance(message, Mark):
            role = message.fields.get("probe_role")
            if isinstance(role, str):
                active_probe_role = role

    def force_unresolved_tip(*args, **kwargs):
        frames = original_acquire(*args, **kwargs)
        if active_probe_role not in {"tooth_tip", "tooth_tip_outer"}:
            return frames
        return [
            Frame(
                # DF-S is configured as dark-metal: zero counts are therefore
                # an unambiguous bulk frame after the recipe normalises it.
                data=np.zeros_like(frame.data),
                metadata=frame.metadata,
            )
            for frame in frames
        ]

    monkeypatch.setattr(twin, "acquire_stem_frames", force_unresolved_tip)
    context = RecipeContext(
        microscope=twin,
        datastore=DataStore(tmp_path),
        events=EventBus(),
        data_keys=[],
        recipe_name=FindCarrierTeeth.name,
        instrument_info=twin.describe(),
    )
    driver = PlanDriver(
        context,
        survey_contract=SurveyContract.for_testing(radius_m=2e-3),
        acquisition_budget=100,
        observe_step=observe,
    )
    params = FindCarrierTeeth.Params(
        edge=FindCarrierEdge.Params(
            pattern="ray_geometric",
            rays=4,
            step_m=120 * _UM,
            max_frames=24,
            max_bisect=8,
            size_px=64,
        ),
        search_half_span_m=990 * _UM,
        maximum_unresolved_gap_m=45 * _UM,
        posterior_cell_count=64,
        total_frames=100,
    )

    try:
        result = driver.drive(FindCarrierTeeth().plan(params))
    finally:
        twin.close()

    tip_roles = [
        entry.get("probe_role")
        for entry in driver.trace
        if entry["kind"] == "Mark" and entry.get("probe_role") in {"tooth_tip", "tooth_tip_outer"}
    ]
    assert tip_roles == ["tooth_tip", "tooth_tip_outer"]
    assert result["termination"] == "dense_fallback_handoff"
    assert result["fallback_reason"] == "tip_outer_unresolved"
    assert result["teeth"] == []
    assert result["first_tooth_frame"] is None
    assert result["frames_used"] == sum(entry["kind"] == "Acquire" for entry in driver.trace)


def test_sentinel_reach_must_clear_the_runtime_tooth_band_before_acquisition(
    tmp_path: Path,
) -> None:
    """A reach inside the band cannot form the ordered metal-to-vacuum tip bracket."""
    twin = TwinMicroscope(
        TwinBackendConfig(
            sample="half_grid",
            carrier="measured-10gm04",
            carrier_response="measured",
            seed=42,
            stage_travel_m=2e-3,
            time_scale=0.0,
        )
    )
    twin.set_field_of_view(22.4 * _UM)
    twin.move_stage(_PARK)
    context = RecipeContext(
        microscope=twin,
        datastore=DataStore(tmp_path),
        events=EventBus(),
        data_keys=[],
        recipe_name=FindCarrierTeeth.name,
        instrument_info=twin.describe(),
    )
    driver = PlanDriver(
        context,
        survey_contract=SurveyContract.for_testing(radius_m=2e-3),
        acquisition_budget=100,
    )
    params = FindCarrierTeeth.Params(
        edge=FindCarrierEdge.Params(
            pattern="ray_geometric",
            rays=4,
            step_m=120 * _UM,
            max_frames=24,
            max_bisect=8,
            size_px=64,
        ),
        sentinel_reach_m=10 * _UM,
        posterior_cell_count=64,
    )

    try:
        with pytest.raises(RecipeError, match="sentinel reach must exceed the tooth band offset"):
            driver.drive(FindCarrierTeeth().plan(params))
    finally:
        twin.close()

    assert not any(entry["kind"] == "Acquire" for entry in driver.trace)
