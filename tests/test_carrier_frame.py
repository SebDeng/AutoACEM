"""The dual-anchor carrier-frame survey recipe, driven against the real twin."""

from __future__ import annotations

import math
import threading
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import autoacem.recipes.find_carrier_edge as find_carrier_edge_module
import autoacem.recipes.find_carrier_frame as find_carrier_frame_module
from autoacem.adapters.twin import TwinMicroscope
from autoacem.analysis import CarrierFrame
from autoacem.config import TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.errors import RecipeError
from autoacem.events import EventBus
from autoacem.instrument.types import Frame, ScanSettings, StagePosition
from autoacem.plans import Acquire, Compute, Mark, PlanDriver
from autoacem.plans.driver import AcquisitionBudgetExceeded
from autoacem.plans.testing import run_scripted
from autoacem.recipes import FindCarrierEdge, FindCarrierFrame
from autoacem.recipes.engine import Engine, RecipeContext
from autoacem.sim.edge_search import twin_responder
from autoacem.survey_contract import SurveyContract

_UM = 1e-6
_FOV_M = 22.4 * _UM
_CONTRACT = SurveyContract.for_testing(radius_m=2e-3)


def _retained_edge_result(
    summary: dict[str, Any],
) -> find_carrier_edge_module._FindCarrierEdgePlanResult:
    """Wrap a scalar synthetic result in the private retained handoff."""
    return find_carrier_edge_module._FindCarrierEdgePlanResult(
        summary=summary,
        retained=(),
        levels=None,
    )


def _stage_point(carrier_x_um: float, carrier_y_um: float, rotation_rad: float) -> StagePosition:
    """Rotate a deliberate carrier-frame park into the twin's stage frame."""
    cosine = math.cos(rotation_rad)
    sine = math.sin(rotation_rad)
    return StagePosition(
        x=(carrier_x_um * cosine - carrier_y_um * sine) * _UM,
        y=(carrier_x_um * sine + carrier_y_um * cosine) * _UM,
    )


def _edge_params() -> FindCarrierEdge.Params:
    """A dense-enough walk to land on the flat edge from a gap park."""
    return FindCarrierEdge.Params(
        pattern="spiral",
        step_m=75 * _UM,
        max_frames=60,
        max_bisect=12,
        size_px=64,
    )


def _params(*, agreement_tolerance_deg: float = 30.0) -> FindCarrierFrame.Params:
    return FindCarrierFrame.Params(
        first_edge=_edge_params(),
        second_edge=_edge_params(),
        baseline_m=400 * _UM,
        minimum_baseline_m=300 * _UM,
        total_frames=120,
        agreement_tolerance_rad=math.radians(agreement_tolerance_deg),
    )


def _exact_thirteen_degree_params() -> FindCarrierFrame.Params:
    edge = FindCarrierEdge.Params(
        detector="DF-S",
        metal_appearance="dark",
        size_px=64,
        dwell_time_s=1e-6,
        pattern="ray_geometric",
        rays=4,
        step_m=120.0 * _UM,
        max_frames=80,
        max_bisect=12,
    )
    return FindCarrierFrame.Params(
        first_edge=edge,
        second_edge=edge,
        total_frames=160,
    )


def _exact_thirteen_degree_twin() -> TwinMicroscope:
    twin = TwinMicroscope(
        TwinBackendConfig(
            sample="half_grid",
            seed=42,
            lamella_count=2,
            carrier="measured-10gm04",
            carrier_response="measured",
            carrier_rotation_rad=math.radians(13.0),
            stage_travel_m=2e-3,
            time_scale=0.0,
        )
    )
    twin.set_field_of_view(_FOV_M)
    twin.move_stage(StagePosition(x=207.0 * _UM, y=66.0 * _UM))
    return twin


def test_private_two_edge_bootstrap_retains_exact_thirteen_degree_frames_without_gate() -> None:
    """Applying the strict normal gate inside the collector would lose replayable evidence."""
    params = _exact_thirteen_degree_params()
    contract = SurveyContract.for_testing()
    private_twin = _exact_thirteen_degree_twin()
    private_frames: list[Frame] = []
    private_tally: dict[str, Any] = {"frames": 0, "travel_m": 0.0}

    def retain_private(event: dict[str, object]) -> None:
        if event["kind"] == "acquired":
            frame = event["frame"]
            assert isinstance(frame, Frame)
            private_frames.append(frame)

    try:
        _messages, bootstrap = run_scripted(
            find_carrier_frame_module._collect_two_edge_bootstrap(
                params,
                restore_child_origins=False,
            ),
            twin_responder(
                private_twin,
                tally=private_tally,
                on_event=retain_private,
                survey_contract=contract,
                acquisition_budget=400,
            ),
        )
        private_stage_after = private_twin.get_stage()
    finally:
        private_twin.close()

    assert isinstance(bootstrap, find_carrier_frame_module._TwoEdgeBootstrapResult)
    assert bootstrap.frames_used == len(bootstrap.retained) == len(private_frames) == 21
    assert bootstrap.frames_used == (
        bootstrap.first.summary["frames_used"] + bootstrap.second.summary["frames_used"]
    )
    assert all(
        retained.pending.frame is private_frames[index]
        for index, retained in enumerate(bootstrap.retained)
    )
    assert bootstrap.retained == (*bootstrap.first.retained, *bootstrap.second.retained)
    assert len(bootstrap.anchors) == 2
    assert bootstrap.anchors[0].evidence_id == "find-carrier-frame:first-edge"
    assert bootstrap.anchors[1].evidence_id == "find-carrier-frame:second-edge"
    assert bootstrap.baseline_seed_m >= params.minimum_baseline_m
    assert bootstrap.current_stage == private_stage_after
    assert private_stage_after == bootstrap.retained[-1].pending.frame.metadata.stage

    strict_twin = _exact_thirteen_degree_twin()
    strict_tally: dict[str, Any] = {"frames": 0, "travel_m": 0.0}
    try:
        with pytest.raises(ValueError, match="carrier-frame normal disagreement"):
            run_scripted(
                FindCarrierFrame().plan(params),
                twin_responder(
                    strict_twin,
                    tally=strict_tally,
                    survey_contract=contract,
                    acquisition_budget=400,
                ),
            )
    finally:
        strict_twin.close()

    assert strict_tally["frames"] == 21


@pytest.mark.parametrize(
    ("degrees", "carrier_park_y_um"),
    [(0.0, 150.0), (30.0, 150.0), (45.0, 250.0)],
)
def test_dual_anchor_frame_tracks_the_seated_twin_and_restores_the_park(
    tmp_path: Path,
    degrees: float,
    carrier_park_y_um: float,
) -> None:
    """Two independent anchors make a provisional stage-frame basis at any seating angle."""
    rotation = math.radians(degrees)
    twin = TwinMicroscope(
        TwinBackendConfig(
            seed=5,
            sample="half_grid",
            lamella_count=2,
            carrier_rotation_rad=rotation,
            stage_travel_m=2e-3,
        )
    )
    engine = Engine(twin, DataStore(tmp_path), EventBus(), survey_contract=_CONTRACT)
    parked = _stage_point(-450.0, carrier_park_y_um, rotation)
    params = _params()
    twin.set_field_of_view(_FOV_M)
    twin.move_stage(parked)

    try:
        result = engine.run(FindCarrierFrame(), params)
    finally:
        stage_after_run = twin.get_stage()
        twin.close()

    assert result.succeeded, result.summary
    frame = CarrierFrame.model_validate(result.summary["carrier_frame"])
    expected_tangent = (math.cos(rotation), math.sin(rotation))
    expected_outward = (-math.sin(rotation), math.cos(rotation))
    assert frame.tangent_x * expected_tangent[0] + frame.tangent_y * expected_tangent[1] > math.cos(
        math.radians(30.0)
    )
    assert frame.outward_x * expected_outward[0] + frame.outward_y * expected_outward[1] > math.cos(
        math.radians(30.0)
    )
    # FindCarrierEdge has no sub-FOV precision claim. Each independent anchor
    # therefore carries one half-FOV of conservative position uncertainty.
    assert frame.first_anchor.position_sigma_m == pytest.approx(_FOV_M / 2.0)
    assert frame.second_anchor.position_sigma_m == pytest.approx(_FOV_M / 2.0)
    assert frame.anchor_position_sigma_m == pytest.approx(_FOV_M / math.sqrt(2.0))
    assert frame.angular_sigma_rad > 0.0
    assert frame.provisional is True
    assert frame.first_anchor.evidence_id != frame.second_anchor.evidence_id
    assert result.summary["first_edge"]["evidence_id"] == frame.first_anchor.evidence_id
    assert result.summary["second_edge"]["evidence_id"] == frame.second_anchor.evidence_id
    assert result.summary["total_frames"] == (
        result.summary["first_edge"]["frames_used"] + result.summary["second_edge"]["frames_used"]
    )
    assert result.summary["total_frames"] <= params.total_frames
    assert result.summary["unused_frames"] == params.total_frames - result.summary["total_frames"]
    assert result.summary["baseline_seed_m"] >= params.minimum_baseline_m
    assert result.summary["baseline_anchor_m"] == pytest.approx(frame.baseline_m)
    assert "baseline_actual_m" not in result.summary
    assert FindCarrierFrame().acquisition_budget(params) == params.total_frames
    assert stage_after_run.x == pytest.approx(parked.x, abs=1e-12)
    assert stage_after_run.y == pytest.approx(parked.y, abs=1e-12)


def test_inconsistent_tip_like_anchors_fail_closed_and_restore_the_original_park(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tilted tip/base pair is evidence against a shared edge, never a pose."""
    results = iter(
        (
            {
                "edge_found": True,
                "anchor_x_m": 0.0,
                "anchor_y_m": 0.0,
                "metal_dx": 0.0,
                "metal_dy": -1.0,
                "frames_used": 4,
            },
            {
                "edge_found": True,
                "anchor_x_m": 400 * _UM,
                "anchor_y_m": 100 * _UM,
                "metal_dx": 0.0,
                "metal_dy": -1.0,
                "frames_used": 4,
            },
        )
    )
    restore_origins: list[bool] = []

    def synthetic_edge_plan(
        _self: FindCarrierEdge,
        _params: FindCarrierEdge.Params,
        *,
        restore_origin: bool = True,
        direction_sigma_rad: float | None = None,
    ) -> Generator[Any, Any, find_carrier_edge_module._FindCarrierEdgePlanResult]:
        del direction_sigma_rad
        restore_origins.append(restore_origin)
        yield from ()
        return _retained_edge_result(next(results))

    monkeypatch.setattr(FindCarrierEdge, "_plan_with_retained_frames", synthetic_edge_plan)
    twin = TwinMicroscope(TwinBackendConfig(seed=5, sample="half_grid", stage_travel_m=2e-3))
    engine = Engine(twin, DataStore(tmp_path), EventBus(), survey_contract=_CONTRACT)
    parked = StagePosition(x=-300 * _UM, y=300 * _UM)
    twin.set_field_of_view(_FOV_M)
    twin.move_stage(parked)

    try:
        with pytest.raises(RecipeError, match="tangent disagreement"):
            engine.run(FindCarrierFrame(), _params(agreement_tolerance_deg=5.0))
        stage_after_failure = twin.get_stage()
    finally:
        twin.close()

    assert stage_after_failure.x == pytest.approx(parked.x, abs=1e-12)
    assert stage_after_failure.y == pytest.approx(parked.y, abs=1e-12)
    assert restore_origins == [True, True]


def test_missing_direction_fails_closed_before_the_second_edge_search(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An x/y point without both measured direction components is not an EdgeAnchor."""
    calls = 0

    def synthetic_edge_plan(
        _self: FindCarrierEdge,
        _params: FindCarrierEdge.Params,
        *,
        restore_origin: bool = True,
        direction_sigma_rad: float | None = None,
    ) -> Generator[Any, Any, find_carrier_edge_module._FindCarrierEdgePlanResult]:
        del restore_origin, direction_sigma_rad
        nonlocal calls
        calls += 1
        yield from ()
        return _retained_edge_result(
            {
                "edge_found": True,
                "anchor_x_m": 0.0,
                "anchor_y_m": 0.0,
                "metal_dx": None,
                "metal_dy": -1.0,
                "frames_used": 4,
            }
        )

    monkeypatch.setattr(FindCarrierEdge, "_plan_with_retained_frames", synthetic_edge_plan)
    twin = TwinMicroscope(TwinBackendConfig(seed=5, sample="half_grid", stage_travel_m=2e-3))
    engine = Engine(twin, DataStore(tmp_path), EventBus(), survey_contract=_CONTRACT)
    parked = StagePosition(x=-300 * _UM, y=300 * _UM)
    twin.set_field_of_view(_FOV_M)
    twin.move_stage(parked)

    try:
        with pytest.raises(RecipeError, match="both metal-direction components"):
            engine.run(FindCarrierFrame(), _params())
        stage_after_failure = twin.get_stage()
    finally:
        twin.close()

    assert calls == 1
    assert stage_after_failure.x == pytest.approx(parked.x, abs=1e-12)
    assert stage_after_failure.y == pytest.approx(parked.y, abs=1e-12)


def test_a_clipped_baseline_fails_before_launching_the_second_search(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A legal but too-short diagonal segment cannot produce a weak frame."""
    calls = 0

    def synthetic_edge_plan(
        _self: FindCarrierEdge,
        _params: FindCarrierEdge.Params,
        *,
        restore_origin: bool = True,
        direction_sigma_rad: float | None = None,
    ) -> Generator[Any, Any, find_carrier_edge_module._FindCarrierEdgePlanResult]:
        del restore_origin, direction_sigma_rad
        nonlocal calls
        calls += 1
        if calls > 1:
            raise AssertionError("the second child must not launch after a short clip")
        yield from ()
        return _retained_edge_result(
            {
                "edge_found": True,
                "anchor_x_m": 400 * _UM,
                "anchor_y_m": 0.0,
                "metal_dx": 0.0,
                "metal_dy": -1.0,
                "frames_used": 4,
            }
        )

    monkeypatch.setattr(FindCarrierEdge, "_plan_with_retained_frames", synthetic_edge_plan)
    constrained_contract = SurveyContract.for_testing(radius_m=500 * _UM)
    twin = TwinMicroscope(TwinBackendConfig(seed=5, sample="half_grid", stage_travel_m=500 * _UM))
    engine = Engine(twin, DataStore(tmp_path), EventBus(), survey_contract=constrained_contract)
    parked = StagePosition(x=0.0, y=0.0)
    twin.set_field_of_view(_FOV_M)
    twin.move_stage(parked)

    try:
        with pytest.raises(RecipeError, match="shorter than minimum_baseline_m"):
            engine.run(FindCarrierFrame(), _params())
        stage_after_failure = twin.get_stage()
    finally:
        twin.close()

    assert calls == 1
    assert stage_after_failure.x == pytest.approx(parked.x, abs=1e-12)
    assert stage_after_failure.y == pytest.approx(parked.y, abs=1e-12)


def test_a_short_returned_anchor_baseline_fails_closed_and_restores_the_park(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A distant second search park cannot substitute for two distant anchors."""
    results = iter(
        (
            {
                "edge_found": True,
                "anchor_x_m": 0.0,
                "anchor_y_m": 0.0,
                "metal_dx": 0.0,
                "metal_dy": -1.0,
                "frames_used": 4,
            },
            {
                "edge_found": True,
                "anchor_x_m": 250 * _UM,
                "anchor_y_m": 0.0,
                "metal_dx": 0.0,
                "metal_dy": -1.0,
                "frames_used": 4,
            },
        )
    )

    def synthetic_edge_plan(
        _self: FindCarrierEdge,
        _params: FindCarrierEdge.Params,
        *,
        restore_origin: bool = True,
        direction_sigma_rad: float | None = None,
    ) -> Generator[Any, Any, find_carrier_edge_module._FindCarrierEdgePlanResult]:
        del restore_origin, direction_sigma_rad
        yield from ()
        return _retained_edge_result(next(results))

    monkeypatch.setattr(FindCarrierEdge, "_plan_with_retained_frames", synthetic_edge_plan)
    twin = TwinMicroscope(TwinBackendConfig(seed=5, sample="half_grid", stage_travel_m=2e-3))
    engine = Engine(twin, DataStore(tmp_path), EventBus(), survey_contract=_CONTRACT)
    parked = StagePosition(x=-300 * _UM, y=300 * _UM)
    twin.set_field_of_view(_FOV_M)
    twin.move_stage(parked)

    try:
        with pytest.raises(RecipeError, match="returned anchor baseline"):
            engine.run(FindCarrierFrame(), _params())
        stage_after_failure = twin.get_stage()
    finally:
        twin.close()

    assert stage_after_failure.x == pytest.approx(parked.x, abs=1e-12)
    assert stage_after_failure.y == pytest.approx(parked.y, abs=1e-12)


def test_driver_budget_abort_restores_scoped_xy_in_one_move_before_an_extra_acquire(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-injectable ledger abort still closes the parent stage scope."""
    calls = 0
    acquire_calls = 0
    moves: list[StagePosition] = []
    original_acquire = TwinMicroscope.acquire_stem_frames
    original_move = TwinMicroscope.move_stage

    def synthetic_edge_plan(
        _self: FindCarrierEdge,
        _params: FindCarrierEdge.Params,
        *,
        restore_origin: bool = True,
        direction_sigma_rad: float | None = None,
    ) -> Generator[Any, Any, find_carrier_edge_module._FindCarrierEdgePlanResult]:
        del restore_origin, direction_sigma_rad
        nonlocal calls
        calls += 1
        if calls == 1:
            yield from ()
            return _retained_edge_result(
                {
                    "edge_found": True,
                    "anchor_x_m": 0.0,
                    "anchor_y_m": 0.0,
                    "metal_dx": 0.0,
                    "metal_dy": -1.0,
                    "frames_used": 0,
                }
            )
        yield Acquire(
            settings=ScanSettings(size_px=64, dwell_time_s=1e-6),
            detectors=("DF-S",),
            purpose="survey",
        )
        raise AssertionError("the budget must refuse this acquisition before child two returns")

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

    monkeypatch.setattr(FindCarrierEdge, "_plan_with_retained_frames", synthetic_edge_plan)
    monkeypatch.setattr(TwinMicroscope, "acquire_stem_frames", count_acquire)
    twin = TwinMicroscope(TwinBackendConfig(seed=5, sample="half_grid", stage_travel_m=2e-3))
    parked = StagePosition(x=-300 * _UM, y=300 * _UM)
    twin.set_field_of_view(_FOV_M)
    twin.move_stage(parked)
    monkeypatch.setattr(TwinMicroscope, "move_stage", record_move)
    ctx = RecipeContext(
        microscope=twin,
        datastore=DataStore(tmp_path),
        events=EventBus(),
        data_keys=[],
        recipe_name="find_carrier_frame",
    )
    driver = PlanDriver(ctx, survey_contract=_CONTRACT, acquisition_budget=0)

    try:
        with pytest.raises(AcquisitionBudgetExceeded, match="refusing Acquire before imaging"):
            driver.drive(FindCarrierFrame().plan(_params()))
        stage_after_abort = twin.get_stage()
    finally:
        twin.close()

    assert calls == 2
    assert acquire_calls == 0
    assert len(moves) == 2
    assert moves[0].x == pytest.approx(400 * _UM)
    assert moves[0].y == pytest.approx(0.0)
    assert moves[1].x == pytest.approx(parked.x)
    assert moves[1].y == pytest.approx(parked.y)
    assert stage_after_abort.x == pytest.approx(parked.x, abs=1e-12)
    assert stage_after_abort.y == pytest.approx(parked.y, abs=1e-12)


def test_parent_rejects_a_child_allocation_without_two_walk_probes() -> None:
    """A bisection reserve cannot leave a child unable to see vacuum and an edge."""
    with pytest.raises(ValidationError, match="first_edge.*walk probes"):
        FindCarrierFrame.Params(
            first_edge=FindCarrierEdge.Params(max_frames=4, max_bisect=3),
            second_edge=FindCarrierEdge.Params(max_frames=4, max_bisect=2),
            total_frames=8,
        )


def test_parent_restores_the_original_park_after_a_stop_between_the_two_searches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The second child restores its own seed; the parent restores the operator's park."""
    calls = 0

    def synthetic_edge_plan(
        _self: FindCarrierEdge,
        _params: FindCarrierEdge.Params,
        *,
        restore_origin: bool = True,
        direction_sigma_rad: float | None = None,
    ) -> Generator[Any, Any, find_carrier_edge_module._FindCarrierEdgePlanResult]:
        del restore_origin, direction_sigma_rad
        nonlocal calls
        calls += 1
        if calls == 1:
            yield from ()
            return _retained_edge_result(
                {
                    "edge_found": True,
                    "anchor_x_m": 0.0,
                    "anchor_y_m": 0.0,
                    "metal_dx": 0.0,
                    "metal_dy": -1.0,
                    "frames_used": 0,
                }
            )
        yield Mark(label="synthetic second edge", index=1, total=1)
        yield Compute(label="synthetic second edge", fn=lambda: None)
        raise AssertionError("the stop should be delivered before the synthetic compute")

    monkeypatch.setattr(FindCarrierEdge, "_plan_with_retained_frames", synthetic_edge_plan)
    twin = TwinMicroscope(TwinBackendConfig(seed=5, sample="half_grid", stage_travel_m=2e-3))
    engine = Engine(twin, DataStore(tmp_path), EventBus(), survey_contract=_CONTRACT)
    parked = StagePosition(x=-300 * _UM, y=300 * _UM)
    stopped = threading.Event()
    twin.set_field_of_view(_FOV_M)
    twin.move_stage(parked)

    def stop_on_second_child_mark(progress: dict[str, Any]) -> None:
        if progress.get("label") == "synthetic second edge":
            stopped.set()

    try:
        result = engine.run(
            FindCarrierFrame(),
            _params(),
            stop=stopped,
            progress=stop_on_second_child_mark,
        )
        stage_after_stop = twin.get_stage()
    finally:
        twin.close()

    assert result.stopped is True
    assert result.succeeded is False
    assert calls == 2
    assert stage_after_stop.x == pytest.approx(parked.x, abs=1e-12)
    assert stage_after_stop.y == pytest.approx(parked.y, abs=1e-12)


def test_recipe_semantics_keep_a_collinear_pair_provisional() -> None:
    """Two co-linear tooth tips can pass geometry; only later evidence may publish a pose."""
    assert "not a mount pose" in FindCarrierFrame.summary.lower()
