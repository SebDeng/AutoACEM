"""Operational carrier-boundary tracing over retained survey evidence."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

import autoacem.recipes.trace_carrier_boundary as trace_module
from autoacem.adapters.twin import TwinMicroscope
from autoacem.analysis import BoundaryProbeRanking, ProbeIntent, SurveyEvidence
from autoacem.config import TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.events import EventBus
from autoacem.instrument.types import StagePosition
from autoacem.plans import PlanDriver
from autoacem.recipes import RECIPES, FindCarrierEdge, TraceCarrierBoundary
from autoacem.recipes.engine import RecipeContext
from autoacem.recipes.trace_carrier_boundary import (
    BoundaryAnalysisParams,
    CarrierBoundaryBootstrapParams,
    TraceAcquisitionParams,
)
from autoacem.survey_contract import SurveyContract

_UM = 1e-6
_FIELD_OF_VIEW_M = 22.4 * _UM
_START = StagePosition(x=207.0 * _UM, y=66.0 * _UM)


def _edge_params() -> FindCarrierEdge.Params:
    return FindCarrierEdge.Params(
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


def _params() -> TraceCarrierBoundary.Params:
    edge = _edge_params()
    return TraceCarrierBoundary.Params(
        bootstrap=CarrierBoundaryBootstrapParams(
            first_edge=edge,
            second_edge=edge,
            total_frames=160,
        ),
        trace=TraceAcquisitionParams(
            detector="DF-S",
            metal_appearance="dark",
            size_px=64,
            dwell_time_s=1e-6,
        ),
        analysis=BoundaryAnalysisParams(domain_cell_count=128),
        total_frames=160,
    )


def _stack(tmp_path: Path) -> tuple[TwinMicroscope, DataStore, RecipeContext, SurveyContract]:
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
    twin.set_field_of_view(_FIELD_OF_VIEW_M)
    twin.move_stage(_START)
    bus = EventBus()
    store = DataStore(tmp_path, events=bus)
    context = RecipeContext(
        microscope=twin,
        datastore=store,
        events=bus,
        data_keys=[],
        recipe_name=TraceCarrierBoundary.name,
        instrument_info=twin.describe(),
    )
    return twin, store, context, SurveyContract.for_testing()


def _incomplete_without_probe(*_args: object, **_kwargs: object) -> BoundaryProbeRanking:
    return BoundaryProbeRanking(
        probes=(),
        complete=False,
        incomplete_reason="controlled no-probe state",
        unresolved_inradius_upper_bound_m=100.0 * _UM,
    )


def test_params_refuse_mixed_detector_calibration_and_register_the_recipe() -> None:
    """One shared level pair cannot calibrate frames from unlike detector channels."""
    first = _edge_params()
    incompatible = first.model_copy(update={"detector": "HAADF", "metal_appearance": "bright"})

    with pytest.raises(ValidationError, match="detector and metal_appearance"):
        TraceCarrierBoundary.Params(
            bootstrap=CarrierBoundaryBootstrapParams(
                first_edge=first,
                second_edge=incompatible,
                total_frames=160,
            ),
            trace=TraceAcquisitionParams(detector="DF-S", metal_appearance="dark"),
        )
    with pytest.raises(ValidationError, match="bootstrap.total_frames"):
        TraceCarrierBoundary.Params(
            bootstrap=CarrierBoundaryBootstrapParams(
                first_edge=first,
                second_edge=first,
                total_frames=160,
            ),
            trace=TraceAcquisitionParams(detector="DF-S", metal_appearance="dark"),
            total_frames=159,
        )
    with pytest.raises(ValidationError, match="same size_px"):
        TraceCarrierBoundary.Params(
            bootstrap=CarrierBoundaryBootstrapParams(
                first_edge=first,
                second_edge=first.model_copy(update={"size_px": first.size_px * 2}),
                total_frames=160,
            ),
            trace=TraceAcquisitionParams(detector="DF-S", metal_appearance="dark"),
        )

    params = _params()
    assert TraceCarrierBoundary().acquisition_budget(params) == 160
    assert RECIPES[TraceCarrierBoundary.name] is TraceCarrierBoundary


def test_resolved_policy_and_graph_share_the_direct_support_threshold() -> None:
    """Closure probes must stop at the same direct-support threshold that confirms graph arcs."""
    contract = SurveyContract.for_testing()
    params = BoundaryAnalysisParams(minimum_direct_fraction=0.61)
    resolved = trace_module._resolve_analysis(
        params,
        contract=contract,
        field_of_view_m=_FIELD_OF_VIEW_M,
        retained=(),
        active_size_px=64,
    )
    changed = trace_module._resolve_analysis(
        params.model_copy(update={"minimum_direct_fraction": 0.62}),
        contract=contract,
        field_of_view_m=_FIELD_OF_VIEW_M,
        retained=(),
        active_size_px=64,
    )

    assert resolved.graph.minimum_direct_fraction == pytest.approx(0.61)
    assert resolved.policy.minimum_direct_fraction == pytest.approx(0.61)
    assert changed.graph.minimum_direct_fraction == pytest.approx(0.62)
    assert changed.policy.minimum_direct_fraction == pytest.approx(0.62)
    assert changed.policy_config_digest != resolved.policy_config_digest


def test_exact_bootstrap_is_finalised_without_the_strict_normal_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reintroducing CarrierFrame's strict gate would discard the exact 21-frame evidence."""
    monkeypatch.setattr(trace_module, "rank_boundary_probes", _incomplete_without_probe)
    twin, store, context, contract = _stack(tmp_path)
    driver = PlanDriver(
        context,
        survey_contract=contract,
        acquisition_budget=160,
    )

    try:
        result = driver.drive(TraceCarrierBoundary().plan(_params()))
        restored = twin.get_stage()
    finally:
        twin.close()

    assert result["termination"] == "no_legal_probe"
    assert result["complete"] is False
    assert result["frames_used"] == result["archived_frame_count"] == 21
    assert result["analysis_input_count"] == 21
    assert result["pending_archived_frame_count"] == 0
    assert result["unused_frames"] == 139
    assert len(result["evidence"]) == len(result["frame_refs"]) == 21
    assert all(
        SurveyEvidence.model_validate(item).frame_ref is not None for item in result["evidence"]
    )
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert restored.x == pytest.approx(_START.x, abs=1e-12)
    assert restored.y == pytest.approx(_START.y, abs=1e-12)
    assert len(result["archive_series_keys"]) == 1
    archive = store.describe_series(result["archive_series_keys"][0])
    assert archive.count == 21
    assert archive.complete is True
    assert [entry["kind"] for entry in driver.trace[:5]] == [
        "Scope",
        "ReadSurveyContract",
        "ReadStageLimits",
        "Read",
        "ReadStage",
    ]
    assert [entry["kind"] for entry in driver.trace].count("Scope") == 2


def test_unresolved_terminal_levels_return_unclassified_archival_partial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No empirical levels means no fabricated class or SurveyEvidence ledger."""
    monkeypatch.setattr(
        trace_module,
        "_terminal_classifications",
        lambda _retained: trace_module._TerminalClassifications(levels=None, observations=()),
    )
    monkeypatch.setattr(trace_module, "rank_boundary_probes", _incomplete_without_probe)
    twin, store, context, contract = _stack(tmp_path)
    driver = PlanDriver(context, survey_contract=contract, acquisition_budget=160)

    try:
        result = driver.drive(TraceCarrierBoundary().plan(_params()))
        restored = twin.get_stage()
    finally:
        twin.close()

    assert result["termination"] == "levels_unresolved"
    assert result["complete"] is result["topology_complete"] is False
    assert result["archived_frame_count"] == result["analysis_input_count"] == 21
    assert result["classified_evidence_count"] == 0
    assert result["unclassified_archived_frame_count"] == 21
    assert result["evidence"] == []
    assert len(result["frame_refs"]) == 21
    assert result["digests"]["evidence_ledger"] is None
    assert "levels_unresolved" in result["incomplete_reasons"]
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert restored.x == pytest.approx(_START.x, abs=1e-12)
    assert restored.y == pytest.approx(_START.y, abs=1e-12)
    assert len(result["archive_series_keys"]) == 1
    archive = store.describe_series(result["archive_series_keys"][0])
    assert archive.count == 21
    assert archive.complete is True


def test_excluded_tilted_frames_publish_no_directed_stage_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tilted scan basis may archive classes but cannot publish an inward vector."""
    monkeypatch.setattr(trace_module, "rank_boundary_probes", _incomplete_without_probe)
    twin, _store, context, contract = _stack(tmp_path)
    twin.move_stage(StagePosition(alpha=math.radians(1.0)))
    driver = PlanDriver(context, survey_contract=contract, acquisition_budget=160)

    try:
        result = driver.drive(TraceCarrierBoundary().plan(_params()))
    finally:
        twin.close()

    records = [SurveyEvidence.model_validate(item) for item in result["evidence"]]
    assert result["termination"] == "excluded_scan_basis"
    assert result["complete"] is result["topology_complete"] is False
    assert result["teeth"] == []
    assert len(result["exclusions"]) == result["analysis_input_count"] == 21
    assert all(
        record.inward_x is record.inward_y is record.direction_sigma_rad is None
        for record in records
    )


def test_each_active_probe_uses_a_fresh_full_rebuild(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Executing candidate B after A would prove the recipe reused a stale ranking."""
    first = ProbeIntent(
        position=StagePosition(x=300.0 * _UM, y=150.0 * _UM),
        reason="unknown_region",
        target_x_m=300.0 * _UM,
        target_y_m=150.0 * _UM,
        expected_information=0.9,
        source_arc_index=None,
    )
    stale_second = ProbeIntent(
        position=StagePosition(x=-300.0 * _UM, y=150.0 * _UM),
        reason="unknown_region",
        target_x_m=-300.0 * _UM,
        target_y_m=150.0 * _UM,
        expected_information=0.8,
        source_arc_index=None,
    )
    fresh_first = ProbeIntent(
        position=StagePosition(x=350.0 * _UM, y=100.0 * _UM),
        reason="frontier",
        target_x_m=350.0 * _UM,
        target_y_m=100.0 * _UM,
        expected_information=0.95,
        source_arc_index=0,
    )
    rankings = iter(
        (
            BoundaryProbeRanking(
                probes=(first, stale_second),
                complete=False,
                incomplete_reason="initial",
                unresolved_inradius_upper_bound_m=200.0 * _UM,
            ),
            BoundaryProbeRanking(
                probes=(fresh_first,),
                complete=False,
                incomplete_reason="after first probe",
                unresolved_inradius_upper_bound_m=150.0 * _UM,
            ),
            BoundaryProbeRanking(
                probes=(),
                complete=True,
                incomplete_reason=None,
                unresolved_inradius_upper_bound_m=0.0,
            ),
        )
    )

    def fresh_ranking(*_args: object, **_kwargs: object) -> BoundaryProbeRanking:
        return next(rankings)

    monkeypatch.setattr(trace_module, "rank_boundary_probes", fresh_ranking)
    twin, store, context, contract = _stack(tmp_path)
    driver = PlanDriver(
        context,
        survey_contract=contract,
        acquisition_budget=160,
    )

    try:
        result = driver.drive(TraceCarrierBoundary().plan(_params()))
        restored = twin.get_stage()
    finally:
        twin.close()

    active_marks = [
        entry for entry in driver.trace if entry.get("label") == "trace carrier boundary probe"
    ]
    assert [(entry["x_m"], entry["y_m"]) for entry in active_marks] == [
        (first.position.x, first.position.y),
        (fresh_first.position.x, fresh_first.position.y),
    ]
    assert all(
        (entry["x_m"], entry["y_m"]) != (stale_second.position.x, stale_second.position.y)
        for entry in active_marks
    )
    assert result["termination"] == "discovery_complete"
    assert result["complete"] is True
    assert result["frames_used"] == result["archived_frame_count"] == 23
    assert result["analysis_input_count"] == 23
    assert result["pending_archived_frame_count"] == 0
    assert result["next_probe"] is None
    assert len(result["archive_series_keys"]) == 2
    assert sorted(store.describe_series(key).count for key in result["archive_series_keys"]) == [
        2,
        21,
    ]
    assert all(store.describe_series(key).complete for key in result["archive_series_keys"])
    assert restored.x == pytest.approx(_START.x, abs=1e-12)
    assert restored.y == pytest.approx(_START.y, abs=1e-12)

    rebuild_labels = {
        "classify terminal survey frames",
        "build spatial metal posterior",
        "trace carrier boundary graph",
        "interpret carrier topology",
        "rank carrier boundary probes",
    }
    observed_rebuilds = [
        entry["label"]
        for entry in driver.trace
        if entry["kind"] == "Compute" and entry.get("label") in rebuild_labels
    ]
    assert (
        observed_rebuilds
        == [
            "classify terminal survey frames",
            "build spatial metal posterior",
            "trace carrier boundary graph",
            "interpret carrier topology",
            "rank carrier boundary probes",
        ]
        * 3
    )
    assert (
        sum(
            entry["kind"] == "StashFrame" and entry.get("prefix") == "trace-carrier-boundary"
            for entry in driver.trace
        )
        == 2
    )


def test_root_budget_stops_before_requesting_frame_n_plus_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The exact bootstrap plus two active probes must stop coherently at frame 23."""
    probe = ProbeIntent(
        position=StagePosition(x=300.0 * _UM, y=150.0 * _UM),
        reason="unknown_region",
        target_x_m=300.0 * _UM,
        target_y_m=150.0 * _UM,
        expected_information=0.9,
        source_arc_index=None,
    )

    def still_incomplete(*_args: object, **_kwargs: object) -> BoundaryProbeRanking:
        return BoundaryProbeRanking(
            probes=(probe,),
            complete=False,
            incomplete_reason="controlled remaining probe",
            unresolved_inradius_upper_bound_m=100.0 * _UM,
        )

    first = _edge_params().model_copy(update={"max_frames": 7, "max_bisect": 3})
    second = _edge_params().model_copy(update={"max_frames": 16, "max_bisect": 3})
    params = TraceCarrierBoundary.Params(
        bootstrap=CarrierBoundaryBootstrapParams(
            first_edge=first,
            second_edge=second,
            total_frames=23,
        ),
        trace=TraceAcquisitionParams(
            detector="DF-S",
            metal_appearance="dark",
            size_px=64,
            dwell_time_s=1e-6,
        ),
        analysis=BoundaryAnalysisParams(domain_cell_count=128),
        total_frames=23,
    )
    monkeypatch.setattr(trace_module, "rank_boundary_probes", still_incomplete)
    twin, store, context, contract = _stack(tmp_path)
    driver = PlanDriver(context, survey_contract=contract, acquisition_budget=23)

    try:
        result = driver.drive(TraceCarrierBoundary().plan(params))
    finally:
        twin.close()

    assert result["termination"] == "budget_exhausted"
    assert result["complete"] is False
    assert result["frames_used"] == result["archived_frame_count"] == 23
    assert result["unused_frames"] == 0
    assert result["next_probe"]["position"] == probe.position.model_dump(mode="json")
    assert sum(entry["kind"] == "Acquire" for entry in driver.trace) == 23
    assert (
        sum(
            entry["kind"] == "StashFrame" and entry.get("prefix") == "trace-carrier-boundary"
            for entry in driver.trace
        )
        == 2
    )
    assert sorted(store.describe_series(key).count for key in result["archive_series_keys"]) == [
        2,
        21,
    ]


def test_persistent_evidence_gap_is_sampled_once_per_inference_cell(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A contradictory topology gap must remain unresolved without consuming the whole budget."""
    probe = ProbeIntent(
        position=StagePosition(x=300.0 * _UM, y=150.0 * _UM),
        reason="evidence_gap",
        target_x_m=300.0 * _UM,
        target_y_m=150.0 * _UM,
        expected_information=0.9,
        source_arc_index=0,
    )

    def persistent_gap(*_args: object, **_kwargs: object) -> BoundaryProbeRanking:
        return BoundaryProbeRanking(
            probes=(probe,),
            complete=False,
            incomplete_reason="topology_evidence_gaps",
            unresolved_inradius_upper_bound_m=0.0,
        )

    params = _params()
    monkeypatch.setattr(trace_module, "rank_boundary_probes", persistent_gap)
    twin, store, context, contract = _stack(tmp_path)
    driver = PlanDriver(context, survey_contract=contract, acquisition_budget=160)

    try:
        result = driver.drive(TraceCarrierBoundary().plan(params))
    finally:
        twin.close()

    assert result["termination"] == "evidence_gap_retry_exhausted"
    assert result["complete"] is False
    assert result["frames_used"] == result["archived_frame_count"] == 22
    assert result["unused_frames"] == 138
    assert sum(entry["kind"] == "Acquire" for entry in driver.trace) == 22
    assert sorted(store.describe_series(key).count for key in result["archive_series_keys"]) == [
        1,
        21,
    ]
