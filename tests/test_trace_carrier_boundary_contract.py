"""Cross-layer contracts for active, replayable carrier-boundary tracing."""

from __future__ import annotations

import json
import math
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

import autoacem.recipes.trace_carrier_boundary as trace_module
from autoacem.adapters.twin import TwinMicroscope
from autoacem.adapters.twin_samples import HalfGridSample, OrientedBox, grid_profile
from autoacem.analysis import (
    BoundaryProbeRanking,
    PendingSurveyFrame,
    ProbeIntent,
    SurveyEvidence,
)
from autoacem.config import TwinBackendConfig
from autoacem.data.store import DataStore
from autoacem.events import EventBus
from autoacem.instrument.types import Frame, OpticalMode, StagePosition
from autoacem.plans import PlanDriver
from autoacem.recipes import FindCarrierEdge, TraceCarrierBoundary
from autoacem.recipes.engine import RecipeContext
from autoacem.recipes.trace_carrier_boundary import (
    BoundaryAnalysisParams,
    CarrierBoundaryBootstrapParams,
    TraceAcquisitionParams,
)
from autoacem.survey_contract import SurveyContract, contract_digest

_UM = 1e-6
_FIELD_OF_VIEW_M = 22.4 * _UM
_START = StagePosition(x=207.0 * _UM, y=66.0 * _UM)
_REBUILD_LABELS = [
    "classify terminal survey frames",
    "build spatial metal posterior",
    "trace carrier boundary graph",
    "interpret carrier topology",
    "rank carrier boundary probes",
]


def _edge_params(*, max_frames: int = 80, max_bisect: int = 12) -> FindCarrierEdge.Params:
    return FindCarrierEdge.Params(
        detector="DF-S",
        metal_appearance="dark",
        size_px=64,
        dwell_time_s=1e-6,
        pattern="ray_geometric",
        rays=4,
        step_m=120.0 * _UM,
        max_frames=max_frames,
        max_bisect=max_bisect,
    )


def _params(
    *,
    first: FindCarrierEdge.Params | None = None,
    second: FindCarrierEdge.Params | None = None,
    bootstrap_frames: int = 160,
    total_frames: int = 160,
) -> TraceCarrierBoundary.Params:
    first = _edge_params() if first is None else first
    second = first if second is None else second
    return TraceCarrierBoundary.Params(
        bootstrap=CarrierBoundaryBootstrapParams(
            first_edge=first,
            second_edge=second,
            total_frames=bootstrap_frames,
        ),
        trace=TraceAcquisitionParams(
            detector="DF-S",
            metal_appearance="dark",
            size_px=64,
            dwell_time_s=1e-6,
        ),
        analysis=BoundaryAnalysisParams(domain_cell_count=128),
        total_frames=total_frames,
    )


def _stack(
    tmp_path: Path,
    *,
    contract: SurveyContract | None = None,
    rotation_deg: float = 13.0,
) -> tuple[TwinMicroscope, DataStore, RecipeContext, SurveyContract]:
    twin = TwinMicroscope(
        TwinBackendConfig(
            sample="half_grid",
            seed=42,
            lamella_count=2,
            carrier="measured-10gm04",
            carrier_response="measured",
            carrier_rotation_rad=math.radians(rotation_deg),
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
    return twin, store, context, contract or SurveyContract.for_testing()


def _no_probe(*_args: object, **_kwargs: object) -> BoundaryProbeRanking:
    return BoundaryProbeRanking(
        probes=(),
        complete=False,
        incomplete_reason="controlled no-probe state",
        unresolved_inradius_upper_bound_m=100.0 * _UM,
    )


def _probe(x_um: float, y_um: float, *, reason: str = "unknown_region") -> ProbeIntent:
    return ProbeIntent(
        position=StagePosition(x=x_um * _UM, y=y_um * _UM),
        reason=reason,  # type: ignore[arg-type]
        target_x_m=x_um * _UM,
        target_y_m=y_um * _UM,
        expected_information=0.9,
        source_arc_index=0 if reason != "unknown_region" else None,
    )


def _assert_json_tree(value: object) -> None:
    if value is None or isinstance(value, str | bool | int | float):
        return
    if isinstance(value, list):
        for item in value:
            _assert_json_tree(item)
        return
    if isinstance(value, dict):
        assert all(isinstance(key, str) for key in value)
        for item in value.values():
            _assert_json_tree(item)
        return
    pytest.fail(f"non-JSON object escaped the recipe result: {type(value).__name__}")


def test_publication_finalises_exact_terminal_order_with_real_receipts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Publication must bind the last classification to each exact acquired frame."""
    real_terminal = trace_module._terminal_classifications
    real_finalise = trace_module.finalise_survey_evidence
    terminal_batches: list[tuple[tuple[PendingSurveyFrame, ...], tuple[object, ...]]] = []
    finalise_calls: list[tuple[tuple[PendingSurveyFrame, ...], tuple[object, ...]]] = []

    def terminal_spy(retained: tuple[object, ...]):
        terminal = real_terminal(retained)
        terminal_batches.append(
            (tuple(item.pending for item in retained), tuple(terminal.observations))
        )
        return terminal

    def finalise_spy(pending, observations, **kwargs):
        finalise_calls.append((tuple(pending), tuple(observations)))
        return real_finalise(pending, observations, **kwargs)

    monkeypatch.setattr(trace_module, "_terminal_classifications", terminal_spy)
    monkeypatch.setattr(trace_module, "finalise_survey_evidence", finalise_spy)
    monkeypatch.setattr(trace_module, "rank_boundary_probes", _no_probe)
    twin, _store, context, contract = _stack(tmp_path)
    driver = PlanDriver(context, survey_contract=contract, acquisition_budget=160)

    try:
        result = driver.drive(TraceCarrierBoundary().plan(_params()))
    finally:
        twin.close()

    assert len(terminal_batches) == len(finalise_calls) == 1
    expected_pending, expected_observations = terminal_batches[-1]
    actual_pending, actual_observations = finalise_calls[0]
    assert len(actual_pending) == len(actual_observations) == 21
    assert all(actual is expected for actual, expected in zip(actual_pending, expected_pending))
    assert actual_observations == expected_observations

    records = [SurveyEvidence.model_validate(item) for item in result["evidence"]]
    assert [record.classification for record in records] == [
        observation.klass for observation in actual_observations
    ]
    assert [record.frame_ref.index for record in records if record.frame_ref] == list(range(21))
    assert [record.position for record in records] == [
        item.frame.metadata.stage for item in actual_pending
    ]


def test_bad_receipt_aborts_normal_publication_and_restores_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An analyzed frame is not publishable if its archival append proof is replaced."""
    real_finalise = trace_module.finalise_survey_evidence

    def corrupt_first_receipt(pending, observations, **kwargs):
        items = list(pending)
        items[0] = replace(items[0], frame_ref=object())
        return real_finalise(tuple(items), observations, **kwargs)

    monkeypatch.setattr(trace_module, "finalise_survey_evidence", corrupt_first_receipt)
    monkeypatch.setattr(trace_module, "rank_boundary_probes", _no_probe)
    twin, store, context, contract = _stack(tmp_path)
    driver = PlanDriver(context, survey_contract=contract, acquisition_budget=160)

    try:
        with pytest.raises(ValueError, match="driver-minted archival receipt"):
            driver.drive(TraceCarrierBoundary().plan(_params()))
        restored = twin.get_stage()
    finally:
        twin.close()

    assert restored.x == pytest.approx(_START.x, abs=1e-12)
    assert restored.y == pytest.approx(_START.y, abs=1e-12)
    keys = store.list_keys(archival_only=True)
    assert len(keys) == 1
    assert store.describe_series(keys[0]).count == 21
    assert store.describe_series(keys[0]).complete is False
    assert [entry["action"] for entry in driver.trace if entry["kind"] == "Scope"] == [
        "open",
        "close",
    ]


def test_each_round_has_live_same_round_dataflow_and_one_complete_effect_chain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Frames 21, 22, and 23 each own a fresh analysis state and live travel origin."""
    first = _probe(300.0, 150.0)
    stale = _probe(-300.0, 150.0)
    fresh = _probe(350.0, 100.0, reason="frontier")
    controlled_rankings = iter(
        (
            BoundaryProbeRanking(
                probes=(first, stale),
                complete=False,
                incomplete_reason="initial",
                unresolved_inradius_upper_bound_m=200.0 * _UM,
            ),
            BoundaryProbeRanking(
                probes=(fresh,),
                complete=False,
                incomplete_reason="after first",
                unresolved_inradius_upper_bound_m=100.0 * _UM,
            ),
            BoundaryProbeRanking(
                probes=(),
                complete=True,
                incomplete_reason=None,
                unresolved_inradius_upper_bound_m=0.0,
            ),
        )
    )
    real_terminal = trace_module._terminal_classifications
    real_posterior = trace_module.build_spatial_metal_posterior
    real_graph = trace_module.trace_boundary_graph
    real_model = trace_module.interpret_carrier_topology
    rounds: list[dict[str, Any]] = []

    def terminal_spy(retained):
        terminal = real_terminal(retained)
        rounds.append({"retained": tuple(retained), "terminal": terminal})
        return terminal

    def posterior_spy(inputs, levels, domain, config):
        active = rounds[-1]
        assert levels is active["terminal"].levels
        assert len(inputs) == len(active["retained"])
        assert all(
            survey.frame is retained.pending.frame
            for survey, retained in zip(inputs, active["retained"], strict=True)
        )
        posterior = real_posterior(inputs, levels, domain, config)
        active.update(posterior=posterior, domain=domain)
        return posterior

    def graph_spy(posterior, config):
        active = rounds[-1]
        assert posterior is active["posterior"]
        graph = real_graph(posterior, config)
        active["graph"] = graph
        return graph

    def model_spy(graph, posterior, config):
        active = rounds[-1]
        assert graph is active["graph"]
        assert posterior is active["posterior"]
        model = real_model(graph, posterior, config)
        active["model"] = model
        return model

    def ranking_spy(posterior, graph, model, domain, current_stage, config):
        active = rounds[-1]
        assert posterior is active["posterior"]
        assert graph is active["graph"]
        assert model is active["model"]
        assert domain is active["domain"]
        active["current_stage"] = current_stage
        return next(controlled_rankings)

    monkeypatch.setattr(trace_module, "_terminal_classifications", terminal_spy)
    monkeypatch.setattr(trace_module, "build_spatial_metal_posterior", posterior_spy)
    monkeypatch.setattr(trace_module, "trace_boundary_graph", graph_spy)
    monkeypatch.setattr(trace_module, "interpret_carrier_topology", model_spy)
    monkeypatch.setattr(trace_module, "rank_boundary_probes", ranking_spy)
    twin, store, context, contract = _stack(tmp_path)
    driver = PlanDriver(context, survey_contract=contract, acquisition_budget=160)
    params = _params()

    try:
        result = driver.drive(TraceCarrierBoundary().plan(params))
        restored = twin.get_stage()
    finally:
        twin.close()

    assert [len(round_["retained"]) for round_ in rounds] == [21, 22, 23]
    for round_ in rounds:
        assert round_["current_stage"] == round_["retained"][-1].pending.frame.metadata.stage
    assert (rounds[1]["current_stage"].x, rounds[1]["current_stage"].y) == (
        first.position.x,
        first.position.y,
    )
    assert (rounds[2]["current_stage"].x, rounds[2]["current_stage"].y) == (
        fresh.position.x,
        fresh.position.y,
    )

    trace = driver.trace
    active_indices = [
        index
        for index, entry in enumerate(trace)
        if entry.get("label") == "trace carrier boundary probe"
    ]
    assert len(active_indices) == 2
    for index, probe in zip(active_indices, (first, fresh), strict=True):
        chain = trace[index : index + 10]
        assert [entry["kind"] for entry in chain] == [
            "Mark",
            "Move",
            "Acquire",
            "StashFrame",
            "ReadStage",
            "Compute",
            "Compute",
            "Compute",
            "Compute",
            "Compute",
        ]
        assert chain[1]["relative"] is False
        assert chain[1]["axes"] == {"x": probe.position.x, "y": probe.position.y}
        assert chain[2] == {
            **chain[2],
            "detectors": [params.trace.detector],
            "size_px": params.trace.size_px,
            "dwell_time_s": params.trace.dwell_time_s,
            "purpose": "survey",
        }
        assert chain[3]["prefix"] == "trace-carrier-boundary"
        assert [entry["label"] for entry in chain[5:]] == _REBUILD_LABELS

    scopes = [entry for entry in trace if entry["kind"] == "Scope"]
    assert scopes == [
        {
            "seq": scopes[0]["seq"],
            "kind": "Scope",
            "action": "open",
            "label": "trace-carrier-boundary park",
            "touches": ["stage.x", "stage.y"],
        },
        {
            "seq": scopes[1]["seq"],
            "kind": "Scope",
            "action": "close",
            "label": "trace-carrier-boundary park",
            "touches": [],
        },
    ]
    assert restored.x == pytest.approx(_START.x, abs=1e-12)
    assert restored.y == pytest.approx(_START.y, abs=1e-12)
    assert result["frames_used"] == result["archived_frame_count"] == 23
    assert len(result["archive_series_keys"]) == 2
    assert sorted(store.describe_series(key).count for key in result["archive_series_keys"]) == [
        2,
        21,
    ]
    _assert_json_tree(result)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert set(result["digests"]) == {
        "evidence_ledger",
        "evidence_input",
        "domain",
        "flood_config",
        "graph_config",
        "topology_config",
        "topology",
        "policy_config",
        "policy",
        "survey_contract",
    }
    assert all(
        isinstance(digest, str)
        and len(digest) == 64
        and not (set(digest) - set("0123456789abcdef"))
        for digest in result["digests"].values()
    )
    assert not any(
        isinstance(value, Frame | SurveyEvidence | np.ndarray) for value in result.values()
    )


def test_exact_root_budget_returns_next_probe_without_frame_n_plus_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Budget exhaustion is a normal partial result at exactly the admitted stop count."""
    probe = _probe(300.0, 150.0)

    def remaining_probe(*_args: object, **_kwargs: object) -> BoundaryProbeRanking:
        return BoundaryProbeRanking(
            probes=(probe,),
            complete=False,
            incomplete_reason="controlled remaining work",
            unresolved_inradius_upper_bound_m=100.0 * _UM,
        )

    first = _edge_params(max_frames=7, max_bisect=3)
    second = _edge_params(max_frames=16, max_bisect=3)
    params = _params(
        first=first,
        second=second,
        bootstrap_frames=23,
        total_frames=23,
    )
    monkeypatch.setattr(trace_module, "rank_boundary_probes", remaining_probe)
    twin, store, context, contract = _stack(tmp_path)
    driver = PlanDriver(context, survey_contract=contract, acquisition_budget=23)

    try:
        result = driver.drive(TraceCarrierBoundary().plan(params))
        restored = twin.get_stage()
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
    assert all(store.describe_series(key).complete for key in result["archive_series_keys"])
    assert restored.x == pytest.approx(_START.x, abs=1e-12)
    assert restored.y == pytest.approx(_START.y, abs=1e-12)


def test_trace_channel_flags_and_domain_come_from_the_live_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The recipe owns one calibrated channel and never substitutes the 990-um test circle."""
    edge = _edge_params()
    with pytest.raises(ValidationError, match="detector and metal_appearance"):
        TraceCarrierBoundary.Params(
            bootstrap=CarrierBoundaryBootstrapParams(
                first_edge=edge,
                second_edge=edge,
                total_frames=160,
            ),
            trace=TraceAcquisitionParams(detector="HAADF", metal_appearance="dark"),
            total_frames=160,
        )
    with pytest.raises(ValidationError, match="detector and metal_appearance"):
        TraceCarrierBoundary.Params(
            bootstrap=CarrierBoundaryBootstrapParams(
                first_edge=edge,
                second_edge=edge,
                total_frames=160,
            ),
            trace=TraceAcquisitionParams(detector="DF-S", metal_appearance="bright"),
            total_frames=160,
        )

    assert TraceCarrierBoundary.optical_mode is OpticalMode.STEM
    assert TraceCarrierBoundary.map_mode is True
    assert TraceCarrierBoundary.survey_contract_required is True

    base_contract = SurveyContract.for_testing()
    contract = base_contract.model_copy(
        update={
            "revision": "offset-900um-v1",
            "stage_envelope": base_contract.stage_envelope.model_copy(
                update={
                    "center_x_m": 25.0 * _UM,
                    "center_y_m": -30.0 * _UM,
                    "radius_m": 900.0 * _UM,
                }
            ),
        }
    )
    real_posterior = trace_module.build_spatial_metal_posterior
    domains: list[object] = []

    def capture_domain(inputs, levels, domain, config):
        domains.append(domain)
        return real_posterior(inputs, levels, domain, config)

    monkeypatch.setattr(trace_module, "build_spatial_metal_posterior", capture_domain)
    monkeypatch.setattr(trace_module, "rank_boundary_probes", _no_probe)
    twin, _store, context, contract = _stack(tmp_path, contract=contract)
    driver = PlanDriver(context, survey_contract=contract, acquisition_budget=160)

    try:
        result = driver.drive(TraceCarrierBoundary().plan(_params()))
    finally:
        twin.close()

    assert len(domains) == 1
    domain = domains[0]
    assert domain.center_x_m == pytest.approx(25.0 * _UM)
    assert domain.center_y_m == pytest.approx(-30.0 * _UM)
    assert domain.radius_m == pytest.approx(900.0 * _UM)
    assert domain.cell_size_m == pytest.approx(2.0 * 900.0 * _UM / 128)
    assert result["survey_contract_revision"] == "offset-900um-v1"
    assert result["digests"]["survey_contract"] == contract_digest(contract)


@pytest.mark.skipif(
    os.environ.get("AUTOACEM_RUN_TRACE_CAMPAIGN") != "1",
    reason="set AUTOACEM_RUN_TRACE_CAMPAIGN=1 to run the multi-minute real-twin campaign",
)
@pytest.mark.parametrize("rotation_deg", (0.0, 13.0, 30.0))
def test_real_default_resolution_fixed_park_finds_a_directly_supported_truth_tooth(
    tmp_path: Path,
    rotation_deg: float,
) -> None:
    """Run the real recipe without rotating Park or exposing truth to any builder.

    This is intentionally opt-in: a 512-cell posterior is rebuilt after every one of 160
    acquisitions and takes minutes.  It is the executable gate for a fixed Park and an
    arbitrary seating, not a mocked CI substitute.  Twin truth enters only after the
    public result exists, as an independent scorer.
    """
    edge = _edge_params(max_frames=40, max_bisect=12)
    params = TraceCarrierBoundary.Params(
        bootstrap=CarrierBoundaryBootstrapParams(
            first_edge=edge,
            second_edge=edge,
            total_frames=80,
        ),
        trace=TraceAcquisitionParams(
            detector="DF-S",
            metal_appearance="dark",
            size_px=64,
            dwell_time_s=1e-6,
        ),
        analysis=BoundaryAnalysisParams(),
        total_frames=160,
    )
    twin, store, context, contract = _stack(tmp_path, rotation_deg=rotation_deg)
    driver = PlanDriver(context, survey_contract=contract, acquisition_budget=160)

    try:
        result = driver.drive(TraceCarrierBoundary().plan(params))
    finally:
        twin.close()

    bootstrap_frames = store.describe_series(result["archive_series_keys"][0]).count
    active_records = result["evidence"][bootstrap_frames:]
    active_centers = np.asarray(
        [(record["position"]["x"], record["position"]["y"]) for record in active_records],
        dtype=np.float64,
    )
    truth_sample = HalfGridSample(
        seed=42,
        lamella_count=2,
        rotation_rad=math.radians(rotation_deg),
        profile=grid_profile("measured-10gm04"),
    )
    truth_teeth = tuple(
        OrientedBox(
            cx=post.cx,
            cy=post.cy,
            half_u=flank_offset_m,
            half_v=post.half_v,
            ux=post.ux,
            uy=post.uy,
        )
        for post, flank_offset_m in zip(
            truth_sample.post_shapes,
            truth_sample.post_flank_offsets_m,
            strict=True,
        )
    )
    cell_size_m = 2.0 * contract.stage_envelope.radius_m / params.analysis.domain_cell_count
    tolerance_m = 2.0 * cell_size_m
    matches: dict[int, list[tuple[dict[str, Any], OrientedBox, float]]] = {}
    for inferred_index, inferred in enumerate(result["teeth"]):
        inferred_roots = (
            np.asarray(
                (inferred["departure_root"]["x"], inferred["departure_root"]["y"]),
                dtype=np.float64,
            ),
            np.asarray(
                (inferred["return_root"]["x"], inferred["return_root"]["y"]),
                dtype=np.float64,
            ),
        )
        for truth in truth_teeth:
            corners = truth.corners()
            truth_roots = (
                np.asarray(corners[0], dtype=np.float64),
                np.asarray(corners[1], dtype=np.float64),
            )
            direct_error_m = max(
                float(np.linalg.norm(inferred_roots[0] - truth_roots[0])),
                float(np.linalg.norm(inferred_roots[1] - truth_roots[1])),
            )
            reversed_error_m = max(
                float(np.linalg.norm(inferred_roots[0] - truth_roots[1])),
                float(np.linalg.norm(inferred_roots[1] - truth_roots[0])),
            )
            root_error_m = min(direct_error_m, reversed_error_m)
            if (
                root_error_m <= tolerance_m
                and abs(inferred["width_m"] - 2.0 * truth.half_u) <= tolerance_m
                and abs(inferred["height_m"] - 2.0 * truth.half_v) <= tolerance_m
            ):
                matches.setdefault(inferred_index, []).append((inferred, truth, root_error_m))

    assert matches, (
        f"fixed Park at {rotation_deg:g} degrees published no directly supported truth tooth; "
        f"termination={result['termination']}, frames={result['frames_used']}, "
        f"arc_counts={result['arc_counts']}, published={result['teeth']}"
    )
    assert set(matches) == set(range(len(result["teeth"]))), (
        "every published directed tooth must match one rotated truth excursion; "
        f"matched={sorted(matches)}, published={len(result['teeth'])}"
    )
    assert len(active_centers), "a published tooth must be supported by active survey frames"
    for candidates in matches.values():
        _inferred, matched_truth, _root_error_m = min(candidates, key=lambda match: match[2])
        corners = matched_truth.corners()
        landmarks = (
            np.asarray(corners[0], dtype=np.float64),
            0.5 * (np.asarray(corners[0]) + np.asarray(corners[3])),
            0.5 * (np.asarray(corners[3]) + np.asarray(corners[2])),
            0.5 * (np.asarray(corners[2]) + np.asarray(corners[1])),
            np.asarray(corners[1], dtype=np.float64),
        )
        half_span_m = 0.5 * _FIELD_OF_VIEW_M
        assert all(
            bool(
                np.any(
                    np.all(
                        np.abs(active_centers - landmark)
                        <= half_span_m + 64.0 * np.finfo(np.float64).eps,
                        axis=1,
                    )
                )
            )
            for landmark in landmarks
        ), "published roots, flanks, and tip must each lie inside an active frame footprint"
