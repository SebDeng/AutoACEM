"""Actively trace a carrier boundary from retained, stage-space survey evidence."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..analysis import (
    BoundaryGraph,
    BoundaryGraphConfig,
    BoundaryProbeConfig,
    BoundaryProbeRanking,
    CarrierBoundaryModel,
    CarrierLevels,
    CarrierTopologyConfig,
    FrameObservation,
    PendingSurveyFrame,
    ProbeIntent,
    SpatialFloodConfig,
    SpatialInferenceDomain,
    SpatialMetalPosterior,
    SpatialSurveyFrame,
    SurveyEvidence,
    build_spatial_metal_posterior,
    classify_frame,
    estimate_levels,
    evidence_digest,
    finalise_survey_evidence,
    interpret_carrier_topology,
    rank_boundary_probes,
    trace_boundary_graph,
    verify_pending_survey_frames,
)
from ..errors import RecipeError
from ..instrument.types import Frame, OpticalMode, StagePosition
from ..observation.records import FrameRef
from ..plans import (
    Acquire,
    Axis,
    Compute,
    Mark,
    Move,
    Plan,
    Read,
    ReadStage,
    ReadStageLimits,
    ReadSurveyContract,
    ScanParams,
    Scope,
    StashFrame,
    Stopped,
)
from ..survey_contract import MotionPolicy, SurveyContract, contract_digest
from .engine import Recipe
from .find_carrier_edge import FindCarrierEdge, _RetainedSurveyFrame
from .find_carrier_frame import FindCarrierFrame, _collect_two_edge_bootstrap

_KEY_PREFIX = "trace-carrier-boundary"
_PARK_SCOPE_LABEL = "trace-carrier-boundary park"
_PARK_SCOPE_AXES = (Axis.stage("x", restore="step"), Axis.stage("y", restore="step"))
_MIN_EDGE_WALK_PROBES = 2
_POLICY_DIGEST_SCHEMA = "autoacem.trace-carrier-boundary-policy"
_POLICY_DIGEST_VERSION = 3


class CarrierBoundaryBootstrapParams(BaseModel):
    """Two retained R1 searches used only to seed stage-space evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    first_edge: FindCarrierEdge.Params = Field(default_factory=FindCarrierEdge.Params)
    second_edge: FindCarrierEdge.Params = Field(default_factory=FindCarrierEdge.Params)
    baseline_m: float = Field(
        default=400e-6,
        gt=0.0,
        le=2e-3,
        json_schema_extra={"unit": "m", "scale": "um"},
    )
    minimum_baseline_m: float = Field(
        default=300e-6,
        gt=0.0,
        le=2e-3,
        json_schema_extra={"unit": "m", "scale": "um"},
    )
    direction_sigma_rad: float = Field(
        default=math.radians(15.0),
        ge=0.0,
        le=math.pi / 2.0,
        json_schema_extra={"unit": "rad", "scale": "deg"},
    )
    total_frames: int = Field(default=160, ge=8, le=400)

    @model_validator(mode="after")
    def _valid_child_allocation(self) -> CarrierBoundaryBootstrapParams:
        if self.minimum_baseline_m > self.baseline_m:
            raise ValueError("minimum_baseline_m must not exceed baseline_m")
        for label, child in (
            ("first_edge", self.first_edge),
            ("second_edge", self.second_edge),
        ):
            if child.max_frames - child.max_bisect < _MIN_EDGE_WALK_PROBES:
                raise ValueError(
                    f"{label} must reserve at least {_MIN_EDGE_WALK_PROBES} walk probes "
                    "after max_bisect"
                )
        if self.first_edge.max_frames + self.second_edge.max_frames > self.total_frames:
            raise ValueError("the two bootstrap edge-search allocations exceed total_frames")
        return self

    def _frame_params(self) -> FindCarrierFrame.Params:
        """Project onto the committed private two-R1 collector input."""
        return FindCarrierFrame.Params(
            first_edge=self.first_edge,
            second_edge=self.second_edge,
            baseline_m=self.baseline_m,
            minimum_baseline_m=self.minimum_baseline_m,
            direction_sigma_rad=self.direction_sigma_rad,
            total_frames=self.total_frames,
        )


class TraceAcquisitionParams(ScanParams):
    """Explicit scan channel and polarity for active boundary probes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    detector: str = "DF-S"
    size_px: int = Field(default=64, ge=16, le=8192, json_schema_extra={"unit": "px"})
    dwell_time_s: float = Field(
        default=1e-6,
        gt=0.0,
        le=1.0,
        json_schema_extra={"unit": "s", "scale": "us"},
    )
    metal_appearance: Literal["bright", "dark"] = "dark"


class BoundaryAnalysisParams(BaseModel):
    """Generic numerical analysis settings resolved against the live contract."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    domain_cell_count: int = Field(default=512, ge=32, le=2048)
    flood_length_scale_m: float | None = Field(
        default=None,
        gt=0.0,
        json_schema_extra={"unit": "m", "scale": "um"},
    )
    graph_threshold: float = Field(default=0.5, gt=0.0, lt=1.0)
    minimum_sampling_confidence: float = Field(default=0.05, ge=0.0, le=1.0)
    minimum_direct_fraction: float = Field(default=0.60, ge=0.0, le=1.0)
    corner_scale_cells: tuple[float, ...] = (2.0, 3.0, 4.0)
    line_offset_tolerance_cells: float = Field(default=1.5, gt=0.0)
    minimum_corner_turn_rad: float = Field(
        default=math.radians(35.0),
        gt=0.0,
        lt=math.pi / 2.0,
        json_schema_extra={"unit": "rad", "scale": "deg"},
    )
    line_angle_tolerance_rad: float = Field(
        default=math.radians(12.0),
        gt=0.0,
        lt=math.pi / 2.0,
        json_schema_extra={"unit": "rad", "scale": "deg"},
    )
    minimum_confirmed_fraction: float = Field(default=0.60, ge=0.0, le=1.0)
    discovery_resolution_m: float | None = Field(
        default=None,
        gt=0.0,
        json_schema_extra={"unit": "m", "scale": "um"},
    )
    tangent_advance_fraction: float = Field(default=0.75, gt=0.0, le=1.0)
    normal_bracket_fraction: float = Field(default=0.50, gt=0.0, le=1.0)
    minimum_graph_corner_turn_rad: float = Field(
        default=math.radians(35.0),
        gt=0.0,
        lt=math.pi,
        json_schema_extra={"unit": "rad", "scale": "deg"},
    )

    @model_validator(mode="after")
    def _valid_cell_multiples(self) -> BoundaryAnalysisParams:
        scales = tuple(sorted({float(value) for value in self.corner_scale_cells}))
        if len(scales) < 2 or any(not math.isfinite(value) or value <= 0.0 for value in scales):
            raise ValueError("corner_scale_cells requires at least two positive finite values")
        object.__setattr__(self, "corner_scale_cells", scales)
        return self


@dataclass(frozen=True)
class _TerminalClassifications:
    levels: CarrierLevels | None
    observations: tuple[FrameObservation, ...]


@dataclass(frozen=True)
class _ResolvedAnalysis:
    domain: SpatialInferenceDomain
    flood: SpatialFloodConfig
    graph: BoundaryGraphConfig
    topology: CarrierTopologyConfig
    policy: BoundaryProbeConfig
    domain_digest: str
    flood_config_digest: str
    topology_config_digest: str
    policy_config_digest: str


@dataclass(frozen=True)
class _TraceState:
    terminal: _TerminalClassifications
    evidence: SpatialMetalPosterior
    graph: BoundaryGraph
    model: CarrierBoundaryModel
    ranking: BoundaryProbeRanking
    current_stage: StagePosition
    policy_digest: str


class TraceCarrierBoundary(Recipe):
    """Trace one bounded, evidence-derived carrier boundary map."""

    name: ClassVar[str] = "trace_carrier_boundary"
    title: ClassVar[str] = "Trace the carrier boundary"
    category: ClassVar[str] = "survey"
    summary: ClassVar[str] = (
        "Bootstrap two local edges, then actively close evidence-derived carrier boundaries."
    )
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM
    map_mode: ClassVar[bool] = True
    survey_contract_required: ClassVar[bool] = True

    class Params(BaseModel):
        """Bootstrap, active scan, generic analysis, and one root frame bound."""

        model_config = ConfigDict(extra="forbid")

        bootstrap: CarrierBoundaryBootstrapParams = Field(
            default_factory=CarrierBoundaryBootstrapParams
        )
        trace: TraceAcquisitionParams = Field(default_factory=TraceAcquisitionParams)
        analysis: BoundaryAnalysisParams = Field(default_factory=BoundaryAnalysisParams)
        total_frames: int = Field(default=400, ge=4, le=400)

        @model_validator(mode="after")
        def _one_calibration_and_bounded_bootstrap(self) -> TraceCarrierBoundary.Params:
            if self.bootstrap.total_frames > self.total_frames:
                raise ValueError("bootstrap.total_frames must not exceed total_frames")
            if self.bootstrap.first_edge.size_px != self.bootstrap.second_edge.size_px:
                raise ValueError(
                    "bootstrap first_edge and second_edge must use the same size_px "
                    "because their retained frames share one archival series"
                )
            channels = (
                (
                    self.bootstrap.first_edge.detector,
                    self.bootstrap.first_edge.metal_appearance,
                ),
                (
                    self.bootstrap.second_edge.detector,
                    self.bootstrap.second_edge.metal_appearance,
                ),
                (self.trace.detector, self.trace.metal_appearance),
            )
            if len(set(channels)) != 1:
                raise ValueError(
                    "bootstrap and trace detector and metal_appearance must agree for one "
                    "empirical carrier-level calibration"
                )
            return self

    def plan(self, params: TraceCarrierBoundary.Params) -> Plan[dict[str, Any]]:
        """Execute exactly one fresh ranked probe between complete state rebuilds."""
        yield Scope(action="open", label=_PARK_SCOPE_LABEL, touches=_PARK_SCOPE_AXES)
        try:
            contract = yield ReadSurveyContract()
            stage_limits = yield ReadStageLimits()
            field_of_view_m = _finite_positive(
                (yield Read(axis=Axis.fov())),
                name="current field of view",
            )
            admission_stage = yield ReadStage()
            _stage_xy(admission_stage, name="admission stage")
            contract = _require_contract(contract)

            bootstrap = yield from _collect_two_edge_bootstrap(
                params.bootstrap._frame_params(),
                restore_child_origins=False,
            )
            retained = list(bootstrap.retained)
            frames_used = bootstrap.frames_used
            if len(retained) != frames_used:
                raise RecipeError(
                    "the retained bootstrap frame count differs from child frame accounting"
                )
            if frames_used > params.total_frames:
                raise RecipeError("the bootstrap exceeded the root trace frame budget")

            resolved = _resolve_analysis(
                params.analysis,
                contract=contract,
                field_of_view_m=field_of_view_m,
                retained=retained,
                active_size_px=params.trace.size_px,
            )
            policy = MotionPolicy(contract)
            current_stage = bootstrap.current_stage
            _stage_xy(current_stage, name="current stage")
            state: _TraceState | None = None
            termination: str | None = None
            next_probe: ProbeIntent | None = None
            suppress_directed_topology = False
            attempted_evidence_gap_cells: set[tuple[int, int]] = set()

            while termination is None:
                state = yield from _rebuild_state(
                    retained,
                    resolved=resolved,
                    current_stage=current_stage,
                )
                if state.terminal.levels is None:
                    termination = "levels_unresolved"
                    suppress_directed_topology = True
                    continue
                if state.evidence.exclusions:
                    termination = "excluded_scan_basis"
                    suppress_directed_topology = True
                    continue
                if state.ranking.complete:
                    termination = "discovery_complete"
                    continue

                legal_probe = _first_legal_probe(
                    state.ranking.probes,
                    policy=policy,
                    current_stage=current_stage,
                    stage_limits=stage_limits,
                    evidence=state.evidence,
                    attempted_evidence_gap_cells=attempted_evidence_gap_cells,
                )
                if frames_used >= params.total_frames:
                    termination = "budget_exhausted"
                    next_probe = legal_probe
                    continue
                if legal_probe is None:
                    unfiltered_probe = _first_legal_probe(
                        state.ranking.probes,
                        policy=policy,
                        current_stage=current_stage,
                        stage_limits=stage_limits,
                        evidence=state.evidence,
                    )
                    termination = (
                        "evidence_gap_retry_exhausted"
                        if unfiltered_probe is not None
                        and unfiltered_probe.reason == "evidence_gap"
                        else "no_legal_probe"
                    )
                    continue

                yield Mark(
                    label="trace carrier boundary probe",
                    index=frames_used + 1,
                    total=params.total_frames,
                    fields={
                        "x_m": legal_probe.position.x,
                        "y_m": legal_probe.position.y,
                        "reason": legal_probe.reason,
                        "target_x_m": legal_probe.target_x_m,
                        "target_y_m": legal_probe.target_y_m,
                        "expected_information": legal_probe.expected_information,
                        "source_arc_index": legal_probe.source_arc_index,
                        "unresolved_inradius_upper_bound_m": (
                            state.ranking.unresolved_inradius_upper_bound_m
                        ),
                        "evidence_input_digest": state.evidence.input_digest,
                        "graph_config_digest": state.graph.config_digest,
                        "topology_digest": state.model.analysis_digest,
                        "domain_digest": resolved.domain_digest,
                        "policy_digest": state.policy_digest,
                    },
                )
                yield Move(
                    position=StagePosition(
                        x=float(legal_probe.position.x),
                        y=float(legal_probe.position.y),
                    )
                )
                acquired = yield Acquire(
                    settings=params.trace.scan_settings(),
                    detectors=(params.trace.detector,),
                    purpose="survey",
                )
                frame = _one_frame(acquired)
                frames_used += 1
                receipt = yield StashFrame(
                    prefix=_KEY_PREFIX,
                    frame=frame,
                    return_frame_ref=True,
                )
                if legal_probe.reason == "evidence_gap":
                    attempted_evidence_gap_cells.add(
                        _evidence_gap_cell_key(legal_probe, state.evidence)
                    )
                retained.append(
                    _RetainedSurveyFrame(
                        pending=_pending_frame(frame, receipt),
                        metal_appearance=params.trace.metal_appearance,
                        direction_sigma_rad=None,
                    )
                )
                current_stage = yield ReadStage()
                _stage_xy(current_stage, name="current stage")

            assert state is not None and termination is not None
            if state.terminal.levels is None:
                ledger: Sequence[SurveyEvidence] = ()
                unclassified_frame_refs = yield Compute(
                    label="verify unclassified carrier boundary archive",
                    fn=verify_pending_survey_frames,
                    args=(tuple(item.pending for item in retained),),
                )
            else:
                excluded_indices = {item.index for item in state.evidence.exclusions}
                ledger = yield Compute(
                    label="finalise carrier boundary evidence",
                    fn=finalise_survey_evidence,
                    args=(tuple(item.pending for item in retained), state.terminal.observations),
                    kwargs={
                        "recipe": self.name,
                        "direction_sigma_rad": tuple(
                            None if index in excluded_indices else item.direction_sigma_rad
                            for index, item in enumerate(retained)
                        ),
                    },
                )
                unclassified_frame_refs = ()
            result = _public_result(
                state,
                ledger=ledger,
                unclassified_frame_refs=unclassified_frame_refs,
                resolved=resolved,
                contract=contract,
                frames_used=frames_used,
                total_frames=params.total_frames,
                termination=termination,
                next_probe=next_probe,
                suppress_directed_topology=suppress_directed_topology,
            )
            yield Scope(action="close", label=_PARK_SCOPE_LABEL)
            return result
        except Stopped:
            yield Scope(action="close", label=_PARK_SCOPE_LABEL)
            raise
        except Exception:
            yield Scope(action="close", label=_PARK_SCOPE_LABEL)
            raise

    def acquisition_budget(self, params: TraceCarrierBoundary.Params) -> int | None:
        return params.total_frames


def _pending_frame(frame: Frame, receipt: object) -> PendingSurveyFrame:
    return PendingSurveyFrame(
        frame=frame,
        frame_ref=receipt,
        purpose="boundary_trace_probe",
    )


def _one_frame(acquired: object) -> Frame:
    if not isinstance(acquired, list) or len(acquired) != 1 or not isinstance(acquired[0], Frame):
        raise RecipeError("a carrier-boundary probe requires exactly one acquired Frame")
    return acquired[0]


def _terminal_classifications(
    retained: Sequence[_RetainedSurveyFrame],
) -> _TerminalClassifications:
    normalized = tuple(
        (
            -np.asarray(item.pending.frame.data, dtype=np.float64)
            if item.metal_appearance == "dark"
            else np.asarray(item.pending.frame.data, dtype=np.float64)
        )
        for item in retained
    )
    levels = estimate_levels(normalized)
    observations = (
        tuple(classify_frame(data, levels) for data in normalized) if levels is not None else ()
    )
    return _TerminalClassifications(levels=levels, observations=observations)


def _rebuild_state(
    retained: Sequence[_RetainedSurveyFrame],
    *,
    resolved: _ResolvedAnalysis,
    current_stage: StagePosition,
) -> Plan[_TraceState]:
    terminal = yield Compute(
        label="classify terminal survey frames",
        fn=_terminal_classifications,
        args=(tuple(retained),),
    )
    spatial_inputs = tuple(
        SpatialSurveyFrame(item.pending.frame, item.metal_appearance) for item in retained
    )
    evidence = yield Compute(
        label="build spatial metal posterior",
        fn=build_spatial_metal_posterior,
        args=(spatial_inputs, terminal.levels, resolved.domain, resolved.flood),
    )
    graph = yield Compute(
        label="trace carrier boundary graph",
        fn=trace_boundary_graph,
        args=(evidence, resolved.graph),
    )
    model = yield Compute(
        label="interpret carrier topology",
        fn=interpret_carrier_topology,
        args=(graph, evidence, resolved.topology),
    )
    ranking = yield Compute(
        label="rank carrier boundary probes",
        fn=rank_boundary_probes,
        args=(evidence, graph, model, resolved.domain, current_stage, resolved.policy),
    )
    return _TraceState(
        terminal=terminal,
        evidence=evidence,
        graph=graph,
        model=model,
        ranking=ranking,
        current_stage=current_stage,
        policy_digest=_policy_digest(
            evidence,
            graph,
            model,
            ranking,
            resolved,
            current_stage,
        ),
    )


def _resolve_analysis(
    params: BoundaryAnalysisParams,
    *,
    contract: SurveyContract,
    field_of_view_m: float,
    retained: Sequence[_RetainedSurveyFrame],
    active_size_px: int,
) -> _ResolvedAnalysis:
    envelope = contract.stage_envelope
    radius_m = _finite_positive(envelope.radius_m, name="survey-contract radius")
    center_x_m = _finite_real(envelope.center_x_m, name="survey-contract center x")
    center_y_m = _finite_real(envelope.center_y_m, name="survey-contract center y")
    pixel_scales = [
        _finite_positive(
            item.pending.frame.metadata.pixel_size_m,
            name="retained frame pixel size",
        )
        for item in retained
    ]
    pixel_scales.append(field_of_view_m / active_size_px)
    cell_size_m = max(2.0 * radius_m / params.domain_cell_count, *pixel_scales)
    discovery_resolution_m = (
        field_of_view_m if params.discovery_resolution_m is None else params.discovery_resolution_m
    )
    domain = SpatialInferenceDomain(
        center_x_m=center_x_m,
        center_y_m=center_y_m,
        radius_m=radius_m,
        cell_size_m=cell_size_m,
    )
    flood = SpatialFloodConfig(length_scale_m=params.flood_length_scale_m)
    graph = BoundaryGraphConfig(
        threshold=params.graph_threshold,
        minimum_sampling_confidence=params.minimum_sampling_confidence,
        minimum_direct_fraction=params.minimum_direct_fraction,
    )
    topology = CarrierTopologyConfig(
        corner_scales_m=tuple(scale * cell_size_m for scale in params.corner_scale_cells),
        line_offset_tolerance_m=params.line_offset_tolerance_cells * cell_size_m,
        minimum_corner_turn_rad=params.minimum_corner_turn_rad,
        line_angle_tolerance_rad=params.line_angle_tolerance_rad,
        minimum_confirmed_fraction=params.minimum_confirmed_fraction,
    )
    policy = BoundaryProbeConfig(
        field_of_view_m=field_of_view_m,
        discovery_resolution_m=discovery_resolution_m,
        minimum_direct_fraction=params.minimum_direct_fraction,
        tangent_advance_fraction=params.tangent_advance_fraction,
        normal_bracket_fraction=params.normal_bracket_fraction,
        minimum_graph_corner_turn_rad=params.minimum_graph_corner_turn_rad,
    )
    return _ResolvedAnalysis(
        domain=domain,
        flood=flood,
        graph=graph,
        topology=topology,
        policy=policy,
        domain_digest=_canonical_digest(asdict(domain)),
        flood_config_digest=_canonical_digest(asdict(flood)),
        topology_config_digest=_canonical_digest(asdict(topology)),
        policy_config_digest=_canonical_digest(asdict(policy)),
    )


def _first_legal_probe(
    probes: Sequence[ProbeIntent],
    *,
    policy: MotionPolicy,
    current_stage: StagePosition,
    stage_limits: Mapping[str, tuple[float, float]],
    evidence: SpatialMetalPosterior,
    attempted_evidence_gap_cells: set[tuple[int, int]] | None = None,
) -> ProbeIntent | None:
    for probe in probes:
        if (
            attempted_evidence_gap_cells is not None
            and probe.reason == "evidence_gap"
            and _evidence_gap_cell_key(probe, evidence) in attempted_evidence_gap_cells
        ):
            continue
        position_decision = policy.decide(
            probe.position,
            relative=False,
            current=current_stage,
            axis_limits=stage_limits,
        )
        target_decision = policy.decide(
            StagePosition(x=probe.target_x_m, y=probe.target_y_m),
            relative=False,
            current=current_stage,
            axis_limits=stage_limits,
        )
        if position_decision.allowed and target_decision.allowed:
            return probe
    return None


def _evidence_gap_cell_key(
    probe: ProbeIntent,
    evidence: SpatialMetalPosterior,
) -> tuple[int, int]:
    """Stable inference-cell identity for one finite evidence-gap retry."""
    x_m, y_m = _stage_xy(probe.position, name="evidence-gap probe")
    column = math.floor((x_m - evidence.origin_x_m) / evidence.cell_size_m)
    row = math.floor((y_m - evidence.origin_y_m) / evidence.cell_size_m)
    return row, column


def _public_result(
    state: _TraceState,
    *,
    ledger: Sequence[SurveyEvidence],
    unclassified_frame_refs: Sequence[FrameRef],
    resolved: _ResolvedAnalysis,
    contract: SurveyContract,
    frames_used: int,
    total_frames: int,
    termination: str,
    next_probe: ProbeIntent | None,
    suppress_directed_topology: bool,
) -> dict[str, Any]:
    records = tuple(ledger)
    classified_frame_refs = tuple(record.frame_ref for record in records)
    if any(frame_ref is None for frame_ref in classified_frame_refs):
        raise RecipeError("normal carrier-boundary publication requires archival FrameRefs")
    frame_refs = (
        *(frame_ref for frame_ref in classified_frame_refs if frame_ref is not None),
        *tuple(unclassified_frame_refs),
    )
    if len(frame_refs) != frames_used:
        raise RecipeError("published archival FrameRefs must account for every acquired frame")
    if len({(frame_ref.key, frame_ref.index) for frame_ref in frame_refs}) != len(frame_refs):
        raise RecipeError("published archival FrameRefs must have unique identities")
    archive_series_keys = list(dict.fromkeys(frame_ref.key for frame_ref in frame_refs))
    arc_counts = {
        status: sum(arc.status == status for arc in state.graph.arcs)
        for status in ("confirmed", "frontier", "hypothesized", "domain_truncated")
    }
    discovery_complete = termination == "discovery_complete" and not suppress_directed_topology
    topology_complete = state.model.complete and not suppress_directed_topology
    incomplete_reasons = _incomplete_reasons(state, arc_counts, suppress_directed_topology)
    teeth = (
        []
        if suppress_directed_topology
        else [_serialize_tooth(tooth) for tooth in state.model.teeth]
    )
    evidence_gaps = (
        []
        if suppress_directed_topology
        else [
            {
                "position": gap.position.model_dump(mode="json"),
                "arc_index": gap.arc_index,
                "point_index": gap.point_index,
                "kind": gap.kind,
                "direct_fraction": gap.direct_fraction,
            }
            for gap in state.model.evidence_gaps
        ]
    )
    exclusions = [
        {"index": exclusion.index, "reason": exclusion.reason}
        for exclusion in state.evidence.exclusions
    ]
    result = {
        "complete": discovery_complete,
        "topology_complete": topology_complete,
        "termination": termination,
        "frames_used": frames_used,
        "unused_frames": total_frames - frames_used,
        "frame_budget": total_frames,
        "archived_frame_count": len(frame_refs),
        "classified_evidence_count": len(records),
        "unclassified_archived_frame_count": len(unclassified_frame_refs),
        "analysis_input_count": state.evidence.input_count,
        "pending_archived_frame_count": len(frame_refs) - state.evidence.input_count,
        "discovery_resolution_m": resolved.policy.discovery_resolution_m,
        "unresolved_inradius_upper_bound_m": (state.ranking.unresolved_inradius_upper_bound_m),
        "graph_complete": state.graph.complete,
        "graph_incomplete_reason": state.graph.incomplete_reason,
        "ranking_incomplete_reason": state.ranking.incomplete_reason,
        "incomplete_reasons": incomplete_reasons,
        "arc_counts": arc_counts,
        "teeth": teeth,
        "evidence_gaps": evidence_gaps,
        "next_probe": _serialize_probe(next_probe),
        "evidence": [record.model_dump(mode="json") for record in records],
        "frame_refs": [frame_ref.model_dump(mode="json") for frame_ref in frame_refs],
        "archive_series_keys": archive_series_keys,
        "exclusions": exclusions,
        "digests": {
            "evidence_ledger": evidence_digest(records) if records else None,
            "evidence_input": state.evidence.input_digest,
            "domain": resolved.domain_digest,
            "flood_config": resolved.flood_config_digest,
            "graph_config": state.graph.config_digest,
            "topology_config": resolved.topology_config_digest,
            "topology": state.model.analysis_digest,
            "policy_config": resolved.policy_config_digest,
            "policy": state.policy_digest,
            "survey_contract": contract_digest(contract),
        },
        "survey_contract_revision": contract.revision,
    }
    json.dumps(result, allow_nan=False, separators=(",", ":"), sort_keys=True)
    return result


def _serialize_tooth(tooth: Any) -> dict[str, Any]:
    return {
        "departure_root": tooth.departure_root.model_dump(mode="json"),
        "return_root": tooth.return_root.model_dump(mode="json"),
        "tip_points_m": tooth.tip_points_m.tolist(),
        "departure_flank_points_m": tooth.departure_flank_points_m.tolist(),
        "return_flank_points_m": tooth.return_flank_points_m.tolist(),
        "width_m": tooth.width_m,
        "height_m": tooth.height_m,
        "confidence": tooth.confidence,
    }


def _serialize_probe(probe: ProbeIntent | None) -> dict[str, Any] | None:
    if probe is None:
        return None
    return {
        "position": probe.position.model_dump(mode="json"),
        "reason": probe.reason,
        "target_x_m": probe.target_x_m,
        "target_y_m": probe.target_y_m,
        "expected_information": probe.expected_information,
        "source_arc_index": probe.source_arc_index,
    }


def _incomplete_reasons(
    state: _TraceState,
    arc_counts: Mapping[str, int],
    suppress_directed_topology: bool,
) -> list[str]:
    reasons: list[str] = []
    for reason in (state.graph.incomplete_reason, state.ranking.incomplete_reason):
        if reason and reason not in reasons:
            reasons.append(reason)
    if arc_counts["domain_truncated"] and "domain_truncated" not in reasons:
        reasons.append("domain_truncated")
    if suppress_directed_topology and state.evidence.exclusions:
        reasons.append("excluded_scan_basis")
    if suppress_directed_topology and state.terminal.levels is None:
        reasons.append("levels_unresolved")
    return reasons


def _policy_digest(
    evidence: SpatialMetalPosterior,
    graph: BoundaryGraph,
    model: CarrierBoundaryModel,
    ranking: BoundaryProbeRanking,
    resolved: _ResolvedAnalysis,
    current_stage: StagePosition,
) -> str:
    return _canonical_digest(
        {
            "schema": _POLICY_DIGEST_SCHEMA,
            "version": _POLICY_DIGEST_VERSION,
            "evidence_input_digest": evidence.input_digest,
            "graph_config_digest": graph.config_digest,
            "topology_digest": model.analysis_digest,
            "domain_digest": resolved.domain_digest,
            "policy_config_digest": resolved.policy_config_digest,
            "current_stage": current_stage.model_dump(mode="json"),
            "ranking": {
                "probes": [_serialize_probe(probe) for probe in ranking.probes],
                "complete": ranking.complete,
                "incomplete_reason": ranking.incomplete_reason,
                "unresolved_inradius_upper_bound_m": (ranking.unresolved_inradius_upper_bound_m),
            },
        }
    )


def _canonical_digest(value: object) -> str:
    payload = json.dumps(
        value,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _require_contract(value: object) -> SurveyContract:
    if not isinstance(value, SurveyContract):
        raise RecipeError("a circular survey contract is required to trace a carrier boundary")
    _finite_real(value.stage_envelope.center_x_m, name="survey-contract center x")
    _finite_real(value.stage_envelope.center_y_m, name="survey-contract center y")
    _finite_positive(value.stage_envelope.radius_m, name="survey-contract radius")
    return value


def _stage_xy(position: StagePosition, *, name: str) -> tuple[float, float]:
    if not isinstance(position, StagePosition) or position.x is None or position.y is None:
        raise RecipeError(f"{name} requires complete XY coordinates")
    return (
        _finite_real(position.x, name=f"{name} x"),
        _finite_real(position.y, name=f"{name} y"),
    )


def _finite_real(value: object, *, name: str) -> float:
    if isinstance(value, bool):
        raise RecipeError(f"{name} must be finite")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise RecipeError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise RecipeError(f"{name} must be finite")
    return result


def _finite_positive(value: object, *, name: str) -> float:
    result = _finite_real(value, name=name)
    if result <= 0.0:
        raise RecipeError(f"{name} must be positive")
    return result


__all__ = [
    "BoundaryAnalysisParams",
    "CarrierBoundaryBootstrapParams",
    "TraceAcquisitionParams",
    "TraceCarrierBoundary",
]
