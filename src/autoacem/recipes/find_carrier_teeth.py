"""Sparse, rotation-native carrier-tooth localization from one edge anchor.

The recipe deliberately knows no carrier profile, pitch, tooth count, Park
hint, or seating angle. One exact retained edge image establishes a local
frame; two sentinels classify that boundary; a shallow, resolution-bounded
band then finds and directly measures every bounded support interval.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..analysis import (
    CarrierLevels,
    FrameClass,
    FrameObservation,
    LocalBoundarySeed,
    PendingSurveyFrame,
    SentinelPairDecision,
    SpatialInferenceDomain,
    SpatialSurveyFrame,
    build_spatial_metal_posterior,
    classify_frame,
    classify_sentinel_pair,
    finalise_survey_evidence,
    oriented_boundary_offset,
    outward_scout_offsets,
    reduce_frame_class,
    sentinel_positions,
    verify_pending_survey_frames,
)
from ..errors import RecipeError
from ..instrument.types import Frame, OpticalMode, StagePosition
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
    Scope,
    StashFrame,
    Stopped,
)
from ..survey_contract import MotionPolicy, SurveyContract
from .engine import Recipe
from .find_carrier_edge import FindCarrierEdge, _RetainedSurveyFrame

_KEY_PREFIX = "find-carrier-teeth"
_PARK_SCOPE_LABEL = "find-carrier-teeth park"
_PARK_SCOPE_AXES = (Axis.stage("x", restore="step"), Axis.stage("y", restore="step"))
_LOCALIZATION_STOP_FOV_FRACTION = 0.75
_MAIN_EDGE_NORMAL_ALIGNMENT = math.cos(math.radians(35.0))
_SCAN_ROTATION_ZERO_TOLERANCE_RAD = 1e-12


class _SparseBudgetExhausted(RecipeError):
    """Internal signal converted into an explicit dense-fallback handoff."""


class _SparseGeometryUnresolved(RecipeError):
    """Observed sparse geometry is insufficient for a publishable measurement."""


@dataclass(frozen=True)
class _BandSample:
    along_m: float
    position: StagePosition
    data: np.ndarray
    observation: FrameObservation
    evidence_index: int


@dataclass(frozen=True)
class _BoundaryMeasurement:
    position: StagePosition
    support_path: tuple[StagePosition, ...]
    evidence_indices: tuple[int, ...]
    confidence: float
    localization_uncertainty_m: float


@dataclass(frozen=True)
class _MainEdgeCandidate:
    position: StagePosition | None
    normal: tuple[float, float] | None
    accepted: bool
    reason: str
    evidence_indices: tuple[int, ...]
    localization_uncertainty_m: float | None
    normal_alignment: float | None
    hypothesis: str


@dataclass(frozen=True)
class _MainEdgeFit:
    anchor: StagePosition
    tangent: tuple[float, float]
    outward: tuple[float, float]
    localization_uncertainty_m: float
    angular_uncertainty_rad: float
    candidate_indices: tuple[int, int]
    hypothesis: str


@dataclass(frozen=True)
class _MainEdgeHypothesis:
    """A cheap direction proposal that may find, but never define, the main edge."""

    label: str
    anchor: StagePosition
    tangent: tuple[float, float]
    outward: tuple[float, float]
    center_first: bool = True
    initial_candidate: _MainEdgeCandidate | None = None


@dataclass(frozen=True)
class _MeasuredTooth:
    departure_root: StagePosition
    return_root: StagePosition
    departure_flank_support_path: tuple[StagePosition, ...]
    return_flank_support_path: tuple[StagePosition, ...]
    tip_point: StagePosition
    width_m: float
    height_m: float
    confidence: float
    evidence_indices: tuple[int, ...]


class FindCarrierTeeth(Recipe):
    """Measure local carrier teeth from one exact edge and two sentinels."""

    name: ClassVar[str] = "find_carrier_teeth"
    title: ClassVar[str] = "Find carrier teeth"
    category: ClassVar[str] = "survey"
    summary: ClassVar[str] = (
        "Find one carrier edge, classify two sentinels, and sparsely measure local teeth."
    )
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM
    map_mode: ClassVar[bool] = True
    survey_contract_required: ClassVar[bool] = True

    class Params(BaseModel):
        """One R1 child and all bounded sparse-search allocations."""

        model_config = ConfigDict(extra="forbid")

        edge: FindCarrierEdge.Params = Field(
            default_factory=lambda: FindCarrierEdge.Params(max_frames=24, max_bisect=8)
        )
        sentinel_reach_m: float = Field(default=190e-6, gt=0.0, le=500e-6)
        search_half_span_m: float = Field(default=990e-6, gt=0.0, le=2e-3)
        maximum_unresolved_gap_m: float = Field(default=45e-6, ge=5e-6, le=200e-6)
        band_offset_fov_fraction: float = Field(default=0.75, gt=0.5, le=2.0)
        max_flank_bisect: int = Field(default=4, ge=0, le=10)
        max_tip_bisect: int = Field(default=4, ge=0, le=10)
        max_ambiguous_confirmations: int = Field(default=1, ge=0, le=1)
        posterior_cell_count: int = Field(default=512, ge=32, le=2048)
        total_frames: int = Field(default=100, ge=8, le=400)

        @model_validator(mode="after")
        def _reserve_required_sentinel_frames(self) -> FindCarrierTeeth.Params:
            if self.edge.max_frames + 2 > self.total_frames:
                raise ValueError(
                    "total_frames must reserve two sentinel frames after the R1 edge budget"
                )
            return self

    def plan(self, params: FindCarrierTeeth.Params) -> Plan[dict[str, Any]]:
        """Run one retained R1 child, two sentinels, and a sparse tooth band."""
        yield Scope(action="open", label=_PARK_SCOPE_LABEL, touches=_PARK_SCOPE_AXES)
        try:
            contract = _require_contract((yield ReadSurveyContract()))
            stage_limits = yield ReadStageLimits()
            field_of_view_m = _positive_finite(
                (yield Read(axis=Axis.fov())), name="current field of view"
            )
            band_offset_m = params.band_offset_fov_fraction * field_of_view_m
            if params.sentinel_reach_m <= band_offset_m:
                raise RecipeError(
                    "sentinel reach must exceed the tooth band offset at the current field of view"
                )
            admission_stage = yield ReadStage()
            _xy(admission_stage, name="admission Park")
            policy = MotionPolicy(contract)

            edge_result = yield from FindCarrierEdge()._plan_with_retained_frames(
                params.edge,
                restore_origin=False,
                direction_sigma_rad=0.0,
                skip_illegal_probes=True,
                return_exhausted=True,
            )
            retained = list(edge_result.retained)
            r1_retained_count = len(retained)
            frames_used = len(retained)
            if frames_used != int(edge_result.summary["frames_used"]):
                raise RecipeError("R1 retained frames differ from its frame accounting")
            if frames_used > params.total_frames:
                raise RecipeError("R1 exceeded the root tooth-search frame budget")
            if (
                not edge_result.summary.get("edge_found")
                or edge_result.levels is None
                or edge_result.anchor_retained_index is None
                or edge_result.anchor_observation is None
            ):
                result = yield from _r1_fallback_result(
                    retained=retained,
                    levels=edge_result.levels,
                    frames_used=frames_used,
                    fallback_reason=(
                        "r1_search_envelope_exhausted"
                        if edge_result.summary.get("termination") == "survey_envelope_exhausted"
                        else "r1_edge_unresolved"
                    ),
                )
                yield Scope(action="close", label=_PARK_SCOPE_LABEL)
                return result
            if not 0 <= edge_result.anchor_retained_index < len(retained):
                raise RecipeError("R1 returned an anchor outside its retained frame ledger")

            levels = edge_result.levels
            anchor_item = retained[edge_result.anchor_retained_index]
            anchor_frame = anchor_item.pending.frame
            if not _is_verified_zero_scan_rotation(anchor_frame.metadata.scan_rotation_rad):
                result = yield from _r1_fallback_result(
                    retained=retained,
                    levels=levels,
                    frames_used=frames_used,
                    fallback_reason="r1_anchor_scan_rotation_unverified",
                )
                yield Scope(action="close", label=_PARK_SCOPE_LABEL)
                return result
            inward = _unit_direction(
                edge_result.anchor_observation.metal_direction,
                name="R1 metal direction",
            )
            anchor_data = _normalized_data(anchor_frame, params.edge.metal_appearance)
            anchor_offset = yield Compute(
                label="locate exact R1 boundary anchor",
                fn=oriented_boundary_offset,
                args=(anchor_data, levels),
                kwargs={"across": inward},
            )
            center_x, center_y = _xy(anchor_frame.metadata.stage, name="R1 anchor frame")
            offset_m = 0.0 if anchor_offset is None else float(anchor_offset) * field_of_view_m
            anchor = StagePosition(
                x=center_x + offset_m * inward[0],
                y=center_y + offset_m * inward[1],
            )
            tangent = (-inward[1], inward[0])
            seed = LocalBoundarySeed.from_components(
                position=anchor,
                tangent=tangent,
                inward=inward,
                evidence_id=f"r1-anchor:{edge_result.anchor_retained_index}",
            )
            domain = _posterior_domain(
                anchor,
                radius_m=params.search_half_span_m,
                cell_count=params.posterior_cell_count,
                field_of_view_m=field_of_view_m,
                size_px=params.edge.size_px,
            )
            settings = params.edge.scan_settings()
            observations = list(_classify_retained(retained, levels))
            current_stage = anchor_frame.metadata.stage

            def require_legal(position: StagePosition, *, label: str) -> StagePosition:
                decision = policy.decide(
                    position,
                    relative=False,
                    current=current_stage,
                    axis_limits=stage_limits,
                )
                if not decision.allowed:
                    raise _SparseGeometryUnresolved(f"{label}_outside_{decision.reason}")
                return decision.target

            def acquire_at(
                position: StagePosition,
                *,
                probe_role: str,
                purpose: str,
                local_interval: tuple[float | None, float | None] = (None, None),
            ) -> Plan[tuple[np.ndarray, FrameObservation, int]]:
                """Policy-check, archive, classify, and publish a fresh posterior."""
                nonlocal frames_used, current_stage
                legal = require_legal(position, label=probe_role)
                if frames_used >= params.total_frames:
                    raise _SparseBudgetExhausted("the sparse root frame budget is exhausted")
                x_m, y_m = _xy(legal, name=probe_role)
                yield Mark(
                    label="two-sentinel tooth probe",
                    index=frames_used + 1,
                    total=params.total_frames,
                    fields={
                        "x_m": x_m,
                        "y_m": y_m,
                        "probe_role": probe_role,
                        "local_interval_from_m": local_interval[0],
                        "local_interval_to_m": local_interval[1],
                    },
                )
                yield Move(position=legal)
                acquired = yield Acquire(
                    settings=settings,
                    detectors=(params.edge.detector,),
                    purpose="survey",
                )
                frame = _one_frame(acquired)
                receipt = yield StashFrame(
                    prefix=_KEY_PREFIX,
                    frame=frame,
                    return_frame_ref=True,
                )
                retained.append(
                    _RetainedSurveyFrame(
                        pending=PendingSurveyFrame(
                            frame=frame,
                            frame_ref=receipt,
                            purpose=purpose,
                        ),
                        metal_appearance=params.edge.metal_appearance,
                        direction_sigma_rad=0.0,
                    )
                )
                frames_used += 1
                current_stage = frame.metadata.stage
                if not _is_verified_zero_scan_rotation(frame.metadata.scan_rotation_rad):
                    raise _SparseGeometryUnresolved(f"{probe_role}_scan_rotation_unverified")
                data = _normalized_data(frame, params.edge.metal_appearance)
                observation = yield Compute(
                    label="classify two-sentinel probe",
                    fn=classify_frame,
                    args=(data, levels),
                )
                observations.append(observation)
                spatial_inputs = tuple(
                    SpatialSurveyFrame(item.pending.frame, item.metal_appearance)
                    for item in retained
                )
                yield Compute(
                    label="build two-sentinel metal posterior",
                    fn=build_spatial_metal_posterior,
                    args=(spatial_inputs, levels, domain),
                )
                return data, observation, len(retained) - 1

            minus_position, plus_position = sentinel_positions(seed, params.sentinel_reach_m)
            _, minus_observation, _ = yield from acquire_at(
                minus_position,
                probe_role="sentinel_minus",
                purpose="sentinel_minus",
                local_interval=(-params.sentinel_reach_m, 0.0),
            )
            _, plus_observation, _ = yield from acquire_at(
                plus_position,
                probe_role="sentinel_plus",
                purpose="sentinel_plus",
                local_interval=(0.0, params.sentinel_reach_m),
            )
            sentinel_decision = classify_sentinel_pair(
                reduce_frame_class(minus_observation),
                reduce_frame_class(plus_observation),
            )

            local_anchor = anchor
            local_tangent = tangent
            local_outward = (-inward[0], -inward[1])
            main_edge_hypotheses = [
                _MainEdgeHypothesis(
                    label="edge_like",
                    anchor=anchor,
                    tangent=tangent,
                    outward=(-inward[0], -inward[1]),
                )
            ]
            fallback_reason: str | None = None
            decision_resolution = sentinel_decision.kind
            if sentinel_decision.kind == "tooth_flank":
                vacuum_position = (
                    minus_position if sentinel_decision.vacuum_side == "minus" else plus_position
                )
                metal_position = (
                    minus_position if sentinel_decision.metal_side == "minus" else plus_position
                )
                local_outward = _unit_between(anchor, vacuum_position)
                local_tangent = inward
                local_anchor, _flank_candidate = yield from _locate_main_root(
                    anchor,
                    metal_position,
                    outward=local_outward,
                    field_of_view_m=field_of_view_m,
                    levels=levels,
                    max_bisect=params.max_flank_bisect,
                    localization_uncertainty_m=(field_of_view_m / params.edge.size_px),
                    hypothesis="flank_like",
                    acquire_at=acquire_at,
                )
                main_edge_hypotheses = [
                    _MainEdgeHypothesis(
                        label="flank_like",
                        anchor=local_anchor,
                        tangent=local_tangent,
                        outward=local_outward,
                        center_first=False,
                    ),
                    replace(main_edge_hypotheses[0], center_first=False),
                ]
            elif sentinel_decision.kind == "ambiguous":
                if params.max_ambiguous_confirmations:
                    vacuum_sentinel = (
                        minus_position
                        if sentinel_decision.minus_state.value == "vacuum"
                        else plus_position
                    )
                    confirmation = _offset(
                        vacuum_sentinel,
                        inward,
                        params.sentinel_reach_m,
                    )
                    (
                        confirmation_data,
                        confirmation_observation,
                        confirmation_index,
                    ) = yield from acquire_at(
                        confirmation,
                        probe_role="ambiguous_gap_confirmation",
                        purpose="sentinel_confirmation",
                    )
                    confirmation_state = reduce_frame_class(confirmation_observation)
                    local_outward = (-inward[0], -inward[1])
                    local_tangent = tangent
                    if confirmation_state.value == "metal":
                        local_anchor, confirmed_candidate = yield from _locate_main_root(
                            vacuum_sentinel,
                            confirmation,
                            outward=local_outward,
                            field_of_view_m=field_of_view_m,
                            levels=levels,
                            max_bisect=params.max_flank_bisect,
                            localization_uncertainty_m=(field_of_view_m / params.edge.size_px),
                            hypothesis="confirmed_edge_like",
                            acquire_at=acquire_at,
                        )
                        main_edge_hypotheses = [
                            _MainEdgeHypothesis(
                                label="confirmed_edge_like",
                                anchor=local_anchor,
                                tangent=local_tangent,
                                outward=local_outward,
                                initial_candidate=confirmed_candidate,
                            )
                        ]
                        decision_resolution = "overshoot_to_main_edge"
                    elif confirmation_state.value == "edge":
                        confirmation_offset = yield Compute(
                            label="locate confirmed neighboring main edge",
                            fn=oriented_boundary_offset,
                            args=(confirmation_data, levels),
                            kwargs={"across": local_outward},
                        )
                        if confirmation_offset is not None:
                            local_anchor = _offset(
                                confirmation,
                                local_outward,
                                float(confirmation_offset) * field_of_view_m,
                            )
                            main_edge_hypotheses = [
                                _MainEdgeHypothesis(
                                    label="confirmed_edge_like",
                                    anchor=local_anchor,
                                    tangent=local_tangent,
                                    outward=local_outward,
                                    initial_candidate=(
                                        _MainEdgeCandidate(
                                            position=local_anchor,
                                            normal=_unit_direction(
                                                confirmation_observation.metal_direction,
                                                name="confirmed main-edge metal direction",
                                            ),
                                            accepted=False,
                                            reason="reused_confirmation_crossing",
                                            evidence_indices=(confirmation_index,),
                                            localization_uncertainty_m=(
                                                field_of_view_m / params.edge.size_px
                                            ),
                                            normal_alignment=None,
                                            hypothesis="confirmed_edge_like",
                                        )
                                        if confirmation_observation.metal_direction is not None
                                        else None
                                    ),
                                )
                            ]
                            decision_resolution = "overshoot_to_main_edge"
                        else:
                            fallback_reason = "ambiguous_sentinel_pair"
                    else:
                        fallback_reason = "ambiguous_sentinel_pair"
                else:
                    fallback_reason = "ambiguous_sentinel_pair"

            orientation_evidence_indices = tuple(
                dict.fromkeys(
                    (
                        edge_result.anchor_retained_index,
                        *range(r1_retained_count, len(retained)),
                    )
                )
            )

            teeth: list[_MeasuredTooth] = []
            first_tooth_frame: int | None = None
            completed_alongs: list[float] = []
            candidate_ledger: list[_MainEdgeCandidate] = []
            main_edge_fit: _MainEdgeFit | None = None
            try:
                if fallback_reason is None:
                    minimum_baseline_m = max(
                        10.0 * field_of_view_m,
                        5.0 * params.maximum_unresolved_gap_m,
                        params.sentinel_reach_m + field_of_view_m,
                    )
                    for hypothesis in main_edge_hypotheses:
                        hypothesis_candidates, selected_pair = yield from (
                            _search_main_edge_hypothesis(
                                hypothesis,
                                minimum_baseline_m=minimum_baseline_m,
                                search_half_span_m=params.search_half_span_m,
                                band_offset_m=band_offset_m,
                                sentinel_reach_m=params.sentinel_reach_m,
                                field_of_view_m=field_of_view_m,
                                localization_uncertainty_m=(field_of_view_m / params.edge.size_px),
                                levels=levels,
                                max_bisect=params.max_flank_bisect,
                                acquire_at=acquire_at,
                                require_legal=require_legal,
                                policy=policy,
                                stage_limits=stage_limits,
                            )
                        )
                        ledger_offset = len(candidate_ledger)
                        candidate_ledger.extend(hypothesis_candidates)
                        if selected_pair is not None:
                            accepted_indices = [
                                ledger_offset + selected_pair[0],
                                ledger_offset + selected_pair[1],
                            ]
                            main_edge_fit = _fit_main_edge(
                                candidate_ledger,
                                accepted_indices,
                                reference_anchor=anchor,
                                hypothesis=hypothesis.label,
                            )
                            break
                    if main_edge_fit is None:
                        fallback_reason = "main_edge_frame_unresolved"

                if fallback_reason is None and main_edge_fit is not None:
                    local_anchor = main_edge_fit.anchor
                    local_tangent = main_edge_fit.tangent
                    local_outward = main_edge_fit.outward
                    band_origin = _offset(local_anchor, local_outward, band_offset_m)
                    (
                        clipped_start,
                        clipped_end,
                        start_along,
                        end_along,
                    ) = _clip_band(
                        origin=band_origin,
                        tangent=local_tangent,
                        half_span_m=params.search_half_span_m,
                        policy=policy,
                        stage_limits=stage_limits,
                        require_legal=require_legal,
                    )
                    scout_offsets = outward_scout_offsets(
                        start_along,
                        end_along,
                        params.maximum_unresolved_gap_m,
                    )
                    samples: list[_BandSample] = []
                    published_intervals: list[tuple[float, float]] = []
                    for along_m in scout_offsets:
                        position = _position_for_along(
                            along_m,
                            origin=band_origin,
                            tangent=local_tangent,
                            start_along_m=start_along,
                            end_along_m=end_along,
                            clipped_start=clipped_start,
                            clipped_end=clipped_end,
                        )
                        data, observation, evidence_index = yield from acquire_at(
                            position,
                            probe_role="interval_scout",
                            purpose="tooth_band_scout",
                            local_interval=(start_along, end_along),
                        )
                        completed_alongs.append(along_m)
                        samples.append(
                            _BandSample(
                                along_m,
                                position,
                                data,
                                observation,
                                evidence_index,
                            )
                        )
                        for left_vacuum, support, right_vacuum in _bounded_support_runs(samples):
                            candidate_center = sum(item.along_m for item in support) / len(support)
                            if any(
                                lower <= candidate_center <= upper
                                for lower, upper in published_intervals
                            ):
                                continue
                            departure = yield from _measure_flank(
                                left_vacuum,
                                support[0],
                                tangent=local_tangent,
                                field_of_view_m=field_of_view_m,
                                levels=levels,
                                max_bisect=params.max_flank_bisect,
                                localization_uncertainty_m=(field_of_view_m / params.edge.size_px),
                                acquire_at=acquire_at,
                                role="departure_flank",
                            )
                            returning = yield from _measure_flank(
                                right_vacuum,
                                support[-1],
                                tangent=local_tangent,
                                field_of_view_m=field_of_view_m,
                                levels=levels,
                                max_bisect=params.max_flank_bisect,
                                localization_uncertainty_m=(field_of_view_m / params.edge.size_px),
                                acquire_at=acquire_at,
                                role="return_flank",
                            )
                            departure_root = _project_to_line(
                                departure.position,
                                anchor=local_anchor,
                                tangent=local_tangent,
                            )
                            return_root = _project_to_line(
                                returning.position,
                                anchor=local_anchor,
                                tangent=local_tangent,
                            )
                            root_center = _midpoint(departure_root, return_root)
                            tip = yield from _measure_tip(
                                root_center,
                                band_offset_m=band_offset_m,
                                sentinel_reach_m=params.sentinel_reach_m,
                                outward=local_outward,
                                field_of_view_m=field_of_view_m,
                                levels=levels,
                                max_bisect=params.max_tip_bisect,
                                localization_uncertainty_m=(field_of_view_m / params.edge.size_px),
                                acquire_at=acquire_at,
                            )
                            width_m = _distance(departure_root, return_root)
                            height_m = max(
                                0.0,
                                _along(tip.position, origin=root_center, tangent=local_outward),
                            )
                            evidence_indices = tuple(
                                dict.fromkeys(
                                    (
                                        *orientation_evidence_indices,
                                        *(
                                            evidence_index
                                            for candidate_index in main_edge_fit.candidate_indices
                                            for evidence_index in candidate_ledger[
                                                candidate_index
                                            ].evidence_indices
                                        ),
                                        *(item.evidence_index for item in support),
                                        *departure.evidence_indices,
                                        *returning.evidence_indices,
                                        *tip.evidence_indices,
                                    )
                                )
                            )
                            fit_uncertainty_m = (
                                main_edge_fit.localization_uncertainty_m
                                + max(
                                    abs(
                                        _along(
                                            departure_root,
                                            origin=main_edge_fit.anchor,
                                            tangent=main_edge_fit.tangent,
                                        )
                                    ),
                                    abs(
                                        _along(
                                            return_root,
                                            origin=main_edge_fit.anchor,
                                            tangent=main_edge_fit.tangent,
                                        )
                                    ),
                                )
                                * main_edge_fit.angular_uncertainty_rad
                            )
                            teeth.append(
                                _MeasuredTooth(
                                    departure_root=departure_root,
                                    return_root=return_root,
                                    departure_flank_support_path=(
                                        departure_root,
                                        *departure.support_path,
                                    ),
                                    return_flank_support_path=(
                                        return_root,
                                        *returning.support_path,
                                    ),
                                    tip_point=tip.position,
                                    width_m=width_m,
                                    height_m=height_m,
                                    confidence=min(
                                        departure.confidence,
                                        returning.confidence,
                                        tip.confidence,
                                        _confidence_from_uncertainty(
                                            fit_uncertainty_m,
                                            field_of_view_m=field_of_view_m,
                                        ),
                                    ),
                                    evidence_indices=evidence_indices,
                                )
                            )
                            if first_tooth_frame is None:
                                first_tooth_frame = frames_used
                            yield Mark(
                                label="publish measured tooth",
                                index=len(teeth),
                                fields={
                                    "frames_used": frames_used,
                                    "width_m": width_m,
                                    "height_m": height_m,
                                },
                            )
                            lower = min(
                                _along(
                                    departure_root,
                                    origin=local_anchor,
                                    tangent=local_tangent,
                                ),
                                _along(
                                    return_root,
                                    origin=local_anchor,
                                    tangent=local_tangent,
                                ),
                            )
                            upper = max(
                                _along(
                                    departure_root,
                                    origin=local_anchor,
                                    tangent=local_tangent,
                                ),
                                _along(
                                    return_root,
                                    origin=local_anchor,
                                    tangent=local_tangent,
                                ),
                            )
                            published_intervals.append((lower, upper))
                    if not teeth:
                        fallback_reason = "no_resolvable_tooth"
            except _SparseGeometryUnresolved as exc:
                fallback_reason = str(exc)
            except _SparseBudgetExhausted:
                fallback_reason = "sparse_budget_exhausted"

            termination = (
                "dense_fallback_handoff"
                if fallback_reason is not None
                else "sparse_window_complete"
            )
            result = yield from _final_result(
                retained=retained,
                levels=levels,
                teeth=teeth,
                frames_used=frames_used,
                first_tooth_frame=first_tooth_frame,
                termination=termination,
                completed_alongs=completed_alongs,
                sentinel_decision=sentinel_decision,
                decision_resolution=decision_resolution,
                fallback_reason=fallback_reason,
                candidate_ledger=candidate_ledger,
                main_edge_fit=main_edge_fit,
            )
            yield Scope(action="close", label=_PARK_SCOPE_LABEL)
            return result
        except Stopped:
            yield Scope(action="close", label=_PARK_SCOPE_LABEL)
            raise
        except _SparseGeometryUnresolved as exc:
            result = yield from _r1_fallback_result(
                retained=retained,
                levels=levels,
                frames_used=frames_used,
                fallback_reason=str(exc),
            )
            yield Scope(action="close", label=_PARK_SCOPE_LABEL)
            return result
        except Exception:
            yield Scope(action="close", label=_PARK_SCOPE_LABEL)
            raise

    def acquisition_budget(self, params: FindCarrierTeeth.Params) -> int | None:
        return params.total_frames


def _locate_main_root(
    edge_position: StagePosition,
    metal_position: StagePosition,
    *,
    outward: tuple[float, float],
    field_of_view_m: float,
    levels: CarrierLevels,
    max_bisect: int,
    localization_uncertainty_m: float,
    hypothesis: str,
    acquire_at: Any,
) -> Plan[tuple[StagePosition, _MainEdgeCandidate | None]]:
    """Locate a root and retain a directly observed crossing when one was acquired."""
    outer = edge_position
    inner = metal_position
    best = _midpoint(outer, inner)
    for _ in range(max_bisect + 1):
        midpoint = _midpoint(outer, inner)
        data, observation, evidence_index = yield from acquire_at(
            midpoint,
            probe_role="main_edge_root",
            purpose="main_edge_root",
        )
        offset = yield Compute(
            label="locate main-edge root",
            fn=oriented_boundary_offset,
            args=(data, levels),
            kwargs={"across": outward},
        )
        if offset is not None:
            position = _offset(midpoint, outward, float(offset) * field_of_view_m)
            candidate = None
            if observation.metal_direction is not None:
                candidate = _MainEdgeCandidate(
                    position=position,
                    normal=_unit_direction(
                        observation.metal_direction,
                        name="observed main-root metal direction",
                    ),
                    accepted=False,
                    reason="reused_main_root_crossing",
                    evidence_indices=(evidence_index,),
                    localization_uncertainty_m=localization_uncertainty_m,
                    normal_alignment=None,
                    hypothesis=hypothesis,
                )
            return position, candidate
        if observation.klass in (FrameClass.BULK, FrameClass.THIN):
            inner = midpoint
        else:
            outer = midpoint
        best = midpoint
        if _distance(outer, inner) <= _LOCALIZATION_STOP_FOV_FRACTION * field_of_view_m:
            break
    return best, None


def _search_main_edge_hypothesis(
    hypothesis: _MainEdgeHypothesis,
    *,
    minimum_baseline_m: float,
    search_half_span_m: float,
    band_offset_m: float,
    sentinel_reach_m: float,
    field_of_view_m: float,
    localization_uncertainty_m: float,
    levels: CarrierLevels,
    max_bisect: int,
    acquire_at: Any,
    require_legal: Any,
    policy: MotionPolicy,
    stage_limits: Any,
) -> Plan[tuple[list[_MainEdgeCandidate], tuple[int, int] | None]]:
    """Test one seed direction, then discard it after the first real crossing."""
    candidates: list[_MainEdgeCandidate] = []

    def legal_or_none(position: StagePosition) -> StagePosition | None:
        try:
            return require_legal(position, label=f"{hypothesis.label} main-edge probe")
        except RecipeError:
            return None

    candidate_band_origin = _offset(
        hypothesis.anchor,
        hypothesis.outward,
        band_offset_m,
    )
    (
        clipped_start,
        clipped_end,
        start_along_m,
        end_along_m,
    ) = _clip_band(
        origin=candidate_band_origin,
        tangent=hypothesis.tangent,
        half_span_m=search_half_span_m,
        policy=policy,
        stage_limits=stage_limits,
        require_legal=require_legal,
    )

    def clipped_offsets(
        requested: tuple[float, ...],
        *,
        low_m: float,
        high_m: float,
    ) -> tuple[float, ...]:
        offsets: list[float] = []
        for value in requested:
            clipped = min(max(value, low_m), high_m)
            if clipped not in offsets:
                offsets.append(clipped)
        return tuple(offsets)

    first_offsets = clipped_offsets(
        (
            (0.0, minimum_baseline_m, -minimum_baseline_m)
            if hypothesis.center_first
            else (minimum_baseline_m, -minimum_baseline_m)
        ),
        low_m=start_along_m,
        high_m=end_along_m,
    )
    first_sources: tuple[float | None, ...] = (
        ((None,) + first_offsets) if hypothesis.initial_candidate is not None else first_offsets
    )
    for first_source in first_sources:
        if first_source is None:
            assert hypothesis.initial_candidate is not None
            first = replace(
                hypothesis.initial_candidate,
                hypothesis=hypothesis.label,
            )
            first_along_m = 0.0
        else:
            first_along_m = first_source
            scout_position = _position_for_along(
                first_along_m,
                origin=candidate_band_origin,
                tangent=hypothesis.tangent,
                start_along_m=start_along_m,
                end_along_m=end_along_m,
                clipped_start=clipped_start,
                clipped_end=clipped_end,
            )
            data, observation, evidence_index = yield from acquire_at(
                scout_position,
                probe_role="main_edge_scout",
                purpose=f"main_edge_candidate_scout:{hypothesis.label}",
                local_interval=(start_along_m, end_along_m),
            )
            first = yield from _measure_main_edge_candidate(
                _BandSample(
                    first_along_m,
                    scout_position,
                    data,
                    observation,
                    evidence_index,
                ),
                inward=(-hypothesis.outward[0], -hypothesis.outward[1]),
                expected_normal=None,
                sentinel_reach_m=sentinel_reach_m,
                maximum_reach_m=search_half_span_m,
                field_of_view_m=field_of_view_m,
                localization_uncertainty_m=localization_uncertainty_m,
                levels=levels,
                max_bisect=max_bisect,
                acquire_at=acquire_at,
                legal_or_none=legal_or_none,
                hypothesis=hypothesis.label,
            )
        first_index = len(candidates)
        candidates.append(first)
        if first.position is None or first.normal is None:
            continue

        measured_inward = first.normal
        measured_tangent = (-measured_inward[1], measured_inward[0])
        if (
            measured_tangent[0] * hypothesis.tangent[0]
            + measured_tangent[1] * hypothesis.tangent[1]
            < 0.0
        ):
            measured_tangent = (-measured_tangent[0], -measured_tangent[1])
        measured_outward = (-measured_inward[0], -measured_inward[1])
        confirmation_depth_m = sentinel_reach_m
        proof_baseline_m = minimum_baseline_m + 2.0 * localization_uncertainty_m
        second_band_origin = _offset(first.position, measured_outward, band_offset_m)
        (
            second_clipped_start,
            second_clipped_end,
            second_start_along_m,
            second_end_along_m,
        ) = _clip_band(
            origin=second_band_origin,
            tangent=measured_tangent,
            half_span_m=search_half_span_m,
            policy=policy,
            stage_limits=stage_limits,
            require_legal=require_legal,
        )
        second_offsets = clipped_offsets(
            (
                proof_baseline_m,
                -proof_baseline_m,
                2.0 * proof_baseline_m,
                -2.0 * proof_baseline_m,
            ),
            low_m=second_start_along_m,
            high_m=second_end_along_m,
        )
        for second_along_m in second_offsets:
            second_scout_position = _position_for_along(
                second_along_m,
                origin=second_band_origin,
                tangent=measured_tangent,
                start_along_m=second_start_along_m,
                end_along_m=second_end_along_m,
                clipped_start=second_clipped_start,
                clipped_end=second_clipped_end,
            )
            second_data, second_observation, second_evidence_index = yield from acquire_at(
                second_scout_position,
                probe_role="main_edge_scout",
                purpose=f"main_edge_pair_scout:{hypothesis.label}",
                local_interval=(second_start_along_m, second_end_along_m),
            )
            second = yield from _measure_main_edge_candidate(
                _BandSample(
                    second_along_m,
                    second_scout_position,
                    second_data,
                    second_observation,
                    second_evidence_index,
                ),
                inward=measured_inward,
                expected_normal=measured_inward,
                sentinel_reach_m=confirmation_depth_m,
                maximum_reach_m=confirmation_depth_m,
                field_of_view_m=field_of_view_m,
                localization_uncertainty_m=localization_uncertainty_m,
                levels=levels,
                max_bisect=max_bisect,
                acquire_at=acquire_at,
                legal_or_none=legal_or_none,
                hypothesis=hypothesis.label,
            )
            rejection = _main_edge_pair_rejection(
                first,
                second,
                minimum_baseline_m=minimum_baseline_m,
            )
            if rejection is not None:
                candidates.append(replace(second, reason=rejection))
                continue
            assert second.position is not None
            pair_tangent = _unit_between(first.position, second.position)
            (
                first_with_topology,
                first_is_main_edge,
            ) = yield from _classify_main_edge_candidate_topology(
                first,
                tangent=pair_tangent,
                sentinel_reach_m=sentinel_reach_m,
                acquire_at=acquire_at,
                legal_or_none=legal_or_none,
            )
            second, second_is_main_edge = yield from _classify_main_edge_candidate_topology(
                second,
                tangent=pair_tangent,
                sentinel_reach_m=sentinel_reach_m,
                acquire_at=acquire_at,
                legal_or_none=legal_or_none,
            )
            candidates[first_index] = first_with_topology
            second_index = len(candidates)
            candidates.append(second)
            if not first_is_main_edge or not second_is_main_edge:
                continue
            first = first_with_topology
            assert first.normal is not None and second.normal is not None
            alignment = first.normal[0] * second.normal[0] + first.normal[1] * second.normal[1]
            candidates[first_index] = replace(
                first,
                accepted=True,
                reason="accepted_main_edge_pair",
                normal_alignment=alignment,
            )
            candidates[second_index] = replace(
                second,
                accepted=True,
                reason="accepted_main_edge_pair",
                normal_alignment=alignment,
            )
            return candidates, (first_index, second_index)

        candidates[first_index] = replace(first, reason="unpaired_crossing")
    return candidates, None


def _classify_main_edge_candidate_topology(
    candidate: _MainEdgeCandidate,
    *,
    tangent: tuple[float, float],
    sentinel_reach_m: float,
    acquire_at: Any,
    legal_or_none: Any,
) -> Plan[tuple[_MainEdgeCandidate, bool]]:
    """Apply the local ±sentinel topology rule before a crossing can define the frame."""
    assert candidate.position is not None and candidate.normal is not None
    requested_minus = _offset(candidate.position, tangent, -sentinel_reach_m)
    requested_plus = _offset(candidate.position, tangent, sentinel_reach_m)
    minus_position = legal_or_none(requested_minus)
    plus_position = legal_or_none(requested_plus)
    if minus_position is None or plus_position is None:
        return replace(candidate, reason="topology_sentinel_outside_contract"), False
    _, minus_observation, minus_index = yield from acquire_at(
        minus_position,
        probe_role="main_edge_topology_minus",
        purpose=f"main_edge_topology:{candidate.hypothesis}",
        local_interval=(-sentinel_reach_m, 0.0),
    )
    _, plus_observation, plus_index = yield from acquire_at(
        plus_position,
        probe_role="main_edge_topology_plus",
        purpose=f"main_edge_topology:{candidate.hypothesis}",
        local_interval=(0.0, sentinel_reach_m),
    )
    decision = classify_sentinel_pair(
        reduce_frame_class(minus_observation),
        reduce_frame_class(plus_observation),
    )
    evidence_indices = tuple(dict.fromkeys((*candidate.evidence_indices, minus_index, plus_index)))
    if decision.kind != "main_edge":
        return (
            replace(
                candidate,
                reason=f"{decision.kind}_topology",
                evidence_indices=evidence_indices,
            ),
            False,
        )
    return (
        replace(
            candidate,
            reason="main_edge_topology",
            evidence_indices=evidence_indices,
        ),
        True,
    )


def _measure_main_edge_candidate(
    scout: _BandSample,
    *,
    inward: tuple[float, float],
    expected_normal: tuple[float, float] | None,
    sentinel_reach_m: float,
    maximum_reach_m: float,
    field_of_view_m: float,
    localization_uncertainty_m: float,
    levels: CarrierLevels,
    max_bisect: int,
    acquire_at: Any,
    legal_or_none: Any,
    hypothesis: str,
) -> Plan[_MainEdgeCandidate]:
    """Directly localise one crossing; pair validation decides whether it is main edge."""
    evidence = [scout.evidence_index]
    probes = [(scout.position, scout.data, scout.observation)]
    outer: StagePosition | None = None
    inner: StagePosition | None = None
    if scout.observation.klass is FrameClass.EDGE:
        pass
    elif scout.observation.klass is FrameClass.VACUUM:
        outer = scout.position
        search_direction = inward
        seeking_vacuum = False
        probe_role = "main_edge_candidate_inward"
    elif (
        scout.observation.klass in (FrameClass.BULK, FrameClass.THIN)
        and expected_normal is not None
    ):
        inner = scout.position
        search_direction = (-inward[0], -inward[1])
        seeking_vacuum = True
        probe_role = "main_edge_candidate_outward"
    else:
        return _MainEdgeCandidate(
            None,
            None,
            False,
            "scout_unclassified",
            tuple(evidence),
            None,
            None,
            hypothesis,
        )

    if scout.observation.klass is not FrameClass.EDGE:
        reach_m = min(sentinel_reach_m, maximum_reach_m)
        while True:
            requested_probe = _offset(scout.position, search_direction, reach_m)
            probe_position = legal_or_none(requested_probe)
            if probe_position is None:
                return _MainEdgeCandidate(
                    None,
                    None,
                    False,
                    "confirmation_outside_contract",
                    tuple(evidence),
                    None,
                    None,
                    hypothesis,
                )
            data, observation, evidence_index = yield from acquire_at(
                probe_position,
                probe_role=probe_role,
                purpose=f"main_edge_candidate:{hypothesis}",
            )
            evidence.append(evidence_index)
            probes.append((probe_position, data, observation))
            if observation.klass is FrameClass.EDGE:
                break
            if observation.klass is FrameClass.VACUUM:
                outer = probe_position
                if seeking_vacuum:
                    break
            elif observation.klass in (FrameClass.BULK, FrameClass.THIN):
                inner = probe_position
                if not seeking_vacuum:
                    break
            else:
                return _MainEdgeCandidate(
                    None,
                    None,
                    False,
                    "confirmation_unclassified",
                    tuple(evidence),
                    None,
                    None,
                    hypothesis,
                )
            if reach_m >= maximum_reach_m:
                break
            next_reach_m = min(2.0 * reach_m, maximum_reach_m)
            if next_reach_m <= reach_m:
                break
            reach_m = next_reach_m
    probe_position, _probe_data, probe_observation = probes[-1]
    if probe_observation.klass is not FrameClass.EDGE and (outer is None or inner is None):
        return _MainEdgeCandidate(
            None,
            None,
            False,
            "confirmation_did_not_bracket_edge",
            tuple(evidence),
            None,
            None,
            hypothesis,
        )

    for _ in range(max_bisect + 1):
        probe_position, probe_data, probe_observation = probes[-1]
        if probe_observation.klass is FrameClass.EDGE:
            if probe_observation.metal_direction is None:
                return _MainEdgeCandidate(
                    None,
                    None,
                    False,
                    "edge_normal_absent",
                    tuple(evidence),
                    None,
                    None,
                    hypothesis,
                )
            normal = _unit_direction(
                probe_observation.metal_direction,
                name="main-edge candidate metal direction",
            )
            alignment = (
                normal[0] * expected_normal[0] + normal[1] * expected_normal[1]
                if expected_normal is not None
                else None
            )
            offset = yield Compute(
                label="locate main-edge candidate",
                fn=oriented_boundary_offset,
                args=(probe_data, levels),
                kwargs={"across": normal},
            )
            if alignment is not None and alignment < _MAIN_EDGE_NORMAL_ALIGNMENT:
                return _MainEdgeCandidate(
                    probe_position,
                    normal,
                    False,
                    "edge_normal_rejected",
                    tuple(evidence),
                    None,
                    alignment,
                    hypothesis,
                )
            if offset is None:
                return _MainEdgeCandidate(
                    None,
                    normal,
                    False,
                    "edge_localization_failed",
                    tuple(evidence),
                    None,
                    alignment,
                    hypothesis,
                )
            return _MainEdgeCandidate(
                _offset(probe_position, normal, float(offset) * field_of_view_m),
                normal,
                False,
                "provisional_crossing",
                tuple(evidence),
                localization_uncertainty_m,
                alignment,
                hypothesis,
            )

        if probe_observation.klass is FrameClass.VACUUM:
            outer = probe_position
        else:
            inner = probe_position
        if inner is None:
            return _MainEdgeCandidate(
                None,
                None,
                False,
                "non_edge_confirmation_unbracketed",
                tuple(evidence),
                None,
                None,
                hypothesis,
            )
        assert outer is not None and inner is not None
        midpoint = _midpoint(outer, inner)
        data, observation, evidence_index = yield from acquire_at(
            midpoint,
            probe_role="main_edge_candidate_bisection",
            purpose="main_edge_candidate",
        )
        evidence.append(evidence_index)
        probes.append((midpoint, data, observation))

    return _MainEdgeCandidate(
        None,
        None,
        False,
        "no_observed_main_edge",
        tuple(evidence),
        None,
        None,
        hypothesis,
    )


def _main_edge_pair_rejection(
    first: _MainEdgeCandidate,
    second: _MainEdgeCandidate,
    *,
    minimum_baseline_m: float,
) -> str | None:
    """Return the hard-gate failure for two directly observed crossings."""
    if first.position is None or first.normal is None:
        return "first_crossing_unresolved"
    if second.position is None or second.normal is None:
        return second.reason
    normal_alignment = first.normal[0] * second.normal[0] + first.normal[1] * second.normal[1]
    if normal_alignment < _MAIN_EDGE_NORMAL_ALIGNMENT:
        return "pair_normal_disagreement"
    baseline_m = _distance(first.position, second.position)
    if baseline_m < minimum_baseline_m:
        return "pair_baseline_too_short"
    baseline = _unit_between(first.position, second.position)
    maximum_normal_residual = max(
        abs(baseline[0] * first.normal[0] + baseline[1] * first.normal[1]),
        abs(baseline[0] * second.normal[0] + baseline[1] * second.normal[1]),
    )
    if maximum_normal_residual > math.sin(math.radians(35.0)):
        return "pair_baseline_not_tangent"
    return None


def _fit_main_edge(
    candidates: list[_MainEdgeCandidate],
    accepted_indices: list[int],
    *,
    reference_anchor: StagePosition,
    hypothesis: str,
) -> _MainEdgeFit:
    """Fit a local main line from the widest pair of accepted direct candidates."""
    pairs = [
        (left, right)
        for position, left in enumerate(accepted_indices)
        for right in accepted_indices[position + 1 :]
    ]
    left_index, right_index = max(
        pairs,
        key=lambda pair: _distance(
            candidates[pair[0]].position,  # type: ignore[arg-type]
            candidates[pair[1]].position,  # type: ignore[arg-type]
        ),
    )
    left = candidates[left_index]
    right = candidates[right_index]
    assert left.position is not None and right.position is not None
    assert left.normal is not None and right.normal is not None
    assert left.localization_uncertainty_m is not None
    assert right.localization_uncertainty_m is not None
    tangent = _unit_between(left.position, right.position)
    if tangent[0] < 0.0 or (tangent[0] == 0.0 and tangent[1] < 0.0):
        tangent = (-tangent[0], -tangent[1])
    average_inward = _unit_direction(
        (left.normal[0] + right.normal[0], left.normal[1] + right.normal[1]),
        name="paired main-edge inward normal",
    )
    outward = (-tangent[1], tangent[0])
    if outward[0] * average_inward[0] + outward[1] * average_inward[1] > 0.0:
        outward = (-outward[0], -outward[1])
    anchor = _project_to_line(reference_anchor, anchor=left.position, tangent=tangent)
    baseline_m = _distance(left.position, right.position)
    return _MainEdgeFit(
        anchor=anchor,
        tangent=tangent,
        outward=outward,
        localization_uncertainty_m=max(
            left.localization_uncertainty_m,
            right.localization_uncertainty_m,
        ),
        angular_uncertainty_rad=(
            0.5
            * math.acos(
                min(
                    1.0,
                    max(
                        -1.0,
                        left.normal[0] * right.normal[0] + left.normal[1] * right.normal[1],
                    ),
                )
            )
            + (left.localization_uncertainty_m + right.localization_uncertainty_m) / baseline_m
        ),
        candidate_indices=(left_index, right_index),
        hypothesis=hypothesis,
    )


def _measure_flank(
    vacuum: _BandSample,
    metal: _BandSample,
    *,
    tangent: tuple[float, float],
    field_of_view_m: float,
    levels: CarrierLevels,
    max_bisect: int,
    localization_uncertainty_m: float,
    acquire_at: Any,
    role: str,
) -> Plan[_BoundaryMeasurement]:
    """Bisect a vacuum/support pair and locate the flank inside an acquired image."""
    evidence = [vacuum.evidence_index, metal.evidence_index]
    path = [metal.position]
    for sample in (vacuum, metal):
        offset = yield Compute(
            label=f"locate {role}",
            fn=oriented_boundary_offset,
            args=(sample.data, levels),
            kwargs={"across": tangent},
        )
        if offset is not None:
            position = _offset(sample.position, tangent, float(offset) * field_of_view_m)
            return _BoundaryMeasurement(
                position,
                tuple(path),
                tuple(evidence),
                _confidence_from_uncertainty(
                    localization_uncertainty_m,
                    field_of_view_m=field_of_view_m,
                ),
                localization_uncertainty_m,
            )

    vacuum_position = vacuum.position
    metal_position = metal.position
    rounds = 0
    while rounds < max_bisect:
        midpoint = _midpoint(vacuum_position, metal_position)
        data, observation, evidence_index = yield from acquire_at(
            midpoint,
            probe_role=role,
            purpose="flank_bisection",
            local_interval=(vacuum.along_m, metal.along_m),
        )
        rounds += 1
        evidence.append(evidence_index)
        path.append(midpoint)
        offset = yield Compute(
            label=f"locate {role}",
            fn=oriented_boundary_offset,
            args=(data, levels),
            kwargs={"across": tangent},
        )
        if offset is not None:
            position = _offset(midpoint, tangent, float(offset) * field_of_view_m)
            return _BoundaryMeasurement(
                position,
                tuple(path),
                tuple(evidence),
                _confidence_from_uncertainty(
                    localization_uncertainty_m,
                    field_of_view_m=field_of_view_m,
                ),
                localization_uncertainty_m,
            )
        if observation.klass is FrameClass.VACUUM:
            vacuum_position = midpoint
        else:
            metal_position = midpoint
        if (
            _distance(vacuum_position, metal_position)
            <= _LOCALIZATION_STOP_FOV_FRACTION * field_of_view_m
        ):
            break

    midpoint = _midpoint(vacuum_position, metal_position)
    data, _, evidence_index = yield from acquire_at(
        midpoint,
        probe_role=role,
        purpose="flank_measurement",
        local_interval=(vacuum.along_m, metal.along_m),
    )
    evidence.append(evidence_index)
    path.append(midpoint)
    offset = yield Compute(
        label=f"locate {role}",
        fn=oriented_boundary_offset,
        args=(data, levels),
        kwargs={"across": tangent},
    )
    position = (
        midpoint if offset is None else _offset(midpoint, tangent, float(offset) * field_of_view_m)
    )
    uncertainty_m = max(
        localization_uncertainty_m,
        0.5 * _distance(vacuum_position, metal_position),
    )
    return _BoundaryMeasurement(
        position,
        tuple(path),
        tuple(evidence),
        _confidence_from_uncertainty(
            uncertainty_m,
            field_of_view_m=field_of_view_m,
        ),
        uncertainty_m,
    )


def _measure_tip(
    root_center: StagePosition,
    *,
    band_offset_m: float,
    sentinel_reach_m: float,
    outward: tuple[float, float],
    field_of_view_m: float,
    levels: CarrierLevels,
    max_bisect: int,
    localization_uncertainty_m: float,
    acquire_at: Any,
) -> Plan[_BoundaryMeasurement]:
    """Bracket metal-to-vacuum along the observed outward normal and measure the tip."""
    metal_position = _offset(root_center, outward, band_offset_m)
    vacuum_position = _offset(root_center, outward, sentinel_reach_m)
    path = [metal_position]
    evidence: list[int] = []
    data, observation, evidence_index = yield from acquire_at(
        vacuum_position,
        probe_role="tooth_tip",
        purpose="tip_measurement",
        local_interval=(band_offset_m, sentinel_reach_m),
    )
    evidence.append(evidence_index)
    path.append(vacuum_position)
    offset = yield Compute(
        label="locate tooth tip",
        fn=oriented_boundary_offset,
        args=(data, levels),
        kwargs={"across": outward},
    )
    if offset is not None:
        position = _offset(vacuum_position, outward, float(offset) * field_of_view_m)
        return _BoundaryMeasurement(
            position,
            tuple(path),
            tuple(evidence),
            _confidence_from_uncertainty(
                localization_uncertainty_m,
                field_of_view_m=field_of_view_m,
            ),
            localization_uncertainty_m,
        )
    if observation.klass is not FrameClass.VACUUM:
        metal_position = vacuum_position
        vacuum_position = _offset(root_center, outward, 2.0 * sentinel_reach_m)
        data, outer_observation, evidence_index = yield from acquire_at(
            vacuum_position,
            probe_role="tooth_tip_outer",
            purpose="tip_measurement",
            local_interval=(sentinel_reach_m, 2.0 * sentinel_reach_m),
        )
        evidence.append(evidence_index)
        path.append(vacuum_position)
        offset = yield Compute(
            label="locate tooth tip",
            fn=oriented_boundary_offset,
            args=(data, levels),
            kwargs={"across": outward},
        )
        if offset is not None:
            position = _offset(vacuum_position, outward, float(offset) * field_of_view_m)
            return _BoundaryMeasurement(
                position,
                tuple(path),
                tuple(evidence),
                _confidence_from_uncertainty(
                    localization_uncertainty_m,
                    field_of_view_m=field_of_view_m,
                ),
                localization_uncertainty_m,
            )
        if outer_observation.klass is not FrameClass.VACUUM:
            raise _SparseGeometryUnresolved("tip_outer_unresolved")

    for _ in range(max_bisect):
        midpoint = _midpoint(metal_position, vacuum_position)
        data, observation, evidence_index = yield from acquire_at(
            midpoint,
            probe_role="tooth_tip",
            purpose="tip_bisection",
            local_interval=(band_offset_m, sentinel_reach_m),
        )
        evidence.append(evidence_index)
        path.append(midpoint)
        offset = yield Compute(
            label="locate tooth tip",
            fn=oriented_boundary_offset,
            args=(data, levels),
            kwargs={"across": outward},
        )
        if offset is not None:
            position = _offset(midpoint, outward, float(offset) * field_of_view_m)
            return _BoundaryMeasurement(
                position,
                tuple(path),
                tuple(evidence),
                _confidence_from_uncertainty(
                    localization_uncertainty_m,
                    field_of_view_m=field_of_view_m,
                ),
                localization_uncertainty_m,
            )
        if observation.klass is FrameClass.VACUUM:
            vacuum_position = midpoint
        else:
            metal_position = midpoint
    position = _midpoint(metal_position, vacuum_position)
    uncertainty_m = max(
        localization_uncertainty_m,
        0.5 * _distance(metal_position, vacuum_position),
    )
    return _BoundaryMeasurement(
        position,
        tuple(path),
        tuple(evidence),
        _confidence_from_uncertainty(
            uncertainty_m,
            field_of_view_m=field_of_view_m,
        ),
        uncertainty_m,
    )


def _bounded_support_runs(
    samples: list[_BandSample],
) -> tuple[tuple[_BandSample, tuple[_BandSample, ...], _BandSample], ...]:
    """Return observed support runs that have vacuum witnesses on both sides."""
    ordered = sorted(samples, key=lambda sample: sample.along_m)
    runs: list[tuple[_BandSample, tuple[_BandSample, ...], _BandSample]] = []
    index = 0
    while index < len(ordered):
        if ordered[index].observation.klass is FrameClass.VACUUM:
            index += 1
            continue
        start = index
        while (
            index + 1 < len(ordered)
            and ordered[index + 1].observation.klass is not FrameClass.VACUUM
        ):
            index += 1
        end = index
        if (
            start > 0
            and end + 1 < len(ordered)
            and ordered[start - 1].observation.klass is FrameClass.VACUUM
            and ordered[end + 1].observation.klass is FrameClass.VACUUM
        ):
            runs.append((ordered[start - 1], tuple(ordered[start : end + 1]), ordered[end + 1]))
        index += 1
    return tuple(runs)


def _r1_fallback_result(
    *,
    retained: list[_RetainedSurveyFrame],
    levels: CarrierLevels | None,
    frames_used: int,
    fallback_reason: str,
) -> Plan[dict[str, Any]]:
    """Publish an explicit dense handoff without inventing an R1 edge anchor."""
    if levels is None:
        records = ()
        frame_refs = yield Compute(
            label="verify unclassified R1 tooth-search archive",
            fn=verify_pending_survey_frames,
            args=(tuple(item.pending for item in retained),),
        )
    else:
        observations = yield Compute(
            label="classify exhausted R1 tooth-search frames",
            fn=_classify_retained,
            args=(tuple(retained), levels),
        )
        records = yield Compute(
            label="finalise exhausted R1 tooth-search evidence",
            fn=finalise_survey_evidence,
            args=(tuple(item.pending for item in retained), observations),
            kwargs={
                "recipe": FindCarrierTeeth.name,
                "direction_sigma_rad": tuple(
                    0.0 if observation.metal_direction is not None else None
                    for observation in observations
                ),
            },
        )
        frame_refs = tuple(record.frame_ref for record in records)
        if any(frame_ref is None for frame_ref in frame_refs):
            raise RecipeError("exhausted R1 evidence contains a non-archival frame")

    if frames_used != len(retained) or frames_used != len(frame_refs):
        raise RecipeError("exhausted R1 frame and archival accounting differ")
    if len({(ref.key, ref.index) for ref in frame_refs}) != len(frame_refs):
        raise RecipeError("exhausted R1 contains duplicate archival frame identity")

    result = {
        "frames_used": frames_used,
        "first_tooth_frame": None,
        "termination": "dense_fallback_handoff",
        "completed_from_m": None,
        "completed_to_m": None,
        "sentinel_decision": None,
        "teeth": [],
        "fallback_reason": fallback_reason,
        "fallback_frames": 0,
        "main_edge_candidates": [],
        "main_edge_fit": None,
        "classified_evidence_count": len(records),
        "unclassified_archived_frame_count": frames_used - len(records),
        "evidence": [record.model_dump(mode="json") for record in records],
        "frame_refs": [frame_ref.model_dump(mode="json") for frame_ref in frame_refs],
        "archive_series_keys": list(dict.fromkeys(frame_ref.key for frame_ref in frame_refs)),
    }
    json.dumps(result, allow_nan=False, separators=(",", ":"), sort_keys=True)
    return result


def _final_result(
    *,
    retained: list[_RetainedSurveyFrame],
    levels: CarrierLevels,
    teeth: list[_MeasuredTooth],
    frames_used: int,
    first_tooth_frame: int | None,
    termination: str,
    completed_alongs: list[float],
    sentinel_decision: SentinelPairDecision,
    decision_resolution: str,
    fallback_reason: str | None,
    candidate_ledger: list[_MainEdgeCandidate],
    main_edge_fit: _MainEdgeFit | None,
) -> Plan[dict[str, Any]]:
    """Finalise exact archival evidence and build the JSON-only public result."""
    terminal_observations = yield Compute(
        label="classify terminal two-sentinel frames",
        fn=_classify_retained,
        args=(tuple(retained), levels),
    )
    records = yield Compute(
        label="finalise two-sentinel survey evidence",
        fn=finalise_survey_evidence,
        args=(tuple(item.pending for item in retained), terminal_observations),
        kwargs={
            "recipe": FindCarrierTeeth.name,
            "direction_sigma_rad": tuple(
                0.0 if observation.metal_direction is not None else None
                for observation in terminal_observations
            ),
        },
    )
    frame_refs = tuple(record.frame_ref for record in records)
    if any(frame_ref is None for frame_ref in frame_refs):
        raise RecipeError("two-sentinel evidence contains a non-archival frame")
    if len({(ref.key, ref.index) for ref in frame_refs}) != len(frame_refs):
        raise RecipeError("two-sentinel evidence contains duplicate archival frame identity")
    if (
        frames_used != len(retained)
        or frames_used != len(records)
        or frames_used != len(frame_refs)
    ):
        raise RecipeError("two-sentinel frame, evidence, and archival accounting differ")
    evidence_ids = tuple(record.evidence_id for record in records)
    result = {
        "frames_used": frames_used,
        "first_tooth_frame": first_tooth_frame,
        "termination": termination,
        "completed_from_m": min(completed_alongs) if completed_alongs else None,
        "completed_to_m": max(completed_alongs) if completed_alongs else None,
        "sentinel_decision": {
            "kind": sentinel_decision.kind,
            "minus_state": sentinel_decision.minus_state.value,
            "plus_state": sentinel_decision.plus_state.value,
            "metal_side": sentinel_decision.metal_side,
            "vacuum_side": sentinel_decision.vacuum_side,
            "tooth_candidate_sides": list(sentinel_decision.tooth_candidate_sides),
            "requires_confirmation": sentinel_decision.requires_confirmation,
            "resolution": decision_resolution,
        },
        "teeth": [
            {
                "departure_root": tooth.departure_root.model_dump(mode="json"),
                "return_root": tooth.return_root.model_dump(mode="json"),
                "departure_flank_support_path": [
                    point.model_dump(mode="json") for point in tooth.departure_flank_support_path
                ],
                "return_flank_support_path": [
                    point.model_dump(mode="json") for point in tooth.return_flank_support_path
                ],
                "tip_point": tooth.tip_point.model_dump(mode="json"),
                "width_m": tooth.width_m,
                "height_m": tooth.height_m,
                "confidence": tooth.confidence,
                "evidence_ids": [evidence_ids[index] for index in tooth.evidence_indices],
            }
            for tooth in teeth
        ],
        "fallback_reason": fallback_reason,
        "fallback_frames": 0,
        "main_edge_candidates": [
            {
                "position": (
                    candidate.position.model_dump(mode="json")
                    if candidate.position is not None
                    else None
                ),
                "normal": list(candidate.normal) if candidate.normal is not None else None,
                "accepted": candidate.accepted,
                "reason": candidate.reason,
                "normal_alignment": candidate.normal_alignment,
                "localization_uncertainty_m": candidate.localization_uncertainty_m,
                "hypothesis": candidate.hypothesis,
                "evidence_ids": [evidence_ids[index] for index in candidate.evidence_indices],
            }
            for candidate in candidate_ledger
        ],
        "main_edge_fit": (
            {
                "anchor": main_edge_fit.anchor.model_dump(mode="json"),
                "tangent": list(main_edge_fit.tangent),
                "outward": list(main_edge_fit.outward),
                "localization_uncertainty_m": main_edge_fit.localization_uncertainty_m,
                "angular_uncertainty_rad": main_edge_fit.angular_uncertainty_rad,
                "candidate_indices": list(main_edge_fit.candidate_indices),
                "hypothesis": main_edge_fit.hypothesis,
            }
            if main_edge_fit is not None
            else None
        ),
        "evidence": [record.model_dump(mode="json") for record in records],
        "frame_refs": [frame_ref.model_dump(mode="json") for frame_ref in frame_refs],
        "archive_series_keys": list(dict.fromkeys(frame_ref.key for frame_ref in frame_refs)),
    }
    json.dumps(result, allow_nan=False, separators=(",", ":"), sort_keys=True)
    return result


def _classify_retained(
    retained: tuple[_RetainedSurveyFrame, ...] | list[_RetainedSurveyFrame],
    levels: CarrierLevels,
) -> tuple[FrameObservation, ...]:
    return tuple(
        classify_frame(_normalized_data(item.pending.frame, item.metal_appearance), levels)
        for item in retained
    )


def _posterior_domain(
    center: StagePosition,
    *,
    radius_m: float,
    cell_count: int,
    field_of_view_m: float,
    size_px: int,
) -> SpatialInferenceDomain:
    x_m, y_m = _xy(center, name="posterior center")
    cell_size_m = max(2.0 * radius_m / cell_count, field_of_view_m / size_px)
    return SpatialInferenceDomain(x_m, y_m, radius_m, cell_size_m)


def _normalized_data(frame: Frame, metal_appearance: Literal["bright", "dark"]) -> np.ndarray:
    data = np.asarray(frame.data, dtype=np.float64)
    return -data if metal_appearance == "dark" else data


def _one_frame(acquired: Any) -> Frame:
    if not isinstance(acquired, list | tuple) or len(acquired) != 1:
        raise RecipeError("a two-sentinel probe requires exactly one detector frame")
    frame = acquired[0]
    if not isinstance(frame, Frame):
        raise RecipeError("a two-sentinel probe did not return a Frame")
    return frame


def _require_contract(value: SurveyContract | None) -> SurveyContract:
    if value is None:
        raise RecipeError("a survey contract is required for sparse tooth search")
    return value


def _positive_finite(value: float, *, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise RecipeError(f"{name} must be finite and positive")
    return result


def _is_verified_zero_scan_rotation(value: float | None) -> bool:
    return (
        value is not None
        and math.isfinite(value)
        and math.isclose(
            value,
            0.0,
            rel_tol=0.0,
            abs_tol=_SCAN_ROTATION_ZERO_TOLERANCE_RAD,
        )
    )


def _xy(position: StagePosition, *, name: str) -> tuple[float, float]:
    if position.x is None or position.y is None:
        raise RecipeError(f"{name} requires finite XY coordinates")
    x_m, y_m = float(position.x), float(position.y)
    if not math.isfinite(x_m) or not math.isfinite(y_m):
        raise RecipeError(f"{name} requires finite XY coordinates")
    return x_m, y_m


def _unit_direction(
    value: tuple[float, float] | None,
    *,
    name: str,
) -> tuple[float, float]:
    if value is None:
        raise RecipeError(f"{name} is absent")
    x, y = float(value[0]), float(value[1])
    norm = math.hypot(x, y)
    if not math.isfinite(norm) or norm <= 0.0:
        raise RecipeError(f"{name} is not a finite direction")
    return x / norm, y / norm


def _unit_between(start: StagePosition, end: StagePosition) -> tuple[float, float]:
    start_x, start_y = _xy(start, name="direction start")
    end_x, end_y = _xy(end, name="direction end")
    return _unit_direction((end_x - start_x, end_y - start_y), name="stage direction")


def _offset(
    position: StagePosition,
    direction: tuple[float, float],
    distance_m: float,
) -> StagePosition:
    x_m, y_m = _xy(position, name="offset origin")
    return StagePosition(
        x=x_m + distance_m * direction[0],
        y=y_m + distance_m * direction[1],
    )


def _midpoint(left: StagePosition, right: StagePosition) -> StagePosition:
    left_x, left_y = _xy(left, name="midpoint left")
    right_x, right_y = _xy(right, name="midpoint right")
    return StagePosition(x=(left_x + right_x) / 2.0, y=(left_y + right_y) / 2.0)


def _distance(left: StagePosition, right: StagePosition) -> float:
    left_x, left_y = _xy(left, name="distance left")
    right_x, right_y = _xy(right, name="distance right")
    return math.hypot(right_x - left_x, right_y - left_y)


def _along(
    position: StagePosition,
    *,
    origin: StagePosition,
    tangent: tuple[float, float],
) -> float:
    x_m, y_m = _xy(position, name="local position")
    origin_x, origin_y = _xy(origin, name="local origin")
    return (x_m - origin_x) * tangent[0] + (y_m - origin_y) * tangent[1]


def _project_to_line(
    position: StagePosition,
    *,
    anchor: StagePosition,
    tangent: tuple[float, float],
) -> StagePosition:
    return _offset(anchor, tangent, _along(position, origin=anchor, tangent=tangent))


def _clip_band(
    *,
    origin: StagePosition,
    tangent: tuple[float, float],
    half_span_m: float,
    policy: MotionPolicy,
    stage_limits: Any,
    require_legal: Any,
) -> tuple[StagePosition, StagePosition, float, float]:
    """Clip a tangent band once and retain its exact legal endpoint objects."""
    require_legal(origin, label="tooth band origin")
    clipped_start = policy.clip_to_legal_segment(
        _offset(origin, tangent, -half_span_m),
        toward=origin,
        axis_limits=stage_limits,
    )
    clipped_end = policy.clip_to_legal_segment(
        _offset(origin, tangent, half_span_m),
        toward=origin,
        axis_limits=stage_limits,
    )
    if clipped_start is None or clipped_end is None:
        raise RecipeError("the sparse tooth band has no legal survey segment")
    start_along_m = _along(clipped_start, origin=origin, tangent=tangent)
    end_along_m = _along(clipped_end, origin=origin, tangent=tangent)
    if end_along_m <= start_along_m:
        raise RecipeError("the clipped sparse tooth band has no tangent span")
    return clipped_start, clipped_end, start_along_m, end_along_m


def _position_for_along(
    along_m: float,
    *,
    origin: StagePosition,
    tangent: tuple[float, float],
    start_along_m: float,
    end_along_m: float,
    clipped_start: StagePosition,
    clipped_end: StagePosition,
) -> StagePosition:
    """Preserve policy-returned endpoint geometry instead of reconstructing it."""
    if along_m == start_along_m:
        return clipped_start
    if along_m == end_along_m:
        return clipped_end
    return _offset(origin, tangent, along_m)


def _confidence_from_uncertainty(
    uncertainty_m: float,
    *,
    field_of_view_m: float,
) -> float:
    """Map direct localization uncertainty to a finite, non-unit confidence."""
    scale_m = 0.5 * field_of_view_m
    return max(1e-6, min(math.nextafter(1.0, 0.0), math.exp(-uncertainty_m / scale_m)))


__all__ = ["FindCarrierTeeth"]
