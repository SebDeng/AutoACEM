"""Construct a provisional carrier frame from two independent edge searches.

This recipe deliberately does not publish a mount pose.  Two exactly
co-linear tooth tips can satisfy the same two-anchor geometry as the flat
carrier edge, so only later teeth/gap evidence and profile registration may
resolve that ambiguity into a pose.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

from pydantic import BaseModel, Field, model_validator

from ..analysis import CarrierFrame, EdgeAnchor
from ..errors import RecipeError
from ..instrument.types import OpticalMode, StagePosition
from ..plans import (
    Axis,
    Move,
    Plan,
    Read,
    ReadStage,
    ReadStageLimits,
    ReadSurveyContract,
    Scope,
    Stopped,
)
from ..survey_contract import MotionPolicy
from .engine import Recipe
from .find_carrier_edge import (
    FindCarrierEdge,
    _FindCarrierEdgePlanResult,
    _RetainedSurveyFrame,
)

_FIRST_EVIDENCE_ID = "find-carrier-frame:first-edge"
_SECOND_EVIDENCE_ID = "find-carrier-frame:second-edge"
_PARK_SCOPE_LABEL = "find-carrier-frame park"
_PARK_SCOPE_AXES = (Axis.stage("x", restore="step"), Axis.stage("y", restore="step"))
_MIN_EDGE_WALK_PROBES = 2


@dataclass(frozen=True)
class _TwoEdgeBootstrapResult:
    """Private two-R1 handoff with exact replayable survey evidence."""

    first: _FindCarrierEdgePlanResult
    second: _FindCarrierEdgePlanResult
    anchors: tuple[EdgeAnchor, EdgeAnchor]
    baseline_seed_m: float
    current_stage: StagePosition
    retained: tuple[_RetainedSurveyFrame, ...]
    frames_used: int


class FindCarrierFrame(Recipe):
    """Find two agreeing edge anchors and return a provisional frame, not a mount pose."""

    name: ClassVar[str] = "find_carrier_frame"
    title: ClassVar[str] = "Find a provisional carrier frame"
    category: ClassVar[str] = "survey"
    summary: ClassVar[str] = (
        "Search two oriented edge anchors and return a provisional carrier frame, not a mount pose."
    )
    optical_mode: ClassVar[OpticalMode] = OpticalMode.STEM
    map_mode: ClassVar[bool] = True
    survey_contract_required: ClassVar[bool] = True

    class Params(BaseModel):
        """Two independently budgeted searches and their geometry gate."""

        first_edge: FindCarrierEdge.Params = Field(default_factory=FindCarrierEdge.Params)
        second_edge: FindCarrierEdge.Params = Field(default_factory=FindCarrierEdge.Params)
        #: Requested separation of the two child search parks along the first
        #: measured edge tangent.  It is clipped to the contract, never sent
        #: to the stage unexamined.
        baseline_m: float = Field(
            default=400e-6,
            gt=0.0,
            le=2e-3,
            json_schema_extra={"unit": "m", "scale": "um"},
        )
        #: A clip that cannot preserve this much separation does not create a
        #: weak two-anchor frame; it stops before launching child two.
        minimum_baseline_m: float = Field(
            default=300e-6,
            gt=0.0,
            le=2e-3,
            json_schema_extra={"unit": "m", "scale": "um"},
        )
        #: Explicitly declared image-direction uncertainty.  FindCarrierEdge
        #: reports a direction, not a calibrated precision claim.
        direction_sigma_rad: float = Field(
            default=math.radians(15.0),
            ge=0.0,
            le=math.pi / 2.0,
            json_schema_extra={"unit": "rad", "scale": "deg"},
        )
        #: One geometric acceptance tolerance for both local-normal agreement
        #: and line-vs-normal agreement.
        agreement_tolerance_rad: float = Field(
            default=math.radians(30.0),
            ge=0.0,
            le=math.pi / 2.0,
            json_schema_extra={"unit": "rad", "scale": "deg"},
        )
        #: The parent ledger bound across both nested searches.
        total_frames: int = Field(default=160, ge=8, le=400)

        @model_validator(mode="after")
        def _children_and_baseline_must_fit(self) -> FindCarrierFrame.Params:
            if self.minimum_baseline_m > self.baseline_m:
                raise ValueError("minimum_baseline_m must not exceed baseline_m")
            for label, child in (
                ("first_edge", self.first_edge),
                ("second_edge", self.second_edge),
            ):
                if child.max_frames - child.max_bisect < _MIN_EDGE_WALK_PROBES:
                    raise ValueError(
                        f"{label} must reserve at least {_MIN_EDGE_WALK_PROBES} walk probes "
                        "after max_bisect to observe vacuum and edge evidence"
                    )
            allocated = self.first_edge.max_frames + self.second_edge.max_frames
            if allocated > self.total_frames:
                raise ValueError("the two child edge-search frame allocations exceed total_frames")
            return self

    def plan(self, params: FindCarrierFrame.Params) -> Plan[dict[str, Any]]:
        """Run two independent anchors, with parent-owned parking restoration.

        Each child restores to the seed it read for itself. The parent owns a
        step-restored x/y scope before any movement, so the driver restores the
        original operator park on normal completion, failure, cooperative stop,
        and a non-injectable driver abort.
        """
        yield Scope(action="open", label=_PARK_SCOPE_LABEL, touches=_PARK_SCOPE_AXES)
        try:
            bootstrap = yield from _collect_two_edge_bootstrap(
                params,
                restore_child_origins=True,
            )
            first_anchor, second_anchor = bootstrap.anchors
            frame = CarrierFrame.from_anchors(
                first_anchor,
                second_anchor,
                max_normal_disagreement_rad=params.agreement_tolerance_rad,
                max_tangent_normal_error_rad=params.agreement_tolerance_rad,
            )
            baseline_anchor_m = frame.baseline_m
            if baseline_anchor_m < params.minimum_baseline_m:
                raise RecipeError(
                    "the returned anchor baseline is shorter than minimum_baseline_m; "
                    "the two searches did not establish a sufficiently separated carrier frame"
                )

            first_result = {**bootstrap.first.summary, "evidence_id": _FIRST_EVIDENCE_ID}
            second_result = {**bootstrap.second.summary, "evidence_id": _SECOND_EVIDENCE_ID}

            summary = {
                "carrier_frame": frame.model_dump(mode="json"),
                "first_edge": first_result,
                "second_edge": second_result,
                "baseline_requested_m": params.baseline_m,
                "baseline_seed_m": bootstrap.baseline_seed_m,
                "baseline_anchor_m": baseline_anchor_m,
                "total_frames": bootstrap.frames_used,
                "unused_frames": params.total_frames - bootstrap.frames_used,
                "frame_budget": params.total_frames,
                "provisional": True,
                "pose_semantics": (
                    "provisional carrier frame only; two co-linear tooth tips remain "
                    "ambiguous and cannot publish a mount pose"
                ),
            }
            yield Scope(action="close", label=_PARK_SCOPE_LABEL)
            return summary
        except Stopped:
            yield Scope(action="close", label=_PARK_SCOPE_LABEL)
            raise
        except Exception:
            yield Scope(action="close", label=_PARK_SCOPE_LABEL)
            raise

    def acquisition_budget(self, params: FindCarrierFrame.Params) -> int | None:
        return params.total_frames


def _collect_two_edge_bootstrap(
    params: FindCarrierFrame.Params,
    *,
    restore_child_origins: bool,
) -> Plan[_TwoEdgeBootstrapResult]:
    """Collect two independent R1 results without applying the strict frame gate."""
    current_fov = yield Read(axis=Axis.fov())
    fov_m = _finite_positive(current_fov, name="current field of view")
    contract = yield ReadSurveyContract()
    stage_limits = yield ReadStageLimits()
    if contract is None:
        raise RecipeError("a survey contract is required to place the second edge search")

    first = yield from FindCarrierEdge()._plan_with_retained_frames(
        params.first_edge,
        restore_origin=restore_child_origins,
        direction_sigma_rad=params.direction_sigma_rad,
    )
    first_anchor = _edge_anchor(
        first.summary,
        fov_m=fov_m,
        direction_sigma_rad=params.direction_sigma_rad,
        evidence_id=_FIRST_EVIDENCE_ID,
        label="first",
    )

    tangent_x = -first_anchor.inward_y
    tangent_y = first_anchor.inward_x
    first_x = float(first_anchor.position.x)
    first_y = float(first_anchor.position.y)
    requested_seed = StagePosition(
        x=first_x + params.baseline_m * tangent_x,
        y=first_y + params.baseline_m * tangent_y,
    )
    second_seed = MotionPolicy(contract).clip_to_legal_segment(
        requested_seed,
        toward=first_anchor.position,
        axis_limits=stage_limits,
    )
    if second_seed is None or second_seed.x is None or second_seed.y is None:
        raise RecipeError(
            "the configured survey region cannot legally reach a second edge-search park"
        )
    baseline_seed_m = math.hypot(
        float(second_seed.x) - first_x,
        float(second_seed.y) - first_y,
    )
    if baseline_seed_m < params.minimum_baseline_m:
        raise RecipeError(
            "the legal tangent baseline is shorter than minimum_baseline_m; "
            "re-park or lower the minimum before launching the second edge search"
        )

    yield Move(position=StagePosition(x=float(second_seed.x), y=float(second_seed.y)))
    second = yield from FindCarrierEdge()._plan_with_retained_frames(
        params.second_edge,
        restore_origin=restore_child_origins,
        direction_sigma_rad=params.direction_sigma_rad,
    )
    second_anchor = _edge_anchor(
        second.summary,
        fov_m=fov_m,
        direction_sigma_rad=params.direction_sigma_rad,
        evidence_id=_SECOND_EVIDENCE_ID,
        label="second",
    )
    current_stage = yield ReadStage()
    first_frames = _frames_used(first.summary, label="first")
    second_frames = _frames_used(second.summary, label="second")
    frames_used = first_frames + second_frames
    if frames_used > params.total_frames:
        raise RecipeError("the two child edge searches exceeded the parent total_frames allocation")
    return _TwoEdgeBootstrapResult(
        first=first,
        second=second,
        anchors=(first_anchor, second_anchor),
        baseline_seed_m=baseline_seed_m,
        current_stage=current_stage,
        retained=(*first.retained, *second.retained),
        frames_used=frames_used,
    )


def _finite_positive(value: Any, *, name: str) -> float:
    """Normalize a driver reply only when it is a usable positive scalar."""
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise RecipeError(f"{name} is unavailable") from exc
    if not math.isfinite(normalized) or normalized <= 0.0:
        raise RecipeError(f"{name} must be a finite positive value")
    return normalized


def _edge_anchor(
    summary: Mapping[str, Any],
    *,
    fov_m: float,
    direction_sigma_rad: float,
    evidence_id: str,
    label: str,
) -> EdgeAnchor:
    """Turn the child result into explicit, conservative anchor evidence."""
    if not summary.get("edge_found"):
        raise RecipeError(f"the {label} edge search did not anchor")
    metal_dx = summary.get("metal_dx")
    metal_dy = summary.get("metal_dy")
    if metal_dx is None or metal_dy is None:
        raise RecipeError(
            f"the {label} edge search did not report both metal-direction components; "
            "a carrier frame cannot be inferred safely"
        )
    inward_x = _finite_positive_or_negative(metal_dx, name=f"{label} metal_dx")
    inward_y = _finite_positive_or_negative(metal_dy, name=f"{label} metal_dy")
    norm = math.hypot(inward_x, inward_y)
    if norm <= 0.0:
        raise RecipeError(f"the {label} edge search reported a zero metal direction")
    anchor_x = _finite_positive_or_negative(summary.get("anchor_x_m"), name=f"{label} anchor_x_m")
    anchor_y = _finite_positive_or_negative(summary.get("anchor_y_m"), name=f"{label} anchor_y_m")
    try:
        return EdgeAnchor(
            position=StagePosition(x=anchor_x, y=anchor_y),
            inward_x=inward_x / norm,
            inward_y=inward_y / norm,
            # The child gives only an edge-frame centre.  Half a current FOV
            # is conservative for its location and is deliberately visible in
            # the payload rather than silently upgraded to a sub-FOV claim.
            position_sigma_m=fov_m / 2.0,
            direction_sigma_rad=direction_sigma_rad,
            direction_source="edge_frame",
            evidence_id=evidence_id,
        )
    except ValueError as exc:
        raise RecipeError(f"the {label} edge anchor is invalid: {exc}") from exc


def _finite_positive_or_negative(value: Any, *, name: str) -> float:
    """Return a finite scalar while allowing ordinary signed stage coordinates."""
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise RecipeError(f"{name} is unavailable") from exc
    if not math.isfinite(normalized):
        raise RecipeError(f"{name} must be finite")
    return normalized


def _frames_used(summary: Mapping[str, Any], *, label: str) -> int:
    """Read child accounting without accepting a missing or fractional count."""
    value = summary.get("frames_used")
    if isinstance(value, bool):
        raise RecipeError(f"the {label} edge search frames_used must be an integer")
    try:
        frames = int(value)
    except (TypeError, ValueError) as exc:
        raise RecipeError(f"the {label} edge search did not report frames_used") from exc
    if frames < 0 or frames != value:
        raise RecipeError(f"the {label} edge search frames_used must be a non-negative integer")
    return frames


__all__ = ["FindCarrierFrame"]
