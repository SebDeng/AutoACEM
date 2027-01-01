"""Immutable configuration models and pure safety policy for carrier surveys."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .instrument.types import StagePosition


class CircleXY(BaseModel):
    """A radial stage envelope in absolute XY coordinates."""

    model_config = ConfigDict(frozen=True)

    center_x_m: float
    center_y_m: float
    radius_m: float = Field(gt=0)

    @field_validator("center_x_m", "center_y_m", "radius_m")
    @classmethod
    def _must_be_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("must be finite")
        return value


class SurveyBudgetPolicy(BaseModel):
    """The bounded acquisition budget available to a survey workflow."""

    model_config = ConfigDict(frozen=True)

    default_total_frames: int = Field(gt=0)
    maximum_total_frames: int = Field(gt=0)

    @model_validator(mode="after")
    def _default_must_fit_maximum(self) -> SurveyBudgetPolicy:
        if self.default_total_frames > self.maximum_total_frames:
            raise ValueError("default_total_frames must not exceed maximum_total_frames")
        return self


class SurveyCostModelConfig(BaseModel):
    """A named, provenance-carrying model for survey-time estimates."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    stop_s: float = Field(ge=0)
    stage_speed_m_s: float = Field(gt=0)
    provenance: str = Field(min_length=1)

    @field_validator("stop_s", "stage_speed_m_s")
    @classmethod
    def _must_be_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("must be finite")
        return value


class SurveyContract(BaseModel):
    """The immutable, site-owned contract for survey safety and budgeting."""

    model_config = ConfigDict(frozen=True)

    revision: str = Field(min_length=1)
    stage_envelope: CircleXY
    budget: SurveyBudgetPolicy
    cost_models: tuple[SurveyCostModelConfig, ...] = ()

    @model_validator(mode="after")
    def _cost_model_names_must_be_unique(self) -> SurveyContract:
        names = [model.name for model in self.cost_models]
        if len(names) != len(set(names)):
            raise ValueError("cost_models must have unique names")
        return self

    @classmethod
    def for_testing(cls, radius_m: float = 990e-6) -> SurveyContract:
        """Build a minimal contract for policy-focused tests."""
        return cls(
            revision="testing-v1",
            stage_envelope=CircleXY(center_x_m=0.0, center_y_m=0.0, radius_m=radius_m),
            budget=SurveyBudgetPolicy(default_total_frames=80, maximum_total_frames=400),
        )


def contract_digest(contract: SurveyContract) -> str:
    """Return the SHA-256 identity of a contract's canonical JSON form."""
    canonical = json.dumps(
        contract.model_dump(mode="json"),
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class MotionDecision(BaseModel):
    """The fully resolved destination and the policy decision for one move."""

    model_config = ConfigDict(frozen=True)

    allowed: bool
    reason: Literal["allowed", "survey_envelope", "axis_limit", "unknown_xy"]
    target: StagePosition
    radius_m: float | None = None


class MotionPolicy:
    """Resolve a stage move and test it against a configured survey contract."""

    def __init__(self, contract: SurveyContract) -> None:
        self._contract = contract

    def decide(
        self,
        position: StagePosition,
        *,
        relative: bool,
        current: StagePosition,
        axis_limits: Mapping[str, tuple[float, float]],
    ) -> MotionDecision:
        """Return an effect-free decision for the destination of one move."""
        target = self._resolve_target(position, relative=relative, current=current)
        return self._check_target(target, axis_limits=axis_limits)

    def clip_to_legal_segment(
        self,
        target: StagePosition,
        *,
        toward: StagePosition,
        axis_limits: Mapping[str, tuple[float, float]],
        iterations: int = 64,
    ) -> StagePosition | None:
        """Return the furthest legal point from ``toward`` toward ``target``.

        Survey workflows use this instead of reimplementing the configured
        envelope's geometry. The legal region is convex, so bisection over the
        segment finds the policy boundary for both radial and axis constraints.
        """
        if not self.decide(
            toward,
            relative=False,
            current=toward,
            axis_limits=axis_limits,
        ).allowed:
            return None
        target_decision = self.decide(
            target,
            relative=False,
            current=toward,
            axis_limits=axis_limits,
        )
        if target_decision.allowed:
            return target_decision.target

        legal = toward
        refused = target
        for _ in range(iterations):
            midpoint = StagePosition(
                x=(float(legal.x) + float(refused.x)) / 2.0,
                y=(float(legal.y) + float(refused.y)) / 2.0,
            )
            decision = self.decide(
                midpoint,
                relative=False,
                current=toward,
                axis_limits=axis_limits,
            )
            if decision.allowed:
                legal = decision.target
            else:
                refused = midpoint
        return legal

    @staticmethod
    def _resolve_target(
        position: StagePosition, *, relative: bool, current: StagePosition
    ) -> StagePosition:
        resolved: dict[str, float | None] = {}
        for axis in ("x", "y", "z", "alpha", "beta"):
            requested = getattr(position, axis)
            existing = getattr(current, axis)
            if requested is None:
                resolved[axis] = existing
            elif relative:
                resolved[axis] = requested + existing if existing is not None else None
            else:
                resolved[axis] = requested
        return StagePosition(**resolved)

    def _check_target(
        self,
        target: StagePosition,
        *,
        axis_limits: Mapping[str, tuple[float, float]],
    ) -> MotionDecision:
        if target.x is None or target.y is None:
            return MotionDecision(allowed=False, reason="unknown_xy", target=target)
        if not math.isfinite(target.x) or not math.isfinite(target.y):
            return MotionDecision(allowed=False, reason="unknown_xy", target=target)

        envelope = self._contract.stage_envelope
        radius_m = math.hypot(target.x - envelope.center_x_m, target.y - envelope.center_y_m)
        if radius_m > envelope.radius_m:
            return MotionDecision(
                allowed=False,
                reason="survey_envelope",
                target=target,
                radius_m=radius_m,
            )

        for axis, (lower, upper) in axis_limits.items():
            value = getattr(target, axis, None)
            if value is not None and not lower <= value <= upper:
                return MotionDecision(
                    allowed=False,
                    reason="axis_limit",
                    target=target,
                    radius_m=radius_m,
                )
        return MotionDecision(allowed=True, reason="allowed", target=target, radius_m=radius_m)


__all__ = [
    "CircleXY",
    "MotionDecision",
    "MotionPolicy",
    "SurveyBudgetPolicy",
    "SurveyContract",
    "SurveyCostModelConfig",
    "contract_digest",
]
