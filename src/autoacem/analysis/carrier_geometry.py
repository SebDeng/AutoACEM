"""Typed geometry for provisional carrier-frame localization.

The first two edge anchors establish a useful coordinate frame for a survey,
but they do not prove that the observed line is the carrier's flat edge: two
co-linear tooth tips remain indistinguishable at this stage. The type keeps
that limitation explicit through ``provisional=True`` and through the raw
anchor evidence and uncertainty it carries.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..instrument.types import StagePosition

_UNIT_TOLERANCE = 1e-6
_DERIVED_REL_TOLERANCE = 1e-9
_DERIVED_ABS_TOLERANCE = 1e-12


def _require_xy(point: StagePosition, *, name: str) -> tuple[float, float]:
    """Return a finite two-dimensional stage point or reject the incomplete one."""
    if point.x is None or point.y is None:
        raise ValueError(f"{name} requires finite stage x and y coordinates")
    x, y = float(point.x), float(point.y)
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError(f"{name} requires finite stage x and y coordinates")
    return x, y


def _require_finite(value: float, *, name: str, nonnegative: bool = False) -> float:
    value = float(value)
    if not math.isfinite(value) or (nonnegative and value < 0.0):
        qualifier = "a finite non-negative" if nonnegative else "a finite"
        raise ValueError(f"{name} requires {qualifier} value")
    return value


def _unit_vector(x: float, y: float, *, name: str) -> tuple[float, float]:
    x = _require_finite(x, name=f"{name}_x")
    y = _require_finite(y, name=f"{name}_y")
    norm = math.hypot(x, y)
    if not math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=_UNIT_TOLERANCE):
        raise ValueError(f"{name} must be a unit vector")
    return x, y


def _angle_between(ax: float, ay: float, bx: float, by: float) -> float:
    """Return the unsigned angle between two already-normalized vectors."""
    return math.acos(max(-1.0, min(1.0, ax * bx + ay * by)))


def _derived_equal(actual: float, expected: float) -> bool:
    """Compare a serialized diagnostic with its anchor-derived value."""
    return math.isclose(
        actual,
        expected,
        rel_tol=_DERIVED_REL_TOLERANCE,
        abs_tol=_DERIVED_ABS_TOLERANCE,
    )


def _anchor_derived_values(first: EdgeAnchor, second: EdgeAnchor) -> dict[str, float]:
    """Derive the only valid frame and diagnostics from two raw anchors."""
    first_x, first_y = _require_xy(first.position, name="first edge anchor")
    second_x, second_y = _require_xy(second.position, name="second edge anchor")
    dx, dy = second_x - first_x, second_y - first_y
    baseline_m = math.hypot(dx, dy)
    if baseline_m <= 0.0:
        raise ValueError("carrier-frame anchors are coincident")

    tangent_x, tangent_y = dx / baseline_m, dy / baseline_m
    outward_x, outward_y = -tangent_y, tangent_x
    # The two tangent signs name the same line. Keep the one whose outward
    # normal points opposite the first anchor's inward (bulk-metal) normal.
    if outward_x * -first.inward_x + outward_y * -first.inward_y < 0.0:
        tangent_x, tangent_y = -tangent_x, -tangent_y
        outward_x, outward_y = -outward_x, -outward_y

    normal_disagreement_rad = _angle_between(
        first.inward_x,
        first.inward_y,
        second.inward_x,
        second.inward_y,
    )
    tangent_normal_error_rad = max(
        math.asin(min(1.0, abs(tangent_x * first.inward_x + tangent_y * first.inward_y))),
        math.asin(min(1.0, abs(tangent_x * second.inward_x + tangent_y * second.inward_y))),
    )
    cross_track_residual_m = max(
        abs(dx * first.inward_x + dy * first.inward_y),
        abs(dx * second.inward_x + dy * second.inward_y),
    )
    anchor_position_sigma_m = math.hypot(
        first.position_sigma_m,
        second.position_sigma_m,
    )
    position_angle_sigma_rad = anchor_position_sigma_m / baseline_m
    direction_angle_sigma_rad = math.hypot(
        first.direction_sigma_rad,
        second.direction_sigma_rad,
    ) / 2.0
    return {
        "origin_x": first_x,
        "origin_y": first_y,
        "tangent_x": tangent_x,
        "tangent_y": tangent_y,
        "outward_x": outward_x,
        "outward_y": outward_y,
        "baseline_m": baseline_m,
        "anchor_position_sigma_m": anchor_position_sigma_m,
        "angular_sigma_rad": math.hypot(
            position_angle_sigma_rad,
            direction_angle_sigma_rad,
        ),
        "normal_disagreement_rad": normal_disagreement_rad,
        "tangent_normal_error_rad": tangent_normal_error_rad,
        "cross_track_residual_m": cross_track_residual_m,
    }


class EdgeAnchor(BaseModel):
    """One local, oriented boundary measurement in stage coordinates.

    ``inward`` points from vacuum toward bulk metal. A frame-local normal and
    a vacuum-to-metal straddling pair have different provenance and uncertainty,
    so callers must preserve which one supplied the direction instead of
    reducing both to anonymous x/y scalars.
    """

    model_config = ConfigDict(frozen=True)

    position: StagePosition
    inward_x: float
    inward_y: float
    position_sigma_m: float = Field(gt=0.0)
    direction_sigma_rad: float = Field(ge=0.0)
    direction_source: Literal["edge_frame", "straddle"]
    evidence_id: str = Field(min_length=1)

    @model_validator(mode="after")
    def _valid_anchor(self) -> EdgeAnchor:
        _require_xy(self.position, name="edge anchor position")
        _unit_vector(self.inward_x, self.inward_y, name="inward direction")
        _require_finite(self.position_sigma_m, name="position_sigma_m")
        _require_finite(
            self.direction_sigma_rad,
            name="direction_sigma_rad",
            nonnegative=True,
        )
        if not self.evidence_id.strip():
            raise ValueError("edge anchor evidence_id must not be blank")
        return self


class CarrierFrame(BaseModel):
    """A right-handed, two-anchor frame that remains explicitly provisional."""

    model_config = ConfigDict(frozen=True)

    origin: StagePosition
    tangent_x: float
    tangent_y: float
    #: Unit normal toward vacuum and the post band, not into bulk metal.
    outward_x: float
    outward_y: float
    first_anchor: EdgeAnchor
    second_anchor: EdgeAnchor
    baseline_m: float = Field(gt=0.0)
    #: Combined two-anchor transverse localization uncertainty.
    anchor_position_sigma_m: float = Field(gt=0.0)
    angular_sigma_rad: float = Field(ge=0.0)
    normal_disagreement_rad: float = Field(ge=0.0, le=math.pi)
    tangent_normal_error_rad: float = Field(ge=0.0, le=math.pi / 2.0)
    cross_track_residual_m: float = Field(ge=0.0)
    max_normal_disagreement_rad: float = Field(ge=0.0, le=math.pi)
    max_tangent_normal_error_rad: float = Field(ge=0.0, le=math.pi / 2.0)
    #: Two anchors cannot prove that a line is the flat edge of the carrier.
    provisional: Literal[True] = True

    @model_validator(mode="after")
    def _valid_frame(self) -> CarrierFrame:
        _require_xy(self.origin, name="carrier-frame origin")
        tangent_x, tangent_y = _unit_vector(
            self.tangent_x,
            self.tangent_y,
            name="carrier-frame tangent",
        )
        outward_x, outward_y = _unit_vector(
            self.outward_x,
            self.outward_y,
            name="carrier-frame outward normal",
        )
        if not math.isclose(
            tangent_x * outward_x + tangent_y * outward_y,
            0.0,
            rel_tol=0.0,
            abs_tol=_UNIT_TOLERANCE,
        ):
            raise ValueError("carrier-frame tangent and outward normal must be orthogonal")
        if tangent_x * outward_y - tangent_y * outward_x <= 0.0:
            raise ValueError("carrier-frame tangent and outward normal must be right-handed")
        for name in (
            "baseline_m",
            "anchor_position_sigma_m",
            "angular_sigma_rad",
            "normal_disagreement_rad",
            "tangent_normal_error_rad",
            "cross_track_residual_m",
            "max_normal_disagreement_rad",
            "max_tangent_normal_error_rad",
        ):
            _require_finite(getattr(self, name), name=name, nonnegative=True)
        derived = _anchor_derived_values(self.first_anchor, self.second_anchor)
        if self.first_anchor.evidence_id == self.second_anchor.evidence_id:
            raise ValueError("carrier-frame anchors must have distinct evidence_id values")
        origin_x, origin_y = _require_xy(self.origin, name="carrier-frame origin")
        if not (
            _derived_equal(origin_x, derived["origin_x"])
            and _derived_equal(origin_y, derived["origin_y"])
        ):
            raise ValueError("carrier-frame origin must equal the first edge anchor")
        for name in (
            "tangent_x",
            "tangent_y",
            "outward_x",
            "outward_y",
            "baseline_m",
            "anchor_position_sigma_m",
            "angular_sigma_rad",
            "normal_disagreement_rad",
            "tangent_normal_error_rad",
            "cross_track_residual_m",
        ):
            if not _derived_equal(getattr(self, name), derived[name]):
                raise ValueError(f"carrier-frame {name} must match its two anchors")
        if self.normal_disagreement_rad > self.max_normal_disagreement_rad:
            raise ValueError(
                "carrier-frame normal disagreement exceeds the allowed tolerance"
            )
        if self.tangent_normal_error_rad > self.max_tangent_normal_error_rad:
            raise ValueError(
                "carrier-frame tangent disagreement with local normals exceeds the "
                "allowed tolerance"
            )
        return self

    @property
    def angle_rad(self) -> float:
        """Stage-frame bearing of the carrier tangent."""
        return math.atan2(self.tangent_y, self.tangent_x)

    @property
    def inward_x(self) -> float:
        """The bulk-metal normal implied by this frame."""
        return -self.outward_x

    @property
    def inward_y(self) -> float:
        """The bulk-metal normal implied by this frame."""
        return -self.outward_y

    def stage_at(self, *, along_m: float, outward_m: float) -> StagePosition:
        """Convert carrier-frame coordinates to an absolute stage position."""
        along_m = _require_finite(along_m, name="along_m")
        outward_m = _require_finite(outward_m, name="outward_m")
        origin_x, origin_y = _require_xy(self.origin, name="carrier-frame origin")
        return StagePosition(
            x=origin_x + along_m * self.tangent_x + outward_m * self.outward_x,
            y=origin_y + along_m * self.tangent_y + outward_m * self.outward_y,
        )

    def coordinates_of(self, point: StagePosition) -> tuple[float, float]:
        """Convert an absolute stage point into this frame's along/outward pair."""
        origin_x, origin_y = _require_xy(self.origin, name="carrier-frame origin")
        point_x, point_y = _require_xy(point, name="carrier-frame point")
        dx, dy = point_x - origin_x, point_y - origin_y
        return (
            dx * self.tangent_x + dy * self.tangent_y,
            dx * self.outward_x + dy * self.outward_y,
        )

    @classmethod
    def from_anchors(
        cls,
        first: EdgeAnchor,
        second: EdgeAnchor,
        *,
        max_normal_disagreement_rad: float,
        max_tangent_normal_error_rad: float,
    ) -> CarrierFrame:
        """Build a provisional frame only when two local boundary claims agree.

        The line through two points has zero fit residual by definition. The
        meaningful checks therefore compare it back to both independently
        measured inward normals; a tip/base pairing tilts the line against its
        local normals and is rejected rather than normalized into a false pose.
        """
        max_normal_disagreement_rad = _require_finite(
            max_normal_disagreement_rad,
            name="max_normal_disagreement_rad",
            nonnegative=True,
        )
        max_tangent_normal_error_rad = _require_finite(
            max_tangent_normal_error_rad,
            name="max_tangent_normal_error_rad",
            nonnegative=True,
        )
        derived = _anchor_derived_values(first, second)
        if derived["normal_disagreement_rad"] > max_normal_disagreement_rad:
            raise ValueError(
                "carrier-frame normal disagreement exceeds the allowed tolerance"
            )
        if derived["tangent_normal_error_rad"] > max_tangent_normal_error_rad:
            raise ValueError(
                "carrier-frame tangent disagreement with local normals exceeds the "
                "allowed tolerance"
            )
        return cls(
            origin=first.position,
            tangent_x=derived["tangent_x"],
            tangent_y=derived["tangent_y"],
            outward_x=derived["outward_x"],
            outward_y=derived["outward_y"],
            first_anchor=first,
            second_anchor=second,
            baseline_m=derived["baseline_m"],
            anchor_position_sigma_m=derived["anchor_position_sigma_m"],
            angular_sigma_rad=derived["angular_sigma_rad"],
            normal_disagreement_rad=derived["normal_disagreement_rad"],
            tangent_normal_error_rad=derived["tangent_normal_error_rad"],
            cross_track_residual_m=derived["cross_track_residual_m"],
            max_normal_disagreement_rad=max_normal_disagreement_rad,
            max_tangent_normal_error_rad=max_tangent_normal_error_rad,
        )


__all__ = ["CarrierFrame", "EdgeAnchor"]
