"""Rotation-native policy for sparse two-sentinel carrier searches.

The policy in this module is deliberately independent of a carrier model.  It
only reduces the detector's per-frame classification to the three states used
by the sparse search and applies the fixed two-sentinel truth table.  Geometry
is represented in stage coordinates, so the local boundary tangent carries
the seating rotation without any site-specific angle or profile.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Literal

from ..instrument.types import StagePosition
from .carrier import FrameClass, FrameObservation

_Side = Literal["minus", "plus"]
_DecisionKind = Literal["tooth_flank", "main_edge", "ambiguous"]
_VECTOR_TOLERANCE = 1e-6


class SentinelState(str, Enum):
    """Detector state used by the sparse sentinel policy."""

    VACUUM = "vacuum"
    METAL = "metal"
    EDGE = "edge"


@dataclass(frozen=True)
class LocalBoundarySeed:
    """A measured boundary point and its local stage-coordinate frame.

    ``tangent`` points along the observed boundary and ``inward`` points into
    the observed metal side.  Both vectors are two-dimensional, unit vectors.
    The vectors are kept as supplied (rather than silently normalised) so a
    caller cannot lose evidence of a malformed detector-derived frame.
    """

    position: StagePosition
    tangent: tuple[float, float]
    inward: tuple[float, float]
    evidence_id: str

    @classmethod
    def from_components(
        cls,
        *,
        position: StagePosition,
        tangent: tuple[float, float],
        inward: tuple[float, float],
        evidence_id: str,
    ) -> LocalBoundarySeed:
        """Construct and validate a local boundary frame."""
        tangent_values = _as_vector(tangent, name="tangent")
        inward_values = _as_vector(inward, name="inward")
        _validate_position(position)
        _validate_unit(tangent_values, name="tangent")
        _validate_unit(inward_values, name="inward")
        dot = tangent_values[0] * inward_values[0] + tangent_values[1] * inward_values[1]
        if not math.isclose(dot, 0.0, abs_tol=_VECTOR_TOLERANCE):
            raise ValueError("tangent and inward vectors must be orthogonal")
        if not isinstance(evidence_id, str):
            raise TypeError("evidence_id must be a string")
        return cls(
            position=position,
            tangent=tangent_values,
            inward=inward_values,
            evidence_id=evidence_id,
        )

    def __post_init__(self) -> None:
        """Keep direct dataclass construction subject to the same checks."""
        tangent = _as_vector(self.tangent, name="tangent")
        inward = _as_vector(self.inward, name="inward")
        _validate_position(self.position)
        _validate_unit(tangent, name="tangent")
        _validate_unit(inward, name="inward")
        dot = tangent[0] * inward[0] + tangent[1] * inward[1]
        if not math.isclose(dot, 0.0, abs_tol=_VECTOR_TOLERANCE):
            raise ValueError("tangent and inward vectors must be orthogonal")
        if not isinstance(self.evidence_id, str):
            raise TypeError("evidence_id must be a string")
        object.__setattr__(self, "tangent", tangent)
        object.__setattr__(self, "inward", inward)


@dataclass(frozen=True)
class SentinelPairDecision:
    """Interpretation of the two sentinel states under the exact policy table."""

    kind: _DecisionKind
    minus_state: SentinelState
    plus_state: SentinelState
    metal_side: _Side | None
    vacuum_side: _Side | None
    tooth_candidate_sides: tuple[_Side, ...]
    requires_confirmation: bool


def reduce_frame_class(value: FrameClass | FrameObservation | SentinelState) -> SentinelState:
    """Reduce a frame classification to vacuum, metal, or edge.

    Bulk and thin are both metal for topology.  An observation is accepted as
    a convenience for plan code that retains detector evidence alongside its
    classification; no confidence or posterior is consulted here.
    """
    if isinstance(value, SentinelState):
        return value
    if isinstance(value, FrameObservation):
        value = value.klass
    if not isinstance(value, FrameClass):
        raise TypeError("value must be a FrameClass, FrameObservation, or SentinelState")
    if value is FrameClass.VACUUM:
        return SentinelState.VACUUM
    if value in (FrameClass.BULK, FrameClass.THIN):
        return SentinelState.METAL
    if value is FrameClass.EDGE:
        return SentinelState.EDGE
    raise ValueError(f"unsupported frame class: {value!r}")


def classify_sentinel_pair(minus: SentinelState, plus: SentinelState) -> SentinelPairDecision:
    """Apply the sparse search's nine-row two-sentinel truth table."""
    minus = _as_state(minus, name="minus")
    plus = _as_state(plus, name="plus")
    table: dict[tuple[SentinelState, SentinelState], SentinelPairDecision] = {
        (SentinelState.METAL, SentinelState.VACUUM): SentinelPairDecision(
            "tooth_flank", minus, plus, "minus", "plus", (), False
        ),
        (SentinelState.VACUUM, SentinelState.METAL): SentinelPairDecision(
            "tooth_flank", minus, plus, "plus", "minus", (), False
        ),
        (SentinelState.EDGE, SentinelState.EDGE): SentinelPairDecision(
            "main_edge", minus, plus, None, None, (), False
        ),
        (SentinelState.METAL, SentinelState.METAL): SentinelPairDecision(
            "main_edge", minus, plus, None, None, ("minus", "plus"), False
        ),
        (SentinelState.EDGE, SentinelState.METAL): SentinelPairDecision(
            "main_edge", minus, plus, "plus", None, ("plus",), False
        ),
        (SentinelState.METAL, SentinelState.EDGE): SentinelPairDecision(
            "main_edge", minus, plus, "minus", None, ("minus",), False
        ),
        (SentinelState.VACUUM, SentinelState.VACUUM): SentinelPairDecision(
            "ambiguous", minus, plus, None, None, (), True
        ),
        (SentinelState.EDGE, SentinelState.VACUUM): SentinelPairDecision(
            "ambiguous", minus, plus, None, "plus", (), True
        ),
        (SentinelState.VACUUM, SentinelState.EDGE): SentinelPairDecision(
            "ambiguous", minus, plus, None, "minus", (), True
        ),
    }
    return table[(minus, plus)]


def sentinel_positions(
    seed: LocalBoundarySeed, sentinel_reach_m: float
) -> tuple[StagePosition, StagePosition]:
    """Return ``p - reach*t`` and ``p + reach*t`` in stage coordinates."""
    if not isinstance(seed, LocalBoundarySeed):
        raise TypeError("seed must be a LocalBoundarySeed")
    _validate_positive_finite(sentinel_reach_m, name="sentinel_reach_m")
    assert seed.position.x is not None and seed.position.y is not None
    tx, ty = seed.tangent
    x, y = seed.position.x, seed.position.y
    return (
        StagePosition(x=x - sentinel_reach_m * tx, y=y - sentinel_reach_m * ty),
        StagePosition(x=x + sentinel_reach_m * tx, y=y + sentinel_reach_m * ty),
    )


def outward_scout_offsets(
    low_m: float, high_m: float, maximum_gap_m: float
) -> tuple[float, ...]:
    """Return depth-first offsets covering a legal interval: out one side, then the other.

    The proposal sequence starts at zero (clipped to the interval when zero
    is outside it), walks positive multiples of the requested maximum gap to
    the high endpoint, then walks negative multiples to the low endpoint.
    Each proposal is clipped to ``[low_m, high_m]``; duplicate clipped values
    are removed.  The final values are the exact legal endpoints, and sorted
    neighbouring offsets are never separated by more than ``maximum_gap_m``.

    The offset SET carries every coverage guarantee, so it is identical to
    the nearest-first alternating proposal this replaced; only the visit
    ORDER changed.  Alternation crossed the whole covered span on every step
    — stage travel quadratic in the band span — where this order changes
    direction once and travels at most twice the span.  The cost accepted in
    exchange: a budget exhausted mid-band leaves the second side unvisited
    instead of thinning both sides evenly, and the caller's completed
    interval reports exactly that.
    """
    _validate_finite(low_m, name="low_m")
    _validate_finite(high_m, name="high_m")
    if low_m > high_m:
        raise ValueError("low_m must not exceed high_m")
    _validate_positive_finite(maximum_gap_m, name="maximum_gap_m")

    def clip(value: float) -> float:
        return min(max(value, low_m), high_m)

    proposals: list[float] = []

    def add(value: float) -> None:
        value = clip(value)
        if value not in proposals:
            proposals.append(value)

    add(0.0)
    if high_m > 0.0:
        for index in range(1, math.ceil(high_m / maximum_gap_m) + 1):
            add(index * maximum_gap_m)
    add(high_m)
    if low_m < 0.0:
        for index in range(1, math.ceil(-low_m / maximum_gap_m) + 1):
            add(-index * maximum_gap_m)
    add(low_m)
    return tuple(proposals)


def _as_state(value: SentinelState, *, name: str) -> SentinelState:
    if isinstance(value, SentinelState):
        return value
    try:
        return SentinelState(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a SentinelState") from exc


def _as_vector(value: tuple[float, float], *, name: str) -> tuple[float, float]:
    try:
        if len(value) != 2:
            raise ValueError
        result = (float(value[0]), float(value[1]))
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError(f"{name} must contain exactly two finite numbers") from exc
    if not all(math.isfinite(component) for component in result):
        raise ValueError(f"{name} must contain exactly two finite numbers")
    return result


def _validate_position(position: StagePosition) -> None:
    if not isinstance(position, StagePosition):
        raise TypeError("position must be a StagePosition")
    if position.x is None or position.y is None:
        raise ValueError("position must contain finite x and y coordinates")
    if not math.isfinite(position.x) or not math.isfinite(position.y):
        raise ValueError("position x and y coordinates must be finite")


def _validate_unit(vector: tuple[float, float], *, name: str) -> None:
    norm = math.hypot(*vector)
    if not math.isclose(norm, 1.0, rel_tol=_VECTOR_TOLERANCE, abs_tol=_VECTOR_TOLERANCE):
        raise ValueError(f"{name} must be a unit vector")


def _validate_finite(value: float, *, name: str) -> None:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _validate_positive_finite(value: float, *, name: str) -> None:
    _validate_finite(value, name=name)
    if value <= 0.0:
        raise ValueError(f"{name} must be greater than zero")


__all__ = [
    "LocalBoundarySeed",
    "SentinelPairDecision",
    "SentinelState",
    "classify_sentinel_pair",
    "outward_scout_offsets",
    "reduce_frame_class",
    "sentinel_positions",
]
