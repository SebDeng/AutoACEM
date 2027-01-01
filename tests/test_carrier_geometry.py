"""Contracts for a provisional carrier coordinate frame."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from autoacem.analysis import CarrierFrame, EdgeAnchor
from autoacem.instrument.types import StagePosition

_UM = 1e-6


def _anchor(
    x_m: float,
    y_m: float,
    *,
    inward_x: float,
    inward_y: float,
    source: str = "edge_frame",
    evidence_id: str = "edge-search:1",
) -> EdgeAnchor:
    return EdgeAnchor(
        position=StagePosition(x=x_m, y=y_m),
        inward_x=inward_x,
        inward_y=inward_y,
        position_sigma_m=0.5 * _UM,
        direction_sigma_rad=math.radians(0.5),
        direction_source=source,
        evidence_id=evidence_id,
    )


def test_two_oriented_anchors_make_a_right_handed_provisional_frame() -> None:
    """A rotated line keeps a stage-frame 2-D basis and its uncertainty."""
    theta = math.radians(30.0)
    tangent = (math.cos(theta), math.sin(theta))
    outward = (-math.sin(theta), math.cos(theta))
    first = _anchor(
        100.0 * _UM,
        -200.0 * _UM,
        inward_x=-outward[0],
        inward_y=-outward[1],
        source="straddle",
        evidence_id="edge-search:1",
    )
    second = _anchor(
        first.position.x + 1_000.0 * _UM * tangent[0],
        first.position.y + 1_000.0 * _UM * tangent[1],
        inward_x=-outward[0],
        inward_y=-outward[1],
        evidence_id="edge-search:2",
    )

    frame = CarrierFrame.from_anchors(
        first,
        second,
        max_normal_disagreement_rad=math.radians(2.0),
        max_tangent_normal_error_rad=math.radians(2.0),
    )

    assert frame.provisional is True
    assert (frame.tangent_x, frame.tangent_y) == pytest.approx(tangent, abs=1e-12)
    assert (frame.outward_x, frame.outward_y) == pytest.approx(outward, abs=1e-12)
    assert frame.tangent_x * frame.outward_y - frame.tangent_y * frame.outward_x > 0.0
    assert frame.baseline_m == pytest.approx(1_000.0 * _UM)
    assert frame.anchor_position_sigma_m == pytest.approx(math.sqrt(0.5) * _UM)
    assert frame.angular_sigma_rad > 0.0

    probe = frame.stage_at(along_m=250.0 * _UM, outward_m=80.0 * _UM)
    assert frame.coordinates_of(probe) == pytest.approx((250.0 * _UM, 80.0 * _UM))


def test_edge_anchor_requires_a_unit_oriented_metal_normal() -> None:
    """A scale-bearing image gradient cannot silently become a normal."""
    with pytest.raises(ValidationError, match="unit"):
        _anchor(0.0, 0.0, inward_x=0.2, inward_y=-0.2)


def test_carrier_frame_rejects_coincident_anchors() -> None:
    """Two copies of one local boundary do not determine a tangent."""
    first = _anchor(0.0, 0.0, inward_x=0.0, inward_y=-1.0)
    second = _anchor(0.0, 0.0, inward_x=0.0, inward_y=-1.0)

    with pytest.raises(ValueError, match="coincident"):
        CarrierFrame.from_anchors(
            first,
            second,
            max_normal_disagreement_rad=math.radians(2.0),
            max_tangent_normal_error_rad=math.radians(2.0),
        )


def test_carrier_frame_rejects_anchors_with_disagreeing_local_normals() -> None:
    """Two boundary observations facing different metal sides are not one line."""
    first = _anchor(0.0, 0.0, inward_x=0.0, inward_y=-1.0)
    second = _anchor(1_000.0 * _UM, 0.0, inward_x=1.0, inward_y=0.0)

    with pytest.raises(ValueError, match="normal disagreement"):
        CarrierFrame.from_anchors(
            first,
            second,
            max_normal_disagreement_rad=math.radians(2.0),
            max_tangent_normal_error_rad=math.radians(2.0),
        )


def test_carrier_frame_rejects_a_line_tilted_against_both_local_normals() -> None:
    """A tip/base displacement cannot be erased by fitting a line through it."""
    first = _anchor(0.0, 0.0, inward_x=0.0, inward_y=-1.0)
    second = _anchor(1_000.0 * _UM, 100.0 * _UM, inward_x=0.0, inward_y=-1.0)

    with pytest.raises(ValueError, match="tangent disagreement"):
        CarrierFrame.from_anchors(
            first,
            second,
            max_normal_disagreement_rad=math.radians(2.0),
            max_tangent_normal_error_rad=math.radians(2.0),
        )


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        ("baseline", "baseline_m"),
        ("basis", "tangent"),
        ("normal", "normal_disagreement_rad"),
        ("coincident", "coincident"),
    ],
)
def test_direct_carrier_frame_construction_revalidates_anchor_derived_values(
    mutate: str,
    match: str,
) -> None:
    """A serialized frame cannot fabricate the two-anchor safety diagnostics."""
    first = _anchor(0.0, 0.0, inward_x=0.0, inward_y=-1.0, evidence_id="edge-search:1")
    second = _anchor(
        1_000.0 * _UM,
        0.0,
        inward_x=0.0,
        inward_y=-1.0,
        evidence_id="edge-search:2",
    )
    payload = CarrierFrame.from_anchors(
        first,
        second,
        max_normal_disagreement_rad=math.radians(2.0),
        max_tangent_normal_error_rad=math.radians(2.0),
    ).model_dump()
    if mutate == "baseline":
        payload["baseline_m"] = 800.0 * _UM
    elif mutate == "basis":
        payload.update(
            tangent_x=0.0,
            tangent_y=1.0,
            outward_x=-1.0,
            outward_y=0.0,
        )
    elif mutate == "normal":
        payload["normal_disagreement_rad"] = math.radians(1.0)
    else:
        payload["second_anchor"]["position"] = payload["first_anchor"]["position"]

    with pytest.raises(ValidationError, match=match):
        CarrierFrame.model_validate(payload)
