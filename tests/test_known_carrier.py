"""Immutable artifacts for known-carrier localization."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from autoacem.analysis import (
    CarrierFrame,
    EdgeAnchor,
    FlankLine,
    MountPoseObservation,
    SurveyEvidence,
    ToothObservation,
    evidence_digest,
)
from autoacem.analysis.carrier import FrameClass
from autoacem.instrument.types import StagePosition
from autoacem.observation.records import FrameRef

_UM = 1e-6
_DIGEST = "7f" * 32


def _line(x_m: float, y_m: float) -> FlankLine:
    return FlankLine(
        point=StagePosition(x=x_m, y=y_m),
        direction_x=0.0,
        direction_y=1.0,
    )


def _tooth(
    *,
    center_x_m: float = 100.0 * _UM,
    evidence_ids: tuple[str, ...] = ("edge-map:12", "edge-map:13"),
) -> ToothObservation:
    return ToothObservation(
        center=StagePosition(x=center_x_m, y=200.0 * _UM),
        left_flank=_line(center_x_m - 30.0 * _UM, 200.0 * _UM),
        right_flank=_line(center_x_m + 30.0 * _UM, 200.0 * _UM),
        width_m=60.0 * _UM,
        truncated=False,
        evidence_ids=evidence_ids,
    )


def _evidence(*, purpose: str = "survey") -> SurveyEvidence:
    return SurveyEvidence(
        evidence_id="edge-map:12",
        position=StagePosition(x=100.0 * _UM, y=200.0 * _UM),
        field_of_view_m=22.4 * _UM,
        size_px=256,
        detector="DF-S",
        dwell_time_s=1e-6,
        classification=FrameClass.EDGE,
        vacuum_fraction=0.4,
        bulk_fraction=0.5,
        thin_fraction=0.1,
        inward_x=0.0,
        inward_y=-1.0,
        direction_sigma_rad=math.radians(1.0),
        recipe="map_carrier_edge",
        purpose=purpose,
        frame_ref=FrameRef(
            key="edge-map-0001",
            index=12,
            archival=True,
            shape=(256, 256),
            dtype="uint16",
        ),
    )


def _frame() -> CarrierFrame:
    first = EdgeAnchor(
        position=StagePosition(x=0.0, y=0.0),
        inward_x=0.0,
        inward_y=-1.0,
        position_sigma_m=0.5 * _UM,
        direction_sigma_rad=math.radians(0.5),
        direction_source="edge_frame",
        evidence_id="edge-search:1",
    )
    second = first.model_copy(
        update={
            "position": StagePosition(x=1_000.0 * _UM, y=0.0),
            "evidence_id": "edge-search:2",
        }
    )
    return CarrierFrame.from_anchors(
        first,
        second,
        max_normal_disagreement_rad=math.radians(2.0),
        max_tangent_normal_error_rad=math.radians(2.0),
    )


def _pose_payload() -> dict:
    first_tooth = _tooth()
    second_tooth = _tooth(
        center_x_m=300.0 * _UM,
        evidence_ids=("edge-map:14", "edge-map:15"),
    )
    return {
        "profile_name": "measured-10gm04",
        "profile_fingerprint": _DIGEST,
        "translation_x_m": 25.0 * _UM,
        "translation_y_m": -30.0 * _UM,
        "theta_rad": math.radians(30.0),
        "translation_sigma_x_m": 2.0 * _UM,
        "translation_sigma_y_m": 3.0 * _UM,
        "theta_sigma_rad": math.radians(0.2),
        "carrier_frame": _frame().model_dump(),
        "matched_teeth": [first_tooth.model_dump(), second_tooth.model_dump()],
        "residual_rms_m": 0.8 * _UM,
        "residual_max_m": 1.3 * _UM,
        "residual_limit_m": 2.0 * _UM,
        "residual_decision": "accepted",
        "residual_gate_fingerprint": _DIGEST,
        "ambiguity_margin": 4.0,
        "ambiguity_decision": "accepted",
        "evidence_ids": (
            "edge-search:1",
            "edge-search:2",
            "edge-map:12",
            "edge-map:13",
            "edge-map:14",
            "edge-map:15",
        ),
        "evidence_digest": evidence_digest((_evidence(),)),
        "survey_contract_digest": _DIGEST,
        "inference_model_fingerprint": _DIGEST,
    }


def test_tooth_observation_keeps_centres_and_flanks_in_two_dimensions() -> None:
    """A rotated tooth is points and directed lines, never an x-only record."""
    tooth = _tooth()

    assert tooth.center.model_dump() == {"x": 100.0 * _UM, "y": 200.0 * _UM,
                                         "z": None, "alpha": None, "beta": None}
    assert tooth.left_flank.point.y == pytest.approx(200.0 * _UM)
    assert tooth.right_flank.point.x == pytest.approx(130.0 * _UM)
    assert tooth.width_m == pytest.approx(60.0 * _UM)


def test_survey_evidence_digest_changes_when_raw_provenance_changes() -> None:
    """Later likelihood models can distinguish a changed action provenance."""
    evidence = _evidence()
    changed = evidence.model_copy(update={"purpose": "witness"})

    assert evidence_digest((evidence,)) != evidence_digest((changed,))
    assert evidence.inward_y == pytest.approx(-1.0)
    assert evidence.frame_ref is not None


def test_survey_evidence_requires_a_replayable_frame_or_sufficient_statistic() -> None:
    """A terminal class label alone cannot support a revised likelihood model."""
    payload = _evidence().model_dump()
    payload["frame_ref"] = None

    with pytest.raises(ValidationError, match="frame_ref"):
        SurveyEvidence.model_validate(payload)


def test_survey_evidence_rejects_an_ephemeral_frame_without_sufficient_statistics() -> None:
    """An archival pointer is required unless replay facts survive independently."""
    payload = _evidence().model_dump()
    payload["frame_ref"]["archival"] = False

    with pytest.raises(ValidationError, match="archival"):
        SurveyEvidence.model_validate(payload)


def test_mount_pose_observation_carries_gates_and_is_immutable() -> None:
    """A publishable pose binds the profile, fit quality, and raw evidence."""
    observation = MountPoseObservation.model_validate(_pose_payload())

    assert observation.publishable is True
    assert observation.profile_name == "measured-10gm04"
    assert len(observation.matched_teeth) == 2
    assert observation.carrier_frame.first_anchor.evidence_id == "edge-search:1"
    assert observation.evidence_digest == evidence_digest((_evidence(),))
    with pytest.raises(ValidationError, match="frozen"):
        observation.theta_rad = 0.0


def test_an_ambiguous_pose_cannot_be_marked_publishable() -> None:
    """A close competing registration remains evidence, not calibration data."""
    payload = _pose_payload() | {
        "ambiguity_margin": 0.1,
        "ambiguity_decision": "ambiguous",
        "publishable": True,
    }

    with pytest.raises(ValidationError, match="publishable"):
        MountPoseObservation.model_validate(payload)


def test_high_residual_cannot_pass_the_explicit_residual_gate() -> None:
    """A declared accepted ambiguity cannot override failed geometric residuals."""
    payload = _pose_payload() | {
        "residual_rms_m": 3.0 * _UM,
        "residual_max_m": 4.0 * _UM,
        "residual_limit_m": 2.0 * _UM,
        "residual_decision": "accepted",
    }

    with pytest.raises(ValidationError, match="residual"):
        MountPoseObservation.model_validate(payload)


def test_publishable_pose_requires_two_teeth_and_a_two_anchor_frame_link() -> None:
    """One tooth is not enough to resolve phase into a calibration pose."""
    payload = _pose_payload()
    payload["matched_teeth"] = [_tooth().model_dump()]

    with pytest.raises(ValidationError, match="two matched teeth"):
        MountPoseObservation.model_validate(payload)

    payload = _pose_payload()
    payload.pop("carrier_frame")
    with pytest.raises(ValidationError, match="carrier_frame"):
        MountPoseObservation.model_validate(payload)
