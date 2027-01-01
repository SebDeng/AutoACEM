"""Pure known-profile registration tests with no recipe or twin driver."""

from __future__ import annotations

import hashlib
import math
import re

import pytest

from autoacem.adapters.twin_samples import (
    GridProfile,
    HalfGridSample,
    grid_profile,
    grid_profile_digest,
)
from autoacem.analysis import (
    CarrierFrame,
    EdgeAnchor,
    FlankLine,
    SurveyEvidence,
    ToothObservation,
    evidence_digest,
)
from autoacem.analysis.carrier import FrameClass
from autoacem.analysis.known_carrier import register_known_profile
from autoacem.instrument.types import StagePosition
from autoacem.survey_contract import SurveyContract, contract_digest

_UM = 1e-6
_SURVEY_CONTRACT = SurveyContract.for_testing(radius_m=2.0e-3)


def _stage_at(
    profile: GridProfile,
    *,
    theta_rad: float,
    translation_x_m: float,
    translation_y_m: float,
    profile_x_m: float,
    profile_y_m: float,
) -> StagePosition:
    """Independent measured-profile coordinate -> mounted-stage transform."""
    cosine = math.cos(theta_rad)
    sine = math.sin(theta_rad)
    y_from_disc_m = profile_y_m - profile.chord_offset_m
    return StagePosition(
        x=cosine * profile_x_m - sine * y_from_disc_m + translation_x_m,
        y=sine * profile_x_m + cosine * y_from_disc_m + translation_y_m,
    )


def _frame(
    profile: GridProfile,
    *,
    theta_rad: float,
    translation_x_m: float,
    translation_y_m: float,
    edge_profile_x_m: float,
) -> CarrierFrame:
    """A two-anchor edge frame whose origin has a deliberately unknown phase."""
    outward_x = -math.sin(theta_rad)
    outward_y = math.cos(theta_rad)
    first = EdgeAnchor(
        position=_stage_at(
            profile,
            theta_rad=theta_rad,
            translation_x_m=translation_x_m,
            translation_y_m=translation_y_m,
            profile_x_m=edge_profile_x_m,
            profile_y_m=0.0,
        ),
        inward_x=-outward_x,
        inward_y=-outward_y,
        position_sigma_m=0.5 * _UM,
        direction_sigma_rad=math.radians(0.5),
        direction_source="edge_frame",
        evidence_id="edge:one",
    )
    second = first.model_copy(
        update={
            "position": _stage_at(
                profile,
                theta_rad=theta_rad,
                translation_x_m=translation_x_m,
                translation_y_m=translation_y_m,
                profile_x_m=edge_profile_x_m + 800.0 * _UM,
                profile_y_m=0.0,
            ),
            "evidence_id": "edge:two",
        }
    )
    return CarrierFrame.from_anchors(
        first,
        second,
        max_normal_disagreement_rad=math.radians(2.0),
        max_tangent_normal_error_rad=math.radians(2.0),
    )


def _teeth(
    profile: GridProfile,
    *,
    theta_rad: float,
    translation_x_m: float,
    translation_y_m: float,
    band_outward_m: float = 95.0 * _UM,
    r2_support_ridge_flanks: bool = False,
) -> tuple[ToothObservation, ...]:
    """Independent mapped teeth, with profile widths and a real outward band."""
    tangent_x = math.cos(theta_rad)
    tangent_y = math.sin(theta_rad)
    outward_x = -math.sin(theta_rad)
    outward_y = math.cos(theta_rad)
    flank_half_widths_m = (
        HalfGridSample(seed=0, lamella_count=0, profile=profile).post_flank_offsets_m
        if r2_support_ridge_flanks
        else [post.half_width_m for post in profile.posts]
    )
    observations: list[ToothObservation] = []
    for index, post in enumerate(profile.posts):
        center = _stage_at(
            profile,
            theta_rad=theta_rad,
            translation_x_m=translation_x_m,
            translation_y_m=translation_y_m,
            profile_x_m=post.x_center_m,
            profile_y_m=band_outward_m,
        )
        flank_half_width_m = flank_half_widths_m[index]
        left = StagePosition(
            x=float(center.x) - flank_half_width_m * tangent_x,
            y=float(center.y) - flank_half_width_m * tangent_y,
        )
        right = StagePosition(
            x=float(center.x) + flank_half_width_m * tangent_x,
            y=float(center.y) + flank_half_width_m * tangent_y,
        )
        observations.append(
            ToothObservation(
                center=center,
                left_flank=FlankLine(
                    point=left,
                    direction_x=outward_x,
                    direction_y=outward_y,
                ),
                right_flank=FlankLine(
                    point=right,
                    direction_x=outward_x,
                    direction_y=outward_y,
                ),
                width_m=2.0 * flank_half_width_m,
                truncated=False,
                evidence_ids=(f"tooth:{index}:left", f"tooth:{index}:right"),
            )
        )
    return tuple(observations)


def _survey_evidence(
    *,
    evidence_id: str,
    position: StagePosition,
    marker: str,
) -> SurveyEvidence:
    """Build immutable replayable evidence for one registration landmark."""
    return SurveyEvidence(
        evidence_id=evidence_id,
        position=position,
        field_of_view_m=22.4 * _UM,
        size_px=64,
        detector="DF-S",
        dwell_time_s=1e-6,
        classification=FrameClass.EDGE,
        vacuum_fraction=0.5,
        bulk_fraction=0.5,
        thin_fraction=0.0,
        recipe="known_profile_registration_test",
        purpose="registration",
        sufficient_statistics_digest=hashlib.sha256(f"{marker}:{evidence_id}".encode()).hexdigest(),
    )


def _ledger(
    frame: CarrierFrame,
    teeth: tuple[ToothObservation, ...],
    *,
    marker: str = "baseline",
) -> tuple[SurveyEvidence, ...]:
    """Return source evidence for both anchors and every tooth flank."""
    entries = [
        _survey_evidence(
            evidence_id=frame.first_anchor.evidence_id,
            position=frame.first_anchor.position,
            marker=marker,
        ),
        _survey_evidence(
            evidence_id=frame.second_anchor.evidence_id,
            position=frame.second_anchor.position,
            marker=marker,
        ),
    ]
    for tooth in teeth:
        for evidence_id, flank in zip(
            tooth.evidence_ids,
            (tooth.left_flank, tooth.right_flank),
            strict=True,
        ):
            entries.append(
                _survey_evidence(
                    evidence_id=evidence_id,
                    position=flank.point,
                    marker=marker,
                )
            )
    return tuple(entries)


def _register(
    profile: GridProfile,
    frame: CarrierFrame,
    teeth: tuple[ToothObservation, ...],
    *,
    evidence: tuple[SurveyEvidence, ...] | None = None,
    survey_contract: SurveyContract | None = None,
    residual_limit_m: float = 15.0 * _UM,
    minimum_ambiguity_margin_m: float = 15.0 * _UM,
):
    return register_known_profile(
        profile_name=profile.name,
        carrier_frame=frame,
        teeth=teeth,
        evidence=_ledger(frame, teeth) if evidence is None else evidence,
        survey_contract=_SURVEY_CONTRACT if survey_contract is None else survey_contract,
        residual_limit_m=residual_limit_m,
        minimum_ambiguity_margin_m=minimum_ambiguity_margin_m,
    )


def test_registration_recovers_rotated_mount_pose_and_tooth_phase() -> None:
    """Removing a nonzero frame-origin phase must recover the disc-centre SE(2) pose."""
    profile = grid_profile("measured-10gm04")
    theta_rad = math.radians(30.0)
    translation_x_m = 320.0 * _UM
    translation_y_m = -210.0 * _UM
    frame = _frame(
        profile,
        theta_rad=theta_rad,
        translation_x_m=translation_x_m,
        translation_y_m=translation_y_m,
        edge_profile_x_m=175.0 * _UM,
    )
    teeth = tuple(
        reversed(
            _teeth(
                profile,
                theta_rad=theta_rad,
                translation_x_m=translation_x_m,
                translation_y_m=translation_y_m,
            )
        )
    )

    ledger = _ledger(frame, teeth)
    observation = _register(profile, frame, teeth, evidence=ledger)

    assert observation.publishable is True
    assert observation.residual_decision == "accepted"
    assert observation.ambiguity_decision == "accepted"
    assert observation.theta_rad == pytest.approx(theta_rad, abs=1e-12)
    assert observation.translation_x_m == pytest.approx(translation_x_m, abs=1e-12)
    assert observation.translation_y_m == pytest.approx(translation_y_m, abs=1e-12)
    assert observation.residual_max_m < 1e-12
    assert observation.profile_fingerprint == grid_profile_digest(profile)
    assert re.fullmatch(r"[0-9a-f]{64}", observation.residual_gate_fingerprint)
    assert observation.evidence_ids == (
        "edge:one",
        "edge:two",
        "tooth:0:left",
        "tooth:0:right",
        "tooth:1:left",
        "tooth:1:right",
        "tooth:2:left",
        "tooth:2:right",
        "tooth:3:left",
        "tooth:3:right",
    )
    assert observation.evidence_digest == evidence_digest(ledger)
    assert observation.survey_contract_digest == contract_digest(_SURVEY_CONTRACT)
    assert re.fullmatch(r"[0-9a-f]{64}", observation.inference_model_fingerprint)
    assert (
        observation.residual_gate_fingerprint
        != _register(
            profile,
            frame,
            teeth,
            residual_limit_m=20.0 * _UM,
        ).residual_gate_fingerprint
    )
    assert (
        observation.inference_model_fingerprint
        != _register(
            profile,
            frame,
            teeth,
            residual_limit_m=20.0 * _UM,
        ).inference_model_fingerprint
    )


@pytest.mark.parametrize("missing_evidence_id", ["edge:one", "tooth:3:right"])
def test_registration_rejects_ledger_missing_required_evidence(
    missing_evidence_id: str,
) -> None:
    """A publishable pose must link both anchors and every selected tooth flank."""
    profile = grid_profile("measured-10gm04")
    frame = _frame(
        profile,
        theta_rad=math.radians(30.0),
        translation_x_m=320.0 * _UM,
        translation_y_m=-210.0 * _UM,
        edge_profile_x_m=175.0 * _UM,
    )
    teeth = _teeth(
        profile,
        theta_rad=math.radians(30.0),
        translation_x_m=320.0 * _UM,
        translation_y_m=-210.0 * _UM,
    )
    incomplete_ledger = tuple(
        record for record in _ledger(frame, teeth) if record.evidence_id != missing_evidence_id
    )

    with pytest.raises(ValueError, match=rf"missing.*{missing_evidence_id}"):
        _register(profile, frame, teeth, evidence=incomplete_ledger)


def test_registration_rejects_ledger_with_duplicate_evidence_id() -> None:
    """A conflicting second record cannot share one immutable evidence identifier."""
    profile = grid_profile("measured-10gm04")
    frame = _frame(
        profile,
        theta_rad=math.radians(30.0),
        translation_x_m=320.0 * _UM,
        translation_y_m=-210.0 * _UM,
        edge_profile_x_m=175.0 * _UM,
    )
    teeth = _teeth(
        profile,
        theta_rad=math.radians(30.0),
        translation_x_m=320.0 * _UM,
        translation_y_m=-210.0 * _UM,
    )
    ledger = _ledger(frame, teeth)
    duplicate = ledger[0].model_copy(update={"purpose": "conflicting-duplicate"})

    with pytest.raises(ValueError, match="must not repeat evidence IDs"):
        _register(profile, frame, teeth, evidence=(*ledger, duplicate))


def test_registration_derives_changed_ledger_and_contract_provenance() -> None:
    """Immutable source changes must alter the published provenance, not a caller string."""
    profile = grid_profile("measured-10gm04")
    frame = _frame(
        profile,
        theta_rad=math.radians(-30.0),
        translation_x_m=-160.0 * _UM,
        translation_y_m=270.0 * _UM,
        edge_profile_x_m=-130.0 * _UM,
    )
    teeth = _teeth(
        profile,
        theta_rad=math.radians(-30.0),
        translation_x_m=-160.0 * _UM,
        translation_y_m=270.0 * _UM,
    )
    ledger = _ledger(frame, teeth, marker="original")
    altered_ledger = _ledger(frame, teeth, marker="reacquired")
    altered_contract = SurveyContract.for_testing(radius_m=1.9e-3)

    original = _register(profile, frame, teeth, evidence=ledger)
    altered = _register(
        profile,
        frame,
        teeth,
        evidence=altered_ledger,
        survey_contract=altered_contract,
    )

    assert original.evidence_digest == evidence_digest(ledger)
    assert altered.evidence_digest == evidence_digest(altered_ledger)
    assert altered.evidence_digest != original.evidence_digest
    assert original.survey_contract_digest == contract_digest(_SURVEY_CONTRACT)
    assert altered.survey_contract_digest == contract_digest(altered_contract)
    assert altered.survey_contract_digest != original.survey_contract_digest


def test_registration_rejects_a_raw_contract_digest() -> None:
    """A caller cannot replace the immutable contract boundary with a hash string."""
    profile = grid_profile("measured-10gm04")
    frame = _frame(
        profile,
        theta_rad=math.radians(10.0),
        translation_x_m=20.0 * _UM,
        translation_y_m=-30.0 * _UM,
        edge_profile_x_m=50.0 * _UM,
    )
    teeth = _teeth(
        profile,
        theta_rad=math.radians(10.0),
        translation_x_m=20.0 * _UM,
        translation_y_m=-30.0 * _UM,
    )

    with pytest.raises(TypeError, match="SurveyContract"):
        _register(
            profile,
            frame,
            teeth,
            survey_contract=contract_digest(_SURVEY_CONTRACT),  # type: ignore[arg-type]
        )


def test_registration_accepts_r2_support_ridge_flank_spacing() -> None:
    """R2 flank spacing is public map evidence, not a bare-post width oracle."""
    profile = grid_profile("measured-10gm04")
    theta_rad = math.radians(-30.0)
    translation_x_m = -160.0 * _UM
    translation_y_m = 270.0 * _UM
    frame = _frame(
        profile,
        theta_rad=theta_rad,
        translation_x_m=translation_x_m,
        translation_y_m=translation_y_m,
        edge_profile_x_m=-130.0 * _UM,
    )
    teeth = _teeth(
        profile,
        theta_rad=theta_rad,
        translation_x_m=translation_x_m,
        translation_y_m=translation_y_m,
        r2_support_ridge_flanks=True,
    )

    observation = _register(profile, frame, teeth)

    assert observation.publishable is True
    assert observation.residual_max_m < 1e-12
    assert observation.translation_x_m == pytest.approx(translation_x_m, abs=1e-12)
    assert observation.translation_y_m == pytest.approx(translation_y_m, abs=1e-12)
    assert tuple(tooth.width_m for tooth in observation.matched_teeth) == pytest.approx(
        tuple(tooth.width_m for tooth in teeth)
    )


def test_registration_rejects_insufficient_tooth_evidence() -> None:
    """A pair cannot resolve tooth phase into a publishable pose."""
    profile = grid_profile("measured-10gm04")
    frame = _frame(
        profile,
        theta_rad=math.radians(20.0),
        translation_x_m=50.0 * _UM,
        translation_y_m=-60.0 * _UM,
        edge_profile_x_m=0.0,
    )
    teeth = _teeth(
        profile,
        theta_rad=math.radians(20.0),
        translation_x_m=50.0 * _UM,
        translation_y_m=-60.0 * _UM,
    )

    with pytest.raises(ValueError, match="at least 3"):
        _register(profile, frame, teeth[:2])


def test_registration_rejects_a_wrong_known_profile() -> None:
    """The measured unequal spacing must not be relabelled as the vendor pitch."""
    measured = grid_profile("measured-10gm04")
    frame = _frame(
        measured,
        theta_rad=math.radians(-25.0),
        translation_x_m=-180.0 * _UM,
        translation_y_m=240.0 * _UM,
        edge_profile_x_m=-140.0 * _UM,
    )
    teeth = _teeth(
        measured,
        theta_rad=math.radians(-25.0),
        translation_x_m=-180.0 * _UM,
        translation_y_m=240.0 * _UM,
    )

    with pytest.raises(ValueError, match="residual"):
        _register(grid_profile("vendor"), frame, teeth, residual_limit_m=15.0 * _UM)


def test_registration_rejects_an_ambiguous_symmetric_profile_phase() -> None:
    """Equal-pitch vendor teeth admit shifted matches and must not publish a pose."""
    profile = grid_profile("vendor")
    frame = _frame(
        profile,
        theta_rad=math.radians(15.0),
        translation_x_m=120.0 * _UM,
        translation_y_m=80.0 * _UM,
        edge_profile_x_m=0.0,
    )
    teeth = _teeth(
        profile,
        theta_rad=math.radians(15.0),
        translation_x_m=120.0 * _UM,
        translation_y_m=80.0 * _UM,
    )

    with pytest.raises(ValueError, match="ambiguous"):
        _register(profile, frame, teeth[:3])
